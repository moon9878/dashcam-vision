"""Same-frame evaluation against annotated boxes on an explicitly chosen, fully recorded subset of frames.

Modes
-----
``full``            every frame must be reviewed (and AI-reference labels need ``allow_ai_reference``);
``prelim_human``    only human-confirmed frames; everything else is listed as excluded;
``prelim_with_ai``  human-confirmed + AI-reference frames, only when explicitly chosen; unconfirmed excluded.

Unconfirmed frames are never auto-approved and never silently dropped: they are either an error (full mode)
or an entry in the recorded exclusion list. Results are fixed-threshold precision/recall/F1 on a small set of
related frames: not mAP, not generalisation performance, and not comparable to official COCO numbers.
Nothing here trains a model.
"""
from __future__ import annotations

import csv
import json
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from . import annotation_store as store
from . import provenance
from .compare import DetectionSettings, _stats, compare_frame, preprocessors
from .detector import PretrainedDetector
from .enhancement import PRESETS
from .evaluation import TARGET_CLASSES, match_frame, metrics, validate_boxes

FULL, PRELIM_HUMAN, PRELIM_AI = "full", "prelim_human", "prelim_with_ai"
MODE_PREFIX = {FULL: "evaluation", PRELIM_HUMAN: "evaluation_prelim_human", PRELIM_AI: "evaluation_prelim_ai_included"}
MODE_TITLES = {
    FULL: "전체 평가 (모든 프레임 확인 완료)",
    PRELIM_HUMAN: "예비 평가 — 사용자 확인 프레임만",
    PRELIM_AI: "예비 평가 (AI 참고 라벨 포함) — 사람이 검증한 정답 기반 결과가 아님",
}
NOT_CLAIMS = ("고정 신뢰도·IoU 기준의 객체 단위 Precision/Recall/F1이며 mAP가 아닙니다. 서로 관련된 소수 프레임의 진단 결과로 "
              "일반화 성능이나 공식 COCO 수치와 비교할 수 없습니다.")


class EvaluationError(RuntimeError):
    def __init__(self, message: str, out_dir: Path | None = None):
        super().__init__(message)
        self.out_dir = out_dir


def _video_of(item: dict) -> str:
    return item["id"].rsplit("_", 1)[0] if "id" in item else "?"


# --------------------------------------------------------------------------- selection
def select_frames(images: list[dict], mode: str, *, allow_ai_reference: bool = False) -> tuple[list[dict], list[dict]]:
    """Return (selected, excluded) where excluded = [{id, reason}]. Never auto-approves unconfirmed frames."""
    if mode not in MODE_PREFIX:
        raise ValueError(f"unknown mode {mode}")
    human = [i for i in images if store.label_state(i) == store.HUMAN]
    ai = [i for i in images if store.label_state(i) == store.AI_REFERENCE]
    unconf = [i for i in images if store.label_state(i) == store.UNCONFIRMED]
    if mode == FULL:
        if not images or unconf:
            ids = ", ".join(str(i.get("id")) for i in unconf[:5])
            raise ValueError(f"All frames must be explicitly reviewed before accuracy evaluation ({len(unconf)} unconfirmed: {ids}...)")
        if ai and not allow_ai_reference:
            raise ValueError("AI reference labels require human confirmation or explicit --allow-ai-reference; results are preliminary")
        return list(images), []
    if mode == PRELIM_HUMAN:
        keep = {id(i) for i in human}
        excluded = [{"id": i.get("id"), "reason": "ai_reference_not_allowed_in_human_only" if store.label_state(i) == store.AI_REFERENCE else "unconfirmed"}
                    for i in images if id(i) not in keep]
    else:
        keep = {id(i) for i in human + ai}
        excluded = [{"id": i.get("id"), "reason": "unconfirmed"} for i in images if id(i) not in keep]
    selected = [i for i in images if id(i) in keep]
    if not selected:
        raise ValueError("No frames available for this evaluation mode (nothing is human-confirmed yet)" if mode == PRELIM_HUMAN
                         else "No reviewed frames available")
    return selected, excluded


def selection_summary(images: list[dict], selected: list[dict], excluded: list[dict]) -> dict:
    src = Counter("human" if store.label_state(i) == store.HUMAN else "ai_reference" for i in selected)
    n = len(selected)
    return {
        "frames_in_dataset": len(images), "frames_used": n, "frames_excluded": len(excluded),
        "frame_ids_used": [i["id"] for i in selected], "excluded": excluded,
        "by_video": dict(Counter(_video_of(i) for i in selected)),
        "by_label_source": {"human": src.get("human", 0), "ai_reference": src.get("ai_reference", 0)},
        "label_source_ratio": {"human": src.get("human", 0) / n if n else None, "ai_reference": src.get("ai_reference", 0) / n if n else None},
        "annotation_methods": dict(Counter(i.get("annotation_method") or "legacy_unrecorded" for i in selected)),
        "label_protocol": dict(Counter(store.protocol_status(i) for i in selected)),  # current = all-visible rule, legacy = earlier rule
    }


def gt_record(item: dict) -> dict:
    return {k: item.get(k) for k in ("id", "image_sha256", "boxes", "reviewed", "annotation_method", "human_verified")}


def subset_fingerprint(items: list[dict]) -> str:
    return provenance.canonical_sha256([gt_record(i) for i in items])


def verify_items(dataset: Path, items: list[dict]) -> None:
    """Fail before any model work if an image or label cannot be trusted."""
    images_dir = (dataset / "images").resolve()
    for item in items:
        path = (dataset / item["image"]).resolve()
        if path.parent != images_dir:
            raise ValueError("Image outside dataset")
        if not path.is_file():
            raise ValueError(f"Image missing: {item['id']}")
        if provenance.file_sha256(path) != item["image_sha256"]:
            raise ValueError("Image hash mismatch")
        validate_boxes(item["boxes"], item["width"], item["height"])


# --------------------------------------------------------------------------- run
def _metric_rows(totals: dict, gt_counts: Counter) -> list[dict]:
    rows = []
    for name, classes in totals.items():
        for c, (tp, fp, fn) in classes.items():
            row = {"path": name, "class": c, "gt_count": gt_counts.get(c, 0), **metrics(tp, fp, fn), "status": "evaluated"}
            if gt_counts.get(c, 0) == 0:  # no labelled instance of this class: recall is undefined, don't present a score
                row.update(status="no_ground_truth", precision=None, recall=None, f1=None)
            rows.append(row)
        tot = [sum(v[j] for v in classes.values()) for j in range(3)]
        rows.append({"path": name, "class": "all_micro", "gt_count": sum(gt_counts.values()), **metrics(*tot), "status": "evaluated"})
    return rows


def _write(out: Path, report: dict, rows: list[dict], cases: list[dict]) -> None:
    with open(out / "evaluation.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    if rows:
        with open(out / "metrics.csv", "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    if cases:
        with open(out / "cases.csv", "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(cases[0]))
            w.writeheader()
            w.writerows(cases)


def run_evaluation(
    dataset: Path,
    mode: str,
    paths_list: list[str],
    *,
    model: str = "yolo11n.pt",
    imgsz: int = 640,
    confidence: float = 0.25,
    iou: float = 0.5,
    allow_ai_reference: bool = False,
    detector: PretrainedDetector | None = None,
    progress=None,
) -> Path:
    """Evaluate and write a NEW result folder inside ``dataset``. Returns the folder.

    On failure a result with ``status`` failed/partial is still written and EvaluationError is raised.
    """
    if not 0 < iou <= 1 or not 0 < confidence < 1:
        raise ValueError("Invalid IoU or confidence threshold")
    dataset = Path(dataset)
    data = store.load(dataset)
    images = data["images"]
    selected, excluded = select_frames(images, mode, allow_ai_reference=allow_ai_reference)
    verify_items(dataset, selected)  # before loading/downloading a model
    configs = preprocessors(paths_list)
    detector = detector or PretrainedDetector(model)
    settings = DetectionSettings.from_detector(detector, imgsz, confidence)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    out = dataset / f"{MODE_PREFIX[mode]}_{stamp}"
    out.mkdir(exist_ok=False)

    gt_counts = Counter(b["class"] for i in selected for b in i["boxes"])
    totals = {n: {c: [0, 0, 0] for c in TARGET_CLASSES} for n in configs}
    pre = {n: {} for n in configs}
    det = {n: {} for n in configs}
    records, cases = [], []
    warmed: set = set()
    status, error = "completed", None
    try:
        for seq, item in enumerate(selected):
            frame = cv2.imdecode(np.fromfile(dataset / item["image"], np.uint8), cv2.IMREAD_COLOR)
            if frame is None or frame.shape[:2] != (item["height"], item["width"]):
                raise ValueError(f"Invalid image shape: {item['id']}")
            if frame.shape not in warmed:  # per-geometry warm-up, not recorded
                compare_frame(frame, detector, settings, configs)
                warmed.add(frame.shape)
            fc = compare_frame(frame, detector, settings, configs, index=item["frame_index"],
                               timestamp_ms=item["timestamp_ms"], sequence_index=seq)
            video = _video_of(item)
            for name, pr in fc.paths.items():
                m = match_frame(item["boxes"], pr.detections, iou, (item["width"], item["height"]))
                scores = {c: {"tp": len(v["tp"]), "fp": len(v["fp"]), "fn": len(v["fn"])} for c, v in m.items()}
                for c, s in scores.items():
                    for j, k in enumerate(("tp", "fp", "fn")):
                        totals[name][c][j] += s[k]
                pre[name].setdefault(video, []).append(pr.preprocess_ms)
                det[name].setdefault(video, []).append(pr.detect_ms)
                records.append({"image_id": item["id"], "video": video, "path": name, "input_hash": fc.input_hash, "scores": scores,
                                "matches": {c: {"tp": [[p, g, round(o, 4)] for p, g, o in v["tp"]], "fp": v["fp"], "fn": v["fn"]} for c, v in m.items()},
                                "predictions": pr.detections, "preprocess_ms": pr.preprocess_ms, "predict_ms": pr.detect_ms})
                for c, v in m.items():
                    for p, g, o in v["tp"]:
                        cases.append({"image_id": item["id"], "path": name, "type": "TP", "class": c, "confidence": pr.detections[p]["confidence"], "iou": round(o, 4), "xyxy": json.dumps(pr.detections[p]["xyxy"])})
                    for p in v["fp"]:
                        cases.append({"image_id": item["id"], "path": name, "type": "FP", "class": c, "confidence": pr.detections[p]["confidence"], "iou": "", "xyxy": json.dumps(pr.detections[p]["xyxy"])})
                    for g in v["fn"]:
                        cases.append({"image_id": item["id"], "path": name, "type": "FN", "class": c, "confidence": "", "iou": "", "xyxy": json.dumps(item["boxes"][g]["xyxy"])})
            if progress:
                progress(seq + 1, len(selected), item["id"])
    except Exception as exc:  # recorded as failed/partial; caller still gets the folder
        status = "partial" if records else "failed"
        error = f"{type(exc).__name__}: {exc}"

    rows = _metric_rows(totals, gt_counts) if records else []
    done_ids = sorted({r["image_id"] for r in records}, key=[i["id"] for i in selected].index)
    timing = {n: {"overall": {"preprocess": _stats([v for vs in pre[n].values() for v in vs]), "detect": _stats([v for vs in det[n].values() for v in vs])},
                  "by_video": {v: {"preprocess": _stats(pre[n][v]), "detect": _stats(det[n][v])} for v in pre[n]}} for n in configs}
    summary = selection_summary(images, selected, excluded)
    report = {
        "schema_version": 2,
        "status": status, "error": error, "frames_completed": len(done_ids), "frames_planned": len(selected),
        "mode": mode, "title": MODE_TITLES[mode],
        "is_preliminary": mode != FULL,
        "claim_limits": NOT_CLAIMS,
        "scope_warning": None if mode == FULL else f"전체 {len(images)}장 중 {summary['frames_used']}장만 사용한 예비 평가입니다. 전체 {len(images)}장의 성능으로 표현하지 마세요.",
        "ai_reference_included": summary["by_label_source"]["ai_reference"] > 0,
        "reference_warning": ("AI 육안 검토 참고 라벨이 포함되어 있습니다. 사람이 검증한 정답 기반 결과가 아닙니다. "
                              "이 라벨은 YOLO 제안을 AI가 수정해 만든 것이라 YOLO 결과(특히 원본 경로)에 유리하게 치우칠 수 있어, 경로 간 비교가 독립적이지 않습니다.")
                             if summary["by_label_source"]["ai_reference"] else None,
        "selection": summary,
        "label_protocol": {"current_rule": store.LABEL_PROTOCOL, "rule_text": store.LABEL_PROTOCOL_TEXT},
        "protocol_warning": (f"{summary['label_protocol']['legacy']}장은 '보이는 모든 대상 라벨링' 기준이 정해지기 전에 확인된 프레임입니다. "
                             "먼 작은 객체가 라벨링되지 않았을 수 있어 FP가 과대 집계될 수 있습니다. 재확인 후 다시 평가하세요.")
                            if summary["label_protocol"].get("legacy") else None,
        "ground_truth": {"annotations_sha256": provenance.file_sha256(dataset / "annotations.json"),
                         "subset_sha256": subset_fingerprint(selected),
                         "image_sha256": {i["id"]: i["image_sha256"] for i in selected},
                         "class_gt_counts": {c: gt_counts.get(c, 0) for c in TARGET_CLASSES},
                         "classes_without_ground_truth": [c for c in TARGET_CLASSES if gt_counts.get(c, 0) == 0]},
        "settings": asdict(settings), "iou": iou, "paths": list(configs),
        "enhancement_configs": {n: asdict(c) if c else None for n, c in configs.items()},
        "provenance": provenance.collect(detector, settings=asdict(settings), enhancement_configs={n: asdict(c) if c else None for n, c in configs.items()},
                                         extra={"iou_threshold": iou, "dataset": str(dataset.resolve())}),
        "timing": timing, "metrics": rows, "frames": records,
    }
    _write(out, report, rows, cases)
    if status != "completed":
        raise EvaluationError(f"평가가 {status} 상태로 끝났습니다: {error} (결과 폴더: {out})", out)
    return out


# --------------------------------------------------------------------------- reuse / invalidation
_HASH_CACHE: dict = {}


def _cached_file_hash(path: Path) -> str:
    st = path.stat()
    key = (str(path), st.st_mtime_ns, st.st_size)
    if key not in _HASH_CACHE:
        _HASH_CACHE[key] = provenance.file_sha256(path)
    return _HASH_CACHE[key]


def staleness(report: dict, dataset: Path, *, current_settings: dict | None = None) -> list[str]:
    """Reasons why a saved result must NOT be presented as the current result (empty list = still valid)."""
    reasons = []
    if report.get("status") != "completed":
        reasons.append(f"이 결과는 {report.get('status')} 상태입니다 (완료되지 않음).")
    try:
        data = store.load(dataset)
    except (OSError, ValueError) as exc:
        return reasons + [f"정답 파일을 읽을 수 없습니다: {exc}"]
    by_id = {i["id"]: i for i in data["images"]}
    ids = report.get("selection", {}).get("frame_ids_used", [])
    missing = [i for i in ids if i not in by_id]
    if missing:
        return reasons + [f"정답 파일에서 사라진 프레임이 있습니다: {missing[:3]}"]
    used = [by_id[i] for i in ids]
    if subset_fingerprint(used) != report.get("ground_truth", {}).get("subset_sha256"):
        reasons.append("평가에 사용한 정답(박스·확인 상태)이 결과 생성 이후 바뀌었습니다.")
    for i in used:
        path = dataset / i["image"]
        try:
            if _cached_file_hash(path) != report["ground_truth"]["image_sha256"].get(i["id"]):
                reasons.append(f"평가 이미지 {i['id']}이(가) 결과 생성 이후 바뀌었습니다.")
                break
        except OSError:
            reasons.append(f"평가 이미지 {i['id']}을(를) 읽을 수 없습니다.")
            break
    for name, cfg in report.get("enhancement_configs", {}).items():
        if name != "original" and (name not in PRESETS or asdict(PRESETS[name]) != cfg):
            reasons.append(f"'{name}' 개선 설정이 결과 생성 이후 바뀌었습니다.")
    if current_settings is not None and current_settings != report.get("settings"):
        reasons.append("화면의 모델·imgsz·신뢰도 설정이 이 결과와 다릅니다.")
    return reasons
