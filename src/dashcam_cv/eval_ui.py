"""Streamlit tab: run a (preliminary) ground-truth evaluation and inspect results, including FP/FN cases."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import streamlit as st

from . import annotation_store as store
from . import eval_runner, paths
from .compare import PATH_LABELS, ALL_PATHS
from .detector import PretrainedDetector
from .evaluation import TARGET_CLASSES

IMGSZ_CHOICES = [320, 480, 640, 960]
MODE_CHOICES = {
    "예비 평가 · 사용자 확인 프레임만": eval_runner.PRELIM_HUMAN,
    "예비 평가 · AI 참고 라벨 포함 (명시적 선택, 사람 검증 정답 아님)": eval_runner.PRELIM_AI,
    "전체 평가 · 모든 프레임 확인 완료 후": eval_runner.FULL,
}
COLORS = {"gt_matched": (80, 200, 80), "tp": (255, 200, 0), "fp": (60, 60, 255), "fn": (0, 170, 255)}  # BGR


def _pct(v):
    return "—" if v is None else f"{v:.3f}"


def _list_results(dataset: Path) -> list[Path]:
    found = [p for p in dataset.glob("evaluation*/evaluation.json")]
    return sorted(found, key=lambda p: p.parent.name, reverse=True)


@st.cache_data(show_spinner=False)
def _load_report(path: str, mtime_ns: int) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def _load_image(path: str, mtime_ns: int) -> np.ndarray:
    return cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)


def _draw_case(img: np.ndarray, boxes: list, rec: dict) -> np.ndarray:
    out = img.copy()
    thick = max(2, round(max(out.shape[:2]) / 500))
    for c, m in rec["matches"].items():
        for p, g, _ in m["tp"]:
            cv2.rectangle(out, tuple(boxes[g]["xyxy"][:2]), tuple(boxes[g]["xyxy"][2:]), COLORS["gt_matched"], thick)
            b = rec["predictions"][p]["xyxy"]
            cv2.rectangle(out, tuple(b[:2]), tuple(b[2:]), COLORS["tp"], thick)
        for p in m["fp"]:
            b = rec["predictions"][p]["xyxy"]
            cv2.rectangle(out, tuple(b[:2]), tuple(b[2:]), COLORS["fp"], thick)
            cv2.putText(out, f"FP {c} {rec['predictions'][p]['confidence']:.2f}", (b[0], max(12, b[1] - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLORS["fp"], 1, cv2.LINE_AA)
        for g in m["fn"]:
            b = boxes[g]["xyxy"]
            cv2.rectangle(out, tuple(b[:2]), tuple(b[2:]), COLORS["fn"], thick)
            cv2.putText(out, f"FN {c}", (b[0], max(12, b[1] - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLORS["fn"], 1, cv2.LINE_AA)
    return out


def _case_list(boxes: list, rec: dict) -> list[dict]:
    rows = []
    for c, m in rec["matches"].items():
        for p, g, o in m["tp"]:
            rows.append({"type": "TP", "class": c, "box": rec["predictions"][p]["xyxy"], "detail": f"conf {rec['predictions'][p]['confidence']:.2f} · IoU {o:.2f}"})
        for p in m["fp"]:
            rows.append({"type": "FP", "class": c, "box": rec["predictions"][p]["xyxy"], "detail": f"conf {rec['predictions'][p]['confidence']:.2f} (정답과 매칭되지 않음)"})
        for g in m["fn"]:
            rows.append({"type": "FN", "class": c, "box": boxes[g]["xyxy"], "detail": "정답 박스가 탐지되지 않음"})
    return rows


def _crop(img: np.ndarray, box, margin=2.0, min_side=160) -> np.ndarray:
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    half = max((x2 - x1) * margin, (y2 - y1) * margin, min_side) / 2
    h, w = img.shape[:2]
    a, b, c, d = max(0, int(cx - half)), max(0, int(cy - half)), min(w, int(cx + half)), min(h, int(cy + half))
    crop = img[b:d, a:c]
    scale = max(1, 640 // max(1, crop.shape[1]))
    return cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST) if scale > 1 else crop


def render_evaluation_tab(get_detector: Callable[[], PretrainedDetector]) -> None:
    st.markdown(
        "사람이 확인한 정답 박스와 사전학습 YOLO 결과를 같은 프레임·같은 탐지 조건에서 비교합니다. 모델 학습은 하지 않습니다. "
        "**고정 신뢰도·IoU 기준 Precision/Recall/F1이며 mAP가 아닙니다.** 소수의 관련 프레임이라 일반화 성능이나 공식 COCO 수치와 비교할 수 없습니다."
    )
    default = str(paths.default_dataset())
    dataset = Path(st.text_input("정답 데이터셋 폴더", value=default, key="ev_dataset")).expanduser()
    if not (dataset / "annotations.json").is_file():
        st.info(f"`{dataset}` 에 annotations.json 이 없습니다. `python -m scripts.prepare_evaluation` 으로 평가 이미지를 먼저 준비하세요. (데이터 루트: {paths.data_root()})")
        return
    images = store.load(dataset)["images"]
    c = store.counts(images)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("전체 프레임", c["total"])
    m2.metric("사용자 확인", c[store.HUMAN])
    m3.metric("AI 참고 (사람 미확인)", c[store.AI_REFERENCE])
    m4.metric("미확인", c[store.UNCONFIRMED])
    st.caption("정답 확인은 `streamlit run annotate.py` 화면에서 합니다. 미확인 프레임은 자동 승인되거나 조용히 제외되지 않고, 아래 제외 목록에 기록됩니다.")

    # ---------------------------------------------------------------- run
    st.subheader("1. 평가 실행")
    label = st.radio("평가 범위", list(MODE_CHOICES), key="ev_mode")
    mode = MODE_CHOICES[label]
    allow_ai = False
    if mode == eval_runner.PRELIM_AI:
        allow_ai = st.checkbox("AI 참고 라벨은 사람이 검증한 정답이 아님을 이해하고, 별도 예비 결과로만 사용합니다.", key="ev_ai_ok")
    if mode == eval_runner.FULL and c[store.AI_REFERENCE]:
        allow_ai = st.checkbox("전체 평가에 AI 참고 라벨을 포함합니다 (결과는 예비로 표시됩니다).", key="ev_ai_full")

    s1, s2, s3, s4 = st.columns(4)
    chosen = s1.multiselect("경로", list(ALL_PATHS), default=list(ALL_PATHS), format_func=PATH_LABELS.get, key="ev_paths")
    imgsz = s2.selectbox("입력 크기", IMGSZ_CHOICES, index=IMGSZ_CHOICES.index(640), key="ev_imgsz")
    conf = s3.slider("신뢰도", 0.05, 0.95, 0.25, 0.05, key="ev_conf")
    iou_thr = s4.slider("IoU 기준", 0.1, 0.95, 0.5, 0.05, key="ev_iou")
    paths_list = [p for p in ALL_PATHS if p in chosen]

    try:
        selected, excluded = eval_runner.select_frames(images, mode, allow_ai_reference=allow_ai)
        blocked = None
    except ValueError as exc:
        selected, excluded, blocked = [], [], str(exc)
    if mode == eval_runner.PRELIM_AI and not allow_ai:
        blocked = "AI 참고 라벨 포함 여부를 명시적으로 확인해야 실행할 수 있습니다."
    if blocked:
        st.warning(f"이 범위로는 실행할 수 없습니다: {blocked}")
    else:
        summary = eval_runner.selection_summary(images, selected, excluded)
        st.info(f"사용 {summary['frames_used']}장 / 제외 {summary['frames_excluded']}장 · 라벨 출처 {summary['by_label_source']} · 영상별 {summary['by_video']}")
        with st.expander("사용할 프레임 ID와 제외 목록"):
            st.write("사용:", summary["frame_ids_used"])
            st.write("제외:", [f"{e['id']} ({e['reason']})" for e in excluded] or "없음")
    if "original" not in paths_list:
        st.warning("비교 기준이 되는 '원본' 경로가 선택되지 않았습니다.")

    if st.button("평가 실행", type="primary", disabled=bool(blocked) or not paths_list, key="ev_run"):
        bar = st.progress(0.0, text="준비 중...")
        try:
            detector = get_detector()  # the app's single, already-loaded model
            out = eval_runner.run_evaluation(
                dataset, mode, paths_list, imgsz=imgsz, confidence=conf, iou=iou_thr, allow_ai_reference=allow_ai, detector=detector,
                progress=lambda done, total, ident: bar.progress(done / total, text=f"{done}/{total} · {ident}"))
            st.session_state["ev_last"] = str(out / "evaluation.json")
            bar.progress(1.0, text="완료")
            st.success(f"완료: {out.name}")
        except eval_runner.EvaluationError as exc:
            st.session_state["ev_last"] = str(exc.out_dir / "evaluation.json") if exc.out_dir else None
            st.error(str(exc))
        except (ValueError, OSError, RuntimeError) as exc:
            st.error(f"평가를 실행하지 못했습니다: {exc}")

    # ---------------------------------------------------------------- results
    st.subheader("2. 결과")
    results = _list_results(dataset)
    if not results:
        st.caption("저장된 평가 결과가 없습니다.")
        return
    names = [str(p) for p in results]
    last = st.session_state.get("ev_last")
    idx = names.index(last) if last in names else 0

    def fmt(p):
        rp = Path(p)
        try:
            r = _load_report(p, rp.stat().st_mtime_ns)
            return f"{rp.parent.name} · {eval_runner.report_title(r)} · {r.get('status')}"
        except (OSError, ValueError):
            return rp.parent.name

    picked = st.selectbox("결과 선택 (최신순)", names, index=idx, format_func=fmt, key="ev_pick")
    try:
        report = _load_report(picked, Path(picked).stat().st_mtime_ns)
    except (OSError, ValueError) as exc:
        st.error(f"이 결과 파일을 읽을 수 없습니다 ({Path(picked).parent.name}): {exc}")
        return
    problem = eval_runner.validate_report(report)
    if problem:
        st.error(f"이 결과는 형식이 올바르지 않아 표시하지 않습니다 ({Path(picked).parent.name}): {problem}")
        return
    # A result only counts as "current" if labels, images, presets AND the settings shown above still match it.
    st_ = report.get("settings") or {}
    current_settings = {"model": st_.get("model"), "device": st_.get("device"), "imgsz": imgsz, "confidence": conf}
    try:
        reasons = eval_runner.staleness(report, dataset, current_settings=current_settings)
    except (KeyError, TypeError, ValueError, OSError) as exc:
        reasons = [f"이 결과가 현재 정답과 일치하는지 확인할 수 없습니다 ({type(exc).__name__})."]
    if abs(report.get("iou", iou_thr) - iou_thr) > 1e-9:
        reasons.append("화면의 IoU 기준이 이 결과와 다릅니다.")
    if reasons:
        st.error("이 결과는 현재 정답·설정과 일치하지 않아 **현재 결과로 사용할 수 없습니다.**\n\n- " + "\n- ".join(reasons))
        if not st.checkbox("그래도 이전 결과를 확인합니다 (현재 결과 아님)", key=f"ev_stale_{picked}"):
            return
    try:
        _show_report(report, Path(picked).parent, images, past=bool(reasons))
    except (KeyError, TypeError, IndexError, ValueError, OSError) as exc:
        st.error(f"이 결과를 표시하는 중 문제가 생겨 중단했습니다 ({type(exc).__name__}: {exc}). 다른 결과는 계속 볼 수 있습니다.")


def _show_report(report: dict, folder: Path, images: list[dict], *, past: bool = False) -> None:
    prelim = eval_runner.report_is_preliminary(report)
    (st.warning if prelim else st.success)(f"**{eval_runner.report_title(report)}**")
    if past:
        st.warning("아래는 **과거 기록**입니다. 현재 정답·설정으로 다시 계산한 값이 아닙니다.")
    if report.get("scope_warning"):
        st.warning(report["scope_warning"])
    elif eval_runner.report_ai_included(report) and report.get("mode") == eval_runner.FULL:
        st.warning("모든 프레임을 사용했지만 일부 정답이 AI 참고 라벨이라 예비 결과입니다.")
    if report.get("reference_warning"):
        st.error(report["reference_warning"])
    elif eval_runner.report_ai_included(report):
        st.error("AI 육안 검토 참고 라벨이 포함되어 있습니다. 사람이 검증한 정답 기반 결과가 아닙니다.")
    proto_state, proto_msg = eval_runner.report_protocol(report)
    if proto_msg:
        st.warning(proto_msg)
    if report["status"] != "completed":
        st.error(f"상태: {report['status']} — {report.get('error')} (완료 {report.get('frames_completed')}/{report.get('frames_planned')}장)")
    st.caption(report["claim_limits"])
    show_numbers = True
    if proto_state != "current":
        label = "이전 기준·기준 미상 결과의 성능 표를 표시합니다 (현재 기준 성능이 아님)"
        show_numbers = st.checkbox(label, key=f"ev_legacy_{folder.name}")
        if not show_numbers:
            st.info("라벨 기준이 현재 기준('보이는 모든 대상')이 아니거나 기록되지 않아 성능 표를 기본으로 숨겼습니다. 사용·제외 프레임, 시간, 재현 정보는 아래에서 볼 수 있습니다.")
    sel = report["selection"]
    a, b = st.columns(2)
    a.metric("사용 프레임", f"{sel['frames_used']} / {sel['frames_in_dataset']}")
    b.metric("사람 확인 : AI 참고", f"{sel['by_label_source']['human']} : {sel['by_label_source']['ai_reference']}")
    with st.expander("사용·제외 프레임 상세"):
        st.write("사용:", sel["frame_ids_used"])
        st.write("제외:", [f"{e['id']} ({e['reason']})" for e in sel["excluded"]] or "없음")
        st.write("영상별:", sel["by_video"], "· 작성 방법:", sel["annotation_methods"])

    if show_numbers:
        rows = report["metrics"]
        gt = report["ground_truth"]["class_gt_counts"]
        st.markdown("**전체(micro)**")
        micro = [{"경로": PATH_LABELS.get(r["path"], r["path"]), "정답 수": r["gt_count"], "TP": r["tp"], "FP": r["fp"], "FN": r["fn"],
                  "Precision": _pct(r["precision"]), "Recall": _pct(r["recall"]), "F1": _pct(r["f1"])} for r in rows if r["class"] == "all_micro"]
        st.dataframe(micro, hide_index=True, width="stretch")

        st.markdown("**클래스별**")
        missing = report["ground_truth"]["classes_without_ground_truth"]
        if missing:
            st.info("정답이 한 개도 없는 클래스는 **성능 미확인**입니다 (Recall 계산 불가). 이 클래스의 FP는 '정답에 없는데 탐지됨'의 개수로만 참고하세요: " + ", ".join(missing))
        per_class = []
        for r in rows:
            if r["class"] == "all_micro":
                continue
            if r["status"] == "no_ground_truth" and not r["fp"]:
                continue
            unknown = r["status"] == "no_ground_truth"
            per_class.append({"클래스": r["class"], "경로": PATH_LABELS.get(r["path"], r["path"]), "정답 수": r["gt_count"], "TP": r["tp"], "FP": r["fp"], "FN": r["fn"],
                              "Precision": "성능 미확인" if unknown else _pct(r["precision"]), "Recall": "성능 미확인" if unknown else _pct(r["recall"]),
                              "F1": "성능 미확인" if unknown else _pct(r["f1"])})
        st.dataframe(per_class, hide_index=True, width="stretch")

    st.markdown("**처리 시간 (ms)** — 첫 프레임과 이후 프레임을 분리했습니다. 전처리는 CPU(OpenCV), 탐지는 장치 동기화 후 측정한 predict() 전체입니다.")
    trows = []
    for n, t in report["timing"].items():
        trows.append({"경로": PATH_LABELS.get(n, n), "전처리 첫 프레임": t["overall"]["preprocess"]["first_ms"], "전처리 이후 평균": t["overall"]["preprocess"]["steady_mean_ms"],
                      "탐지 첫 프레임": t["overall"]["detect"]["first_ms"], "탐지 이후 평균": t["overall"]["detect"]["steady_mean_ms"]})
    st.dataframe(trows, hide_index=True, width="stretch")

    with st.expander("재현 정보 (모델·커밋·패키지·장치·설정)"):
        prov = report["provenance"]
        git = prov["git"]
        if git.get("available"):
            st.write(f"커밋 `{git['commit'][:10]}` · 브랜치 `{git['branch']}` · 수정 상태: {'**수정됨(미커밋 변경 있음)**' if git['dirty'] else '깨끗함'}")
        else:
            st.write("git 정보 없음:", git.get("reason"))
        st.json({k: prov[k] for k in ("model", "device", "packages", "detection_settings", "enhancement_configs", "iou_threshold")}, expanded=False)
        st.caption(prov["timing_method"])

    st.subheader("3. 같은 프레임의 오탐·미검출 사례")
    st.caption("초록=정답(매칭됨) · 하늘색=TP 예측 · 빨강=FP(오탐/정답 없음) · 주황=FN(미검출 정답). 확대 보기는 사례를 골라 주변을 크게 봅니다.")
    if not show_numbers:
        st.info("성능 표와 같은 이유로 사례 보기도 숨겼습니다. 위 체크박스로 이전 기록을 확인할 수 있습니다.")
        return
    by_id = {i["id"]: i for i in images}
    gt_boxes, gt_note = eval_runner.case_ground_truth(report, by_id)
    if gt_boxes is None:
        st.warning(gt_note)
        return
    st.caption(gt_note)
    c1, c2 = st.columns(2)
    path_name = c1.selectbox("경로", report["paths"], format_func=lambda p: PATH_LABELS.get(p, p), key="ev_case_path")
    frame_id = c2.selectbox("프레임", report["selection"]["frame_ids_used"], key="ev_case_frame")
    rec = next((r for r in report["frames"] if r["image_id"] == frame_id and r["path"] == path_name), None)
    if rec is None or frame_id not in by_id or frame_id not in gt_boxes:
        st.info("이 프레임의 기록이 없습니다.")
        return
    item = by_id[frame_id]
    img_path = folder.parent / item["image"]
    try:
        if eval_runner._cached_file_hash(img_path) != report["ground_truth"]["image_sha256"].get(frame_id):
            st.warning("이 프레임의 이미지가 결과 생성 이후 바뀌어 사례 겹쳐 보기를 제한합니다.")
            return
        img = _load_image(str(img_path), img_path.stat().st_mtime_ns)
    except OSError as exc:
        st.warning(f"이미지를 읽을 수 없어 사례 겹쳐 보기를 표시하지 않습니다: {exc}")
        return
    if img is None:
        st.warning("이미지를 디코딩할 수 없어 사례 겹쳐 보기를 표시하지 않습니다.")
        return
    boxes = gt_boxes[frame_id]
    try:
        cases = _case_list(boxes, rec)
        _draw_case(img, boxes, rec)  # fail early (inconsistent indices) instead of mid-render
    except (IndexError, KeyError, TypeError):
        st.warning("이 결과의 매칭 기록이 정답 박스 목록과 맞지 않아 사례 겹쳐 보기를 표시하지 않습니다.")
        return
    counts = {t: sum(1 for c_ in cases if c_["type"] == t) for t in ("TP", "FP", "FN")}
    st.write(f"TP {counts['TP']} · FP {counts['FP']} · FN {counts['FN']} · 전처리 {rec['preprocess_ms']:.0f} ms · 탐지 {rec['predict_ms']:.1f} ms")
    pick = st.selectbox("확대해서 볼 사례", ["전체 화면"] + [f"{i + 1}. {c_['type']} {c_['class']} · {c_['detail']}" for i, c_ in enumerate(cases)], key="ev_case_pick")
    canvas = _draw_case(img, boxes, rec)
    if pick != "전체 화면":
        canvas = _crop(canvas, cases[int(pick.split(".")[0]) - 1]["box"])
    st.image(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB), caption=f"{frame_id} · {PATH_LABELS.get(path_name, path_name)}")
    st.dataframe([{"유형": c_["type"], "클래스": c_["class"], "상세": c_["detail"], "박스": str(c_["box"])} for c_ in cases], hide_index=True, width="stretch")

    st.subheader("4. 내려받기")
    d1, d2, d3 = st.columns(3)
    for col, name, label, mime in ((d1, "evaluation.json", "결과 JSON", "application/json"), (d2, "metrics.csv", "지표 CSV", "text/csv"), (d3, "cases.csv", "사례 CSV (TP/FP/FN)", "text/csv")):
        p = folder / name
        if p.is_file():
            col.download_button(label, p.read_bytes(), file_name=f"{folder.name}_{name}", mime=mime, key=f"dl_{folder.name}_{name}")
