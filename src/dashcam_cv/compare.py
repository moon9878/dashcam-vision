"""Same-frame comparison of original vs enhanced inputs under identical YOLO conditions.

Ownership: this module only *consumes* ``dashcam_cv.enhancement`` (``enhance_frame`` and
``PRESETS``); enhancement algorithms belong to the ``enhancement`` branch. No training happens here.

Fairness rules enforced by ``compare_frame``:
* every path receives the very same decoded frame (verified by hash before and after);
* one detector instance, so model, device, ``imgsz`` and ``confidence`` are identical for all paths;
* timings are taken with device synchronisation and kept separate per stage.

Detection counts are *detections*, not unique objects: the same car in 30 frames counts 30 times.
Without ground-truth labels these numbers are not an accuracy measure.
"""

from __future__ import annotations

import csv
import hashlib
import json
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Iterator

import cv2
import numpy as np

from .detector import DEFAULT_IMGSZ, PretrainedDetector, synchronize
from .enhancement import PRESETS, EnhancementConfig, enhance_frame
from .video import Timeline, iter_timed_frames

PATH_ORDER = ("original", "balanced", "night")  # default comparison
ALL_PATHS = ("original", "balanced", "night", "fast_balanced", "fast_night")  # selectable in the UI
PATH_LABELS = {
    "original": "원본",
    "balanced": "기본 개선 (balanced)",
    "night": "야간 개선 (night)",
    "fast_balanced": "고속 기본 (fast_balanced)",
    "fast_night": "고속 야간 (fast_night)",
}
VIDEO_SUFFIXES = {".mkv", ".mp4", ".avi", ".mov", ".webm"}


@dataclass(frozen=True)
class DetectionSettings:
    """Everything that must be identical across comparison paths."""

    model: str
    device: str
    imgsz: int = DEFAULT_IMGSZ
    confidence: float = 0.25

    @classmethod
    def from_detector(cls, detector: PretrainedDetector, imgsz: int, confidence: float) -> "DetectionSettings":
        return cls(model=detector.model_name, device=str(detector.device), imgsz=int(imgsz), confidence=float(confidence))


@dataclass
class PathResult:
    name: str
    annotated: np.ndarray = field(repr=False)
    counts: dict[str, int]
    mean_conf: dict[str, float]
    detections: list[dict]
    preprocess_ms: float  # enhancement (CPU/OpenCV); 0 for the original path
    detect_ms: float  # wall time of predict(), device-synchronised (letterbox + inference + NMS)
    yolo_speed: dict[str, float]  # Ultralytics' own preprocess/inference/postprocess ms


@dataclass
class FrameComparison:
    index: int
    timestamp_ms: float
    input_hash: str
    paths: dict[str, PathResult]


def preprocessors(names=PATH_ORDER) -> dict[str, EnhancementConfig | None]:
    missing = [n for n in names if n != "original" and n not in PRESETS]
    if missing:
        raise ValueError(f"enhancement PRESETS에 없는 경로: {missing}")
    return {n: (None if n == "original" else PRESETS[n]) for n in names}


def _frame_hash(frame: np.ndarray) -> str:
    return hashlib.blake2b(np.ascontiguousarray(frame).tobytes(), digest_size=8).hexdigest()


def _collect(result, names: dict[int, str]) -> tuple[dict[str, int], dict[str, float], list[dict]]:
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return {}, {}, []
    cls_ids = boxes.cls.int().tolist()
    confs = boxes.conf.tolist()
    xyxy = boxes.xyxy.round().int().tolist()
    counts: Counter = Counter()
    conf_sum: Counter = Counter()
    detections = []
    for cid, conf, box in zip(cls_ids, confs, xyxy):
        name = names[cid]
        counts[name] += 1
        conf_sum[name] += conf
        detections.append({"class": name, "confidence": round(conf, 4), "xyxy": box})
    return dict(counts), {k: round(conf_sum[k] / counts[k], 4) for k in counts}, detections


def compare_frame(
    frame: np.ndarray,
    detector: PretrainedDetector,
    settings: DetectionSettings,
    configs: dict[str, EnhancementConfig | None],
    *,
    index: int = 0,
    timestamp_ms: float = 0.0,
    sequence_index: int | None = None,
) -> FrameComparison:
    """Run every path on the identical frame. Raises if a path changed the shared input."""
    if (settings.model, settings.device) != (detector.model_name, str(detector.device)):
        raise ValueError("DetectionSettings가 로드된 탐지기와 다릅니다.")
    before = _frame_hash(frame)
    shared = frame.copy()
    shared.setflags(write=False)  # a path that mutates the shared input fails loudly
    names = detector.model.names
    results: dict[str, PathResult] = {}
    # Rotate the execution order per frame so no path always runs first (cache warm-up bias);
    # results are returned in the canonical order given by ``configs``.
    order = list(configs.items())
    shift = (index if sequence_index is None else sequence_index) % len(order) if order else 0
    for name, cfg in order[shift:] + order[:shift]:
        t0 = time.perf_counter()
        processed = shared if cfg is None else enhance_frame(shared, cfg)
        pre_ms = (time.perf_counter() - t0) * 1000.0
        synchronize(detector.device)
        t1 = time.perf_counter()
        result = detector.predict(processed, confidence=settings.confidence, imgsz=settings.imgsz)[0]
        synchronize(detector.device)
        det_ms = (time.perf_counter() - t1) * 1000.0
        counts, mean_conf, detections = _collect(result, names)
        results[name] = PathResult(
            name=name,
            annotated=result.plot(),
            counts=counts,
            mean_conf=mean_conf,
            detections=detections,
            preprocess_ms=pre_ms,
            detect_ms=det_ms,
            yolo_speed={k: round(float(v), 3) for k, v in result.speed.items()},
        )
    if _frame_hash(shared) != before or _frame_hash(frame) != before:
        raise RuntimeError("비교 경로가 공유 입력 프레임을 변경했습니다.")
    results = {name: results[name] for name in configs}
    return FrameComparison(index=index, timestamp_ms=timestamp_ms, input_hash=before, paths=results)


def iter_comparison(
    video_path: str | Path,
    timeline: Timeline,
    detector: PretrainedDetector,
    settings: DetectionSettings,
    configs: dict[str, EnhancementConfig | None],
    *,
    start: int = 0,
    stride: int = 1,
    max_frames: int | None = None,
) -> Iterator[FrameComparison]:
    for sequence_index, (index, ts, frame) in enumerate(iter_timed_frames(video_path, timeline, start=start, stride=stride, max_frames=max_frames)):
        yield compare_frame(frame, detector, settings, configs, index=index, timestamp_ms=ts, sequence_index=sequence_index)


# --------------------------------------------------------------------------- summary
def _stats(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"first_ms": None, "steady_mean_ms": None, "steady_median_ms": None, "steady_max_ms": None}
    steady = values[1:] or values  # first frame may include lazy one-time setup
    return {
        "first_ms": round(values[0], 3),
        "steady_mean_ms": round(float(np.mean(steady)), 3),
        "steady_median_ms": round(float(np.median(steady)), 3),
        "steady_max_ms": round(float(np.max(steady)), 3),
    }


class ComparisonSummary:
    """Accumulates counts and timings per path without keeping frames in memory."""

    def __init__(self, names) -> None:
        self.names = list(names)
        self.frames = 0
        self.totals = {n: Counter() for n in self.names}
        self._conf_sum = {n: Counter() for n in self.names}
        self.pre = {n: [] for n in self.names}
        self.detect = {n: [] for n in self.names}
        self.records: list[dict] = []

    def add(self, fc: FrameComparison, keep_boxes: bool = False) -> None:
        self.frames += 1
        row = {"frame_index": fc.index, "timestamp_ms": round(fc.timestamp_ms, 3), "input_hash": fc.input_hash, "paths": {}}
        for n, pr in fc.paths.items():
            self.totals[n].update(pr.counts)
            for cls, mc in pr.mean_conf.items():
                self._conf_sum[n][cls] += mc * pr.counts[cls]
            self.pre[n].append(pr.preprocess_ms)
            self.detect[n].append(pr.detect_ms)
            entry = {
                "counts": pr.counts,
                "mean_confidence": pr.mean_conf,
                "preprocess_ms": round(pr.preprocess_ms, 3),
                "detect_ms": round(pr.detect_ms, 3),
                "yolo_speed_ms": pr.yolo_speed,
            }
            if keep_boxes:
                entry["detections"] = pr.detections
            row["paths"][n] = entry
        self.records.append(row)

    def per_path(self) -> dict[str, dict]:
        out = {}
        for n in self.names:
            total = sum(self.totals[n].values())
            out[n] = {
                "total_detections": total,
                "class_detections": dict(self.totals[n]),
                "class_mean_confidence": {
                    c: round(self._conf_sum[n][c] / k, 4) for c, k in self.totals[n].items()
                },
                "preprocess": _stats(self.pre[n]),
                "detect": _stats(self.detect[n]),
            }
        return out


# --------------------------------------------------------------------------- saving
def unique_path(directory: Path, stem: str, suffix: str) -> Path:
    """Return a path that does not exist yet; never reuses or overwrites a file."""
    directory.mkdir(parents=True, exist_ok=True)
    candidate = directory / f"{stem}{suffix}"
    n = 1
    while candidate.exists():
        candidate = directory / f"{stem}_{n}{suffix}"
        n += 1
    return candidate


def save_report(
    directory: Path,
    stem: str,
    *,
    settings: DetectionSettings,
    video_meta: dict,
    run_meta: dict,
    detector_info: dict,
    summary: ComparisonSummary,
) -> tuple[Path, Path]:
    """Write report JSON and per-frame CSV (new files only)."""
    json_path = unique_path(directory, stem, ".json")
    csv_path = json_path.with_suffix(".csv")
    if csv_path.exists():
        raise FileExistsError(csv_path)
    payload = {
        "note": "탐지 수는 누적 탐지 횟수이며 고유 객체 수가 아닙니다. 정답 라벨이 없으므로 탐지 수·신뢰도 변화는 정확도 지표가 아닙니다.",
        "detection_settings": asdict(settings),
        "detector": detector_info,
        "video": video_meta,
        "run": run_meta,
        "summary": summary.per_path(),
        "frames": summary.records,
    }
    with open(json_path, "x", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=1)
    with open(csv_path, "x", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame_index", "timestamp_ms", "path", "total_detections", "class_counts_json",
                    "preprocess_ms", "detect_ms", "yolo_preprocess_ms", "yolo_inference_ms", "yolo_postprocess_ms"])
        for rec in summary.records:
            for n, e in rec["paths"].items():
                sp = e["yolo_speed_ms"]
                w.writerow([rec["frame_index"], rec["timestamp_ms"], n, sum(e["counts"].values()),
                            json.dumps(e["counts"], ensure_ascii=False), e["preprocess_ms"], e["detect_ms"],
                            sp.get("preprocess"), sp.get("inference"), sp.get("postprocess")])
    return json_path, csv_path


# --------------------------------------------------------------------------- video export
def compose_panels(fc: FrameComparison, panel_width: int = 640) -> np.ndarray:
    """Side-by-side annotated frames with a label bar; dimensions are even for mp4.

    With more than three paths the panels shrink so the canvas stays at most ~1920 px wide.
    """
    panel_width = min(panel_width, max(2, (1920 // max(len(fc.paths), 1)) // 2 * 2))
    panels = []
    for name, pr in fc.paths.items():
        img = pr.annotated
        h, w = img.shape[:2]
        ph = max(2, int(round(h * panel_width / w / 2)) * 2)
        img = cv2.resize(img, (panel_width, ph), interpolation=cv2.INTER_AREA)
        bar = np.full((34, panel_width, 3), 24, np.uint8)
        label = f"{name} | det {sum(pr.counts.values())} | t={fc.timestamp_ms / 1000:.2f}s"
        cv2.putText(bar, label, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        panels.append(np.vstack((bar, img)))
    return np.hstack(panels)


class CompareVideoWriter:
    """mp4 writer that deletes its partial file if the run fails. Never overwrites."""

    def __init__(self, path: Path, fps: float) -> None:
        if path.exists():
            raise FileExistsError(path)
        self.path = path
        self.fps = fps
        self._writer: cv2.VideoWriter | None = None
        self._ok = False

    def write(self, fc: FrameComparison) -> None:
        canvas = compose_panels(fc)
        if self._writer is None:
            h, w = canvas.shape[:2]
            self._writer = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"mp4v"), max(self.fps, 1.0), (w, h))
            if not self._writer.isOpened():
                raise RuntimeError("비교 영상 파일을 만들 수 없습니다.")
        self._writer.write(canvas)

    def close(self, success: bool) -> None:
        if self._writer is not None:
            self._writer.release()
            self._writer = None
        if not success:
            self.path.unlink(missing_ok=True)
        self._ok = success

    def __enter__(self) -> "CompareVideoWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close(success=exc_type is None)


# --------------------------------------------------------------------------- local samples
def list_local_samples(base: Path) -> list[Path]:
    """Video files directly inside ``base`` (no recursion), resolved and confined to ``base``."""
    base = base.resolve()
    if not base.is_dir():
        return []
    out = []
    for p in sorted(base.iterdir()):
        if p.suffix.lower() in VIDEO_SUFFIXES and p.is_file() and p.resolve().parent == base:
            out.append(p.resolve())
    return out


def resolve_local_sample(base: Path, name: str) -> Path:
    """Map a user-chosen file name to a real file inside ``base`` or raise ValueError."""
    base = base.resolve()
    if Path(name).name != name:
        raise ValueError("폴더 경로가 포함된 이름은 허용되지 않습니다.")
    candidate = (base / name).resolve()
    if candidate.parent != base:
        raise ValueError("선택한 파일이 허용된 폴더 밖에 있습니다.")
    if candidate.suffix.lower() not in VIDEO_SUFFIXES or not candidate.is_file():
        raise ValueError("지원하지 않는 형식이거나 파일이 없습니다.")
    return candidate
