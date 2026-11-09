"""Frame-by-frame video detection built on the pretrained detector.

Enhancement is injected as an optional callable so this module does not depend on
(or modify) ``enhancement.py``; the caller decides whether to enhance each frame.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator

import cv2
import numpy as np

from .detector import PretrainedDetector

FrameFn = Callable[[np.ndarray], np.ndarray]


@dataclass
class VideoInfo:
    width: int
    height: int
    fps: float
    frame_count: int  # 0 when the container does not report it


@dataclass
class FrameResult:
    index: int
    annotated: np.ndarray  # BGR frame with boxes drawn
    counts: dict[str, int]  # class name -> detections in this frame
    inference_ms: float


def probe_video(path: str | Path) -> VideoInfo:
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError(f"영상을 열 수 없습니다: {path}")
        return VideoInfo(
            width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            fps=float(cap.get(cv2.CAP_PROP_FPS)) or 30.0,
            frame_count=max(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), 0),
        )
    finally:
        cap.release()


@dataclass
class Timeline:
    """Per-frame presentation times from a full decode pass.

    ``CAP_PROP_FRAME_COUNT`` and ``frame_count / fps`` are unreliable for variable-frame-rate
    (VFR) files, so duration, frame count and VFR detection come from the decoded timestamps.
    """

    timestamps_ms: np.ndarray
    nominal_fps: float
    container_frame_count: int
    timestamps_reliable: bool = True

    @property
    def frame_count(self) -> int:
        return int(len(self.timestamps_ms))

    @property
    def _deltas(self) -> np.ndarray:
        return np.diff(self.timestamps_ms) if self.frame_count > 1 else np.array([0.0])

    @property
    def median_interval_ms(self) -> float:
        med = float(np.median(self._deltas))
        return med if med > 0 else (1000.0 / self.nominal_fps if self.nominal_fps > 0 else 33.3)

    @property
    def duration_s(self) -> float:
        if self.frame_count == 0:
            return 0.0
        return float(self.timestamps_ms[-1] - self.timestamps_ms[0] + self.median_interval_ms) / 1000.0

    @property
    def avg_fps(self) -> float:
        return self.frame_count / self.duration_s if self.duration_s > 0 else 0.0

    @property
    def is_vfr(self) -> bool:
        d = self._deltas
        return bool(self.frame_count > 2 and (d.max() - d.min()) > 0.5 * self.median_interval_ms)


def scan_timeline(path: str | Path) -> Timeline:
    """Decode every frame once (grab only) and record each frame's timestamp."""
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError(f"영상을 열 수 없습니다: {path}")
        nominal = float(cap.get(cv2.CAP_PROP_FPS)) or 0.0
        container_count = max(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), 0)
        stamps: list[float] = []
        while cap.grab():
            stamps.append(float(cap.get(cv2.CAP_PROP_POS_MSEC)))
    finally:
        cap.release()
    if not stamps:
        raise ValueError("디코딩 가능한 프레임이 없습니다.")
    arr = np.asarray(stamps, dtype=np.float64)
    reliable = bool(len(arr) < 2 or np.all(np.diff(arr) > 0))
    if not reliable:  # codec gave no usable timestamps; fall back to nominal fps and say so
        step = 1000.0 / (nominal or 30.0)
        arr = np.arange(len(arr), dtype=np.float64) * step
    return Timeline(arr, nominal, container_count, reliable)


def iter_timed_frames(
    path: str | Path,
    timeline: Timeline,
    *,
    start: int = 0,
    stride: int = 1,
    max_frames: int | None = None,
) -> Iterator[tuple[int, float, np.ndarray]]:
    """Yield (decoded_frame_index, timestamp_ms, BGR frame) for every ``stride``-th frame from ``start``.

    Indices are positions in the decoded sequence (same indexing as ``timeline``), so results from
    different processing paths can be matched by index or timestamp. The capture is always
    released, including when the consumer stops early or an error is raised.
    """
    if stride < 1:
        raise ValueError("stride must be >= 1")
    if not 0 <= start < timeline.frame_count:
        raise ValueError("start frame is outside the video")
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError(f"영상을 열 수 없습니다: {path}")
        index = 0
        # Constant-frame-rate files can seek; verify, otherwise decode sequentially.
        if start > 0 and not timeline.is_vfr:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start)
            ok, frame = cap.read()
            if ok and abs(cap.get(cv2.CAP_PROP_POS_MSEC) - timeline.timestamps_ms[start]) < timeline.median_interval_ms / 2:
                index = start
                pending = frame
            else:
                cap.release()
                cap = cv2.VideoCapture(str(path))
                pending = None
        else:
            pending = None
        emitted = 0
        while index < timeline.frame_count:
            if index < start:
                if not cap.grab():
                    break
                index += 1
                continue
            if pending is not None:
                ok, frame, pending = True, pending, None
            else:
                ok, frame = cap.read()
            if not ok:
                break
            if (index - start) % stride == 0:
                yield index, float(timeline.timestamps_ms[index]), frame
                emitted += 1
                if max_frames is not None and emitted >= max_frames:
                    break
            index += 1
    finally:
        cap.release()


def read_frame_at(path: str | Path, timeline: Timeline, index: int) -> tuple[float, np.ndarray]:
    """Return (timestamp_ms, frame) for one decoded-frame index."""
    for idx, ts, frame in iter_timed_frames(path, timeline, start=index, max_frames=1):
        return ts, frame
    raise ValueError(f"프레임 {index}을(를) 읽을 수 없습니다.")


def read_frames(path: str | Path, stride: int = 1, max_frames: int | None = None) -> Iterator[tuple[int, np.ndarray]]:
    """Yield (frame_index, BGR frame), keeping every ``stride``-th frame."""
    if stride < 1:
        raise ValueError("stride must be >= 1")
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"영상을 열 수 없습니다: {path}")
    try:
        index = emitted = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if index % stride == 0:
                yield index, frame
                emitted += 1
                if max_frames is not None and emitted >= max_frames:
                    break
            index += 1
    finally:
        cap.release()


def _count_classes(result, names: dict[int, str]) -> dict[str, int]:
    if result.boxes is None or len(result.boxes) == 0:
        return {}
    class_ids = result.boxes.cls.int().tolist()
    return dict(Counter(names[i] for i in class_ids))


def detect_video(
    path: str | Path,
    detector: PretrainedDetector,
    *,
    confidence: float = 0.25,
    stride: int = 1,
    max_frames: int | None = None,
    preprocess: FrameFn | None = None,
    output_path: str | Path | None = None,
) -> Iterator[FrameResult]:
    """Run detection on each sampled frame and yield results as they are produced.

    If ``output_path`` is given, annotated frames are also written to an mp4 file
    (at ``fps / stride`` so playback speed matches the original).
    """
    info = probe_video(path)
    writer = None
    try:
        for index, frame in read_frames(path, stride, max_frames):
            if preprocess is not None:
                frame = preprocess(frame)
            result = detector.predict(frame, confidence=confidence)[0]
            annotated = result.plot()
            if output_path is not None and writer is None:
                h, w = annotated.shape[:2]
                writer = cv2.VideoWriter(
                    str(output_path),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    max(info.fps / stride, 1.0),
                    (w, h),
                )
                if not writer.isOpened():
                    raise RuntimeError("결과 영상 파일을 만들 수 없습니다.")
            if writer is not None:
                writer.write(annotated)
            yield FrameResult(
                index=index,
                annotated=annotated,
                counts=_count_classes(result, detector.model.names),
                inference_ms=float(result.speed.get("inference", 0.0)),
            )
    finally:
        if writer is not None:
            writer.release()


class RunningSummary:
    """Accumulates per-frame stats without keeping the frames in memory."""

    def __init__(self) -> None:
        self.frames = 0
        self.totals: Counter = Counter()
        self.peak_per_frame: Counter = Counter()
        self._inference_ms = 0.0

    def add(self, result: FrameResult) -> None:
        self.frames += 1
        self.totals.update(result.counts)
        for name, n in result.counts.items():
            self.peak_per_frame[name] = max(self.peak_per_frame[name], n)
        self._inference_ms += result.inference_ms

    @property
    def avg_inference_ms(self) -> float:
        return self._inference_ms / self.frames if self.frames else 0.0
