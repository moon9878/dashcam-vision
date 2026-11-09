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
