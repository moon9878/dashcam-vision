"""Inference-only wrapper around an Ultralytics pretrained detector."""

from __future__ import annotations

import time

import numpy as np
import torch
from ultralytics import YOLO

from .device import select_device

DEFAULT_IMGSZ = 640
DEFAULT_MODEL = "yolo11n.pt"


def synchronize(device: torch.device) -> None:
    """Block until queued GPU work finishes so wall-clock timings are meaningful."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


class PretrainedDetector:
    """Run prediction with downloaded pretrained weights; no training methods exposed."""

    def __init__(self, model_name: str = DEFAULT_MODEL) -> None:
        started = time.perf_counter()
        self.model_name = model_name
        self.device = select_device()
        self.model = YOLO(model_name)
        synchronize(self.device)
        self.load_seconds = time.perf_counter() - started
        self.warmup_seconds: float | None = None

    def predict(self, source, confidence: float = 0.25, imgsz: int = DEFAULT_IMGSZ):
        return self.model.predict(
            source=source,
            conf=confidence,
            imgsz=imgsz,
            device=str(self.device),
            verbose=False,
        )

    def warmup(self, imgsz: int = DEFAULT_IMGSZ, runs: int = 2) -> float:
        """Run dummy inferences so one-time CUDA/cuDNN setup is not counted as per-frame cost."""
        dummy = np.zeros((imgsz, imgsz, 3), dtype=np.uint8)
        started = time.perf_counter()
        for _ in range(runs):
            self.predict(dummy, confidence=0.25, imgsz=imgsz)
        synchronize(self.device)
        self.warmup_seconds = time.perf_counter() - started
        return self.warmup_seconds

    def describe(self) -> dict[str, str | float | None]:
        return {
            "model": self.model_name,
            "device": str(self.device),
            "model_load_seconds": round(self.load_seconds, 3),
            "warmup_seconds": None if self.warmup_seconds is None else round(self.warmup_seconds, 3),
        }
