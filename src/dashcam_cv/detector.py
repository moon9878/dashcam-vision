"""Inference-only wrapper around an Ultralytics pretrained detector."""

from __future__ import annotations

from ultralytics import YOLO

from .device import select_device


class PretrainedDetector:
    """Run prediction with downloaded pretrained weights; no training methods exposed."""

    def __init__(self, model_name: str = "yolo11n.pt") -> None:
        self.device = select_device()
        self.model = YOLO(model_name)

    def predict(self, source, confidence: float = 0.25):
        return self.model.predict(
            source=source,
            conf=confidence,
            device=str(self.device),
            verbose=False,
        )

