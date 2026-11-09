"""Conservative, deterministic enhancement for low-quality dashcam frames."""

from __future__ import annotations

import cv2
import numpy as np
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class EnhancementConfig:
    denoise_strength: float = 3.0
    clahe_clip: float = 2.0
    gamma: float = 1.0
    blend: float = 1.0

    def __post_init__(self):
        limits = {"denoise_strength": (0, 20), "clahe_clip": (0, 10),
                  "gamma": (0.1, 5), "blend": (0, 1)}
        for name, (low, high) in limits.items():
            value = getattr(self, name)
            if not math.isfinite(value) or not low <= value <= high:
                raise ValueError(f"{name} must be between {low} and {high}")


PRESETS = {
    "balanced": EnhancementConfig(),
    "night": EnhancementConfig(4, 1.5, 1.4),
    "light": EnhancementConfig(0, 1.5, 1, 0.6),
    "off": EnhancementConfig(0, 0, 1, 0),
}


def enhance_frame(frame_bgr: np.ndarray, config: EnhancementConfig | None = None) -> np.ndarray:
    """Denoise and improve local contrast without a trained enhancement model."""
    if (not isinstance(frame_bgr, np.ndarray) or frame_bgr.dtype != np.uint8
            or frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3 or frame_bgr.size == 0):
        raise ValueError("Expected nonempty uint8 HxWx3 BGR image")
    cfg = config or PRESETS["balanced"]
    if cfg.blend == 0:
        return frame_bgr.copy()

    denoised = (cv2.fastNlMeansDenoisingColored(frame_bgr, None, cfg.denoise_strength,
                cfg.denoise_strength, 7, 21) if cfg.denoise_strength else frame_bgr.copy())
    lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
    lightness, channel_a, channel_b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=max(cfg.clahe_clip, 0.01), tileGridSize=(8, 8))
    enhanced_lightness = clahe.apply(lightness) if cfg.clahe_clip else lightness
    enhanced_lab = cv2.merge((enhanced_lightness, channel_a, channel_b))
    result = cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2BGR) if cfg.clahe_clip else denoised
    if cfg.gamma != 1:
        lut = np.round((np.arange(256) / 255.0) ** (1 / cfg.gamma) * 255).astype(np.uint8)
        result = cv2.LUT(result, lut)
    return cv2.addWeighted(frame_bgr, 1 - cfg.blend, result, cfg.blend, 0)

