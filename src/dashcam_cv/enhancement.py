"""Conservative, deterministic enhancement for low-quality dashcam frames."""

from __future__ import annotations

import cv2
import numpy as np


def enhance_frame(frame_bgr: np.ndarray) -> np.ndarray:
    """Denoise and improve local contrast without a trained enhancement model."""
    if frame_bgr is None or frame_bgr.size == 0:
        raise ValueError("Input frame is empty")

    denoised = cv2.fastNlMeansDenoisingColored(frame_bgr, None, 3, 3, 7, 21)
    lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
    lightness, channel_a, channel_b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced_lightness = clahe.apply(lightness)
    enhanced_lab = cv2.merge((enhanced_lightness, channel_a, channel_b))
    return cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2BGR)

