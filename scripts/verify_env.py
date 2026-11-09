from __future__ import annotations

import json
import platform
import sys

import cv2
import numpy as np
import streamlit
import torch
import ultralytics

from dashcam_cv.device import device_summary
from dashcam_cv.enhancement import enhance_frame


def main() -> None:
    test_frame = np.full((64, 96, 3), 80, dtype=np.uint8)
    enhanced = enhance_frame(test_frame)
    assert enhanced.shape == test_frame.shape

    device = torch.device(device_summary()["selected"])
    result = (torch.ones(4, device=device) * 2).cpu().tolist()
    assert result == [2.0, 2.0, 2.0, 2.0]

    print(json.dumps({
        "status": "ok",
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "opencv": cv2.__version__,
        "streamlit": streamlit.__version__,
        "ultralytics": ultralytics.__version__,
        "device": device_summary(),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

