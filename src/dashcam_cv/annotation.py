"""Model proposals are editable drafts, never automatically reviewed ground truth."""
import hashlib
from pathlib import Path

import cv2
import numpy as np

from .evaluation import TARGET_CLASSES, validate_boxes


def suggest_boxes(path, detector, confidence=.25, imgsz=640):
    path = Path(path)
    raw = path.read_bytes()
    frame = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("이미지를 읽을 수 없습니다.")
    result = detector.predict(frame, confidence=confidence, imgsz=imgsz)[0]
    proposals = []
    if result.boxes is not None:
        for cid, conf, xyxy in zip(result.boxes.cls.int().tolist(), result.boxes.conf.tolist(), result.boxes.xyxy.tolist()):
            name = detector.model.names[cid]
            if name not in TARGET_CLASSES:
                continue
            x1, y1, x2, y2 = xyxy
            coords = [max(0, min(frame.shape[1], round(x1))), max(0, min(frame.shape[0], round(y1))),
                      max(0, min(frame.shape[1], round(x2))), max(0, min(frame.shape[0], round(y2)))]
            if coords[0] < coords[2] and coords[1] < coords[3]:
                proposals.append({"class": name, "xyxy": coords, "confidence": round(float(conf), 4)})
    validate_boxes(proposals, frame.shape[1], frame.shape[0])
    return {"boxes": proposals, "reviewed": False, "origin": "yolo_proposal",
            "proposal_model": detector.model_name, "proposal_confidence": confidence,
            "proposal_imgsz": imgsz, "proposal_image_sha256": hashlib.sha256(raw).hexdigest()}
