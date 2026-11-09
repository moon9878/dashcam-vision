"""Fixed-threshold object-level precision/recall, not mAP or unique vehicle counts."""
from __future__ import annotations

TARGET_CLASSES = ("person", "bicycle", "car", "motorcycle", "bus", "truck")


def iou(a, b):
    overlap = max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))
    area_a = max(0, a[2]-a[0]) * max(0, a[3]-a[1])
    area_b = max(0, b[2]-b[0]) * max(0, b[3]-b[1])
    union = area_a + area_b - overlap
    return overlap / union if union else 0.0


def validate_boxes(boxes, width, height):
    import math
    for box in boxes:
        if box.get("class") not in TARGET_CLASSES:
            raise ValueError("Unsupported target class")
        coords = box.get("xyxy", [])
        if len(coords) != 4 or not all(isinstance(x, (int, float)) and math.isfinite(x) for x in coords):
            raise ValueError("Box requires four finite pixel coordinates")
        x1, y1, x2, y2 = coords
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            raise ValueError("Box is empty or outside the image")


def score_frame(truth, predictions, threshold=.5):
    if not 0 < threshold <= 1:
        raise ValueError("IoU threshold must be in (0,1]")
    scores = {}
    for name in TARGET_CLASSES:
        gt = [b["xyxy"] for b in truth if b["class"] == name]
        pred = sorted((b for b in predictions if b["class"] == name),
                      key=lambda b: b["confidence"], reverse=True)
        used = set()
        tp = 0
        for p in pred:
            candidates = [(iou(p["xyxy"], b), i) for i, b in enumerate(gt) if i not in used]
            overlap, match = max(candidates, default=(0, -1))
            if match >= 0 and overlap >= threshold:
                tp += 1
                used.add(match)
        scores[name] = {"tp": tp, "fp": len(pred)-tp, "fn": len(gt)-tp}
    return scores


def metrics(tp, fp, fn):
    return {"tp": tp, "fp": fp, "fn": fn,
            "precision": tp/(tp+fp) if tp+fp else None,
            "recall": tp/(tp+fn) if tp+fn else None,
            "f1": 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None}
