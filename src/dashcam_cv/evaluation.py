"""Fixed-threshold object-level precision/recall, not mAP or unique vehicle counts."""
from __future__ import annotations

import math

TARGET_CLASSES = ("person", "bicycle", "car", "motorcycle", "bus", "truck")


def iou(a, b):
    overlap = max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))
    area_a = max(0, a[2]-a[0]) * max(0, a[3]-a[1])
    area_b = max(0, b[2]-b[0]) * max(0, b[3]-b[1])
    union = area_a + area_b - overlap
    return overlap / union if union else 0.0


def _is_number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def validate_boxes(boxes, width, height):
    """Ground-truth boxes must be finite, non-empty and fully inside the image."""
    for box in boxes:
        if box.get("class") not in TARGET_CLASSES:
            raise ValueError("Unsupported target class")
        coords = box.get("xyxy", [])
        if len(coords) != 4 or not all(_is_number(x) for x in coords):
            raise ValueError("Box requires four finite pixel coordinates")
        x1, y1, x2, y2 = coords
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            raise ValueError("Box is empty or outside the image")


def clip_box(xyxy, width, height):
    """Clip a (possibly truncated) predicted box to the image; may return an empty box."""
    x1, y1, x2, y2 = xyxy
    return [max(0, min(width, x1)), max(0, min(height, y1)), max(0, min(width, x2)), max(0, min(height, y2))]


def match_frame(truth, predictions, threshold=.5, size=None):
    """One-to-one matching per class, by descending confidence (ties keep input order).

    Returns ``{class: {"tp": [(pred_index, truth_index, iou)], "fp": [pred_index], "fn": [truth_index]}}``
    where indices point into the original ``predictions`` / ``truth`` lists. A prediction matches only a
    truth box of the same class with IoU >= threshold that no better prediction already took; extra
    (duplicate) predictions are false positives and unmatched truth boxes are misses (false negatives).
    ``size=(width, height)`` clips predicted boxes to the image before matching.
    """
    if not 0 < threshold <= 1:
        raise ValueError("IoU threshold must be in (0,1]")
    result = {}
    for name in TARGET_CLASSES:
        gt = [(i, b["xyxy"]) for i, b in enumerate(truth) if b["class"] == name]
        pred = sorted(((i, b) for i, b in enumerate(predictions) if b["class"] == name),
                      key=lambda ib: (-ib[1]["confidence"], ib[0]))
        used = set()
        tp, fp = [], []
        for pi, p in pred:
            box = clip_box(p["xyxy"], *size) if size else p["xyxy"]
            candidates = [(iou(box, gb), gi) for gi, gb in gt if gi not in used]
            overlap, match = max(candidates, default=(0, -1))
            if match >= 0 and overlap >= threshold:
                tp.append((pi, match, overlap))
                used.add(match)
            else:
                fp.append(pi)
        result[name] = {"tp": tp, "fp": fp, "fn": [gi for gi, _ in gt if gi not in used]}
    return result


def score_frame(truth, predictions, threshold=.5, size=None):
    matched = match_frame(truth, predictions, threshold, size)
    return {name: {"tp": len(m["tp"]), "fp": len(m["fp"]), "fn": len(m["fn"])} for name, m in matched.items()}


def metrics(tp, fp, fn):
    return {"tp": tp, "fp": fp, "fn": fn,
            "precision": tp/(tp+fp) if tp+fp else None,
            "recall": tp/(tp+fn) if tp+fn else None,
            "f1": 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None}
