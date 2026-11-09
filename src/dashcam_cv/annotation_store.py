"""Safe storage and navigation rules for ground-truth annotations (no UI code here).

Rules enforced here, independent of the Streamlit screen:

* A label is *human-confirmed* only when ``reviewed`` is true and it was not produced by AI review.
  AI-reviewed labels stay ``ai_reference`` and are never promoted automatically.
* ``reviewed=false`` frames are *unconfirmed*; they are never auto-approved or silently dropped.
* Every save first writes a timestamped backup, takes a lock, re-reads the file and refuses to write
  if the frame changed on disk since the screen loaded it (optimistic revision check).
* Editing an already human-confirmed frame needs an explicit ``allow_human_overwrite``.
* Unsaved edits live in a separate ``drafts.json`` and never count as reviewed ground truth.
* There is intentionally no "reset all" or bulk-overwrite function.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from .evaluation import validate_boxes

HUMAN = "human"
AI_REFERENCE = "ai_reference"
UNCONFIRMED = "unconfirmed"
STATE_LABELS = {HUMAN: "사용자 확인", AI_REFERENCE: "AI 참고 (사람 미확인)", UNCONFIRMED: "미확인"}
STATE_ICONS = {HUMAN: "✅", AI_REFERENCE: "🤖", UNCONFIRMED: "⬜"}
FILTERS = {
    "미확인 (재확인 필요)": (UNCONFIRMED,),
    "AI 참고 라벨": (AI_REFERENCE,),
    "사용자 확인": (HUMAN,),
    "모든 프레임": (UNCONFIRMED, AI_REFERENCE, HUMAN),
}


# Labeling rule decided by the user: label EVERY visible target object, including small distant ones.
# Records saved before this rule existed carry no ``label_protocol`` and are flagged for re-check.
LABEL_PROTOCOL = "all_visible_v1"
LABEL_PROTOCOL_TEXT = "보이는 모든 대상(car/bus/truck/person/bicycle/motorcycle)을 크기와 거리에 상관없이 라벨링"


def protocol_status(item: dict) -> str:
    """'current' (saved under the all-visible rule), 'legacy' (earlier, laxer rule) or 'n/a' (not confirmed yet)."""
    if not item.get("reviewed"):
        return "n/a"
    return "current" if item.get("label_protocol") == LABEL_PROTOCOL else "legacy"


class SaveConflict(RuntimeError):
    """The frame on disk changed after the screen loaded it."""


class OverwriteNotAllowed(PermissionError):
    """A human-confirmed frame needs an explicit overwrite confirmation."""


# --------------------------------------------------------------------------- state
def label_state(item: dict) -> str:
    if not item.get("reviewed"):
        return UNCONFIRMED
    if item.get("annotation_method") == "ai_visual_review" or item.get("human_verified") is False:
        return AI_REFERENCE
    return HUMAN


def provenance_text(item: dict) -> str:
    """Who/what produced the current label, in plain words."""
    state = label_state(item)
    method = item.get("annotation_method")
    if state == HUMAN:
        if method == "model_assisted_human_review":
            return "사용자가 확인·저장 (YOLO 제안 보조)"
        if method == "manual_review":
            return "사용자가 직접 확인·저장"
        return "사용자가 확인·저장 (이전 형식 기록: 작성 방법 정보 없음)"
    if state == AI_REFERENCE:
        return "AI가 육안 검토한 참고 라벨 — 사람이 확인하지 않았습니다"
    if item.get("review_status") == "needs_human_review":
        return "AI 검토 초안(박스 포함) — 사람의 재확인이 필요합니다"
    return "아직 확인하지 않았습니다 (빈 박스는 '객체 없음'이 아닙니다)"


def counts(images: list[dict]) -> dict[str, int]:
    out = {HUMAN: 0, AI_REFERENCE: 0, UNCONFIRMED: 0}
    for item in images:
        out[label_state(item)] += 1
    out["total"] = len(images)
    return out


def record_revision(item: dict) -> str:
    """Fingerprint of everything a save may change; used for conflict detection."""
    payload = {k: item.get(k) for k in ("boxes", "reviewed", "review_status", "annotation_method", "human_verified", "label_protocol")}
    return hashlib.blake2b(json.dumps(payload, sort_keys=True).encode(), digest_size=8).hexdigest()


def boxes_equal(a: list[dict], b: list[dict]) -> bool:
    def norm(boxes):
        return sorted((x["class"], tuple(round(float(v)) for v in x["xyxy"])) for x in boxes)

    return norm(a) == norm(b)


# --------------------------------------------------------------------------- navigation
def filtered_ids(images: list[dict], filter_name: str) -> list[str]:
    wanted = FILTERS[filter_name]
    return [i["id"] for i in images if label_state(i) in wanted]


def step(ids: list[str], current: str | None, delta: int) -> str | None:
    """Previous/next id inside ``ids`` without wrapping; None if there is nothing to move to."""
    if not ids:
        return None
    if current not in ids:
        return ids[0] if delta > 0 else ids[-1]
    pos = ids.index(current) + delta
    return ids[pos] if 0 <= pos < len(ids) else None


def next_unconfirmed(images: list[dict], current: str | None) -> str | None:
    """Next unconfirmed frame after ``current`` in dataset order, wrapping once; None if none remain."""
    order = [i["id"] for i in images]
    start = order.index(current) + 1 if current in order else 0
    for k in range(len(order)):
        cand = images[(start + k) % len(order)]
        if label_state(cand) == UNCONFIRMED and cand["id"] != current:
            return cand["id"]
    return None


def nearest_remaining(images: list[dict], ids: list[str], gone: str) -> str | None:
    """After ``gone`` left a filtered list, the closest following (else preceding) id still in ``ids``."""
    order = [i["id"] for i in images]
    if gone not in order:
        return ids[0] if ids else None
    pos = order.index(gone)
    for cand in order[pos + 1:] + order[:pos][::-1]:
        if cand in ids:
            return cand
    return None


# --------------------------------------------------------------------------- files
def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")


@contextmanager
def file_lock(path: Path, timeout: float = 10.0, stale_after: float = 60.0):
    """Exclusive lock via an O_EXCL lock file (works across processes on Windows and POSIX)."""
    lock = path.with_name(path.name + ".lock")
    deadline = time.monotonic() + timeout
    fd = None
    while fd is None:
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, f"{os.getpid()} {time.time()}".encode())
        except FileExistsError:
            try:
                if time.time() - lock.stat().st_mtime > stale_after:
                    lock.unlink(missing_ok=True)  # crashed writer left it behind
                    continue
            except FileNotFoundError:
                continue
            if time.monotonic() > deadline:
                raise TimeoutError("정답 파일이 다른 곳에서 저장 중입니다. 잠시 후 다시 시도하세요.")
            time.sleep(0.05)
    try:
        yield
    finally:
        os.close(fd)
        lock.unlink(missing_ok=True)


def load(dataset: Path) -> dict:
    return json.loads((dataset / "annotations.json").read_text(encoding="utf-8"))


def _atomic_write_json(path: Path, payload: dict) -> None:
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{time.time_ns()}.tmp")
    with open(tmp, "x", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def backup(dataset: Path) -> Path:
    """Copy annotations.json to annotation_backups/ before any change. Never overwrites a backup."""
    src = dataset / "annotations.json"
    folder = dataset / "annotation_backups"
    folder.mkdir(exist_ok=True)
    dest = folder / f"annotations_{_now()}.json"
    with open(src, "rb") as r, open(dest, "xb") as w:
        w.write(r.read())
    return dest


def save_frame(
    dataset: Path,
    item_id: str,
    boxes: list[dict],
    *,
    expected_revision: str,
    proposal_meta: dict | None = None,
    allow_human_overwrite: bool = False,
) -> tuple[dict, Path]:
    """Confirm ``boxes`` as the human-reviewed label for one frame. Returns (record, backup path)."""
    annotation_path = dataset / "annotations.json"
    with file_lock(annotation_path):
        latest = load(dataset)
        record = next((i for i in latest["images"] if i["id"] == item_id), None)
        if record is None:
            raise KeyError(f"unknown frame {item_id}")
        validate_boxes(boxes, record["width"], record["height"])
        if record_revision(record) != expected_revision:
            raise SaveConflict("이 프레임이 화면을 연 뒤 다른 곳에서 변경되었습니다. 새로 고침해 현재 상태를 확인한 뒤 다시 저장하세요.")
        if label_state(record) == HUMAN and not allow_human_overwrite:
            raise OverwriteNotAllowed("사용자가 이미 확인한 프레임입니다. 수정하려면 '확인된 정답 수정 허용'을 선택하세요.")
        saved_backup = backup(dataset)
        previous = record.get("annotation_method")
        record["boxes"] = [{k: v for k, v in b.items() if k in ("class", "xyxy", "confidence")} for b in boxes]
        record["reviewed"] = True
        record["human_verified"] = True
        record["review_status"] = "human_confirmed"
        if proposal_meta:
            record["annotation_method"] = "model_assisted_human_review"
            record["proposal_metadata"] = proposal_meta
        elif previous == "ai_visual_review" or record.get("proposal_metadata"):
            record["annotation_method"] = "model_assisted_human_review"
        else:
            record["annotation_method"] = "manual_review"
        record["label_protocol"] = LABEL_PROTOCOL
        record["last_saved_utc"] = _now()
        _atomic_write_json(annotation_path, latest)
    return record, saved_backup


# --------------------------------------------------------------------------- drafts
def _drafts_path(dataset: Path) -> Path:
    return dataset / "drafts.json"


def load_drafts(dataset: Path) -> dict:
    path = _drafts_path(dataset)
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8")).get("drafts", {})
    except (OSError, json.JSONDecodeError):
        return {}


def save_draft(dataset: Path, item_id: str, boxes: list[dict], base_revision: str, origin: str, extra: dict | None = None) -> None:
    """Keep unsaved edits so navigating away never loses them. A draft is never ground truth."""
    path = _drafts_path(dataset)
    with file_lock(path):
        drafts = load_drafts(dataset)
        drafts[item_id] = {"boxes": boxes, "base_revision": base_revision, "origin": origin,
                           "saved_utc": _now(), "note": "초안: 정답으로 확정되지 않았습니다", **(extra or {})}
        _atomic_write_json(path, {"drafts": drafts})


def discard_draft(dataset: Path, item_id: str) -> bool:
    path = _drafts_path(dataset)
    if not path.is_file():
        return False
    with file_lock(path):
        drafts = load_drafts(dataset)
        if item_id not in drafts:
            return False
        del drafts[item_id]
        _atomic_write_json(path, {"drafts": drafts})
    return True
