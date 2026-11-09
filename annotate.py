"""정답 확인 화면. 실행: streamlit run annotate.py -- --dataset PATH

저장·충돌 방지·백업·초안 규칙은 ``dashcam_cv.annotation_store``에 있습니다. 이 파일은 화면만 담당합니다.
"""
import argparse
import base64
import hashlib
import json
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

from dashcam_cv import annotation_store as store
from dashcam_cv import paths
from dashcam_cv.annotation import suggest_boxes
from dashcam_cv.detector import PretrainedDetector
from dashcam_cv.evaluation import validate_boxes

parser = argparse.ArgumentParser()
parser.add_argument("--dataset", type=Path, default=None, help="기본값: <데이터 루트>/output/evaluation_40")
parser.add_argument("--model", default="yolo11n.pt")
args, _unknown = parser.parse_known_args()
dataset = (args.dataset or paths.default_dataset()).resolve()
annotation_path = dataset / "annotations.json"

st.set_page_config(page_title="블랙박스 정답 확인", layout="wide")
st.title("평가용 정답 박스 확인")
st.info(f"**라벨링 기준:** {store.LABEL_PROTOCOL_TEXT}. 가려진 객체는 보이는 범위에 표시합니다. 모든 프레임에 같은 기준을 적용하세요.")

if not annotation_path.is_file():
    st.error(f"평가 이미지가 준비되지 않았습니다: {annotation_path}\n\n먼저 `python -m scripts.prepare_evaluation` 을 실행하거나 `--dataset` 경로를 확인하세요.")
    st.stop()

data = store.load(dataset)
images = data["images"]
by_id = {i["id"]: i for i in images}
dataset_id = hashlib.blake2b(str(annotation_path).encode(), digest_size=6).hexdigest()
ss = st.session_state

# ------------------------------------------------------------------ navigation (callbacks run before widgets)
def _go(target, show_all_if_hidden=False):
    if not target:
        return
    if show_all_if_hidden and target not in store.filtered_ids(store.load(dataset)["images"], ss.get("flt", "미확인 (재확인 필요)")):
        ss["flt"] = "모든 프레임"
    ss["frame_pick"] = target


def cb_prev():
    _go(store.step(ss.get("_ids", []), ss.get("frame_pick"), -1))


def cb_next():
    _go(store.step(ss.get("_ids", []), ss.get("frame_pick"), +1))


def cb_next_unconfirmed():
    _go(store.next_unconfirmed(store.load(dataset)["images"], ss.get("frame_pick")), show_all_if_hidden=True)


if ss.get("_goto"):  # set by a save; applied before the selectbox exists
    _go(ss.pop("_goto"), show_all_if_hidden=True)

# ------------------------------------------------------------------ sidebar: progress and filter
c = store.counts(images)
with st.sidebar:
    st.subheader("진행 현황")
    st.progress(c[store.HUMAN] / c["total"], text=f"사용자 확인 {c[store.HUMAN]}/{c['total']}")
    st.progress((c[store.HUMAN] + c[store.AI_REFERENCE]) / c["total"], text=f"AI 참고 포함 {c[store.HUMAN] + c[store.AI_REFERENCE]}/{c['total']}")
    m1, m2, m3 = st.columns(3)
    m1.metric("사용자 확인", c[store.HUMAN])
    m2.metric("AI 참고", c[store.AI_REFERENCE])
    m3.metric("미확인", c[store.UNCONFIRMED])
    new_rule = sum(1 for i in images if store.label_state(i) == store.HUMAN and store.protocol_status(i) == "current")
    st.caption(f"새 기준(모든 대상 라벨링)으로 확인: {new_rule}/{c[store.HUMAN]}장 (사용자 확인 중)")
    st.caption("AI 참고 라벨은 사람이 확인한 정답이 아닙니다. 미확인 프레임은 자동 승인되거나 평가에서 조용히 제외되지 않습니다.")
    flt = st.radio("보기 필터", list(store.FILTERS), key="flt", index=0)
    st.divider()
    st.caption(f"정답 파일: {annotation_path}")
    st.caption(f"자동 백업 폴더: {dataset / 'annotation_backups'}")
    st.caption(f"데이터 루트: {paths.data_root()} ({paths.describe()['source']})")

ids = store.filtered_ids(images, flt)
ss["_ids"] = ids
if not ids:
    st.success(f"'{flt}'에 해당하는 프레임이 없습니다. 필터를 '모든 프레임'으로 바꿔 보세요.")
    st.stop()
if ss.get("frame_pick") not in ids:
    ss["frame_pick"] = store.nearest_remaining(images, ids, ss.get("_last_id", "")) or ids[0]


def fmt(i):
    it = by_id[i]
    return f"{store.STATE_ICONS[store.label_state(it)]} {images.index(it) + 1}. {i}"


nav = st.columns([1, 1, 1, 4])
nav[0].button("◀ 이전", on_click=cb_prev, disabled=store.step(ids, ss["frame_pick"], -1) is None, width="stretch")
nav[1].button("다음 ▶", on_click=cb_next, disabled=store.step(ids, ss["frame_pick"], +1) is None, width="stretch")
nav[2].button("⏭ 다음 미확인", on_click=cb_next_unconfirmed, disabled=c[store.UNCONFIRMED] == 0, width="stretch")
nav[3].selectbox(f"프레임 ({flt}: {len(ids)}개)", ids, key="frame_pick", format_func=fmt)

item_id = ss["frame_pick"]
ss["_last_id"] = item_id
item = by_id[item_id]
state = store.label_state(item)
rev = store.record_revision(item)

if ss.get("_flash"):
    st.success(ss.pop("_flash"))

# ------------------------------------------------------------------ status, provenance, AI review reason
badge = {store.HUMAN: "green", store.AI_REFERENCE: "orange", store.UNCONFIRMED: "red"}[state]
st.markdown(f"### :{badge}[{store.STATE_ICONS[state]} {store.STATE_LABELS[state]}] &nbsp; `{item_id}`")
st.caption(f"작성 출처: {store.provenance_text(item)}")
if store.protocol_status(item) == "legacy":
    st.warning("이 프레임은 **‘보이는 모든 대상 라벨링’ 기준이 정해지기 전**에 확인·작성되었습니다. 먼 작은 객체가 빠져 있을 수 있으니 확대해서 다시 확인하고 저장하세요.")
if item.get("review_notes"):
    (st.warning if state != store.HUMAN else st.info)(f"**AI 검토 사유:** {item['review_notes']}")
elif state == store.UNCONFIRMED:
    st.caption("AI 검토 메모가 없는 프레임입니다.")
if state == store.AI_REFERENCE:
    st.info("AI가 원본과 YOLO 제안을 보고 수정한 **참고 라벨**입니다. 확인 후 저장하면 사용자 확인 정답으로 바뀝니다.")

# ------------------------------------------------------------------ per-frame draft (kept on disk so moving away never loses edits)
path = (dataset / item["image"]).resolve()
if path.parent != (dataset / "images").resolve():
    st.error("잘못된 이미지 경로입니다.")
    st.stop()


@st.cache_resource(show_spinner="사전학습 YOLO 모델을 준비하는 중입니다…")
def load_proposer(model):
    return PretrainedDetector(model)


@st.cache_data(show_spinner=False)
def image_data_url(p: str, mtime_ns: int):
    return "data:image/png;base64," + base64.b64encode(Path(p).read_bytes()).decode()


drafts_state = ss.setdefault("_drafts", {})
key = f"{dataset_id}:{item_id}:{rev}"
if key not in drafts_state:
    disk = store.load_drafts(dataset).get(item_id)
    if disk and disk.get("base_revision") == rev:
        drafts_state[key] = {"boxes": disk["boxes"], "origin": disk.get("origin", "draft"), "revision": 0, "restored": disk.get("saved_utc"),
                             **{k: v for k, v in disk.items() if k.startswith("proposal_")}}
    else:
        drafts_state[key] = {"boxes": json.loads(json.dumps(item["boxes"])), "origin": "saved" if item.get("reviewed") else "record", "revision": 0}
        if disk:
            st.warning("이 프레임의 보관된 초안은 정답 파일이 바뀐 뒤라 불러오지 않았습니다. 초안 파일은 그대로 남아 있습니다.")
draft = drafts_state[key]
if draft.get("restored"):
    st.info(f"이전에 저장하지 않고 이동한 편집 초안을 복원했습니다 ({draft['restored']}). 초안은 정답으로 확정되지 않았습니다.")

auto = st.checkbox("빈 프레임이면 선택 시 YOLO 박스 자동 제안", value=True, key="auto_proposal")
p1, p2 = st.columns(2)
confidence = p1.slider("자동 제안 신뢰도 (낮을수록 작은 객체를 더 제안)", 0.05, 0.95, 0.15, 0.05, key="proposal_conf")
proposal_imgsz = p2.selectbox("자동 제안 입력 크기 (클수록 작은 객체에 유리)", [640, 960, 1280], index=2, key="proposal_imgsz")
st.caption("‘모든 대상 라벨링’ 기준에서는 제안을 넉넉하게 받은 뒤 **틀린 박스를 지우는 쪽**이 빠릅니다. 제안이 없는 작은 객체도 직접 추가해야 합니다.")
replace = st.checkbox("현재 박스를 새 자동 제안으로 바꾸기", key=f"replace_{key}")
regenerate = st.button("YOLO 제안 다시 생성", disabled=bool(draft["boxes"] or item["reviewed"]) and not replace)
initial = auto and not item["reviewed"] and not draft["boxes"] and draft["origin"] == "record"
if initial or (regenerate and (not (draft["boxes"] or item["reviewed"]) or replace)):
    try:
        with st.spinner("현재 프레임의 객체를 자동 탐지하는 중입니다…"):
            proposal = suggest_boxes(path, load_proposer(args.model), confidence, proposal_imgsz)
        proposal["revision"] = draft["revision"] + 1
        drafts_state[key] = draft = proposal
    except (ValueError, RuntimeError, OSError) as exc:
        st.error(f"자동 제안에 실패했습니다. 수동으로 표시할 수 있습니다: {exc}")
        draft["origin"] = "proposal_failed"
if draft["origin"] == "yolo_proposal":
    st.info(f"자동 제안 초안입니다. 모델 {draft['proposal_model']} · 신뢰도 {draft['proposal_confidence']}. 누락과 오탐을 확인한 뒤 확정하세요.")

editor = components.declare_component("manual_boxes", path=str(Path(__file__).resolve().parent / "src/dashcam_cv/box_editor"))
value = editor(image=image_data_url(str(path), path.stat().st_mtime_ns), image_id=item_id, boxes=draft["boxes"], saved_boxes=item["boxes"],
               revision=draft["revision"], key=f"{key}:{draft['revision']}", default=None)
boxes = value["boxes"] if value and value.get("image_id") == item_id and value.get("revision") == draft["revision"] else draft["boxes"]
draft["boxes"] = boxes
dirty = not store.boxes_equal(boxes, item["boxes"])

# persist/clear the on-disk draft so navigating away (or a crash) never loses unsaved work
box_hash = hashlib.blake2b(json.dumps(boxes, sort_keys=True).encode(), digest_size=6).hexdigest()
written = ss.setdefault("_draft_written", {})
try:
    if dirty and written.get(key) != box_hash:
        store.save_draft(dataset, item_id, boxes, rev, draft["origin"], {k: v for k, v in draft.items() if k.startswith("proposal_")})
        written[key] = box_hash
    elif not dirty and key in written:
        store.discard_draft(dataset, item_id)
        written.pop(key, None)
except (OSError, TimeoutError) as exc:
    st.warning(f"초안을 디스크에 보관하지 못했습니다: {exc}")

st.caption(f"{item['width']}×{item['height']} / 원본 프레임 {item['frame_index']} / {item['timestamp_ms'] / 1000:.3f}초 · 박스 {len(boxes)}개")
if dirty:
    st.warning("저장하지 않은 편집이 있습니다. 다른 프레임으로 이동해도 초안으로 보관되지만 **정답으로 확정되지는 않습니다.** 아래에서 저장하세요.")

# ------------------------------------------------------------------ cancel / save
if st.button("편집 취소 (저장된 상태로 되돌리기)", disabled=not dirty and draft["origin"] != "yolo_proposal"):
    store.discard_draft(dataset, item_id)
    written.pop(key, None)
    drafts_state[key] = {"boxes": json.loads(json.dumps(item["boxes"])), "origin": "saved" if item.get("reviewed") else "record",
                         "revision": draft["revision"] + 1}
    st.rerun()

confirmed = st.checkbox("자동 제안·AI 메모의 누락과 오탐을 포함해 대상 전체를 확인했습니다 (객체가 없는 경우도 확인)", key=f"confirm_{key}_{draft['revision']}_{box_hash}")
allow_overwrite = True
if state == store.HUMAN:
    allow_overwrite = st.checkbox("이미 사용자가 확인한 정답을 수정합니다 (저장 전 자동 백업)", key=f"overwrite_{key}")
b1, b2 = st.columns(2)
want_save = b1.button("정답 저장·확인 완료", type="primary", disabled=not (confirmed and allow_overwrite))
want_next = b2.button("저장하고 다음 미확인으로", disabled=not (confirmed and allow_overwrite))
if want_save or want_next:
    try:
        validate_boxes(boxes, item["width"], item["height"])
        meta = {k: v for k, v in draft.items() if k.startswith("proposal_")} if draft["origin"] == "yolo_proposal" else None
        _, backup_path = store.save_frame(dataset, item_id, boxes, expected_revision=rev, proposal_meta=meta,
                                          allow_human_overwrite=allow_overwrite)
        store.discard_draft(dataset, item_id)
        written.pop(key, None)
        ss["_flash"] = f"저장했습니다. (백업: {backup_path.name})"
        if want_next:
            ss["_goto"] = store.next_unconfirmed(store.load(dataset)["images"], item_id)
        st.rerun()
    except store.SaveConflict as exc:
        st.error(str(exc))
    except (store.OverwriteNotAllowed, ValueError, KeyError, OSError, TimeoutError) as exc:
        st.error(str(exc))

st.download_button("현재 정답 JSON 백업", annotation_path.read_bytes(), file_name="annotations.json", mime="application/json")
