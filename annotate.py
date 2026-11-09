"""Manual image annotation app; run with streamlit run annotate.py -- --dataset PATH."""
import argparse
import base64
import json
import os
import hashlib
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

from dashcam_cv.evaluation import validate_boxes
from dashcam_cv.annotation import suggest_boxes
from dashcam_cv.detector import PretrainedDetector

parser=argparse.ArgumentParser()
parser.add_argument('--dataset',type=Path,default=Path('data/output/evaluation_40'))
parser.add_argument('--model',default='yolo11n.pt')
args=parser.parse_args()
annotation_path=args.dataset.resolve()/'annotations.json'
st.set_page_config(page_title='블랙박스 정답 표시',layout='wide')
st.title('평가용 정답 박스 표시')
st.write('YOLO가 먼저 객체 박스를 제안합니다. 틀린 박스는 수정·삭제하고 빠진 객체만 추가한 뒤 정답으로 확정하세요.')
st.caption('car=승용차 · bus=버스 · truck=트럭 · person=보행자 · bicycle=자전거 · motorcycle=오토바이')
st.caption('가려진 객체는 보이는 범위에 박스를 표시합니다. 식별할 수 없는 작은 점이나 그림자는 표시하지 마세요. 이 기준을 모든 영상에 동일하게 적용하세요.')
if not annotation_path.is_file():
    st.error('평가 이미지가 준비되지 않았습니다. 먼저 prepare_evaluation을 실행하세요.')
    st.stop()
data=json.loads(annotation_path.read_text(encoding='utf-8'))
images=data['images']
done=sum(bool(i['reviewed']) for i in images)
st.progress(done/len(images),text=f'확인 완료: {done}/{len(images)}')
ai_count=sum(i['reviewed'] and i.get('annotation_method')=='ai_visual_review' for i in images)
st.caption(f'사용자 확인 {done-ai_count}장 · AI 검토 참고 정답 {ai_count}장 · 재확인 필요 {len(images)-done}장')
show_all=st.checkbox('모든 프레임 보기 (AI 검토 완료 포함)',value=False)
choices=[n for n,i in enumerate(images) if show_all or not i['reviewed']]
if not choices:
    st.success('재확인할 프레임이 없습니다. 전체 보기를 켜면 저장된 정답을 볼 수 있습니다.')
    st.stop()
selected=st.selectbox('프레임 선택',choices,key='review_frame_selection',format_func=lambda n:f"{'✓ AI' if images[n].get('annotation_method')=='ai_visual_review' and images[n]['reviewed'] else '✓' if images[n]['reviewed'] else '○'} {n+1}. {images[n]['id']}")
item=images[selected]
if item.get('review_notes'):
    st.warning('AI 검토 메모: '+item['review_notes'])
if item.get('annotation_method')=='ai_visual_review':
    st.caption('AI가 원본과 자동 제안을 보며 수정한 참고 라벨입니다. 사람이 확인한 정답과 구분됩니다.')
path=(args.dataset/item['image']).resolve()
if path.parent != (args.dataset/'images').resolve():
    st.error('잘못된 이미지 경로입니다.')
    st.stop()

@st.cache_resource(show_spinner='사전학습 YOLO 모델을 준비하는 중입니다…')
def load_proposer(model):
    return PretrainedDetector(model)

auto = st.checkbox('프레임을 선택하면 자동 탐지 제안',value=True)
confidence = st.slider('자동 제안 신뢰도',.05,.95,.25,.05)
dataset_id = hashlib.blake2b(str(annotation_path).encode(),digest_size=8).hexdigest()
saved_revision=hashlib.blake2b(json.dumps({'boxes':item['boxes'],'reviewed':item['reviewed'],'status':item.get('review_status')},sort_keys=True).encode(),digest_size=8).hexdigest()
draft_key = f"draft_{dataset_id}_{item['id']}_{saved_revision}"
if draft_key not in st.session_state:
    st.session_state[draft_key] = {'boxes':item['boxes'],'origin':'saved' if item['reviewed'] else 'manual', 'revision':0}
draft = st.session_state[draft_key]
replace = st.checkbox('현재 박스를 새 자동 제안으로 바꾸기',key=f'replace_{draft_key}')
regenerate = st.button('YOLO 제안 다시 생성',disabled=bool(draft['boxes'] or item['reviewed']) and not replace)
initial = auto and not item['reviewed'] and not draft['boxes'] and draft['origin']=='manual'
if initial or (regenerate and (not (draft['boxes'] or item['reviewed']) or replace)):
    try:
        with st.spinner('현재 프레임의 객체를 자동 탐지하는 중입니다…'):
            proposal = suggest_boxes(path,load_proposer(args.model),confidence)
        proposal['revision'] = draft['revision'] + 1
        st.session_state[draft_key] = draft = proposal
    except (ValueError,RuntimeError,OSError) as exc:
        st.error(f'자동 제안에 실패했습니다. 수동으로 표시할 수 있습니다: {exc}')
        draft['origin']='proposal_failed'
if draft['origin']=='yolo_proposal':
    st.info(f"자동 제안 초안입니다. 모델 {draft['proposal_model']} · 신뢰도 {draft['proposal_confidence']}. 누락과 오탐을 확인한 뒤 확정하세요.")
elif item['reviewed']:
    st.info('확인 완료된 정답입니다. 자동 제안으로 덮어쓰지 않습니다.')
editor=components.declare_component('manual_boxes',path=str(Path(__file__).resolve().parent/'src/dashcam_cv/box_editor'))
value=editor(image='data:image/png;base64,'+base64.b64encode(path.read_bytes()).decode(),
             image_id=item['id'],boxes=draft['boxes'],revision=draft['revision'],key=f"{draft_key}_{draft['revision']}",default=None)
boxes=value['boxes'] if value and value.get('image_id')==item['id'] and value.get('revision')==draft['revision'] else draft['boxes']
draft['boxes']=boxes
st.caption(f"{item['width']}×{item['height']} / 원본 프레임 {item['frame_index']} / {item['timestamp_ms']/1000:.3f}초. 박스 {len(boxes)}개. 프레임을 바꾸기 전에 저장하세요.")
box_hash=hashlib.blake2b(json.dumps(boxes,sort_keys=True).encode(),digest_size=8).hexdigest()
confirmed=st.checkbox('자동 제안의 누락·오탐을 포함해 대상 전체를 확인했습니다 (객체가 없는 경우도 확인)',key=f"confirm_{draft_key}_{draft['revision']}_{box_hash}")
if st.button('정답 저장·확인 완료',type='primary',disabled=not confirmed):
    try:
        validate_boxes(boxes,item['width'],item['height'])
        # Re-read to avoid dropping other frames saved since this page was rendered.
        latest=json.loads(annotation_path.read_text(encoding='utf-8'))
        record=next(i for i in latest['images'] if i['id']==item['id'])
        record['boxes']=boxes
        record['reviewed']=True
        if draft['origin']=='yolo_proposal':
            record['annotation_method']='model_assisted_human_review'
            record['proposal_metadata']={k:v for k,v in draft.items() if k.startswith('proposal_')}
        else:
            record['annotation_method']='model_assisted_human_review' if record.get('annotation_method')=='ai_visual_review' or record.get('proposal_metadata') else 'manual_review'
        record['human_verified']=True
        record['review_status']='human_confirmed'
        temp=annotation_path.with_suffix('.json.tmp')
        with temp.open('x',encoding='utf-8') as f:
            json.dump(latest,f,ensure_ascii=False,indent=2)
        os.replace(temp,annotation_path)
        st.success('저장했습니다. 다음 프레임을 선택하세요.')
    except (ValueError,OSError) as exc:
        st.error(str(exc))
st.download_button('현재 정답 JSON 백업',annotation_path.read_bytes(),file_name='annotations.json',mime='application/json')
