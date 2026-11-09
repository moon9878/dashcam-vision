"""Manual image annotation app; run with streamlit run annotate.py -- --dataset PATH."""
import argparse
import base64
import json
import os
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

from dashcam_cv.evaluation import validate_boxes

parser=argparse.ArgumentParser()
parser.add_argument('--dataset',type=Path,default=Path('data/output/evaluation_40'))
args=parser.parse_args()
annotation_path=args.dataset.resolve()/'annotations.json'
st.set_page_config(page_title='블랙박스 정답 표시',layout='wide')
st.title('평가용 정답 박스 표시')
st.write('원본 영상에서 식별 가능한 대상 전체에 박스를 그리세요. 자동차=car, 버스=bus, 트럭=truck, 보행자=person, 자전거=bicycle, 오토바이=motorcycle입니다. 모델 예측은 표시하지 않습니다.')
st.caption('가려진 객체는 보이는 범위에 박스를 표시합니다. 식별할 수 없는 작은 점이나 그림자는 표시하지 마세요. 이 기준을 모든 영상에 동일하게 적용하세요.')
if not annotation_path.is_file():
    st.error('평가 이미지가 준비되지 않았습니다. 먼저 prepare_evaluation을 실행하세요.')
    st.stop()
data=json.loads(annotation_path.read_text(encoding='utf-8'))
images=data['images']
done=sum(bool(i['reviewed']) for i in images)
st.progress(done/len(images),text=f'확인 완료: {done}/{len(images)}')
selected=st.selectbox('프레임 선택',range(len(images)),format_func=lambda n:f"{'✓' if images[n]['reviewed'] else '○'} {n+1}. {images[n]['id']}")
item=images[selected]
path=(args.dataset/item['image']).resolve()
if path.parent != (args.dataset/'images').resolve():
    st.error('잘못된 이미지 경로입니다.')
    st.stop()
editor=components.declare_component('manual_boxes',path=str(Path(__file__).resolve().parent/'src/dashcam_cv/box_editor'))
value=editor(image='data:image/png;base64,'+base64.b64encode(path.read_bytes()).decode(),
             image_id=item['id'],boxes=item['boxes'],key=item['id'],default=None)
boxes=value['boxes'] if value and value.get('image_id')==item['id'] else item['boxes']
st.caption(f"{item['width']}×{item['height']} / 원본 프레임 {item['frame_index']} / {item['timestamp_ms']/1000:.3f}초. 박스 {len(boxes)}개. 프레임을 바꾸기 전에 저장하세요.")
confirmed=st.checkbox('이 프레임의 대상 전체를 확인했습니다 (객체가 없는 경우도 확인)',key=f"confirm_{item['id']}")
if st.button('정답 저장·확인 완료',type='primary',disabled=not confirmed):
    try:
        validate_boxes(boxes,item['width'],item['height'])
        # Re-read to avoid dropping other frames saved since this page was rendered.
        latest=json.loads(annotation_path.read_text(encoding='utf-8'))
        record=next(i for i in latest['images'] if i['id']==item['id'])
        record['boxes']=boxes
        record['reviewed']=True
        temp=annotation_path.with_suffix('.json.tmp')
        with temp.open('x',encoding='utf-8') as f:
            json.dump(latest,f,ensure_ascii=False,indent=2)
        os.replace(temp,annotation_path)
        st.success('저장했습니다. 다음 프레임을 선택하세요.')
    except (ValueError,OSError) as exc:
        st.error(str(exc))
st.download_button('현재 정답 JSON 백업',annotation_path.read_bytes(),file_name='annotations.json',mime='application/json')
