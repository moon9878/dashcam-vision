from __future__ import annotations

import cv2
import numpy as np
import streamlit as st

from dashcam_cv.detector import PretrainedDetector
from dashcam_cv.device import device_summary
from dashcam_cv.enhancement import enhance_frame


st.set_page_config(page_title="블랙박스 화질 개선 + 객체 탐지", layout="wide")
st.title("저화질 블랙박스 영상 화질 개선 및 YOLO 객체 탐지")
st.caption("사전학습 YOLO 가중치만 사용하며, 모델 학습은 수행하지 않습니다.")

summary = device_summary()
st.info(f"연산 장치: {summary['selected']} · {summary['name']}")

uploaded = st.file_uploader("이미지 업로드", type=["jpg", "jpeg", "png", "bmp"])
confidence = st.slider("탐지 신뢰도", 0.05, 0.95, 0.25, 0.05)

if uploaded is not None:
    encoded = np.frombuffer(uploaded.getvalue(), dtype=np.uint8)
    original = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if original is None:
        st.error("이미지를 읽을 수 없습니다.")
    else:
        enhanced = enhance_frame(original)
        left, right = st.columns(2)
        left.image(cv2.cvtColor(original, cv2.COLOR_BGR2RGB), caption="원본")
        right.image(cv2.cvtColor(enhanced, cv2.COLOR_BGR2RGB), caption="화질 개선")

        if st.button("사전학습 YOLO로 탐지", type="primary"):
            with st.spinner("모델을 준비하고 탐지하는 중입니다..."):
                detector = PretrainedDetector()
                result = detector.predict(enhanced, confidence=confidence)[0]
                plotted = result.plot()
                st.image(cv2.cvtColor(plotted, cv2.COLOR_BGR2RGB), caption="탐지 결과")

