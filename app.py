from __future__ import annotations

import tempfile
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

from dashcam_cv import paths
from dashcam_cv.compare_ui import render_compare_tab
from dashcam_cv.detector import PretrainedDetector
from dashcam_cv.eval_ui import render_evaluation_tab
from dashcam_cv.device import device_summary
from dashcam_cv.enhancement import enhance_frame
from dashcam_cv.video import RunningSummary, detect_video, probe_video, scan_timeline


st.set_page_config(page_title="블랙박스 화질 개선 + 객체 탐지", layout="wide")
st.title("저화질 블랙박스 영상 화질 개선 및 YOLO 객체 탐지")
st.caption("사전학습 YOLO 가중치만 사용하며, 모델 학습은 수행하지 않습니다.")

summary = device_summary()
st.info(f"연산 장치: {summary['selected']} · {summary['name']}")


@st.cache_resource(show_spinner="모델을 준비하는 중입니다...")
def load_detector() -> PretrainedDetector:
    detector = PretrainedDetector()
    detector.warmup()  # one-time GPU setup; kept out of per-frame timings
    return detector


confidence = st.sidebar.slider("탐지 신뢰도 (이미지·영상 탭)", 0.05, 0.95, 0.25, 0.05)

st.sidebar.caption(f"데이터 위치: {paths.data_root()} ({paths.describe()['source']}). 바꾸려면 환경변수 DASHCAM_DATA_ROOT 를 지정하세요.")

image_tab, video_tab, compare_tab, eval_tab = st.tabs(["이미지", "영상", "원본·개선 비교", "정답 평가"])

# -------------------------------------------------------------- comparison
with compare_tab:
    render_compare_tab(load_detector)

# -------------------------------------------------------------- ground-truth evaluation
with eval_tab:
    render_evaluation_tab(load_detector)

# ---------------------------------------------------------------- image
with image_tab:
    uploaded = st.file_uploader("이미지 업로드", type=["jpg", "jpeg", "png", "bmp"])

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

            if st.button("사전학습 YOLO로 탐지", type="primary", key="detect_image"):
                with st.spinner("탐지하는 중입니다..."):
                    result = load_detector().predict(enhanced, confidence=confidence)[0]
                    plotted = result.plot()
                    st.image(cv2.cvtColor(plotted, cv2.COLOR_BGR2RGB), caption="탐지 결과")

# ---------------------------------------------------------------- video
@st.cache_data(show_spinner=False)
def cached_timeline(path, size, mtime_ns):
    return scan_timeline(path)


with video_tab:
    video_file = st.file_uploader("영상 업로드", type=["mp4", "avi", "mov", "mkv"])

    c1, c2, c3 = st.columns(3)
    stride = c1.number_input("프레임 간격 (N프레임마다 1장 처리)", 1, 60, 3)
    max_frames = c2.number_input("최대 처리 프레임 수 (0 = 전체)", 0, 100000, 300, step=50)
    use_enhance = c3.checkbox("탐지 전에 화질 개선 적용", value=True)

    if video_file is not None:
        suffix = Path(video_file.name).suffix or ".mp4"
        # Persist the upload once per file so reruns don't rewrite it.
        # file_id changes for every new upload; avoids re-hashing a large upload on each rerun
        upload_key = (video_file.name, video_file.size, video_file.file_id)
        if st.session_state.get("video_name") != upload_key:
            old = st.session_state.get("video_path")
            if old:
                Path(old).unlink(missing_ok=True)
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(video_file.getvalue())
            st.session_state["video_path"] = tmp.name
            st.session_state["video_name"] = upload_key
            st.session_state.pop("video_result", None)
        video_path = st.session_state["video_path"]
        result_context = (upload_key, confidence, int(stride), int(max_frames), use_enhance)
        if st.session_state.get("video_result_context") != result_context:
            st.session_state.pop("video_result", None)
            st.session_state["video_result_context"] = result_context

        try:
            info = probe_video(video_path)
            video_stat = Path(video_path).stat()
            timeline = cached_timeline(video_path, video_stat.st_size, video_stat.st_mtime_ns)
        except ValueError as exc:
            st.error(str(exc))
        else:
            export_allowed = not timeline.is_vfr and timeline.timestamps_reliable
            if not export_allowed:
                st.warning("가변 프레임 또는 타임스탬프가 불확실한 영상입니다. 시간 왜곡 방지를 위해 이 탭의 결과 영상 저장을 제한합니다. 실제 시각 비교는 원본·개선 비교 탭을 이용하세요.")
            st.caption(
                f"{info.width}x{info.height} · {info.fps:.1f} fps · "
                f"{info.frame_count or '?'} 프레임"
            )
            if st.button("영상 탐지 시작", type="primary", key="detect_video"):
                limit = int(max_frames) or None
                total = (timeline.frame_count + int(stride) - 1) // int(stride)
                if limit and total:
                    total = min(total, limit)
                out_path = Path(video_path).with_name(Path(video_path).stem + "_detected.mp4")

                progress = st.progress(0.0, text="처리 준비 중...")
                frame_slot = st.empty()
                stats = RunningSummary()
                try:
                    for res in detect_video(
                        video_path,
                        load_detector(),
                        confidence=confidence,
                        stride=int(stride),
                        max_frames=limit,
                        preprocess=enhance_frame if use_enhance else None,
                        output_path=out_path if export_allowed else None,
                    ):
                        stats.add(res)
                        frame_slot.image(
                            cv2.cvtColor(res.annotated, cv2.COLOR_BGR2RGB),
                            caption=f"프레임 {res.index} · 탐지 {sum(res.counts.values())}개",
                        )
                        if total:
                            progress.progress(
                                min(stats.frames / total, 1.0),
                                text=f"{stats.frames}/{total} 프레임",
                            )
                        else:
                            progress.progress(0.0, text=f"{stats.frames} 프레임 처리")
                except (ValueError, RuntimeError) as exc:
                    st.error(str(exc))
                else:
                    progress.progress(1.0, text=f"완료: {stats.frames} 프레임")
                    st.session_state["video_result"] = {
                        "frames": stats.frames,
                        "avg_ms": stats.avg_inference_ms,
                        "totals": dict(stats.totals),
                        "peak": dict(stats.peak_per_frame),
                        "out_path": str(out_path) if export_allowed else None,
                    }

            result_state = st.session_state.get("video_result")
            if result_state:
                st.subheader("탐지 요약")
                m1, m2 = st.columns(2)
                m1.metric("처리 프레임", result_state["frames"])
                m2.metric("평균 추론 시간", f"{result_state['avg_ms']:.1f} ms")
                if result_state["totals"]:
                    rows = [
                        {
                            "클래스": name,
                            "누적 탐지 수": count,
                            "프레임당 최대": result_state["peak"][name],
                        }
                        for name, count in sorted(
                            result_state["totals"].items(), key=lambda kv: -kv[1]
                        )
                    ]
                    st.dataframe(rows, hide_index=True, width="stretch")
                else:
                    st.write("탐지된 객체가 없습니다.")
                out = Path(result_state["out_path"]) if result_state["out_path"] else None
                if out is not None and out.exists():
                    st.download_button(
                        "결과 영상 다운로드 (mp4)",
                        out.read_bytes(),
                        file_name=f"{Path(video_file.name).stem}_detected.mp4",
                        mime="video/mp4",
                    )
