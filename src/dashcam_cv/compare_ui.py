"""Streamlit tab: original vs enhanced paths (balanced/night, optional fast_*), same frame, same YOLO conditions."""

from __future__ import annotations

import atexit
import datetime as dt
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Callable

import cv2
import streamlit as st

from .compare import (
    ALL_PATHS,
    PATH_LABELS,
    PATH_ORDER,
    CompareVideoWriter,
    ComparisonSummary,
    DetectionSettings,
    compare_frame,
    iter_comparison,
    list_local_samples,
    preprocessors,
    resolve_local_sample,
    save_report,
    unique_path,
)
from .detector import DEFAULT_MODEL, PretrainedDetector
from .device import select_device
from .video import Timeline, read_frame_at, scan_timeline

from . import paths as _paths

# Data locations come from DASHCAM_DATA_ROOT / worktree detection (see dashcam_cv.paths), not from this file's location.
SAMPLES_DIR = _paths.samples_dir()
OUTPUT_DIR = _paths.output_dir() / "compare"
IMGSZ_CHOICES = [320, 480, 640, 960]
_TEMP_FILES: set[str] = set()


def reset_changed_context(state, key, context, result_keys):
    """Invalidate derived results when their input or settings change."""
    if state.get(key) != context:
        for result_key in result_keys:
            state.pop(result_key, None)
        state[key] = context


def _cleanup_temp() -> None:
    for name in list(_TEMP_FILES):
        Path(name).unlink(missing_ok=True)
        _TEMP_FILES.discard(name)


atexit.register(_cleanup_temp)


@st.cache_data(show_spinner="영상의 모든 프레임 타임스탬프를 읽는 중입니다...")
def _timeline(path: str, size: int, mtime_ns: int) -> Timeline:  # size/mtime only key the cache
    return scan_timeline(path)


def _rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _show_trio(fc, container=None) -> None:
    target = container or st
    items = list(fc.paths.items())
    cols = []
    for i in range(0, len(items), 3):  # at most three panels per row
        cols.extend(target.columns(3)[: len(items) - i if len(items) - i < 3 else 3])
    for col, (name, pr) in zip(cols, items):
        total = sum(pr.counts.values())
        col.image(
            _rgb(pr.annotated),
            caption=f"{PATH_LABELS.get(name, name)} · 탐지 {total}개 · 전처리 {pr.preprocess_ms:.0f} ms · 탐지 {pr.detect_ms:.1f} ms",
        )
        if pr.counts:
            col.dataframe(
                [{"클래스": c, "탐지 수": n, "평균 신뢰도": pr.mean_conf[c]} for c, n in sorted(pr.counts.items(), key=lambda kv: -kv[1])],
                hide_index=True,
                width="stretch",
            )
        else:
            col.caption("탐지 없음")


def _choose_video() -> tuple[Path, str] | None:
    """Pick a local sample (confined to SAMPLES_DIR) or an uploaded file saved to a temp path."""
    source = st.radio("영상 선택", ["로컬 샘플 (data/input/web_samples)", "파일 업로드"], horizontal=True, key="cmp_source")
    if source.startswith("로컬"):
        samples = list_local_samples(SAMPLES_DIR)
        if not samples:
            st.info("data/input/web_samples/ 에 영상이 없습니다.")
            return None
        labels = {p.name: f"{p.name} ({p.stat().st_size / 1e6:.0f} MB)" for p in samples}
        name = st.selectbox("샘플", list(labels), format_func=labels.get, key="cmp_local_name")
        try:
            return resolve_local_sample(SAMPLES_DIR, name), name
        except ValueError as exc:
            st.error(str(exc))
            return None
    upload = st.file_uploader("영상 업로드 (대용량은 로컬 샘플 선택이 더 빠릅니다)", type=["mp4", "avi", "mov", "mkv", "webm"], key="cmp_upload")
    if upload is None:
        return None
    # file_id is new for every upload, so a different file with the same name/size is still detected
    # without hashing the whole (possibly GB-sized) upload on every rerun.
    key = (upload.name, upload.size, upload.file_id)
    if st.session_state.get("cmp_upload_key") != key:
        old = st.session_state.get("cmp_upload_path")
        if old:
            Path(old).unlink(missing_ok=True)
            _TEMP_FILES.discard(old)
        with tempfile.NamedTemporaryFile(delete=False, suffix=Path(upload.name).suffix or ".mp4") as tmp:
            tmp.write(upload.getbuffer())
        _TEMP_FILES.add(tmp.name)
        st.session_state["cmp_upload_path"] = tmp.name
        st.session_state["cmp_upload_key"] = key
    return Path(st.session_state["cmp_upload_path"]), upload.name


def _prepare_detector(get_detector: Callable[[], PretrainedDetector], imgsz: int) -> PretrainedDetector:
    """Load the shared model on first use and warm it up once per input size (kept out of per-frame timings)."""
    with st.spinner("모델을 준비하는 중입니다 (첫 실행에서만)..."):
        detector = get_detector()
        st.session_state["cmp_model_load_seconds"] = detector.load_seconds
        warm = st.session_state.setdefault("cmp_warm", {})
        if imgsz not in warm:
            warm[imgsz] = detector.warmup(imgsz)
    return detector


def render_compare_tab(get_detector: Callable[[], PretrainedDetector]) -> None:
    st.markdown(
        "같은 원본 프레임에 **원본 · 기본 개선 · 야간 개선**(선택: 고속 개선)을 적용하고, **같은 모델·입력 크기·신뢰도·장치**로 탐지해 나란히 비교합니다. "
        "모델 학습은 하지 않습니다."
    )
    st.warning(
        "표시되는 탐지 수는 프레임마다 센 **누적 탐지 횟수**이며 **고유 객체 수가 아닙니다**. "
        "정답 라벨이 없으므로 탐지 수·신뢰도의 변화는 정확도 지표가 아닙니다."
    )

    chosen = _choose_video()
    if chosen is None:
        return
    video_path, display_name = chosen
    try:
        stat = video_path.stat()
        timeline = _timeline(str(video_path), stat.st_size, stat.st_mtime_ns)
    except (ValueError, OSError) as exc:
        st.error(f"영상을 분석할 수 없습니다: {exc}")
        return

    n = timeline.frame_count
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("디코딩된 프레임", n)
    m2.metric("길이 (타임스탬프 기준)", f"{timeline.duration_s:.2f} s")
    m3.metric("평균 FPS", f"{timeline.avg_fps:.2f}")
    m4.metric("컨테이너 표기 FPS", f"{timeline.nominal_fps:.1f}")
    if timeline.is_vfr:
        st.warning(
            f"가변 프레임 간격(VFR) 영상입니다. 컨테이너가 알려주는 프레임 수({timeline.container_frame_count})와 "
            "frame_count/FPS는 실제와 다르므로 길이·시각은 프레임 타임스탬프로 계산했습니다. "
            "결과 영상은 고정 FPS로만 저장할 수 있어 시간이 왜곡되므로 **비교 영상 저장은 비활성화**됩니다. CSV/JSON은 실제 타임스탬프로 저장됩니다."
        )
    if not timeline.timestamps_reliable:
        st.warning("이 코덱은 신뢰할 수 있는 타임스탬프를 제공하지 않아 표기 FPS로 시각을 추정했습니다.")

    st.subheader("1. 탐지 조건 (모든 경로 공통)")
    c1, c2, c3 = st.columns(3)
    imgsz = c1.selectbox("입력 크기 (imgsz)", IMGSZ_CHOICES, index=IMGSZ_CHOICES.index(640), key="cmp_imgsz")
    confidence = c2.slider("신뢰도 임계값", 0.05, 0.95, 0.25, 0.05, key="cmp_conf")

    # The model is NOT loaded (or downloaded) just by opening this tab; it loads on the first compare/run click.
    settings = DetectionSettings(model=DEFAULT_MODEL, device=str(select_device()), imgsz=int(imgsz), confidence=float(confidence))
    c3.markdown(f"**모델** `{settings.model}`  \n**장치** `{settings.device}`")
    warm = st.session_state.setdefault("cmp_warm", {})
    loaded = st.session_state.get("cmp_model_load_seconds")
    if loaded is None:
        st.caption("모델은 아래 비교 버튼을 처음 누를 때 불러옵니다 (가중치 파일이 없으면 이때 한 번 내려받습니다). "
                   "모델 로드·워밍업 시간은 프레임별 시간에 포함되지 않습니다.")
    else:
        st.caption(f"초기 준비(1회): 모델 로드 {loaded:.2f} s" + (f" + 워밍업(imgsz={imgsz}) {warm[imgsz]:.2f} s. " if imgsz in warm else ". ")
                   + "아래 프레임별 시간에는 포함되지 않습니다.")
    selected = st.multiselect(
        "비교 경로 (원본은 항상 포함)",
        [p for p in ALL_PATHS if p != "original"],
        default=[p for p in PATH_ORDER if p != "original"],
        format_func=PATH_LABELS.get,
        key="cmp_paths",
        help="기본은 원본·balanced·night입니다. fast_* 는 NLM 대신 양방향 필터(bilateral)를 쓰는 별도 후보 알고리즘이며, "
             "속도가 빨라도 품질이 같다는 뜻이 아닙니다.",
    )
    names = ["original"] + [p for p in ALL_PATHS if p in selected]
    configs = preprocessors(names)
    if any(p.startswith("fast_") for p in names):
        st.caption("fast_* 경로는 bilateral 필터 기반의 별도 알고리즘입니다. 기존 NLM(balanced/night)과 결과가 다르며, 속도만 비교하는 것이 아니라 결과 차이도 함께 확인하세요.")
    context = (str(video_path.resolve()), stat.st_size, stat.st_mtime_ns,
               settings.model, settings.device, settings.imgsz, settings.confidence, tuple(names))
    reset_changed_context(st.session_state, "cmp_context", context,
                          ("cmp_preview_result", "cmp_result", "cmp_est_ms"))

    st.subheader("2. 단일 프레임 미리보기")
    frame_index = st.slider("프레임 번호 (디코딩 순서)", 0, n - 1, min(n // 2, n - 1), key="cmp_frame")
    reset_changed_context(st.session_state, "cmp_preview_context", (context, frame_index),
                          ("cmp_preview_result",))
    st.caption(f"선택한 프레임의 시각: {timeline.timestamps_ms[frame_index] / 1000:.3f} s")
    if st.button(f"이 프레임으로 {len(names)}개 경로 비교", key="cmp_preview"):
        try:
            detector = _prepare_detector(get_detector, imgsz)
            with st.spinner("미리보기 처리 중..."):
                ts, frame = read_frame_at(video_path, timeline, frame_index)
                fc = compare_frame(frame, detector, settings, configs, index=frame_index, timestamp_ms=ts)
            st.session_state["cmp_preview_result"] = fc
        except (ValueError, RuntimeError) as exc:
            st.error(f"미리보기에 실패했습니다: {exc}")
    fc = st.session_state.get("cmp_preview_result")
    if fc is not None:
        st.caption(f"프레임 {fc.index} · {fc.timestamp_ms / 1000:.3f} s · 입력 해시 {fc.input_hash} (모든 경로가 동일한 입력을 받았음을 확인)")
        _show_trio(fc)
        st.session_state["cmp_est_ms"] = sum(v.preprocess_ms + v.detect_ms for v in fc.paths.values())

    st.subheader("3. 구간 처리")
    r1, r2, r3 = st.columns(3)
    start = r1.number_input("시작 프레임", 0, n - 1, 0, key="cmp_start")
    stride = r2.number_input("프레임 간격 (N프레임마다 1장)", 1, 600, max(1, n // 30), key="cmp_stride")
    available = (n - int(start) + int(stride) - 1) // int(stride)
    max_frames = r3.number_input("처리할 최대 프레임 수", 1, max(available, 1), min(10, max(available, 1)), key="cmp_max")
    to_process = min(int(max_frames), available)
    reset_changed_context(st.session_state, "cmp_run_context", (context, int(start), int(stride), to_process),
                          ("cmp_result",))
    est = st.session_state.get("cmp_est_ms")
    if est:
        st.info(f"{to_process}장 처리 예상 시간: 약 {to_process * est / 1000 / 60:.1f}분 (미리보기 1장 측정치 기준; 화질 개선은 CPU 연산이라 해상도가 클수록 오래 걸립니다)")
    else:
        st.caption("미리보기를 먼저 실행하면 예상 소요 시간을 보여줍니다.")
    o1, o2 = st.columns(2)
    export_allowed = not timeline.is_vfr and timeline.timestamps_reliable
    save_video = o1.checkbox("비교 영상(mp4) 저장", value=export_allowed, disabled=not export_allowed,
                             key=f"cmp_save_video_{int(export_allowed)}",
                             help="VFR 또는 타임스탬프가 불확실한 영상은 시간 보존을 보장할 수 없어 저장을 제한합니다." if not export_allowed else None)
    keep_boxes = o2.checkbox("JSON에 박스 좌표 포함", value=True, key="cmp_boxes")

    if st.button("구간 비교 실행", type="primary", key="cmp_run"):
        try:
            detector = _prepare_detector(get_detector, imgsz)
        except (ValueError, RuntimeError, OSError) as exc:
            st.error(f"모델을 준비하지 못했습니다: {exc}")
        else:
            _run(video_path, display_name, timeline, detector, settings, configs, int(start), int(stride), to_process,
                 save_video and export_allowed, keep_boxes, st.session_state["cmp_warm"][imgsz])

    _show_results()


def _run(video_path, display_name, timeline, detector, settings, configs, start, stride, total, save_video, keep_boxes, warm_s):
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    stem = f"compare_{Path(display_name).stem}_{stamp}"
    summary = ComparisonSummary(configs)
    progress = st.progress(0.0, text="준비 중...")
    live = st.empty()
    gen = None
    writer = None
    video_out = None
    failed = False
    try:
        if save_video:
            video_out = unique_path(OUTPUT_DIR, stem, ".mp4")
            if video_out.resolve() == video_path.resolve():
                raise ValueError("출력 파일이 입력 영상과 같을 수 없습니다.")
            fps_out = (timeline.avg_fps / stride) if timeline.avg_fps else 1.0
            writer = CompareVideoWriter(video_out, fps_out)
        gen = iter_comparison(video_path, timeline, detector, settings, configs, start=start, stride=stride, max_frames=total)
        for fc in gen:
            summary.add(fc, keep_boxes=keep_boxes)
            if writer is not None:
                writer.write(fc)
            with live.container():
                _show_trio(fc)
            progress.progress(min(summary.frames / total, 1.0), text=f"{summary.frames}/{total} 프레임 (프레임 {fc.index}, {fc.timestamp_ms / 1000:.2f}s)")
        if summary.frames == 0:
            raise ValueError("처리된 프레임이 없습니다.")
        if writer is not None:
            writer.close(success=True)
            writer = None
        json_path, csv_path = save_report(
            OUTPUT_DIR, stem,
            settings=settings,
            video_meta={"file": display_name, "decoded_frames": timeline.frame_count, "duration_s": round(timeline.duration_s, 3),
                        "avg_fps": round(timeline.avg_fps, 3), "nominal_fps": timeline.nominal_fps,
                        "container_frame_count": timeline.container_frame_count, "is_vfr": timeline.is_vfr},
            run_meta={"start_frame": start, "stride": stride, "frames_processed": summary.frames,
                      "paths": list(configs),
                      "enhancement_configs": {n: (asdict(c) if c is not None else None) for n, c in configs.items()},
                      "timestamp_note": "timestamp_ms = decoded frame presentation time (not index/fps)",
                      "video_saved": bool(video_out), "created": stamp},
            detector_info={**detector.describe(), "warmup_for_imgsz_seconds": round(warm_s, 3)},
            summary=summary,
        )
        st.session_state["cmp_result"] = {
            "summary": summary.per_path(), "frames": summary.frames, "json": str(json_path), "csv": str(csv_path),
            "video": str(video_out) if video_out else None, "names": list(configs),
        }
        progress.progress(1.0, text=f"완료: {summary.frames}장 처리")
    except Exception as exc:  # show a readable message; resources are released below
        failed = True
        st.error(f"비교 처리 중 오류가 발생했습니다: {exc}")
    finally:
        if gen is not None:
            gen.close()  # releases the VideoCapture
        if writer is not None:
            writer.close(success=not failed)  # releases VideoWriter, removes partial mp4 on failure


def _show_results() -> None:
    res = st.session_state.get("cmp_result")
    if not res:
        return
    st.subheader("4. 결과 요약")
    st.caption(f"{res['frames']}장 처리. 탐지 수는 누적 탐지 횟수(고유 객체 수 아님)입니다.")
    per = res["summary"]
    names = res["names"]
    classes = sorted({c for n in names for c in per[n]["class_detections"]})
    rows = []
    for c in classes:
        row = {"클래스": c}
        for n in names:
            row[PATH_LABELS[n]] = per[n]["class_detections"].get(c, 0)
        rows.append(row)
    rows.append({"클래스": "합계", **{PATH_LABELS[n]: per[n]["total_detections"] for n in names}})
    st.dataframe(rows, hide_index=True, width="stretch")
    base = per["original"]["total_detections"]
    st.caption("원본 대비 합계 차이(참고용, 정확도 지표 아님): " + ", ".join(
        f"{PATH_LABELS[n]} {per[n]['total_detections'] - base:+d}" for n in names if n != "original"))

    st.markdown("**처리 시간** — 첫 프레임은 지연 초기화가 섞일 수 있어 이후 프레임 통계와 분리했습니다. 탐지 시간은 장치 동기화 후 측정한 predict() 전체(레터박스+추론+NMS)입니다.")
    trows = []
    for n in names:
        p, d = per[n]["preprocess"], per[n]["detect"]
        trows.append({"경로": PATH_LABELS[n], "전처리 첫 프레임(ms)": p["first_ms"], "전처리 이후 평균(ms)": p["steady_mean_ms"],
                      "탐지 첫 프레임(ms)": d["first_ms"], "탐지 이후 평균(ms)": d["steady_mean_ms"], "탐지 이후 최대(ms)": d["steady_max_ms"]})
    st.dataframe(trows, hide_index=True, width="stretch")

    d1, d2, d3 = st.columns(3)
    for col, key, label, mime in ((d1, "json", "JSON 다운로드", "application/json"), (d2, "csv", "CSV 다운로드", "text/csv"), (d3, "video", "비교 영상 다운로드", "video/mp4")):
        path = res.get(key)
        if path and Path(path).exists():
            col.download_button(label, Path(path).read_bytes(), file_name=Path(path).name, mime=mime, key=f"dl_{key}")
        elif key == "video":
            col.caption("비교 영상은 저장되지 않았습니다.")
    st.caption(f"결과 파일은 {OUTPUT_DIR} 에 저장됩니다(Git 제외).")
