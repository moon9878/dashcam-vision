# 탐지·UI 담당 범위와 비교 화면 (detection-ui)

## 담당 구분

| 영역 | 담당 | 파일 |
|---|---|---|
| 화질 개선 알고리즘·프리셋·개선 영상 저장 | GPT (`enhancement`) | `src/dashcam_cv/enhancement.py`, `scripts/enhance_video.py`, `docs/enhancement.md`, `tests/test_enhancement.py` |
| 일괄 비교 실험 도구 (여러 영상·파라미터 자동 실행) | GPT (예정) | 별도 `scripts/` 아래 새 파일 권장 |
| 사전학습 YOLO 탐지, 영상 입력·프레임 순회, 비교 로직, Streamlit 화면 | Claude (`detection-ui`) | `src/dashcam_cv/detector.py`, `video.py`, `compare.py`, `compare_ui.py`, `tests/test_compare.py`, `.streamlit/config.toml`, 이 문서 |
| 공용 | 먼저 합의 | `app.py`, `README.md`, `requirements.txt`, `pyproject.toml` |

- `detection-ui`는 `enhancement`의 커밋 `03dec77`을 그대로 병합했을 뿐 `enhancement.py`를 수정하지 않았습니다. 개선 알고리즘 변경은 `enhancement` 브랜치에서만 합니다.
- `app.py`는 비교 탭 연결(`render_compare_tab`)과 모델 로더 워밍업만 바꿨습니다. UI 본문은 `compare_ui.py`에 둬서 `app.py` 충돌을 줄였습니다.
- `main`에는 PR로만 병합합니다.

## enhancement와의 접점 (계약)

비교 화면은 아래만 사용합니다. 바뀌면 `compare.py`를 함께 고쳐야 하니 먼저 알려 주세요.

- `enhance_frame(frame_bgr, config)`: 같은 크기의 uint8 BGR을 반환하고 입력을 수정하지 않음 (`compare.py`는 입력을 읽기 전용으로 넘겨 위반 시 즉시 실패하게 함)
- `PRESETS`의 키 `balanced`, `night` (`original`은 전처리 없음으로 `compare.py`가 직접 처리)

## 비교 화면 (원본·개선 비교 탭)

같은 디코딩 프레임 하나를 `original` / `balanced` / `night` 세 경로에 넣고, **한 번만 로드한 같은 모델·같은 입력 크기(imgsz)·같은 신뢰도·같은 장치**로 탐지합니다. 경로별 입력은 프레임 해시로 동일함을 확인하고, 경로가 공유 입력을 바꾸면 오류를 냅니다.

- 단일 프레임 미리보기 → 구간 처리(시작 프레임·간격·최대 프레임 수·진행률)
- 클래스별 **누적 탐지 수**, 클래스별 평균 신뢰도, 경로별 전처리·탐지 시간
- 시간: 장치 동기화 후 측정. 모델 로드·워밍업(초기 준비 1회)은 프레임별 시간과 분리하고, 첫 프레임과 이후 프레임 통계도 분리
- 저장: `data/output/compare/`에 JSON(설정·요약·프레임별 기록·박스)과 CSV(프레임×경로), 가능하면 3분할 비교 mp4. 기존 파일은 덮어쓰지 않음(Git 제외)
- 영상 선택: `data/input/web_samples/` 안의 파일만 선택 가능(하위 폴더·상위 경로 거부), 또는 업로드(한도 2 GB, `.streamlit/config.toml`)

### 고속 프리셋 선택 (enhancement `3094d01` 연동)

`비교 경로` 선택에서 `fast_balanced`, `fast_night`를 추가할 수 있습니다(기본은 원본·balanced·night, 원본은 항상 포함). 이 프리셋은 NLM 대신 bilateral 필터를 쓰는 **별도 후보 알고리즘**이라 속도가 빨라도 결과 품질이 같다는 뜻이 아닙니다. 경로를 바꾸면 이전 미리보기·요약이 초기화되고, 보고서(JSON)에는 경로별 개선 설정 전체(`enhancement_configs`)를 저장합니다. 비교 영상은 경로가 4개 이상이면 패널을 줄여 폭을 1920 px 이내로 유지합니다.

일괄 실행은 `scripts/batch_compare.py`(GPT 담당, `docs/batch-comparison.md`)가 같은 `compare_frame`을 재사용합니다.

### 결과 초기화와 업로드

영상, 모델·장치, imgsz, 신뢰도, 경로, 프레임 번호, 처리 구간이 바뀌면 영향받는 이전 결과만 지웁니다(GPT가 추가한 `reset_changed_context`). 업로드는 `file_id`로 구분해, 같은 이름·크기의 다른 파일도 새 입력으로 취급하면서 대용량 파일을 화면 갱신마다 해시하지 않습니다.

### 해석 시 주의

- 탐지 수는 프레임마다 센 **누적 탐지 횟수이며 고유 객체 수가 아닙니다**(같은 차가 30프레임에 보이면 30회).
- 정답 라벨이 없으므로 탐지 수·신뢰도의 증감은 **정확도 지표가 아닙니다.** 개선 효과 판단에는 라벨이 있는 평가가 별도로 필요합니다.
- 경로 실행 순서는 프레임마다 회전해 특정 경로가 항상 먼저 실행되는 편향을 줄입니다(표시 순서는 고정). 첫 프레임은 지연 초기화가 섞일 수 있어 이후 통계와 분리해 표시합니다.

### VFR(가변 프레임 간격) 영상

`maryland_*` 클립은 VFR입니다(컨테이너 프레임 수 449 vs 실제 디코딩 189, 프레임 간격 66~1333 ms). 그래서:

- 길이·시각·평균 FPS는 `frame_count/FPS`가 아니라 **프레임별 디코딩 타임스탬프**로 계산합니다(`video.scan_timeline`).
- `CAP_PROP_POS_FRAMES` 시킹이 VFR에서 어긋나는 것을 확인해, VFR은 순차 디코딩으로 접근합니다. CFR 영상은 시킹 후 타임스탬프를 검증하고 어긋나면 순차 디코딩으로 대체합니다.
- 결과 mp4는 고정 FPS로만 쓸 수 있어 원래 재생 시간을 보존하지 못하므로 **VFR 영상의 비교 영상 저장은 비활성화**했습니다. CSV/JSON은 실제 타임스탬프(`timestamp_ms`)로 저장합니다. 시간 보존 저장은 미구현입니다.
- 기존 `영상` 탭은 컨테이너 프레임 수로 진행률을 계산하므로 VFR 영상에서는 진행률이 부정확할 수 있습니다(비교 탭은 해당 없음).

## 알려진 제약

- 1080p 한 프레임의 NLM 화질 개선(balanced/night)이 약 3.9~4.0초(CPU)로 YOLO 탐지(약 7~8 ms)보다 수백 배 느립니다. `fast_*`(bilateral)는 같은 프레임에서 약 0.04초였습니다(Kose 1080p 미리보기, 이 PC 1회 측정). 단 알고리즘이 달라 결과도 다르며, 품질·탐지 결과 동등성은 검증하지 않았습니다.
- 보행자·자전거·오토바이의 실제 존재는 라벨이 없어 확인하지 않았습니다. YOLO 결과는 참고용입니다.
- Mac(MPS)에서는 검증하지 않았습니다.
