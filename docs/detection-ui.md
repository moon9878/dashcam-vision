# 탐지·UI 담당 범위와 비교 화면 (detection-ui)

## 담당 구분

| 영역 | 담당 | 파일 |
|---|---|---|
| 화질 개선 알고리즘·프리셋·개선 영상 저장 | GPT (`enhancement`) | `src/dashcam_cv/enhancement.py`, `scripts/enhance_video.py`, `docs/enhancement.md`, `tests/test_enhancement.py` |
| 일괄 비교 실험 도구 (여러 영상·파라미터 자동 실행) | GPT (예정) | 별도 `scripts/` 아래 새 파일 권장 |
| 사전학습 YOLO 탐지, 영상 입력·프레임 순회, 비교 로직, Streamlit 화면 | Claude (`detection-ui`) | `src/dashcam_cv/detector.py`, `video.py`, `compare.py`, `compare_ui.py`, `tests/test_compare.py`, `.streamlit/config.toml`, 이 문서 |
| 정답 확인 화면·정답 저장 규칙, 평가 실행·재현성 기록·결과 화면, 데이터 경로 해석 | Claude (`detection-ui`) | `annotate.py`, `src/dashcam_cv/annotation_store.py`, `box_editor/index.html`, `evaluation.py`, `eval_runner.py`, `eval_ui.py`, `provenance.py`, `paths.py`, `scripts/evaluate_annotations.py`, `tests/test_eval_runner.py`, `tests/test_paths.py` |
| 공용 | 먼저 합의 | `app.py`, `README.md`, `requirements.txt`, `pyproject.toml` |

- `detection-ui`는 `enhancement.py` 알고리즘을 수정하지 않았습니다(통합은 fast-forward 병합뿐). 개선 알고리즘 변경은 `enhancement` 브랜치에서만 합니다.
- `app.py`는 탭 연결(`render_compare_tab`, `render_evaluation_tab`), 모델 로더 워밍업, 데이터 위치 표시만 바꿨습니다. UI 본문은 별도 모듈에 둬서 `app.py` 충돌을 줄였습니다.
- `main`에는 PR로만 병합합니다.

### GPT가 만든 파일을 `detection-ui`에서 고친 내역 (사용자 요청으로 정답 확인·평가 도구를 완성하면서)

| 파일 | 변경 | 이유 |
|---|---|---|
| `annotate.py` | 전면 재작성(화면만). 저장·백업·충돌·초안·이동 규칙은 `annotation_store.py`로 분리 | 이동·필터·초안·확대·상태 표시 요구. 기존 저장 규칙(저장 직전 재읽기, 다른 프레임 보존, 원자적 교체)은 유지·강화 |
| `box_editor/index.html` | 확대·이동·박스 표시 전환·저장 안 된 편집 표시 추가. 좌표 변환 단일화 | 확대 화면에서 그린 좌표를 원본 픽셀로 정확히 변환 |
| `evaluation.py` | `match_frame`(TP/FP/FN 쌍 반환), 예측 박스 클리핑, 불리언 좌표 거부 추가. `score_frame`은 같은 결과 | 오탐·미검출 사례 화면과 정확성 테스트 |
| `scripts/evaluate_annotations.py` | 로직을 `eval_runner.py`로 이동한 얇은 CLI. 옵션 `--preliminary-confirmed-only`, `--include-ai-reference` 추가, 기존 옵션·`load_reviewed`·`evaluate` 이름 유지 | 예비 평가를 명시적으로 선택하고 UI에서도 같은 코드를 쓰기 위해 |
| `tests/test_evaluation.py` | `patch` 대상만 `dashcam_cv.eval_runner.*`로 변경(검증 내용 동일) | 로직 이동 |
| `scripts/prepare_evaluation.py`, `scripts/batch_compare.py` | 기본 입력·출력 경로를 `paths`로 교체 | worktree에서 실행해도 데이터를 찾도록 |

## 정답 확인·평가의 인터페이스 (계약)

**`annotation_store`** — 상태: `human`(reviewed이고 AI 검토가 아님) / `ai_reference`(`annotation_method=ai_visual_review` 또는 `human_verified=false`) / `unconfirmed`(reviewed=false). 이전 형식(`annotation_method` 없음, reviewed=true)은 `human`으로 취급합니다. 저장은 `save_frame(...)`만 거칩니다. 저장 전 `annotation_backups/`에 백업, 잠금 후 재읽기, 화면이 본 리비전과 다르면 `SaveConflict`, 사용자 확인 프레임 수정은 `allow_human_overwrite`가 있어야 가능합니다. 임시 편집은 `drafts.json`에만 보관하며 정답이 아닙니다. 전체 초기화·일괄 덮어쓰기 함수는 없습니다.

**`eval_runner.run_evaluation(dataset, mode, paths, ...)`** — `mode`는 `full` / `prelim_human` / `prelim_with_ai`. 항상 **새 폴더**(`evaluation_*`, `evaluation_prelim_human_*`, `evaluation_prelim_ai_included_*`)에 `evaluation.json`(schema 2), `metrics.csv`, `cases.csv`를 씁니다. 미확인 프레임은 `full`에서는 오류, 예비 모드에서는 제외 목록(`selection.excluded`)에 이유와 함께 기록합니다. 사용 프레임 ID, 장수, 영상별·라벨 출처별 개수와 비율, 정답 부분집합 해시, 정답 없는 클래스, 모델 가중치 SHA-256, 커밋·브랜치·수정 여부·diff 해시, 패키지 버전, 장치, 설정, 개선 설정 전체, 측정 방법을 기록합니다. 중간 실패는 `status`(`partial`/`failed`)와 오류로 남기고 `EvaluationError`를 냅니다. `staleness(report, dataset, current_settings)`가 정답·이미지·개선 프리셋·설정이 바뀐 결과를 걸러 냅니다.

**실행 순서 회전**은 `compare.compare_frame` 한 곳에서만 합니다(`sequence_index`).

**`paths`** — 데이터 루트 우선순위: `DASHCAM_DATA_ROOT` → worktree면 메인 체크아웃의 `data/` → `<프로젝트>/data`. 해석만 하고 폴더를 만들거나 내려받지 않습니다. 가상환경이 `pip install -e .`로 메인 체크아웃의 `src`를 가리키므로, 다른 worktree의 `src`를 쓰려면 `PYTHONPATH`를 지정해야 합니다.

## 시작 시 동작

앱을 열거나 영상을 고르는 것만으로는 모델을 불러오거나 내려받지 않습니다(비교 탭은 첫 비교 버튼, 평가 탭은 `평가 실행`, 정답 확인은 자동 제안이 필요할 때). 영상 수집·다운로드와 기존 결과 덮어쓰기는 앱이 자동으로 하지 않습니다.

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

### 평가 결과 재사용 보완 (이번 갱신)
`eval_runner`: `report_*` 해석 함수, `validate_report`, `case_ground_truth`, 스키마 3(정답 식별자에 `label_protocol`, 정답 스냅샷, AI 포함 시 예비 처리). `eval_ui`: 기준 미상 결과의 표 숨김, 과거 기록 표시, 사례 보기 제한, 손상 보고서 처리. 자세한 규칙은 `docs/ground-truth-evaluation.md`. 회귀 테스트는 `tests/test_eval_report_reuse.py`.
