# 저화질 블랙박스 화질 개선 및 YOLO 객체 탐지

저화질 블랙박스 영상에 OpenCV 화질 개선을 적용하기 전후를 **같은 프레임·같은 사전학습 YOLO 조건**에서 비교하고, 사람이 확인한 정답 박스로 탐지 결과를 평가하는 프로젝트입니다. **모델 학습은 하지 않습니다.** 사전학습 가중치 추론만 사용합니다.

> 현재 확인된 정답은 일부 프레임뿐입니다. 평가 결과는 **예비 결과**이며 전체 성능이나 "화질 개선으로 정확도가 좋아졌다"는 결론으로 쓸 수 없습니다. 자세한 한계는 아래 [해석 시 주의](#해석-시-주의)를 읽으세요.

## 무엇을 할 수 있나

| 기능 | 위치 | Windows(RTX 4060 Ti) 검증 | Mac(MPS) |
|---|---|---|---|
| 이미지 / 영상 프레임별 탐지 | `app.py` 이미지·영상 탭 | 검증함 | **미검증** |
| 원본 · balanced · night · fast_balanced · fast_night 같은 프레임 비교 | `app.py` 원본·개선 비교 탭 | 검증함 | **미검증** |
| 정답 박스 확인 (확대·이동·초안·백업) | `streamlit run annotate.py` | 검증함 | **미검증** |
| 정답 기반 예비 평가와 오탐·미검출 사례 보기 | `app.py` 정답 평가 탭, `scripts/evaluate_annotations.py` | 검증함 | **미검증** |
| 여러 영상 일괄 비교 | `scripts/batch_compare.py` | 검증함 | **미검증** |

## 다른 장비에서 이어하기

최신 데스크톱 인계 브랜치는 `desktop-demo`입니다. Windows·Mac 설치, 상태 확인, 실행, 로컬 데이터 전달과 다음 경량화 작업은 [재개 안내](docs/CONTINUE.md)를 먼저 읽으세요. `python scripts/resume.py --check`로 현재 장비 상태를 확인할 수 있습니다. Mac 실행은 아직 미검증입니다.

## 독립 데스크톱 시연판

브라우저 없이 별도 창에서 원본·개선 영상 비교, 자동 탐지, 재생·일시정지와 결과 저장을 사용할 수 있습니다. 개발 환경 실행은 `.\.venv\Scripts\python.exe desktop.py`이며, 추가 설치·EXE 빌드와 제한 사항은 [데스크톱 안내](docs/desktop-demo.md)를 참고하세요. 정답 확인·평가는 기존 Streamlit 앱에서 사용합니다.

## 처음부터 따라 하기 (Windows)

PowerShell에서 프로젝트 폴더로 이동해 순서대로 실행합니다. 모든 명령은 프로젝트 폴더(저장소 루트)에서 실행합니다.

**1. 설치와 환경 확인**

```powershell
winget install -e --id Python.Python.3.11
Set-ExecutionPolicy -Scope Process Bypass
.\scripts\setup_windows.ps1
.\.venv\Scripts\python.exe scripts\verify_env.py
```

`verify_env.py`의 `"status": "ok"`와 `device.selected`(`cuda:0`)를 확인합니다. 설치 스크립트는 PyTorch CUDA 12.8 휠을 먼저 설치합니다. NVIDIA 드라이버는 따로 설치되어 있어야 합니다. 첫 탐지 때 `yolo11n.pt`가 자동으로 내려받아지므로 인터넷이 필요합니다(앱 시작만으로는 다운로드하지 않습니다).

**2. 앱 실행**

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

**3. 샘플 영상 선택**

`원본·개선 비교` 탭에서 `로컬 샘플`을 고르면 `data/input/web_samples/`의 영상 목록이 나옵니다. 이 폴더 밖의 파일은 선택할 수 없습니다. 영상은 Git에 없으므로 직접 준비해야 합니다. 출처·이용 조건·구간은 `data/input/web_samples/manifest.csv`와 `SOURCES.md`에 있습니다(이 두 파일도 로컬 전용입니다). 큰 영상은 업로드(최대 2 GB)보다 로컬 샘플 선택이 빠릅니다. 프레임 번호 슬라이더로 한 장을 미리 본 뒤 구간을 처리하세요. 1080p의 NLM 화질 개선(balanced/night)은 프레임당 약 4초가 걸리므로 처리 프레임 수를 작게 시작하세요.

**4. 정답 평가 이미지 준비 (최초 1회)**

```powershell
.\.venv\Scripts\python.exe -m scripts.prepare_evaluation
```

대표 영상 4개에서 10장씩 원본 해상도 PNG를 새 폴더 `data/output/evaluation_40/`에 만듭니다. 이미 폴더가 있으면 덮어쓰지 않고 중단합니다.

**5. 정답 확인**

```powershell
.\.venv\Scripts\python.exe -m streamlit run annotate.py -- --dataset data/output/evaluation_40
```

- 왼쪽에서 상태를 고릅니다: `미확인`, `AI 참고`, `사용자 확인`. 상태 배지와 "작성 출처", AI가 남긴 "검토 사유"가 프레임마다 표시됩니다.
- `다음 미확인`으로 확인할 프레임을 순서대로 이동합니다. `◀ 이전` / `다음 ▶`은 현재 필터 안에서 이동합니다.
- YOLO가 먼저 박스를 제안합니다(빈 프레임). 박스를 끌어 이동하고 모서리를 끌어 크기를 바꿉니다. 클래스·좌표를 바꾸거나 삭제·추가할 수 있습니다.
- 작은 객체는 `확대`(1~8×) 후 `화면 이동` 동작이나 마우스 오른쪽 버튼 드래그로 봅니다. 확대 화면에서 그린 좌표도 항상 **원본 픽셀 좌표**입니다. `박스 표시`(또는 B 키)로 박스를 숨겨 원본을 봅니다.
- 저장하지 않은 편집이 있으면 경고가 뜨고, 다른 프레임으로 이동해도 초안으로 보관됩니다(정답으로 확정되지는 않습니다).
- 대상 전체를 확인했다는 체크 후 `정답 저장·확인 완료`(또는 `저장하고 다음 미확인으로`)를 누릅니다. 저장할 때마다 `annotation_backups/`에 이전 상태가 백업됩니다. 이미 확인한 프레임을 고치려면 "확인된 정답 수정" 체크가 필요합니다.
- **라벨링 기준(`all_visible_v1`)**: car/bus/truck/person/bicycle/motorcycle 중 **보이는 모든 대상을 크기·거리와 상관없이** 라벨링합니다. 가려진 객체는 보이는 범위에 표시하고, 그림자·반사처럼 객체가 아닌 것은 표시하지 않습니다. 모든 영상에 똑같이 적용하세요.
- 먼 작은 객체가 많으므로 자동 제안 기본값을 입력 크기 1280·신뢰도 0.15로 두었습니다(프레임 0에서 제안이 26개→42개). 제안을 넉넉히 받아 틀린 박스를 지우고, 제안이 없는 작은 객체는 확대해서 직접 추가하세요.
- 이 기준이 정해지기 전에 확인된 프레임은 "이전 기준" 경고가 표시됩니다. 다시 확인해 저장하면 새 기준으로 기록되고, 평가 보고서도 기준별 프레임 수와 경고를 남깁니다.

**6. 예비 평가와 결과 보기**

앱의 `정답 평가` 탭에서 평가 범위를 고르고 `평가 실행`을 누르거나, 명령줄로 실행합니다.

```powershell
# 사용자가 확인한 프레임만 (예비 평가)
.\.venv\Scripts\python.exe -m scripts.evaluate_annotations --preliminary-confirmed-only

# AI 참고 라벨까지 포함 (별도 폴더·제목으로 저장되는 예비 결과, 사람 검증 정답 기반이 아님)
.\.venv\Scripts\python.exe -m scripts.evaluate_annotations --preliminary-confirmed-only --include-ai-reference

# 전체 평가: 모든 프레임이 확인 완료일 때만 실행됩니다
.\.venv\Scripts\python.exe -m scripts.evaluate_annotations
```

결과는 `data/output/evaluation_40/evaluation_prelim_human_<시각>/` 같은 **새 폴더**에 저장됩니다(`evaluation.json`, `metrics.csv`, `cases.csv`). 탭에서는 클래스별 TP/FP/FN·Precision·Recall·F1, 처리 시간, 같은 프레임의 오탐·미검출 겹쳐 보기, 다운로드를 제공합니다. 정답·이미지·개선 설정·화면 설정이 결과 생성 이후 바뀌면 그 결과는 "현재 결과로 사용할 수 없음"으로 표시되고 숫자가 기본으로 숨겨집니다.

## 해석 시 주의

- 고정 신뢰도(기본 0.25)·IoU(0.5) 기준의 객체 단위 Precision/Recall/F1입니다. **mAP가 아니며** 공식 COCO 수치와 비교할 수 없습니다.
- 소수의 관련 프레임(같은 영상에서 뽑은 장면)이라 독립 표본이 아닙니다. 일반화 성능을 뜻하지 않습니다.
- **예비 평가는 전체 40장의 성능이 아닙니다.** 결과 파일에 사용·제외 프레임 ID, 사용 장수, 사람/AI 라벨 비율이 기록됩니다. 미확인 프레임은 자동 승인되지 않고 제외 목록에 남습니다.
- AI 참고 라벨은 사람이 검증한 정답이 아닙니다. YOLO 제안을 수정해 만들었으므로 YOLO 결과(특히 원본 경로)에 유리하게 치우칠 수 있습니다.
- 정답이 한 개도 없는 클래스는 "성능 미확인"입니다.
- 탐지 수는 프레임마다 센 **누적 탐지 횟수**이며 고유 객체 수가 아닙니다.
- 정답 박스가 느슨하거나 먼 작은 객체를 라벨링하지 않으면 정당한 탐지도 FP로 집계됩니다. 결과 화면의 "오탐·미검출 사례"로 라벨 자체를 함께 점검하세요.
- `fast_*`(bilateral)는 NLM(balanced/night)과 다른 알고리즘입니다. 빠르다는 것이 품질이 같다는 뜻은 아닙니다.

## 데이터 위치

기본값은 프로젝트의 `data/`(`input/`, `output/`)입니다. git worktree(예: `.worktrees/enhancement`)에서 실행하면 메인 체크아웃의 `data/`를 자동으로 사용합니다. 명시적으로 지정하려면 환경변수를 설정합니다.

```powershell
$env:DASHCAM_DATA_ROOT = "D:\dashcam-data"      # input/ 과 output/ 을 포함하는 폴더
$env:DASHCAM_INPUT_DIR  = "D:\videos"            # (선택) input 만 따로
$env:DASHCAM_OUTPUT_DIR = "D:\results"           # (선택) output 만 따로
```

앱 사이드바와 정답 확인 화면에 실제 사용 중인 위치가 표시됩니다. 경로를 해석하기만 할 뿐 폴더를 만들거나 데이터를 내려받지 않습니다.

> **worktree 주의**: 가상환경은 `pip install -e .`로 설치되어 `dashcam_cv`가 **메인 체크아웃의 `src`**를 가리킵니다. 다른 worktree에서 그 브랜치의 `src` 변경을 쓰려면 실행 전에 `$env:PYTHONPATH = "<worktree경로>\src"`를 지정하세요.

## 구조

```text
app.py                          Streamlit 앱 (이미지 / 영상 / 원본·개선 비교 / 정답 평가)
annotate.py                     정답 박스 확인 화면
src/dashcam_cv/
  detector.py                   사전학습 YOLO 추론 전용 래퍼
  device.py                     CUDA → MPS → CPU 선택
  enhancement.py                OpenCV 화질 개선과 프리셋 (GPT 담당)
  video.py                      프레임 타임스탬프 타임라인(VFR 대응), 프레임 순회
  compare.py / compare_ui.py    같은 프레임 비교와 화면 (실행 순서 회전은 compare_frame 한 곳)
  annotation.py                 YOLO 박스 제안
  annotation_store.py           정답 저장 규칙: 상태·백업·충돌 방지·초안·이동
  box_editor/index.html         확대·이동 가능한 박스 편집기
  evaluation.py                 IoU 일대일 매칭, TP/FP/FN, 지표
  eval_runner.py / eval_ui.py   예비·전체 평가 실행, 결과 무효화, 결과 화면
  provenance.py                 모델 해시·커밋·패키지·장치·측정 방법 기록
  paths.py                      데이터 루트 해석
scripts/                        setup, verify_env, prepare_evaluation, batch_compare, evaluate_annotations
docs/                           detection-ui.md, enhancement.md, batch-comparison.md, ground-truth-evaluation.md
tests/                          자동 테스트
```

## 테스트

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

모델 가중치 없이 도는 단위 테스트이고, 영상·정답 데이터가 없어도 통과해야 합니다.

## GitHub 협업 방식

- GPT: `enhancement`(화질 개선, 일괄 비교 도구), Claude: `detection-ui`(탐지, 정답 확인, 평가, UI), `main`은 PR로만 병합합니다.
- 다른 사람이 쓰는 폴더의 브랜치를 바꾸지 마세요. 필요하면 별도 worktree를 쓰세요: `git worktree add .worktrees/<이름> <브랜치>` (`.worktrees/`는 Git에서 제외됩니다).
- 작업 시작 전 `git fetch --all --prune`, 병합은 `git pull --ff-only` 또는 PR로 합니다.
- 공용 파일(`app.py`, `README.md`, `requirements.txt`)을 크게 바꾸기 전에 `docs/detection-ui.md`의 담당 범위를 확인하세요.

## 데이터와 모델 관리 (Git에 올리지 않는 것)

- 영상, 평가 이미지, 정답(`annotations.json`·백업·초안), 실험 결과, 모델 가중치(`*.pt` 등), `.env`/비밀정보는 모두 Git에서 제외됩니다. 코드와 문서만 커밋합니다.
- 앱은 시작할 때 영상을 수집하거나 모델을 받거나 기존 결과를 덮어쓰지 않습니다. 모델은 첫 탐지 때 한 번 받아집니다.
- 번호판·얼굴이 보이는 원본은 로컬 분석용입니다. 공개 보고서에 쓸 이미지는 가림이 필요합니다.
- CC BY·CC BY-SA 영상을 결과물에 쓰면 저작자·출처·라이선스를 표시하세요(`SOURCES.md` 참고).

## MacBook Air M4 설치 (미검증)

아래 절차는 준비만 되어 있고 **Mac에서 실행해 검증하지 않았습니다.**

```bash
xcode-select --install
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)" # Homebrew가 없을 때만
brew install python@3.11 git
chmod +x scripts/setup_macos.sh
./scripts/setup_macos.sh
.venv/bin/python scripts/verify_env.py
.venv/bin/python -m streamlit run app.py
```

`verify_env.py`의 `selected`가 `mps`인지 확인하세요. 일부 연산이 MPS에서 지원되지 않으면 CPU와 비교해 보세요. 명령의 경로 구분자와 `PYTHONPATH` 지정은 `.venv/bin/python`, `export PYTHONPATH=...` 형식으로 바꿔야 합니다.

VS Code에서 처음 열 때 `Python: Select Interpreter`로 프로젝트의 `.venv`를 선택하세요.
