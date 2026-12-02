> **한 번에 받기(소스코드 + 시연 실행):** [Releases의 vision-demo-2026.12.02.zip](https://github.com/moon9878/dashcam-vision/releases/tag/presentation-v2026.12.02)을 받아 압축을 풀고, Windows는 `start_windows.bat`, macOS는 `start_macos.command`를 실행하면 브라우저에서 `http://127.0.0.1:8765/`가 열립니다. Python 3.10 이상만 있으면 되고(pip 설치·GPU·인터넷 불필요), 이 저장소의 전체 소스코드는 ZIP 안의 `source/` 폴더에 들어 있습니다.
>
> **발표용 비교 시연:** [실행·발표 설명서](presentation-demo/README.md) · **실험 코드와 결과:** [experiments/](experiments/README.md)
> 전통기법·단일/반복/교차 모델·YOLO 결과를 Python 표준 라이브러리만으로 재생합니다. 아래의 기존 Streamlit 개발 앱과 별도입니다.

# 저화질 블랙박스 화질 개선 및 YOLO 객체 탐지

Windows 데스크톱(RTX 4060 Ti/CUDA)과 Apple Silicon Mac(MPS)에서 같은 코드를 개발하기 위한 초기 프로젝트입니다. OpenCV 기반의 보수적인 화질 개선과 Ultralytics의 **사전학습 YOLO 가중치 추론만** 포함합니다. 학습 코드는 포함하지 않습니다.

## 현재 구조

```text
app.py                       Streamlit 이미지 데모
src/dashcam_cv/device.py     CUDA → MPS → CPU 자동 선택
src/dashcam_cv/enhancement.py OpenCV 화질 개선
src/dashcam_cv/detector.py   사전학습 YOLO 추론 전용 래퍼
scripts/setup_windows.ps1    Windows/CUDA 환경 설치
scripts/setup_macos.sh       macOS/MPS 환경 설치
scripts/verify_env.py        패키지·장치·기본 연산 검증
```

## Windows 설치

PowerShell에서 프로젝트 폴더로 이동한 뒤 실행합니다.

```powershell
winget install -e --id Python.Python.3.11
Set-ExecutionPolicy -Scope Process Bypass
.\scripts\setup_windows.ps1
.\.venv\Scripts\python.exe -m streamlit run app.py
```

설치 스크립트는 PyTorch CUDA 12.8 휠을 먼저 설치한 후 나머지 패키지를 설치합니다. NVIDIA 드라이버는 시스템에 별도로 설치되어 있어야 합니다.

## MacBook Air M4 설치

터미널에서 저장소를 복제한 뒤 실행합니다.

```bash
xcode-select --install
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)" # Homebrew가 없을 때만
brew install python@3.11 git
chmod +x scripts/setup_macos.sh
./scripts/setup_macos.sh
.venv/bin/python -m streamlit run app.py
```

Apple Silicon용 공식 PyTorch 휠은 MPS를 포함합니다. `verify_env.py` 결과의 `selected`가 `mps`인지 확인하세요. 일부 연산이 MPS에서 지원되지 않으면 현재 장치 선택 코드를 일시적으로 CPU로 바꿔 비교할 수 있습니다.

## 검증

설치 후 운영체제에 맞는 명령을 실행합니다.

```powershell
# Windows
.\.venv\Scripts\python.exe scripts\verify_env.py
```

```bash
# macOS
.venv/bin/python scripts/verify_env.py
```

검증 스크립트는 OpenCV 화질 개선, PyTorch 텐서 연산, CUDA/MPS/CPU 선택, 주요 패키지 버전을 확인합니다. 첫 YOLO 탐지 때 `yolo11n.pt`가 자동 다운로드되므로 인터넷 연결이 필요합니다.

## GitHub 협업 방식

원격 저장소를 만든 뒤 최초 1회:

```bash
git init -b main
git add .
git commit -m "chore: initialize cross-platform CV project"
git remote add origin <GITHUB_REPOSITORY_URL>
git push -u origin main
```

역할별 브랜치는 다음처럼 유지합니다.

```bash
# GPT: 화질 개선
git switch -c enhancement
git push -u origin enhancement

# Claude: 탐지 및 UI
git switch main
git switch -c detection-ui
git push -u origin detection-ui
```

각 컴퓨터에서는 작업 시작 전에 `git fetch --all --prune`과 `git pull --ff-only`를 실행하고, 기능 브랜치에서 커밋한 후 GitHub Pull Request로 `main`에 병합하세요. 두 역할이 함께 건드릴 가능성이 큰 `app.py`, `requirements.txt`, `README.md`는 먼저 담당 범위를 합의하는 편이 안전합니다.

VS Code에서 처음 열 때 `Python: Select Interpreter`를 실행해 프로젝트의 `.venv`를 선택하세요. Windows와 macOS의 가상환경 실행 파일 위치가 달라 공용 설정에는 `.venv` 폴더만 지정해 두었습니다.

## 데이터와 모델 관리

- 원본 영상/이미지는 `data/input/`, 결과는 `data/output/`에 두며 Git에는 올리지 않습니다.
- 다운로드한 `.pt`, `.onnx`, `.engine`, Core ML 파일과 `runs/`도 Git에서 제외됩니다.
- 대용량 원본을 공유해야 한다면 Git 대신 Drive/S3 또는 Git LFS를 별도로 사용하세요.
- 개인정보가 포함된 번호판·얼굴 영상은 저장소에 커밋하지 마세요.

## 참고

HWP/HWPX 제안서는 현재 프로젝트 폴더와 상위 접근 범위에서 발견되지 않아 반영하지 못했습니다. 파일을 이 폴더에 추가하면 요구사항을 코드와 README에 반영할 수 있습니다.
