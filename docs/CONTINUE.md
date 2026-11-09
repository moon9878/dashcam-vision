# 다음 장비에서 바로 이어하기

업데이트: 2026-11-10. GitHub: https://github.com/moon9878/dashcam-vision
인계 브랜치: **desktop-demo**. `main`에는 병합하지 않는다.

## 완료한 작업

- 기존 Streamlit UI와 별도로 PySide6 독립 데스크톱 화면을 구현했다.
- 영상 열기, 같은 프레임의 원본/개선 자동 탐지, 탐지 재생·일시정지·중지, MP4·JSON·CSV 저장을 제공한다.
- 기존 검토 커밋 `19f1802` 위에 데스크톱 코드와 문서를 추가했다.
- Windows RTX 4060 Ti에서 CUDA 실제 추론, EXE 실행, 실제 도하 영상 30프레임 저장 및 전체 디코딩을 확인했다. 전체 테스트 84개 통과.
- Qt 검사에 필요한 패키지가 없는 환경에서는 데스크톱 3개 테스트가 skip된다. skip을 검증 성공으로 세지 않는다.
- 정답 편집·평가는 기존 Streamlit에서 제공한다. 정답 확인은 보류 상태이며 정확도 개선 결론을 내리지 않았다.

## 지금 결정된 다음 방향

배포 폴더 약 4.58 GiB 중 PyTorch/CUDA가 약 4 GiB다. 사용자가 다른 경량화 방법을 요청했고 ONNX + DirectML, Windows ML, NCNN/Vulkan을 조사했다. **아직 ONNX 변환·경량 엔진 구현은 하지 않았다.**

다음 개발 시 기존 PyTorch판을 유지한 채 별도 배포용 탐지 모듈을 만든다. Windows에서는 ONNX + DirectML을 먼저 소규모 검증하는 방안이 유력하지만 확정 구현은 아니다. Mac에서 DirectML을 설치·실행하지 않는다. Mac은 우선 기존 PyTorch/MPS 데스크톱 동작부터 검증하고 ONNX CPU/CoreML 경로는 별도 조사한다. ONNX 변환은 재학습이 아니다. 양자화·보정·학습을 임의 수행하지 않는다.

단순히 `.pt`를 `.onnx`로 바꾸고 Ultralytics로 읽으면 PyTorch가 계속 포함될 수 있다. 경량 배포에서는 UI → 비교 모듈 → 탐지기/장치 모듈의 PyTorch import까지 분리해야 한다. letterbox·RGB 변환·정규화·좌표 환산·NMS·클래스 이름을 기존 모델과 맞추고 같은 원본 프레임으로 수치·박스·처리 시간을 비교한다. 런타임이 달라진 결과를 기존 평가에 섞지 않는다.

## 새 컴퓨터에서 저장소 준비

새 폴더에서 최초 한 번:

```text
git clone --branch desktop-demo https://github.com/moon9878/dashcam-vision.git
cd dashcam-vision
```

이미 저장소가 있다면 먼저 `git status --short --branch`로 확인한다. 변경이 없고 다른 작업과 충돌하지 않을 때만 아래를 실행한다. 변경이 있으면 먼저 보존하며 강제 checkout/reset하지 않는다.

```text
git fetch origin
git switch desktop-demo
git pull --ff-only origin desktop-demo
```

브랜치가 다른 worktree에서 사용 중이면 그 worktree를 사용한다. 현재 Windows 원본 폴더는 Claude의 `detection-ui`이며 로컬 수정이 남아 있을 수 있다. 데스크톱 인계본은 `.worktrees/desktop-demo`에 별도로 보관했다. 이 폴더의 `.venv`를 새로 만들 필요 없이 원본의 Python으로 실행할 수 있지만, 기본 권장은 새 장비의 독립 clone과 해당 장비 전용 `.venv`다.

## Windows

새 장비의 저장소 루트에서 Python 3.11 설치 후:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup_windows.ps1
.\.venv\Scripts\python.exe -m pip install -r requirements-desktop.txt
.\.venv\Scripts\python.exe scripts\resume.py --check
.\.venv\Scripts\python.exe scripts\resume.py --desktop
```

이미 현재 장비 환경이 준비돼 있다면 설치 두 줄은 생략하고 상태 확인과 실행만 한다. NVIDIA 드라이버와 CUDA 선택 결과를 확인한다. Windows EXE 빌드는 `scripts/build_desktop.ps1`이며 상세 내용은 `docs/desktop-demo.md`에 있다.

## MacBook Air M4

터미널에서 저장소 루트로 이동 후 Python 3.11이 없으면 Homebrew로 설치한다.

```bash
brew install python@3.11
bash scripts/setup_macos.sh
.venv/bin/python -m pip install -r requirements-desktop.txt
.venv/bin/python scripts/resume.py --check
.venv/bin/python scripts/resume.py --desktop
```

Python 3.11이 이미 있으면 brew 줄을 생략한다. CUDA를 설치하지 않는다. 상태 확인에서 `mps`가 선택됐는지 확인하고 실제 영상 한 프레임 추론과 짧은 구간 저장을 검증한다. **Mac 설치·MPS·Qt 창·저장·배포는 현재 미검증**이다. Windows `.exe`는 Mac에서 실행되지 않으며 `.app` 제작은 별도 작업이다. `.venv`를 Windows에서 복사하지 않는다.

## 모델·영상·정답 준비

GitHub에는 영상·가중치·정답·실험 결과·EXE·가상환경이 없다. clone만으로 로컬 자료가 생기지 않는다.

- 모델: 신뢰할 수 있는 기존 `yolo11n.pt`를 프로젝트 루트로 복사한다. 없다면 준비된 개발 환경에서 `python -c "from ultralytics import YOLO; YOLO('yolo11n.pt')"`로 공식 다운로드 경로를 사용한다. 이는 추론용 모델 준비이며 학습하지 않는다.
- 영상: 기존 `data/input/web_samples/`를 출처·manifest·이용 조건 문서와 함께 장비 사이에 전달한다. 새 경로에서도 같은 원본 파일을 유지한다.
- 정답: 이어서 확인하려면 `data/output/evaluation_40/` 폴더 전체(이미지·annotations·백업·이전 결과)를 별도로 안전하게 복사한다. 일부만 옮겨 기존 정답을 덮어쓰지 않는다. OS 간 절대 원본 경로는 달라질 수 있으므로 평가 보고서의 경로·이미지 해시를 확인하고 파일을 임의 재작성하지 않는다.
- 큰 EXE 빌드 폴더와 `.venv`는 동기화할 필요가 없다. 외부 데이터 폴더를 쓰려면 `DASHCAM_DATA_ROOT`를 설정한다(안에는 input/과 output/이 있어야 한다).
- 새 장비에 샘플이 없으면 직접 준비한 실제 주행 영상을 **영상 열기**에서 선택할 수 있다. 과거 샘플 검증을 새 장비 검증으로 간주하지 않는다.

## 시작할 때 확인할 명령

```text
python scripts/resume.py --check
python scripts/resume.py --desktop
python scripts/resume.py --web
python scripts/resume.py --annotate
```

각 장비의 `.venv` Python으로 호출하는 것이 가장 확실하다. 일반 Python으로 호출해도 현재 저장소에 장비 전용 `.venv`가 있으면 그 Python을 사용한다. `--check`는 설치·다운로드·git pull·정답 수정을 하지 않는다. Python 3.11 또는 데스크톱 패키지가 없으면 종료 코드 1로 누락 상태를 알린다.

## 다음 대화에 붙여넣을 문장

> 이 저장소의 AGENTS.md와 docs/CONTINUE.md를 읽고 현재 장비·브랜치·변경 사항을 확인해 줘. 기존 데스크톱 시연판을 보존하고, Windows면 ONNX 경량 추론 후보를 먼저 비교 검증해 줘. Mac이면 기존 MPS 데스크톱 실행부터 검증하고 Windows 전용 DirectML은 설치하지 마. 모델은 학습하지 않고, 정답·과거 평가·원본 영상은 변경하지 마. 실제 검증과 미검증을 구분해 줘.
