# 저화질 도로 영상 개선 비교 — 발표용 로컬 시연

팀원 컴퓨터에서 `http://127.0.0.1:8765`를 열어 **전통기법·학습 모델·반복/교차 적용의 저장된 결과**를 비교합니다. Windows/macOS/Linux, Python 3.10 이상과 최신 Chrome/Edge/Safari가 필요합니다. 시연 실행에는 pip 설치, GPU, PyTorch, OpenCV, 모델 가중치가 필요 없습니다.

## 가장 빠른 시작: 실행용 ZIP

1. [GitHub Releases](https://github.com/moon9878/dashcam-vision/releases)에서 **vision-demo-2026.12.02.zip**을 받습니다. `Source code (zip)`은 코드만 있으므로 발표용 데이터가 포함된 이름의 파일을 고르세요. 공개 저장소이므로 GitHub 계정이나 로그인 없이 다운로드할 수 있습니다.
2. ZIP 전체를 압축 해제합니다. 압축파일 안에서 직접 실행하면 안 됩니다.
3. Windows는 `start_windows.bat`, macOS는 `start_macos.command`, Linux는 `start_linux.sh`를 실행합니다.
4. 브라우저가 열리면 소스·열화 조건과 비교 방식을 고릅니다. 자동으로 안 열리면 `http://127.0.0.1:8765/`에 접속합니다.
5. 시연이 끝날 때 터미널에서 Ctrl+C를 누릅니다. 터미널 창을 닫으면 서버도 종료됩니다.

### 터미널 실행

```powershell
# Windows: vision-demo 폴더에서
py -3 serve.py
# 다른 프로그램이 8765 포트를 쓰는 경우
py -3 serve.py --port 8767
```

```bash
# macOS / Linux: vision-demo 폴더에서
python3 serve.py
# 실행 파일의 실행 권한이 없을 때도 위 명령으로 실행 가능
python3 serve.py --port 8767 --no-browser
```

Python이 없으면 [python.org](https://www.python.org/downloads/)에서 Python 3.10 이상을 설치하세요. Windows 설치 시 Python 실행 경로 추가 옵션을 확인하세요. 모델·패키지는 자동 다운로드하지 않습니다. ZIP을 받은 뒤에는 시연 중 인터넷이 없어도 됩니다.

## 발표 자료를 만들 때 읽을 순서

- [발표 설명서](docs/PRESENTATION_GUIDE.md): 연구 질문, 왜 각 기법을 골랐는지, 원리, 발표 순서와 예상 질문
- [실험 결과와 해석](docs/RESULTS.md): 14개 입력의 실제 평균, 전통기법/모델/재입력 비교, 해석 가능한 범위
- [코드와 데이터 흐름](docs/CODE_WALKTHROUGH.md): 원본 처리 코드와 공유용 재생 서버의 역할, 파일별 읽는 순서
- [실행·녹화 안내](docs/DEMO_RUNBOOK.md): 화면 조작, 추천 장면, 문제 해결
- [출처와 이용 조건](docs/SOURCES.md): 원본 데이터·모델·지표 공식 출처

## 포함 범위

- 소스 장면 2개 × 합성 열화 7종 = 입력 14개, 각 60프레임·30fps·2초·640×360
- 원본 입력 포함 비교 방식 12개, UI 선택지 8개, 화질 기록 10,080행
- 참조를 포함한 YOLO 기록 10,920행, 저장 MP4 588개, 표·그래프·중간 프레임 모자이크
- 원본 실험을 수행한 프로젝트 코드 `research-code/`(참고·개발용)
- 이 저장소 전체의 소스코드 스냅숏 `source/`(Streamlit 앱, 시연 코드, `experiments/` 측정 코드와 결과 포함)

**이 ZIP은 결과 재생용입니다.** 파일 크기를 줄이기 위해 개별 평가 프레임 PNG와 모델 가중치·외부 모델 소스는 포함하지 않습니다. MP4는 표시용이며 저장된 PSNR/SSIM/LPIPS 등은 이전 실행에서 박스 없는 PNG로 계산한 값입니다. 공유용 패키지의 실행 속도는 모델의 추론 속도가 아닙니다. 새 영상 추론이나 모든 실험의 재실행에는 원본 입력·프레임·가중치·별도 Python 환경을 준비해야 합니다.

`Source code (zip)` 또는 Git clone만 받은 경우에는 실행용 ZIP을 추가로 받아 사용하세요. 코드만 다운로드한 폴더에서 시연 데이터를 찾지 못하면 서버가 안내와 함께 종료됩니다.

기존 저장소 루트의 Streamlit 앱은 별도 개발 앱이며 이 발표용 시연과 실행 명령이 다릅니다. 발표용은 이 폴더의 `serve.py`를 실행하세요.

## 화면 예시

![CLAHE 비교 영상과 프레임 그래프](docs/demo-preview.png)
