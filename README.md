# 훼손된 블랙박스 영상의 화질 개선 비교와 객체 탐지 영향 분석

컴퓨터비전 팀프로젝트 10조. 어둡고 손상된 도로 영상에 전통 화질 개선 기법(감마 보정, CLAHE)과 저조도 개선 모델(Zero-DCE++, SCI, RUAS)을 적용하고, 화질 지표와 YOLO26n 객체 탐지 결과가 어떻게 달라지는지 같은 조건에서 비교했습니다.

> **한 번에 받기(소스코드 + 시연 실행):** [Releases의 vision-demo-2026.12.02.zip](https://github.com/moon9878/dashcam-vision/releases/tag/presentation-v2026.12.02)을 받아 압축을 풀고, Windows는 `start_windows.bat`, macOS는 `start_macos.command`, Linux는 `start_linux.sh`를 실행하면 브라우저에서 `http://127.0.0.1:8765/`가 열립니다. Python 3.10 이상만 있으면 되고(pip 설치·GPU·인터넷 불필요), 이 저장소의 전체 소스코드는 ZIP 안의 `source/` 폴더에 들어 있습니다.

## 연구 질문과 방법

- **질문:** 영상을 밝고 선명하게 만들면 객체 탐지도 정말 좋아지는가? 기법마다 어떤 차이가 있는가?
- **입력:** 실제 야간 영상에는 같은 장면의 밝은 정답이 없으므로, 주간 도로 영상 2장면(각 60프레임, 640×360)을 일부러 어둡게 만든 뒤 노이즈·모션 블러·초점 흐림·저해상도·JPEG 압축·색조 틀어짐을 더해 훼손 영상 14개를 만들었습니다.
- **화질 개선:** 감마 보정, CLAHE, Zero-DCE++, SCI, RUAS, 보조 비교군 Real-ESRGAN. 같은 모델의 반복 적용과 두 기법의 조합도 비교했습니다.
- **측정:** 훼손 전 영상과 비교하는 PSNR·SSIM·LPIPS, 참조 없이 평가하는 NIQE·BRISQUE, 그리고 훼손 전 주간 영상의 YOLO26n 탐지를 정답으로 본 유사 AP50.
- **보조 검증:** 사람이 정답을 단 실제 야간 사진(BDD100K 3,890장)의 AP50.

## 주요 결과 (훼손 영상 14개 평균)

| 방식 | PSNR ↑ | SSIM ↑ | 유사 mAP50 ↑ | 처리 시간 (ms/프레임) |
|---|---:|---:|---:|---:|
| 훼손 입력 | 8.19 | 0.203 | 50.7 | — |
| 감마 보정 | 12.99 | 0.633 | 60.2 | 0.2 |
| CLAHE | 9.82 | 0.375 | 52.0 | 1.7 |
| Zero-DCE++ | 15.55 | 0.669 | 61.0 | 76.9 |
| SCI | 16.93 | 0.603 | 61.4 | 6.6 |
| RUAS | 15.95 | 0.616 | 57.7 | 122.9 |
| Real-ESRGAN | 8.11 | 0.187 | 39.1 | 1393.8 |

- 저조도 모델이 화질 지표에서 대체로 앞섰지만, 탐지(유사 mAP50)는 단순한 감마 보정과 비슷했습니다.
- 같은 모델을 두 번 적용하면 화질과 탐지가 모두 나빠졌습니다(예: RUAS 57.7 → 24.8).
- 실제 야간 사진에서는 모든 보정 방식의 차량 AP50이 처리 전보다 낮았습니다. 합성 훼손 영상의 결과를 실제 야간에 그대로 적용할 수 없습니다.

자세한 해석과 한계는 [실험 결과와 해석](presentation-demo/docs/RESULTS.md)과 [실험 코드와 결과](experiments/README.md)에 있습니다.

## 저장소 구성

```text
presentation-demo/     로컬 시연 (Python 표준 라이브러리만으로 저장된 결과 재생)
  serve.py               로컬 웹 서버 (기본 포트 8765)
  web/                   비교 화면 (HTML, JavaScript Canvas 그래프)
  replay/                저장된 실험 결과를 읽는 모듈
  research-code/         실험을 수행한 원본 코드 (훼손 생성, 모델 실행, 지표, 탐지)
  docs/                  결과 해석, 결과 표·그래프 PNG(figures/), 코드 안내, 출처
  tests/                 시연 서버·패키지 테스트 (GitHub Actions: Windows·macOS·Ubuntu)
experiments/           보고서 수치를 만든 측정 코드와 결과 (유사 AP50, 강도 비교, 조합, BDD100K 야간)
app.py, src/, scripts/ 초기 프로토타입 (Streamlit 이미지 데모, 아래 참고)
```

## 문서

- [시연 실행 방법](presentation-demo/README.md)
- [실험 결과와 해석](presentation-demo/docs/RESULTS.md)
- [결과 표·그래프 PNG](presentation-demo/docs/figures/README.md): 발표 자료의 결과 슬라이드 13장
- [코드와 데이터 흐름](presentation-demo/docs/CODE_WALKTHROUGH.md)
- [출처와 이용 조건](presentation-demo/docs/SOURCES.md): 영상 데이터와 모델의 출처·라이선스

## 모델과 데이터

- YOLO26n과 저조도 모델은 공개된 사전학습 가중치를 그대로 사용했고, 추가 학습은 하지 않았습니다.
- 모델 가중치(`.pt` 등), 원본 영상, 프레임 이미지는 용량과 라이선스 때문에 저장소에 포함하지 않았습니다. 시연에 필요한 결과 영상과 기록은 Releases의 ZIP에 들어 있습니다.
- 사용한 데이터와 모델의 출처·라이선스는 [docs/SOURCES.md](presentation-demo/docs/SOURCES.md)를 참고하세요.

## 초기 프로토타입: Streamlit 이미지 데모

프로젝트 초반에 만든 이미지 한 장용 데모입니다. 최종 실험과 로컬 시연은 위의 `presentation-demo/`와 `experiments/`이며, 이 데모는 별도로 실행합니다.

```text
app.py                        Streamlit 이미지 데모 (업로드 → 화질 개선 → YOLO11n 탐지)
src/dashcam_cv/               장치 선택(CUDA → MPS → CPU), OpenCV 화질 개선, YOLO 추론 래퍼
scripts/setup_windows.ps1     Windows 환경 설치 (PyTorch CUDA 휠 포함)
scripts/setup_macos.sh        macOS 환경 설치
scripts/verify_env.py         패키지·장치·기본 연산 검증
```

```bash
# macOS (Python 3.11)
./scripts/setup_macos.sh
.venv/bin/python scripts/verify_env.py
.venv/bin/python -m streamlit run app.py
```

```powershell
# Windows (Python 3.11)
Set-ExecutionPolicy -Scope Process Bypass
.\scripts\setup_windows.ps1
.\.venv\Scripts\python.exe -m streamlit run app.py
```

첫 탐지 때 `yolo11n.pt`를 자동으로 내려받으므로 인터넷 연결이 필요합니다.
