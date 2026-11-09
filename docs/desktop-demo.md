# 데스크톱 시연판

브라우저나 웹 서버 없이 PySide6의 독립 창으로 동작합니다. 기존 Streamlit 앱과 정답 확인 데이터는 유지합니다.

## 현재 빌드와 검증 (2026-11-10)

- 실행 파일: `dist/desktop_20261110_020831_607/DashcamVision/DashcamVision.exe`
- 배포 폴더 전체 크기: 약 4.58 GiB. EXE만 복사하면 실행되지 않습니다.
- 실제 EXE에서 도하 MKV 열기, 원본·fast_balanced CUDA 탐지, 탐지 재생·일시정지·중지, 30프레임 MP4·JSON·CSV 저장을 확인했습니다.
- EXE 출력 `data/output/desktop_20261110_021257_247451/comparison.mp4`는 OpenCV로 30프레임 전부 디코딩했습니다.
- Python 실행에서는 fast_night 구간 저장, 설정 변경 시 화면 초기화, 메릴랜드 VFR 저장 제한도 확인했습니다. 기록: 프로젝트의 `data/output/desktop_check_20261110_015238_230283/verification.json`.
- 전체 테스트 84개 통과. 기존 정답 SHA256은 `6b5c7e2fceaa89d1eaca5823e0f4f2f75b1ae1049ff937b63b11544be69dbf9e`로 유지됐습니다.
- 다른 PC에서 Python 없이 실행하는 검증과 Mac 빌드는 미실시입니다. 현재 PC의 EXE 동작과 구분합니다.
- 최초 빌드는 외부 Poppler의 ICU DLL이 섞여 실패했습니다. 빌드 중 DLL 검색 경로를 제한해 수정했으며, 위 두 번째 빌드를 사용하세요. 이전 `desktop_20261110_015249_632` 폴더는 진단 기록으로 남겨 두었습니다.

## 개발 환경 실행

저장소 루트에서 실행합니다.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-desktop.txt
.\.venv\Scripts\python.exe desktop.py
```

1. **영상 열기**에서 실제 영상 파일을 선택합니다. 전체 프레임의 시각 정보를 확인한 뒤 조작 버튼이 활성화됩니다.
2. 개선 방식·신뢰도·입력 크기와 시작 프레임을 선택합니다.
3. **현재 프레임 탐지** 또는 **탐지하며 재생**을 누릅니다. 원본/개선 각각 동일 모델·조건으로 자동 탐지합니다.
4. **일시정지**, **계속 재생**, **중지**를 사용할 수 있습니다. 재생은 처리 속도에 따라 원래 영상보다 느릴 수 있으며 오디오는 재생하지 않습니다.
5. **저장 프레임 수**를 지정하고 **선택 구간 저장**을 누른 뒤 상위 저장 폴더를 선택합니다. 현재 시작 프레임부터 남은 범위 내에서 처리합니다.
6. 새 `desktop_<시각>` 폴더에 비교 MP4·JSON·CSV를 저장합니다. 기존 파일을 덮어쓰지 않습니다. MP4는 오디오 없는 mp4v 영상입니다.

정답 편집·성능 평가 화면은 기존 웹 앱에서 사용합니다. 이 시연판에는 아직 이식하지 않았습니다. 탐지 수는 정확도가 아닙니다. 빠른 프리셋은 bilateral이고 balanced/night는 느린 NLM입니다.

## EXE 빌드

```powershell
powershell -ExecutionPolicy Bypass -File scripts\build_desktop.ps1
```

실행 결과로 안내하는 `dist/desktop_<시각>/DashcamVision/DashcamVision.exe`를 더블클릭합니다. **DashcamVision 폴더 전체**가 필요합니다. EXE만 따로 복사하지 마세요. 모델 `yolo11n.pt`는 EXE 옆에 있어야 하며 자동 다운로드에 의존하지 않습니다. 영상은 직접 열거나 실행 파일 옆 `data/input/web_samples`에 둘 수 있습니다. 영상·정답·기존 실험 결과는 빌드에 자동 포함하지 않습니다.

PyTorch CUDA 라이브러리가 포함되어 배포 폴더 용량이 큽니다. 다른 Windows PC에서는 NVIDIA 드라이버·GPU와 실제 실행 여부를 별도 확인해야 합니다. CPU를 자동 선택하는 환경에서는 느릴 수 있습니다. Mac용 앱은 Mac에서 별도 빌드·검증이 필요합니다. 실행 파일을 Program Files 같은 쓰기 제한 폴더보다 사용자 문서 폴더에 두고 사용하세요.

## 제한

- 가변 프레임 간격(VFR) 또는 시각이 불확실한 영상은 MP4 저장을 막고 미리보기·재생만 제공합니다.
- 중지는 현재 프레임 추론 후 반영됩니다. 영상 처음 열기의 전체 시각 검사와 모델 로딩 도중에는 즉시 중지되지 않을 수 있습니다.
- 저장 취소·오류 시 부분 MP4는 제거합니다. 새 결과 폴더 또는 진단용 파일은 남을 수 있습니다.
- 공개 시연용 영상은 출처 표시와 얼굴·번호판 검토가 별도로 필요합니다.
