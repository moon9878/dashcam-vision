# 프로젝트 재개 지침

먼저 `docs/CONTINUE.md`를 읽고 `git status --short --branch`로 현재 브랜치와 미커밋 변경을 확인한다. 사용자 파일을 덮어쓰거나 작업 트리를 초기화하지 않는다.

- 프로젝트: 실제 저화질 블랙박스의 OpenCV 개선과 사전학습 YOLO 탐지 비교. 모델 학습 금지.
- 최신 데스크톱 작업 인계 브랜치: `desktop-demo`. 코드 기준과 검증 기록은 `docs/CONTINUE.md`에 있다. 현재 로컬 브랜치가 다르거나 변경이 있으면 강제 전환하지 않는다.
- `data/`, 모델, `.venv`, `build/`, `dist/`는 장비별 로컬 자료다. GitHub에 올리지 않는다. 다른 OS의 `.venv`와 Windows EXE를 Mac에서 재사용하지 않는다.
- 기존 Streamlit 앱, 정답·정답 백업·AI 참고 라벨·과거 평가 보고서를 보존한다. 정답을 자동 승인하거나 legacy 결과를 현재 정확도로 인용하지 않는다.
- 다음 개발 후보는 ONNX 기반 경량 추론이다. 현재 구현은 여전히 PyTorch이며 ONNX/DirectML 전환을 완료했다고 표현하지 않는다. Windows DirectML과 Mac MPS/CoreML은 별도 경로로 검증해야 한다.
- 같은 프레임·동일 모델·동일 전처리/후처리 조건에서 변환 전후를 비교한다. 탐지 수는 정확도가 아니다. 학습이나 INT8 보정을 임의 실행하지 않는다.
- Claude의 `detection-ui`, GPT의 `enhancement`, 데스크톱의 `desktop-demo` 작업을 확인하고 협업 파일을 덮어쓰지 않는다. `main` 병합은 별도 요청 전까지 하지 않는다.
- 화면 변경은 실제 창/저장 결과로 확인한다. Windows에서 확인한 결과를 Mac에서 검증한 것으로 표현하지 않는다. Qt는 선택 의존성이므로 데스크톱 설치 전 기존 테스트에서는 관련 테스트가 skip될 수 있다.
- 브라우저 없는 독립 창의 진입점은 `desktop.py`, 안내는 `docs/desktop-demo.md`다. 재개 확인은 `python scripts/resume.py --check`를 사용한다.
