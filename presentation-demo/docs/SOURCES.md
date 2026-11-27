# 출처·이용 조건·실험 재현 범위

## 데이터

Roadscapes Video Dataset, 제공자 **vijpandaturtle**. 원본 소스는 Sequence_Day_11/Sequence_Day_12의 첫 클립에서 0~2초를 사용했습니다. 저작자·출처와 이용 조건은 패키지의 inputs_manifest.json에도 남겼습니다. 이 패키지의 영상은 원본에서 축소·열화 합성·보정·박스 표시한 파생 영상입니다.

- [데이터셋 카드와 CC BY-NC 4.0 표시](https://huggingface.co/datasets/vijpandaturtle/roadscapes-video)
- [사용한 Day 11 파일의 고정 revision](https://huggingface.co/datasets/vijpandaturtle/roadscapes-video/blob/be701e244d6d4a83b83723db4142463413484899/test/Sequence_Day_11/Sequence_Day_11_clip1.mp4)
- [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)

비상업적 연구·수업 발표 목적으로 공유합니다. 원 데이터와 파생 영상의 출처·비상업 조건을 유지하세요. 데이터셋에 설명 문장 라벨이 있다고 해도 이번 실험에 객체 정답 박스가 있는 것은 아닙니다. 얼굴·차량 등 영상 속 객체를 검출한 결과는 새로 저장한 탐지기 출력입니다.

## 모델·지표의 공식 출처

- Zero-DCE/Zero-DCE++: [Li-Chongyi/Zero-DCE_extension](https://github.com/Li-Chongyi/Zero-DCE_extension)
- SCI: [vis-opt-group/SCI](https://github.com/vis-opt-group/SCI), Ma et al., *Toward Fast, Flexible, and Robust Low-Light Image Enhancement*, CVPR 2022
- RUAS: [vis-opt-group/RUAS](https://github.com/vis-opt-group/RUAS), 실제 코드·가중치 계열은 패키지 run_metadata 기록 참고
- Real-ESRGAN: [xinntao/Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN), general-x4v3 사용
- YOLO26: [Ultralytics 공식 문서](https://docs.ultralytics.com/models/yolo26), nano 사전학습 가중치 사용
- CLAHE: [OpenCV 공식 튜토리얼](https://docs.opencv.org/4.x/d5/daf/tutorial_py_histogram_equalization.html)
- SSIM: [Wang et al., 2004 저자 페이지](https://ece.uwaterloo.ca/~z70wang/publications/ssim.html)
- LPIPS: [richzhang/PerceptualSimilarity](https://github.com/richzhang/PerceptualSimilarity)
- NIQE: [Mittal et al., Making a Completely Blind Image Quality Analyzer](https://live.ece.utexas.edu/research/quality/niqe_spl.pdf)
- BRISQUE: [LIVE 연구실 IQA](https://live.ece.utexas.edu/research/quality/)

설명은 공식 방법의 목적과 프로젝트의 실제 적용을 구분했습니다. 실제 성능 수치는 위 논문의 벤치마크 수치를 옮긴 것이 아니라 동봉된 실험 JSON/CSV의 측정값입니다. Zero-DCE++·SCI·RUAS·Real-ESRGAN·YOLO를 우리 팀이 새로 개발하거나 학습했다고 소개하지 않습니다.

외부 모델 소스와 가중치는 실행용 ZIP에 포함하지 않습니다. 연구 코드를 재실행하거나 다시 배포하려면 각 프로젝트의 라이선스와 가중치·데이터 이용 조건을 따로 확인해야 합니다. 동봉 코드는 이 저장소에서 작성한 연결·평가·시각화 코드이며, 외부 연구의 소유권을 대신 주장하지 않습니다.

## 공유 패키지의 의미

개별 평가 PNG와 가중치를 생략한 결과 재생본입니다. 수치와 박스를 새로 추론하지 않았습니다. 패키지 무결성 SHA와 원래 실험의 입력/출력 SHA는 역할이 다릅니다. 패키징 중 개인 절대 경로가 제거되어 일부 메타데이터의 파일 해시는 원본과 달라질 수 있습니다. 원본 기록을 보호하기 위해 새 폴더에만 생성합니다.

GitHub 저장소 소스 ZIP은 코드 다운로드이며, 데이터 포함 실행용 ZIP은 Release asset입니다. [GitHub 공식 릴리스 안내](https://docs.github.com/en/repositories/releasing-projects-on-github/about-releases)의 파일 크기 제한에 맞춰 제공합니다.
