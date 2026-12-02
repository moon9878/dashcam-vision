# 코드와 데이터 흐름

## 두 실행 경로를 구분하기

실험을 수행하는 코드와 발표 때 결과를 재생하는 코드를 분리했습니다. 모델 실행 환경을 발표자의 컴퓨터에 새로 설치하지 않아도 기존 결과를 볼 수 있고, GPU·운영체제 차이로 발표 결과가 달라지지 않게 하기 위해서입니다.

```mermaid
flowchart LR
 R[주간 참조 프레임] --> D[합성 열화 7종]
 D --> T[감마 / CLAHE]
 D --> M[단일 / 반복 / 교차 모델]
 T --> Q[박스 없는 결과 PNG]
 M --> Q
 R --> I[화질 지표]
 Q --> I
 Q --> Y[고정 YOLO26n]
 Y --> B[박스 JSON과 표시 영상]
 I --> S[JSONL / CSV / 요약]
 B --> P[표준 Python 로컬 재생 서버]
 S --> P
 P --> W[브라우저 영상·표·프레임 그래프]
```

상단의 모델·지표 계산은 원래 실험에서 이미 완료했습니다. 공유 패키지 실행은 맨 아래의 서버와 브라우저 부분입니다. 화면에서 비교 방식을 바꾸어도 모델을 호출하지 않습니다.

## 발표용 코드 읽는 순서

| 파일 | 역할 | 왜 분리했는가 |
|---|---|---|
| `serve.py` | 표준 HTTP 서버, API·정적 파일·MP4 Range 전송 | 외부 Python 패키지 없이 로컬 재생 |
| `replay/experiment.py` | 저장된 요약·프레임 기록 읽기, 경로 검증, API 데이터 구성 | 검증된 기존 결과 계약 재사용. `research-code/nightdemo/experiment.py`와 같은 파일을 일부러 복사해 둔 것으로, 시연은 이 사본만 쓰고 원본은 `research-code/nightdemo/server.py`가 씁니다. 두 파일이 같은지는 `tests/test_portable.py`가 확인합니다 |
| `web/index.html` | 영상·컨트롤·표·그래프 영역 | 화면 구성 |
| `web/unified.js` | 소스/방식 선택, 영상 전환, 지표 연결, 프레임 이동 | UI 상태와 저장 결과 연결 |
| `web/trends.js` | Canvas 선 그래프·산점도·툴팁·클릭 | 외부 차트 라이브러리나 CDN 없이 오프라인 동작 |
| `build_package.py` | 원본 결과 선별 복사, 개인 경로 정리, 해시 재계산, ZIP | 제작자 컴퓨터 경로에 의존하지 않는 배포 |
| `PACKAGE_MANIFEST.json` | 배포 파일 크기·SHA-256 및 포함 범위 | 압축 해제/전달 오류 검사 |

`serve.py`는 패키지 위치를 기준으로 데이터를 찾습니다. 실행 중 임시 설정에서 데이터 루트의 절대 경로를 만들기 때문에 압축을 푼 위치가 달라도 됩니다. 원본 측정 파일을 시작할 때마다 수정하는 방식은 사용하지 않습니다. 서버는 127.0.0.1에만 열리므로 팀원은 **자기 컴퓨터에서** 주소를 엽니다. 다른 컴퓨터에서 발표자의 localhost 주소로 접속하는 방식은 아닙니다.

MP4는 브라우저가 필요한 바이트 구간만 요청할 수 있도록 Range를 처리합니다. 영상 시점을 바꿀 때 전체 파일을 매번 내려받는 부담을 줄입니다. 일반 파일은 고정 경로/확장자만 제공하며 디렉터리 목록을 노출하지 않습니다.

## 원본 실험 코드 읽는 순서

`research-code/`는 실험 로직을 설명하기 위한 코드입니다. 의존성·입력·외부 모델 코드·가중치까지 모두 갖춘 재실행 배포본은 아닙니다.

1. `nightdemo/degradation_experiment.py`: 7개 열화 정의, 부모-자식 체인, 프레임 기록, 지표/조건별 집계, 모델 결과의 시간과 해시 연결을 확인합니다.
2. `nightdemo/models.py`: 로컬 가중치 로드, BGR→RGB 텐서, 0~1 정규화, CPU 추론, 모델 반환값 선택, 출력 범위 제한을 확인합니다. SCI는 조명 추정 출력으로 나눗셈을 수행하는 래퍼가 있습니다.
3. `nightdemo/ruas.py`: RUAS 체크포인트와 공식 출력 선택 규칙을 확인합니다.
4. `nightdemo/metrics.py`: PSNR, 채널별 SSIM, LPIPS, NIQE/BRISQUE 로더를 확인합니다. 실제 계산의 배열 크기와 범위를 비교해야 합니다.
5. `nightdemo/detection_experiment.py`: 동일 탐지기/설정, 박스 정규화, 프레임별 출력, 탐지 통계와 표시용 영상 생성입니다.
6. `nightdemo/traditional_demo.py`: 별도로 측정한 전통기법 결과의 입력/출력 해시를 검증하고 기존 실험에 통합합니다. 이 파일은 감마/CLAHE를 새로 추론하는 코드가 아니라 실제 측정된 결과를 합치는 코드입니다. 적용 알고리즘 자체는 아래 예시와 같습니다.
7. `scripts/build_degradation_experiment.py`, `build_experiment_detection.py`, `build_traditional_demo.py`: 각 기능의 CLI 진입점입니다. 실제 포함 파일명은 research-code/scripts에서 확인하세요.

## 감마·CLAHE의 실제 적용 식과 같은 최소 예시

다음 예시는 OpenCV와 NumPy가 설치된 **별도 실험 환경**에서 실행합니다. 재생 서버에는 이 패키지들이 필요하지 않습니다. 입력은 BGR uint8 3채널입니다. 감마 LUT 반올림과 Lab L채널 조건은 측정 당시와 같습니다.

```python
import cv2
import numpy as np

# 영상 프레임마다 다시 만들 필요가 없는 고정 변환표입니다.
GAMMA_LUT = np.rint(
    255 * (np.arange(256, dtype=np.float64) / 255) ** 0.5
).astype(np.uint8)
CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


def gamma_correct(bgr: np.ndarray) -> np.ndarray:
    # 모든 BGR 채널에 같은 고정 밝기 곡선을 적용합니다.
    return cv2.LUT(bgr, GAMMA_LUT)


def clahe_correct(bgr: np.ndarray) -> np.ndarray:
    # 색 채널을 각각 평활화하지 않고 Lab의 밝기 성분만 보정합니다.
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = CLAHE.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
```

## 기록과 지표 정렬

`frames.jsonl`의 키는 `(clip_id, method, frame_id)`입니다. 부모 출력의 `output_sha256`과 자식의 `input_sha256`을 비교하면 앞 단계 결과가 실제 다음 입력인지 확인할 수 있습니다. `enhance_ms/step_ms`는 해당 단계 시간이고 `cumulative_ms`는 부모 누적+이번 단계입니다.

탐지 JSONL의 `detection_count`는 박스 수, `mean_confidence`는 해당 프레임 박스 신뢰도 평균, `boxes`는 좌표·클래스·신뢰도입니다. 영상 전체 confidence 평균은 프레임 평균의 평균이 아니라 **모든 박스 confidence 합/총 박스 수**입니다. 탐지 0개는 실제 0이며 confidence는 N/A일 수 있습니다. 누락값은 0으로 바꾸지 않습니다.

화질 그래프와 탐지 그래프는 `frame_id`로 정렬하고 같은 시점의 값을 표시합니다. 원본 대비 Δ도 같은 frame_id의 쌍에서 구합니다. 원본 대비 Δ 모드에서는 원본 자체의 0선 시리즈를 제외하므로 표시되는 방식 개수가 1개 줄어드는 것이 정상입니다.

## 주요 API

- `GET /api/experiment`: 14개 입력 요약·지표·공통 프레임·탐지 통계
- `GET /api/experiment/frames?clip_id=synthetic_day11-lowlight`: 한 입력의 프레임별 값
- `GET /experiment/results/...`: 영상·CSV·JSON·모자이크·정적 보고서
- `GET /healthz`: 재생 서버 확인
- POST로 모델 실행 요청을 보내는 기능은 공유 서버에서 지원하지 않습니다.

## 패키징 시 바뀌는 것

제작자의 개인 절대 경로를 제거하고, 바뀐 frames/manifest 해시에 맞게 탐지 요약의 참조 해시를 갱신합니다. 이 해시는 ‘공유 파일끼리 같은 데이터를 가리키는지’ 검사하는 값이지 새 탐지 실험의 증명이 아닙니다. 원본 측정 수치와 박스는 재계산하지 않습니다. 역사적 검증 기록과 패키지 파일 무결성 검증을 구분해서 보관합니다.
