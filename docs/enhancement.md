# 화질 개선 사용·연동

`enhance_frame(frame_bgr)` 호출은 그대로 동작합니다. 입력·출력은 같은 크기의 uint8 BGR 이미지이며 입력은 수정하지 않습니다. OpenCV를 사용하며 학습은 수행하지 않습니다.

```python
from functools import partial
from dashcam_cv.enhancement import PRESETS, EnhancementConfig, enhance_frame
enhanced = enhance_frame(frame, PRESETS["night"])
# Claude의 detect_video(preprocess=...)에 전달
preprocess = partial(enhance_frame, config=PRESETS["night"])
```

프리셋: balanced(기본), night(감마로 그림자 밝기 증가), light(노이즈 제거 생략), off(원본 복사).
직접 설정은 `EnhancementConfig(denoise_strength=3, clahe_clip=2, gamma=1.2, blend=0.8)`입니다. gamma > 1은 밝게, blend=0은 원본 유지입니다.

## 영상 처리

```powershell
python scripts/enhance_video.py data/input/sample.mp4 data/output/compare.mp4 --preset light --compare --max-frames 120
```

프로젝트 가상환경 Python을 사용하세요. `--compare`는 왼쪽 원본·오른쪽 개선을 연결합니다. 옵션을 빼면 개선 영상만 저장합니다. FPS와 프레임 순서를 유지하며 오디오는 포함하지 않습니다. `--max-frames 0`은 전체 처리입니다. 기존 출력 파일은 덮어쓰지 않습니다. MP4 코덱은 브라우저에 따라 재생이 제한될 수 있습니다.

## 검증

`python -m unittest discover -s tests -v`로 합성 이미지·영상의 입력 보존, 출력 형식, 감마 변화, 프레임 수·FPS·비교 화면 크기 및 덮어쓰기 차단을 검사합니다.

실제 블랙박스 화질이나 탐지 정확도 향상은 아직 검증하지 않았습니다. 실제 영상의 동일 프레임을 원본/개선으로 나눠 같은 YOLO 조건에서 비교해야 합니다. 정답 라벨 없이 탐지 수·신뢰도 증가만으로 정확도 향상을 결론내리지 않습니다.
