# 실험 코드와 결과

발표·보고서의 수치를 만든 측정 코드와 결과입니다. 시연 화면(`presentation-demo/`)과 별도로, 저장된 결과를 다시 집계하거나 검증할 때 씁니다.

| 폴더 | 내용 | 영상 |
|---|---|---|
| [degraded-pseudo-ap50](degraded-pseudo-ap50/) | 훼손 영상의 유사 AP50(모델 1차·2차·교차, 전통기법) | 합성 훼손 14개 |
| [traditional-strength-sweep](traditional-strength-sweep/) | 감마·CLAHE 강도별 화질과 유사 AP50 | 합성 훼손 14개 |
| [gamma-zerodce-combo](gamma-zerodce-combo/) | 감마와 Zero-DCE++의 직렬 조합(두 순서) | 합성 훼손 14개 |
| [gamma-sci-combo](gamma-sci-combo/) | 감마와 SCI의 직렬 조합(두 순서), 실제 야간 1,000장 추가 측정 | 합성 훼손 14개, BDD100K 야간 |
| [bdd100k-night-ap50](bdd100k-night-ap50/) | 실제 야간 사진의 정답 기준 AP50 | BDD100K 야간 3,890장 |

## 공통 조건
- 탐지기: YOLO26n 공개 사전학습 가중치(재학습 없음), 확신도 0.25 이상, IoU 0.5, 101점 보간 AP
- 유사 AP50: 사람이 단 정답이 없는 합성 훼손 영상에서, 훼손 전 주간 프레임의 YOLO26n 탐지를 정답 대신 쓴 값입니다. 정확도가 아니라 주간 탐지와의 일치도입니다.
- 합성 훼손 영상: Roadscapes 주간 2장면(CC-BY-NC-4.0) × 저조도 기반 7종, 640×360, 60프레임씩

## 다시 실행하려면
코드는 원본 실험 작업 폴더(입력 프레임, 저장된 결과, 모델 가중치)를 읽습니다. 이 폴더는 용량과 라이선스 때문에 저장소에 포함하지 않았습니다. 원본 작업 폴더가 있다면 환경변수 `CV_ROOT`에 그 위치를 지정한 뒤 실행합니다. 코드가 기대하는 구조는 다음과 같습니다.

```text
$CV_ROOT/
  degradation-chains/   훼손 영상 실험 폴더 (nightdemo 패키지, runtime/assets.json, experiment/results/)
  traditional-demo/     전통기법 실험 결과 (experiment/results/)
  bdd_sample/           BDD100K 야간 표본 이미지와 정답 (gamma-sci-combo의 실제 야간 측정)
```

공개용으로 폴더 이름만 정리했으며, 측정에 쓴 계산 코드는 바꾸지 않았습니다. 프레임별 원자료(`*.json.gz`)도 용량 때문에 제외했고, 각 폴더의 결과 파일은 그 원자료를 집계한 값입니다.
