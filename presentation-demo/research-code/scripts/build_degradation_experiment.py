"""합성 화질 열화 7종 × 단일/2차/교차 체인(Zero-DCE++·SCI·RUAS·Real-ESRGAN) 실험 생성 CLI(CPU).

사용:
  python scripts/build_degradation_experiment.py --source-experiment <기존 실험 root> --assets runtime/assets.json \
      --output <새 실험 root> [--smoke] [--clip-id synthetic_day11-lowlight] [--frames N] [--skip-detection]

기본은 14클립 × 60프레임 전체 + YOLO26n 탐지. 새 root에만 쓰며, 클립 단위 checkpoint로 중단 후 다시 실행하면 이어서 계산한다.
종료 코드 0 = 요청 범위 완료, 1 = 실패(summary.json을 쓰지 않음).
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nightdemo.degradation_experiment import main  # noqa: E402

if __name__ == '__main__':
    sys.exit(main())
