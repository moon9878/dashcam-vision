"""전통 기법(감마 γ=0.5 · CLAHE Lab-L) 측정 결과를 기존 합성 화질 열화 실험에 정식 비교 방식으로 합친 새 root 생성 CLI.

사용:
  python scripts/build_traditional_demo.py --source <기존 실험 root> --traditional <전통 결과 폴더> --output <새 root>
      [--traditional-frames frames.jsonl] [--traditional-summary summary.json] [--png-template '{clip}/{method}/f{frame:06d}.png']

모델·IQA·YOLO 추론은 하지 않는다(전통 기록 재사용, 새 영상 인코딩만). 원본 root·전통 폴더는 읽기만 하며 --output은 없어야 한다.
종료 코드 0 = 완료(results/summary.json 작성), 1 = 실패(BUILD_FAILED.txt만 남고 summary.json 없음).
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nightdemo.traditional_demo import main  # noqa: E402

if __name__ == '__main__':
    sys.exit(main())
