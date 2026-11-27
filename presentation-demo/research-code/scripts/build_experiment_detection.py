"""최종 실험 PNG(모든 방식 + 정상조도 참조)에 YOLO26n을 프레임당 한 번 적용해 results/detection/을 만든다.

사용: python scripts/build_experiment_detection.py [--experiment-root <root>] [--assets runtime/assets.json] [--force]
--experiment-root가 없으면 runtime/experiment.json의 root를 쓴다. 로컬 가중치만 사용하며 자동 다운로드하지 않는다.
고정 조건: conf 0.25, iou 0.7, imgsz 640, device cpu, FP32, torch 2스레드, 워밍업 1회. 탐지 정답이 없어 정확도 지표는 만들지 않는다.
같은 입력·가중치·설정·코드면 기존 완료 결과를 재사용하고, 실패하면 이전 완료 결과를 그대로 둔다.
"""
import argparse
import json
import os
import shlex
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
# ultralytics가 전역 사용자 설정 폴더에 쓰지 않도록 import 전에 프로젝트 안 폴더로 고정한다(이미 지정돼 있으면 존중).
os.environ.setdefault('YOLO_CONFIG_DIR', str(PROJECT / 'runtime' / 'yolo-config'))
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from nightdemo import detection_experiment as de  # noqa: E402


def default_root():
    cfg = PROJECT / 'runtime' / 'experiment.json'
    try:
        root = json.loads(cfg.read_text(encoding='utf-8-sig')).get('root')
    except (OSError, ValueError, AttributeError) as e:
        raise de.DetectionError(f'--experiment-root가 없고 {cfg}를 읽을 수 없습니다: {type(e).__name__}') from None
    if not isinstance(root, str) or not Path(root).is_absolute():
        raise de.DetectionError(f'{cfg}의 root는 절대 경로여야 합니다')
    return Path(root)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--experiment-root', help='실험 폴더(results/ 포함). 기본: runtime/experiment.json의 root')
    p.add_argument('--assets', default=str(PROJECT / 'runtime' / 'assets.json'), help='yolo.weights가 있는 assets JSON')
    p.add_argument('--force', action='store_true', help='identity가 같아도 다시 추론·인코딩')
    a = p.parse_args(argv)
    try:
        root = Path(a.experiment_root) if a.experiment_root else default_root()
        if not (root / 'results').is_dir():
            raise de.DetectionError(f'실험 결과 폴더가 없습니다: {root / "results"}')
        Path(os.environ['YOLO_CONFIG_DIR']).mkdir(parents=True, exist_ok=True)
        out = de.build(root, a.assets, force=a.force, code_files=[Path(__file__).resolve()])
    except (de.DetectionError, OSError, ValueError, ImportError) as e:
        print(f'오류: {e}', file=sys.stderr)
        print('기존 results/detection/ 완료 결과(있다면)는 변경하지 않았습니다.', file=sys.stderr)
        return 1
    s = out['summary']
    print(f'{"재사용" if out["reused"] else "완료"}: {out["path"]} · 프레임 {s.get("total_frames")} · 영상 {len(s.get("videos") or [])}개'
          f' · identity {str(s.get("identity"))[:12]}')
    if out.get('backup'):
        print(f'이전 결과 보존: {out["backup"]}')
    cmd = [sys.executable, str(Path(__file__).resolve()), '--experiment-root', str(root.resolve()), '--assets', str(Path(a.assets).resolve())]
    print('재실행 명령: ' + ' '.join(shlex.quote(c) for c in cmd) + '  (강제 재실행은 --force)')
    return 0


if __name__ == '__main__':
    sys.exit(main())
