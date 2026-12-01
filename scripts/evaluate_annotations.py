"""Evaluate annotated boxes with fixed confidence/IoU thresholds (not mAP). Logic: dashcam_cv.eval_runner.

Default is the FULL evaluation: every frame must be reviewed. A partial run must be chosen explicitly:

  --preliminary-confirmed-only                    only human-confirmed frames (others are listed as excluded)
  --preliminary-confirmed-only --include-ai-reference
                                                  also include AI-reference labels (results are NOT human ground truth)

Preliminary runs are written to their own folders and titled as preliminary; they are never full-dataset results.
"""
import argparse
from pathlib import Path

from dashcam_cv import annotation_store as store
from dashcam_cv import eval_runner, paths


def load_reviewed(dataset, allow_ai=False):
    """Validate that a FULL evaluation is allowed; returns the annotation data."""
    dataset = Path(dataset)
    data = store.load(dataset)
    selected, _ = eval_runner.select_frames(data['images'], eval_runner.FULL, allow_ai_reference=allow_ai)
    eval_runner.verify_items(dataset, selected)
    return data


def resolve_mode(args):
    prelim = getattr(args, 'preliminary_confirmed_only', False)
    include_ai = getattr(args, 'include_ai_reference', False)
    if include_ai and not prelim:
        raise ValueError('--include-ai-reference only applies together with --preliminary-confirmed-only')
    if prelim:
        return eval_runner.PRELIM_AI if include_ai else eval_runner.PRELIM_HUMAN
    return eval_runner.FULL


def evaluate(args):
    def progress(done, total, ident):
        print(f'{done}/{total}: {ident}', flush=True)

    out = eval_runner.run_evaluation(
        Path(args.dataset), resolve_mode(args), list(args.paths), model=args.model, imgsz=args.imgsz,
        confidence=args.confidence, iou=args.iou, allow_ai_reference=getattr(args, 'allow_ai_reference', False),
        progress=progress)
    print(f'Saved {out}')
    return out


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dataset', type=Path, default=paths.default_dataset())
    p.add_argument('--paths', nargs='+', default=['original', 'balanced', 'night', 'fast_balanced', 'fast_night'])
    p.add_argument('--model', default='yolo11n.pt')
    p.add_argument('--imgsz', type=int, default=640)
    p.add_argument('--confidence', type=float, default=.25)
    p.add_argument('--iou', type=float, default=.5)
    p.add_argument('--allow-ai-reference', action='store_true',
                   help='Full evaluation only: allow frames whose labels are AI-reviewed references (still preliminary)')
    p.add_argument('--preliminary-confirmed-only', action='store_true',
                   help='Explicit preliminary evaluation on human-confirmed frames only; excluded frames are recorded')
    p.add_argument('--include-ai-reference', action='store_true',
                   help='With --preliminary-confirmed-only: also include AI-reference frames (separate, clearly labelled result)')
    a = p.parse_args()
    try:
        evaluate(a)
    except (ValueError, OSError, eval_runner.EvaluationError) as exc:
        p.exit(1, f'Evaluation stopped: {exc}\n')
