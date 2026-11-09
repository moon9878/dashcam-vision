"""Save enhanced or side-by-side video, preserving FPS; audio is omitted."""
import argparse
from pathlib import Path
import cv2
import numpy as np
from dashcam_cv.enhancement import PRESETS, enhance_frame


def process_video(source, destination, preset="balanced", compare=False, max_frames=0):
    source, destination = Path(source), Path(destination)
    if not source.is_file():
        raise ValueError(f"Input not found: {source}")
    if source.resolve() == destination.resolve() or destination.exists():
        raise ValueError("Output must be a new file, different from input")
    if destination.suffix.lower() != ".mp4" or max_frames < 0:
        raise ValueError("Use .mp4 output and nonnegative max_frames")
    cfg = PRESETS[preset]
    cap = cv2.VideoCapture(str(source))
    writer = None
    count = 0
    try:
        if not cap.isOpened():
            raise ValueError("Cannot open input")
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError("Invalid FPS")
        while not max_frames or count < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            enhanced = enhance_frame(frame, cfg)
            output = np.hstack((frame, enhanced)) if compare else enhanced
            h, w = output.shape[:2]
            if h % 2 or w % 2:
                raise ValueError("MP4 requires even output dimensions")
            if writer is None:
                destination.parent.mkdir(parents=True, exist_ok=True)
                writer = cv2.VideoWriter(str(destination), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
                if not writer.isOpened():
                    raise RuntimeError("Cannot open MP4 writer")
            writer.write(output)
            count += 1
        if not count:
            raise ValueError("No decodable frames")
    finally:
        cap.release()
        if writer is not None:
            writer.release()
    return count


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source")
    p.add_argument("destination")
    p.add_argument("--preset", choices=PRESETS, default="balanced")
    p.add_argument("--compare", action="store_true")
    p.add_argument("--max-frames", type=int, default=0)
    a = p.parse_args()
    print(f"Processed {process_video(a.source, a.destination, a.preset, a.compare, a.max_frames)} frames")
