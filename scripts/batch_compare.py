"""Compare several local videos using one pretrained detector; no training."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import subprocess
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import torch
import ultralytics

from dashcam_cv.compare import (
    ComparisonSummary, DetectionSettings, compare_frame, compose_panels,
    preprocessors, save_report,
)
from dashcam_cv.detector import PretrainedDetector, synchronize
from dashcam_cv.video import iter_timed_frames, scan_timeline

DEFAULT_SAMPLES = ["maryland_day_traffic.mkv", "wonju_backlight.mkv",
                   "kose_lowsun_pedestrians.mkv", "doha_night_rain_traffic.mkv"]
DEFAULT_PATHS = ["original", "balanced", "night", "fast_balanced", "fast_night"]


def sample_indices(frame_count: int, count: int) -> list[int]:
    if frame_count < 1 or count < 1:
        raise ValueError("frame_count and count must be positive")
    return np.linspace(0, frame_count - 1, min(count, frame_count), dtype=int).tolist()


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run_batch(args, detector=None) -> Path:
    if args.frames < 2:
        raise ValueError("Use at least 2 sampled frames so steady timings can be reported")
    if not 0 < args.confidence < 1 or args.imgsz < 32 or args.imgsz % 32:
        raise ValueError("confidence must be in (0,1); imgsz must be a positive multiple of 32")
    if "original" not in args.paths or len(set(args.paths)) != len(args.paths):
        raise ValueError("paths must contain original and must not repeat")
    configs = preprocessors(args.paths)
    sources = [Path(p).resolve() for p in args.videos] if args.videos else [args.samples_dir / n for n in DEFAULT_SAMPLES]
    if not sources or any(not p.is_file() for p in sources):
        raise ValueError(f"Missing inputs: {[str(p) for p in sources if not p.is_file()]}")
    # A new directory per run prevents existing reports and images being overwritten.
    args.output.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    out = args.output / f"batch_{stamp}"
    out.mkdir(exist_ok=False)
    detector = detector or PretrainedDetector(args.model)
    settings = DetectionSettings.from_detector(detector, args.imgsz, args.confidence)
    try:
        revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[1],
                                  capture_output=True, text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=Path(__file__).resolve().parents[1],
                                    capture_output=True, text=True, check=True).stdout.strip())
    except (OSError, subprocess.CalledProcessError):
        revision = "unknown"
        dirty = None
    meta = {
        "status": "running", "created_utc": stamp, "git_revision": revision, "git_dirty": dirty,
        "model_sha256": file_hash(Path(args.model)) if Path(args.model).is_file() else None,
        "note": "Detection counts are not unique objects or accuracy. No ground-truth labels.",
        "sampling": "evenly spaced decoded-frame indices, including first and last; VFR timestamps retained",
        "path_order": "rotated for each sampled frame to reduce ordering bias",
        "enhancement_configs": {n: asdict(c) if c else None for n, c in configs.items()},
        "settings": asdict(settings), "versions": {"python": platform.python_version(),
            "opencv": cv2.__version__, "torch": torch.__version__, "ultralytics": ultralytics.__version__},
        "inputs": [],
    }
    manifest = out / "run.json"
    aggregates = []
    try:
        for vi, source in enumerate(sources):
            timeline = scan_timeline(source)
            indices = sample_indices(timeline.frame_count, args.frames)
            wanted = set(indices)
            summary = ComparisonSummary(configs)
            clip_dir = out / f"{vi:02d}_{source.stem}"
            clip_dir.mkdir()
            warm_seconds = 0.0
            iterator = iter_timed_frames(source, timeline)
            try:
                for index, ts, frame in iterator:
                    if index not in wanted:
                        continue
                    if not summary.frames:
                        # Warm actual frame geometry, not a square dummy, for every path.
                        t0 = time.perf_counter()
                        compare_frame(frame, detector, settings, configs, index=index, timestamp_ms=ts)
                        synchronize(detector.device)
                        warm_seconds = time.perf_counter() - t0
                    order = list(configs)
                    shift = summary.frames % len(order)
                    rotated = order[shift:] + order[:shift]
                    fc = compare_frame(frame, detector, settings, {n: configs[n] for n in rotated}, index=index, timestamp_ms=ts)
                    fc.paths = {n: fc.paths[n] for n in configs}
                    summary.add(fc, keep_boxes=True)
                    if args.save_previews:
                        # Preview-only resizing; detection/enhancement receive native frames.
                        ok, encoded = cv2.imencode(".png", compose_panels(fc, panel_width=384))
                        if not ok:
                            raise RuntimeError("Preview encoding failed")
                        with (clip_dir / f"frame_{index:06d}.png").open("xb") as f:
                            f.write(encoded.tobytes())
                    print(f"{source.name}: {summary.frames}/{len(indices)} (index={index}, t={ts/1000:.3f}s)", flush=True)
                    if summary.frames == len(indices):
                        break
            finally:
                iterator.close()
            if summary.frames != len(indices):
                raise RuntimeError(f"Missing sampled frames in {source}")
            video_meta = {"file": str(source), "sha256": file_hash(source), "decoded_frames": timeline.frame_count,
                          "duration_s_estimated": timeline.duration_s, "is_vfr": timeline.is_vfr,
                          "timestamps_reliable": timeline.timestamps_reliable, "indices": indices}
            run_meta = {"frames_processed": summary.frames, "warmup_seconds_actual_geometry": warm_seconds,
                        "enhancement_configs": meta["enhancement_configs"], "path_order": meta["path_order"]}
            save_report(clip_dir, "comparison", settings=settings, video_meta=video_meta,
                        run_meta=run_meta, detector_info=detector.describe(), summary=summary)
            meta["inputs"].append(video_meta)
            for name, stats in summary.per_path().items():
                aggregates.append({"video": source.name, "path": name, "frames": summary.frames,
                    "total_detections": stats["total_detections"],
                    "class_detections_json": json.dumps(stats["class_detections"]),
                    "preprocess_steady_mean_ms": stats["preprocess"]["steady_mean_ms"],
                    "predict_steady_mean_ms": stats["detect"]["steady_mean_ms"]})
        with (out / "summary.csv").open("x", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(aggregates[0]))
            writer.writeheader()
            writer.writerows(aggregates)
        meta["status"] = "complete"
    except Exception as exc:
        meta["status"] = "failed"
        meta["error"] = str(exc)
        raise
    finally:
        with manifest.open("x", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"Saved: {out}", flush=True)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("videos", nargs="*", help="Paths to clips; omit for the four representative samples")
    p.add_argument("--samples-dir", type=Path, default=Path("data/input/web_samples"))
    p.add_argument("--output", type=Path, default=Path("data/output/batch_compare"))
    p.add_argument("--model", default="yolo11n.pt")
    p.add_argument("--frames", type=int, default=10)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--confidence", type=float, default=.25)
    p.add_argument("--paths", nargs="+", default=DEFAULT_PATHS)
    p.add_argument("--save-previews", action="store_true")
    args = p.parse_args()
    try:
        run_batch(args)
    except (ValueError, RuntimeError, OSError) as exc:
        p.exit(1, f"Comparison failed: {exc}\n")


if __name__ == "__main__":
    main()
