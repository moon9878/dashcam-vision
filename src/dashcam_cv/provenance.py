"""Everything needed to reproduce (or distrust) an evaluation run. Unknown values stay ``None`` with a reason."""
from __future__ import annotations

import hashlib
import importlib.metadata as md
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path

from . import paths

PACKAGES = ("torch", "torchvision", "ultralytics", "opencv-python", "numpy", "streamlit", "Pillow")
TIMING_METHOD = (
    "preprocess_ms: wall time of enhance_frame() (OpenCV, CPU) via perf_counter; "
    "detect_ms: wall time of detector.predict() (letterbox + inference + NMS) measured with device "
    "synchronisation before and after; the first measured frame is reported separately from later frames "
    "(lazy initialisation), and model load / warm-up are not part of per-frame times. "
    "Path execution order is rotated per processed frame inside compare_frame only."
)


def file_sha256(path: Path | str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def canonical_sha256(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()


def _git_exe() -> str | None:
    found = shutil.which("git")
    if found:
        return found
    for cand in (r"C:\Program Files\Git\cmd\git.exe", r"C:\Program Files (x86)\Git\cmd\git.exe"):
        if Path(cand).is_file():
            return cand
    return None


def git_state(root: Path | None = None) -> dict:
    """Commit and working-tree state. ``dirty`` runs are not reproducible from the commit hash alone,
    so a hash of the tracked diff is recorded too."""
    root = root or paths.project_root()
    exe = _git_exe()
    if exe is None:
        return {"available": False, "reason": "git executable not found"}

    def run(*a):
        return subprocess.run([exe, "-C", str(root), *a], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30)

    try:
        head = run("rev-parse", "HEAD")
        if head.returncode:
            return {"available": False, "reason": head.stderr.strip()[:200]}
        status = run("status", "--porcelain", "--untracked-files=no").stdout
        diff = run("diff", "HEAD").stdout
        return {"available": True, "commit": head.stdout.strip(),
                "branch": run("rev-parse", "--abbrev-ref", "HEAD").stdout.strip(),
                "dirty": bool(status.strip()), "dirty_files": [l[3:] for l in status.splitlines()][:50],
                "tracked_diff_sha256": hashlib.sha256(diff.encode("utf-8", "replace")).hexdigest() if diff else None}
    except (OSError, subprocess.SubprocessError) as exc:
        return {"available": False, "reason": str(exc)[:200]}


def package_versions() -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for name in PACKAGES:
        try:
            out[name] = md.version(name)
        except md.PackageNotFoundError:
            out[name] = None
    return out


def model_info(detector) -> dict:
    """Weights file path and SHA-256 when they can be found; otherwise say why not."""
    name = getattr(detector, "model_name", None)
    candidates = []
    ckpt = getattr(getattr(detector, "model", None), "ckpt_path", None)
    if ckpt:
        candidates.append(Path(ckpt))
    if name:
        candidates += [Path(name), paths.project_root() / name]
    for cand in candidates:
        try:
            if cand.is_file():
                return {"name": name, "weights_path": str(cand.resolve()), "weights_sha256": file_sha256(cand), "weights_bytes": cand.stat().st_size}
        except OSError:
            continue
    return {"name": name, "weights_path": None, "weights_sha256": None, "reason": "weights file not found on disk"}


def device_info(device) -> dict:
    info = {"device": str(device), "platform": platform.platform(), "python": sys.version.split()[0]}
    try:
        import torch
        info["torch_cuda_build"] = torch.version.cuda
        if getattr(device, "type", "") == "cuda":
            info["gpu_name"] = torch.cuda.get_device_name(device)
            info["gpu_total_memory_mb"] = round(torch.cuda.get_device_properties(device).total_memory / 1e6)
    except Exception as exc:  # torch missing or CUDA query failure must not break a run
        info["note"] = f"device query failed: {exc}"
    return info


def collect(detector, *, settings: dict, enhancement_configs: dict, extra: dict | None = None) -> dict:
    return {
        "git": git_state(),
        "packages": package_versions(),
        "model": model_info(detector),
        "device": device_info(detector.device),
        "detection_settings": settings,
        "enhancement_configs": enhancement_configs,
        "timing_method": TIMING_METHOD,
        "data_paths": paths.describe(),
        **(extra or {}),
    }
