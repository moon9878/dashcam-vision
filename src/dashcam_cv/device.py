"""Cross-platform PyTorch device selection."""

from __future__ import annotations

import torch


def select_device() -> torch.device:
    """Prefer NVIDIA CUDA, then Apple MPS, and finally CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def device_summary() -> dict[str, str | bool]:
    device = select_device()
    name = str(device)
    if device.type == "cuda":
        name = torch.cuda.get_device_name(device)
    elif device.type == "mps":
        name = "Apple Metal (MPS)"
    return {
        "selected": str(device),
        "name": name,
        "cuda_available": torch.cuda.is_available(),
        "mps_available": bool(
            hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        ),
    }

