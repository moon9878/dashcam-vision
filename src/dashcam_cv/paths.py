"""Where input videos and outputs live, independent of the current working directory or worktree.

Resolution order for the data root (the folder that contains ``input/`` and ``output/``):

1. environment variable ``DASHCAM_DATA_ROOT`` (explicit, wins over everything);
2. if this checkout is a git *worktree*, the ``data/`` folder of the main checkout when it exists
   (worktrees such as ``.worktrees/enhancement`` do not contain the large local data);
3. ``<project root>/data``.

``DASHCAM_INPUT_DIR`` / ``DASHCAM_OUTPUT_DIR`` override only ``input`` / ``output``.
Nothing here creates, downloads or overwrites anything.
"""

from __future__ import annotations

import os
from pathlib import Path

ENV_DATA_ROOT = "DASHCAM_DATA_ROOT"
ENV_INPUT = "DASHCAM_INPUT_DIR"
ENV_OUTPUT = "DASHCAM_OUTPUT_DIR"


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def main_checkout_root(root: Path | None = None) -> Path:
    """Return the main checkout when ``root`` is a git worktree, otherwise ``root`` itself."""
    root = (root or project_root()).resolve()
    git = root / ".git"
    if git.is_file():  # worktree: ".git" is a file "gitdir: <main>/.git/worktrees/<name>"
        try:
            text = git.read_text(encoding="utf-8").strip()
            if text.startswith("gitdir:"):
                gitdir = Path(text.split(":", 1)[1].strip())
                if not gitdir.is_absolute():
                    gitdir = (root / gitdir).resolve()
                main = gitdir.parents[2]  # <main>/.git/worktrees/<name> -> <main>
                if (main / ".git").is_dir():
                    return main
        except (OSError, IndexError):
            pass
    return root


def data_root() -> Path:
    env = os.environ.get(ENV_DATA_ROOT)
    if env:
        return Path(env).expanduser().resolve()
    main = main_checkout_root()
    if (main / "data").is_dir():
        return main / "data"
    return project_root() / "data"


def input_dir() -> Path:
    env = os.environ.get(ENV_INPUT)
    return Path(env).expanduser().resolve() if env else data_root() / "input"


def output_dir() -> Path:
    env = os.environ.get(ENV_OUTPUT)
    return Path(env).expanduser().resolve() if env else data_root() / "output"


def samples_dir() -> Path:
    return input_dir() / "web_samples"


def default_dataset() -> Path:
    return output_dir() / "evaluation_40"


def describe() -> dict[str, str]:
    """Human-readable record of where data is read from and why (shown in the UI and reports)."""
    if os.environ.get(ENV_DATA_ROOT):
        source = f"환경변수 {ENV_DATA_ROOT}"
    elif main_checkout_root() != project_root():
        source = "worktree의 메인 체크아웃 data/"
    else:
        source = "프로젝트 data/"
    return {
        "data_root": str(data_root()),
        "input_dir": str(input_dir()),
        "output_dir": str(output_dir()),
        "samples_dir": str(samples_dir()),
        "source": source,
    }
