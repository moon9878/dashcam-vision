"""Cross-platform launch/check helper. Does not pull, install, or overwrite data."""
from __future__ import annotations
import argparse
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description="프로젝트 상태 확인과 실행")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--desktop", action="store_true")
    mode.add_argument("--web", action="store_true")
    mode.add_argument("--annotate", action="store_true")
    args = parser.parse_args()
    venv_python = ROOT / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    # Use this machine's environment, including when called with system Python.
    if venv_python.is_file() and Path(sys.prefix).resolve() != (ROOT / ".venv").resolve():
        return subprocess.call([str(venv_python), str(Path(__file__).resolve()), *sys.argv[1:]], cwd=ROOT)
    os.chdir(ROOT)
    packages = {name: importlib.util.find_spec(name) is not None
                for name in ("cv2", "torch", "ultralytics", "streamlit", "PySide6")}
    data = Path(os.environ.get("DASHCAM_DATA_ROOT", ROOT / "data")).expanduser().resolve()
    status = {"project": str(ROOT), "python": sys.version.split()[0],
              "venv_present": venv_python.is_file(), "packages": packages,
              "model_present": (ROOT / "yolo11n.pt").is_file(), "data": str(data),
              "local_samples_present": any((data / "input/web_samples").glob("*.mkv")) if (data / "input/web_samples").is_dir() else False,
              "annotations_present": (data / "output/evaluation_40/annotations.json").is_file()}
    if not (args.desktop or args.web or args.annotate):
        if packages["torch"]:
            from dashcam_cv.device import device_summary
            status["device"] = device_summary()
        print(json.dumps(status, ensure_ascii=False, indent=2))
        try:
            subprocess.run(["git", "status", "--short", "--branch"], cwd=ROOT, check=False)
        except FileNotFoundError:
            print("Git command unavailable")
        return 0 if sys.version_info[:2] == (3, 11) and all(packages.values()) else 1
    needed = ["cv2", "torch", "ultralytics", "PySide6" if args.desktop else "streamlit"]
    missing = [name for name in needed if not packages[name]]
    if missing or sys.version_info[:2] != (3,11):
        print("Python 3.11과 필요한 패키지를 설치하세요. docs/CONTINUE.md 참고. 누락:", ", ".join(missing))
        return 1
    if args.desktop and not status["model_present"]:
        print("데스크톱 실행 전 yolo11n.pt를 프로젝트 루트에 준비하세요. docs/CONTINUE.md 참고.")
        return 1
    command = [sys.executable, "desktop.py"] if args.desktop else [sys.executable, "-m", "streamlit", "run", "annotate.py" if args.annotate else "app.py"]
    return subprocess.call(command, cwd=ROOT)


if __name__ == "__main__":
    raise SystemExit(main())
