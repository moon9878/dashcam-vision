#!/usr/bin/env bash
set -euo pipefail

if ! command -v python3.11 >/dev/null 2>&1; then
  echo "Python 3.11이 없습니다. Homebrew 설치 후: brew install python@3.11"
  exit 1
fi

python3.11 -m venv .venv
.venv/bin/python -m pip install --upgrade pip setuptools wheel
.venv/bin/python -m pip install torch torchvision
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install -e . --no-deps
.venv/bin/python scripts/verify_env.py

echo "완료. 실행: .venv/bin/python -m streamlit run app.py"

