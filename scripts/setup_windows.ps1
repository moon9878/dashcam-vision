$ErrorActionPreference = "Stop"

if (-not (Get-Command py -ErrorAction SilentlyContinue)) {
    Write-Host "Python 3.11이 없습니다. 먼저 실행하세요: winget install -e --id Python.Python.3.11"
    exit 1
}

$version = & py -3.11 -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')"
if ($version -ne "3.11") { throw "Python 3.11을 찾지 못했습니다." }

& py -3.11 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install --upgrade pip setuptools wheel
& .\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
& .\.venv\Scripts\python.exe -m pip install -e . --no-deps
& .\.venv\Scripts\python.exe scripts\verify_env.py

Write-Host "완료. 실행: .\.venv\Scripts\python.exe -m streamlit run app.py"

