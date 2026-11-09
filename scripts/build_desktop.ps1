$ErrorActionPreference = 'Stop'
$projectDir = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $projectDir
$pythonExe = Join-Path $projectDir '.venv\Scripts\python.exe'
$buildTag = Get-Date -Format 'yyyyMMdd_HHmmss_fff'
$destination = Join-Path $projectDir "dist\desktop_$buildTag"
$buildWork = Join-Path $projectDir "build\desktop_$buildTag"
New-Item -ItemType Directory -Path $buildWork -Force | Out-Null
# Ignore unrelated DLL folders supplied by other tools (e.g. Poppler's ICU).
# Their DLL names can collide with Windows libraries used by Qt.
$originalPath = $env:PATH
$env:PATH = "$projectDir\.venv\Scripts;$env:SystemRoot\System32;$env:SystemRoot"
try {
& $pythonExe -m PyInstaller --noconfirm --onedir --windowed --name DashcamVision --paths src --distpath $destination --workpath $buildWork --specpath $buildWork --collect-data ultralytics --copy-metadata ultralytics --exclude-module streamlit --exclude-module tkinter --exclude-module matplotlib.tests desktop.py
if ($LASTEXITCODE -ne 0) { throw 'Desktop build failed.' }
} finally {
    $env:PATH = $originalPath
}
$appDir = Join-Path $destination 'DashcamVision'
Copy-Item -LiteralPath (Join-Path $projectDir 'yolo11n.pt') -Destination $appDir
Copy-Item -LiteralPath (Join-Path $projectDir 'docs\desktop-demo.md') -Destination $appDir
New-Item -ItemType Directory -Path (Join-Path $appDir 'data\input\web_samples') -Force | Out-Null
New-Item -ItemType Directory -Path (Join-Path $appDir 'data\output') -Force | Out-Null
Write-Output "Built: $appDir\DashcamVision.exe"
