@echo off
rem Presentation replay demo launcher for Windows. Stop the server with Ctrl+C.
setlocal
cd /d "%~dp0"
set "PYEXE="
where py >nul 2>nul
if not errorlevel 1 (
  py -3 -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>nul
  if not errorlevel 1 set "PYEXE=py -3"
)
if not defined PYEXE (
  where python >nul 2>nul
  if not errorlevel 1 (
    python -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>nul
    if not errorlevel 1 set "PYEXE=python"
  )
)
if not defined PYEXE (
  echo Python 3.10 or newer was not found.
  echo Install it from https://www.python.org/downloads/ and enable "Add python.exe to PATH".
  pause
  exit /b 1
)
%PYEXE% serve.py %*
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" (
  echo.
  echo The demo server stopped with an error, code %RC%. Read the message above.
  pause
)
exit /b %RC%
