@echo off
setlocal
cd /d "%~dp0"
set "runtime=.venv\Scripts\python.exe"
"%runtime%" -V >nul 2>&1
if errorlevel 1 set "runtime=artifacts\python-test\python.exe"
if not exist "%runtime%" (
    echo Python is missing. Follow the setup instructions in README.md.
    pause
    exit /b 1
)
curl.exe -fsS --max-time 2 http://127.0.0.1:8765/api/studio >nul 2>&1
if not errorlevel 1 (
    echo Studio is already running at http://127.0.0.1:8765/
    pause
    exit /b 0
)
echo Loading Studio. Keep this window open while using http://127.0.0.1:8765/
if exist "artifacts\smollm2-360m-instruct\model.safetensors" (
    "%runtime%" -B -u -m blaude.studio --pretrained artifacts/smollm2-360m-instruct
) else if exist "artifacts\smollm2-360m\model.safetensors" (
    "%runtime%" -B -u -m blaude.studio --pretrained artifacts/smollm2-360m
) else (
    "%runtime%" -B -u -m blaude.studio
)
if errorlevel 1 pause
