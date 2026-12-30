@echo off
rem Starts Scrutineer on Windows. The first run sets everything up, which takes a while.
cd /d "%~dp0"
set MODEL=qwen3.5:4b
rem Ollama's own folder, in case Windows does not know it yet right after the installation
set "PATH=%PATH%;%LOCALAPPDATA%\Programs\Ollama"

if not exist .venv\Scripts\uvicorn.exe (
    echo Installing the Python packages...
    py -3.12 -m venv .venv || goto failed
    .venv\Scripts\python -m pip install -r requirements.txt || goto failed
)

where ollama >nul 2>nul || (
    echo Ollama is missing. Install it from https://ollama.com/download and start this file again.
    goto failed
)
ollama show %MODEL% >nul 2>nul || ollama pull %MODEL% || goto failed

if not exist data\index\meta.json (
    .venv\Scripts\python -m scrutineer build || goto failed
)

echo Close this window to stop the app.
.venv\Scripts\python -m scrutineer serve --open
if errorlevel 1 goto failed
exit /b

:failed
echo.
echo Something went wrong. The message above says what.
pause
exit /b 1