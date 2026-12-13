@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Run setup.bat first.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -m pip install -q fastapi uvicorn
start "" cmd /c "timeout /t 8 >nul & start http://127.0.0.1:8000/docs"
".venv\Scripts\python.exe" -m uvicorn api:app --port 8000
pause
