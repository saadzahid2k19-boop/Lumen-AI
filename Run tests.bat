@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Run setup.bat first.
    pause
    exit /b 1
)
echo Python tests...
".venv\Scripts\python.exe" -m pip install -q -r requirements-test.txt
".venv\Scripts\python.exe" -m pytest
if exist "frontend\node_modules" (
    echo.
    echo App tests...
    cd frontend
    call npm test
    echo.
    echo Checking the app builds for the website...
    call npm run build
)
pause
