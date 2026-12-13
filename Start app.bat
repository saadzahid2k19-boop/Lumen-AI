@echo off
cd /d "%~dp0frontend"
where npm >nul 2>nul
if errorlevel 1 (
    echo Node.js is not installed. Get it from nodejs.org, then try again.
    pause
    exit /b 1
)
if not exist "node_modules" (
    echo Installing the app's parts the first time - about a minute...
    call npm install
    if errorlevel 1 (
        echo Installing failed. Send Claude a screenshot of the message above.
        pause
        exit /b 1
    )
)
if not exist "public\textures\2k_jupiter.jpg" (
    echo Downloading real planet surfaces the first time...
    call node scripts\get-textures.mjs
)
echo Lumen opens in your browser. Keep this window open while you use it.
call npm run dev -- --open
pause
