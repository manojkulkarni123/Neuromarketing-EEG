@echo off
rem Ad Copilot -- start the local app (opens http://127.0.0.1:8765 in your browser).
rem Keep this window open while you use the app; close it to stop the app.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo The app is not installed yet. Double-click install.bat first.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" app\server.py
pause
