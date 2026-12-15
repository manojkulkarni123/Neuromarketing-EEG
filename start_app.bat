@echo off
rem Ad Copilot -- start the local app (opens http://127.0.0.1:8765 in your browser).
rem The first time, it runs the installation automatically.
rem Keep this window open while you use the app; close it to stop the app.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo First start: installing Ad Copilot ...
    call "%~dp0install.bat" "" nopause
    if not exist ".venv\Scripts\python.exe" (
        echo Installation did not complete -- see the messages above.
        pause
        exit /b 1
    )
)
"%~dp0.venv\Scripts\python.exe" "%~dp0app\server.py"
pause
