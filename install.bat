@echo off
rem Ad Copilot -- one-time installation (Windows 10/11).
rem Creates a private Python environment in .venv and installs the packages.
setlocal
cd /d "%~dp0"
echo.
echo ==== Ad Copilot: installation ====
echo.

set "PY="
py -3.11 --version >nul 2>nul && set "PY=py -3.11"
if not defined PY (
    python --version 2>nul | findstr /c:"Python 3.11" >nul && set "PY=python"
)
if not defined PY (
    echo Python 3.11 was not found.
    echo Install Python 3.11 ^(64-bit^) from https://www.python.org/downloads/ and tick
    echo "Add python.exe to PATH" during setup, then run install.bat again.
    goto :fail
)
echo Using: %PY%

if not exist ".venv\Scripts\python.exe" (
    echo Creating the private environment .venv ...
    %PY% -m venv .venv || goto :fail
)

echo Installing packages ^(first time: 5-15 minutes^) ...
".venv\Scripts\python.exe" -m pip install --upgrade pip || goto :fail
".venv\Scripts\python.exe" -m pip install -r requirements-tested.txt
if errorlevel 1 (
    echo.
    echo Tested versions failed to install -- trying the latest compatible versions ...
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto :fail
)

if not exist "data\lab_session\ads" mkdir "data\lab_session\ads"
if not exist "data\lab_session\sessions" mkdir "data\lab_session\sessions"
if not exist "data\lab_session\scenes" mkdir "data\lab_session\scenes"

echo.
echo Checking the installation ...
".venv\Scripts\python.exe" -c "import mne, psychopy, pylsl, cv2, av, openai, numpy, scipy; print('All packages import OK')" || goto :fail

echo.
echo ==== Installation complete ====
echo Next: put your ad videos ^(.mp4^) in data\lab_session\ads, then double-click start_app.bat
echo For the AI features, set your OpenAI key once:  setx OPENAI_API_KEY "sk-..."
echo.
pause
exit /b 0

:fail
echo.
echo ==== Installation did NOT complete -- see the message above ====
pause
exit /b 1
