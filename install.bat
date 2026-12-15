@echo off
rem Ad Copilot -- one-time installation (Windows 10/11).
rem Creates a private Python environment in .venv and installs the packages.
rem   install.bat          asks which install you want
rem   install.bat viewer   explore the included study only (small, about 2 minutes)
rem   install.bat full     also record and analyse new viewers (about 15 minutes)
setlocal
cd /d "%~dp0"
echo.
echo ==== Ad Copilot: installation ====
echo.

set "MODE=%~1"
if /i "%MODE%"=="viewer" goto :mode_ok
if /i "%MODE%"=="full" goto :mode_ok
echo Which install do you want?
echo   1 = Explore the study that comes with this project ^(results, scene editor, copilot^)
echo       small download, about 2 minutes. Choose this if you have no EEG equipment.
echo   2 = Full: also record new viewers with the Mitsar EEG cap and analyse them
echo       large download, about 15 minutes.
echo.
set "CHOICE=1"
set /p "CHOICE=Type 1 or 2 and press Enter [1]: "
set "MODE=viewer"
if "%CHOICE%"=="2" set "MODE=full"
:mode_ok
echo.
echo Install type: %MODE%

rem ---- find Python 3.11 (install it with winget if missing) -------------------
call :find_python
if defined PY goto :have_python
echo Python 3.11 was not found. Installing it now with winget ^(about 1 minute^) ...
winget install -e --id Python.Python.3.11 --scope user --accept-package-agreements --accept-source-agreements
call :find_python
if defined PY goto :have_python
echo.
echo Could not install Python automatically.
echo Install Python 3.11 ^(64-bit^) from https://www.python.org/downloads/ and tick
echo "Add python.exe to PATH" during setup, then run install.bat again.
goto :fail

:have_python
echo Using Python: %PY%

if not exist ".venv\Scripts\python.exe" (
    echo Creating the private environment .venv ...
    "%PY%" -m venv .venv || goto :fail
)

echo Installing packages ...
".venv\Scripts\python.exe" -m pip install --upgrade pip >nul
if /i "%MODE%"=="full" goto :install_full
".venv\Scripts\python.exe" -m pip install -r requirements-viewer.txt || goto :fail
set "CHECK=import numpy, cv2, av, openai"
goto :installed

:install_full
".venv\Scripts\python.exe" -m pip install -r requirements-tested.txt
if errorlevel 1 (
    echo.
    echo Tested versions failed to install -- trying the latest compatible versions ...
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto :fail
)
set "CHECK=import mne, psychopy, pylsl, cv2, av, openai, numpy, scipy"

:installed
if not exist "data\lab_session\ads" mkdir "data\lab_session\ads"
if not exist "data\lab_session\sessions" mkdir "data\lab_session\sessions"
if not exist "data\lab_session\scenes" mkdir "data\lab_session\scenes"

echo.
echo Checking the installation ...
".venv\Scripts\python.exe" -c "%CHECK%; print('All packages import OK')" || goto :fail

echo.
echo ==== Installation complete ====
echo Next: double-click start_app.bat
echo Optional, for the Ask copilot and AI labelling: setx OPENAI_API_KEY "sk-..."
echo.
if "%~2"=="nopause" exit /b 0
pause
exit /b 0

:fail
echo.
echo ==== Installation did NOT complete -- see the message above ====
pause
exit /b 1

rem ---- sets PY to a Python 3.11 executable, or leaves it empty -----------------
:find_python
set "PY="
for /f "delims=" %%P in ('py -3.11 -c "import sys; print(sys.executable)" 2^>nul') do set "PY=%%P"
if defined PY exit /b 0
for /f "delims=" %%P in ('python -c "import sys; print(sys.executable if sys.version_info[:2]==(3,11) else '')" 2^>nul') do set "PY=%%P"
if defined PY exit /b 0
if exist "%LOCALAPPDATA%\Programs\Python\Python311\python.exe" set "PY=%LOCALAPPDATA%\Programs\Python\Python311\python.exe"
exit /b 0
