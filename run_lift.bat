@echo off
setlocal
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=%LOCALAPPDATA%\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Local\RubricRobotRL\venv\Scripts\python.exe"
if not exist "%PY%" set "PY=%LOCALAPPDATA%\RubricRobotRL\venv\Scripts\python.exe"
if not exist "%PY%" (
    echo Missing Python environment. See README.md.
    pause
    exit /b 1
)
if /i "%~1"=="sac_check" (
    "%PY%" -u sac_check.py
    if errorlevel 1 exit /b 1
    exit /b 0
)
"%PY%" -u lift_demo.py
if errorlevel 1 (
    echo Lift failed. Check the error above.
    pause
    exit /b 1
)
echo Lift succeeded. Open outputs\lift\lift.gif to replay.
pause
