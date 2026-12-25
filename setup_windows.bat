@echo off
setlocal
cd /d "%~dp0"

echo ========================================
echo SMRITI - Gemini Website Setup
echo ========================================
echo.
py -3.12 --version >nul 2>&1
if errorlevel 1 (
  py -3.11 --version >nul 2>&1
  if errorlevel 1 (
    echo Python 3.11 or 3.12 was not found.
    echo Install Python 3.11 or 3.12, then run this file again.
    pause
    exit /b 1
  ) else (
    py -3.11 -m venv .venv
  )
) else (
  py -3.12 -m venv .venv
)

call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
if errorlevel 1 goto failed
python -m pip install -r requirements.txt
if errorlevel 1 goto failed

echo.
echo Setup complete.
echo Add your Gemini API key in Preferences or .streamlit\secrets.toml.
echo Then run run_smriti.bat.
pause
exit /b 0

:failed
echo.
echo Setup failed. Check the error above.
pause
exit /b 1
