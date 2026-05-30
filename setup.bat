@echo off
REM Quick Setup Script for Code-Switching Speech-to-Speech System (Windows)
REM This script automates Phase 1 setup tasks

setlocal enabledelayedexpansion

echo.
echo ========================================================================
echo Code-Switching Speech-to-Speech System - Quick Setup
echo ========================================================================
echo.

REM Get current directory
set PROJECT_DIR=%~dp0

echo [Step 1/5] Checking Python installation...
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python not found! Please install Python 3.9+
    echo Download from: https://www.python.org/downloads/
    pause
    exit /b 1
)
python --version
echo ✓ Python found
echo.

echo [Step 2/5] Creating virtual environment...
if exist "%PROJECT_DIR%env" (
    echo Virtual environment already exists. Skipping...
) else (
    python -m venv env
    echo ✓ Virtual environment created
)
echo.

echo [Step 3/5] Activating virtual environment...
call "%PROJECT_DIR%env\Scripts\activate.bat"
echo ✓ Virtual environment activated
echo.

echo [Step 4/5] Installing Python dependencies...
echo Installing from requirements.txt...
pip install -r "%PROJECT_DIR%requirements.txt" --quiet
if errorlevel 1 (
    echo ERROR: Failed to install dependencies
    pause
    exit /b 1
)
echo.
echo Installing google-genai (latest)...
pip install -U google-genai --quiet
echo ✓ All dependencies installed
echo.

echo [Step 5/5] Configuring environment...
if not exist "%PROJECT_DIR%.env" (
    echo Copying .env.example to .env...
    copy "%PROJECT_DIR%.env.example" "%PROJECT_DIR%.env" >nul
    echo ✓ .env file created
    echo.
    echo IMPORTANT: Edit the .env file and add your Gemini API key:
    echo   1. Open .env in your editor
    echo   2. Get your API key from https://aistudio.google.com/apikey
    echo   3. Replace 'your_api_key_here' with your actual key
) else (
    echo ✓ .env file already configured
)
echo.

echo ========================================================================
echo ✓ SETUP COMPLETE!
echo ========================================================================
echo.
echo Next steps:
echo   1. Edit .env file and configure GEMINI_API_KEY (IMPORTANT!)
echo   2. Run: python config.py (to verify configuration)
echo   3. Follow whisper.cpp setup in README.md
echo   4. Start FastAPI: uvicorn app.main:app --reload
echo.
echo For more info, see README.md
echo.
pause
