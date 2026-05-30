@echo off
REM Launch Gradio Frontend Server
REM This script starts the Gradio interface for the multilingual voice chat system

title Gradio Frontend - Multilingual Voice Chat System

echo.
echo ========================================
echo  Gradio Frontend Server
echo ========================================
echo.

REM Check if .env exists
if not exist ".env" (
    echo Warning: .env file not found. Using default settings.
    echo Please configure API_BASE_URL if backend is on different host/port.
    echo.
)

REM Check if venv is activated
if not defined VIRTUAL_ENV (
    echo Activating virtual environment...
    call env\Scripts\activate.bat
    if errorlevel 1 (
        echo Error: Failed to activate virtual environment
        echo Run: python -m venv env
        pause
        exit /b 1
    )
)

REM Launch Gradio server
echo Starting Gradio server...
echo.
python -m gradio_app.run_server ^
    --host 127.0.0.1 ^
    --port 7860 ^
    --api-url http://localhost:8000

if errorlevel 1 (
    echo.
    echo Error: Failed to start Gradio server
    echo Make sure:
    echo   1. FastAPI backend is running on port 8000
    echo   2. All dependencies are installed (pip install -r requirements.txt)
    echo.
    pause
)
