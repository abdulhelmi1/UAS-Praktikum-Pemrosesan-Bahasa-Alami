#!/bin/bash
# Quick Setup Script for Code-Switching Speech-to-Speech System (Linux/macOS)
# This script automates Phase 1 setup tasks

echo ""
echo "========================================================================"
echo "Code-Switching Speech-to-Speech System - Quick Setup"
echo "========================================================================"
echo ""

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "[Step 1/5] Checking Python installation..."
if ! command -v python3 &> /dev/null; then
    echo "ERROR: Python3 not found! Please install Python 3.9+"
    echo "Ubuntu/Debian: sudo apt-get install python3 python3-venv"
    echo "macOS: brew install python3"
    exit 1
fi
python3 --version
echo "✓ Python found"
echo ""

echo "[Step 2/5] Creating virtual environment..."
if [ -d "$PROJECT_DIR/env" ]; then
    echo "Virtual environment already exists. Skipping..."
else
    python3 -m venv "$PROJECT_DIR/env"
    echo "✓ Virtual environment created"
fi
echo ""

echo "[Step 3/5] Activating virtual environment..."
source "$PROJECT_DIR/env/bin/activate"
echo "✓ Virtual environment activated"
echo ""

echo "[Step 4/5] Installing Python dependencies..."
echo "Installing from requirements.txt..."
pip install -q -r "$PROJECT_DIR/requirements.txt"
if [ $? -ne 0 ]; then
    echo "ERROR: Failed to install dependencies"
    exit 1
fi
echo ""
echo "Installing google-genai (latest)..."
pip install -q -U google-genai
echo "✓ All dependencies installed"
echo ""

echo "[Step 5/5] Configuring environment..."
if [ ! -f "$PROJECT_DIR/.env" ]; then
    echo "Copying .env.example to .env..."
    cp "$PROJECT_DIR/.env.example" "$PROJECT_DIR/.env"
    echo "✓ .env file created"
    echo ""
    echo "IMPORTANT: Edit the .env file and add your Gemini API key:"
    echo "  1. Open .env in your editor"
    echo "  2. Get your API key from https://aistudio.google.com/apikey"
    echo "  3. Replace 'your_api_key_here' with your actual key"
else
    echo "✓ .env file already configured"
fi
echo ""

echo "========================================================================"
echo "✓ SETUP COMPLETE!"
echo "========================================================================"
echo ""
echo "Next steps:"
echo "  1. Edit .env file and configure GEMINI_API_KEY (IMPORTANT!)"
echo "  2. Run: python config.py (to verify configuration)"
echo "  3. Follow whisper.cpp setup in README.md"
echo "  4. Start FastAPI: uvicorn app.main:app --reload"
echo ""
echo "For more info, see README.md"
echo ""
