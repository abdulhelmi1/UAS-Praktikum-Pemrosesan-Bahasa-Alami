#!/bin/bash
# Launch Gradio Frontend Server
# This script starts the Gradio interface for the multilingual voice chat system

echo "========================================"
echo "  Gradio Frontend Server"
echo "========================================"
echo ""

# Check if .env exists
if [ ! -f ".env" ]; then
    echo "Warning: .env file not found. Using default settings."
    echo "Please configure API_BASE_URL if backend is on different host/port."
    echo ""
fi

# Check if venv is activated
if [ -z "$VIRTUAL_ENV" ]; then
    echo "Activating virtual environment..."
    source env/bin/activate
    if [ $? -ne 0 ]; then
        echo "Error: Failed to activate virtual environment"
        echo "Run: python -m venv env"
        exit 1
    fi
fi

# Launch Gradio server
echo "Starting Gradio server..."
echo ""

python -m gradio_app.run_server \
    --host 127.0.0.1 \
    --port 7860 \
    --api-url http://localhost:8000

if [ $? -ne 0 ]; then
    echo ""
    echo "Error: Failed to start Gradio server"
    echo "Make sure:"
    echo "  1. FastAPI backend is running on port 8000"
    echo "  2. All dependencies are installed (pip install -r requirements.txt)"
    echo ""
    exit 1
fi
