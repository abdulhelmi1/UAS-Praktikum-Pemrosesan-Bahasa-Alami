"""
Gradio Configuration
====================

Environment dan settings untuk Gradio frontend.
"""

import os
from pathlib import Path

# API Configuration
API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")

# Gradio Server Configuration
GRADIO_HOST = os.getenv("GRADIO_HOST", "0.0.0.0")
GRADIO_PORT = int(os.getenv("GRADIO_PORT", 7860))
GRADIO_SHARE = os.getenv("GRADIO_SHARE", "false").lower() == "true"

# History Configuration
HISTORY_FILE = "gradio_app/history.json"
MAX_HISTORY = 100

# Audio Configuration
MAX_AUDIO_DURATION = 300  # 5 minutes
MIN_AUDIO_DURATION = 1    # 1 second
SAMPLE_RATE = 16000

# UI Configuration
THEME = "soft"
DARK_MODE = False

# Allowed modes (must match FastAPI config)
PROCESSING_MODES = [
    "preserve_code_switching",
    "normalized_output",
    "translation"
]
DEFAULT_MODE = "preserve_code_switching"

# Languages
SUPPORTED_LANGUAGES = ["id", "en", "ar"]
DEFAULT_TARGET_LANGUAGE = "en"

# Student ID
DEFAULT_STUDENT_ID = "2208107010023"

print(f"✓ Gradio Config loaded")
print(f"  API: {API_BASE_URL}")
print(f"  Server: {GRADIO_HOST}:{GRADIO_PORT}")
