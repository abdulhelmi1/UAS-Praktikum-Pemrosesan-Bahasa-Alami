import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env file if it exists
load_dotenv()

# =============================================================================
# PROJECT STRUCTURE
# =============================================================================
PROJECT_ROOT = Path(__file__).parent.absolute()

# Data & Storage
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
LOGS_DIR = os.path.join(DATA_DIR, "logs")
CORPUS_DIR = os.path.join(DATA_DIR, "corpus")
CORPUS_AUDIO_DIR = os.path.join(CORPUS_DIR, "audio")
CORPUS_TRANSCRIPTS_DIR = os.path.join(CORPUS_DIR, "transcripts")
CORPUS_MANIFEST_PATH = os.path.join(CORPUS_DIR, "corpus_manifest.json")

# App Directories
APP_DIR = os.path.join(PROJECT_ROOT, "app")
TEMP_AUDIO_DIR = os.path.join(APP_DIR, "temp_audio")
OUTPUT_AUDIO_DIR = os.path.join(APP_DIR, "output_audio")

def ensure_directories_exist():
    """Ensure all required system directories exist."""
    dirs = [
        LOGS_DIR, 
        TEMP_AUDIO_DIR, 
        OUTPUT_AUDIO_DIR, 
        CORPUS_AUDIO_DIR, 
        CORPUS_TRANSCRIPTS_DIR
    ]
    for d in dirs:
        os.makedirs(d, exist_ok=True)
    print(f"✓ Directories validated: {', '.join([os.path.basename(d) for d in dirs])}")

# Ensure critical directories exist
ensure_directories_exist()

# =============================================================================
# LOGGING CONFIGURATION
# =============================================================================
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
LOG_FILE = os.path.join(LOGS_DIR, "pipeline_system.log")
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"

# =============================================================================
# STT CONFIGURATION (Whisper.cpp)
# =============================================================================
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "large-v3-turbo")
WHISPER_ROOT = os.path.join(PROJECT_ROOT, "models", "whisper.cpp")

# Auto-detect binary path for Windows/Unix
# Berdasarkan pengecekan: models/whisper.cpp/build/bin/whisper-cli.exe
WHISPER_CPP_BIN = os.path.join(WHISPER_ROOT, "build", "bin")

if os.name == "nt":  # Windows
    WHISPER_EXECUTABLE = os.path.join(WHISPER_CPP_BIN, "whisper-cli.exe")
    if not os.path.exists(WHISPER_EXECUTABLE):
        WHISPER_EXECUTABLE = os.path.join(WHISPER_CPP_BIN, "main.exe")
else:  # Linux/macOS
    WHISPER_EXECUTABLE = os.path.join(WHISPER_CPP_BIN, "whisper-cli")
    if not os.path.exists(WHISPER_EXECUTABLE):
        WHISPER_EXECUTABLE = os.path.join(WHISPER_CPP_BIN, "main")

WHISPER_MODEL_PATH = os.path.join(WHISPER_ROOT, "models", f"ggml-{WHISPER_MODEL}.bin")

# =============================================================================
# LLM CONFIGURATION (Google Gemini)
# =============================================================================
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "models/gemini-1.5-flash")

# =============================================================================
# TTS CONFIGURATION (MMS-TTS)
# =============================================================================
MMS_CACHE_DIR = os.path.join(PROJECT_ROOT, "models", "mms_tts_cache")

# =============================================================================
# FASTAPI BACKEND CONFIGURATION
# =============================================================================
FASTAPI_HOST = os.getenv("FASTAPI_HOST", "0.0.0.0")
FASTAPI_PORT = int(os.getenv("FASTAPI_PORT", 8000))

# =============================================================================
# PIPELINE MODES & LANGUAGES
# =============================================================================
PROCESSING_MODES = ["preserve_code_switching", "normalized_output", "translation"]
DEFAULT_MODE = "preserve_code_switching"

SUPPORTED_LANGUAGES = ["id", "en", "ar"]
SUPPORTED_TARGET_LANGUAGES = ["id", "en", "ar"]
DEFAULT_TARGET_LANGUAGE = "en"

# =============================================================================
# VALIDATION
# =============================================================================
if __name__ == "__main__":
    print(f"✓ Configuration loaded and paths initialized.")
    print(f"Project root: {PROJECT_ROOT}")
    print(f"STT Model: {WHISPER_MODEL}")
    print(f"Gemini Model: {GEMINI_MODEL}")
    print(f"API Key: {'Configured' if GEMINI_API_KEY else 'MISSING'}")
