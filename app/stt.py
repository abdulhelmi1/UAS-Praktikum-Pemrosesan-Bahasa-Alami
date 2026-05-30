"""
STT Module: Speech-to-Text using Whisper.cpp
==============================================

Converts audio files to transcriptions with language detection.

Features:
    - Whisper.cpp for fast offline STT
    - Auto language detection (id/en/ar)
    - Per-segment transcription tracking
    - JSON output parsing
"""

import subprocess
import os
import json
import time
import re
from typing import Dict, Any, Optional, List
from app.utils import setup_logger, create_pipeline_log
import config

logger = setup_logger(__name__, level=config.LOG_LEVEL)


def transcribe_audio(audio_path: str) -> Dict[str, Any]:
    """
    Transcribe audio file using Whisper.cpp.
    
    Process:
        1. Run Whisper.cpp transcription dengan auto language detection
        2. Parse JSON output
        3. Return structured result
    
    Args:
        audio_path: Path to audio file (.wav, .mp3, etc.)
    
    Returns:
        Dictionary with:
        {
            "text": str (transcription),
            "language": str (detected language code: id/en/ar),
            "duration": float (audio duration in seconds),
            "confidence": float (0-1, estimated confidence),
            "timestamp": str (ISO format)
        }
    
    Raises:
        FileNotFoundError: If audio file or whisper.cpp binary not found
        subprocess.CalledProcessError: If whisper.cpp execution fails
    """
    
    if not os.path.exists(audio_path):
        raise FileNotFoundError(f"Audio file not found: {audio_path}")
    
    if not os.path.exists(config.WHISPER_EXECUTABLE):
        raise FileNotFoundError(
            f"Whisper.cpp executable not found at {config.WHISPER_EXECUTABLE}. "
            "Please build whisper.cpp first (see README.md Phase 1, Step 3)"
        )
    
    start_time = time.time()
    logger.info(f"Starting STT transcription: {os.path.basename(audio_path)}")
    
    try:
        # Build whisper.cpp command dengan auto language detection
        output_dir = os.path.dirname(audio_path) or "."
        output_file_base = os.path.join(output_dir, os.path.splitext(os.path.basename(audio_path))[0])
        output_json = output_file_base + ".json"
        
        cmd = [
            config.WHISPER_EXECUTABLE,
            "-m", config.WHISPER_MODEL_PATH,
            "-l", "auto",  # Auto-detect language
            "-oj",  # Output JSON
            "-of", output_file_base,
            "-np",  # No prints to console
            audio_path
        ]
        
        logger.info(f"Running Whisper: {' '.join(cmd)}")
        
        # Execute whisper.cpp
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=300  # 5 minutes timeout
        )
        
        # Note: whisper-cli.exe may return exit code 1 even on successful transcription
        if result.returncode != 0 and not os.path.exists(output_json):
            logger.error(f"Whisper stderr: {result.stderr}")
            raise subprocess.CalledProcessError(result.returncode, cmd, result.stderr)
        
        # Parse JSON output
        if not os.path.exists(output_json):
            raise FileNotFoundError(f"Whisper output JSON not found: {output_json}")
        
        with open(output_json, 'r', encoding='utf-8') as f:
            whisper_output = json.load(f)
        
        # Extract transcription text from whisper-cli.exe JSON format
        text = ""
        if "transcription" in whisper_output and whisper_output["transcription"]:
            text = " ".join([segment.get("text", "").strip() for segment in whisper_output["transcription"]])
        
        # Detect language from Whisper output
        detected_language = "id"  # Default
        if "result" in whisper_output and "language" in whisper_output["result"]:
            lang = whisper_output["result"]["language"]
            if lang in config.SUPPORTED_LANGUAGES:
                detected_language = lang
            elif lang == "ar":
                detected_language = "ar"
        
        # Get audio duration (approximate from last segment)
        audio_duration = 0.0
        if "transcription" in whisper_output and whisper_output["transcription"]:
            last_segment = whisper_output["transcription"][-1]
            if "offsets" in last_segment and "to" in last_segment["offsets"]:
                # Convert milliseconds to seconds
                audio_duration = float(last_segment["offsets"]["to"]) / 1000.0
        
        # Estimate confidence
        confidence = 0.85
        
        # Construct result
        result = {
            "text": text.strip(),
            "language": detected_language,
            "duration": audio_duration,
            "confidence": min(confidence, 1.0),
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
        }
        
        # Cleanup JSON output file
        try:
            os.remove(output_json)
        except:
            pass
        
        latency = (time.time() - start_time) * 1000
        logger.info(
            f"STT completed in {latency:.2f}ms - "
            f"Text: {result['text'][:50]}... "
            f"Language: {result['language']}"
        )
        
        return result
        
    except subprocess.CalledProcessError as e:
        logger.error(f"Whisper.cpp execution failed: {str(e)}")
        raise
    except Exception as e:
        logger.error(f"STT error: {str(e)}")
        raise


def detect_language(text: str) -> str:
    """
    Detect language from text (post-STT fallback).
    Uses langdetect library for fallback language detection.
    
    Args:
        text: Text to detect language from
    
    Returns:
        Language code: 'id', 'en', or 'ar'
    """
    try:
        from langdetect import detect, LangDetectException
        
        if not text.strip():
            return "id"
        
        detected = detect(text)
        
        # Map to supported languages
        lang_map = {
            "id": "id",      # Indonesian
            "en": "en",      # English
            "ar": "ar",      # Arabic
            "in": "id",      # Indonesian (alternative code)
            "ms": "id",      # Malay (close to Indonesian)
        }
        
        return lang_map.get(detected, "id")
    
    except Exception as e:
        logger.warning(f"Language detection failed: {str(e)}, defaulting to Indonesian")
        return "id"


def batch_transcribe(audio_dir: str) -> List[Dict[str, Any]]:
    """
    Transcribe all audio files in a directory.
    
    Args:
        audio_dir: Directory containing audio files
    
    Returns:
        List of transcription results
    """
    results = []
    if not os.path.exists(audio_dir):
        logger.warning(f"Audio directory not found: {audio_dir}")
        return results
    
    audio_files = [f for f in os.listdir(audio_dir) if f.endswith(".wav")]
    logger.info(f"Found {len(audio_files)} audio files to transcribe")
    
    for audio_file in audio_files:
        audio_path = os.path.join(audio_dir, audio_file)
        try:
            result = transcribe_audio(audio_path)
            result["filename"] = audio_file
            results.append(result)
        except Exception as e:
            logger.error(f"Failed to transcribe {audio_file}: {str(e)}")
            results.append({
                "filename": audio_file,
                "error": str(e),
                "status": "failed"
            })
    
    logger.info(f"Batch transcription complete: {len([r for r in results if 'error' not in r])} successful")
    return results


if __name__ == "__main__":
    logger.info("STT module loaded (Phase 2 implementation pending)")
