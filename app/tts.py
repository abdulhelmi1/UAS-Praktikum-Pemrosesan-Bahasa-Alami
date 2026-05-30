"""
TTS Module: Multilingual Text-to-Speech (Simplified Architecture)
Combines:
- Coqui VITS for Indonesian (local checkpoint)
- Meta MMS-TTS for English & Arabic (from HuggingFace)

No speaker cloning, no torchcodec, clean and simple.
"""

import os
import re
import time
import wave
import shutil
import tempfile
import subprocess
import json
from typing import Dict, Any, Optional, List

# Import config FIRST
import config

import torch
import numpy as np
from app.utils import setup_logger

logger = setup_logger(__name__, level="INFO")

# =============================================================================
# GLOBAL CACHES - Singleton pattern for model reuse
# =============================================================================
_mms_model_cache: Dict[str, Any] = {}  # {language: model}
_mms_tokenizer_cache: Dict[str, Any] = {}  # {language: tokenizer}

# =============================================================================
# CONSTANTS & CONFIGURATION
# =============================================================================
SUPPORTED_LANGUAGES = ["id", "en", "ar"]

# TTS Model Selection per Language
TTS_MODEL_FOR_LANGUAGE = {
    "id": "mms",    # Switched to Meta MMS-TTS
    "en": "mms",    # Meta MMS-TTS from HuggingFace
    "ar": "mms"     # Meta MMS-TTS from HuggingFace
}

# MMS-TTS Model IDs on HuggingFace Hub
MMS_MODEL_MAP = {
    "id": "facebook/mms-tts-ind",
    "en": "facebook/mms-tts-eng",
    "ar": "facebook/mms-tts-ara"
}

# MMS Cache directory (HuggingFace models)
MMS_CACHE_DIR = config.MMS_CACHE_DIR


# =============================================================================
# DEVICE MANAGEMENT
# =============================================================================
def _get_device() -> str:
    """Detect available device (CUDA or CPU)"""
    if torch.cuda.is_available():
        device = "cuda"
        logger.info("GPU available - using CUDA")
    else:
        device = "cpu"
        logger.info("GPU not available, using CPU")
    return device


# =============================================================================
# MMS-TTS MODEL LOADING
# =============================================================================
def load_mms_model(language: str) -> tuple:
    """
    Load Meta MMS-TTS model and tokenizer from HuggingFace Hub.
    Uses global caching to reuse models across calls.
    
    Args:
        language: Language code ("en" or "ar")
    
    Returns:
        Tuple of (model, tokenizer)
    
    Raises:
        ValueError: If language not supported
        ImportError: If transformers not installed
    """
    if language not in MMS_MODEL_MAP:
        raise ValueError(f"MMS-TTS not supported for {language}")
    
    # Check cache
    if language in _mms_model_cache:
        logger.debug(f"MMS-TTS {language} cache hit - reusing model")
        return _mms_model_cache[language], _mms_tokenizer_cache[language]
    
    try:
        from transformers import VitsModel, AutoTokenizer
        
        device = _get_device()
        model_id = MMS_MODEL_MAP[language]
        
        logger.info(f"Loading MMS-TTS {language.upper()} model from HuggingFace: {model_id}")
        logger.info(f"Device: {device}, Cache dir: {MMS_CACHE_DIR}")
        
        # Load model
        model = VitsModel.from_pretrained(
            model_id,
            cache_dir=MMS_CACHE_DIR
        )
        model = model.to(device)
        model.eval()
        
        # Load tokenizer
        tokenizer = AutoTokenizer.from_pretrained(
            model_id,
            cache_dir=MMS_CACHE_DIR
        )
        
        # Cache for reuse
        _mms_model_cache[language] = model
        _mms_tokenizer_cache[language] = tokenizer
        
        logger.info(f"[OK] MMS-TTS {language.upper()} model loaded successfully")
        return model, tokenizer
    
    except ImportError:
        logger.error("transformers not installed. Install with: pip install transformers")
        raise
    except Exception as e:
        logger.error(f"Failed to load MMS-TTS model: {e}")
        raise


# =============================================================================
# TEXT CLEANING
# =============================================================================
def clean_text(text: str) -> str:
    """
    Clean text by removing markdown formatting, bullet points, numbering.
    Preserves natural paragraph structure for better TTS quality.
    
    Args:
        text: Raw text from LLM response
    
    Returns:
        Cleaned text ready for TTS synthesis
    """
    # Remove markdown bold/italic markers
    text = re.sub(r'\*+', '', text)
    # Remove markdown headers
    text = re.sub(r'^#+\s*', '', text, flags=re.MULTILINE)
    # Remove numbered list prefixes (1., 2., etc.)
    text = re.sub(r'^\s*\d+\.\s+', '', text, flags=re.MULTILINE)
    # Remove bullet dashes at line start
    text = re.sub(r'^\s*[-•]\s+', '', text, flags=re.MULTILINE)
    # Replace common list separators
    text = re.sub(r':\s*\n', '. ', text)
    # Collapse multiple newlines into single space
    text = re.sub(r'[\r\n]+', ' ', text)
    # Collapse multiple spaces
    text = re.sub(r'\s{2,}', ' ', text)
    
    return text.strip()


# =============================================================================
# AUDIO FILE OPERATIONS
# =============================================================================
def concatenate_audio_segments(audio_files: List[str], output_path: str) -> str:
    """
    Concatenate multiple WAV audio files into a single output file.
    Used to join per-language TTS segments.
    
    Args:
        audio_files: List of paths to WAV files
        output_path: Path to save concatenated output
    
    Returns:
        Path to concatenated audio file
    
    Raises:
        ValueError: If audio_files is empty
    """
    if not audio_files:
        raise ValueError("audio_files cannot be empty")
    
    try:
        import soundfile as sf
        
        # Load all audio files
        audio_data = []
        sample_rate = None
        
        for i, audio_file in enumerate(audio_files):
            if not os.path.exists(audio_file):
                logger.warning(f"Audio file not found: {audio_file}")
                continue
            
            try:
                data, sr = sf.read(audio_file)
                
                if sample_rate is None:
                    sample_rate = sr
                elif sample_rate != sr:
                    logger.warning(
                        f"Sample rate mismatch in segment {i}: {sr}Hz vs {sample_rate}Hz. "
                        f"Will resample."
                    )
                    # Resample using linear interpolation
                    if sr != sample_rate:
                        ratio = sample_rate / sr
                        new_length = int(len(data) * ratio)
                        data = np.interp(
                            np.linspace(0, len(data) - 1, new_length),
                            np.arange(len(data)),
                            data
                        )
                
                # Ensure consistent shape
                if len(data.shape) == 1:
                    data = data.reshape(-1, 1) if len(audio_data) > 0 and len(audio_data[0].shape) > 1 else data
                
                audio_data.append(data)
                logger.debug(f"Loaded segment {i+1}: {audio_file} ({len(data)} samples)")
            
            except Exception as e:
                logger.error(f"Error loading audio segment {audio_file}: {str(e)}")
                raise
        
        if not audio_data:
            raise ValueError("No valid audio segments to concatenate")
        
        # Concatenate all segments
        concatenated = np.concatenate(audio_data, axis=0)
        
        # Save concatenated audio
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        sf.write(output_path, concatenated, sample_rate)
        
        logger.info(f"Audio concatenation complete: {output_path} ({len(concatenated)} samples @ {sample_rate}Hz)")
        return output_path
    
    except ImportError:
        logger.error("soundfile not installed. Install with: pip install soundfile")
        raise


# =============================================================================
# MMS-TTS SYNTHESIS
# =============================================================================
def synthesize_mms(
    text: str,
    language: str,
    output_path: str
) -> Dict[str, Any]:
    """
    Synthesize speech using Meta MMS-TTS model.
    
    Args:
        text: Text to synthesize
        language: Language code ("en" or "ar")
        output_path: Output WAV file path
    
    Returns:
        Dictionary with synthesis results
    """
    try:
        device = _get_device()
        start_time = time.time()
        
        # Load model and tokenizer
        model, tokenizer = load_mms_model(language)
        
        logger.info(f"MMS synthesis: text_len={len(text)}, language={language}")
        
        # Tokenize
        inputs = tokenizer(text, return_tensors="pt").to(device)
        
        # Generate waveform
        with torch.no_grad():
            output = model(**inputs).waveform
        
        # Convert to numpy and normalize
        waveform = output.cpu().numpy().squeeze()
        
        # Ensure correct shape (mono audio)
        if len(waveform.shape) > 1:
            waveform = waveform[0]  # Take first channel if stereo
        
        # Save as WAV (scipy for simplicity)
        try:
            from scipy.io import wavfile
            
            # MMS outputs at 16kHz
            sample_rate = 16000
            
            # Normalize to int16
            waveform = (waveform * 32767).astype(np.int16)
            
            os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
            wavfile.write(output_path, sample_rate, waveform)
            
        except ImportError:
            logger.error("scipy not installed. Install with: pip install scipy")
            raise
        
        # Validate output
        if not os.path.exists(output_path):
            raise RuntimeError(f"Output file not created: {output_path}")
        
        if os.path.getsize(output_path) == 0:
            raise RuntimeError(f"Output file is empty: {output_path}")
        
        # Verify WAV structure
        try:
            with wave.open(output_path, 'rb') as wav_file:
                channels = wav_file.getnchannels()
                framerate = wav_file.getframerate()
                frames = wav_file.getnframes()
                duration = frames / framerate
                
                logger.debug(f"✓ Valid WAV: {channels} ch, {framerate} Hz, {frames} frames ({duration:.2f}s)")
        except wave.Error as e:
            raise RuntimeError(f"Invalid WAV file generated: {e}")
        
        latency_ms = (time.time() - start_time) * 1000
        
        logger.info(f"MMS synthesis completed in {latency_ms:.2f}ms → {output_path}")
        
        return {
            "audio_path": output_path,
            "language": language,
            "model_used": "mms",
            "latency_ms": latency_ms,
            "text_length": len(text),
            "status": "success"
        }
    
    except Exception as e:
        latency_ms = (time.time() - start_time) * 1000
        error_msg = str(e)
        logger.error(f"MMS synthesis failed: {error_msg}")
        
        return {
            "audio_path": None,
            "language": language,
            "model_used": "mms",
            "latency_ms": latency_ms,
            "text_length": len(text),
            "status": "error",
            "error": error_msg
        }


# =============================================================================
# MAIN SYNTHESIS ROUTER
# =============================================================================
def synthesize_speech(
    text: str,
    language: str = "id",
    output_path: Optional[str] = None
) -> Dict[str, Any]:
    """
    Synthesize text to speech using appropriate model per language.
    
    Now uses Meta MMS-TTS for ALL supported languages (id, en, ar).
    
    Args:
        text: Text to synthesize
        language: Language code ('id', 'en', 'ar'). Defaults to 'id'.
        output_path: Optional output WAV file path. Auto-generated if not provided.
    
    Returns:
        Dictionary with keys:
            - audio_path: Path to synthesized audio file
            - language: Language used for synthesis
            - latency_ms: Synthesis latency in milliseconds
            - text_length: Character count of input text
            - model_used: Which model was used ('mms')
            - status: 'success' or 'error'
            - error: Error message if status is 'error'
    """
    if not text or not text.strip():
        raise ValueError("Text cannot be empty")
    
    if language not in SUPPORTED_LANGUAGES:
        raise ValueError(
            f"Unsupported language: {language}. Supported: {SUPPORTED_LANGUAGES}"
        )
    
    # Generate output path if not provided
    if output_path is None:
        os.makedirs(config.TEMP_AUDIO_DIR, exist_ok=True)
        output_path = os.path.join(
            config.TEMP_AUDIO_DIR,
            f"tts_{int(time.time() * 1000)}.wav"
        )
    else:
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    
    try:
        # Clean text
        cleaned_text = clean_text(text)
        
        if not cleaned_text:
            raise ValueError("Text is empty after cleaning")
        
        logger.info(
            f"TTS synthesis start — lang={language}, text_len={len(cleaned_text)}"
        )
        
        # Route to appropriate model (now all using MMS)
        return synthesize_mms(cleaned_text, language, output_path)
    
    except Exception as e:
        error_msg = str(e)
        logger.error(f"TTS synthesis failed: {error_msg}")
        
        return {
            "audio_path": None,
            "language": language,
            "model_used": "mms",
            "latency_ms": 0.0,
            "text_length": len(text),
            "status": "error",
            "error": error_msg
        }


# =============================================================================
# MULTILINGUAL SEGMENT SYNTHESIS
# =============================================================================
def synthesize_speech_with_language_segments(
    text: str,
    language_segments: List[Dict[str, str]],
    output_path: Optional[str] = None
) -> Dict[str, Any]:
    """
    Synthesize text-to-speech with per-language segments for code-switching support.
    
    Each segment is synthesized with its appropriate model/language.
    
    Args:
        text: Full text (for metadata)
        language_segments: List of {"text": str, "language": str} dicts
        output_path: Output WAV file path. Auto-generated if not provided.
    
    Returns:
        Dictionary with:
        {
            "audio_path": str,
            "languages_synthesized": List[str],
            "segment_count": int,
            "models_used": Dict[str, str],
            "latency_ms": float,
            "status": "success" or "error",
            "error": str (only on error)
        }
    """
    if not language_segments:
        raise ValueError("language_segments cannot be empty")
    
    start_time = time.time()
    
    # Generate output path if not provided
    if output_path is None:
        os.makedirs(config.TEMP_AUDIO_DIR, exist_ok=True)
        output_path = os.path.join(
            config.TEMP_AUDIO_DIR,
            f"tts_multilang_{int(time.time() * 1000)}.wav"
        )
    else:
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    
    try:
        logger.info(
            f"TTS multilingual synthesis start — "
            f"{len(language_segments)} segments, output: {output_path}"
        )
        
        segment_audio_files = []
        languages_synthesized = set()
        models_used = {}
        temp_dir = tempfile.mkdtemp(prefix="tts_segments_")
        
        # Process each segment
        for i, segment in enumerate(language_segments):
            segment_text = segment.get("text", "").strip()
            segment_lang = segment.get("language", "id")
            
            if not segment_text:
                logger.warning(f"Segment {i+1} is empty, skipping")
                continue
            
            if segment_lang not in SUPPORTED_LANGUAGES:
                logger.warning(f"Unsupported language in segment {i+1}: {segment_lang}, using 'id'")
                segment_lang = "id"
            
            # Synthesize this segment
            segment_output = os.path.join(temp_dir, f"segment_{i:03d}_{segment_lang}.wav")
            
            logger.debug(f"Synthesizing segment {i+1}/{len(language_segments)}: {segment_lang} — {segment_text[:50]}...")
            
            result = synthesize_speech(
                text=segment_text,
                language=segment_lang,
                output_path=segment_output
            )
            
            if result["status"] != "success":
                raise RuntimeError(f"Segment {i+1} synthesis failed: {result.get('error', 'Unknown error')}")
            
            segment_audio_files.append(result["audio_path"])
            languages_synthesized.add(segment_lang)
            models_used[segment_lang] = result.get("model_used", "unknown")
            
            logger.debug(f"  ✓ Segment {i+1} synthesized ({result['model_used']})")
        
        if not segment_audio_files:
            raise ValueError("No segments were successfully synthesized")
        
        # Concatenate all segments
        logger.info(f"Concatenating {len(segment_audio_files)} audio segments...")
        final_audio_path = concatenate_audio_segments(segment_audio_files, output_path)
        
        # Cleanup temp directory
        try:
            shutil.rmtree(temp_dir)
            logger.debug(f"Cleaned up temporary directory: {temp_dir}")
        except Exception as e:
            logger.warning(f"Could not cleanup temp directory {temp_dir}: {str(e)}")
        
        latency_ms = (time.time() - start_time) * 1000
        
        logger.info(
            f"Multilingual TTS synthesis complete in {latency_ms:.2f}ms "
            f"({len(segment_audio_files)} segments, {len(languages_synthesized)} languages)"
        )
        
        return {
            "audio_path": final_audio_path,
            "languages_synthesized": sorted(list(languages_synthesized)),
            "segment_count": len(segment_audio_files),
            "models_used": models_used,
            "latency_ms": latency_ms,
            "status": "success"
        }
    
    except Exception as e:
        latency_ms = (time.time() - start_time) * 1000
        error_msg = str(e)
        logger.error(f"Multilingual TTS synthesis failed: {error_msg}")
        
        return {
            "audio_path": None,
            "languages_synthesized": [],
            "segment_count": 0,
            "models_used": {},
            "latency_ms": latency_ms,
            "status": "error",
            "error": error_msg
        }


# =============================================================================
# BATCH SYNTHESIS
# =============================================================================
def batch_synthesize(
    texts: list,
    language: str = "id"
) -> list:
    """
    Synthesize multiple text samples in batch.
    
    Args:
        texts: List of text strings to synthesize
        language: Language code for all texts
    
    Returns:
        List of synthesis result dictionaries
    """
    results = []
    successful = 0
    
    for i, text in enumerate(texts, 1):
        try:
            result = synthesize_speech(text=text, language=language)
            results.append(result)
            if result["status"] == "success":
                successful += 1
        except Exception as e:
            logger.error(f"Batch synthesis failed for item {i}: {str(e)}")
            results.append({
                "audio_path": None,
                "language": language,
                "latency_ms": 0.0,
                "text_length": len(text),
                "status": "error",
                "error": str(e)
            })
    
    logger.info(f"Batch synthesis complete: {successful}/{len(texts)} successful")
    return results


# =============================================================================
# EXAMPLE USAGE
# =============================================================================
if __name__ == "__main__":
    print(f"MMS Cache Directory: {MMS_CACHE_DIR}")
    print(f"Temp Audio Directory: {config.TEMP_AUDIO_DIR}\n")
    
    # Test 1: Indonesian (Coqui)
    print("[Test 1] Indonesian synthesis (Coqui)...")
    result = synthesize_speech(
        text="Halo, saya adalah asisten suara berbasis kecerdasan buatan.",
        language="id",
        output_path=os.path.join(config.TEMP_AUDIO_DIR, "demo_id.wav")
    )
    print(f"Result: {result}\n")
    
    # Test 2: English (MMS-TTS)
    print("[Test 2] English synthesis (MMS-TTS)...")
    result = synthesize_speech(
        text="Hello, I am an AI voice assistant.",
        language="en",
        output_path=os.path.join(config.TEMP_AUDIO_DIR, "demo_en.wav")
    )
    print(f"Result: {result}\n")
    
    # Test 3: Arabic (MMS-TTS)
    print("[Test 3] Arabic synthesis (MMS-TTS)...")
    result = synthesize_speech(
        text="السلام عليكم، أنا مساعد صوتي بقوة الذكاء الاصطناعي.",
        language="ar",
        output_path=os.path.join(config.TEMP_AUDIO_DIR, "demo_ar.wav")
    )
    print(f"Result: {result}\n")
