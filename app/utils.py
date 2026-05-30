"""
Utility functions for audio I/O, logging, and data processing.
"""

import os
import json
import logging
from datetime import datetime
from typing import Dict, Any, Optional
import soundfile as sf
import numpy as np
from pathlib import Path

import config


def setup_logger(name: str, level: str = "INFO") -> logging.Logger:
    """
    Set up a logger with both file and console handlers.
    
    Args:
        name: Logger name (typically __name__)
        level: Logging level (INFO, DEBUG, ERROR)
    
    Returns:
        Configured logger instance
    """
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, level))
    
    # Ensure logs directory exists
    os.makedirs(config.LOGS_DIR, exist_ok=True)
    
    # File handler — UTF-8 so Unicode chars (from TTS/Whisper libs) don't crash on Windows
    file_handler = logging.FileHandler(config.LOG_FILE, encoding="utf-8")
    file_handler.setLevel(getattr(logging, level))
    
    # Console handler — force UTF-8 stream on Windows (cp1252 can't handle many Unicode chars)
    import sys, io
    stream = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace") \
        if hasattr(sys.stdout, "buffer") else sys.stdout
    console_handler = logging.StreamHandler(stream)
    console_handler.setLevel(getattr(logging, level))
    
    # Formatter
    formatter = logging.Formatter(config.LOG_FORMAT)
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)
    
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    
    return logger


def load_audio(audio_path: str) -> tuple:
    """
    Load audio file and return data + sample rate.
    
    Args:
        audio_path: Path to audio file (.wav, .mp3, .m4a)
    
    Returns:
        Tuple of (audio_data, sample_rate)
    
    Raises:
        FileNotFoundError: If audio file not found
        ValueError: If audio file cannot be loaded
    """
    if not os.path.exists(audio_path):
        raise FileNotFoundError(f"Audio file not found: {audio_path}")
    
    try:
        data, sr = sf.read(audio_path)
        return data, sr
    except Exception as e:
        raise ValueError(f"Failed to load audio file {audio_path}: {str(e)}")


def save_audio(audio_data: np.ndarray, sample_rate: int, output_path: str) -> str:
    """
    Save audio data to .wav file.
    
    Args:
        audio_data: Audio samples (numpy array)
        sample_rate: Sample rate in Hz
        output_path: Output file path
    
    Returns:
        Path to saved file
    
    Raises:
        Exception: If save fails
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    try:
        sf.write(output_path, audio_data, sample_rate)
        return output_path
    except Exception as e:
        raise Exception(f"Failed to save audio to {output_path}: {str(e)}")


def create_pipeline_log(
    step_name: str,
    input_data: Dict[str, Any],
    output_data: Dict[str, Any],
    latency_ms: float,
    status: str = "success",
    error_msg: Optional[str] = None
) -> Dict[str, Any]:
    """
    Create a structured log entry for a pipeline step.
    
    Args:
        step_name: Name of the pipeline step (e.g., "STT", "LLM", "TTS")
        input_data: Input to the step
        output_data: Output from the step
        latency_ms: Processing time in milliseconds
        status: "success" or "error"
        error_msg: Error message if status is "error"
    
    Returns:
        Dictionary with log entry
    """
    log_entry = {
        "timestamp": datetime.utcnow().isoformat(),
        "step": step_name,
        "status": status,
        "latency_ms": latency_ms,
        "input": input_data,
        "output": output_data,
    }
    if error_msg:
        log_entry["error"] = error_msg
    return log_entry


def save_json_result(
    data: Dict[str, Any],
    output_filename: str,
    output_dir: str = None
) -> str:
    """
    Save result dictionary as JSON file.
    
    Args:
        data: Dictionary to save
        output_filename: Name of output file (with .json extension)
        output_dir: Directory to save to (defaults to logs dir)
    
    Returns:
        Path to saved JSON file
    """
    output_dir = output_dir or config.LOGS_DIR
    os.makedirs(output_dir, exist_ok=True)
    
    output_path = os.path.join(output_dir, output_filename)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    return output_path


def load_json_result(json_path: str) -> Dict[str, Any]:
    """
    Load result from JSON file.
    
    Args:
        json_path: Path to JSON file
    
    Returns:
        Dictionary loaded from JSON
    """
    if not os.path.exists(json_path):
        raise FileNotFoundError(f"JSON file not found: {json_path}")
    
    with open(json_path, "r", encoding="utf-8") as f:
        return json.load(f)


def cleanup_temp_audio(temp_dir: str = None) -> int:
    """
    Delete all temporary audio files.
    
    Args:
        temp_dir: Directory to clean (defaults to config temp dir)
    
    Returns:
        Number of files deleted
    """
    temp_dir = temp_dir or config.TEMP_AUDIO_DIR
    deleted_count = 0
    
    if not os.path.exists(temp_dir):
        return deleted_count
    
    try:
        for filename in os.listdir(temp_dir):
            filepath = os.path.join(temp_dir, filename)
            if os.path.isfile(filepath):
                os.remove(filepath)
                deleted_count += 1
    except Exception as e:
        logger = setup_logger(__name__)
        logger.warning(f"Failed to clean temp audio: {str(e)}")
    
    return deleted_count


def format_latency_report(pipeline_logs: list) -> Dict[str, float]:
    """
    Aggregate latency metrics from pipeline logs.
    
    Args:
        pipeline_logs: List of log entries from pipeline run
    
    Returns:
        Dictionary with latency stats per stage
    """
    latencies = {}
    total_latency = 0
    
    for log_entry in pipeline_logs:
        step = log_entry.get("step")
        latency = log_entry.get("latency_ms", 0)
        
        if step not in latencies:
            latencies[step] = {"min": latency, "max": latency, "count": 0, "sum": 0}
        
        latencies[step]["min"] = min(latencies[step]["min"], latency)
        latencies[step]["max"] = max(latencies[step]["max"], latency)
        latencies[step]["sum"] += latency
        latencies[step]["count"] += 1
        total_latency += latency
    
    # Calculate averages
    for step in latencies:
        latencies[step]["avg"] = latencies[step]["sum"] / latencies[step]["count"]
    
    report = {
        "total_latency_ms": total_latency,
        "per_stage": latencies
    }
    return report


if __name__ == "__main__":
    logger = setup_logger(__name__, level="DEBUG")
    logger.info("Utils module loaded successfully")