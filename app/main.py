"""
FastAPI Backend for Code-Switching Speech-to-Speech System

Main entry point for the voice processing pipeline.
Provides /voice-chat endpoint for end-to-end audio processing.
"""

import os
import time
import shutil
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
import config
from app.utils import setup_logger, cleanup_temp_audio, save_json_result

# Initialize logger
logger = setup_logger(__name__, level=config.LOG_LEVEL)

# Directory where completed TTS audio is moved and served as static files.
# Unlike temp_audio (which gets cleaned up), output_audio persists until
# the client has had time to download the file.
OUTPUT_AUDIO_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output_audio")
os.makedirs(OUTPUT_AUDIO_DIR, exist_ok=True)

# Initialize FastAPI app
app = FastAPI(
    title="Code-Switching Speech-to-Speech System",
    description="End-to-end multilingual speech processing pipeline",
    version="1.0.0"
)

# Add CORS middleware for Gradio compatibility
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve output_audio folder as /audio/* so clients can download TTS results
app.mount("/audio", StaticFiles(directory=OUTPUT_AUDIO_DIR), name="audio")


# ============ HEALTH CHECK ENDPOINT ============
@app.get("/health")
async def health_check():
    return {
        "status": "online",
        "service": "Code-Switching Speech-to-Speech System",
        "version": "1.0.0"
    }


# ============ MAIN VOICE CHAT ENDPOINT ============
@app.post("/voice-chat")
async def voice_chat(
    audio_file: UploadFile = File(...),
    mode: str = Form(default=config.DEFAULT_MODE),
    target_language: str = Form(default=config.DEFAULT_TARGET_LANGUAGE)
):
    """
    Process audio through the complete pipeline:
    STT -> Text Processing -> LLM -> TTS -> Speech Output

    Returns JSON including output_audio_url — a URL the client can GET
    to download the synthesized WAV file.
    """
    start_time = time.time()

    try:
        # Validate mode
        if mode not in config.PROCESSING_MODES:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid mode. Must be one of: {', '.join(config.PROCESSING_MODES)}"
            )

        # Validate target language for translation mode
        if mode == "translation" and target_language not in config.SUPPORTED_TARGET_LANGUAGES:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid target_language. Must be one of: {', '.join(config.SUPPORTED_TARGET_LANGUAGES)}"
            )

        log_msg = f"Processing audio: {audio_file.filename}, mode={mode}"
        if mode == "translation":
            log_msg += f", target_language={target_language}"
        logger.info(log_msg)

        # Save uploaded file to temp directory
        temp_audio_path = os.path.join(config.TEMP_AUDIO_DIR, audio_file.filename)
        os.makedirs(config.TEMP_AUDIO_DIR, exist_ok=True)

        with open(temp_audio_path, "wb") as f:
            content = await audio_file.read()
            f.write(content)

        logger.debug(f"Audio saved to temp: {temp_audio_path}")

        # ============ CALL COMPLETE PIPELINE ============
        from app.pipeline import process_audio_end_to_end

        pipeline_result = process_audio_end_to_end(
            audio_path=temp_audio_path,
            mode=mode,
            target_language=target_language,
            save_log=True
        )

        if pipeline_result.get("status") != "success":
            raise HTTPException(
                status_code=500,
                detail=f"Pipeline failed: {pipeline_result.get('error', 'Unknown error')}"
            )

        # ============ MOVE TTS OUTPUT TO PERSISTENT FOLDER ============
        results = pipeline_result.get("results", {})
        metrics = pipeline_result.get("metrics", {})

        tts_audio_path = results.get("output_audio")  # absolute path in temp_audio
        output_audio_url = None
        output_audio_filesize = 0

        logger.info(f"Looking for TTS output: {tts_audio_path}")
        
        if tts_audio_path:
            if os.path.exists(tts_audio_path):
                # Get file size before moving
                output_audio_filesize = os.path.getsize(tts_audio_path)
                logger.info(f"✓ TTS file exists: {output_audio_filesize} bytes")
                
                audio_filename = os.path.basename(tts_audio_path)
                dest_path = os.path.join(OUTPUT_AUDIO_DIR, audio_filename)
                
                # Move file
                shutil.move(tts_audio_path, dest_path)
                
                # Verify file was moved
                if os.path.exists(dest_path):
                    dest_filesize = os.path.getsize(dest_path)
                    output_audio_url = f"/audio/{audio_filename}"
                    logger.info(f"✓ TTS audio moved: {dest_path} ({dest_filesize} bytes)")
                    logger.info(f"✓ Download URL: {output_audio_url}")
                else:
                    logger.error(f"❌ File move failed - destination not found: {dest_path}")
            else:
                logger.warning(f"❌ TTS audio file not found: {tts_audio_path}")
        else:
            logger.warning(f"❌ No output_audio path in results")

        # Clean up temp audio AFTER moving the TTS output
        cleanup_temp_audio(config.TEMP_AUDIO_DIR)

        # ============ BUILD RESPONSE ============
        response = {
            "status": "success",
            "input": {
                "filename": audio_file.filename,
                "mode": mode,
                "target_language": target_language if mode == "translation" else None
            },
            "results": {
                "transcript": results.get("input_transcript", ""),
                "normalized_transcript": results.get("normalized_transcript", ""),
                "language_detected": pipeline_result.get("pipeline", {}).get("stt", {}).get("language", "id"),
                "language_tags": results.get("language_tags", []),
                "llm_response": results.get("llm_response", ""),
                "output_audio_url": output_audio_url     # URL to download via /audio/filename
            },
            "latencies": {
                "stt_ms": metrics.get("per_stage", {}).get("stt", 0),
                "text_processing_ms": metrics.get("per_stage", {}).get("text_processing", 0),
                "llm_ms": metrics.get("per_stage", {}).get("llm", 0),
                "tts_ms": metrics.get("per_stage", {}).get("tts", 0),
                "total_ms": metrics.get("total_latency_ms", 0)
            },
            "mode": mode
        }

        return JSONResponse(status_code=200, content=response)

    except HTTPException as e:
        logger.error(f"HTTP Error: {e.detail}")
        cleanup_temp_audio(config.TEMP_AUDIO_DIR)
        return JSONResponse(
            status_code=e.status_code,
            content={"status": "error", "detail": e.detail}
        )
    except Exception as e:
        logger.error(f"Unexpected error in /voice-chat: {str(e)}", exc_info=True)
        cleanup_temp_audio(config.TEMP_AUDIO_DIR)
        return JSONResponse(
            status_code=500,
            content={"status": "error", "detail": f"Internal server error: {str(e)}"}
        )


# ============ DEDICATED AUDIO DOWNLOAD ENDPOINT ============
@app.get("/audio-download/{filename}")
async def download_audio(filename: str):
    """
    Download a synthesized audio file by filename.
    Alternative to the static /audio/* mount — returns the file as an attachment.
    """
    file_path = os.path.join(OUTPUT_AUDIO_DIR, filename)
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail=f"Audio file not found: {filename}")
    return FileResponse(
        path=file_path,
        media_type="audio/wav",
        filename=filename
    )


# ============ INFO ENDPOINT ============
@app.get("/info")
async def get_info():
    return {
        "system": "Code-Switching Speech-to-Speech System",
        "version": "1.0.0",
        "student_id": config.STUDENT_ID_PREFIX,
        "supported_languages": config.SUPPORTED_LANGUAGES,
        "processing_modes": config.PROCESSING_MODES,
        "models": {
            "stt": config.WHISPER_MODEL_NAME,
            "llm": config.GEMINI_MODEL,
            "tts": "Coqui TTS (local)"
        },
        "endpoints": [
            {"path": "/health",                   "method": "GET",  "description": "Health check"},
            {"path": "/info",                     "method": "GET",  "description": "System info"},
            {"path": "/voice-chat",               "method": "POST", "description": "Process audio through full pipeline"},
            {"path": "/audio/{filename}",         "method": "GET",  "description": "Download TTS audio (static)"},
            {"path": "/audio-download/{filename}","method": "GET",  "description": "Download TTS audio (attachment)"},
        ]
    }


# ============ STARTUP AND SHUTDOWN ============
@app.on_event("startup")
async def startup_event():
    logger.info("=" * 60)
    logger.info("Code-Switching Speech-to-Speech System - FastAPI Backend")
    logger.info("=" * 60)
    config.ensure_directories_exist()
    os.makedirs(OUTPUT_AUDIO_DIR, exist_ok=True)

    if not config.GEMINI_API_KEY:
        logger.warning("[WARNING] GEMINI_API_KEY not configured in .env")
    else:
        logger.info("[OK] Gemini API key loaded")

    logger.info(f"[OK] Listening on {config.FASTAPI_HOST}:{config.FASTAPI_PORT}")
    logger.info(f"[OK] TTS output served at /audio/*  (folder: {OUTPUT_AUDIO_DIR})")
    logger.info(f"[OK] Supported languages: {', '.join(config.SUPPORTED_LANGUAGES)}")
    logger.info(f"[OK] Processing modes: {', '.join(config.PROCESSING_MODES)}")


@app.on_event("shutdown")
async def shutdown_event():
    logger.info("Shutting down system...")
    cleanup_temp_audio()
    logger.info("[OK] Cleanup complete")


if __name__ == "__main__":
    import uvicorn
    logger.info(f"Starting FastAPI server on {config.FASTAPI_HOST}:{config.FASTAPI_PORT}")
    uvicorn.run(
        "app.main:app",
        host=config.FASTAPI_HOST,
        port=config.FASTAPI_PORT,
        reload=config.FASTAPI_RELOAD
    )