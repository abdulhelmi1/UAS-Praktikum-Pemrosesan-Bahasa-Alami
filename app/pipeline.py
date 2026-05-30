"""
Pipeline Orchestrator: Chains STT → Text Processing → LLM → TTS
Main execution logic for the end-to-end speech-to-speech system.

Enhanced with:
- Per-word language tagging on STT output
- Code-switching detection for better LLM prompting
- Language segmentation for TTS synthesis
"""

import time
from typing import Dict, Any, Optional
from app.utils import setup_logger, create_pipeline_log, save_json_result
from app.language_tagging import analyze_text_linguistics, classify_code_switching_category
from app import stt, text_processing, llm, tts
import config

logger = setup_logger(__name__, level=config.LOG_LEVEL)


def process_audio_end_to_end(
    audio_path: str,
    mode: str = "preserve",
    target_language: str = "en",
    save_log: bool = True
) -> Dict[str, Any]:
    """
    Process audio through complete pipeline: STT → Language Tagging → Text Processing → LLM → TTS.
    
    Args:
        audio_path: Path to input audio file
        mode: Processing mode ("preserve_code_switching", "normalized_output", "translation")
        target_language: Target language for translation mode (id/en/ar)
        save_log: Whether to save pipeline log to JSON
    
    Returns:
        Dictionary with complete pipeline results:
        {
            "status": "success" or "error",
            "input_audio": str (path),
            "user_id": str,
            "mode": str,
            "pipeline": {
                "stt": {...},
                "language_analysis": {          # NEW: Detailed language composition
                    "per_word_tags": [...],
                    "code_switches": [...],
                    "language_dominance": {...},
                    "complexity_score": float,
                    ...
                },
                "text_processing": {...},
                "llm": {...},
                "tts": {...},
                "tts_language_analysis": {...}  # NEW: Output language composition
            },
            "results": {
                "input_transcript": str,
                "normalized_transcript": str,
                "language_tags": list,          # Per-word language tags
                "llm_response": str,
                "output_audio": str
            },
            "metrics": {
                "total_latency_ms": float,
                "per_stage": {
                    "stt": float,
                    "language_tagging": float,  # NEW
                    "text_processing": float,
                    "llm": float,
                    "tts": float
                }
            }
        }
    """
    
    total_start_time = time.time()
    pipeline_logs = []
    results = {
        "status": "pending",
        "input_audio": audio_path,
        "mode": mode,
        "pipeline": {},
        "results": {},
        "metrics": {"per_stage": {}}
    }
    
    try:
        # ============ STEP 1: STT ============
        logger.info(f"[Pipeline] Starting STT for {audio_path}")
        stt_start = time.time()
        
        stt_result = stt.transcribe_audio(audio_path)
        stt_latency = (time.time() - stt_start) * 1000
        
        results["pipeline"]["stt"] = stt_result
        results["results"]["input_transcript"] = stt_result.get("text", "")
        results["metrics"]["per_stage"]["stt"] = stt_latency
        
        logger.info(f"[STT] Completed in {stt_latency:.2f}ms")
        
        # ============ STEP 2: LANGUAGE TAGGING (on STT output) ============
        logger.info("[Pipeline] Analyzing language composition of STT output")
        tagging_start = time.time()
        
        stt_transcript = results["results"]["input_transcript"]
        
        # Perform detailed language analysis
        linguistics = analyze_text_linguistics(stt_transcript)
        
        # Extract key metrics
        per_word_tags = linguistics["per_word_tags"]
        code_switches = linguistics["code_switches"]
        language_dominance = linguistics["language_dominance"]
        cs_category = classify_code_switching_category(language_dominance)
        
        # Store language analysis
        results["pipeline"]["language_analysis"] = {
            "per_word_tags": per_word_tags,
            "code_switches": code_switches,
            "language_dominance": language_dominance,
            "switch_count": linguistics["switch_count"],
            "unique_languages": linguistics["unique_languages"],
            "complexity_score": linguistics["complexity_score"],
            "word_count": linguistics["word_count"],
            "is_multilingual": linguistics["is_multilingual"],
            "cs_category": cs_category
        }
        
        tagging_latency = (time.time() - tagging_start) * 1000
        results["metrics"]["per_stage"]["language_tagging"] = tagging_latency
        
        logger.info(f"[Language Tagging] Completed in {tagging_latency:.2f}ms")
        logger.info(f"  - Languages: {', '.join(linguistics['unique_languages'])}")
        logger.info(f"  - Dominance: {', '.join([f'{lang.upper()}={pct:.1%}' for lang, pct in language_dominance.items() if pct > 0])}")
        logger.info(f"  - Code switches: {linguistics['switch_count']}")
        logger.info(f"  - Complexity: {linguistics['complexity_score']:.3f}")
        
        # ============ STEP 3: TEXT PROCESSING ============
        logger.info("[Pipeline] Starting text processing")
        proc_start = time.time()
        
        transcript = results["results"]["input_transcript"]
        text_prep = text_processing.prepare_for_llm(
            transcript,
            normalize=True,
            add_language_hints=True
        )
        
        results["pipeline"]["text_processing"] = text_prep
        results["results"]["normalized_transcript"] = text_prep.get("normalized_text", transcript)
        results["results"]["language_tags"] = per_word_tags  # Use detailed per-word tags from language analysis
        
        proc_latency = (time.time() - proc_start) * 1000
        results["metrics"]["per_stage"]["text_processing"] = proc_latency
        
        logger.info(f"[Text Processing] Completed in {proc_latency:.2f}ms")
        
        # ============ STEP 4: LLM ============
        logger.info(f"[Pipeline] Starting LLM with mode={mode}")
        llm_start = time.time()
        
        # Pass language analysis as context to LLM for better code-switching awareness
        llm_result = llm.generate_response(
            transcript=results["results"]["normalized_transcript"],
            mode=mode,
            language_tags=per_word_tags,
            language_analysis=results["pipeline"]["language_analysis"],  # NEW: detailed language context
            target_language=target_language if mode == "translation" else None
        )
        
        results["pipeline"]["llm"] = llm_result
        results["results"]["llm_response"] = llm_result.get("response_text", "")
        
        # Check for LLM errors
        if llm_result.get("status") != "success":
            logger.error(f"[LLM] Failed: {llm_result.get('error', 'Unknown error')}")
            raise RuntimeError(f"LLM generation failed: {llm_result.get('error', 'Unknown error')}")
        
        if not results["results"]["llm_response"].strip():
            logger.error("[LLM] Generated empty response")
            raise ValueError("LLM generated empty response - cannot continue to TTS")
        
        llm_latency = (time.time() - llm_start) * 1000
        results["metrics"]["per_stage"]["llm"] = llm_latency
        
        logger.info(f"[LLM] Completed in {llm_latency:.2f}ms")
        
        # ============ STEP 5: TTS (with language segmentation) ============
        logger.info("[Pipeline] Starting TTS synthesis with language-aware per-segment synthesis")
        tts_start = time.time()
        
        # Prepare response for TTS with language segmentation
        response_text = results["results"]["llm_response"]
        
        # Determine TTS strategy based on mode
        # - translation: force single segment in target language
        # - normalized_output: force single segment in response's dominant language
        # - preserve_code_switching: split into segments by language detected in response
        if mode == "translation" and target_language:
            logger.info(f"[TTS] Translation mode: forcing TTS language to {target_language}")
            # Create single segment with forced language
            tts_prep = {
                "language_segments": [
                    {"text": response_text, "language": target_language}
                ]
            }
            
            # Store language analysis for reference
            results["pipeline"]["tts_language_analysis"] = {
                "language_dominance": {target_language: 1.0},
                "unique_languages": [target_language],
                "is_multilingual": False,
                "segments": tts_prep.get("language_segments", []),
                "note": "Translation mode: forced to target language"
            }
        elif mode == "normalized_output":
            # Use the dominant language already detected in Stage 2 to stay consistent
            dom_map = results["pipeline"]["language_analysis"].get("language_dominance", {})
            dom_lang = max(dom_map, key=dom_map.get) if dom_map else "id"
            
            logger.info(f"[TTS] Normalized mode: forcing TTS to use input's dominant model: {dom_lang}")
            
            tts_prep = {
                "language_segments": [
                    {"text": response_text, "language": dom_lang}
                ]
            }
            
            results["pipeline"]["tts_language_analysis"] = {
                "language_dominance": {dom_lang: 1.0},
                "unique_languages": [dom_lang],
                "is_multilingual": False,
                "segments": tts_prep.get("language_segments", []),
                "note": f"Normalized mode: forced to dominant language ({dom_lang})"
            }
        else:
            # Default: auto-detect and segment for preserve_code_switching mode
            tts_prep = text_processing.prepare_for_tts(response_text, segment_by_language=True)
            
            # Analyze LLM response language composition for reference
            llm_linguistics = analyze_text_linguistics(response_text)
            results["pipeline"]["tts_language_analysis"] = {
                "language_dominance": llm_linguistics["language_dominance"],
                "unique_languages": llm_linguistics["unique_languages"],
                "is_multilingual": llm_linguistics["is_multilingual"],
                "segments": tts_prep.get("language_segments", [])
            }
        
        # Synthesize with per-language segmentation
        # Uses: Indonesian (id) → Coqui VITS with Wibowo speaker
        #       English (en), Arabic (ar) → Meta MMS-TTS (HuggingFace)
        tts_result = tts.synthesize_speech_with_language_segments(
            text=response_text,
            language_segments=tts_prep.get("language_segments", [])
        )
        
        results["pipeline"]["tts"] = tts_result
        results["results"]["output_audio"] = tts_result.get("audio_path")
        
        # Check for TTS errors
        if tts_result.get("status") != "success":
            logger.error(f"[TTS] Failed: {tts_result.get('error', 'Unknown error')}")
            raise RuntimeError(f"TTS synthesis failed: {tts_result.get('error', 'Unknown error')}")
        
        if not results["results"]["output_audio"]:
            logger.error("[TTS] Generated but no audio_path returned")
            raise ValueError("TTS synthesis did not return output audio path")
        
        tts_latency = (time.time() - tts_start) * 1000
        results["metrics"]["per_stage"]["tts"] = tts_latency
        
        logger.info(f"[TTS] Completed in {tts_latency:.2f}ms")
        if tts_result.get("status") == "success":
            logger.info(f"  - Output languages: {', '.join(tts_result.get('languages_synthesized', []))}")
            logger.info(f"  - Language segments: {tts_result.get('segment_count', 0)}")
            logger.info(f"  - Models used: {tts_result.get('models_used', {})}")
        else:
            logger.warning(f"  - TTS synthesis error: {tts_result.get('error', 'Unknown error')}")
        
        # ============ FINALIZE ============
        total_latency = (time.time() - total_start_time) * 1000
        results["metrics"]["total_latency_ms"] = total_latency
        results["status"] = "success"
        
        logger.info(f"[Pipeline] Complete! Total latency: {total_latency:.2f}ms")
        logger.info(f"  STT: {results['metrics']['per_stage']['stt']:.2f}ms")
        logger.info(f"  Language Tagging: {results['metrics']['per_stage']['language_tagging']:.2f}ms")
        logger.info(f"  Text Processing: {results['metrics']['per_stage']['text_processing']:.2f}ms")
        logger.info(f"  LLM: {results['metrics']['per_stage']['llm']:.2f}ms")
        logger.info(f"  TTS: {results['metrics']['per_stage']['tts']:.2f}ms")
        
        # Save log if requested
        if save_log:
            log_filename = f"pipeline_{int(time.time() * 1000)}.json"
            save_json_result(results, log_filename)
            logger.info(f"Pipeline log saved: {log_filename}")
        
        return results
        
    except Exception as e:
        logger.error(f"Pipeline error: {str(e)}", exc_info=True)
        results["status"] = "error"
        results["error"] = str(e)
        results["metrics"]["total_latency_ms"] = (time.time() - total_start_time) * 1000
        
        # Still save log on error
        if save_log:
            log_filename = f"pipeline_error_{int(time.time() * 1000)}.json"
            save_json_result(results, log_filename)
        
        return results


if __name__ == "__main__":
    logger.info("Pipeline module loaded (Phase 2 implementation pending)")
