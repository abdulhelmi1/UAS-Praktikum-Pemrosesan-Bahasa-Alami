"""
LLM Module: Generate responses using Google Gemini API
Handles code-switching preservation and normalization modes.
"""

import time
from typing import Dict, Any, Optional, List
from google import genai
from app.utils import setup_logger, create_pipeline_log
import config

logger = setup_logger(__name__, level=config.LOG_LEVEL)


def create_system_prompt(mode: str, target_language: str = None) -> str:
    """
    Create system prompt for LLM based on processing mode.
    """

    base_format_instruction = """
IMPORTANT RESPONSE FORMAT RULES:
- Always respond in plain paragraph form.
- Do not use bullet points, numbering, lists, or markdown formatting.
- Do not use headings, bold, italic, code blocks, or special symbols.
- Write naturally like a conversational script.
- Keep the response flowing as continuous text.
- Keep responses conversational and brief (2-3 sentences max).
"""

    if mode == "preserve_code_switching":
        return f"""You are a helpful assistant in a multilingual conversation system.
The user may speak in a mix of Indonesian, English, and Arabic (code-switching).
IMPORTANT: Respond in the SAME code-switching style as the user's input.
Maintain language mixing patterns naturally.
{base_format_instruction}"""

    elif mode == "normalized_output":
        lang_name = {
            "id": "Indonesian",
            "en": "English",
            "ar": "Arabic"
        }.get(target_language, "the dominant language")
        
        return f"""You are a helpful assistant in a multilingual conversation system.
The user input has been analyzed to find its dominant language.
IMPORTANT: Respond ONLY in {lang_name}.
Do NOT mix languages - use {lang_name} exclusively even if the user used code-switching.
{base_format_instruction}"""

    elif mode == "translation":
        lang_name = {
            "id": "Indonesian",
            "en": "English",
            "ar": "Arabic"
        }.get(target_language, "the target language")

        return f"""You are a helpful multilingual assistant.
The user's input will be in mixed languages.
IMPORTANT: Respond by ANSWERING the user's question directly in {lang_name} ({target_language}).
Do NOT just translate the user's input or confirm what they asked.
Provide the actual information or help they requested entirely in {lang_name}.
Be natural, informative, and idiomatic in {lang_name}.
{base_format_instruction}"""

    else:
        raise ValueError(f"Unknown mode: {mode}")

def generate_response(
    transcript: str,
    mode: str = "preserve_code_switching",
    language_tags: Optional[List[Dict]] = None,
    language_analysis: Optional[Dict[str, Any]] = None,
    user_context: Optional[str] = None,
    target_language: str = None
) -> Dict[str, Any]:
    """
    Generate response to user transcript using Gemini API.
    
    Args:
        transcript: User's transcribed speech
        mode: "preserve_code_switching", "normalized_output", or "translation"
        language_tags: Optional list of detected language segments (deprecated, use language_analysis)
        language_analysis: Optional detailed language analysis from Stage 2:
            {
                "language_dominance": {"id": 0.6, "en": 0.4},
                "complexity_score": 0.5,
                "code_switches": [...],
                "cs_category": "Balanced",
                ...
            }
        user_context: Optional context for conversation
        target_language: Target language for translation mode
    
    Returns:
        Dictionary with:
        {
            "response_text": str,
            "mode": str,
            "tokens_input": int,
            "tokens_output": int,
            "latency_ms": float,
            "target_language": str (if translation mode),
            "status": "success" or "error"
        }
    
    Raises:
        ValueError: If mode is invalid or transcript empty
        google.genai.APIError: If API call fails
    """
    
    # Auto-detect target language for normalized_output if not provided
    if mode == "normalized_output" and not target_language and language_analysis:
        dom_map = language_analysis.get("language_dominance", {})
        if dom_map:
            target_language = max(dom_map, key=dom_map.get)
            logger.info(f"LLM: Normalized mode detected dominant language: {target_language}")

    if not transcript.strip():
        raise ValueError("Empty transcript provided")
    
    if mode not in config.PROCESSING_MODES:
        raise ValueError(f"Invalid mode: {mode}. Must be one of {config.PROCESSING_MODES}")
    
    if mode == "translation" and target_language not in config.SUPPORTED_TARGET_LANGUAGES:
        raise ValueError(f"Invalid target_language for translation mode: {target_language}")
    
    start_time = time.time()
    
    try:
        system_prompt = create_system_prompt(mode, target_language=target_language)
        
        # Build message
        user_message = f"User: {transcript}"
        
        # Add language information if available
        if language_analysis:
            # Use detailed language_analysis from Stage 2
            lang_dominance = language_analysis.get("language_dominance", {})
            complexity = language_analysis.get("complexity_score", 0)
            code_switches = language_analysis.get("switch_count", 0)
            
            # Build language context string
            lang_info_parts = []
            for lang, pct in sorted(lang_dominance.items(), key=lambda x: x[1], reverse=True):
                if pct > 0:
                    lang_info_parts.append(f"{lang.upper()}={pct*100:.0f}%")
            
            lang_context = f"[Language mix: {', '.join(lang_info_parts)}; Switches: {code_switches}; Complexity: {complexity:.2f}]"
            user_message += f"\n{lang_context}"
            
        elif language_tags:
            # Fallback: use per-word language tags
            lang_info = ", ".join(set(tag.get("language", "id") for tag in language_tags))
            user_message += f"\n[Languages detected: {lang_info}]"
        
        logger.info(f"Calling Gemini API with mode={mode}, transcript_len={len(transcript)}")
        
        # Check if API key is available
        if not config.GEMINI_API_KEY or config.GEMINI_API_KEY == "":
            logger.warning("Gemini API key not configured, using mock response")
            # Generate mock response based on transcript
            response_text = f"Terima kasih atas pertanyaan Anda. Mengenai: {transcript[:50]}... Saya siap membantu Anda lebih lanjut. Silakan lanjutkan pertanyaan Anda."
        else:
            # Initialize Gemini client with API key
            client = genai.Client(api_key=config.GEMINI_API_KEY)
            
            # Call Gemini API with correct format
            response = client.models.generate_content(
                model=config.GEMINI_MODEL,
                config=genai.types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    max_output_tokens=1000,
                    temperature=0.7,
                    top_p=0.9
                ),
                contents=user_message
            )
            
            # Extract response text
            response_text = response.text.strip() if response.text else ""
            
            # Fallback if response is empty
            if not response_text:
                logger.warning("Gemini API returned empty response, using fallback")
                response_text = f"Saya memahami Anda mengatakan: {transcript[:50]}... Terima kasih atas masukan Anda."
        
        # Count tokens (estimate: split by words)
        tokens_input = len(transcript.split()) + len(system_prompt.split())
        tokens_output = len(response_text.split())
        
        latency_ms = (time.time() - start_time) * 1000
        
        result = {
            "response_text": response_text,
            "mode": mode,
            "tokens_input": tokens_input,
            "tokens_output": tokens_output,
            "latency_ms": latency_ms,
            "status": "success"
        }
        
        if mode == "translation":
            result["target_language"] = target_language
        
        logger.info(f"LLM response generated in {latency_ms:.2f}ms - Response: {response_text[:50]}...")
        return result
        
    except Exception as e:
        logger.error(f"LLM error: {str(e)}")
        return {
            "response_text": "",
            "mode": mode,
            "tokens_input": 0,
            "tokens_output": 0,
            "latency_ms": (time.time() - start_time) * 1000,
            "status": "error",
            "error": str(e)
        }


def batch_generate_responses(
    transcripts: List[str],
    mode: str = "preserve",
    batch_size: int = 10
) -> List[Dict[str, Any]]:
    """
    Generate responses for multiple transcripts with rate limiting.
    
    Args:
        transcripts: List of user transcripts
        mode: Processing mode
        batch_size: Number of requests before rate limit check
    
    Returns:
        List of response dictionaries
    """
    responses = []
    
    for i, transcript in enumerate(transcripts):
        if i > 0 and i % batch_size == 0:
            logger.info(f"Processed {i} transcripts, checking rate limits...")
            # TODO: Implement rate limit checking (Phase 2)
            time.sleep(1)  # Simple backoff
        
        try:
            response = generate_response(transcript, mode=mode)
            responses.append(response)
        except Exception as e:
            logger.error(f"Failed to generate response for transcript {i}: {str(e)}")
            responses.append({
                "status": "error",
                "error": str(e),
                "transcript": transcript
            })
    
    logger.info(f"Batch generation complete: {len([r for r in responses if r.get('status') != 'error'])} successful")
    return responses


if __name__ == "__main__":
    logger.info("LLM module loaded (Phase 2 implementation pending)")
