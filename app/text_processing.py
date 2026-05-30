"""
Text Processing Module: Normalization, language detection, and code-switching tagging
Prepares text for LLM processing and TTS synthesis.

Language Detection: Character n-gram approach + Langdetect for full-text validation
"""

import re
from typing import List, Dict, Any, Optional, Tuple
from app.utils import setup_logger
import config
import os
from collections import Counter

logger = setup_logger(__name__, level=config.LOG_LEVEL)

# ===== Character n-gram patterns for language identification =====
# Based on frequent character patterns in each language

CHAR_PATTERNS = {
    'en': {
        'common_bigrams': {'th', 'he', 'in', 'er', 'an', 'ed', 'nd', 'or', 'te', 'es', 'al', 'ar', 'en', 'st'},
        'common_trigrams': {'the', 'ing', 'and', 'her', 'ent', 'ion', 'ter', 'err', 'was', 'for', 'you', 'all'},
        'vowel_pattern': r'[aeiou]',
        'common_words': {'the', 'a', 'and', 'or', 'to', 'of', 'in', 'is', 'that', 'this', 'be', 'have', 'from', 
                        'for', 'on', 'with', 'it', 'but', 'not', 'by', 'if', 'at', 'can', 'you', 'help', 'book', 
                        'flight', 'hotel', 'visa', 'travel', 'arrange', 'transport', 'schedule', 'visit'}
    },
    'id': {
        'common_bigrams': {'an', 'ng', 'ar', 'ka', 'da', 'tu', 'en', 'ra', 'in', 'di', 'er', 'at', 'ak', 'ta'},
        'common_trigrams': {'ang', 'dan', 'kan', 'ung', 'ara', 'aku', 'ada', 'yng', 'ari', 'eng', 'ant', 'ent'},
        'vowel_pattern': r'[aiueo]',
        'common_words': {'yang', 'dan', 'untuk', 'aku', 'dari', 'ke', 'di', 'mau', 'bisa', 'bantu', 'jeddah', 
                        'madinah', 'dengan', 'adalah', 'apa', 'mana', 'berapa', 'siapa', 'ini', 'itu', 'umrah', 
                        'haji', 'saya', 'kami', 'kamu'}
    },
    'ar': {
        'common_bigrams': {'ا', 'ل', 'ن', 'م', 'ت', 'ر', 'ي', 'ه', 'ع', 'د'},
        'common_trigrams': {'والا', 'المي', 'لتار', 'اله'},
        'vowel_pattern': r'[اإآءعوا]',
        'common_words': {'الله', 'السلام', 'عليكم', 'كيف', 'أنت', 'ما', 'في'}
    }
}

# ===== Langdetect for full-text validation =====
try:
    from langdetect import detect, detect_langs, LangDetectException
    LANGDETECT_AVAILABLE = True
except ImportError:
    LANGDETECT_AVAILABLE = False
    logger.warning("Langdetect not available. Install with: pip install langdetect")


def score_language_by_ngrams(word: str, lang: str) -> float:
    """
    Score how well a word matches a language using character n-grams.
    
    Args:
        word: Word to analyze
        lang: Language code to score ('en', 'id', 'ar')
    
    Returns:
        Score from 0.0 to 1.0
    """
    if lang not in CHAR_PATTERNS or not word:
        return 0.0
    
    word_lower = word.lower()
    patterns = CHAR_PATTERNS[lang]
    score = 0.0
    max_possible = 0.0
    
    # Check exact word match (highest priority)
    if word_lower in patterns.get('common_words', set()):
        return 0.99
    
    # Check bigrams
    bigrams = {word_lower[i:i+2] for i in range(len(word_lower)-1)}
    common_bigrams = patterns.get('common_bigrams', set())
    if common_bigrams:
        matching_bigrams = bigrams & common_bigrams
        score += len(matching_bigrams) * 0.3
        max_possible += len(bigrams) * 0.3
    
    # Check trigrams
    if len(word_lower) >= 3:
        trigrams = {word_lower[i:i+3] for i in range(len(word_lower)-2)}
        common_trigrams = patterns.get('common_trigrams', set())
        if common_trigrams:
            matching_trigrams = trigrams & common_trigrams
            score += len(matching_trigrams) * 0.4
            max_possible += len(trigrams) * 0.4
    
    # Check vowel patterns
    vowel_count = len(re.findall(patterns.get('vowel_pattern', r'[aeiou]'), word_lower))
    expected_vowel_ratio = 0.4  # Expected vowels per character
    vowel_ratio = vowel_count / len(word_lower) if word_lower else 0
    vowel_score = 1.0 - abs(vowel_ratio - expected_vowel_ratio)
    score += vowel_score * 0.3
    max_possible += 0.3
    
    # Normalize
    if max_possible > 0:
        return min(score / max_possible, 1.0)
    return 0.5


def detect_language_per_word(word: str) -> Tuple[str, float]:
    """
    Detect language for a single word using character n-grams.
    More reliable than general-purpose language detectors for code-switching.
    
    Args:
        word: Single word to detect
    
    Returns:
        Tuple of (language_code, confidence)
        - language_code: 'en', 'id', 'ar'
        - confidence: 0.0 to 1.0
    """
    if not word or len(word) < 2:
        return ('id', 0.5)
    
    # Score each language
    scores = {}
    for lang in CHAR_PATTERNS.keys():
        scores[lang] = score_language_by_ngrams(word, lang)
    
    # Find best match
    best_lang = max(scores, key=scores.get)
    best_score = scores[best_lang]
    
    # Use confidence threshold
    if best_score < 0.3:
        # Too uncertain, try Langdetect as backup for full-text context
        return ('id', 0.5)
    
    return (best_lang, best_score)


def normalize_text(text: str) -> str:
    """
    Normalize text by removing artifacts and standardizing format.
    
    Args:
        text: Raw text from STT
    
    Returns:
        Normalized text
    """
    if not text:
        return ""
    
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text)
    text = text.strip()
    
    # Standardize punctuation
    text = re.sub(r'\s+([.,!?;:])', r'\1', text)  # Remove space before punctuation
    
    return text.strip()


def detect_languages(text: str) -> List[str]:
    """
    Detect which languages are present in text.
    Uses Langdetect for full-text detection + character n-gram validation.
    
    Args:
        text: Text to analyze
    
    Returns:
        List of detected language codes (e.g., ['id', 'en', 'ar'])
    """
    if not text or len(text.strip()) < 3:
        return ["id"]
    
    detected_langs = set()
    
    # Method 1: Use Langdetect for full-text detection
    if LANGDETECT_AVAILABLE:
        try:
            predictions = detect_langs(text)
            for prediction in predictions:
                if prediction.prob > 0.1:  # At least 10% confidence
                    detected_langs.add(prediction.lang)
        except Exception as e:
            logger.debug(f"Langdetect failed: {str(e)}")
    
    # Method 2: Character n-gram based detection (more reliable for code-switching)
    # Split by spaces and check each word segment
    words = text.split()
    lang_word_counts = {'en': 0, 'id': 0, 'ar': 0}
    
    for word in words:
        lang, score = detect_language_per_word(word)
        if score > 0.4:  # Only count high-confidence words
            lang_word_counts[lang] += 1
    
    # Add languages that appear in word-level detection
    for lang, count in lang_word_counts.items():
        if count >= max(1, len(words) // 3):  # At least 1/3 of words
            detected_langs.add(lang)
    
    # Default to Indonesian if nothing detected
    if not detected_langs:
        detected_langs.add("id")
    
    return sorted(list(detected_langs))


def tag_code_switching(text: str) -> List[Dict[str, Any]]:
    """
    Segment text and tag by language using FastText (code-switching detection).
    
    Per-word language detection with confidence scores.
    
    Args:
        text: Text to analyze
    
    Returns:
        List of {"text": str, "language": str, "confidence": float, "word_count": int} dictionaries
    
    Example output:
        [
            {"text": "Can you help", "language": "en", "confidence": 0.94, "word_count": 3},
            {"text": "aku arrange", "language": "id", "confidence": 0.92, "word_count": 2},
            {"text": "flight", "language": "en", "confidence": 0.97, "word_count": 1}
        ]
    """
    if not text.strip():
        return [{"text": text, "language": "id", "confidence": 0.5, "word_count": 1}]
    
    words = text.split()
    if not words:
        return [{"text": text, "language": "id", "confidence": 0.5, "word_count": 1}]
    
    # Step 1: Tag each word with language and confidence using FastText
    word_tags = []
    for word in words:
        lang, confidence = detect_language_per_word(word)
        word_tags.append({
            "word": word,
            "language": lang,
            "confidence": confidence
        })
    
    # Step 2: Group consecutive words with same language
    tags = []
    current_segment = []
    current_lang = None
    current_confidence = 0.0
    segment_count = 0
    
    for tag in word_tags:
        word = tag["word"]
        lang = tag["language"]
        confidence = tag["confidence"]
        
        if current_lang is None:
            # Start first segment
            current_lang = lang
            current_segment = [word]
            current_confidence = confidence
            segment_count = 1
        elif lang == current_lang:
            # Same language, add to current segment
            current_segment.append(word)
            # Update confidence as weighted average
            current_confidence = (current_confidence * segment_count + confidence) / (segment_count + 1)
            segment_count += 1
        else:
            # Language change, save current segment and start new one
            if current_segment:
                tags.append({
                    "text": " ".join(current_segment),
                    "language": current_lang,
                    "confidence": round(current_confidence, 3),
                    "word_count": len(current_segment)
                })
            
            # Start new segment
            current_lang = lang
            current_segment = [word]
            current_confidence = confidence
            segment_count = 1
    
    # Step 3: Save final segment
    if current_segment:
        tags.append({
            "text": " ".join(current_segment),
            "language": current_lang or "id",
            "confidence": round(current_confidence, 3),
            "word_count": len(current_segment)
        })
    
    return tags if tags else [{"text": text, "language": "id", "confidence": 0.5, "word_count": 1}]


def analyze_text_complexity(text: str) -> Dict[str, Any]:
    """
    Analyze text properties: length, language diversity, complexity.
    
    Args:
        text: Text to analyze
    
    Returns:
        Dictionary with analysis results
    """
    language_tags = tag_code_switching(text)
    unique_languages = set(tag["language"] for tag in language_tags)
    
    return {
        "word_count": len(text.split()),
        "char_count": len(text),
        "languages_detected": list(unique_languages),
        "language_count": len(unique_languages),
        "code_switching_density": (len(language_tags) - 1) / max(len(language_tags), 1),
        "is_multilingual": len(unique_languages) > 1
    }


def prepare_for_llm(
    transcript: str,
    normalize: bool = True,
    add_language_hints: bool = False
) -> Dict[str, Any]:
    """
    Prepare transcript for LLM processing.
    
    Args:
        transcript: Raw transcribed text
        normalize: Whether to normalize text
        add_language_hints: Whether to include language tags in output
    
    Returns:
        Dictionary with prepared text and metadata
    """
    
    prepared = {
        "original_text": transcript,
        "normalized_text": normalize_text(transcript) if normalize else transcript,
        "languages_detected": detect_languages(transcript),
        "complexity_analysis": analyze_text_complexity(transcript)
    }
    
    if add_language_hints:
        prepared["language_tags"] = tag_code_switching(transcript)
    
    return prepared


def prepare_for_tts(
    text: str,
    segment_by_language: bool = True
) -> Dict[str, Any]:
    """
    Prepare text for TTS synthesis.
    
    Args:
        text: Response text to synthesize
        segment_by_language: Whether to segment text by language
    
    Returns:
        Dictionary with TTS-ready text and segmentation info
    """
    
    prepared = {
        "text": text,
        "language_segments": tag_code_switching(text) if segment_by_language else [{"text": text, "language": "id"}],
        "total_length": len(text),
        "estimated_duration_sec": len(text) / 10  # Rough estimate: ~10 chars per second
    }
    
    return prepared


def get_dominant_language(text: str) -> str:
    """
    Detect and return the dominant language in text.
    
    Args:
        text: Text to analyze
    
    Returns:
        Language code of dominant language ('id', 'en', 'ar')
    """
    # TODO: Implement with fasttext or langdetect (Phase 2)
    # For now, return Indonesian as default
    
    language_tags = tag_code_switching(text)
    if not language_tags:
        return "id"
    
    # Count occurrences of each language
    lang_counts = {}
    for tag in language_tags:
        lang = tag.get("language", "id")
        lang_counts[lang] = lang_counts.get(lang, 0) + 1
    
    # Return most common
    return max(lang_counts, key=lang_counts.get)


def normalize_to_dominant_language(text: str) -> Dict[str, Any]:
    """
    Normalize text to dominant language (remove code-switching).
    For Mode 2: Normalized Output
    
    Args:
        text: Text with possible code-switching
    
    Returns:
        Dictionary with:
        {
            "original_text": str,
            "normalized_text": str,
            "dominant_language": str,
            "source_languages": List[str],
            "status": "success" or "error"
        }
    """
    # TODO: Implement with translation API or ML model (Phase 2)
    # For now, return as-is (placeholder)
    
    try:
        dominant_lang = get_dominant_language(text)
        source_languages = detect_languages(text)
        
        return {
            "original_text": text,
            "normalized_text": text,  # TODO: Actual normalization in Phase 2
            "dominant_language": dominant_lang,
            "source_languages": source_languages,
            "status": "success"
        }
    except Exception as e:
        logger.error(f"Error in normalize_to_dominant_language: {str(e)}")
        return {
            "original_text": text,
            "normalized_text": text,
            "dominant_language": "id",
            "source_languages": [],
            "status": "error",
            "error": str(e)
        }


def translate_text(text: str, target_language: str) -> Dict[str, Any]:
    """
    Translate text to target language.
    For Mode 3: Translation
    
    Args:
        text: Text to translate
        target_language: Target language code ('id', 'en', 'ar')
    
    Returns:
        Dictionary with:
        {
            "original_text": str,
            "translated_text": str,
            "source_language": str,
            "target_language": str,
            "status": "success" or "error"
        }
    """
    # TODO: Implement with Google Translate or Gemini API (Phase 2)
    # For now, return as-is (placeholder)
    
    if target_language not in config.SUPPORTED_TARGET_LANGUAGES:
        return {
            "original_text": text,
            "translated_text": text,
            "source_language": "unknown",
            "target_language": target_language,
            "status": "error",
            "error": f"Unsupported target language: {target_language}"
        }
    
    try:
        source_lang = get_dominant_language(text)
        
        return {
            "original_text": text,
            "translated_text": text,  # TODO: Actual translation in Phase 2
            "source_language": source_lang,
            "target_language": target_language,
            "status": "success"
        }
    except Exception as e:
        logger.error(f"Error in translate_text: {str(e)}")
        return {
            "original_text": text,
            "translated_text": text,
            "source_language": "unknown",
            "target_language": target_language,
            "status": "error",
            "error": str(e)
        }


if __name__ == "__main__":
    logger.info("Text Processing module loaded (Phase 2 implementation pending)")
