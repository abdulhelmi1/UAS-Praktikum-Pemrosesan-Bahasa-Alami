"""
Language Tagging Module: Advanced Multilingual Code-Switching Detection
========================================================================

Detects language per-word untuk Indonesian, English, dan Arabic menggunakan:

Architecture:
    1. Unicode-aware tokenization (preserve punctuation metadata)
    2. Context window language detection (sliding window: 1 before + current + 1 after)
    3. Arabic Unicode script detection via regex (U+0600-U+06FF)
    4. Deterministic langdetect dengan seeding
    5. Per-word tagging dengan language confidence scores
    6. Code-switch detection (transition analysis)
    7. Linguistic complexity scoring
    8. Language dominance calculation

Key Features:
    - NO hardcoded keyword lists or manual vocabulary
    - Context-based detection (more accurate than single-word detection)
    - Arabic script detection as high-confidence indicator
    - Deterministic results via seeding
    - Unicode-aware, handles multilingual text properly
    - Production-friendly, lightweight, offline-capable
    - Backward-compatible output format

Output Format:
    {
        "per_word_tags": [
            {"word": str, "language": str, "confidence": float, "position": int, "has_arabic_script": bool},
            ...
        ],
        "code_switches": [
            {
                "from_language": str,
                "to_language": str,
                "at_word_position": int,
                "before_word": str,
                "after_word": str,
                "confidence": float
            },
            ...
        ],
        "language_dominance": {"id": float, "en": float, "ar": float},
        "switch_count": int,
        "unique_languages": List[str],
        "complexity_score": float,  # 0-1, based on switching frequency & diversity
        "word_count": int,
        "is_multilingual": bool
    }
"""

import re
import logging
import math
from typing import Dict, List, Tuple, Any, Optional
from collections import Counter
import unicodedata

# Language detection with deterministic seeding
from langdetect import detect, detect_langs, LangDetectException
from langdetect import DetectorFactory
DetectorFactory.seed = 0  # Ensure deterministic results

# Setup logger
logger = logging.getLogger(__name__)

# ============================================================================
# CONSTANTS & PATTERNS
# ============================================================================

# Supported languages
SUPPORTED_LANGUAGES = {'id', 'en', 'ar'}

# Arabic Unicode range (U+0600-U+06FF) - highly reliable for Arabic detection
ARABIC_PATTERN = re.compile(r'[\u0600-\u06FF]+')

# Script detection patterns
SCRIPT_PATTERNS = {
    'arabic': ARABIC_PATTERN,
    'latin': re.compile(r'[a-zA-Z]+', re.UNICODE),
    'digit': re.compile(r'\d+'),
}


# ============================================================================
# UNICODE-AWARE TOKENIZATION
# ============================================================================

def tokenize_with_punctuation(text: str) -> List[Tuple[str, int, int]]:
    """
    Unicode-aware tokenization yang preserve punctuation metadata.
    
    Handles:
    - Multi-script text (Latin, Arabic, digits)
    - Punctuation properly
    - Whitespace normalization
    - Unicode combining characters
    
    Args:
        text: Input text
    
    Returns:
        List of (token, start_pos, end_pos) tuples
        - token: word/punctuation string (whitespace-stripped)
        - start_pos: character position in original text
        - end_pos: end position in original text
    """
    if not text:
        return []
    
    tokens = []
    current_token = []
    start_pos = 0
    
    for i, char in enumerate(text):
        # Check whitespace using Unicode property
        if char.isspace():
            if current_token:
                token_str = ''.join(current_token).strip()
                if token_str:  # Only add non-empty tokens
                    tokens.append((token_str, start_pos, i))
                current_token = []
            start_pos = i + 1
        else:
            if not current_token:
                start_pos = i
            current_token.append(char)
    
    # Add final token
    if current_token:
        token_str = ''.join(current_token).strip()
        if token_str:
            tokens.append((token_str, start_pos, len(text)))
    
    return tokens


def is_punctuation_only(token: str) -> bool:
    """
    Check if token is purely punctuation (no alphanumeric).
    
    Args:
        token: Token string
    
    Returns:
        True if only punctuation
    """
    return len(token) > 0 and all(
        unicodedata.category(char).startswith('P')  # Punctuation category
        for char in token
    )


def remove_punctuation_from_token(token: str) -> str:
    """
    Remove leading and trailing punctuation from token.
    Preserves internal punctuation (e.g., "don't" stays "don't").
    
    Uses unicodedata.category() untuk Unicode-aware punctuation detection.
    
    Args:
        token: Token string
    
    Returns:
        Token dengan punctuation removed
    """
    if not token:
        return token
    
    # Remove leading punctuation using Unicode category
    start_idx = 0
    for i, char in enumerate(token):
        if not (unicodedata.category(char).startswith('P') or char.isspace()):
            start_idx = i
            break
    else:
        # All characters are punctuation/space
        return ""
    
    # Remove trailing punctuation
    end_idx = len(token)
    for i in range(len(token) - 1, -1, -1):
        if not (unicodedata.category(token[i]).startswith('P') or token[i].isspace()):
            end_idx = i + 1
            break
    
    return token[start_idx:end_idx]


# ============================================================================
# ARABIC SCRIPT DETECTION
# ============================================================================

def has_arabic_script(text: str) -> bool:
    """
    Detect jika text mengandung Arabic script (U+0600-U+06FF).
    
    Very reliable untuk Arabic, lebih akurat daripada langdetect
    untuk short tokens.
    
    Args:
        text: Token atau string
    
    Returns:
        True jika mengandung Arabic Unicode characters
    """
    if not text:
        return False
    return bool(ARABIC_PATTERN.search(text))


def detect_arabic_confidence(text: str) -> float:
    """
    Calculate confidence bahwa token adalah Arabic berdasarkan script composition.
    
    Args:
        text: Token string
    
    Returns:
        Confidence score 0-1
    """
    if not text:
        return 0.0
    
    # Count Arabic characters
    arabic_chars = len(ARABIC_PATTERN.findall(text))
    
    # Count total non-whitespace characters
    total_chars = len([c for c in text if not c.isspace()])
    
    if total_chars == 0:
        return 0.0
    
    # Return ratio of Arabic characters
    return arabic_chars / total_chars


# ============================================================================
# CONTEXT WINDOW LANGUAGE DETECTION
# ============================================================================

def detect_language_with_context(
    token: str,
    context_before: Optional[str] = None,
    context_after: Optional[str] = None,
    min_confidence: float = 0.3
) -> Tuple[str, float]:
    """
    Detect language menggunakan context window approach (sliding window).
    
    Strategy:
        1. **Arabic Script Detection**: Jika token memiliki Arabic script → AR (highest priority)
        2. **Context Window Detection**: Combine token + neighbors untuk better accuracy
        3. **Fallback Single-Word**: Jika context tidak conclusive
        4. **Default Fallback**: 'id' jika semua gagal
    
    Context window helps reduce ambiguity dari short words yang sulit dideteksi.
    
    Args:
        token: Current word
        context_before: Previous word (optional)
        context_after: Next word (optional)
        min_confidence: Minimum confidence threshold (unused, for API consistency)
    
    Returns:
        Tuple: (language_code: str, confidence: float)
    """
    
    if not token or not token.strip():
        return ('id', 0.0)
    
    clean_token = remove_punctuation_from_token(token)
    if not clean_token:
        return ('id', 0.0)
    
    # ====== Step 1: Quick Arabic script detection (highest priority) ======
    # Very reliable untuk Arabic, prioritas lebih tinggi dari statistical detection
    arabic_conf = detect_arabic_confidence(clean_token)
    if arabic_conf > 0.5:
        logger.debug(
            f"Token '{token}' detected as ARABIC via script detection "
            f"(confidence={arabic_conf:.2f})"
        )
        return ('ar', min(arabic_conf, 1.0))
    
    # ====== Step 2: Context window detection ======
    # Build context (current + neighbors for better accuracy)
    context_parts = []
    
    if context_before and context_before.strip():
        context_before_clean = remove_punctuation_from_token(context_before)
        if context_before_clean:
            context_parts.append(context_before_clean)
    
    # Always include current token
    context_parts.append(clean_token)
    
    if context_after and context_after.strip():
        context_after_clean = remove_punctuation_from_token(context_after)
        if context_after_clean:
            context_parts.append(context_after_clean)
    
    # Combine untuk context text
    context_text = ' '.join(context_parts)
    context_window_size = len(context_parts)
    
    try:
        # Detect language probabilities dari context
        lang_probs_list = detect_langs(context_text)
        
        # Filter ke supported languages only
        supported_probs = {
            lang_prob.lang: lang_prob.prob 
            for lang_prob in lang_probs_list 
            if lang_prob.lang in SUPPORTED_LANGUAGES
        }
        
        if supported_probs:
            # Select language dengan highest probability
            detected_lang = max(supported_probs, key=supported_probs.get)
            confidence = supported_probs[detected_lang]
            
            logger.debug(
                f"Token '{token}' detected as {detected_lang.upper()} "
                f"(context_window={context_window_size}w, confidence={confidence:.2f})"
            )
            
            return (detected_lang, confidence)
    
    except LangDetectException:
        logger.debug(f"Context window detection failed for '{token}', trying fallback")
    
    # ====== Step 3: Fallback - Single token detection ======
    try:
        detected = detect(clean_token)
        
        # Map detected language ke supported set
        if detected in SUPPORTED_LANGUAGES:
            confidence = 0.6  # Lower confidence untuk single-word detection
            logger.debug(
                f"Token '{token}' fallback detected as {detected.upper()} "
                f"(single-word, confidence={confidence:.2f})"
            )
            return (detected, confidence)
        
        # Try language mapping
        lang_map = {
            'id': 'id', 'in': 'id', 'ms': 'id',  # Indonesian variants
            'en': 'en', 'am': 'en',               # English variants
            'ar': 'ar',                            # Arabic
        }
        
        if detected in lang_map:
            mapped_lang = lang_map[detected]
            logger.debug(f"Token '{token}' mapped to {mapped_lang.upper()} from {detected}")
            return (mapped_lang, 0.55)
    
    except LangDetectException:
        logger.debug(f"Single-word detection failed for '{token}'")
    
    # ====== Step 4: Default fallback ======
    logger.debug(f"Using default language 'id' for token '{token}'")
    return ('id', 0.5)  # Conservative confidence


# ============================================================================
# PER-WORD TAGGING WITH CONTEXT
# ============================================================================

def tag_words_by_language_with_context(text: str) -> List[Dict[str, Any]]:
    """
    Tag setiap word dengan language menggunakan context window detection.
    
    Process:
        1. Tokenize text dengan Unicode-awareness
        2. For each token:
            a. Get context (word before, current, word after)
            b. Detect language using context window
            c. Analyze script (especially Arabic)
            d. Store tag dengan confidence
        3. Skip pure-punctuation tokens
    
    Args:
        text: Input text (dapat multilingual)
    
    Returns:
        List of per-word tags:
        [
            {
                "word": str,          # Original token
                "language": str,      # Detected language code (id/en/ar)
                "confidence": float,  # Detection confidence 0-1
                "position": int,      # Word position in sequence
                "has_arabic_script": bool
            },
            ...
        ]
    """
    if not text or not text.strip():
        return []
    
    # Tokenize dengan Unicode-awareness
    tokens = tokenize_with_punctuation(text)
    
    if not tokens:
        return []
    
    tagged_words = []
    
    # Process setiap token dengan context window
    for i, (token, start, end) in enumerate(tokens):
        # Skip if pure punctuation
        if is_punctuation_only(token):
            continue
        
        # Get neighboring tokens untuk context window
        context_before = tokens[i - 1][0] if i > 0 else None
        context_after = tokens[i + 1][0] if i < len(tokens) - 1 else None
        
        # Detect language dengan context
        language, confidence = detect_language_with_context(
            token=token,
            context_before=context_before,
            context_after=context_after
        )
        
        # Check jika token mengandung Arabic script
        has_arabic = has_arabic_script(token)
        
        tagged_words.append({
            "word": token,
            "language": language,
            "confidence": confidence,
            "position": len(tagged_words),  # Position dalam tagged sequence (excluding punctuation)
            "has_arabic_script": has_arabic
        })
    
    return tagged_words


# ============================================================================
# CODE-SWITCH DETECTION
# ============================================================================

def detect_code_switches(tagged_words: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Detect code-switching points (language transitions).
    
    A code switch terjadi ketika ada transisi dari satu bahasa ke bahasa lain.
    
    Args:
        tagged_words: Per-word tags dari tag_words_by_language_with_context()
    
    Returns:
        List of code-switch events:
        [
            {
                "from_language": str,
                "to_language": str,
                "at_word_position": int,     # Position di which switch occurs
                "before_word": str,          # Last word dari previous language
                "after_word": str,           # First word dari new language
                "confidence": float          # Average confidence dari both words
            },
            ...
        ]
    """
    if len(tagged_words) < 2:
        return []
    
    code_switches = []
    
    for i in range(len(tagged_words) - 1):
        current = tagged_words[i]
        next_word = tagged_words[i + 1]
        
        # Check jika language changes antara adjacent words
        if current["language"] != next_word["language"]:
            # Calculate switch confidence sebagai average dari both words
            switch_confidence = (current["confidence"] + next_word["confidence"]) / 2
            
            code_switches.append({
                "from_language": current["language"],
                "to_language": next_word["language"],
                "at_word_position": i,
                "before_word": current["word"],
                "after_word": next_word["word"],
                "confidence": switch_confidence
            })
    
    return code_switches


# ============================================================================
# LANGUAGE DOMINANCE CALCULATION
# ============================================================================

def calculate_language_dominance(tagged_words: List[Dict[str, Any]]) -> Dict[str, float]:
    """
    Calculate language dominance (percentage distribution).
    
    Percentage = (count of language X) / (total word count)
    
    Args:
        tagged_words: Per-word tags
    
    Returns:
        Language percentages: {"id": 0.6, "en": 0.3, "ar": 0.1}
    """
    if not tagged_words:
        return {"id": 1.0, "en": 0.0, "ar": 0.0}
    
    # Count occurrences per language
    lang_counts = Counter(tag["language"] for tag in tagged_words)
    total = len(tagged_words)
    
    # Calculate percentages untuk semua supported languages
    dominance = {}
    for lang in SUPPORTED_LANGUAGES:
        dominance[lang] = lang_counts.get(lang, 0) / total
    
    return dominance


# ============================================================================
# COMPLEXITY SCORING
# ============================================================================

def calculate_complexity_score(
    tagged_words: List[Dict[str, Any]],
    code_switches: List[Dict[str, Any]]
) -> float:
    """
    Calculate linguistic complexity score berdasarkan code-switching patterns.
    
    Complexity factors:
        1. **Switch Frequency** (40% weight):
            - Jumlah language transitions relative ke total words
            - Higher switching = more complex
        
        2. **Language Diversity** (40% weight):
            - Entropy dari language distribution
            - More balanced distribution = more complex
        
        3. **Detection Uncertainty** (20% weight):
            - Inverse of average switch confidence
            - Lower confidence = higher ambiguity = more complex
    
    Args:
        tagged_words: Per-word tags
        code_switches: Code-switching points
    
    Returns:
        Complexity score 0-1:
        - 0.0 = monolingual (no switching)
        - 0.5 = moderate code-switching
        - 1.0 = highly complex code-switching with ambiguity
    """
    if not tagged_words:
        return 0.0
    
    total_words = len(tagged_words)
    
    # ====== Component 1: Switch frequency ======
    # Normalized: switches / (total_words - 1)
    # Range: 0-1 where 1 = every word switches language
    if total_words > 1:
        switch_frequency = len(code_switches) / (total_words - 1)
    else:
        switch_frequency = 0.0
    
    # ====== Component 2: Language diversity (entropy-based) ======
    # Shannon entropy normalized ke 0-1
    lang_counts = Counter(tag["language"] for tag in tagged_words)
    unique_languages = len([c for c in lang_counts.values() if c > 0])
    
    if unique_languages <= 1:
        # Monolingual = no diversity
        language_diversity = 0.0
    else:
        # Calculate Shannon entropy: H(X) = -sum(p * log(p))
        probs = [c / total_words for c in lang_counts.values() if c > 0]
        entropy = -sum(p * math.log(p) for p in probs)
        
        # Normalize entropy ke 0-1 range
        # Max entropy untuk 3 languages: log(3) ≈ 1.099
        max_entropy = math.log(len(SUPPORTED_LANGUAGES))
        language_diversity = min(entropy / max_entropy, 1.0)
    
    # ====== Component 3: Detection confidence/uncertainty ======
    # Lower confidence = higher uncertainty = higher complexity
    if code_switches:
        avg_switch_confidence = sum(s["confidence"] for s in code_switches) / len(code_switches)
        # Invert: lower confidence becomes higher uncertainty
        confidence_uncertainty = 1.0 - avg_switch_confidence
    else:
        # No switches = low uncertainty
        confidence_uncertainty = 0.0
    
    # ====== Combine components dengan weighted average ======
    # Weights tuned untuk practical multilingual speech
    complexity = (
        0.4 * switch_frequency +          # 40% - how often language changes
        0.4 * language_diversity +        # 40% - how distributed languages are
        0.2 * confidence_uncertainty      # 20% - detection ambiguity
    )
    
    # Clamp ke valid range
    return min(max(complexity, 0.0), 1.0)


# ============================================================================
# COMPREHENSIVE ANALYSIS
# ============================================================================

def analyze_text_linguistics(text: str) -> Dict[str, Any]:
    """
    Comprehensive linguistic analysis untuk code-switching text.
    
    Pipeline:
        1. Per-word language tagging dengan context window
        2. Code-switch detection (language transitions)
        3. Language dominance calculation
        4. Linguistic complexity scoring
        5. Metadata generation
    
    Args:
        text: Input text (dapat multilingual)
    
    Returns:
        Complete analysis dictionary:
        {
            "per_word_tags": List[Dict],
            "code_switches": List[Dict],
            "language_dominance": Dict[str, float],
            "switch_count": int,
            "unique_languages": List[str],
            "complexity_score": float,
            "word_count": int,
            "is_multilingual": bool
        }
    """
    # Step 1: Per-word language tagging dengan context window
    per_word_tags = tag_words_by_language_with_context(text)
    
    # Step 2: Code-switch detection
    code_switches = detect_code_switches(per_word_tags)
    
    # Step 3: Language dominance calculation
    language_dominance = calculate_language_dominance(per_word_tags)
    
    # Step 4: Complexity score
    complexity_score = calculate_complexity_score(per_word_tags, code_switches)
    
    # Step 5: Metadata
    unique_languages = sorted([
        lang for lang in SUPPORTED_LANGUAGES 
        if language_dominance[lang] > 0
    ])
    is_multilingual = len(unique_languages) > 1
    
    return {
        "per_word_tags": per_word_tags,
        "code_switches": code_switches,
        "language_dominance": language_dominance,
        "switch_count": len(code_switches),
        "unique_languages": unique_languages,
        "complexity_score": complexity_score,
        "word_count": len(per_word_tags),
        "is_multilingual": is_multilingual
    }


# ============================================================================
# CODE-SWITCHING CLASSIFICATION
# ============================================================================

def classify_code_switching_category(
    dominance: Dict[str, float],
    threshold: float = 0.60
) -> str:
    """
    Classify code-switching category berdasarkan language dominance.
    
    Categories:
        - "Mostly ID": >60% Indonesian
        - "Mostly EN": >60% English
        - "Mostly AR": >60% Arabic
        - "Balanced": No language exceeds 60%
    
    Args:
        dominance: Language dominance percentages
        threshold: Threshold untuk "Mostly X" classification (default 60%)
    
    Returns:
        Category string
    """
    # Find dominant language
    max_lang = max(dominance, key=dominance.get)
    max_percentage = dominance[max_lang]
    
    # Classify berdasarkan dominance
    if max_percentage >= threshold:
        lang_names = {"id": "ID", "en": "EN", "ar": "AR"}
        return f"Mostly {lang_names.get(max_lang, 'ID')}"
    else:
        return "Balanced"


def get_language_pair(dominance: Dict[str, float]) -> str:
    """
    Generate language pair string untuk metadata.
    
    Returns language codes dengan percentage > 0, sorted.
    
    Args:
        dominance: Language percentages
    
    Returns:
        Format: "id-en-ar" atau "id-en" etc (only languages dengan percentage > 0)
    """
    present_langs = [
        lang for lang in SUPPORTED_LANGUAGES 
        if dominance[lang] > 0
    ]
    return "-".join(sorted(present_langs))


# ============================================================================
# BATCH PROCESSING
# ============================================================================

def batch_analyze(texts: List[str]) -> List[Dict[str, Any]]:
    """
    Analyze multiple texts in batch.
    
    Args:
        texts: List of text strings
    
    Returns:
        List of analysis results (one per input text)
    """
    results = []
    
    for i, text in enumerate(texts):
        try:
            result = analyze_text_linguistics(text)
            results.append(result)
        except Exception as e:
            logger.error(f"Error analyzing text #{i}: {str(e)}")
            
            # Return error result dengan struktur kompatibel
            results.append({
                "error": str(e),
                "per_word_tags": [],
                "code_switches": [],
                "language_dominance": {"id": 0, "en": 0, "ar": 0},
                "switch_count": 0,
                "unique_languages": [],
                "complexity_score": 0.0,
                "word_count": 0,
                "is_multilingual": False
            })
    
    return results
