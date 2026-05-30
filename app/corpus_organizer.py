"""
Corpus Organizer: Scan audio files, analyze language composition, and populate corpus_manifest.json
"""

import os
import json
from typing import Dict, List, Any, Optional
from pathlib import Path
from app.language_tagging import analyze_text_linguistics, classify_code_switching_category, get_language_pair
from app.utils import setup_logger
import config

logger = setup_logger(__name__, level=config.LOG_LEVEL)


# Mapping of audio file to corpus metadata
# User defines this based on their audio recordings
CORPUS_MAPPING = {
    "2128_audio1.wav": {
        "category": "CS Mostly AR",
        "reference_transcript": "يَا أَخِي، أُرِيدُ book flight إِلَى Jeddah الأُسْبُوعَ القَادِمَ. هَلْ bisa bantu أَجِدَ أَفْضَلَ schedule وَرِحْلَةً مُبَاشِرَةً؟",
        "notes": "Arabic-English-Indonesian code-switching - Travel booking request"
    },
    "2128_audio2.wav": {
        "category": "CS Mostly AR",
        "reference_transcript": "أُرِيدُ arrange transport مِنْ Jeddah إِلَى Madinah غَدًا",
        "notes": "Arabic-English-Indonesian code-switching - Transport arrangement"
    },
    "2128_audio3.wav": {
        "category": "CS Mostly EN",
        "reference_transcript": "Can you help aku arrange transport dari Jeddah ke Madinah tomorrow",
        "notes": "English-Indonesian code-switching - Transport inquiry"
    },
    "2128_audio4.wav": {
        "category": "CS Mostly EN",
        "reference_transcript": "Explain step by step cara apply visa Saudi dengan benar",
        "notes": "English-Indonesian code-switching - Visa application instructions"
    },
    "2128_audio5.wav": {
        "category": "CS Mostly ID",
        "reference_transcript": "Aku mau book flight ke Jeddah minggu depan, bisa bantu schedule?",
        "notes": "Indonesian-English code-switching - Flight booking request"
    },
    "2128_audio6.wav": {
        "category": "CS Mostly ID",
        "reference_transcript": "Aku butuh travel umrah simple tapi include Madinah visit",
        "notes": "Indonesian-English code-switching - Umrah travel planning"
    },
    "2128_audio7.wav": {
        "category": "Instruction/Step-Based",
        "reference_transcript": "How to prepare dokumen umrah dari Indonesia dengan benar",
        "notes": "Instructions on preparing Umrah documents - Mixed EN-ID"
    },
    "2128_audio8.wav": {
        "category": "Information-Seeking",
        "reference_transcript": "Bagaimana proses visa Saudi untuk umrah dari Indonesia sekarang",
        "notes": "Question about Saudi visa process - Indonesian"
    },
    "2128_audio9.wav": {
        "category": "Instruction/Step-Based",
        "reference_transcript": "Guide aku cara pilih hotel di Makkah dekat Haram dengan budget terbatas",
        "notes": "Instructions on choosing hotel in Makkah - Indonesian-English"
    },
    "2128_audio10.wav": {
        "category": "Instruction/Step-Based",
        "reference_transcript": "Jelaskan step by step cara booking flight ke Jeddah secara online",
        "notes": "Step-by-step instructions on flight booking - Indonesian"
    }
}


def get_audio_duration(audio_path: str) -> float:
    """
    Get duration of audio file in seconds.
    
    Args:
        audio_path: Path to .wav file
    
    Returns:
        Duration in seconds (float), or 0.0 if error
    """
    try:
        import soundfile as sf
        data, samplerate = sf.read(audio_path)
        duration = len(data) / samplerate
        return round(duration, 1)
    except Exception as e:
        logger.warning(f"Could not read duration from {audio_path}: {e}")
        return 0.0


def analyze_single_corpus_item(audio_filename: str, audio_path: str, metadata: Dict[str, Any]) -> Dict[str, Any]:
    """
    Analyze single audio file and enrich with language analysis.
    
    Args:
        audio_filename: Filename (e.g., "2128_audio1.wav")
        audio_path: Full path to audio file
        metadata: Basic metadata (category, reference_transcript, notes)
    
    Returns:
        Enhanced metadata with language analysis
    """
    reference_transcript = metadata.get("reference_transcript", "")
    
    # Analyze language composition
    linguistics = analyze_text_linguistics(reference_transcript)
    
    # Get audio duration
    duration_sec = get_audio_duration(audio_path)
    
    # Build enhanced entry
    enhanced = {
        "audio_file": audio_filename,
        "category": metadata.get("category", "Unknown"),
        "reference_transcript": reference_transcript,
        "duration_seconds": duration_sec,
        "language_pair": get_language_pair(linguistics["language_dominance"]),
        "notes": metadata.get("notes", ""),
        
        # Language analysis
        "analysis": {
            "per_word_tags": linguistics["per_word_tags"],
            "code_switches": linguistics["code_switches"],
            "language_dominance": linguistics["language_dominance"],
            "switch_count": linguistics["switch_count"],
            "unique_languages": linguistics["unique_languages"],
            "complexity_score": linguistics["complexity_score"],
            "word_count": linguistics["word_count"],
            "is_multilingual": linguistics["is_multilingual"],
            "cs_category": classify_code_switching_category(linguistics["language_dominance"])
        }
    }
    
    return enhanced


def create_corpus_manifest(audio_dir: str, output_path: str, mapping: Dict[str, Dict[str, str]] = None) -> Dict[str, Any]:
    """
    Scan audio directory and create enhanced corpus_manifest.json with language analysis.
    
    Args:
        audio_dir: Path to corpus/audio/ directory
        output_path: Path to save corpus_manifest.json
        mapping: Dict mapping audio filename to metadata (category, reference_transcript, notes)
    
    Returns:
        Dictionary of corpus manifest (also saves to JSON file)
    """
    if mapping is None:
        mapping = CORPUS_MAPPING
    
    logger.info(f"Creating corpus manifest from {audio_dir}")
    
    # Ensure directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    manifest = {}
    
    # Process each audio file in mapping
    for audio_filename, metadata in sorted(mapping.items()):
        audio_path = os.path.join(audio_dir, audio_filename)
        
        if not os.path.exists(audio_path):
            logger.warning(f"Audio file not found: {audio_path}")
            continue
        
        logger.info(f"Analyzing {audio_filename}...")
        
        # Analyze and enrich
        enhanced = analyze_single_corpus_item(audio_filename, audio_path, metadata)
        
        # Use filename without extension as key
        key = audio_filename.replace(".wav", "")
        manifest[key] = enhanced
    
    # Save to JSON
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    
    logger.info(f"Corpus manifest saved to {output_path}")
    logger.info(f"Total samples: {len(manifest)}")
    
    return manifest


def load_corpus_manifest(manifest_path: str) -> Dict[str, Any]:
    """
    Load corpus manifest from JSON file.
    
    Args:
        manifest_path: Path to corpus_manifest.json
    
    Returns:
        Dictionary with all corpus entries
    """
    with open(manifest_path, 'r', encoding='utf-8') as f:
        manifest = json.load(f)
    return manifest


def get_samples_by_category(manifest: Dict[str, Any]) -> Dict[str, List[str]]:
    """
    Group corpus samples by category.
    
    Args:
        manifest: Corpus manifest dictionary
    
    Returns:
        Dict: {"CS Mostly ID": [...audio files...], "Commands": [...], ...}
    """
    by_category = {}
    
    for sample_id, sample_data in manifest.items():
        category = sample_data.get("category", "Unknown")
        
        if category not in by_category:
            by_category[category] = []
        
        by_category[category].append(sample_id)
    
    return by_category


def print_corpus_summary(manifest: Dict[str, Any]):
    """
    Print summary statistics of corpus.
    
    Args:
        manifest: Corpus manifest dictionary
    """
    print("\n" + "="*80)
    print("CORPUS SUMMARY")
    print("="*80)
    
    total_samples = len(manifest)
    print(f"Total samples: {total_samples}")
    
    # Group by category
    by_category = get_samples_by_category(manifest)
    
    print(f"\nSamples by category:")
    for category, samples in sorted(by_category.items()):
        print(f"  {category}: {len(samples)} samples")
    
    # Language composition stats
    print(f"\nLanguage composition across corpus:")
    total_id = sum(1 for s in manifest.values() if 'id' in s.get("language_pair", ""))
    total_en = sum(1 for s in manifest.values() if 'en' in s.get("language_pair", ""))
    total_ar = sum(1 for s in manifest.values() if 'ar' in s.get("language_pair", ""))
    
    print(f"  Indonesian (ID): {total_id} samples")
    print(f"  English (EN): {total_en} samples")
    print(f"  Arabic (AR): {total_ar} samples")
    
    # Code-switching complexity
    avg_complexity = sum(s.get("analysis", {}).get("complexity_score", 0) for s in manifest.values()) / total_samples
    print(f"\nAverage code-switching complexity: {avg_complexity:.3f}")
    
    # Sample details
    print(f"\nDetailed sample information:")
    for sample_id, sample_data in sorted(manifest.items()):
        print(f"\n  {sample_id}:")
        print(f"    Category: {sample_data.get('category')}")
        print(f"    Duration: {sample_data.get('duration_seconds')}s")
        print(f"    Language pair: {sample_data.get('language_pair')}")
        print(f"    CS Category: {sample_data.get('analysis', {}).get('cs_category')}")
        print(f"    Dominance: ID={sample_data.get('analysis', {}).get('language_dominance', {}).get('id', 0):.1%} | EN={sample_data.get('analysis', {}).get('language_dominance', {}).get('en', 0):.1%} | AR={sample_data.get('analysis', {}).get('language_dominance', {}).get('ar', 0):.1%}")
        print(f"    Code switches: {sample_data.get('analysis', {}).get('switch_count')}")
    
    print("\n" + "="*80)


if __name__ == "__main__":
    # Generate corpus manifest
    audio_dir = config.CORPUS_AUDIO_DIR
    manifest_path = os.path.join(config.CORPUS_DIR, "corpus_manifest.json")
    
    manifest = create_corpus_manifest(audio_dir, manifest_path)
    print_corpus_summary(manifest)
