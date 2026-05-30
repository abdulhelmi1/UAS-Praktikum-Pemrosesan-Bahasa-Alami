"""
Corpus Dataset Structure Documentation for Speech Code-Switching Practical Course

This document explains the generated corpus structure and language analysis capabilities.
"""

import json
import os
from pathlib import Path
import config
from app.corpus_organizer import load_corpus_manifest, print_corpus_summary, get_samples_by_category


def generate_analysis_report():
    """
    Generate a comprehensive analysis report of the corpus dataset.
    """
    manifest_path = os.path.join(config.CORPUS_DIR, "corpus_manifest.json")
    
    if not os.path.exists(manifest_path):
        print("❌ Corpus manifest not found. Please run corpus_organizer first.")
        return
    
    manifest = load_corpus_manifest(manifest_path)
    
    print("\n" + "="*100)
    print("CORPUS DATASET ANALYSIS REPORT")
    print("="*100)
    
    # Overview
    print(f"\n📊 DATASET OVERVIEW")
    print("-" * 100)
    print(f"Total audio samples: {len(manifest)}")
    print(f"Location: {config.CORPUS_AUDIO_DIR}")
    
    # Category breakdown
    print(f"\n📁 SAMPLES BY CATEGORY")
    print("-" * 100)
    by_category = get_samples_by_category(manifest)
    
    for category in sorted(by_category.keys()):
        samples = by_category[category]
        print(f"\n{category}: {len(samples)} samples")
        for sample_id in samples:
            sample = manifest[sample_id]
            print(f"  • {sample['audio_file']} ({sample['duration_seconds']}s)")
            print(f"    Languages: {sample['language_pair']}")
            print(f"    Dominance: {sample['analysis']['cs_category']}")
    
    # Language analysis details
    print(f"\n🌐 LANGUAGE COMPOSITION ANALYSIS")
    print("-" * 100)
    
    # Per-category language distribution
    print("\nLanguage dominance by category:")
    
    for category in sorted(by_category.keys()):
        samples = by_category[category]
        total_id = 0
        total_en = 0
        total_ar = 0
        
        for sample_id in samples:
            sample = manifest[sample_id]
            dominance = sample['analysis']['language_dominance']
            total_id += dominance.get('id', 0)
            total_en += dominance.get('en', 0)
            total_ar += dominance.get('ar', 0)
        
        avg_samples = len(samples)
        print(f"\n  {category}:")
        print(f"    Average ID: {total_id/avg_samples:.1%}")
        print(f"    Average EN: {total_en/avg_samples:.1%}")
        print(f"    Average AR: {total_ar/avg_samples:.1%}")
    
    # Code-switching complexity
    print(f"\n⚡ CODE-SWITCHING COMPLEXITY ANALYSIS")
    print("-" * 100)
    
    complexities = [s['analysis']['complexity_score'] for s in manifest.values()]
    avg_complexity = sum(complexities) / len(complexities)
    max_complexity = max(complexities)
    min_complexity = min(complexities)
    
    print(f"Average complexity score: {avg_complexity:.3f} (0=no switching, 1=maximum switching)")
    print(f"Range: {min_complexity:.3f} - {max_complexity:.3f}")
    
    print("\nComplexity by sample:")
    for sample_id in sorted(manifest.keys()):
        sample = manifest[sample_id]
        complexity = sample['analysis']['complexity_score']
        switches = sample['analysis']['switch_count']
        print(f"  {sample['audio_file']}: {complexity:.3f} ({switches} switch points)")
    
    # Per-word tagging example
    print(f"\n📝 PER-WORD LANGUAGE TAGGING EXAMPLE")
    print("-" * 100)
    
    first_sample = next(iter(manifest.values()))
    print(f"\nSample: {first_sample['audio_file']}")
    print(f"Text: {first_sample['reference_transcript']}")
    print(f"\nWord-by-word language tags:")
    
    for tag in first_sample['analysis']['per_word_tags'][:10]:  # Show first 10 words
        lang_emoji = {"id": "🇮🇩", "en": "🇬🇧", "ar": "🇸🇦"}
        print(f"  {lang_emoji.get(tag['language'], '  ')} {tag['word']:15s} ({tag['language']})")
    
    if len(first_sample['analysis']['per_word_tags']) > 10:
        print(f"  ... and {len(first_sample['analysis']['per_word_tags']) - 10} more words")
    
    # Code-switching pattern example
    print(f"\n🔄 CODE-SWITCHING PATTERN EXAMPLE")
    print("-" * 100)
    
    switches = first_sample['analysis']['code_switches']
    if switches:
        print(f"\nCode-switching events in: {first_sample['audio_file']}")
        print(f"Total switches: {len(switches)}\n")
        
        for i, switch in enumerate(switches[:5], 1):
            from_lang = {"id": "ID", "en": "EN", "ar": "AR"}[switch['from']]
            to_lang = {"id": "ID", "en": "EN", "ar": "AR"}[switch['to']]
            print(f"  Switch {i}: {from_lang} → {to_lang}")
            print(f"    Word {switch['at_word_pos']}: \"{switch['before']}\" → \"{switch['after']}\"")
        
        if len(switches) > 5:
            print(f"  ... and {len(switches) - 5} more switches")
    else:
        print(f"No code-switching detected in this sample (monolingual)")
    
    # Summary statistics
    print(f"\n📈 SUMMARY STATISTICS")
    print("-" * 100)
    
    # Count multilingual samples
    multilingual = sum(1 for s in manifest.values() if s['analysis']['is_multilingual'])
    print(f"Multilingual samples: {multilingual}/{len(manifest)}")
    
    # Total code switches across corpus
    total_switches = sum(s['analysis']['switch_count'] for s in manifest.values())
    print(f"Total code-switching events: {total_switches}")
    
    # Average duration
    avg_duration = sum(s.get('duration_seconds', 0) for s in manifest.values()) / len(manifest)
    print(f"Average duration per sample: {avg_duration:.1f}s")
    
    # Files per category statistics
    print(f"\nFiles per category:")
    for category in sorted(by_category.keys()):
        print(f"  {category}: {len(by_category[category])}")
    
    print("\n" + "="*100)
    print("✅ CORPUS READY FOR PIPELINE PROCESSING")
    print("="*100)
    print("""
Next steps for practical course:
1. Run evaluation_runner.py to process all corpus samples through STT→LLM→TTS pipeline
2. Calculate evaluation metrics (WER, CER, naturalness, latency) per sample
3. Compare performance across code-switching categories (CS Mostly ID vs EN vs AR)
4. Analyze correlation between code-switching complexity and STT error rate
5. Generate final evaluation report with metrics breakdown by category
    """)


if __name__ == "__main__":
    generate_analysis_report()
