#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Combined STT and Text Processing Evaluation
- Evaluates STT accuracy using whisper.cpp
- Evaluates text processing (language detection, code-switching)
- Generates statistics, visualizations, and reports
- Saves results to tests/ folder
"""

import json
import os
import sys
import re
from pathlib import Path
from collections import defaultdict
from datetime import datetime
import subprocess

# Force UTF-8 encoding for output
if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

# Add app to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'app'))

from app.text_processing import (
    detect_languages, tag_code_switching, analyze_text_complexity
)

# Import visualization
try:
    import matplotlib.pyplot as plt
    import matplotlib
    matplotlib.use('Agg')  # Use non-interactive backend
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False
    print("⚠️  matplotlib not available - skipping visualizations")

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False
    print("⚠️  numpy not available")

# ============================================================================
# CONFIGURATION
# ============================================================================

CORPUS_MANIFEST_PATH = Path('data/corpus/corpus_manifest.json')
TESTS_DIR = Path('tests')
RESULTS_DIR = TESTS_DIR / 'results'
CHARTS_DIR = TESTS_DIR / 'charts'

# STT Configuration
STT_CLI = 'models/whisper.cpp/build/bin/whisper-cli.exe'
STT_MODEL = 'models/whisper.cpp/models/ggml-large-v3-turbo.bin'
AUDIO_DIR = Path('data/corpus/audio')

# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def setup_directories():
    """Create necessary directories"""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"✓ Directories setup: {RESULTS_DIR}, {CHARTS_DIR}")

def load_corpus_manifest():
    """Load corpus manifest with reference texts and languages"""
    if not CORPUS_MANIFEST_PATH.exists():
        raise FileNotFoundError(f"Corpus manifest not found at {CORPUS_MANIFEST_PATH}")
    
    with open(CORPUS_MANIFEST_PATH, 'r', encoding='utf-8') as f:
        return json.load(f)

def preprocess_text(text):
    """Preprocessing: remove timestamps, lowercase, strip punctuation, normalize whitespace"""
    # Remove timestamps pattern [HH:MM:SS.mmm --> HH:MM:SS.mmm]
    text = re.sub(r'\[\d{2}:\d{2}:\d{2}\.\d{3} --> \d{2}:\d{2}:\d{2}\.\d{3}\]', '', text)
    # Lowercase
    text = text.lower()
    # Remove most punctuation but keep apostrophes
    text = re.sub(r"[^\w\s']", '', text)
    # Normalize whitespace
    text = ' '.join(text.split())
    return text

def calculate_wer(reference, hypothesis):
    """Calculate Word Error Rate using Levenshtein distance"""
    from difflib import SequenceMatcher
    
    ref_words = preprocess_text(reference).split()
    hyp_words = preprocess_text(hypothesis).split()
    
    # Levenshtein-like calculation
    matcher = SequenceMatcher(None, ref_words, hyp_words)
    matching_chars = sum(block.size for block in matcher.get_matching_blocks())
    distance = len(ref_words) - matching_chars
    
    if len(ref_words) == 0:
        return 0.0, 0, 0
    
    wer = distance / len(ref_words) if len(ref_words) > 0 else 0.0
    return min(wer, 1.0), distance, len(ref_words)

def calculate_cer(reference, hypothesis):
    """Calculate Character Error Rate"""
    from difflib import SequenceMatcher
    
    ref_text = preprocess_text(reference)
    hyp_text = preprocess_text(hypothesis)
    
    matcher = SequenceMatcher(None, ref_text, hyp_text)
    matching_chars = sum(block.size for block in matcher.get_matching_blocks())
    distance = len(ref_text) - matching_chars
    
    if len(ref_text) == 0:
        return 0.0, 0
    
    cer = distance / len(ref_text) if len(ref_text) > 0 else 0.0
    return min(cer, 1.0), distance

def run_stt_evaluation(corpus):
    """Evaluate STT using whisper.cpp CLI"""
    print("\n" + "="*90)
    print("STT EVALUATION - Testing Whisper.cpp")
    print("="*90)
    
    stt_results = {
        'timestamp': datetime.now().isoformat(),
        'total_samples': len(corpus),
        'model': 'whisper.cpp',
        'statistics': {
            'wer': {'values': [], 'average': 0, 'median': 0, 'min': 0, 'max': 0},
            'cer': {'values': [], 'average': 0, 'median': 0, 'min': 0, 'max': 0},
        },
        'samples': []
    }
    
    wer_values = []
    cer_values = []
    
    for idx, (sample_key, sample) in enumerate(corpus.items(), 1):
        sample_name = sample.get('audio_file', sample_key)
        audio_path = AUDIO_DIR / sample_name
        reference_text = sample.get('reference_transcript', '')
        
        print(f"\n[{idx}/{len(corpus)}] Processing: {sample_name}...", end=" ", flush=True)
        
        if not audio_path.exists():
            print(f"[SKIP] Audio not found")
            continue
        
        # Run whisper.cpp
        try:
            cmd = [
                STT_CLI,
                '-m', STT_MODEL,
                '-l', 'auto',
                '-of', 'txt',
                str(audio_path)
            ]
            
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
            
            if result.returncode != 0:
                stderr_msg = result.stderr[:100] if result.stderr else 'No stderr'
                stdout_msg = result.stdout[:100] if result.stdout else 'No stdout'
                print(f"[ERROR] Return code: {result.returncode}, stderr: {stderr_msg}, stdout: {stdout_msg}")
                continue
            
            # Extract text from whisper output
            hypothesis_text = result.stdout.strip()
            
            if not hypothesis_text:
                print(f"[SKIP] Empty hypothesis")
                continue
            
            # Calculate metrics
            wer, wer_dist, wer_total = calculate_wer(reference_text, hypothesis_text)
            cer, cer_dist = calculate_cer(reference_text, hypothesis_text)
            
            wer_values.append(wer)
            cer_values.append(cer)
            
            sample_result = {
                'sample': sample_name,
                'audio_path': str(audio_path),
                'reference_text': reference_text,
                'hypothesis_text': hypothesis_text,
                'wer': wer,
                'wer_distance': wer_dist,
                'wer_total_words': wer_total,
                'cer': cer,
                'cer_distance': cer_dist,
            }
            
            stt_results['samples'].append(sample_result)
            print(f"[OK] WER: {wer*100:.1f}%, CER: {cer*100:.1f}%")
            
        except subprocess.TimeoutExpired:
            print(f"[TIMEOUT]")
            continue
        except Exception as e:
            print(f"[ERROR] {type(e).__name__}: {str(e)[:100]}")
            continue
    
    # Calculate statistics
    if wer_values:
        wer_values_sorted = sorted(wer_values)
        stt_results['statistics']['wer'] = {
            'values': wer_values,
            'average': sum(wer_values) / len(wer_values),
            'median': wer_values_sorted[len(wer_values_sorted)//2],
            'min': min(wer_values),
            'max': max(wer_values),
        }
    
    if cer_values:
        cer_values_sorted = sorted(cer_values)
        stt_results['statistics']['cer'] = {
            'values': cer_values,
            'average': sum(cer_values) / len(cer_values),
            'median': cer_values_sorted[len(cer_values_sorted)//2],
            'min': min(cer_values),
            'max': max(cer_values),
        }
    
    return stt_results

def evaluate_text_processing(corpus, stt_results):
    """Evaluate text processing on STT output"""
    print("\n" + "="*90)
    print("TEXT PROCESSING EVALUATION - Language Detection & Code-Switching")
    print("="*90)
    
    text_proc_results = {
        'timestamp': datetime.now().isoformat(),
        'total_samples': len(stt_results['samples']),
        'statistics': {
            'language_detection_accuracy': {
                'values': [], 'average': 0, 'median': 0, 'min': 0, 'max': 0
            },
            'code_switching_accuracy': {
                'values': [], 'average': 0, 'median': 0, 'min': 0, 'max': 0
            },
            'multilingual_samples': 0,
            'monolingual_samples': 0,
        },
        'samples': []
    }
    
    lang_acc_values = []
    cs_acc_values = []
    multilingual_count = 0
    
    for idx, stt_sample in enumerate(stt_results['samples'], 1):
        sample_name = stt_sample['sample']
        hypothesis_text = stt_sample['hypothesis_text']
        
        # Find corresponding corpus entry for reference languages
        corpus_entry = corpus.get(sample_name.replace('.wav', ''), None)
        if not corpus_entry:
            continue
        
        # Extract languages from language_pair (e.g., "id-ar" -> ["id", "ar"])
        language_pair = corpus_entry.get('language_pair', '')
        reference_languages = language_pair.split('-') if language_pair else []
        
        print(f"\n[{idx}/{len(stt_results['samples'])}] {sample_name}...", end=" ", flush=True)
        
        try:
            # Detect languages (returns list of language codes directly)
            detected_langs = detect_languages(hypothesis_text)
            
            # Calculate language detection accuracy (Jaccard similarity)
            detected_set = set(detected_langs)
            reference_set = set(reference_languages)
            if detected_set or reference_set:
                lang_acc = len(detected_set & reference_set) / len(detected_set | reference_set)
            else:
                lang_acc = 1.0
            
            # Tag code-switching
            cs_tags = tag_code_switching(hypothesis_text)
            detected_transitions = sum(1 for i in range(len(cs_tags)-1) 
                                      if cs_tags[i]['language'] != cs_tags[i+1]['language'])
            
            # Estimate reference transitions (rough)
            reference_transitions = len(reference_languages) - 1
            if reference_transitions > 0:
                cs_acc = min(1.0, detected_transitions / max(1, reference_transitions))
            else:
                cs_acc = 1.0 if detected_transitions == 0 else 0.0
            
            is_multilingual = len(detected_langs) > 1
            if is_multilingual:
                multilingual_count += 1
            
            lang_acc_values.append(lang_acc)
            cs_acc_values.append(cs_acc)
            
            complexity = analyze_text_complexity(hypothesis_text)
            
            sample_result = {
                'sample': sample_name,
                'hypothesis_text': hypothesis_text,
                'detected_languages': detected_langs,
                'reference_languages': reference_languages,
                'language_detection_accuracy': lang_acc,
                'code_switching_accuracy': cs_acc,
                'code_switching_transitions': detected_transitions,
                'reference_transitions': reference_transitions,
                'is_multilingual': is_multilingual,
                'complexity': complexity,
            }
            
            text_proc_results['samples'].append(sample_result)
            print(f"[OK] Lang: {lang_acc*100:.1f}%, CS: {cs_acc*100:.1f}%")
            
        except Exception as e:
            print(f"[ERROR] {str(e)[:100]}")
            continue
    
    # Calculate statistics
    if lang_acc_values:
        lang_acc_sorted = sorted(lang_acc_values)
        text_proc_results['statistics']['language_detection_accuracy'] = {
            'values': lang_acc_values,
            'average': sum(lang_acc_values) / len(lang_acc_values),
            'median': lang_acc_sorted[len(lang_acc_sorted)//2],
            'min': min(lang_acc_values),
            'max': max(lang_acc_values),
        }
    
    if cs_acc_values:
        cs_acc_sorted = sorted(cs_acc_values)
        text_proc_results['statistics']['code_switching_accuracy'] = {
            'values': cs_acc_values,
            'average': sum(cs_acc_values) / len(cs_acc_values),
            'median': cs_acc_sorted[len(cs_acc_sorted)//2],
            'min': min(cs_acc_values),
            'max': max(cs_acc_values),
        }
    
    text_proc_results['statistics']['multilingual_samples'] = multilingual_count
    text_proc_results['statistics']['monolingual_samples'] = len(stt_results['samples']) - multilingual_count if len(stt_results['samples']) > 0 else 0
    
    return text_proc_results

def generate_visualizations(stt_results, text_proc_results):
    """Generate statistical charts and visualizations"""
    if not HAS_MATPLOTLIB:
        print("⚠️  Skipping visualizations (matplotlib not available)")
        return
    
    # Check if we have data to visualize
    if not stt_results['samples'] or not text_proc_results['samples']:
        print("⚠️  Skipping visualizations (no samples processed)")
        return
    
    print("\n" + "="*90)
    print("GENERATING VISUALIZATIONS")
    print("="*90)
    
    # Figure 1: STT Metrics (WER & CER Distribution)
    try:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        fig.suptitle('STT Evaluation Metrics', fontsize=14, fontweight='bold')
        
        # WER Distribution
        wer_values = stt_results['statistics']['wer']['values']
        axes[0].bar(range(len(wer_values)), [v*100 for v in wer_values], color='steelblue', alpha=0.7)
        axes[0].axhline(stt_results['statistics']['wer']['average']*100, 
                       color='red', linestyle='--', linewidth=2, label='Average')
        axes[0].set_xlabel('Sample Index')
        axes[0].set_ylabel('WER (%)')
        axes[0].set_title('Word Error Rate Distribution')
        axes[0].legend()
        axes[0].grid(axis='y', alpha=0.3)
        
        # CER Distribution
        cer_values = stt_results['statistics']['cer']['values']
        axes[1].bar(range(len(cer_values)), [v*100 for v in cer_values], color='coral', alpha=0.7)
        axes[1].axhline(stt_results['statistics']['cer']['average']*100,
                       color='red', linestyle='--', linewidth=2, label='Average')
        axes[1].set_xlabel('Sample Index')
        axes[1].set_ylabel('CER (%)')
        axes[1].set_title('Character Error Rate Distribution')
        axes[1].legend()
        axes[1].grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        chart_path = CHARTS_DIR / 'stt_metrics.png'
        plt.savefig(chart_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"✓ Saved: {chart_path}")
    except Exception as e:
        print(f"✗ Error generating STT charts: {e}")
    
    # Figure 2: Text Processing Accuracy
    try:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        fig.suptitle('Text Processing Accuracy Metrics', fontsize=14, fontweight='bold')
        
        # Language Detection Accuracy
        lang_acc = text_proc_results['statistics']['language_detection_accuracy']['values']
        axes[0].bar(range(len(lang_acc)), [v*100 for v in lang_acc], color='mediumseagreen', alpha=0.7)
        axes[0].axhline(text_proc_results['statistics']['language_detection_accuracy']['average']*100,
                       color='red', linestyle='--', linewidth=2, label='Average')
        axes[0].set_xlabel('Sample Index')
        axes[0].set_ylabel('Accuracy (%)')
        axes[0].set_title('Language Detection Accuracy')
        axes[0].set_ylim([0, 110])
        axes[0].legend()
        axes[0].grid(axis='y', alpha=0.3)
        
        # Code-Switching Accuracy
        cs_acc = text_proc_results['statistics']['code_switching_accuracy']['values']
        axes[1].bar(range(len(cs_acc)), [v*100 for v in cs_acc], color='mediumpurple', alpha=0.7)
        axes[1].axhline(text_proc_results['statistics']['code_switching_accuracy']['average']*100,
                       color='red', linestyle='--', linewidth=2, label='Average')
        axes[1].set_xlabel('Sample Index')
        axes[1].set_ylabel('Accuracy (%)')
        axes[1].set_title('Code-Switching Detection Accuracy')
        axes[1].set_ylim([0, 110])
        axes[1].legend()
        axes[1].grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        chart_path = CHARTS_DIR / 'text_processing_accuracy.png'
        plt.savefig(chart_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"✓ Saved: {chart_path}")
    except Exception as e:
        print(f"✗ Error generating text processing charts: {e}")
    
    # Figure 3: Statistics Summary (Box plot)
    try:
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        fig.suptitle('Evaluation Statistics Summary', fontsize=14, fontweight='bold')
        
        # WER Box plot
        wer_vals = stt_results['statistics']['wer']['values']
        axes[0, 0].boxplot(wer_vals, vert=True)
        axes[0, 0].set_ylabel('WER')
        axes[0, 0].set_title(f"WER Stats\nMean: {np.mean(wer_vals)*100:.1f}%, Median: {np.median(wer_vals)*100:.1f}%")
        axes[0, 0].grid(axis='y', alpha=0.3)
        
        # CER Box plot
        cer_vals = stt_results['statistics']['cer']['values']
        axes[0, 1].boxplot(cer_vals, vert=True)
        axes[0, 1].set_ylabel('CER')
        axes[0, 1].set_title(f"CER Stats\nMean: {np.mean(cer_vals)*100:.1f}%, Median: {np.median(cer_vals)*100:.1f}%")
        axes[0, 1].grid(axis='y', alpha=0.3)
        
        # Language Detection Box plot
        lang_vals = text_proc_results['statistics']['language_detection_accuracy']['values']
        axes[1, 0].boxplot(lang_vals, vert=True)
        axes[1, 0].set_ylabel('Accuracy')
        axes[1, 0].set_title(f"Language Detection\nMean: {np.mean(lang_vals)*100:.1f}%, Median: {np.median(lang_vals)*100:.1f}%")
        axes[1, 0].set_ylim([0, 1.1])
        axes[1, 0].grid(axis='y', alpha=0.3)
        
        # Code-Switching Box plot
        cs_vals = text_proc_results['statistics']['code_switching_accuracy']['values']
        axes[1, 1].boxplot(cs_vals, vert=True)
        axes[1, 1].set_ylabel('Accuracy')
        axes[1, 1].set_title(f"Code-Switching Detection\nMean: {np.mean(cs_vals)*100:.1f}%, Median: {np.median(cs_vals)*100:.1f}%")
        axes[1, 1].set_ylim([0, 1.1])
        axes[1, 1].grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        chart_path = CHARTS_DIR / 'statistics_summary.png'
        plt.savefig(chart_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"✓ Saved: {chart_path}")
    except Exception as e:
        print(f"✗ Error generating summary charts: {e}")

def generate_statistical_report(stt_results, text_proc_results):
    """Generate statistical summary report"""
    print("\n" + "="*90)
    print("STATISTICAL SUMMARY REPORT")
    print("="*90)
    
    # Check if we have data
    if not stt_results['samples']:
        print("\n⚠️  WARNING: No STT samples processed. Skipping detailed report.")
        return
    
    report = []
    report.append("\n" + "="*90)
    report.append("STT EVALUATION STATISTICS")
    report.append("="*90)
    
    wer_stats = stt_results['statistics']['wer']
    cer_stats = stt_results['statistics']['cer']
    
    report.append(f"\nWord Error Rate (WER):")
    report.append(f"  Average:  {wer_stats['average']*100:.2f}%")
    report.append(f"  Median:   {wer_stats['median']*100:.2f}%")
    report.append(f"  Min:      {wer_stats['min']*100:.2f}%")
    report.append(f"  Max:      {wer_stats['max']*100:.2f}%")
    
    report.append(f"\nCharacter Error Rate (CER):")
    report.append(f"  Average:  {cer_stats['average']*100:.2f}%")
    report.append(f"  Median:   {cer_stats['median']*100:.2f}%")
    report.append(f"  Min:      {cer_stats['min']*100:.2f}%")
    report.append(f"  Max:      {cer_stats['max']*100:.2f}%")
    
    report.append(f"\nTotal Samples Evaluated: {len(stt_results['samples'])}")
    
    report.append("\n" + "="*90)
    report.append("TEXT PROCESSING EVALUATION STATISTICS")
    report.append("="*90)
    
    lang_stats = text_proc_results['statistics']['language_detection_accuracy']
    cs_stats = text_proc_results['statistics']['code_switching_accuracy']
    
    report.append(f"\nLanguage Detection Accuracy:")
    report.append(f"  Average:  {lang_stats['average']*100:.2f}%")
    report.append(f"  Median:   {lang_stats['median']*100:.2f}%")
    report.append(f"  Min:      {lang_stats['min']*100:.2f}%")
    report.append(f"  Max:      {lang_stats['max']*100:.2f}%")
    
    report.append(f"\nCode-Switching Detection Accuracy:")
    report.append(f"  Average:  {cs_stats['average']*100:.2f}%")
    report.append(f"  Median:   {cs_stats['median']*100:.2f}%")
    report.append(f"  Min:      {cs_stats['min']*100:.2f}%")
    report.append(f"  Max:      {cs_stats['max']*100:.2f}%")
    
    multilingual_count = text_proc_results['statistics']['multilingual_samples']
    monolingual_count = text_proc_results['statistics']['monolingual_samples']
    total_samples = len(text_proc_results['samples']) if text_proc_results['samples'] else 0
    
    if total_samples > 0:
        multilingual_pct = (multilingual_count / total_samples) * 100
        report.append(f"\nMultilingual Samples: {multilingual_count}/{total_samples} ({multilingual_pct:.1f}%)")
        report.append(f"Monolingual Samples: {monolingual_count}/{total_samples}")
    else:
        report.append(f"\nMultilingual Samples: {multilingual_count}/{total_samples}")
        report.append(f"Monolingual Samples: {monolingual_count}/{total_samples}")
    
    report.append("\n" + "="*90)
    report.append("SAMPLE-BY-SAMPLE COMPARISON TABLE")
    report.append("="*90)
    
    report.append(f"\n{'Sample':<25} {'WER':<8} {'CER':<8} {'LangAcc':<10} {'CSAcc':<10} {'Multilingual':<12}")
    report.append("-" * 90)
    
    for stt_sample, text_sample in zip(stt_results['samples'], text_proc_results['samples']):
        sample_name = stt_sample['sample'][:20]
        wer = stt_sample['wer']
        cer = stt_sample['cer']
        lang_acc = text_sample['language_detection_accuracy']
        cs_acc = text_sample['code_switching_accuracy']
        multilingual = "Yes" if text_sample['is_multilingual'] else "No"
        
        report.append(f"{sample_name:<25} {wer*100:>6.1f}% {cer*100:>6.1f}% {lang_acc*100:>8.1f}% {cs_acc*100:>8.1f}% {multilingual:<12}")
    
    report_text = "\n".join(report)
    print(report_text)
    
    # Save report
    report_path = RESULTS_DIR / 'statistical_report.txt'
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report_text)
    print(f"\n✓ Report saved to: {report_path}")
    
    return report_text

# ============================================================================
# MAIN
# ============================================================================

def main():
    """Main execution"""
    print("\n" + "="*90)
    print("COMBINED STT AND TEXT PROCESSING EVALUATION")
    print("="*90)
    
    try:
        # Setup
        setup_directories()
        corpus = load_corpus_manifest()
        
        # Run evaluations
        stt_results = run_stt_evaluation(corpus)
        text_proc_results = evaluate_text_processing(corpus, stt_results)
        
        # Save results
        stt_path = RESULTS_DIR / 'stt_evaluation_results.json'
        with open(stt_path, 'w', encoding='utf-8') as f:
            json.dump(stt_results, f, indent=2, ensure_ascii=False)
        print(f"\n✓ STT results saved to: {stt_path}")
        
        text_proc_path = RESULTS_DIR / 'text_processing_evaluation_results.json'
        with open(text_proc_path, 'w', encoding='utf-8') as f:
            json.dump(text_proc_results, f, indent=2, ensure_ascii=False)
        print(f"✓ Text processing results saved to: {text_proc_path}")
        
        # Generate visualizations
        if HAS_MATPLOTLIB and HAS_NUMPY:
            generate_visualizations(stt_results, text_proc_results)
        
        # Generate statistical report
        generate_statistical_report(stt_results, text_proc_results)
        
        print("\n" + "="*90)
        print("✅ EVALUATION COMPLETE")
        print("="*90)
        print(f"\n📁 Results saved to: {RESULTS_DIR}/")
        if HAS_MATPLOTLIB:
            print(f"📊 Charts saved to:  {CHARTS_DIR}/")
        
    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == '__main__':
    main()
