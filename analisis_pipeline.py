"""
Batch Corpus Analysis: Process all recorded audio samples through the pipeline
and generate comprehensive evaluation metrics.

This script runs the complete pipeline on all audio files in the corpus,
saves results per file, and generates aggregate evaluation statistics.
"""

import os
import json
import time
from typing import List, Dict, Any
from datetime import datetime
import csv

from app.utils import setup_logger, save_json_result, load_json_result
from app.pipeline import process_audio_end_to_end
import config

logger = setup_logger(__name__, level=config.LOG_LEVEL)


def load_audio_manifest() -> List[Dict[str, str]]:
    """
    Load manifest of audio files to process.
    
    Returns:
        List of audio file info dictionaries
    """
    manifest = []
    
    if not os.path.exists(config.CORPUS_AUDIO_DIR):
        logger.warning(f"Corpus audio directory not found: {config.CORPUS_AUDIO_DIR}")
        return manifest
    
    audio_files = [f for f in os.listdir(config.CORPUS_AUDIO_DIR) if f.endswith(".wav")]
    logger.info(f"Found {len(audio_files)} audio files to process")
    
    for audio_file in sorted(audio_files):
        manifest.append({
            "filename": audio_file,
            "audio_id": audio_file.replace(".wav", ""),
            "path": os.path.join(config.CORPUS_AUDIO_DIR, audio_file)
        })
    
    return manifest


def process_corpus(
    audio_manifest: List[Dict[str, str]],
    process_all_modes: bool = True
) -> Dict[str, Any]:
    """
    Process all audio files in corpus through the pipeline.
    
    Args:
        audio_manifest: List of audio files to process
        process_all_modes: If True, process each audio in both preserve and normalized modes
    
    Returns:
        Dictionary with processing results and statistics
    """
    
    results = {
        "corpus_processing": {
            "start_time": datetime.utcnow().isoformat(),
            "total_files": len(audio_manifest),
            "modes_processed": ["preserve"] if not process_all_modes else ["preserve", "normalized"],
            "files_processed": [],
            "files_failed": [],
            "statistics": {}
        }
    }
    
    start_time = time.time()
    
    for idx, audio_info in enumerate(audio_manifest):
        audio_path = audio_info["path"]
        audio_id = audio_info["audio_id"]
        
        logger.info(f"[{idx+1}/{len(audio_manifest)}] Processing {audio_id}...")
        
        try:
            # Process in preserve mode (always)
            logger.debug(f"  → Processing in 'preserve' mode")
            result_preserve = process_audio_end_to_end(
                audio_path=audio_path,
                mode="preserve",
                user_id=config.STUDENT_ID_PREFIX,
                save_log=True
            )
            
            # Process in normalized mode if requested
            result_normalized = None
            if process_all_modes:
                logger.debug(f"  → Processing in 'normalized' mode")
                result_normalized = process_audio_end_to_end(
                    audio_path=audio_path,
                    mode="normalized",
                    user_id=config.STUDENT_ID_PREFIX,
                    save_log=True
                )
            
            # Save combined result
            combined_result = {
                "audio_id": audio_id,
                "filename": audio_info["filename"],
                "processing_timestamp": datetime.utcnow().isoformat(),
                "results_preserve": result_preserve,
                "results_normalized": result_normalized
            }
            
            result_filename = f"{audio_id}_results.json"
            save_json_result(combined_result, result_filename, config.CORPUS_TRANSCRIPTS_DIR)
            
            results["corpus_processing"]["files_processed"].append({
                "audio_id": audio_id,
                "status": "success",
                "result_file": result_filename
            })
            
            logger.info(f"  ✓ Completed: {result_filename}")
            
        except Exception as e:
            logger.error(f"  ✗ Failed to process {audio_id}: {str(e)}")
            results["corpus_processing"]["files_failed"].append({
                "audio_id": audio_id,
                "error": str(e)
            })
    
    results["corpus_processing"]["end_time"] = datetime.utcnow().isoformat()
    results["corpus_processing"]["total_duration_sec"] = time.time() - start_time
    
    return results


def compute_evaluation_metrics(results_dir: str = None) -> Dict[str, Any]:
    """
    Load all result files and compute aggregate evaluation metrics.
    
    Args:
        results_dir: Directory containing result JSON files
    
    Returns:
        Dictionary with evaluation metrics
    """
    
    results_dir = results_dir or config.CORPUS_TRANSCRIPTS_DIR
    metrics = {
        "evaluation_timestamp": datetime.utcnow().isoformat(),
        "stt_metrics": {},
        "llm_metrics": {},
        "tts_metrics": {},
        "end_to_end_metrics": {}
    }
    
    if not os.path.exists(results_dir):
        logger.warning(f"Results directory not found: {results_dir}")
        return metrics
    
    result_files = [f for f in os.listdir(results_dir) if f.endswith("_results.json")]
    logger.info(f"Computing metrics from {len(result_files)} result files")
    
    stt_latencies = []
    llm_latencies = []
    tts_latencies = []
    total_latencies = []
    
    for result_file in result_files:
        try:
            result_path = os.path.join(results_dir, result_file)
            result = load_json_result(result_path)
            
            # Extract latencies
            if "results_preserve" in result and result["results_preserve"].get("status") == "success":
                metrics_per_stage = result["results_preserve"]["metrics"]["per_stage"]
                stt_latencies.append(metrics_per_stage.get("stt", 0))
                llm_latencies.append(metrics_per_stage.get("llm", 0))
                tts_latencies.append(metrics_per_stage.get("tts", 0))
                total_latencies.append(result["results_preserve"]["metrics"].get("total_latency_ms", 0))
        
        except Exception as e:
            logger.warning(f"Could not process result file {result_file}: {str(e)}")
    
    # Compute statistics
    def compute_stats(values):
        if not values:
            return {}
        return {
            "mean": sum(values) / len(values),
            "min": min(values),
            "max": max(values),
            "count": len(values)
        }
    
    metrics["stt_metrics"]["latency"] = compute_stats(stt_latencies)
    metrics["llm_metrics"]["latency"] = compute_stats(llm_latencies)
    metrics["tts_metrics"]["latency"] = compute_stats(tts_latencies)
    metrics["end_to_end_metrics"]["total_latency"] = compute_stats(total_latencies)
    
    return metrics


def generate_evaluation_report(
    corpus_processing_result: Dict[str, Any],
    evaluation_metrics: Dict[str, Any],
    output_filename: str = "evaluation_summary.json"
) -> str:
    """
    Generate final evaluation report.
    
    Args:
        corpus_processing_result: Result from process_corpus()
        evaluation_metrics: Result from compute_evaluation_metrics()
        output_filename: Output file name
    
    Returns:
        Path to saved report
    """
    
    report = {
        "corpus_processing": corpus_processing_result.get("corpus_processing", {}),
        "evaluation_metrics": evaluation_metrics
    }
    
    report_path = save_json_result(report, output_filename, config.LOGS_DIR)
    logger.info(f"Evaluation report saved: {report_path}")
    
    return report_path


def main():
    """Main execution: process corpus and generate evaluation."""
    
    logger.info("=" * 60)
    logger.info("CORPUS AUDIO ANALYSIS - Code-Switching Speech-to-Speech")
    logger.info("=" * 60)
    
    # Ensure directories exist
    config.ensure_directories_exist()
    
    # Load audio manifest
    manifest = load_audio_manifest()
    if not manifest:
        logger.warning("No audio files found in corpus. Please place .wav files in:")
        logger.warning(f"  {config.CORPUS_AUDIO_DIR}")
        return
    
    # Process corpus
    logger.info(f"Processing {len(manifest)} audio files...")
    corpus_result = process_corpus(manifest, process_all_modes=True)
    
    # Compute evaluation metrics
    logger.info("Computing evaluation metrics...")
    eval_metrics = compute_evaluation_metrics()
    
    # Generate report
    logger.info("Generating evaluation report...")
    report_path = generate_evaluation_report(corpus_result, eval_metrics)
    
    # Print summary
    logger.info("=" * 60)
    logger.info("CORPUS ANALYSIS COMPLETE")
    logger.info("=" * 60)
    logger.info(f"✓ Files processed: {corpus_result['corpus_processing']['files_processed'].__len__()}")
    logger.info(f"✗ Files failed: {corpus_result['corpus_processing']['files_failed'].__len__()}")
    logger.info(f"✓ Report saved: {report_path}")
    
    # Print metrics summary
    if eval_metrics["stt_metrics"].get("latency"):
        stt_mean = eval_metrics["stt_metrics"]["latency"]["mean"]
        logger.info(f"  Mean STT latency: {stt_mean:.2f}ms")
    if eval_metrics["llm_metrics"].get("latency"):
        llm_mean = eval_metrics["llm_metrics"]["latency"]["mean"]
        logger.info(f"  Mean LLM latency: {llm_mean:.2f}ms")
    if eval_metrics["tts_metrics"].get("latency"):
        tts_mean = eval_metrics["tts_metrics"]["latency"]["mean"]
        logger.info(f"  Mean TTS latency: {tts_mean:.2f}ms")
    if eval_metrics["end_to_end_metrics"].get("total_latency"):
        total_mean = eval_metrics["end_to_end_metrics"]["total_latency"]["mean"]
        logger.info(f"  Mean total latency: {total_mean:.2f}ms")


if __name__ == "__main__":
    main()
