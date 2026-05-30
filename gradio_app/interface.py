"""
Gradio Interface for /voice-chat Endpoint
==========================================

Main UI untuk multilingual speech-to-speech processing.
Communicates dengan FastAPI /voice-chat endpoint.
"""

import gradio as gr
import os
import tempfile
from datetime import datetime
from typing import Optional, Tuple
import sys
import numpy as np

# Add parent dir to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from .utils import APIClient, HistoryManager, AudioProcessor, format_result, format_latency_summary

# Initialize clients
api_client = APIClient()
history_manager = HistoryManager()
audio_processor = AudioProcessor()


def process_voice_input(
    audio_input: Optional[Tuple], 
    mode: str, 
    target_language: str = "en",
    progress=gr.Progress()
) -> Tuple[str, str, Optional[str], str, str]:
    """
    Process voice input melalui /voice-chat endpoint
    
    Args:
        audio_input: (audio_data, sample_rate) dari Gradio
        mode: "preserve_code_switching", "normalized_output", atau "translation"
        target_language: Target language untuk translation mode
        progress: Gradio progress bar
        
    Returns:
        (transcript_text, llm_response_text, output_audio_url, latency_summary, status_message)
    """
    
    if audio_input is None:
        return "", "", None, "", "❌ No audio input provided"
    
    try:
        progress(0, desc="Processing audio...")
        
        # Parse audio input from Gradio
        # Gradio Audio with type="numpy" returns (audio_array, sample_rate)
        audio_data = None
        sample_rate = None
        
        try:
            if isinstance(audio_input, (list, tuple)) and len(audio_input) == 2:
                audio_data, sample_rate = audio_input
            elif hasattr(audio_input, '__iter__'):
                # Try unpacking
                items = list(audio_input)
                if len(items) == 2:
                    audio_data, sample_rate = items
                else:
                    raise ValueError(f"Expected 2 items, got {len(items)}")
            else:
                raise ValueError(f"Invalid audio format: {type(audio_input)}")
            
            # Validate sample_rate
            if isinstance(sample_rate, (int, float)):
                sample_rate = int(sample_rate)
            elif hasattr(sample_rate, '__len__'):
                # If it's an array, something went wrong - swap
                audio_data, sample_rate = sample_rate, audio_data
                sample_rate = int(sample_rate) if isinstance(sample_rate, (int, float, np.number)) else 16000
            
            if not isinstance(sample_rate, int) or sample_rate <= 0:
                sample_rate = 16000  # Default fallback
                
        except Exception as e:
            return "", "", None, "", f"❌ Failed to parse audio format: {str(e)}"
        
        # Validate audio_data
        if audio_data is None or (hasattr(audio_data, '__len__') and len(audio_data) == 0):
            return "", "", None, "", "❌ No audio data received"
        
        # Save audio to temp file
        temp_audio_path = os.path.join(
            tempfile.gettempdir(), 
            f"gradio_input_{datetime.now().timestamp()}.wav"
        )
        
        progress(0.1, desc="Saving audio...")
        if not audio_processor.save_recorded_audio(audio_data, sample_rate, temp_audio_path):
            return "", "", None, "", "❌ Failed to save audio"
        
        # Check audio duration
        duration = audio_processor.get_audio_duration(temp_audio_path)
        if duration < 1:
            return "", "", None, "", "❌ Audio too short (min 1 second)"
        
        progress(0.2, desc="Checking server...")
        
        # Health check
        if not api_client.health_check():
            return "", "", None, "", "❌ Backend server offline (http://localhost:8000)"
        
        progress(0.3, desc="Sending to /voice-chat...")
        
        # Prepare parameters untuk /voice-chat endpoint
        request_params = {
            "mode": mode
        }
        if mode == "translation":
            request_params["target_language"] = target_language
        
        # Call /voice-chat endpoint
        api_result = api_client.process_audio(temp_audio_path, request_params)
        
        # Clean up
        try:
            os.remove(temp_audio_path)
        except:
            pass
        
        if "error" in api_result:
            error_detail = api_result.get("error", "Unknown error")
            return "", "", None, "", f"❌ API Error: {error_detail}"
        
        progress(0.9, desc="Formatting results...")
        
        # Format response untuk display
        transcript_text, response_text, output_audio = format_result(api_result)
        latency_summary = format_latency_summary(api_result)
        
        # Extract for history
        results_data = api_result.get("results", {})
        input_text = results_data.get("transcript", "")
        output_text = results_data.get("llm_response", "")
        latency_ms = api_result.get("latencies", {}).get("total_ms", 0)
        
        # Add to history
        metadata = {
            "audio_duration_sec": round(duration, 2),
            "language_detected": results_data.get("language_detected", "unknown"),
            "mode": mode
        }
        if mode == "translation":
            metadata["target_language"] = target_language
        
        history_manager.add_interaction(
            mode=mode,
            input_text=input_text,
            output_text=output_text,
            latency=latency_ms,
            metadata=metadata
        )
        
        progress(1.0, desc="Done!")
        
        # Status message
        lang_info = results_data.get("language_detected", "?")
        status = f"✅ Success | {latency_ms:.0f}ms | {duration:.1f}s audio | Lang: {lang_info}"
        
        return transcript_text, response_text, output_audio, latency_summary, status
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        return "", "", None, "", f"❌ Error: {str(e)}"


def load_system_info() -> str:
    """Get system info dari /info endpoint"""
    try:
        info = api_client.get_system_info()
        
        if "error" in info:
            return "⚠️ Backend not available. Start FastAPI server:\n\n```bash\npython -m app.main\n```"
        
        models_info = info.get("models", {})
        endpoints = info.get("endpoints", [])
        
        status_text = f"""
### ✅ System Status: Connected

**Supported Languages:**
- 🇮🇩 Indonesian (id)
- 🇬🇧 English (en)  
- 🇸🇦 Arabic (ar)

**Processing Modes:**
1. 🔀 Preserve Code-Switching - Keep original language mixing
2. 🔤 Normalized Output - Convert to single language
3. 🔄 Translation - Translate to target language (ID/EN/AR)

**Models:**
- STT: {models_info.get('stt', 'Whisper.cpp')}
- LLM: {models_info.get('llm', 'Google Gemini')}
- TTS: {models_info.get('tts', 'Coqui TTS + XTTS v2')}

**Available Endpoints:**
"""
        for ep in endpoints[:5]:
            status_text += f"\n- `{ep.get('method')} {ep.get('path')}` - {ep.get('description', '')}"
        
        return status_text
        
    except Exception as e:
        return f"⚠️ Error loading system info: {str(e)}"


def display_history(limit: int = 5) -> str:
    """Display processing history"""
    try:
        history = history_manager.get_history(limit=limit)
        
        if not history:
            return "📋 No history yet"
        
        output = "### 📋 Recent Processing History\n\n"
        
        for i, entry in enumerate(reversed(history), 1):
            ts = entry.get("timestamp", "").split("T")[1].split(".")[0] if "T" in entry.get("timestamp", "") else "?"
            mode = entry.get("mode", "?")
            latency = entry.get("latency_ms", 0)
            lang = entry.get("metadata", {}).get("language_detected", "?")
            
            output += f"**{i}. {ts}**\n"
            output += f"   - Mode: `{mode}` | Latency: {latency:.0f}ms | Language: {lang}\n"
            output += f"   - Input: {entry.get('input', '')[:60]}...\n\n"
        
        return output
        
    except Exception as e:
        return f"Error loading history: {e}"


def clear_user_history():
    """Clear all history"""
    try:
        history_manager.clear_history()
        return f"✅ All history cleared"
    except Exception as e:
        return f"❌ Error: {e}"


def create_interface() -> gr.Blocks:
    """Create Gradio UI dengan tabs"""
    
    with gr.Blocks(
        title="🎤 Multilingual Voice Chat - /voice-chat Endpoint",
        theme=gr.themes.Soft()
    ) as interface:
        
        gr.Markdown("""
# 🎤 Multilingual Speech-to-Speech System
**NLP Module 12 - Code-Switching Voice Processing**

Process multilingual audio through the complete `/voice-chat` pipeline:
**STT** → **Language Tagging** → **Text Processing** → **LLM** → **TTS**
        """)
        
        with gr.Tabs():
            
            # ==================== VOICE CHAT TAB ====================
            with gr.TabItem("🎙️ Voice Chat", id="voice_chat"):
                with gr.Row():
                    # LEFT: Input
                    with gr.Column(scale=2):
                        gr.Markdown("### 🎙️ Input")
                        
                        audio_input = gr.Audio(
                            label="Record or Upload Audio",
                            type="numpy",
                            sources=["microphone", "upload"],
                        )
                        
                        mode = gr.Radio(
                            choices=[
                                ("🔀 Preserve Code-Switching", "preserve_code_switching"),
                                ("🔤 Normalized Output", "normalized_output"),
                                ("🔄 Translation", "translation")
                            ],
                            label="⚙️ Mode",
                            value="preserve_code_switching"
                        )
                        
                        target_language = gr.Radio(
                            choices=[
                                ("🇮🇩 Indonesian", "id"),
                                ("🇬🇧 English", "en"),
                                ("🇸🇦 Arabic", "ar")
                            ],
                            label="🎯 Target Language",
                            value="en",
                            visible=False
                        )
                        
                        process_btn = gr.Button("🚀 Process", variant="primary")
                    
                    # RIGHT: Results
                    with gr.Column(scale=3):
                        gr.Markdown("### 📊 Results")
                        
                        transcript_output = gr.Textbox(
                            label="📝 Transcript",
                            lines=3,
                            interactive=False
                        )
                        
                        response_output = gr.Textbox(
                            label="💬 LLM Response",
                            lines=3,
                            interactive=False
                        )
                        
                        audio_output = gr.Audio(
                            label="🔊 Output (TTS)",
                            type="filepath"
                        )
                        
                        latency_output = gr.Markdown("⏱️ Performance")
                        
                        status_output = gr.Markdown("📊 Status")
                
                # Event handlers
                def toggle_target_lang(m):
                    """Toggle target language visibility based on mode"""
                    return gr.update(visible=(m == "translation"))
                
                process_btn.click(
                    fn=process_voice_input,
                    inputs=[audio_input, mode, target_language],
                    outputs=[transcript_output, response_output, audio_output, 
                            latency_output, status_output]
                )
                
                mode.change(
                    fn=toggle_target_lang,
                    inputs=mode,
                    outputs=target_language
                )
            
            # ==================== SYSTEM INFO TAB ====================
            with gr.TabItem("ℹ️ System", id="system_info"):
                gr.Markdown("### System Status & Endpoints")
                
                system_info = gr.Markdown()
                refresh_btn = gr.Button("🔄 Refresh")
                
                refresh_btn.click(fn=load_system_info, outputs=system_info)
                interface.load(fn=load_system_info, outputs=system_info)
                
                gr.Markdown("""
### 🚀 Quick Start

**Terminal 1 - Start Backend:**
```bash
cd voice-cs-system
python -m app.main
```

**Terminal 2 - Start Gradio:**
```bash
python -m gradio_app.run_server
```

Access Gradio at: `http://localhost:7860`

### 📋 API Spec

Endpoint: `POST /voice-chat`

**Parameters:**
- `audio_file` (file): WAV audio
- `mode` (string): preserve_code_switching | normalized_output | translation
- `user_id` (string): Student ID
- `target_language` (string, optional): id | en | ar (for translation mode)

**Response:**
```json
{
  "status": "success",
  "results": {
    "transcript": "...",
    "llm_response": "...",
    "language_detected": "id/en/ar",
    "output_audio_url": "/audio/output.wav"
  },
  "latencies": {
    "stt_ms": 1000,
    "llm_ms": 3000,
    "tts_ms": 2000,
    "total_ms": 6000
  }
}
```
                """)
            
            # ==================== HISTORY TAB ====================
            with gr.TabItem("📋 History", id="history"):
                gr.Markdown("### Processing History")
                
                with gr.Row():
                    limit = gr.Slider(1, 20, value=5, label="Show entries")
                
                history_output = gr.Markdown()
                refresh_hist = gr.Button("🔄 Refresh")
                
                def update_hist(lim):
                    return display_history(limit=lim)
                
                refresh_hist.click(
                    fn=update_hist,
                    inputs=[limit],
                    outputs=history_output
                )
                
                interface.load(
                    fn=update_hist,
                    inputs=[limit],
                    outputs=history_output
                )
                
                gr.Markdown("---")
                gr.Markdown("### Clear History")
                
                clear_btn = gr.Button("🗑️ Clear All", variant="stop")
                clear_result = gr.Textbox(interactive=False)
                
                clear_btn.click(
                    fn=clear_user_history,
                    outputs=clear_result
                )
    
    return interface


def launch(host: str = "0.0.0.0", port: int = 7860, share: bool = False):
    """Launch Gradio interface"""
    interface = create_interface()
    interface.queue(
        max_size=10,
        api_open=True
    ).launch(
        server_name=host,
        server_port=port,
        share=share,
        show_error=True,
        allowed_paths=["."],
    )


if __name__ == "__main__":
    launch()
