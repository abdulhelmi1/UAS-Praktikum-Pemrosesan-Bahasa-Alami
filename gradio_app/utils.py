"""
Gradio Frontend Utilities
- API communication
- Audio processing
- Result formatting
- History management
"""

import os
import json
import requests
import tempfile
from datetime import datetime
from typing import Dict, List, Tuple, Optional
import soundfile as sf
import numpy as np

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")
HISTORY_FILE = "gradio_app/history.json"
MAX_HISTORY = 100  # Keep last 100 interactions


class APIClient:
    """Client untuk berkomunikasi dengan FastAPI backend"""
    
    def __init__(self, base_url: str = API_BASE_URL):
        self.base_url = base_url
        self.session = requests.Session()
        self.session.timeout = 300  # 5 minutes timeout
    
    def health_check(self) -> bool:
        """Check if API server is running"""
        try:
            response = self.session.get(f"{self.base_url}/health")
            return response.status_code == 200
        except Exception as e:
            print(f"Health check failed: {e}")
            return False
    
    def get_system_info(self) -> Dict:
        """Get system capabilities and info"""
        try:
            response = self.session.get(f"{self.base_url}/info")
            return response.json()
        except Exception as e:
            return {"error": str(e), "status": "offline"}
    
    def process_audio(self, audio_path: str, request_params: Dict) -> Dict:
        """
        Process audio file through complete pipeline
        
        Args:
            audio_path: Path to audio file
            request_params: Dict with 'mode', and optional 'target_language'
                - mode: "preserve_code_switching", "normalized_output", or "translation"
                - target_language: (optional) Target language for translation mode
        
        Returns:
            Dict with transcript, response, and output_audio_url
        """
        print(f"\n🎙️ Processing audio: {audio_path}")
        print(f"📋 Params: {request_params}")
        
        try:
            with open(audio_path, 'rb') as f:
                files = {'audio_file': f}
                data = request_params
                
                print(f"📤 Sending to {self.base_url}/voice-chat...")
                response = self.session.post(
                    f"{self.base_url}/voice-chat",
                    files=files,
                    data=data,
                    timeout=300
                )
            
            print(f"📥 Response status: {response.status_code}")
            
            if response.status_code == 200:
                result = response.json()
                print("✓ JSON parsed successfully")
                return result
            else:
                try:
                    error_data = response.json()
                    error_detail = error_data.get('detail', response.text)
                except:
                    error_detail = response.text
                
                print(f"❌ API Error: {error_detail}")
                return {
                    "error": f"API Error {response.status_code}: {error_detail}",
                    "status": "failed"
                }
        except Exception as e:
            print(f"❌ Exception: {type(e).__name__}: {e}")
            import traceback
            traceback.print_exc()
            return {"error": str(e), "status": "failed"}
    
    def _download_audio(self, url: str) -> Optional[Tuple[np.ndarray, int]]:
        """Download audio from server with robust error handling"""
        try:
            # Validate URL
            if not url or not isinstance(url, str):
                print(f"❌ Invalid URL: {url}")
                return None
            
            # Ensure full URL
            if url.startswith("/"):
                url = f"{self.base_url}{url}"
            
            print(f"⬇️ Downloading audio from: {url}")
            
            # Make request with proper error handling
            response = self.session.get(url, timeout=30, allow_redirects=True)
            
            if response.status_code != 200:
                print(f"❌ HTTP {response.status_code}: {response.reason}")
                return None
            
            # Check content-length
            content_length = len(response.content)
            print(f"📊 Content size: {content_length} bytes")
            
            if content_length == 0:
                print("❌ Downloaded audio is empty (0 bytes)")
                return None
            
            if content_length < 1000:
                print(f"⚠️  Audio file very small ({content_length} bytes), may be invalid")
            
            # Save to temp with unique name
            temp_dir = tempfile.gettempdir()
            temp_path = os.path.join(temp_dir, f"gradio_audio_{datetime.now().timestamp()}.wav")
            
            print(f"💾 Saving to: {temp_path}")
            
            with open(temp_path, 'wb') as f:
                bytes_written = f.write(response.content)
            
            print(f"✓ Wrote {bytes_written} bytes")
            
            # Verify file was written
            if not os.path.exists(temp_path):
                print(f"❌ Temp file not created: {temp_path}")
                return None
            
            file_size = os.path.getsize(temp_path)
            if file_size == 0:
                print(f"❌ Temp file is empty: {temp_path}")
                os.remove(temp_path)
                return None
            
            print(f"📂 Temp file size: {file_size} bytes")
            
            # Load audio
            try:
                print("🔊 Loading audio with soundfile...")
                data, sr = sf.read(temp_path)
                print(f"✓ Audio loaded: {len(data)} samples @ {sr}Hz")
            except Exception as e:
                print(f"❌ Soundfile error: {type(e).__name__}: {e}")
                os.remove(temp_path)
                return None
            
            # Validate audio data
            if data is None:
                print("❌ Audio data is None")
                os.remove(temp_path)
                return None
            
            if len(data) == 0:
                print("❌ Audio data is empty")
                os.remove(temp_path)
                return None
            
            # Validate sample rate
            if not isinstance(sr, (int, float, np.number)) or sr <= 0:
                print(f"❌ Invalid sample rate: {sr}")
                os.remove(temp_path)
                return None
            
            sr = int(sr)
            print(f"✅ Audio ready: {len(data)} samples @ {sr}Hz")
            
            # Cleanup
            try:
                os.remove(temp_path)
            except:
                pass
            
            return (data, sr)
            
        except Exception as e:
            print(f"❌ Audio download error: {type(e).__name__}: {e}")
            import traceback
            traceback.print_exc()
        
        return None


class HistoryManager:
    """Manage interaction history"""
    
    def __init__(self, history_file: str = HISTORY_FILE):
        self.history_file = history_file
        self.history = self._load_history()
    
    def _load_history(self) -> List[Dict]:
        """Load history from file"""
        if os.path.exists(self.history_file):
            try:
                with open(self.history_file, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except:
                return []
        return []
    
    def _save_history(self):
        """Save history to file"""
        os.makedirs(os.path.dirname(self.history_file), exist_ok=True)
        # Keep only last MAX_HISTORY items
        history_to_save = self.history[-MAX_HISTORY:]
        with open(self.history_file, 'w', encoding='utf-8') as f:
            json.dump(history_to_save, f, indent=2, ensure_ascii=False)
    
    def add_interaction(self, mode: str, input_text: str, 
                       output_text: str, latency: float, metadata: Dict = None):
        """Add interaction to history"""
        entry = {
            "timestamp": datetime.now().isoformat(),
            "mode": mode,
            "input": input_text,
            "output": output_text,
            "latency_ms": latency,
            "metadata": metadata or {}
        }
        self.history.append(entry)
        self._save_history()
    
    def get_history(self, limit: int = 10) -> List[Dict]:
        """Get recent history"""
        return self.history[-limit:]
    
    def clear_history(self):
        """Clear all history"""
        self.history = []
        self._save_history()


class AudioProcessor:
    """Audio processing utilities for Gradio"""
    
    @staticmethod
    def save_recorded_audio(audio_data, sample_rate: int, output_path: str) -> bool:
        """
        Save recorded audio from Gradio microphone
        Handles both numpy arrays and other audio formats
        """
        try:
            if audio_data is None:
                print("Error: audio_data is None")
                return False
            
            # Ensure audio_data is a numpy array
            if not isinstance(audio_data, np.ndarray):
                audio_data = np.asarray(audio_data, dtype=np.float32)
            
            # Ensure valid sample rate
            if not isinstance(sample_rate, (int, float)) or sample_rate <= 0:
                print(f"Error: Invalid sample rate: {sample_rate}")
                return False
            
            sample_rate = int(sample_rate)
            
            # Handle different data types - convert to float32 if needed
            if audio_data.dtype != np.float32:
                audio_data = audio_data.astype(np.float32)
            
            # Normalize audio if values are outside typical range
            if len(audio_data) > 0:
                max_val = np.abs(audio_data).max()
                if max_val > 32768:  # likely int16 range
                    audio_data = audio_data / 32768.0
                elif max_val > 2.0 and max_val < 32768:  # possibly int24 or int32
                    audio_data = audio_data / max_val
            
            os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
            sf.write(output_path, audio_data, sample_rate)
            return True
        except Exception as e:
            print(f"Error saving audio: {type(e).__name__}: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    @staticmethod
    def get_audio_duration(audio_path: str) -> float:
        """Get duration of audio file in seconds"""
        try:
            data, sr = sf.read(audio_path)
            return len(data) / sr
        except:
            return 0.0


def format_result(result: Dict) -> Tuple[str, str, Optional[str]]:
    """
    Format API result for display in Gradio with audio download
    
    Expected response from /voice-chat endpoint:
    {
        "status": "success",
        "results": {
            "transcript": "...",
            "normalized_transcript": "...",
            "language_detected": "...",
            "language_tags": [...],
            "llm_response": "...",
            "output_audio_url": "/audio/filename.wav"  ← URL path only!
        },
        "latencies": {...}
    }
    
    Returns: (transcript_text, llm_response_text, output_audio_url_or_tuple)
    """
    print("=" * 60)
    print("[format_result] Processing API response...")
    
    if "error" in result:
        error_msg = result["error"]
        print(f"❌ API Error: {error_msg}")
        return f"❌ Error: {error_msg}", "", None
    
    if result.get("status") != "success":
        detail = result.get('detail', result.get('message', 'Unknown error'))
        print(f"❌ Status error: {detail}")
        return f"❌ Error: {detail}", "", None
    
    print("✓ Response status: success")
    
    # Extract results from nested structure
    results_data = result.get("results", {})
    
    print(f"📋 Results keys: {list(results_data.keys())}")
    print(f"📝 Transcript: {results_data.get('transcript', 'N/A')[:50]}...")
    print(f"🌍 Language: {results_data.get('language_detected', 'N/A')}")
    
    # Format transcript
    transcript_text = f"""
**📝 Input Transcript:**
- Text: {results_data.get('transcript', 'N/A')}
- Language: {results_data.get('language_detected', 'N/A')}
    """
    
    # Format normalized transcript if different
    normalized = results_data.get("normalized_transcript", "")
    if normalized and normalized != results_data.get('transcript', ''):
        transcript_text += f"\n- Normalized: {normalized}"
    
    # Format LLM response
    llm_response_text = results_data.get('llm_response', '')
    if not llm_response_text or llm_response_text.strip() == '':
        response_text = f"⚠️ No LLM response"
    else:
        response_text = f"""
**💬 LLM Response:**
{llm_response_text}
        """
    
    # Get output audio URL
    output_audio = None
    audio_url = results_data.get('output_audio_url')
    
    if audio_url:
        print(f"✓ Audio URL: {audio_url}")
        # Ensure full URL if relative path
        if audio_url.startswith("/"):
            full_url = f"http://localhost:8000{audio_url}"
            print(f"✓ Full URL: {full_url}")
            output_audio = full_url
        else:
            output_audio = audio_url
    else:
        print("⚠️  No audio output available")
    
    print("=" * 60)
    
    return transcript_text.strip(), response_text.strip(), output_audio


def format_latency_summary(result: Dict) -> str:
    """
    Format latency information for display
    
    Expected structure:
    {
        "latencies": {
            "stt_ms": 1000,
            "text_processing_ms": 200,
            "llm_ms": 3000,
            "tts_ms": 2000,
            "total_ms": 6200
        }
    }
    """
    if "error" in result or result.get("status") != "success":
        return "❌ No latency data (error occurred)"
    
    latencies = result.get("latencies", {})
    
    summary = f"""
**⏱️ Performance Metrics:**
- STT: {latencies.get('stt_ms', 0):.0f}ms
- Text Processing: {latencies.get('text_processing_ms', 0):.0f}ms  
- LLM: {latencies.get('llm_ms', 0):.0f}ms
- TTS: {latencies.get('tts_ms', 0):.0f}ms
- **Total: {latencies.get('total_ms', 0):.0f}ms**
    """
    
    return summary.strip()
