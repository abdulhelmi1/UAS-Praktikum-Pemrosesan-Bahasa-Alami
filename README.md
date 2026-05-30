# Code-Switching Speech-to-Speech System

Sistem multilingual speech-to-speech end-to-end yang memproses ujaran code-switching Bahasa Indonesia, Inggris, dan Arab melalui pipeline STT → Normalisasi/Tagging → LLM → TTS, menghasilkan respons suara dari sistem.

## 📋 Deskripsi Proyek

**Tujuan Utama:**
- Membangun aplikasi berbasis web untuk interaksi dua arah melalui suara
- Mengintegrasikan STT, LLM, dan TTS dalam satu pipeline percakapan utuh
- Menyusun korpus speech code-switching ID–EN–AR sebagai dataset utama
- Mengevaluasi akurasi transkripsi, kualitas response, naturalness suara, latency, dan intelligibility

**Fitur Sistem:**
- ✅ STT: OpenAI Whisper (whisper.cpp) untuk transkripsi multilingual
- ✅ Text Processing: Normalisasi, deteksi bahasa, penandaan code-switching
- ✅ LLM: Google Gemini API untuk respons kontekstual
- ✅ TTS: Coqui TTS untuk sintesis suara
- ✅ Mode Operasi: **3 mode** (Preserve, Normalized, Translation)
- ✅ Frontend: Gradio UI + FastAPI backend dengan mode selection
- ✅ Evaluasi: WER/CER, latency, intelligibility metrics untuk ketiga mode

## 📁 Struktur Proyek

```
voice-cs-system/
├── app/
│   ├── main.py                    # FastAPI entry point (/voice-chat endpoint)
│   ├── stt.py                     # Whisper.cpp integration (Phase 2)
│   ├── llm.py                     # Gemini API integration (Phase 2)
│   ├── tts.py                     # Coqui TTS wrapper (Phase 2)
│   ├── text_processing.py         # Language detection, normalization (Phase 2)
│   ├── pipeline.py                # Orchestrates STT→LLM→TTS flow (Phase 2)
│   ├── utils.py                   # Audio I/O, logging helpers
│   ├── __init__.py
│   ├── coqui_tts/                 # Local TTS model storage
│   │   ├── config.json            # Model config
│   │   ├── checkpoint_*.pth       # Model weights
│   │   └── speakers.pth           # Speaker info
│   └── temp_audio/                # Temporary audio storage (auto-cleaned)
│
├── gradio_app/
│   └── interface.py               # Gradio UI (Phase 4)
│
├── data/
│   ├── corpus/
│   │   ├── audio/                 # Recorded audio samples (≥10 per student)
│   │   └── transcripts/           # STT + LLM results (JSON per file)
│   └── logs/                      # Pipeline execution logs & evaluation metrics
│
├── models/
│   ├── whisper.cpp/               # Whisper.cpp repo (to be cloned)
│   │   ├── build/                 # Compiled binary
│   │   ├── models/                # Downloaded GGML models
│   │   └── main.exe/.../main      # Executable
│   └── coqui_models/              # Large model files
│
├── notebooks/
│   └── pipeline_analysis.ipynb    # Corpus-level analysis (Phase 5)
│
├── config.py                      # Centralized configuration (all paths, models, API keys)
├── requirements.txt               # Python dependencies
├── .env                           # API keys & secrets (DO NOT COMMIT)
├── .env.example                   # Template for .env
├── .gitignore                     # Exclude models, audio, .env
├── analisis_pipeline.py           # Batch process corpus audio (Phase 5)
├── README.md                      # This file
└── final_report.md                # Experiment findings & evaluation (Phase 6)
```

## 🚀 Setup & Installation

### Prasyarat
- **Python**: 3.9 atau lebih tinggi (verifikasi: `python --version`)
- **Git**: Untuk clone whisper.cpp
- **Windows/Linux/macOS**: Semua platform didukung

### Step 1: Virtual Environment & Dependencies

```bash
# Clone repository atau navigasi ke project directory
cd voice-cs-system

# Buat virtual environment
python -m venv env

# Aktivasi virtual environment
# Windows:
env\Scripts\activate
# Linux/macOS:
source env/bin/activate

# Install dependencies
pip install -r requirements.txt
pip install -U google-genai

# Upgrade pip (opsional tapi disarankan)
python -m pip install --upgrade pip
```

### Step 2: Konfigurasi Environment Variables

```bash
# Copy template ke file actual
cp .env.example .env

# Edit .env dengan editor kesayangan
# PENTING: Isi GEMINI_API_KEY dari https://aistudio.google.com/apikey
```

**Konten .env:**
```
GEMINI_API_KEY=your_api_key_here
GEMINI_MODEL=models/gemini-4-26b-a4b-it
WHISPER_MODEL=large-v3-turbo
FASTAPI_PORT=8000
GRADIO_PORT=7860
LOG_LEVEL=INFO
```

### Step 3: Setup Whisper.cpp

```bash
# Navigate to models directory
cd models

# Clone whisper.cpp repository
git clone https://github.com/ggml-org/whisper.cpp.git
cd whisper.cpp

# Build using CMake
cmake -B build
cmake --build build --config Release

# Download model (pilih satu sesuai spesifikasi sistem)
# Option 1: Best quality (requires ~3GB RAM + GPU recommended)
bash models/download-ggml-model.sh large-v3-turbo

# Option 2: Lighter model if system specs limited
# bash models/download-ggml-model.sh base
# bash models/download-ggml-model.sh small

# Verify build succeeded
ls build/bin/main.exe  # Windows
# atau: ls build/bin/main  # Linux/macOS
```

### Step 4: Coqui TTS Configuration

```bash
# Model akan didownload automatically saat pertama kali dipakai
# Namun, jika ingin pre-download:

python -c "
from TTS.api import TTS
import config
# Ini akan download model ke cache directory
model = TTS(model_name='tts_models/id_ID/glow-tts/glow-tts-indonesian', 
            gpu=True)  # Set gpu=False jika tidak punya GPU
"

# Optional: Simpan model weights ke app/coqui_tts/ untuk portability
# (Referensi: https://github.com/coqui-ai/TTS)
```

### Step 5: Verifikasi Setup

```bash
# Test config
python config.py

# Expected output:
# ✓ All configuration paths validated.
# Project root: d:\...\voice-cs-system
# API key loaded: Yes

# Test Gemini API connectivity (opsional tapi disarankan)
python -c "
import google.genai as genai
import config
genai.configure(api_key=config.GEMINI_API_KEY)
print('✓ Gemini API configured successfully')
"
```

## ▶️ Menjalankan Sistem

### Option 1: FastAPI Backend Only
```bash
# Terminal 1: Start FastAPI server
cd voice-cs-system
env\Scripts\activate  # Jika belum activated
python -m uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

# Server akan run di http://localhost:8000
# API docs: http://localhost:8000/docs
```

### Option 2: Dengan Gradio UI (Recommended)

```bash
# Terminal 1: Start FastAPI backend
env\Scripts\activate  # Jika belum activated
python -m uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

# Terminal 2 (New terminal): Start Gradio interface
env\Scripts\activate
python -m gradio_app.run_server --host 127.0.0.1 --port 7860

# Atau gunakan launch script:
# Windows: launch_gradio.bat
# Linux/macOS: bash launch_gradio.sh

# UI akan accessible di http://localhost:7860
```

**Gradio UI Features:**
- 🎙️ **Voice Chat Tab**: Record/upload audio, select processing mode, view results
- ℹ️ **System Info Tab**: Check backend status and system capabilities
- 📋 **History Tab**: View processing history, filter by user, manage history
- 📚 **Documentation Tab**: Complete usage guide and API reference
- **Multi-language support**: Indonesian, English, Arabic
- **Real-time processing**: See progress and latency metrics
- **Processing modes**: 
  - Preserve code-switching: Keep original language mixing
  - Normalized output: Single language normalization
- **Result display**: Transcript, LLM response, output audio, latency breakdown

### Option 3: Batch Corpus Processing
```bash
# Process semua audio di corpus
python analisis_pipeline.py

# Results akan disimpan ke:
# - data/corpus/transcripts/{audio_id}.json
# - data/logs/stt_evaluation.csv
# - data/logs/evaluation_summary.json
```

## 📊 Spesifikasi Audio Corpus

**Format:**
- Durasi: ~10 detik per rekaman
- Format file: `.wav` (sample rate 16 kHz recommended)
- Jumlah minimum: **10 sampel per student**
- Pola penamaan: `{id}_{utterance_id}.wav`
  - Contoh: `2223_audio01.wav` (ID: 2223 = first 2 + last 2 digits dari NPM)

**Konten:**
- Minimal 6 ujaran yang sama untuk seluruh kelas
- 4+ ujaran tambahan dari daftar yang tersedia
- Pola code-switching: ID-EN, ID-AR, ID-EN-AR, or single language
- Pelafalan jelas, tempo natural, recording di ruang tenang (boleh ada background minimal)

**Lokasi:** `data/corpus/audio/`

## 🔄 Pipeline Architecture

```
INPUT AUDIO
    ↓
[STT - Whisper.cpp] → transcription text + detected languages
    ↓
[TEXT PROCESSING] → (Optional) normalize, tag code-switching
    ↓
[LLM - Gemini API] → (Mode: preserve or normalized) → response text
    ↓
[TTS - Coqui] → (By language segment if needed) → speech audio
    ↓
OUTPUT AUDIO + METRICS
```

## 📈 Evaluation Metrics

**STT Accuracy:**
- WER (Word Error Rate): target < 15% untuk ID, < 10% untuk EN, < 20% untuk AR
- CER (Character Error Rate)
- Language identification accuracy

**LLM Quality:**
- Response correctness (manual rating 1-5)
- Token usage tracking
- Latency per request

**TTS Naturalness:**
- Subjective rating (1-5 scale) per language
- Audio duration vs. text length ratio
- Intelligibility (1-5 scale)

**End-to-End:**
- Total latency breakdown (per stage)
- Throughput (audio/min)
- Intelligibility & naturalness aggregate score

## 🐛 Troubleshooting

### Issue: "GEMINI_API_KEY not configured"
```
Solution: Buat .env file, isi GEMINI_API_KEY dari https://aistudio.google.com/apikey
```

### Issue: Coqui TTS transformers error
```
Solution: Install transformers 5.0 (sudah di requirements.txt)
pip install transformers==5.0
```

### Issue: Whisper.cpp binary not found
```
Solution: Pastikan build sukses
cd models/whisper.cpp
cmake -B build
cmake --build build --config Release
```

### Issue: Rate limit di Gemini API
```
Solution: System akan auto-backoff (exponential delay)
Cek Request Per Minute (RPM) & Request Per Day (RPD) quota
Lihat data/logs/pipeline.log untuk backoff events
```

### Issue: Audio quality kurang bagus
```
Solution: 
- Recording di tempat lebih sunyi
- Gunakan microphone lebih baik (atau phone earphone mic)
- Berbicara lebih jelas, tempo normal
```

## 📝 Dokumentasi Tambahan

- **Architecture Details**: Lihat `final_report.md` (Phase 6)
- **Experiment Results**: Lihat `data/logs/evaluation_summary.json`
- **Code Comments**: Lihat docstrings di `app/stt.py`, `app/llm.py`, `app/tts.py`
- **API Docs**: http://localhost:8000/docs (Swagger UI)

## 🎯 Next Steps (Phases)

1. ✅ **Phase 1**: Environment setup (COMPLETED)
2. ⏳ **Phase 2**: STT, LLM, TTS modules (Pending)
3. ⏳ **Phase 3**: FastAPI backend completion (Pending)
4. ⏳ **Phase 4**: Gradio UI (Pending)
5. ⏳ **Phase 5**: Corpus evaluation (Pending)
6. ⏳ **Phase 6**: Final report & analysis (Pending)
7. ⏳ **Phase 7**: GitHub submission (Pending)

## 📚 Referensi

- [OpenAI Whisper](https://github.com/openai/whisper)
- [whisper.cpp](https://github.com/ggml-org/whisper.cpp)
- [Google Gemini API](https://ai.google.dev/)
- [Coqui TTS](https://github.com/idiap/coqui-ai-tts)
- [Indonesian TTS Models](https://github.com/indonesian-nlp/indonesian-tts)
- [FastAPI Documentation](https://fastapi.tiangolo.com/)
- [Gradio Documentation](https://gradio.app/)

## 👤 Author

**Student ID**: 2223 (NPM: 2208107010023)  
**Course**: NLP Module 12 - Code-Switching Speech-to-Speech  
**Academic Year**: 2025/2026 Genap  

---

**Last Updated**: May 16, 2026  
**Status**: Phase 1 Complete ✓
