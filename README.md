# Mandarin Conversation Trainer — v1 Original

> **Built in ~6 hours with [OpenCode](https://github.com/sst/opencode) and a fully local LLM on modest consumer hardware.**
> This repository is the preserved original. It is intentionally left as-is.
> Active development continues in the companion repo `learning-language-v2`.

---

## The hardware story

| Component | Spec |
|---|---|
| GPU | NVIDIA RTX 3050 Laptop (6 GB VRAM) |
| System RAM | 14 GB LPDDR5 |
| Storage | PCIe Gen 4 NVMe SSD |
| OS | Windows 11 |

The LLM used to write this code was **Qwen4-35B-A3B-Ora-2** — a 35-billion-parameter
Mixture-of-Experts model, quantized to ~2.6 bpw (~11 GB on disk).

It ran on the laptop above via **[PolyStrata](https://polystrata.dev)**, which uses a
20 GB expert lookup table cached on the PCIe Gen 4 SSD. Because Qwen4-A3B only
activates ~3.8B parameters per token (the "A3B" in the name), PolyStrata can keep the
hot experts in VRAM (2.2 GB worth) and stream the cold ones off the SSD at ~11 GB/s
PCIe bandwidth as needed.

### What the inference logs show

```
loaded in 11.5 s; 2570 of 10496 routed experts in VRAM (2.2 GiB), 9 CPU threads
MTP window 8 (cumulative confidence threshold 0.51)
ready for requests (context 32768)

prompt 20956 tokens = 8739 reused + 12217 read in 35147 ms (347.6 tok/s)
  2465 generated in 110700 ms (22.3 tok/s), drafts accepted 1978 of 2129
```

- **~13–23 tok/s** generation speed (varies by RAM pressure and expert cache hits)
- **~200–350 tok/s** prompt processing
- Constant RAM trimming: system RAM was oscillating between ~800 MB free and 3+ GB free
  as the expert pool was managed dynamically
- Multi-Token Prediction (MTP) draft acceptance rate: ~83–93% — meaning most tokens
  were predicted speculatively, which is why generation speed stayed usable despite
  the tight memory budget

The session crashed once at 131 072-token context (RAM exhausted) and was relaunched
at 32 768 tokens, where it ran stably for the rest of the build.

**Bottom line:** a 35B model, on a 6 GB VRAM laptop GPU, with the SSD acting as a
second-tier VRAM, writing a fully working app in ~6 hours. That's what motivated
preserving this exact version.

---

## What the app does

An **offline-first Mandarin conversation practice tool**. The pipeline on every turn:

```
🎙️ mic  →  Whisper (local ASR)  →  Qwen LLM (local, OpenAI-compatible)
       →  structured JSON reply {zh, pinyin, en, note}
       →  MOSS-TTS-Nano ONNX (local TTS, 48 kHz)  →  🔊 speaker
```

Nothing leaves the machine. No accounts, no API keys, no internet required after
the one-time model download.

### Features
- **8 scenarios** — Free talk, Restaurant, Taxi, Hotel, Shopping, Airport, Emergency, Directions
- **Gentle / Strict coaching** modes
- **Pinyin + English translation** on every reply
- **Coaching note** pointing out what you could have said better
- **TTS playback + Replay button** using MOSS-TTS-Nano (6 built-in Mandarin voices)
- **Health status bar** — live green/red dots for LLM, Whisper, ffmpeg, voice
- **Persistent settings** (scenario, mode, speed) across page loads

---

## Running it

```powershell
# 1. Install dependencies
pip install -r requirements.txt

# 2. Start your local LLM server (PolyStrata, llama.cpp, LM Studio, etc.)
#    It must serve an OpenAI-compatible API at http://127.0.0.1:8080/v1

# 3. Start the app
python server.py

# 4. Open http://127.0.0.1:8000
```

MOSS-TTS-Nano model files must be present under `MOSS-TTS-Nano/models/`
(they are not committed — download them separately per the MOSS-TTS-Nano README).

---

## Project layout

```
server.py           FastAPI backend: ASR (faster-whisper), LLM, TTS (MOSS)
static/
  index.html        Single-page UI
  app.js            All frontend logic (~350 lines, no framework)
  style.css         Dark theme, responsive
config.json         Runtime settings (ports, model names, voice, speed)
requirements.txt    Python dependencies
MOSS-TTS-Nano/      Vendored ONNX TTS engine (OpenMOSS-Team)
```

---

## Known limitations in this version

These are preserved as-is to show the starting point. They are fixed in `learning-language-v2`.

- **Mic button greys out permanently after one recording** — `recordBtn.disabled` is set
  in `processAudio()` but never reset.
- **TTS temp files are never deleted** — each `/api/tts` call leaks a WAV into the system
  temp directory.
- **`sendBtn` is not re-enabled after a failed transcription** — same root cause as the mic bug.
- **`sentencepiece` and `torchaudio`** are MOSS dependencies missing from `requirements.txt`.
- **Speed slider is wired up but silently ignored** — MOSS-TTS-Nano has no rate control.
- **No Groq Cloud fallback** — LLM must be local. Added in v2.

---

## Credits

- **LLM**: [Qwen4-35B-A3B](https://huggingface.co/Qwen) by Alibaba Cloud
- **Inference engine**: [PolyStrata](https://polystrata.dev)
- **ASR**: [faster-whisper](https://github.com/SYSTRAN/faster-whisper) /
  [OpenAI Whisper](https://github.com/openai/whisper)
- **TTS**: [MOSS-TTS-Nano](https://github.com/OpenMOSS/MOSS-TTS-Nano) by OpenMOSS-Team
- **Coding assistant**: [OpenCode](https://github.com/sst/opencode)
