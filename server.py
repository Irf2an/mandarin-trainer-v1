"""
Language Learner — offline-first conversation practice app.

Pipeline:  mic audio -> Whisper (ASR) -> local Qwen LLM (OpenAI-compatible) -> TTS -> speaker

Everything runs locally on your machine. Only the one-time model downloads
need internet, so do them before your trip.
"""

import json
import os
import re
import shutil
import sys
import tempfile
import threading
from pathlib import Path

import requests
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

BASE_DIR = Path(__file__).resolve().parent
CONFIG_FILE = BASE_DIR / "config.json"

DEFAULT_CONFIG = {
    "host": "127.0.0.1",
    "port": 8000,
    "whisper_model": "small",       # tiny | base | small | medium | large-v2
    "whisper_language": None,       # None = auto-detect, "zh" = force Mandarin
    "llm_base_url": "http://127.0.0.1:8080/v1",  # OpenAI-compatible endpoint
    "llm_model": "qwen4-35b-a3b-ora-2",
    "tts_backend": "moss",          # moss (MOSS-TTS-Nano, offline ONNX)
    "tts_voice": "Junhao",          # built-in MOSS voice; None = first voice
    "tts_rate": 100,                # percent: 75 = slow (good for learners)
    "history_turns": 8,
}


def load_config() -> dict:
    cfg = dict(DEFAULT_CONFIG)
    if CONFIG_FILE.exists():
        try:
            cfg.update(json.loads(CONFIG_FILE.read_text(encoding="utf-8")))
        except Exception as exc:
            print(f"[warn] could not parse config.json: {exc}")
    return cfg


CONFIG = load_config()

app = FastAPI(title="Language Learner")

# ---------------------------------------------------------------------------
# Scenarios (roleplay contexts for the LLM)
# ---------------------------------------------------------------------------

SCENARIOS = {
    "free_talk": "Free conversation. Talk about anything: the trip, food, home, weather. Keep it casual.",
    "restaurant": "At a restaurant in China. Practice ordering food, asking prices, requesting the bill, asking for recommendations.",
    "taxi": "In a taxi or riding public transport. Practice giving addresses, asking directions, asking about price and time.",
    "hotel": "Checking into a hotel. Practice booking, asking about wifi, breakfast, checkout time, and solving small problems.",
    "shopping": "Shopping at a market or store. Practice asking prices, bargaining politely, asking colors and sizes.",
    "airport": "At the airport. Practice check-in, security questions, asking for gates, luggage problems, and boarding.",
    "emergency": "Emergencies and help: lost phone, feeling sick, pharmacy, police, asking for help from strangers.",
    "directions": "Asking for and giving directions on the street. Practice landmarks, left/right, distance, and transportation.",
}

SYSTEM_PROMPT_TEMPLATE = """You are a friendly, patient Mandarin Chinese conversation partner for a language learner who is traveling to China.

Current scenario: {scenario}

Coaching mode: {mode_instruction}

Hard rules for every reply:
1. Speak ONLY in simple, natural Mandarin suitable for a beginner. Short sentences, common words, no slang.
2. Never mix in English except inside the translation field.
3. Always end with exactly one short question or prompt to keep the conversation going.
4. Your reply must be valid JSON with exactly these keys:
   {{"zh": "your Mandarin reply (with punctuation)", "pinyin": "pinyin with tone marks for the zh text", "en": "English translation of zh", "note": "one short English coaching tip about the learner's last message (pronunciation, grammar, word choice, or something more natural they could have said) — empty string if nothing to correct"}}
"""

MODE_INSTRUCTIONS = {
    "gentle": "Gentle. Be encouraging. Only correct major mistakes that would block understanding, and praise effort.",
    "strict": "Strict. Point out every mistake: wrong tones, wrong words, awkward phrasing. Suggest the natural way to say it.",
}


# ---------------------------------------------------------------------------
# Whisper (ASR) — lazy loaded, kept in memory
# ---------------------------------------------------------------------------

_whisper_model = None
_whisper_lock = threading.Lock()
_whisper_error = None


def get_whisper():
    global _whisper_model, _whisper_error
    with _whisper_lock:
        if _whisper_model is None and _whisper_error is None:
            try:
                from faster_whisper import WhisperModel

                print(f"[info] loading whisper model '{CONFIG['whisper_model']}' (first run downloads it)...")
                model = WhisperModel(
                    CONFIG["whisper_model"], device="auto", compute_type="int8"
                )
                # CUDA kernels load lazily on first inference, so a machine without
                # a working cublas only fails here — smoke-test with a second of
                # silence and rebuild on CPU if needed.
                try:
                    import numpy as np
                    list(model.transcribe(np.zeros(16000, dtype=np.float32), fp16=False))
                except Exception as exc:
                    print(f"[info] CUDA inference unavailable ({exc}); falling back to CPU")
                    model = WhisperModel(
                        CONFIG["whisper_model"], device="cpu", compute_type="int8"
                    )
                _whisper_model = model
                print("[info] whisper ready")
            except Exception as exc:
                _whisper_error = str(exc)
                raise
        if _whisper_error:
            raise RuntimeError(_whisper_error)
    return _whisper_model


def find_ffmpeg() -> str | None:
    """faster-whisper needs ffmpeg on PATH for decoding some audio formats.

    winget installs update the registry PATH, but shells started before the
    install won't see it — so fall back to the known winget package location.
    """
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        root = Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "WinGet" / "Packages"
        for pkg in root.glob("Gyan.FFmpeg*"):
            for exe in pkg.glob("**/ffmpeg.exe"):
                return str(exe)
    except OSError:
        pass
    return None


def _decode_audio(path: str, target_sr: int = 16000):
    """Decode an audio file to mono float32 samples at ``target_sr``.

    Prefers faster-whisper's PyAV-based ``decode_audio``. Some PyAV builds
    (e.g. av 19.x on Python 3.14) reject the ``metadata_errors`` kwarg that
    faster-whisper passes, so fall back to decoding via an ffmpeg subprocess.
    Works for WAV, WebM/Opus, MP3, etc.
    """
    try:
        from faster_whisper.audio import decode_audio

        return decode_audio(path, sampling_rate=target_sr)
    except TypeError:
        pass  # PyAV incompatible -> ffmpeg fallback below

    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        raise RuntimeError(
            "ffmpeg not found; cannot decode audio (install ffmpeg or fix PyAV)"
        )
    import subprocess

    import numpy as np

    try:
        proc = subprocess.run(
            [
                ffmpeg, "-hide_banner", "-loglevel", "error",
                "-i", path, "-vn", "-ac", "1", "-ar", str(target_sr),
                "-f", "f32le", "-",
            ],
            capture_output=True,
            timeout=120,
        )
    except subprocess.TimeoutExpired:
        raise RuntimeError("audio decoding timed out")
    if proc.returncode != 0:
        detail = proc.stderr.decode("utf-8", "replace").strip()
        raise RuntimeError(f"ffmpeg decode failed: {detail or 'unknown error'}")
    return np.frombuffer(proc.stdout, dtype=np.float32)


# ---------------------------------------------------------------------------
# TTS backends
# ---------------------------------------------------------------------------

# MOSS-TTS-Nano: fully offline local TTS via ONNX (100M model).
_MOSS_DIR = BASE_DIR / "MOSS-TTS-Nano"
_moss_runtime = None
_moss_lock = threading.Lock()
_moss_error: str | None = None


def _get_moss_runtime():
    """Lazily initialize the MOSS-TTS-Nano ONNX runtime (thread-safe)."""
    global _moss_runtime, _moss_error
    if _moss_runtime is not None:
        return _moss_runtime
    with _moss_lock:
        if _moss_runtime is not None:
            return _moss_runtime
        try:
            if str(_MOSS_DIR) not in sys.path:
                sys.path.insert(0, str(_MOSS_DIR))
            from onnx_tts_runtime import OnnxTtsRuntime

            _moss_runtime = OnnxTtsRuntime(model_dir=None, thread_count=4)
        except Exception as exc:
            _moss_error = f"{type(exc).__name__}: {exc}"
            raise HTTPException(status_code=503, detail=f"MOSS TTS failed to initialize: {_moss_error}")
    return _moss_runtime


def _moss_builtin_voices() -> list[str]:
    """List built-in voice names from the MOSS runtime (if available)."""
    try:
        runtime = _get_moss_runtime()
        return [v.get("voice") for v in runtime.list_builtin_voices() if v.get("voice")]
    except Exception:
        return []


def synthesize(text: str, out_path: Path, backend: str | None = None,
               voice: str | None = None, rate: int | None = None) -> str:
    """Synthesize speech with MOSS-TTS-Nano (offline). Returns content type."""
    backend = backend or CONFIG["tts_backend"]
    if backend not in ("moss", "auto"):
        backend = "moss"

    voice = voice or CONFIG.get("tts_voice") or None  # None -> first built-in voice
    runtime = _get_moss_runtime()

    # MOSS has no rate parameter; the rate slider is accepted but ignored.
    # enable_wetext/enable_normalize_tts_text must be False: pynini/WeTextProcessing
    # is unavailable on this Python version, and the manifest pre-computes tokens.
    result = runtime.synthesize(
        text=text,
        voice=voice,
        output_audio_path=out_path,
        enable_wetext=False,
        enable_normalize_tts_text=False,
        seed=42,
    )
    return "audio/wav"


# ---------------------------------------------------------------------------
# LLM (OpenAI-compatible local endpoint)
# ---------------------------------------------------------------------------

def llm_chat(messages: list[dict], model: str | None = None) -> dict:
    url = CONFIG["llm_base_url"].rstrip("/") + "/chat/completions"
    payload = {
        "model": model or CONFIG["llm_model"],
        "messages": messages,
        "response_format": {"type": "json_object"},
        "temperature": 0.7,
    }
    try:
        resp = requests.post(url, json=payload, timeout=180)
    except requests.exceptions.RequestException as exc:
        raise HTTPException(
            status_code=503,
            detail=(
                f"Cannot reach the LLM endpoint at {CONFIG['llm_base_url']}. "
                "Make sure your local server (llama.cpp llama-server or equivalent) is running "
                f"and serving the model `{CONFIG['llm_model']}`."
            ),
        ) from exc
    if resp.status_code != 200:
        raise HTTPException(status_code=502, detail=f"LLM endpoint error: {resp.text[:300]}")
    data = resp.json()
    choices = data.get("choices") or []
    content = (choices[0].get("message") or {}).get("content", "") if choices else ""
    return {"content": content, "model": data.get("model")}


def parse_llm_reply(content: str) -> dict:
    """LLM should return JSON; be forgiving about stray formatting."""
    content = content.strip()
    # strip code fences if present
    content = re.sub(r"^```(json)?\s*|\s*```$", "", content, flags=re.S).strip()
    try:
        obj = json.loads(content)
        if isinstance(obj, dict):
            return {
                "zh": str(obj.get("zh", "")).strip(),
                "pinyin": str(obj.get("pinyin", "")).strip(),
                "en": str(obj.get("en", "")).strip(),
                "note": str(obj.get("note", "")).strip(),
            }
    except Exception:
        pass
    # fallback: treat raw text as the Mandarin reply
    return {"zh": content, "pinyin": "", "en": "", "note": ""}


# ---------------------------------------------------------------------------
# Request models
# ---------------------------------------------------------------------------

class ChatRequest(BaseModel):
    text: str
    scenario: str = "free_talk"
    mode: str = "gentle"
    history: list[dict] = []
    llm_model: str | None = None


class TtsRequest(BaseModel):
    text: str
    backend: str | None = None
    voice: str | None = None
    rate: int | None = None


# ---------------------------------------------------------------------------
# API endpoints
# ---------------------------------------------------------------------------

@app.get("/api/health")
def health():
    result = {
        "whisper_model": CONFIG["whisper_model"],
        "ffmpeg_found": bool(find_ffmpeg()),
        "whisper_loaded": _whisper_model is not None,
        "whisper_error": _whisper_error,
        "llm_model": CONFIG["llm_model"],
        "llm_reachable": False,
        "llm_models": [],
        "tts_backend": CONFIG["tts_backend"],
    }
    try:
        resp = requests.get(CONFIG["llm_base_url"].rstrip("/") + "/models", timeout=3)
        if resp.status_code == 200:
            result["llm_reachable"] = True
            result["llm_models"] = [m.get("id") for m in resp.json().get("data", [])]
    except Exception:
        pass

    # MOSS TTS readiness: runtime initializes + built-in voices available.
    try:
        _get_moss_runtime()
        result["zh_voice_found"] = bool(_moss_builtin_voices())
    except Exception:
        result["zh_voice_found"] = False
    return result


@app.post("/api/transcribe")
async def transcribe(audio: UploadFile = File(...)):
    data = await audio.read()
    if not data:
        raise HTTPException(status_code=400, detail="Empty audio payload")

    size = len(data)
    tmp_path = Path(tempfile.gettempdir()) / f"ll_audio_{os.getpid()}_{size}.webm"
    tmp_path.write_bytes(data)
    try:
        model = get_whisper()
        samples = _decode_audio(str(tmp_path))
        language = CONFIG.get("whisper_language") or None
        segments, info = model.transcribe(
            samples,
            language=language,
            beam_size=5,
            vad_filter=True,
            condition_on_previous_text=False,
        )
        text = "".join(seg.text for seg in segments).strip()
        return {
            "text": text,
            "language": info.language,
            "language_probability": round(info.language_probability, 3),
            "duration": round(info.duration, 2),
        }
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    finally:
        try:
            tmp_path.unlink()
        except OSError:
            pass


@app.post("/api/chat")
def chat(req: ChatRequest):
    scenario_key = req.scenario if req.scenario in SCENARIOS else "free_talk"
    scenario = SCENARIOS[scenario_key]
    mode = req.mode if req.mode in MODE_INSTRUCTIONS else "gentle"

    system = SYSTEM_PROMPT_TEMPLATE.format(
        scenario=scenario, mode_instruction=MODE_INSTRUCTIONS[mode]
    )

    # keep recent history only
    turns = int(CONFIG.get("history_turns", 8))
    history = [h for h in req.history if h.get("role") in ("user", "assistant")]
    history = history[-turns * 2:]

    messages = [{"role": "system", "content": system}]
    messages.extend(history)
    messages.append({"role": "user", "content": req.text})

    result = llm_chat(messages, model=req.llm_model)
    parsed = parse_llm_reply(result["content"])
    parsed["model"] = result["model"]
    return parsed


@app.post("/api/tts")
def tts(req: TtsRequest):
    text = req.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Empty text for TTS")
    out_path = Path(tempfile.gettempdir()) / f"ll_tts_{os.getpid()}_{abs(hash(text)) % 10**8}.wav"
    try:
        content_type = synthesize(text, out_path, backend=req.backend, voice=req.voice, rate=req.rate)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"TTS failed: {exc}")
    if not out_path.exists():
        raise HTTPException(status_code=500, detail="TTS produced no audio file")
    return FileResponse(str(out_path), media_type=content_type)


# ---------------------------------------------------------------------------
# Static UI
# ---------------------------------------------------------------------------

app.mount("/", StaticFiles(directory=str(BASE_DIR / "static"), html=True), name="static")


if __name__ == "__main__":
    import uvicorn

    print("=" * 60)
    print("Language Learner")
    print(f"  open http://{CONFIG['host']}:{CONFIG['port']} in your browser")
    print(f"  whisper model : {CONFIG['whisper_model']}")
    print(f"  llm model     : {CONFIG['llm_model']} @ {CONFIG['llm_base_url']}")
    print(f"  tts backend   : {CONFIG['tts_backend']}")
    print("=" * 60)
    uvicorn.run(app, host=CONFIG["host"], port=int(CONFIG["port"]))