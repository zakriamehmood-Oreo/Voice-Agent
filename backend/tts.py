"""Text-to-speech with Kokoro (primary) and Piper (optional fallback).

Kokoro v1 (82M) runs on GPU if available else CPU. Output is 24kHz mono.
`synthesize` returns raw WAV bytes. Speech markers (uhh/hmm/...) are injected
into the text before synthesis via `inject_markers`.
"""
import io
import random
import re

import numpy as np
import soundfile as sf
import torch

import config

# --- module state ---
_kokoro = None          # KPipeline
_piper = None           # PiperVoice
_device = "cpu"

_PUNCT = {
    "cough": "*cough*", "laugh": "haha", "sigh": "*sigh*",
}


def _resolve_device() -> str:
    if config.PREFER_CUDA and torch.cuda.is_available():
        return "cuda"
    return "cpu"


def load():
    """Load the configured primary TTS engine at startup."""
    global _kokoro, _piper, _device
    _device = _resolve_device()
    if config.TTS_MODEL == "piper":
        _load_piper()
    else:
        _load_kokoro()


def _load_kokoro():
    global _kokoro
    if _kokoro is not None:
        return
    print(f"[TTS] Loading Kokoro on {_device}... (first run downloads weights)")
    from kokoro import KPipeline

    # lang_code 'a' = American English; voices prefixed af_/am_ map to it,
    # bf_/bm_ are British ('b').
    _kokoro = KPipeline(lang_code="a", device=_device)
    print("[TTS] Kokoro ready.")


def _load_piper():
    global _piper
    if _piper is not None:
        return
    print("[TTS] Loading Piper fallback (CPU)...")
    from piper import PiperVoice
    from piper.download import ensure_voice_exists, get_voices

    import os
    voice = "en_US-lessac-medium"
    data_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models", "piper")
    os.makedirs(data_dir, exist_ok=True)
    voices_info = get_voices(data_dir, update_voices=True)
    ensure_voice_exists(voice, [data_dir], data_dir, voices_info)
    _piper = PiperVoice.load(os.path.join(data_dir, f"{voice}.onnx"))
    print("[TTS] Piper ready.")


def inject_markers(text: str, markers: list, position: str) -> str:
    """Inject disfluency/speech markers into text.

    position: 'start' | 'random' | 'disabled'
    """
    if not markers or position == "disabled":
        return text
    markers = [m.strip() for m in markers if m and m.strip()]
    if not markers:
        return text

    def render(m):
        return _PUNCT.get(m.lower(), m.capitalize())

    if position == "start":
        m = render(random.choice(markers))
        return f"{m}, {text}"

    # random: insert markers at random sentence boundaries
    sentences = re.split(r"(?<=[.!?])\s+", text)
    if len(sentences) <= 1:
        m = render(random.choice(markers))
        return f"{m}, {text}"
    out = []
    for i, s in enumerate(sentences):
        if i > 0 and random.random() < 0.5:
            out.append(f"{render(random.choice(markers))},")
        out.append(s)
    return " ".join(out)


def synthesize(text: str, voice: str = None, speed: float = None,
               speech_markers: list = None, position: str = "disabled",
               engine: str = None) -> bytes:
    """Synthesize `text` to 24kHz mono WAV bytes.

    engine: "kokoro" (local), "piper" (local fallback), or "deepgram" (Aura,
    cloud — natural, no local VRAM, reuses the Deepgram key).
    """
    engine = engine or config.TTS_ENGINE
    voice = voice or config.TTS_VOICE
    speed = speed if speed is not None else config.TTS_SPEED
    text = inject_markers(text, speech_markers or [], position)
    if not text.strip():
        return b""

    if engine == "deepgram":
        return synthesize_deepgram(text, voice)

    if engine == "piper" or config.TTS_MODEL == "piper":
        audio, sr = _piper_synth(text)
    else:
        audio, sr = _kokoro_synth(text, voice, speed)

    buf = io.BytesIO()
    sf.write(buf, audio, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


_dg_tts_client = None


def synthesize_deepgram(text: str, voice: str = None) -> bytes:
    """Deepgram Aura TTS via a persistent keep-alive connection. Returns 24kHz
    mono WAV bytes (same format the client already plays)."""
    import httpx
    global _dg_tts_client

    if not config.DEEPGRAM_API_KEY:
        raise RuntimeError("DEEPGRAM_API_KEY not set in .env")
    model = voice or config.DEEPGRAM_TTS_MODEL
    if _dg_tts_client is None:
        _dg_tts_client = httpx.Client(
            base_url="https://api.deepgram.com",
            headers={"Authorization": f"Token {config.DEEPGRAM_API_KEY}"},
            limits=httpx.Limits(max_keepalive_connections=4, keepalive_expiry=300),
            timeout=30.0,
        )
    r = _dg_tts_client.post(
        "/v1/speak",
        params={"model": model, "encoding": "linear16",
                "sample_rate": str(config.TTS_SAMPLE_RATE), "container": "wav"},
        json={"text": text},
    )
    r.raise_for_status()
    return r.content


def _kokoro_synth(text, voice, speed):
    _load_kokoro()
    # British voices use lang 'b'; recreate pipeline lazily isn't needed since
    # KPipeline picks G2P per voice prefix in v1, but lang_code drives it.
    chunks = []
    for _, _, audio in _kokoro(text, voice=voice, speed=speed):
        a = audio.detach().cpu().numpy() if isinstance(audio, torch.Tensor) else np.asarray(audio)
        chunks.append(a.astype(np.float32))
    if not chunks:
        return np.zeros(1, dtype=np.float32), config.TTS_SAMPLE_RATE
    return np.concatenate(chunks), config.TTS_SAMPLE_RATE


def _piper_synth(text):
    _load_piper()
    pcm = bytearray()
    for chunk in _piper.synthesize_stream_raw(text):
        pcm.extend(chunk)
    audio = np.frombuffer(bytes(pcm), dtype=np.int16).astype(np.float32) / 32768.0
    return audio, _piper.config.sample_rate
