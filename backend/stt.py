"""Speech-to-text with noise suppression + VAD, using faster-whisper.

Pipeline for a turn:  decoded audio (16kHz) -> [noise suppression] -> [VAD trim]
-> faster-whisper.

Noise suppression engines (CPU/GPU, server-side):
  - "none"          : passthrough
  - "deepfilternet" : DeepFilterNet3 deep speech enhancement (best quality)
  - "rnnoise"       : RNNoise (classic RNN denoiser, via pyrnnoise's native core)
  - "webrtc"        : handled in the BROWSER (getUserMedia noiseSuppression); the
                      server treats it as passthrough.

VAD engines (drop non-speech so STT doesn't ingest irrelevant audio):
  - "silero"  : faster-whisper's built-in Silero vad_filter (default)
  - "webrtc"  : webrtcvad frame gating
"""
import io
import sys
import types

import numpy as np

import config

SR = config.STT_SAMPLE_RATE  # 16000

# ---------------------------------------------------------------- whisper model
_model = None
_openai_client = None


def load():
    global _model
    if _model is not None:
        return
    from faster_whisper import WhisperModel

    name = config.WHISPER_MODEL
    want_cuda = config.PREFER_CUDA
    try:
        import torch
        want_cuda = want_cuda and torch.cuda.is_available()
    except Exception:
        want_cuda = False
    device, compute = (("cuda", config.WHISPER_COMPUTE_CUDA) if want_cuda
                       else ("cpu", config.WHISPER_COMPUTE_CPU))
    print(f"[STT] Loading faster-whisper '{name}' on {device} ({compute})... "
          "(first run downloads weights)")
    try:
        _model = WhisperModel(name, device=device, compute_type=compute,
                              download_root=config.MODELS_DIR)
    except Exception as e:
        print(f"[STT] {device} load failed ({e}); falling back to CPU.")
        _model = WhisperModel(name, device="cpu", compute_type=config.WHISPER_COMPUTE_CPU,
                              download_root=config.MODELS_DIR)
    print("[STT] Ready.")


# ----------------------------------------------------------------- audio decode
def _decode(data: bytes) -> np.ndarray:
    """Decode an encoded audio file (webm/mp4/ogg/wav) to 16kHz mono float32."""
    from faster_whisper.audio import decode_audio
    return decode_audio(io.BytesIO(data), sampling_rate=SR)


# --------------------------------------------------------- noise suppression
_df = None          # (model, df_state)
_rnnoise_fns = None  # (create, destroy, process_frame, FRAME_SIZE)


def _load_dfn():
    global _df
    if _df is None:
        from df.enhance import init_df, enhance
        model, state, _ = init_df()
        _df = (model, state, enhance)
        print("[NS] DeepFilterNet ready.")
    return _df


def _denoise_dfn(a16: np.ndarray) -> np.ndarray:
    import soxr
    import torch
    model, state, enhance = _load_dfn()
    sr = state.sr()
    a = soxr.resample(a16, SR, sr).astype(np.float32)
    out = enhance(model, state, torch.from_numpy(a).unsqueeze(0))
    out = out.squeeze(0).detach().cpu().numpy()
    return soxr.resample(out, sr, SR).astype(np.float32)


def _load_rnnoise():
    global _rnnoise_fns
    if _rnnoise_fns is None:
        # pyrnnoise's package __init__ eagerly imports `audiolab`, which is broken
        # against our PyAV. Stub it so we can reach the native rnnoise core.
        for n in ("audiolab", "audiolab.av"):
            if n not in sys.modules:
                sys.modules[n] = types.ModuleType(n)
        sys.modules["audiolab"].Reader = object
        sys.modules["audiolab"].Writer = object
        sys.modules["audiolab.av"].Graph = object
        sys.modules["audiolab.av"].aformat = lambda *a, **k: None
        from pyrnnoise.rnnoise import FRAME_SIZE, create, destroy, process_frame
        _rnnoise_fns = (create, destroy, process_frame, FRAME_SIZE)
        print("[NS] RNNoise ready.")
    return _rnnoise_fns


def _denoise_rnnoise(a16: np.ndarray) -> np.ndarray:
    import soxr
    create, destroy, process_frame, FRAME = _load_rnnoise()
    a48 = soxr.resample(a16, SR, 48000)
    pcm = (np.clip(a48, -1, 1) * 32767).astype(np.int16)
    st = create()
    out = []
    for i in range(0, len(pcm) - FRAME + 1, FRAME):
        denoised, _vad = process_frame(st, pcm[i:i + FRAME])
        out.append(np.asarray(denoised, dtype=np.int16))
    destroy(st)
    if not out:
        return a16
    den = np.concatenate(out).astype(np.float32) / 32767.0
    return soxr.resample(den, 48000, SR).astype(np.float32)


def denoise(a16: np.ndarray, engine: str) -> np.ndarray:
    if a16.size < SR // 10 or engine in (None, "none", "webrtc"):
        return a16
    try:
        if engine == "deepfilternet":
            return _denoise_dfn(a16)
        if engine == "rnnoise":
            return _denoise_rnnoise(a16)
    except Exception as e:
        print(f"[NS] {engine} failed ({e}); using raw audio.", flush=True)
    return a16


# ----------------------------------------------------------------- VAD trimming
def _webrtc_trim(a16: np.ndarray, aggressiveness: int = 2) -> np.ndarray:
    import webrtcvad
    vad = webrtcvad.Vad(aggressiveness)
    pcm = (np.clip(a16, -1, 1) * 32767).astype(np.int16)
    frame = int(SR * 0.03)  # 30ms
    kept = []
    for i in range(0, len(pcm) - frame + 1, frame):
        fr = pcm[i:i + frame]
        try:
            if vad.is_speech(fr.tobytes(), SR):
                kept.append(fr)
        except Exception:
            kept.append(fr)
    if not kept:
        return a16
    return np.concatenate(kept).astype(np.float32) / 32767.0


# --- Whisper hallucination filter -------------------------------------------
# Whisper (trained on YouTube captions) emits these on silence/noise/echo. When
# the WHOLE transcript is one of these (or a repetition of one), we drop it so it
# never triggers a turn — this is the main cause of the "thank you… thank you…"
# feedback loop in call mode.
_HALLUCINATIONS = {
    "thank you", "thanks", "thank you.", "thanks.", "thank you very much",
    "thank you very much.", "thank you so much", "thanks for watching",
    "thanks for watching!", "thank you for watching", "please subscribe",
    "you", "bye", "bye.", "bye bye", "so", "okay", "ok", "yeah", "uh", "um",
    "mm", "mhm", "i'm sorry", ".", "subtitles by the amara.org community",
    "please subscribe to my channel",
}
_HALLU_WORDS = {"thank", "you", "very", "much", "thanks", "so", "for", "watching"}


def _drop_hallucination(text: str) -> str:
    t = (text or "").strip()
    if not t:
        return ""
    norm = _re.sub(r"[^\w\s]", "", t.lower())
    norm = _re.sub(r"\s+", " ", norm).strip()
    if not norm or norm in _HALLUCINATIONS:
        return ""
    words = norm.split()
    # repeated "thank you [very much] [thank you] ..." → hallucination
    if "thank" in words and set(words) <= _HALLU_WORDS:
        return ""
    # single filler word alone
    if len(words) == 1 and words[0] in {"you", "so", "bye", "okay", "ok",
                                        "yeah", "uh", "um", "thanks", "mm", "mhm"}:
        return ""
    return t


import re as _re


# -------------------------------------------------------------------- transcribe
def transcribe_array(a16: np.ndarray, vad_engine: str = "silero") -> str:
    load()
    a16 = np.ascontiguousarray(np.asarray(a16, dtype=np.float32))
    if a16.size < int(SR * config.MIN_SPEECH_MS / 1000):
        return ""
    use_silero = vad_engine != "webrtc"
    if vad_engine == "webrtc":
        a16 = _webrtc_trim(a16)
    segments, _info = _model.transcribe(
        a16, language="en", beam_size=config.WHISPER_BEAM_SIZE,
        vad_filter=use_silero, vad_parameters={"min_silence_duration_ms": 300},
        condition_on_previous_text=False, no_speech_threshold=0.6,
        log_prob_threshold=-0.8, compression_ratio_threshold=2.2,
        hallucination_silence_threshold=1.0,
    )
    return _drop_hallucination(" ".join(s.text for s in segments).strip())


def transcribe_bytes_local(data: bytes, fmt: str = "webm",
                           denoise_engine: str = "none",
                           vad_engine: str = "silero") -> str:
    """Decode -> denoise -> VAD -> local faster-whisper."""
    a16 = _decode(data)
    a16 = denoise(a16, denoise_engine)
    return transcribe_array(a16, vad_engine)


def transcribe_bytes_openai(data: bytes, fmt: str = "webm",
                            denoise_engine: str = "none",
                            vad_engine: str = "silero", model: str = None) -> str:
    """Hosted OpenAI transcription. If a server denoiser is selected we decode,
    denoise, and re-encode to WAV before uploading; otherwise the original file
    is sent as-is."""
    global _openai_client
    from openai import OpenAI

    if _openai_client is None:
        _openai_client = OpenAI(api_key=config.OPENAI_API_KEY,
                                base_url=config.OPENAI_BASE_URL)
    model = model or config.OPENAI_STT_MODEL

    if denoise_engine in (None, "none", "webrtc"):
        payload, name = data, f"audio.{fmt}"
    else:
        import soundfile as sf
        a16 = denoise(_decode(data), denoise_engine)
        buf = io.BytesIO()
        sf.write(buf, a16, SR, format="WAV", subtype="PCM_16")
        payload, name = buf.getvalue(), "audio.wav"

    def _call(m):
        f = io.BytesIO(payload)
        f.name = name
        return _openai_client.audio.transcriptions.create(model=m, file=f)

    try:
        resp = _call(model)
    except Exception as e:
        print(f"[STT] OpenAI '{model}' failed ({e}); retrying whisper-1.", flush=True)
        resp = _call("whisper-1")
    return _drop_hallucination((getattr(resp, "text", "") or "").strip())


_DG_CONTENT_TYPE = {"webm": "audio/webm", "ogg": "audio/ogg",
                    "mp4": "audio/mp4", "wav": "audio/wav", "flac": "audio/flac"}


_dg_client = None


def _deepgram_client():
    """A persistent keep-alive HTTP client so we don't re-handshake TLS (and pay
    the multi-second cold-start) on every turn."""
    global _dg_client
    if _dg_client is None:
        import httpx
        _dg_client = httpx.Client(
            base_url="https://api.deepgram.com",
            headers={"Authorization": f"Token {config.DEEPGRAM_API_KEY}"},
            limits=httpx.Limits(max_keepalive_connections=4, keepalive_expiry=300),
            timeout=30.0,
        )
    return _dg_client


def transcribe_bytes_deepgram(data: bytes, fmt: str = "webm",
                              denoise_engine: str = "none",
                              vad_engine: str = "silero", model: str = None) -> str:
    """Transcribe via Deepgram's prerecorded REST API over a persistent
    connection. Deepgram denoises internally, so we skip server-side denoise and
    upload the small compressed file directly (lower latency); if a server
    denoiser IS requested we re-encode to FLAC (lossless, ~half the size of WAV)
    to keep the upload small."""
    if not config.DEEPGRAM_API_KEY:
        raise RuntimeError("DEEPGRAM_API_KEY not set in .env")
    model = model or config.DEEPGRAM_MODEL

    if denoise_engine in (None, "none", "webrtc"):
        payload, ctype = data, _DG_CONTENT_TYPE.get(fmt, "audio/webm")
    else:
        import soundfile as sf
        a16 = denoise(_decode(data), denoise_engine)
        buf = io.BytesIO()
        sf.write(buf, a16, SR, format="FLAC")
        payload, ctype = buf.getvalue(), "audio/flac"

    r = _deepgram_client().post(
        "/v1/listen",
        params={"model": model, "smart_format": "true", "punctuate": "true",
                "language": "en"},
        headers={"Content-Type": ctype},
        content=payload,
    )
    r.raise_for_status()
    j = r.json()
    return _drop_hallucination(
        (j["results"]["channels"][0]["alternatives"][0]["transcript"] or "").strip())


# Legacy raw-PCM path (push-to-talk "Server PCM" mode), kept for completeness.
def transcribe(audio_f32: np.ndarray) -> str:
    return transcribe_array(np.asarray(audio_f32, dtype=np.float32), "silero")
