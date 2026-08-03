"""Central configuration for the voice agent.

Values are loaded from environment (.env) where relevant, with sane defaults.
Anything here can be overridden per-session from the UI via the WebSocket
`config` message (voice, speed, markers, system prompt, model).
"""
import os

from dotenv import load_dotenv

# Load .env from project root (one level up from backend/)
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(_ROOT, ".env"))

# --- LLM (OpenAI-compatible) ---
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")

# Bearer token protecting the REST endpoints (e.g. POST /tts). Set in .env.
API_AUTH_TOKEN = os.getenv("API_AUTH_TOKEN", "")
# Hosted speech-to-text (used by the default "OpenAI" STT mode). Falls back to
# whisper-1 automatically if the primary model is unavailable.
OPENAI_STT_MODEL = os.getenv("OPENAI_STT_MODEL", "gpt-4o-transcribe")

# Deepgram STT (used by the "Deepgram" STT mode).
DEEPGRAM_API_KEY = os.getenv("DEEPGRAM_API_KEY", "")
DEEPGRAM_MODEL = os.getenv("DEEPGRAM_MODEL", "nova-3")

# OpenAI Realtime API — full speech-to-speech voice agent (one model does STT +
# LLM + TTS, native turn-taking + interruption). Browser connects via WebRTC.
OPENAI_REALTIME_MODEL = os.getenv("OPENAI_REALTIME_MODEL", "gpt-realtime")
OPENAI_REALTIME_VOICE = os.getenv("OPENAI_REALTIME_VOICE", "marin")
# Silence (ms) before Deepgram ends a turn. Higher = fewer mid-sentence cutoffs
# (at the cost of a bit more end-of-turn latency).
DG_ENDPOINTING_MS = int(os.getenv("DG_ENDPOINTING_MS", "700"))

# --- STT (faster-whisper / CTranslate2) ---
# Model size: tiny.en | base.en | small.en | medium.en | distil-small.en ...
# small.en is the accuracy/VRAM sweet spot on the T4 (~0.6 GB).
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "large-v3-turbo")
WHISPER_COMPUTE_CUDA = os.getenv("WHISPER_COMPUTE_CUDA", "int8_float16")
WHISPER_COMPUTE_CPU = os.getenv("WHISPER_COMPUTE_CPU", "int8")
WHISPER_BEAM_SIZE = int(os.getenv("WHISPER_BEAM_SIZE", "5"))

# Noise suppression: none | webrtc (browser) | rnnoise | deepfilternet
NOISE_SUPPRESSION = os.getenv("NOISE_SUPPRESSION", "deepfilternet")
# Voice activity detection used to drop non-speech: silero | webrtc
VAD_ENGINE = os.getenv("VAD_ENGINE", "silero")
# Kept for the /voices-style UI label; not a real Moonshine switch anymore.
STT_MODEL = WHISPER_MODEL

MODELS_DIR = os.path.join(_ROOT, "models")
# Debug: write each received turn to models/last_turn.wav so you can play it back.
SAVE_LAST_TURN = os.getenv("SAVE_LAST_TURN", "1") == "1"

# --- TTS (Kokoro / Piper) ---
TTS_MODEL = os.getenv("TTS_MODEL", "kokoro")   # "kokoro" | "piper"
TTS_ENGINE = os.getenv("TTS_ENGINE", "kokoro") # "kokoro" | "deepgram"
TTS_VOICE = os.getenv("TTS_VOICE", "af_heart")
TTS_SPEED = float(os.getenv("TTS_SPEED", "1.0"))
TTS_SAMPLE_RATE = 24000

# Deepgram Aura TTS (cloud, reuses DEEPGRAM_API_KEY). Voice == model name.
DEEPGRAM_TTS_MODEL = os.getenv("DEEPGRAM_TTS_MODEL", "aura-2-thalia-en")
DEEPGRAM_AURA_VOICES = [
    "aura-2-thalia-en", "aura-2-andromeda-en", "aura-2-helena-en",
    "aura-2-apollo-en", "aura-2-arcas-en", "aura-2-aries-en",
    "aura-2-atlas-en", "aura-2-hera-en", "aura-2-orion-en", "aura-2-zeus-en",
    "aura-asteria-en", "aura-luna-en", "aura-orion-en", "aura-athena-en",
]

# --- VAD (Silero) ---
VAD_THRESHOLD = float(os.getenv("VAD_THRESHOLD", "0.5"))
VAD_SILENCE_DURATION_MS = int(os.getenv("VAD_SILENCE_DURATION_MS", "700"))

# --- Audio ---
STT_SAMPLE_RATE = 16000          # Moonshine + Silero expect 16kHz mono
MIN_SPEECH_MS = 300              # ignore utterances shorter than this
LIVE_INTERIM_INTERVAL = float(os.getenv("LIVE_INTERIM_INTERVAL", "1.0"))  # secs between partial transcripts

# --- Conversation ---
SYSTEM_PROMPT = os.getenv(
    "SYSTEM_PROMPT",
    "You are a helpful voice assistant. Keep responses concise and conversational.",
)
MAX_HISTORY_TURNS = 10           # user+assistant pairs kept for context

# --- Device ---
# Resolved at runtime in each module; "cuda" if available else "cpu".
PREFER_CUDA = os.getenv("PREFER_CUDA", "1") == "1"

# Available Kokoro voices exposed to the UI dropdown.
KOKORO_VOICES = [
    "af_heart", "af_bella", "af_nicole", "af_sarah", "af_sky",
    "am_adam", "am_michael", "bf_emma", "bf_isabella", "bm_george", "bm_lewis",
]
