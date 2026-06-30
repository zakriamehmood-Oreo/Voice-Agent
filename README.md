# Voice Agent

A local, browser-based voice assistant for testing speech pipelines on a single
GPU. You talk in the browser; speech is transcribed, sent to an OpenAI-compatible
LLM, and the reply is spoken back — all STT/VAD/TTS run locally and open-source.

## Stack

| Stage | Model | Why |
|-------|-------|-----|
| STT (default) | **Browser Web Speech API** (Chrome/Edge) | Native, accurate, real-time; transcribes in the browser and sends only text — no server audio pipeline |
| STT (fallback) | **faster-whisper `small.en`** (CTranslate2, GPU int8_float16) | Fully local option; server-side, with a Silero `vad_filter`. Select "Server (Whisper)" in the UI |
| TTS | **Kokoro v1 82M** (GPU/CPU) | Best quality-to-size ratio, Apache 2.0, ~24 kHz output |
| LLM | **OpenAI-compatible API** | Bring your own GPT key/endpoint; no local LLM |

> The default **Browser** STT uses Chrome/Edge's built-in recognizer (cloud-backed in Chrome) — not local/open-source, but reliable and zero-setup. Switch the **STT** dropdown to **Server (Whisper)** for a fully local pipeline.

Optional TTS fallback: **Piper** (`TTS_MODEL=piper`), near-zero CPU latency, less natural.

## Requirements

- Python 3.10+ (this repo provisions **3.11** via [`uv`](https://docs.astral.sh/uv/))
- NVIDIA GPU + driver for CUDA (Kokoro uses ~0.8 GB VRAM; CPU also works)
- System package `espeak-ng` (Kokoro phonemization) — `sudo apt install espeak-ng`
- **Port 8001** (8000 is used by another service on this box; configurable)
- A microphone, accessed from a **secure context** — `localhost` or HTTPS

## Setup

1. **Get the code** and `cd` into the project directory.
2. **Create the environment and install deps:**
   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh        # if uv isn't installed
   uv venv --python 3.11 .venv
   uv pip install --python .venv/bin/python -r requirements.txt
   # Kokoro's phonemizer needs the small spaCy English model:
   uv pip install --python .venv/bin/python \
     "https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl"
   sudo apt-get install -y espeak-ng libsndfile1
   ```
3. **Fill in `.env`** with your API key (and optional custom base URL/model):
   ```
   OPENAI_API_KEY=sk-...
   OPENAI_BASE_URL=https://api.openai.com/v1
   OPENAI_MODEL=gpt-4o-mini
   ```
4. **Run it:**
   ```bash
   ./start.sh            # serves on http://0.0.0.0:8001  (PORT=8080 ./start.sh to change)
   ```
   Models download automatically on first run (cached under `models/`).

## Usage

- Open **http://localhost:8001** in a browser.
  - On a remote EC2 box, tunnel first so the mic works (secure context):
    `ssh -L 8001:localhost:8001 user@<ec2-ip>` then open `http://localhost:8001`.
- Pick **Hold to Talk** (press and hold the button) or **Click to Talk** (toggle).
  Speak, release/click again, and the assistant transcribes → answers → speaks.
- The transcript pane color-codes your turns and the assistant's.
- **Speech Injections** (collapsible panel): tick markers like `uhh`, `hmm`, `sigh`,
  add a custom one, and choose where they land in the spoken reply:
  - *Start of response* — prepends one marker (`"Uhh, ..."`)
  - *Random in response* — sprinkles markers at sentence boundaries
  - *Disabled* — clean speech
  These let you test how disfluencies sound in the synthesized voice.
- Adjust **TTS voice**, **speed** (0.5×–2×), **LLM model**, and the **system prompt**
  live — changes apply to the next turn. **Clear** resets the conversation.

## VRAM Budget

| Component | Device | Approx. VRAM |
|-----------|--------|--------------|
| faster-whisper `small.en` (STT) | GPU (int8_float16) | ~400 MB |
| Kokoro (TTS) | GPU | ~700–800 MB |
| **Total on GPU** | | **~1.1 GB** |

Measured: the running server holds **~1.1 GB** on the T4, comfortably inside the
~3.6 GB free-VRAM budget. Use a smaller `WHISPER_MODEL` (`base.en`, `tiny.en`)
or set `PREFER_CUDA=0` to move everything to CPU for **0 MB** GPU use.

## Config

**`backend/config.py`** (defaults; several read from `.env`):

- `OPENAI_API_KEY` / `OPENAI_BASE_URL` / `OPENAI_MODEL` — LLM endpoint
- `WHISPER_MODEL` — `tiny.en` | `base.en` | `small.en` | `medium.en` | `distil-small.en`
- `WHISPER_COMPUTE_CUDA` / `WHISPER_COMPUTE_CPU` / `WHISPER_BEAM_SIZE` — STT speed/quality
- `TTS_MODEL` — `kokoro` or `piper`; `TTS_VOICE`, `TTS_SPEED`
- `SYSTEM_PROMPT`, `MAX_HISTORY_TURNS` — conversation behavior
- `PREFER_CUDA` — `1` for GPU, `0` for CPU
- `MIN_SPEECH_MS` — shortest clip sent to STT

**From the UI (per session, no restart):** TTS voice, TTS speed, LLM model,
system prompt, talk mode, **mic gate** (noise threshold), **end-silence** (how long
a pause ends a turn in click-to-talk mode), and all speech-injection settings.

## Project layout

```
backend/   main.py (FastAPI + WebSocket)  config.py  stt.py  tts.py  llm.py
frontend/  index.html (vanilla JS single page)
models/    auto-downloaded weights (HF cache)
start.sh   one-command startup    .env  requirements.txt
```
