"""FastAPI server: serves the UI and runs the voice pipeline over a WebSocket.

Pipeline per turn:  client PCM (noise-gated + turn-detected in the browser)
-> faster-whisper STT (with Silero vad_filter) -> OpenAI-compatible LLM
(streamed by sentence) -> Kokoro TTS -> audio back.

Turn boundaries are decided by the client (button release, or client-side
silence detection in click-to-talk mode); the server processes a turn only on
an explicit `end` message. Blocking model inference runs in worker threads so
the event loop stays free.
"""
import asyncio
import json
import os
import secrets
import time

import numpy as np
from fastapi import Depends, FastAPI, Header, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

import config
import llm
import stt
import tts

_FRONTEND = os.path.join(os.path.dirname(os.path.dirname(__file__)), "frontend")

app = FastAPI(title="Voice Agent")
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"],
)


@app.on_event("startup")
def _startup():
    import torch
    dev = "cuda" if (config.PREFER_CUDA and torch.cuda.is_available()) else "cpu"
    print(f"[BOOT] Device: {dev} | STT={config.WHISPER_MODEL} TTS={config.TTS_MODEL}")
    stt.load()
    tts.load()
    port = os.getenv("PORT", "8001")
    print(f"[BOOT] All models loaded. Open http://localhost:{port}")


@app.get("/")
def index():
    return FileResponse(os.path.join(_FRONTEND, "index.html"))


# Serve frontend assets (e.g. Krisp SDK bundle + WASM/model files) from the same
# origin — needed for the client-side Krisp integration.
app.mount("/static", StaticFiles(directory=_FRONTEND), name="static")


@app.get("/voices")
def voices():
    return {"voices": config.KOKORO_VOICES,
            "deepgram_voices": config.DEEPGRAM_AURA_VOICES}


def require_auth(authorization: str = Header(None)):
    """Bearer-token auth for REST endpoints. Constant-time compare."""
    token = config.API_AUTH_TOKEN
    if not token:
        raise HTTPException(status_code=503,
                            detail="API auth not configured (set API_AUTH_TOKEN in .env)")
    expected = f"Bearer {token}"
    if not authorization or not secrets.compare_digest(authorization, expected):
        raise HTTPException(status_code=401, detail="Missing or invalid bearer token")


@app.post("/tts", dependencies=[Depends(require_auth)])
async def tts_endpoint(req: Request):
    """Kokoro text-to-speech. Auth: `Authorization: Bearer <API_AUTH_TOKEN>`.

    Body JSON: {"text": "...", "voice": "af_heart", "speed": 1.0}
    Returns 24kHz mono WAV audio (audio/wav).
    """
    try:
        body = await req.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Body must be JSON")
    text = (body.get("text") or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="'text' is required")
    if len(text) > 5000:
        raise HTTPException(status_code=413, detail="'text' too long (max 5000 chars)")
    voice = body.get("voice") or config.TTS_VOICE
    try:
        speed = float(body.get("speed", config.TTS_SPEED))
    except (TypeError, ValueError):
        raise HTTPException(status_code=400, detail="'speed' must be a number")
    speed = max(0.5, min(speed, 2.0))
    try:
        wav = await asyncio.to_thread(
            tts.synthesize, text, voice, speed, None, "disabled", "kokoro")
    except Exception as e:
        print(f"[TTS-API] error: {e}", flush=True)
        raise HTTPException(status_code=500, detail=f"synthesis failed: {e}")
    if not wav:
        raise HTTPException(status_code=500, detail="empty audio")
    return Response(content=wav, media_type="audio/wav",
                    headers={"Content-Disposition": 'inline; filename="tts.wav"'})


@app.post("/realtime/token")
async def realtime_token(req: Request):
    """Mint a short-lived (≈1 min) ephemeral client secret for the OpenAI Realtime
    API. The browser uses it to open a WebRTC session directly with OpenAI — our
    standard API key never leaves the server."""
    import httpx
    if not config.OPENAI_API_KEY:
        return JSONResponse({"error": "OPENAI_API_KEY not set"}, status_code=400)
    try:
        body = await req.json()
    except Exception:
        body = {}
    session = {
        "type": "realtime",
        "model": body.get("model") or config.OPENAI_REALTIME_MODEL,
        "instructions": body.get("instructions") or config.SYSTEM_PROMPT,
        "audio": {"output": {"voice": body.get("voice") or config.OPENAI_REALTIME_VOICE}},
    }
    async with httpx.AsyncClient(timeout=20.0) as client:
        r = await client.post(
            "https://api.openai.com/v1/realtime/client_secrets",
            headers={"Authorization": f"Bearer {config.OPENAI_API_KEY}",
                     "Content-Type": "application/json"},
            json={"session": session},
        )
    print(f"[REALTIME] token mint -> {r.status_code}", flush=True)
    return JSONResponse(r.json(), status_code=r.status_code)


@app.get("/last_turn.wav")
def last_turn():
    """Debug: play back exactly what the server received for the last turn
    (16kHz, post-resample). Open this URL after speaking to verify the mic."""
    path = os.path.join(config.MODELS_DIR, "last_turn.wav")
    if os.path.exists(path):
        return FileResponse(path, media_type="audio/wav")
    return {"error": "no turn captured yet"}


class Session:
    """Per-connection mutable state."""

    def __init__(self):
        self.voice = config.TTS_VOICE
        self.speed = config.TTS_SPEED
        self.markers = []
        self.marker_position = "disabled"
        self.system_prompt = config.SYSTEM_PROMPT
        self.model = config.OPENAI_MODEL
        self.denoise_engine = config.NOISE_SUPPRESSION
        self.vad_engine = config.VAD_ENGINE
        self.tts_engine = config.TTS_ENGINE
        self.history = []                 # [{role, content}, ...]
        self.pcm = bytearray()            # raw int16 PCM at input_rate, current turn
        self.input_rate = config.STT_SAMPLE_RATE  # client's actual capture rate
        self.filebuf = bytearray()        # complete audio file (blob STT modes)
        self.blob_format = "webm"
        self.blob_engine = "local"        # "local" (faster-whisper) | "openai"
        self.receiving_blob = False
        self.gen = 0                      # turn generation; bumping aborts the running response
        # --- live streaming transcription (call mode) ---
        self.live_active = False
        self.live_buf = bytearray()
        self.live_format = "webm"
        self.live_engine = "local"
        self.live_turn = 0                # increments per turn; stale interims are dropped
        self.last_interim = 0.0
        self.interim_busy = False
        # --- Deepgram streaming (call mode, engine=deepgram) ---
        self.dg_ws = None                 # websocket to Deepgram
        self.dg_reader = None             # background reader task
        self.dg_active = False
        self.dg_utt = []                  # finalized segments of the in-progress utterance
        self.dg_rate = 48000

    def bump_gen(self) -> int:
        self.gen += 1
        return self.gen

    def apply_config(self, msg: dict):
        self.voice = msg.get("voice", self.voice)
        self.speed = float(msg.get("speed", self.speed))
        self.markers = msg.get("markers", self.markers)
        self.marker_position = msg.get("marker_position", self.marker_position)
        self.system_prompt = msg.get("system_prompt", self.system_prompt)
        self.model = msg.get("model", self.model)
        self.denoise_engine = msg.get("denoise", self.denoise_engine)
        self.vad_engine = msg.get("vad", self.vad_engine)
        self.tts_engine = msg.get("tts_engine", self.tts_engine)
        if msg.get("input_rate"):
            self.input_rate = int(msg["input_rate"])

    def take_audio(self) -> np.ndarray:
        """Decode the buffered turn and resample to 16kHz with a proper
        anti-aliased resampler (soxr). The client sends raw native-rate PCM."""
        audio = np.frombuffer(bytes(self.pcm), dtype=np.int16).astype(np.float32) / 32768.0
        self.pcm = bytearray()
        if audio.size and self.input_rate != config.STT_SAMPLE_RATE:
            import soxr
            audio = soxr.resample(audio, self.input_rate, config.STT_SAMPLE_RATE)
        return audio


async def _send_json(ws, **kw):
    await ws.send_text(json.dumps(kw))


async def _status(ws, state):
    await _send_json(ws, type="status", state=state)


async def _run(coro):
    """Wrapper for background tasks so exceptions are logged, not swallowed."""
    try:
        await coro
    except Exception as e:
        print(f"[TASK] error: {e}", flush=True)


def _stt_fn(engine: str):
    """Map a blob STT engine name to its transcription function."""
    return {
        "openai": stt.transcribe_bytes_openai,
        "deepgram": stt.transcribe_bytes_deepgram,
    }.get(engine, stt.transcribe_bytes_local)


# ----------------------------- Deepgram live streaming -----------------------
async def dg_open(ws: WebSocket, sess: Session, sample_rate: int,
                  model: str = None, endpointing_ms: int = None):
    """Open a streaming connection to Deepgram. Deepgram handles interim results,
    endpointing (turn detection), and is noise-robust — so no server denoise/VAD
    or local interim is used on this path. `model` and `endpointing_ms` are
    settable per call from the UI."""
    import urllib.parse
    import websockets

    if not config.DEEPGRAM_API_KEY:
        await _send_json(ws, type="error", text="DEEPGRAM_API_KEY not set in .env")
        return
    model = model or config.DEEPGRAM_MODEL
    ep = int(endpointing_ms) if endpointing_ms else config.DG_ENDPOINTING_MS
    ep = max(100, min(ep, 5000))
    utt = max(1000, ep)  # utterance_end_ms must be >= 1000 and >= endpointing
    print(f"[DG-STREAM] model={model} endpointing={ep}ms", flush=True)
    params = {
        "model": model, "language": "en", "encoding": "linear16",
        "sample_rate": str(sample_rate), "channels": "1", "interim_results": "true",
        "smart_format": "true", "punctuate": "true",
        "endpointing": str(ep),
        "utterance_end_ms": str(utt), "vad_events": "true",
    }
    url = "wss://api.deepgram.com/v1/listen?" + urllib.parse.urlencode(params)
    sess.dg_utt = []
    sess.dg_ws = await websockets.connect(
        url, additional_headers={"Authorization": f"Token {config.DEEPGRAM_API_KEY}"},
        max_size=None,
    )
    sess.dg_active = True
    sess.dg_reader = asyncio.create_task(_run(dg_reader(ws, sess)))
    print(f"[DG-STREAM] connected (sample_rate={sample_rate})", flush=True)


async def dg_reader(ws: WebSocket, sess: Session):
    """Consume Deepgram messages: push interim partials, and finalize a turn on
    Deepgram's endpoint (speech_final / UtteranceEnd)."""
    dg = sess.dg_ws
    try:
        async for raw in dg:
            m = json.loads(raw)
            t = m.get("type")
            if t == "Results":
                alt = m["channel"]["alternatives"][0]
                txt = (alt.get("transcript") or "").strip()
                if m.get("is_final"):
                    if txt:
                        sess.dg_utt.append(txt)
                    interim = ""
                else:
                    interim = txt
                view = " ".join(sess.dg_utt + ([interim] if interim else [])).strip()
                if view:
                    await _send_json(ws, type="partial_transcript", text=view)
                if m.get("speech_final"):
                    await _dg_finalize(ws, sess)
            elif t == "UtteranceEnd":
                await _dg_finalize(ws, sess)
    except Exception as e:
        print(f"[DG-STREAM] reader ended: {e}", flush=True)
    finally:
        sess.dg_active = False


async def _dg_finalize(ws: WebSocket, sess: Session):
    transcript = " ".join(sess.dg_utt).strip()
    sess.dg_utt = []
    if not transcript:
        return
    print(f"[DG-STREAM] utterance: {transcript!r}", flush=True)
    my_gen = sess.bump_gen()
    # respond in the background so the reader keeps consuming Deepgram messages
    asyncio.create_task(_run(respond(ws, sess, transcript, my_gen)))


async def dg_close(sess: Session):
    sess.dg_active = False
    if sess.dg_ws is not None:
        try:
            await sess.dg_ws.send(json.dumps({"type": "CloseStream"}))
        except Exception:
            pass
        try:
            await sess.dg_ws.close()
        except Exception:
            pass
    sess.dg_ws = None
    if sess.dg_reader is not None:
        sess.dg_reader.cancel()
        sess.dg_reader = None


import re as _re
_SENT_SPLIT = _re.compile(r"(?<=[.!?])\s+|\n+")


async def read_text(ws: WebSocket, sess: Session, text: str, my_gen: int,
                    voice: str = None, engine: str = None, quiet: bool = False):
    """Read arbitrary text aloud, split into sentences so playback starts fast and
    pauses fall naturally. `voice`/`engine` override the session defaults (used by
    the demo to narrate the user's lines in a different voice). `quiet` sends audio
    only (no assistant-text messages). Cancellable via `cancel`."""
    text = (text or "").strip()
    if not text:
        await _status(ws, "idle")
        return
    voice = voice or sess.voice
    engine = engine or sess.tts_engine
    sentences = [s.strip() for s in _SENT_SPLIT.split(text) if s and s.strip()]
    print(f"[READ] {len(sentences)} sentence(s), engine={engine} voice={voice} "
          f"quiet={quiet}", flush=True)
    await _status(ws, "speaking")
    for s in sentences:
        if sess.gen != my_gen:            # a new turn / cancel interrupted us
            return
        if not quiet:
            await _send_json(ws, type="response", text=s, partial=True)
        wav = await asyncio.to_thread(
            tts.synthesize, s, voice, sess.speed, None, "disabled", engine)
        if sess.gen != my_gen:
            return
        if wav:
            await ws.send_bytes(wav)
    if sess.gen == my_gen:
        await _status(ws, "idle")


async def process_turn(ws: WebSocket, sess: Session, my_gen: int):
    """Server-side STT path: transcribe the buffered audio, then respond."""
    audio = sess.take_audio()
    await _status(ws, "processing")

    # --- diagnostics: what did the server actually receive? ---
    dur = audio.size / config.STT_SAMPLE_RATE
    rms = float(np.sqrt(np.mean(audio ** 2))) if audio.size else 0.0
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    print(f"[TURN] in_rate={sess.input_rate}  audio: {dur:.2f}s  samples={audio.size}  "
          f"rms={rms:.4f}  peak={peak:.3f}", flush=True)
    if config.SAVE_LAST_TURN and audio.size:
        try:
            import soundfile as sf
            sf.write(os.path.join(config.MODELS_DIR, "last_turn.wav"),
                     audio, config.STT_SAMPLE_RATE, subtype="PCM_16")
        except Exception as e:
            print(f"[TURN] save failed: {e}", flush=True)

    transcript = await asyncio.to_thread(stt.transcribe, audio)
    print(f"[STT] transcript: {transcript!r}", flush=True)
    if sess.gen != my_gen:
        return
    if not transcript:
        await _send_json(ws, type="status", state="no_speech")
        await _status(ws, "idle")
        return
    await respond(ws, sess, transcript, my_gen)


async def process_blob_turn(ws: WebSocket, sess: Session, my_gen: int):
    """A complete recorded audio file (MediaRecorder) was streamed in. Transcribe
    it with the selected engine — local faster-whisper (free) or OpenAI (paid) —
    then respond."""
    data = bytes(sess.filebuf)
    sess.filebuf = bytearray()
    engine = sess.blob_engine
    await _status(ws, "processing")
    print(f"[{engine.upper()}-STT] received {len(data)} bytes ({sess.blob_format})", flush=True)
    if len(data) < 1200:                # too small to contain speech
        await _send_json(ws, type="status", state="no_speech")
        await _status(ws, "idle")
        return
    if config.SAVE_LAST_TURN:
        try:
            with open(os.path.join(config.MODELS_DIR, "last_turn." + sess.blob_format), "wb") as f:
                f.write(data)
        except Exception:
            pass
    fn = _stt_fn(engine)
    try:
        transcript = await asyncio.to_thread(
            fn, data, sess.blob_format, sess.denoise_engine, sess.vad_engine)
    except Exception as e:
        await _send_json(ws, type="error", text=f"STT failed: {e}")
        await _status(ws, "idle")
        return
    print(f"[{engine.upper()}-STT] transcript: {transcript!r}", flush=True)
    if sess.gen != my_gen:
        return
    if not transcript:
        await _send_json(ws, type="status", state="no_speech")
        await _status(ws, "idle")
        return
    await respond(ws, sess, transcript, my_gen)


async def live_interim(ws: WebSocket, sess: Session, my_turn: int):
    """Transcribe the audio accumulated so far for the current live turn and push
    a partial transcript to the client. Always uses the fast local model (free),
    even when the final transcription uses OpenAI."""
    sess.interim_busy = True
    try:
        data = bytes(sess.live_buf)
        if len(data) < 1500:
            return
        text = await asyncio.to_thread(
            stt.transcribe_bytes_local, data, sess.live_format,
            sess.denoise_engine, sess.vad_engine)
        if text and sess.live_turn == my_turn:   # still the same turn
            await _send_json(ws, type="partial_transcript", text=text)
    except Exception as e:
        print(f"[LIVE] interim error: {e}", flush=True)
    finally:
        sess.interim_busy = False


async def finalize_live(ws: WebSocket, sess: Session, data: bytes, fmt: str,
                        engine: str, my_gen: int):
    """End of a live turn: transcribe the full utterance and run the reply."""
    await _status(ws, "processing")
    if len(data) < 1500:
        await _send_json(ws, type="status", state="no_speech")
        if sess.gen == my_gen:
            await _status(ws, "idle")
        return
    if config.SAVE_LAST_TURN:
        try:
            with open(os.path.join(config.MODELS_DIR, "last_turn." + fmt), "wb") as f:
                f.write(data)
        except Exception:
            pass
    fn = _stt_fn(engine)
    try:
        transcript = await asyncio.to_thread(
            fn, data, fmt, sess.denoise_engine, sess.vad_engine)
    except Exception as e:
        await _send_json(ws, type="error", text=f"STT failed: {e}")
        if sess.gen == my_gen:
            await _status(ws, "idle")
        return
    print(f"[LIVE-{engine.upper()}] final: {transcript!r}", flush=True)
    if sess.gen != my_gen:
        return
    if not transcript:
        await _send_json(ws, type="status", state="no_speech")
        await _status(ws, "idle")
        return
    await respond(ws, sess, transcript, my_gen)


async def respond(ws: WebSocket, sess: Session, transcript: str, my_gen: int):
    """Given a user transcript, stream the LLM response sentence-by-sentence and
    synthesize each with TTS. Aborts immediately if `sess.gen` advances past
    `my_gen` (a new turn started, or the user barged in and sent `cancel`)."""
    transcript = (transcript or "").strip()
    if not transcript:
        if sess.gen == my_gen:
            await _status(ws, "idle")
        return
    await _send_json(ws, type="transcript", text=transcript)

    # Stream LLM sentences via a thread -> asyncio queue.
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue = asyncio.Queue()

    def produce():
        try:
            for s in llm.stream_sentences(
                transcript, sess.history, sess.system_prompt, sess.model
            ):
                loop.call_soon_threadsafe(queue.put_nowait, s)
        except Exception as e:  # surface API errors to the client
            loop.call_soon_threadsafe(queue.put_nowait, {"error": str(e)})
        finally:
            loop.call_soon_threadsafe(queue.put_nowait, None)

    loop.run_in_executor(None, produce)

    await _status(ws, "speaking")
    full_response = []
    idx = 0
    aborted = False
    while True:
        item = await queue.get()
        if item is None:
            break
        if sess.gen != my_gen:        # interrupted (barge-in / new turn)
            aborted = True
            break
        if isinstance(item, dict) and "error" in item:
            await _send_json(ws, type="error", text=item["error"])
            break
        sentence = item
        full_response.append(sentence)
        await _send_json(ws, type="response", text=sentence, partial=True)
        # marker position: only first sentence gets "start"; "random" applies always
        pos = sess.marker_position
        if idx > 0 and pos == "start":
            pos = "disabled"
        wav = await asyncio.to_thread(
            tts.synthesize, sentence, sess.voice, sess.speed, sess.markers, pos,
            sess.tts_engine,
        )
        if sess.gen != my_gen:        # interrupted during synthesis
            aborted = True
            break
        if wav:
            await ws.send_bytes(wav)
        idx += 1

    response_text = " ".join(full_response).strip()
    if response_text:
        sess.history.append({"role": "user", "content": transcript})
        sess.history.append({"role": "assistant", "content": response_text})
    if not aborted and sess.gen == my_gen:
        if response_text:
            await _send_json(ws, type="response", text=response_text, partial=False)
        await _status(ws, "idle")


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()
    sess = Session()
    await _status(ws, "idle")
    try:
        while True:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                break

            if msg.get("bytes") is not None:
                if sess.dg_active and sess.dg_ws is not None:
                    # Deepgram streaming: relay raw PCM straight to Deepgram
                    try:
                        await sess.dg_ws.send(msg["bytes"])
                    except Exception:
                        pass
                elif sess.live_active:
                    # streaming call turn: accumulate and transcribe incrementally
                    sess.live_buf.extend(msg["bytes"])
                    now = time.monotonic()
                    if (not sess.interim_busy
                            and now - sess.last_interim >= config.LIVE_INTERIM_INTERVAL):
                        sess.last_interim = now
                        asyncio.create_task(_run(live_interim(ws, sess, sess.live_turn)))
                elif sess.receiving_blob:
                    # complete encoded audio file (push-to-talk blob STT mode)
                    sess.filebuf.extend(msg["bytes"])
                else:
                    # raw int16 PCM at the client's native rate (legacy Whisper mode)
                    sess.pcm.extend(msg["bytes"])
                continue

            text = msg.get("text")
            if not text:
                continue
            data = json.loads(text)
            mtype = data.get("type")
            if mtype == "config":
                sess.apply_config(data)
            elif mtype == "start":
                if data.get("input_rate"):
                    sess.input_rate = int(data["input_rate"])
                sess.take_audio()  # clear any stale buffer
                await _status(ws, "listening")
            elif mtype == "end":
                # push-to-talk release: process whatever we have
                if len(sess.pcm) > 0:
                    asyncio.create_task(_run(process_turn(ws, sess, sess.bump_gen())))
                else:
                    await _status(ws, "idle")
            elif mtype == "text_turn":
                # browser-side STT (Web Speech API): transcript arrives as text,
                # skip server STT entirely and go straight to the LLM + TTS.
                print(f"[BROWSER-STT] transcript: {data.get('text','')!r}", flush=True)
                my_gen = sess.bump_gen()
                await _status(ws, "processing")
                asyncio.create_task(_run(respond(ws, sess, data.get("text", ""), my_gen)))
            elif mtype == "read":
                # read arbitrary pasted/uploaded text aloud (no LLM), TTS only
                my_gen = sess.bump_gen()
                asyncio.create_task(_run(read_text(
                    ws, sess, data.get("text", ""), my_gen,
                    data.get("voice"), data.get("engine"), data.get("quiet", False))))
            elif mtype == "audio_blob":
                # blob STT mode: a complete recorded file is about to stream in.
                sess.receiving_blob = True
                sess.filebuf = bytearray()
                sess.blob_format = data.get("format", "webm")
                sess.blob_engine = data.get("engine", "local")
                await _status(ws, "listening")
            elif mtype == "audio_done":
                sess.receiving_blob = False
                # Run as a background task so the receive loop stays free to
                # process a `cancel` (barge-in) while we transcribe/respond.
                asyncio.create_task(_run(process_blob_turn(ws, sess, sess.bump_gen())))
            elif mtype == "turn_start":
                # call mode: a streaming turn begins; chunks arrive as binary and
                # we transcribe incrementally for live partial transcripts.
                sess.live_active = True
                sess.live_buf = bytearray()
                sess.live_turn += 1
                sess.last_interim = time.monotonic()
                sess.live_format = data.get("format", "webm")
                sess.live_engine = data.get("engine", "local")
                await _status(ws, "listening")
            elif mtype == "turn_end":
                sess.live_active = False
                live_data = bytes(sess.live_buf)
                sess.live_buf = bytearray()
                if data.get("had_speech", True):
                    asyncio.create_task(_run(finalize_live(
                        ws, sess, live_data, sess.live_format, sess.live_engine,
                        sess.bump_gen())))
            elif mtype == "dg_start":
                # begin a Deepgram live-streaming session (whole call)
                sess.dg_rate = int(data.get("sample_rate", 48000))
                await dg_open(ws, sess, sess.dg_rate,
                              data.get("model"), data.get("endpointing"))
                await _status(ws, "listening")
            elif mtype == "dg_stop":
                await dg_close(sess)
                await _status(ws, "idle")
            elif mtype == "cancel":
                # barge-in: invalidate the running response so it stops sending TTS
                sess.bump_gen()
                await _status(ws, "listening")
            elif mtype == "clear":
                sess.history = []
            elif mtype == "ping":
                await _send_json(ws, type="pong")
    except WebSocketDisconnect:
        pass
    except Exception as e:
        print(f"[WS] error: {e}")
    finally:
        await dg_close(sess)
