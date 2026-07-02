#!/bin/bash
# One-command startup for the Voice Agent.
set -e
cd "$(dirname "$0")"

# Use the project venv (created with: uv venv --python 3.11 .venv)
if [ -d ".venv" ]; then
  source .venv/bin/activate
fi

# HuggingFace caches the STT/TTS weights under ./models on first run.
export HF_HOME="$(pwd)/models/hf"

# faster-whisper (CTranslate2) needs CUDA/cuDNN libs to run on the GPU. Reuse the
# ones shipped with the torch wheel so we don't need a system CUDA install.
if [ -d ".venv" ]; then
  NV=$(.venv/bin/python -c "import os,nvidia; print(os.path.dirname(nvidia.__file__))" 2>/dev/null)
  if [ -n "$NV" ]; then
    export LD_LIBRARY_PATH="$NV/cudnn/lib:$NV/cublas/lib:$NV/cuda_runtime/lib:${LD_LIBRARY_PATH}"
  fi
fi

# Port is configurable; 8000 is taken by another service on this box, so the
# default is 8001. Override with: PORT=8080 ./start.sh
export PORT="${PORT:-8001}"

# TLS: enabled by default if certs/ exists, so the mic works over a public IP
# (getUserMedia requires a secure context — HTTPS or localhost). Disable with
# USE_TLS=0 ./start.sh
CERT="$(pwd)/certs/cert.pem"
KEY="$(pwd)/certs/key.pem"
TLS_ARGS=()
SCHEME="http"
if [ "${USE_TLS:-1}" = "1" ] && [ -f "$CERT" ] && [ -f "$KEY" ]; then
  TLS_ARGS=(--ssl-certfile "$CERT" --ssl-keyfile "$KEY")
  SCHEME="https"
fi

echo "Starting Voice Agent on ${SCHEME}://0.0.0.0:${PORT} ..."
cd backend
# --reload (file watcher) by default for local dev; set RELOAD=0 for the
# systemd service so it runs a single stable worker.
ARGS=(main:app --host 0.0.0.0 --port "${PORT}")
[ "${RELOAD:-1}" = "1" ] && ARGS+=(--reload)
ARGS+=("${TLS_ARGS[@]}")
exec uvicorn "${ARGS[@]}"
