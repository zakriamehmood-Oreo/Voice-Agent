# Voice Agent — GPU-enabled container.
# Runs on any host with the NVIDIA Container Toolkit (`--gpus all` / CDI).
# torch's cu124 wheels bundle the CUDA libs, so no CUDA base image is needed —
# we just put those libs on LD_LIBRARY_PATH (for ctranslate2 / faster-whisper).
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/root/.cache/huggingface \
    PORT=8001 \
    RELOAD=0

# System deps: espeak-ng (Kokoro G2P), libsndfile (soundfile),
# build tools (webrtcvad C ext), ffmpeg libs pulled in by PyAV wheels.
RUN apt-get update && apt-get install -y --no-install-recommends \
      espeak-ng libsndfile1 build-essential ca-certificates curl git && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

# 1) CUDA-enabled torch first (bundles CUDA libs). Bare torch/torchaudio in
#    requirements.txt are then already satisfied and won't be downgraded to CPU.
RUN pip install torch==2.6.0 torchaudio==2.6.0 \
      --index-url https://download.pytorch.org/whl/cu124

# 2) App dependencies
COPY requirements.txt .
RUN pip install -r requirements.txt
# 3) spaCy English model needed by Kokoro's phonemizer
RUN pip install "https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl"

# 4) App code (frontend incl. vendored RNNoise/Krisp assets)
COPY backend/ backend/
COPY frontend/ frontend/

# Expose torch's bundled CUDA/cuDNN libs to ctranslate2 (faster-whisper on GPU)
ENV NV=/usr/local/lib/python3.11/site-packages/nvidia
ENV LD_LIBRARY_PATH=$NV/cudnn/lib:$NV/cublas/lib:$NV/cuda_runtime/lib

EXPOSE 8001

# TLS if certs are mounted at /certs (they should be), else plain HTTP.
CMD ["sh", "-c", "cd /app/backend && exec uvicorn main:app --host 0.0.0.0 --port ${PORT:-8001} $([ -f /certs/cert.pem ] && echo --ssl-certfile /certs/cert.pem --ssl-keyfile /certs/key.pem)"]
