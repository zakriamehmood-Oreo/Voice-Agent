#!/bin/bash
# One-command (re)deploy for the Voice Agent Docker container.
#
#   ./deploy.sh          build + (re)start the container, then tail logs
#   ./deploy.sh --no-logs   build + restart, don't tail
#   ./deploy.sh down     stop & remove the container
#   ./deploy.sh logs     just tail logs
#
# First run also disables the old systemd service (frees port 8001) if present.
# Requires: a rebooted host with a healthy NVIDIA driver (see README/SUMMARY).
set -euo pipefail
cd "$(dirname "$0")"

CMD="${1:-up}"

case "$CMD" in
  down)
    echo "▶ Stopping container..."
    docker compose down
    exit 0
    ;;
  logs)
    docker compose logs -f
    exit 0
    ;;
esac

# --- preflight: warn if the GPU isn't actually usable yet ---
if ! docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 true 2>/dev/null; then
  echo "⚠  GPU not accessible to Docker yet."
  echo "   Usual cause: NVIDIA driver mismatch needing a reboot (host nvidia-smi will confirm)."
  echo "   The container needs the GPU — fix the driver (reboot) before deploying."
  read -r -p "   Continue anyway (it will likely fail)? [y/N] " ans
  [[ "${ans:-N}" =~ ^[Yy]$ ]] || exit 1
fi

# --- free port 8001 from the legacy systemd service, once ---
if systemctl list-unit-files 2>/dev/null | grep -q '^voice-agent\.service'; then
  if systemctl is-active --quiet voice-agent; then
    echo "▶ Disabling legacy systemd service (frees port 8001)..."
    sudo systemctl disable --now voice-agent
  fi
fi

echo "▶ Building image..."
docker compose build

echo "▶ Starting container (restart=unless-stopped → survives reboots)..."
docker compose up -d

echo "▶ Pruning old dangling images..."
docker image prune -f >/dev/null 2>&1 || true

echo "✓ Deployed. Health: docker compose ps"
docker compose ps

if [[ "${1:-}" != "--no-logs" ]]; then
  echo "▶ Tailing logs (Ctrl+C to stop; container keeps running)..."
  docker compose logs -f
fi
