#!/usr/bin/env bash
# Stop infer-server GPU holder if present; leave a restore marker.
set -euo pipefail
MARKER=/tmp/ninfer-2070-infer-server-was-running
rm -f "$MARKER"
if systemctl --user is-active --quiet infer-qwen.service 2>/dev/null; then
  echo "Stopping infer-qwen.service for VRAM..."
  systemctl --user stop infer-qwen.service
  touch "$MARKER"
  sleep 2
fi
nvidia-smi --query-gpu=memory.used,memory.free --format=csv,noheader || true
