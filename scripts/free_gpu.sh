#!/usr/bin/env bash
# Optionally stop a user systemd unit that holds the GPU; leave a restore marker.
set -euo pipefail
MARKER=/tmp/ninfer-2070-gpu-unit-was-running
UNIT="${NINFER_GPU_UNIT:-}"
rm -f "$MARKER"
if [[ -n "$UNIT" ]] && systemctl --user is-active --quiet "$UNIT" 2>/dev/null; then
  echo "Stopping $UNIT for VRAM..."
  systemctl --user stop "$UNIT"
  printf '%s\n' "$UNIT" >"$MARKER"
  sleep 2
fi
nvidia-smi --query-gpu=memory.used,memory.free --format=csv,noheader || true
