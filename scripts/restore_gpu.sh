#!/usr/bin/env bash
set -euo pipefail
MARKER=/tmp/ninfer-2070-infer-server-was-running
if [[ -f "$MARKER" ]]; then
  echo "Restarting infer-qwen.service..."
  systemctl --user start infer-qwen.service
  rm -f "$MARKER"
fi
