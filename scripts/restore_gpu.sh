#!/usr/bin/env bash
set -euo pipefail
MARKER=/tmp/ninfer-2070-gpu-unit-was-running
if [[ -f "$MARKER" ]]; then
  UNIT=$(head -n1 "$MARKER")
  if [[ -n "$UNIT" ]]; then
    echo "Restarting $UNIT..."
    systemctl --user start "$UNIT"
  fi
  rm -f "$MARKER"
fi
