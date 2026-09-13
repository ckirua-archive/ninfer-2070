#!/usr/bin/env bash
# Generate deterministic GGUF tensor manifest for the pinned artifact.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BUILD="${ROOT}/build"
OUT="${ROOT}/artifacts/tensor_manifest.tsv"
mkdir -p "${ROOT}/artifacts"
if [[ ! -x "${BUILD}/ninfer_gguf_inspect" ]]; then
  cmake -S "${ROOT}" -B "${BUILD}" -DNINFER_BUILD_CUDA=OFF
  cmake --build "${BUILD}" -j"$(nproc)" --target ninfer_gguf_inspect
fi
"${BUILD}/ninfer_gguf_inspect" --manifest "${OUT}" "$@"
echo "Wrote ${OUT}"
