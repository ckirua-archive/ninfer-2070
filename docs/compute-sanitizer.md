# Compute Sanitizer Runbook

Absorbed from `.llm-drafts/17_compute-sanitizer.md`.

Purpose: memcheck / racecheck gates for `ninfer_bench` on `sm_75`.

## Prerequisites

- CUDA toolkit at `/home/kirua/app/deps/usr/local/cuda-13.1`
- Built `build/ninfer_bench`
- Free VRAM first: `./scripts/free_gpu.sh`

## Commands

```bash
export PATH=/home/kirua/app/deps/usr/local/cuda-13.1/bin:$PATH
export CUDA_HOME=/home/kirua/app/deps/usr/local/cuda-13.1
export LD_LIBRARY_PATH=/home/kirua/app/deps/usr/local/cuda-13.1/lib64:${LD_LIBRARY_PATH:-}

compute-sanitizer --tool memcheck --error-exitcode 1 ./build/ninfer_bench --quick
compute-sanitizer --tool racecheck --error-exitcode 1 ./build/ninfer_bench --quick
```

**Pass:** zero errors, exit code 0.

## Status (2026-09-13)

`compute-sanitizer` was **not** present in this toolkit tree during the feasibility spike, so the sanitizer gate was **SKIPPED**. Performance vs llama.cpp MMVQ/MMQ already forced **NO-GO**.
