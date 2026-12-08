# NInfer-2070 Bench Runbook

## Free GPU (optional)

If another user systemd unit holds VRAM:

```bash
export NINFER_GPU_UNIT=your-llm.service   # optional
./scripts/free_gpu.sh
```

Restore afterwards:

```bash
./scripts/restore_gpu.sh
```

## Build (Release)

```bash
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"

cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DNINFER_LLAMA_ROOT=/path/to/llama.cpp   # optional
cmake --build build -j"$(nproc)"
```

`ninfer_llama_adapter` links ggml-cuda and needs toolkit libs on `LD_LIBRARY_PATH` / RPATH.

## Run gates

```bash
export NINFER_GGUF=/path/to/Qwen2.5-Coder-7B-Instruct-Q5_K_M.gguf

./build/ninfer_quant_oracle_test --skip-artifact   # CPU oracles only
./scripts/gen_manifest.sh --path "$NINFER_GGUF"
./build/ninfer_bench --quick          # or omit --quick for full shapes
./build/ninfer_llama_adapter --quick  # real ggml CUDA MMVQ/MMQ timings (authoritative)
```

Plan GO requires beating **llama.cpp** MMVQ/MMQ, not the in-tree surrogate baselines in `ninfer_bench`.

## Labeling

- Decode baseline = **MMVQ**
- Prompt / verification baseline = **MMQ**
- Never label decode as MMQ

## GO criteria

See [`feasibility-report.md`](./feasibility-report.md) — this spike did **not** clear GO.
