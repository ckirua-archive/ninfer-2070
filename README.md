# NInfer-2070 Kernel Feasibility Spike

Standalone **C++20 / CUDA `sm_75`-only** project to decide whether custom fused Q5_K / Q6_K kernels can beat the local llama.cpp Turing paths by ≥10% on the pinned Qwen2.5-Coder-7B Q5_K_M artifact.

## Contract

See [`docs/target-contract.md`](docs/target-contract.md).

- Artifact: `/home/kirua/app/models/Qwen2.5-Coder-7B-Instruct-Q5_K_M.gguf`
- SHA-256: `98266f7c5ada4873f0a4d117e9fd61f374d1b136542a0f613cb63e4535607a89`
- Baseline llama.cpp: `3057bb66` at `/home/kirua/app/llama.cpp`
- Decode baseline = **MMVQ**; prompt baseline = **MMQ**

## Build

```bash
export PATH=/home/kirua/app/deps/usr/local/cuda-13.1/bin:$PATH
export CUDA_HOME=/home/kirua/app/deps/usr/local/cuda-13.1
export LD_LIBRARY_PATH=/home/kirua/app/deps/usr/local/cuda-13.1/lib64:${LD_LIBRARY_PATH:-}
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)
```

Toolchain preflight lives in `cmake/CheckToolchain.cmake`. If `nvcc` is missing, configure fails closed unless you only need CPU tools. See [`docs/bench-runbook.md`](docs/bench-runbook.md) for GPU free/restore and gate commands.

## Targets

| Binary | Role |
| --- | --- |
| `ninfer_gguf_inspect` | Metadata-only GGUF v3 reader + contract check |
| `ninfer_quant_oracle_test` | Q5_K / Q6_K CPU dequant fixtures |
| `ninfer_bench` | Correctness + perf harness (DP4A decode, MMA prompt, baselines) |
| `ninfer_llama_adapter` | Test-only ggml CUDA MMVQ/MMQ timings (llama.cpp `3057bb66`) |

## Provenance

Derived format / quant / kernel ideas from llama.cpp (MIT). See `third_party/PROVENANCE.md`.

## Feasibility

After gates: [`docs/feasibility-report.md`](docs/feasibility-report.md).
