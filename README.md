# NInfer-2070 — PARKED knowledge archive

> **PARKED.** No full runtime, no further GEMM races, no KV-pager revival.
> See [`docs/PARKED.md`](docs/PARKED.md).

Standalone **C++20 / CUDA `sm_75`-only** spike that asked whether custom fused Q5_K / Q6_K kernels can beat local llama.cpp Turing paths by ≥10% on the pinned Qwen2.5-Coder-7B Q5_K_M artifact.

**Answer: NO-GO.** Authoritative adapter vs ggml CUDA MMVQ/MMQ lost ~3–4×. A follow-on hot/warm KV-pager microbench was also **NO-GO** (PCIe-bound).

Active specialization continues in [`/home/kirua/app/infer-server`](/home/kirua/app/infer-server) (llama.cpp speculative decode + context-ladder ops), not in this tree.

## Contract

See [`docs/target-contract.md`](docs/target-contract.md).

- Artifact: `/home/kirua/app/models/Qwen2.5-Coder-7B-Instruct-Q5_K_M.gguf`
- SHA-256: `98266f7c5ada4873f0a4d117e9fd61f374d1b136542a0f613cb63e4535607a89`
- Baseline llama.cpp: `3057bb66` at `/home/kirua/app/llama.cpp`
- Decode baseline = **MMVQ**; prompt baseline = **MMQ**

## Build (archive / regression oracles only)

```bash
export PATH=/home/kirua/app/deps/usr/local/cuda-13.1/bin:$PATH
export CUDA_HOME=/home/kirua/app/deps/usr/local/cuda-13.1
export LD_LIBRARY_PATH=/home/kirua/app/deps/usr/local/cuda-13.1/lib64:${LD_LIBRARY_PATH:-}
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)
```

Toolchain preflight lives in `cmake/CheckToolchain.cmake`. See [`docs/bench-runbook.md`](docs/bench-runbook.md) for GPU free/restore.

## Targets (frozen)

| Binary | Role |
| --- | --- |
| `ninfer_gguf_inspect` | Metadata-only GGUF v3 reader + contract check |
| `ninfer_quant_oracle_test` | Q5_K / Q6_K CPU dequant fixtures |
| `ninfer_bench` | Correctness + perf harness (DP4A decode, MMA prompt, baselines) |
| `ninfer_llama_adapter` | Test-only ggml CUDA MMVQ/MMQ timings (llama.cpp `3057bb66`) |
| `ninfer_kv_pager_bench` | A4 hot/warm KV traffic microbench (**NO-GO**) |

## Decisions

| Doc | Verdict |
| --- | --- |
| [`docs/feasibility-report.md`](docs/feasibility-report.md) | GEMM / runtime **NO-GO** |
| [`docs/kv-pager-spike.md`](docs/kv-pager-spike.md) | KV pager **NO-GO** |
| [`docs/PARKED.md`](docs/PARKED.md) | Archive policy + handoff to infer-server |

## Provenance

Derived format / quant / kernel ideas from llama.cpp (MIT). See `third_party/PROVENANCE.md`.
