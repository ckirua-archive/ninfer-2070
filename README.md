# NInfer-2070 — CUDA feasibility spike (PARKED)

Standalone **C++20 / CUDA `sm_75`** spike on an **RTX 2070 (8 GiB)**: can custom fused **Q5_K / Q6_K** kernels beat stock **llama.cpp** Turing paths by ≥10% on Qwen2.5-Coder-7B Instruct **Q5_K_M**?

**Answer: NO-GO.** Authoritative ggml CUDA MMVQ/MMQ baselines beat the spike by ~**3–4×**. A follow-on hot/warm **KV-pager** microbench was also **NO-GO** (PCIe Gen3 H2D bound).

This repo is a **frozen negative-result archive** — useful as regression oracles and measurement notes, not as a runtime.

## Results (summary)

| Track | Verdict | Doc |
| --- | --- | --- |
| Custom Q5_K/Q6_K GEMM vs ggml MMVQ/MMQ | **NO-GO** (~3–4× slower) | [`docs/feasibility-report.md`](docs/feasibility-report.md) |
| Hot/warm host KV pager | **NO-GO** (PCIe-bound) | [`docs/kv-pager-spike.md`](docs/kv-pager-spike.md) |
| Park / archive policy | Frozen | [`docs/PARKED.md`](docs/PARKED.md) |

## Contract

See [`docs/target-contract.md`](docs/target-contract.md).

| Field | Value |
| --- | --- |
| Artifact | `Qwen2.5-Coder-7B-Instruct-Q5_K_M.gguf` (weights **not** in git) |
| SHA-256 | `98266f7c5ada4873f0a4d117e9fd61f374d1b136542a0f613cb63e4535607a89` |
| Size | 5444832032 bytes |
| llama.cpp pin | `3057bb66` |
| Decode baseline | **MMVQ** |
| Prompt baseline | **MMQ** |
| GPU | RTX 2070 / Turing **`sm_75` only** |

Provide the GGUF locally via `--path` or `NINFER_GGUF`.

## Build

Requires a real `nvcc` (CUDA toolkit) and `nvidia-smi` reporting compute capability **7.5**.

```bash
# optional
export CUDA_HOME=/usr/local/cuda   # or your toolkit root
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"

cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DNINFER_LLAMA_ROOT=/path/to/llama.cpp   # optional adapter
cmake --build build -j"$(nproc)"
```

CPU-only targets still build if CUDA preflight fails (`NINFER_FORCE_CUDA=ON` to override).

### Tests that need the GGUF

```bash
export NINFER_GGUF=/path/to/Qwen2.5-Coder-7B-Instruct-Q5_K_M.gguf
./build/ninfer_gguf_inspect --path "$NINFER_GGUF"
ctest --test-dir build --output-on-failure
```

Or configure with `-DNINFER_GGUF=/path/to/file.gguf` so CTest picks it up.

GPU free/restore helpers (optional; for boxes that run a user systemd LLM unit):

```bash
NINFER_GPU_UNIT=infer-qwen.service ./scripts/free_gpu.sh
# … run benches …
./scripts/restore_gpu.sh
```

See [`docs/bench-runbook.md`](docs/bench-runbook.md).

## Targets (frozen)

| Binary | Role |
| --- | --- |
| `ninfer_gguf_inspect` | Metadata-only GGUF v3 reader + contract check |
| `ninfer_quant_oracle_test` | Q5_K / Q6_K CPU dequant fixtures |
| `ninfer_bench` | Correctness + perf harness |
| `ninfer_llama_adapter` | Test-only ggml CUDA MMVQ/MMQ timings (needs `NINFER_LLAMA_ROOT`) |
| `ninfer_kv_pager_bench` | Hot/warm KV traffic microbench (**NO-GO**) |

## Provenance

Format / quant / kernel ideas derived from [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT) at `3057bb66`. See [`third_party/PROVENANCE.md`](third_party/PROVENANCE.md).

This project is also MIT — see [`LICENSE`](LICENSE).
