# NInfer-2070 Target Contract

Frozen artifact and model contract for the kernel feasibility spike.

## Artifact

| Field | Value |
| --- | --- |
| Filename | `Qwen2.5-Coder-7B-Instruct-Q5_K_M.gguf` (set path via `NINFER_GGUF` / `--path`) |
| SHA-256 | `98266f7c5ada4873f0a4d117e9fd61f374d1b136542a0f613cb63e4535607a89` |
| Size (bytes) | `5444832032` |
| Format | GGUF v3 |
| Recipe label | `Q5_K_M` (mixed) |

**GGUF weights are intentionally kept out of git.** Only path/size/hash are pinned here.

## Mixed quantization inventory (must all pass)

| Type | Count |
| --- | --- |
| `Q5_K` | 169 |
| `Q6_K` | 29 |
| `F32` | 141 |
| **Total tensors** | **339** |

Both **Q5_K** and **Q6_K** matrix multiply paths are required. A Q5-only result is **not** sufficient for GO.

## Qwen2 architecture dimensions

| Parameter | Value |
| --- | --- |
| Layers | 28 |
| Hidden size | 3584 |
| FFN intermediate | 18944 |
| Query heads | 28 |
| KV heads | 4 |
| Head dimension | 128 |
| Vocabulary | 152064 |
| Context length | 32768 |

## Matrix families specialized in this spike

- `3584 ↔ 3584` (attention projections)
- `3584 ↔ 512` (KV projections: 4×128)
- `3584 ↔ 18944` (FFN gate/up/down)
- `3584 ↔ 152064` (output / token embedding path as applicable)

## Baseline reference

| Item | Value |
| --- | --- |
| llama.cpp revision | `3057bb66` |
| Local tree | configure `-DNINFER_LLAMA_ROOT=` (optional adapter) |
| Decode baseline | **MMVQ** (not MMQ) |
| Prompt / verification baseline | **MMQ** |
| Hardware | NVIDIA GeForce RTX 2070, `sm_75` only |

## Correctness gates

- No NaN / Inf
- Deterministic across 100 launches
- Candidate vs FP32 oracle NMSE ≤ `5e-4`
- Candidate vs llama.cpp-style baseline NMSE ≤ `1e-4`
- Cosine similarity ≥ `0.9999`

## Performance GO criteria

- ≥10% weighted end-to-end improvement on **decode** and **prompt** paths
- Lower 95% CI ≥ 5% for each
- No important matrix class regresses >5%
- Extra workspace ≤ 64 MiB

## Explicitly out of scope (this milestone)

CUDA graphs, KV cache, tokenizer, full transformer runtime, HTTP server, speculative decoding.
