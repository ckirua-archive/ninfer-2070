# NInfer-2070 Feasibility Report

**Decision: NO-GO**

> **Archive status:** tree is **PARKED** — see [`PARKED.md`](./PARKED.md). No new GEMM work; active path is llama.cpp speculative decode inside `infer-server`.

Date: 2026-09-13 (post–power-outage re-verification)  
Hardware: NVIDIA GeForce RTX 2070 (`sm_75`)  
Artifact: `/home/kirua/app/models/Qwen2.5-Coder-7B-Instruct-Q5_K_M.gguf`  
SHA-256: `98266f7c5ada4873f0a4d117e9fd61f374d1b136542a0f613cb63e4535607a89`  
llama.cpp pin: `3057bb66` at `/home/kirua/app/llama.cpp`  
CUDA toolkit: `/home/kirua/app/deps/usr/local/cuda-13.1` (`nvcc` 13.1.115)

## Executive verdict

Correctness gates pass for **both Q5_K and Q6_K** (prompt path uses fused DP4A-row; warp MMA disabled). The in-tree harness can show gains vs *self* MMVQ/MMQ-style stand-ins — but the plan requires beating the **exact local llama.cpp Turing paths**. `ninfer_llama_adapter` (real ggml CUDA `ggml_mul_mat`) remains ~**2–30×** faster on the same quick tiles. **Do not authorize a full inference runtime.**

## Contract / toolchain

| Check | Result |
| --- | --- |
| GGUF v3 metadata + SHA/size + 169 Q5_K / 29 Q6_K / 141 F32 / 339 tensors | **PASS** |
| Qwen2 dims (28 / 3584 / 18944 / 28 / 4 / 128 / 152064 / 32768) | **PASS** |
| Toolchain preflight (`nvcc` + CC 7.5) | **PASS** |
| Build: inspect, oracle, bench, llama adapter (`libcublas` RPATH) | **PASS** |

## Correctness (`ninfer_bench --quick` + CPU oracles)

| Gate | Threshold | Result |
| --- | --- | --- |
| NaN/Inf | none | **PASS** |
| Determinism (100 launches) | stable | **PASS** |
| vs FP32 NMSE | ≤ 5e-4 | **PASS** (≤ ~7.6e-5) |
| vs in-tree baseline NMSE | ≤ 1e-4 | **PASS** |
| Cosine | ≥ 0.9999 | **PASS** |
| Q5_K **and** Q6_K | both | **PASS** (synthetic + real artifact blocks) |
| Compute Sanitizer | clean | **SKIPPED** (`compute-sanitizer` not installed in toolkit tree) |

## Performance

Labeling honored: decode = **MMVQ**, prompt = **MMQ** (never mislabeled).

### A) In-tree harness (warp MMA disabled; fused DP4A prompt candidate)

Quick tiles (K=M≈512; decode N=1; prompt N=16):

| Path | Weighted improve | CI-low proxy | Workspace |
| --- | --- | --- | --- |
| Decode CandidateDp4a vs in-tree MMVQ-style | +268.6% | +315% | ≪ 64 MiB |
| Prompt fused-DP4A-row vs in-tree MMQ-style | +99.4% | +130% | ≪ 64 MiB |

`build/decision.txt` from this harness: `GO` (**self-baselines only** — not plan-authoritative).

### B) Real llama.cpp adapter (authoritative for plan GO)

`ninfer_llama_adapter --quick` → ggml CUDA backend at rev `3057bb66`:

| Case | Path | Median ms (llama) | Same-shape candidate (`ninfer_bench`) |
| --- | --- | --- | --- |
| Q5_K 512×512 N=1 | MMVQ | **0.0101** | ~0.025 |
| Q6_K 512×512 N=1 | MMVQ | **0.0102** | ~0.023 |
| Q5_K 512×512 N=16 | MMQ | **0.0148** | ~0.451 |
| Q6_K 512×512 N=16 | MMQ | **0.0163** | ~0.302 |

Candidates remain substantially slower than llama.cpp MMVQ/MMQ (especially prompt). Plan GO (“≥10% over exact local llama.cpp Turing paths”) is **not** met.

## Why NO-GO

1. Plan baseline is llama.cpp MMVQ (decode) / MMQ (prompt) at `3057bb66`, not an in-tree surrogate.
2. Adapter wall-clock shows large gaps (~3–4×) on representative quick shapes.
3. Full matrix families (3584↔18944 / 152064) were not shown to beat llama.cpp either.
4. Compute Sanitizer was unavailable; even if it passed, the performance gate already fails.
5. Sibling warp-tiled Turing MMA (`k_q_mma_warp_tiled`) fails FP32/NMSE on quick prompt tiles; feasibility runs use the fused DP4A row prompt path instead (warp tile kept in-tree, disabled).

## Absorbed sibling outputs (no clobber)

- **CUDA specialist:** `cuda/common.cuh`, `dequant.cuh`, `dp4a_gemv.cuh`, `quantize_q8_1.cuh`, `mma_gemm.cuh` — host `kernels.cu` launches these.
- **GGUF/oracle specialist:** real-artifact oracle fixtures + contract validation (PASS); manifest arch dims filled.
- **LLM drafts:** timing stats, fixture I/O, shape catalog, timing_go, weighted_speedup, gate_eval, effective_bandwidth, cli_flags, metrics/timing tests, sanitizer runbook under `.llm-drafts/` → promoted selectively into `include/` + `docs/` + `tests/`.

## Open follow-ups

**Closed for this tree.** Do not reopen MMVQ/MMQ races, warp MMA, or a greenfield runtime without a new algorithm or ISA.

Follow-ups that still pay rent live in **`infer-server`** (specialize around llama.cpp):

- P0 `ngram-simple` speculative decode on `daily`
- P1 Qwen2.5-Coder-0.5B draft beside live Q5 (VRAM fit gate)
- Optional CUDA graphs only if speculation underdelivers
- Context ladder ops (`daily` / `long-gpu` / `long-ram`) — no PCIe KV-pager revival

## Services

Stopped `infer-qwen.service` for VRAM during benches; restored afterward.
