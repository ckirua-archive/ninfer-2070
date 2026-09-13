# NInfer-2070 — PARKED (knowledge archive)

**Status:** permanently parked as of 2026-09-13.  
**Role:** knowledge archive + frozen spike artifacts. **Not** an active runtime or product path.

## Why parked

| Track | Decision | Evidence |
|---|---|---|
| Custom Q5_K/Q6_K GEMM vs ggml CUDA MMVQ/MMQ | **NO-GO** | [`feasibility-report.md`](./feasibility-report.md) — candidates ~3–4× slower on authoritative `ninfer_llama_adapter` |
| Hot/warm Host KV pager for long-ram | **NO-GO** | [`kv-pager-spike.md`](./kv-pager-spike.md) — PCIe Gen3 H2D ceiling; cannot clear ≥8.4 wall gen tok/s |
| Full greenfield runtime / HTTP server | **Unauthorized** | Would replace a winning `llama-server` stack without a GEMM or pager win |

## What this tree is for

- Correctness oracles (GGUF inspect, Q5/Q6 CPU fixtures) if ever needed as regression checks
- Frozen bench binaries/logs under `build/` documenting the NO-GO
- Tribal knowledge for Turing 8 GiB + Qwen2.5-Coder-7B Q5 (see infer-server replan)

## What not to do

- No new GEMM / warp-MMA / tile-loader races against llama.cpp
- No KV-pager revival without **new** PCIe or algorithm evidence
- No port of Neroued/ninfer `.ninfer` / sm_120a / FP8–NVFP4 / MTP heads to this GPU
- No dual 7B loads in VRAM

## Active research path (elsewhere)

Specialize **around** llama.cpp inside [`/home/kirua/app/infer-server`](/home/kirua/app/infer-server):

1. **P0** `ngram-simple` speculative decode on the `daily` profile  
2. **P1** tiny **Qwen2.5-Coder-0.5B** draft beside the live Q5 target (VRAM fit gate)  
3. Ops productization of the measured context ladder (`daily` / `long-gpu` / `long-ram`)

Primary docs: infer-server `docs/context-ladder.md`, `docs/speculative-*.md` (when measured), and the locked replan (`ninfer_2070_replan`).

## Restore note

Benches that need VRAM must stop `infer-qwen` briefly via `scripts/free_gpu.sh` and always `scripts/restore_gpu.sh` afterward. The daily driver stays sacred.
