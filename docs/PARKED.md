# NInfer-2070 — PARKED (knowledge archive)

**Status:** permanently parked as of 2026-09-13.  
**Role:** knowledge archive + frozen spike artifacts. **Not** an active runtime or product.

## Why parked

| Track | Decision | Evidence |
|---|---|---|
| Custom Q5_K/Q6_K GEMM vs ggml CUDA MMVQ/MMQ | **NO-GO** | [`feasibility-report.md`](./feasibility-report.md) — candidates ~3–4× slower on authoritative `ninfer_llama_adapter` |
| Hot/warm host KV pager for long-ram | **NO-GO** | [`kv-pager-spike.md`](./kv-pager-spike.md) — PCIe Gen3 H2D ceiling |
| Full greenfield runtime / HTTP server | **Out of scope** | Would replace a winning `llama-server` stack without a GEMM or pager win |

## What this tree is for

- Correctness oracles (GGUF inspect, Q5/Q6 CPU fixtures) as regression checks
- Frozen bench design documenting the NO-GO
- Notes for Turing 8 GiB + Qwen2.5-Coder-7B Q5

## What not to do

- No new GEMM / warp-MMA / tile-loader races against llama.cpp without new evidence
- No KV-pager revival without **new** PCIe or algorithm evidence
- No port of unrelated high-end (sm_120 / FP8 / MTP) stacks onto this GPU as a “fix”

## Follow-on direction (outside this repo)

Specialize **around** llama.cpp rather than replacing it: speculative decode, draft models, and measured context profiles on the host serving stack. This spike only shows why a greenfield Turing GEMM/pager path did not clear the gate.
