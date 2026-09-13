# A4 KV-pager cheap gate — NO-GO

> **Archive:** project **PARKED** ([`PARKED.md`](./PARKED.md)). Do not revive this pager without new PCIe/algorithm evidence. Capacity path = `long-gpu` / accept `long-ram` cliff in infer-server.

Date: 2026-09-13  
Host: RTX 2070 (sm_75), PCIe Gen3 x16 (~10.5–10.7 GiB/s measured H2D)  
Trigger: `infer-server` autoresearch `OUTCOME=NO_IMPROVEMENT` (see `../infer-server/docs/autoresearch-result.md`)

## Scope (honored)

- Design notes + **microbench only**: recency-hot KV tiles in VRAM + warm blocks in pinned host RAM for **Qwen2 GQA** (28 layers / 4 KV heads / 128 dim).
- **Not** a GEMM race vs llama.cpp (already lost in `feasibility-report.md`).
- **Not** a full inference runtime / `llama-server` replacement (unauthorized).

## Plan gate

| Metric | Required |
|---|---|
| Same ~41k needle gen tok/s | **≥ 1.5×** long-ram baseline → **≥ 8.4 tok/s** |
| Needle | **PASS** |
| Profile intent | 128k-capacity long-ram style (hot/warm), not “just use long-gpu” |

## Microbench

Binary: `build/ninfer_kv_pager_bench` (`src/kv_pager_bench.cu`)

```bash
./scripts/free_gpu.sh   # briefly stops infer-qwen; restore afterwards
./build/ninfer_kv_pager_bench --seq 41610 --hot 4096 --tile 512 --steps 32 --weight-gib 5.4
./scripts/restore_gpu.sh
```

Layout: **30 464 B/token** q8_0-equivalent (28×4×128×2×34/32). At seq=41610 ≈ **1.18 GiB** used KV. Weight footprint reserved via `cudaMalloc(5.4 GiB)` so remaining VRAM matches Q5_K_M + hot window.

Raw log: [`kv-pager-bench-output.txt`](./kv-pager-bench-output.txt)

### Results (KV traffic proxy only — no MMVQ/FFN/RoPE)

| Mode | ms/step | proxy tok/s | H2D GiB/step | Notes |
|---|---:|---:|---:|---|
| all-warm H2D | 110.3 | 9.07 | 1.181 | GPU-attn + all used KV in RAM each step |
| hot=2k + warm | 105.5 | 9.48 | 1.122 | tiny win vs all-warm |
| hot=4k + warm | 100.5 | 9.95 | 1.064 | primary design point |
| hot=16k + warm | 71.6 | 13.97 | 0.716 | still streams ~0.72 GiB/step |
| all used KV in VRAM | 11.3 | 88.3 | 0 | upper bound at this needle length |

## Decision: **NO-GO**

1. **PCIe-bound pager does not clear a credible ≥8.4 wall gen.** Hot=4k still moves **~1.06 GiB/step** at ~10.6 GiB/s → **KV-only** ceiling ≈10 tok/s. Real decode also pays MMVQ/FFN/attention FLOPs (absent here). Live `long-ram` wall gen is **5.6 tok/s**; a ~10% H2D cut from a 4k hot window cannot reach **1.5×**. Even hot=16k’s KV-only ~14 tok/s is an optimistic ceiling, not measured needle gen.
2. **Plan GO requires needle PASS on the same harness.** Meeting that needs a full transformer + sampler path. Building that in ninfer remains **unauthorized**; this spike cannot claim PASS.
3. **all-VRAM-at-41k is not the A4 product.** Used KV (~1.2 GiB) fits beside weights, and `long-gpu` already delivers ~26 gen tok/s with needle PASS — without ninfer. A4 asked for a **128k-capacity hot/warm pager**, not “drop to GPU-resident 41k.”
4. Prior kernel feasibility remains **NO-GO** vs llama.cpp MMVQ/MMQ; a pager does not revive a full engine rewrite.

## Park status

- **Park ninfer again** for runtime / daily-driver ambitions.
- Keep **llama.cpp `long-ram`** as the ≥128k usable path; use **`long-gpu`** when 64k + speed matters.
- `infer-qwen` on `:8080` restored to **`daily`** after each bench free/restore cycle.

## Files

| Path | Role |
|---|---|
| `src/kv_pager_bench.cu` | Microbench |
| `CMakeLists.txt` | `ninfer_kv_pager_bench` target |
| `docs/kv-pager-spike.md` | This decision |
| `docs/kv-pager-bench-output.txt` | Captured runs |
