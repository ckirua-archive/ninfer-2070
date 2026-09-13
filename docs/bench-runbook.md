# NInfer-2070 Bench Runbook

Absorbed from `.llm-drafts/07_bench-runbook.md` and expanded.

## Free GPU

`infer-qwen.service` / `llama-server` may hold ~6 GiB. For kernel benches:

```bash
./scripts/free_gpu.sh
```

Restore afterwards:

```bash
./scripts/restore_gpu.sh
```

## Build (Release)

```bash
export PATH=/home/kirua/app/deps/usr/local/cuda-13.1/bin:$PATH
export CUDA_HOME=/home/kirua/app/deps/usr/local/cuda-13.1
export LD_LIBRARY_PATH=/home/kirua/app/deps/usr/local/cuda-13.1/lib64:${LD_LIBRARY_PATH:-}
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j"$(nproc)"
```

`ninfer_llama_adapter` links ggml-cuda and needs `libcublas.so.13` from the toolkit
(`BUILD_RPATH` includes `${CUDA_HOME}/lib64`; export `LD_LIBRARY_PATH` if running an older build).

## Run gates

```bash
./build/ninfer_quant_oracle_test
./scripts/gen_manifest.sh --path /home/kirua/app/models/Qwen2.5-Coder-7B-Instruct-Q5_K_M.gguf
./build/ninfer_bench --quick          # or omit --quick for full shapes
./build/ninfer_llama_adapter --quick  # real ggml CUDA MMVQ/MMQ timings (authoritative)
```

Plan GO requires beating **llama.cpp** MMVQ/MMQ, not the in-tree surrogate baselines in `ninfer_bench`.

## Labeling

- Decode baseline = **MMVQ**
- Prompt / verification baseline = **MMQ**
- Never label decode as MMQ

## GO criteria

See `docs/target-contract.md`. Sanitizer notes: `docs/compute-sanitizer.md`.
