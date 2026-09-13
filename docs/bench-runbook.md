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
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j"$(nproc)"
```

## Run gates

```bash
./build/ninfer_quant_oracle_test
./build/ninfer_gguf_inspect --manifest build/tensor_manifest.txt
./build/ninfer_bench --quick          # or omit --quick for full shapes
./build/ninfer_llama_adapter --quick  # real ggml CUDA MMVQ/MMQ timings
```

## Labeling

- Decode baseline = **MMVQ**
- Prompt / verification baseline = **MMQ**
- Never label decode as MMQ

## GO criteria

See `docs/target-contract.md`.
