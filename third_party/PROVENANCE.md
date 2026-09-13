# Provenance

This repository contains code derived from [llama.cpp / ggml](https://github.com/ggml-org/llama.cpp)
at revision `3057bb66` (local tree: `/home/kirua/app/llama.cpp`).

Derived material includes:
- GGUF v3 metadata layout (see `src/gguf_reader.cpp`)
- Q5_K / Q6_K / Q8_1 block layouts and CPU dequantization oracles
  (`include/ninfer/quant_blocks.h`, `src/reference_quants.cpp`)
- Algorithmic concepts from ggml-cuda MMVQ / MMQ / MMA paths used as
  comparison baselines and kernel inspiration (`cuda/`)

All such derived code remains under the MIT License. The full license text is in
`third_party/LLAMA_CPP_MIT_LICENSE`.

NInfer-2070 original code is also released under MIT (see repository root `LICENSE`).
