#pragma once

#include "ninfer/quant_blocks.h"

#include <cstdint>
#include <vector>

namespace ninfer {

inline void get_scale_min_k4(int j, const std::uint8_t* q, std::uint8_t* d, std::uint8_t* m) {
  if (j < 4) {
    *d = q[j] & 63;
    *m = q[j + 4] & 63;
  } else {
    *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
    *m = (q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4);
  }
}

// CPU FP32 dequant oracles derived from llama.cpp ggml-quants.c (MIT).
void dequantize_row_q5_K(const block_q5_K* x, float* y, std::int64_t k);
void dequantize_row_q6_K(const block_q6_K* x, float* y, std::int64_t k);

// Quantize FP32 rows into Q8_1 activation blocks (for MMVQ/MMQ-style paths).
void quantize_row_q8_1(const float* x, block_q8_1* y, std::int64_t k);

// Simple reference quantizers for fixtures (not bit-identical to llama.cpp trainers).
void make_random_q5_K_blocks(block_q5_K* out, int nblocks, std::uint64_t seed);
void make_random_q6_K_blocks(block_q6_K* out, int nblocks, std::uint64_t seed);

// Metrics
double nmse(const float* a, const float* b, std::size_t n);
double cosine_similarity(const float* a, const float* b, std::size_t n);
bool has_nan_or_inf(const float* a, std::size_t n);

}  // namespace ninfer
