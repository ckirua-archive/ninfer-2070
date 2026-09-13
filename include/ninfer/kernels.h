#pragma once

#include "ninfer/quant_blocks.h"

#include <cstddef>
#include <cstdint>

namespace ninfer {

enum class KernelKind {
  DequantCublas,   // sanity baseline
  LlamaMmvq,       // decode baseline (derived MMVQ-style)
  LlamaMmq,        // prompt baseline (derived MMQ-style)
  CandidateDp4a,   // fused DP4A decode candidate
  CandidateMma,    // Turing MMA prompt candidate
};

struct GemmShape {
  int M = 0;  // rows of weight / output length
  int K = 0;  // inner dim (must be multiple of QK_K for K-quants)
  int N = 0;  // batch / tokens (decode: 1..8, prompt: 8..512)
};

struct KernelResult {
  float ms_kernel = 0.f;
  float ms_with_act_quant = 0.f;
  std::size_t workspace_bytes = 0;
};

// Host wrappers (implemented in .cu). Return false if CUDA unavailable.
bool cuda_available(int* cc_major = nullptr, int* cc_minor = nullptr);

bool run_q5_K_gemm(KernelKind kind, QuantType /*wtype*/,
                   const block_q5_K* d_w, const float* d_x, float* d_y,
                   GemmShape shape, KernelResult* timing, bool include_act_quant);

bool run_q6_K_gemm(KernelKind kind,
                   const block_q6_K* d_w, const float* d_x, float* d_y,
                   GemmShape shape, KernelResult* timing, bool include_act_quant);

// Upload helpers
void* cuda_malloc(std::size_t bytes);
void cuda_free(void* p);
void cuda_copy_h2d(void* dst, const void* src, std::size_t bytes);
void cuda_copy_d2h(void* dst, const void* src, std::size_t bytes);
void cuda_device_synchronize();

}  // namespace ninfer
