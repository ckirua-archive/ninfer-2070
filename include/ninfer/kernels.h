#pragma once

#include "ninfer/quant_blocks.h"

#include <cstddef>
#include <cstdint>

namespace ninfer {

enum class KernelKind {
  DequantCublas,  // dequant weights + cuBLAS Sgemm sanity baseline
  LlamaMmvq,      // decode baseline (MMVQ-style fused DP4A)
  LlamaMmq,       // prompt baseline (MMQ-style)
  CandidateDp4a,  // fused DP4A decode candidate (N=1,2,4,8)
  CandidateMma,   // Turing INT8 MMA prompt candidate (N=8..512)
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

// Human-readable family for the artifact shapes:
// 3584↔3584, 3584↔512, 3584↔18944, 3584↔152064 (or "generic").
const char* matrix_family_name(int M, int K);

// Host wrappers (implemented in cuda/kernels.cu). Return false if CUDA unavailable / bad shape.
bool cuda_available(int* cc_major = nullptr, int* cc_minor = nullptr);

bool run_q5_K_gemm(KernelKind kind, QuantType /*wtype*/, const block_q5_K* d_w, const float* d_x,
                   float* d_y, GemmShape shape, KernelResult* timing, bool include_act_quant);

bool run_q6_K_gemm(KernelKind kind, const block_q6_K* d_w, const float* d_x, float* d_y,
                   GemmShape shape, KernelResult* timing, bool include_act_quant);

// Upload helpers
void* cuda_malloc(std::size_t bytes);
void cuda_free(void* p);
void cuda_copy_h2d(void* dst, const void* src, std::size_t bytes);
void cuda_copy_d2h(void* dst, const void* src, std::size_t bytes);
void cuda_device_synchronize();

}  // namespace ninfer
