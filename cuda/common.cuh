// Shared device helpers for NInfer-2070 Turing (sm_75) kernels.
// Quant layouts / DP4A+MMA patterns derived from llama.cpp ggml-cuda (MIT, 3057bb66).
// See third_party/PROVENANCE.md.

#pragma once

#include "ninfer/quant_blocks.h"

#include <cuda_fp16.h>
#include <cstdint>

namespace ninfer {
namespace cuda_detail {

// Artifact matrix families (either side may be the row or K dimension).
enum class MatrixFamily {
  HiddenHidden,   // 3584 ↔ 3584
  HiddenKV,       // 3584 ↔ 512
  HiddenFFN,      // 3584 ↔ 18944
  HiddenVocab,    // 3584 ↔ 152064
  Generic,
};

__host__ __device__ inline MatrixFamily classify_matrix(int M, int K) {
  const int a = M < K ? M : K;
  const int b = M < K ? K : M;
  if (a == 3584 && b == 3584) return MatrixFamily::HiddenHidden;
  if (a == 512 && b == 3584) return MatrixFamily::HiddenKV;
  if (a == 3584 && b == 18944) return MatrixFamily::HiddenFFN;
  if (a == 3584 && b == 152064) return MatrixFamily::HiddenVocab;
  return MatrixFamily::Generic;
}

__host__ __device__ inline bool shape_ok_kquant(int K) {
  return K > 0 && (K % QK_K) == 0;
}

__device__ __forceinline__ float d_fp16_to_fp32(std::uint16_t h) {
  __half hh;
  *reinterpret_cast<std::uint16_t*>(&hh) = h;
  return __half2float(hh);
}

__device__ __forceinline__ fp16_t d_float_to_fp16(float f) {
  return __half_as_ushort(__float2half_rn(f));
}

__device__ __forceinline__ void d_get_scale_min_k4(int j, const std::uint8_t* q,
                                                  std::uint8_t* d, std::uint8_t* m) {
  if (j < 4) {
    *d = q[j] & 63;
    *m = q[j + 4] & 63;
  } else {
    *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
    *m = (q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4);
  }
}

__device__ __forceinline__ int dp4a(int a, int b, int c) {
#if __CUDA_ARCH__ >= 610
  return __dp4a(a, b, c);
#else
  const signed char* pa = reinterpret_cast<const signed char*>(&a);
  const signed char* pb = reinterpret_cast<const signed char*>(&b);
  return c + int(pa[0]) * int(pb[0]) + int(pa[1]) * int(pb[1]) +
         int(pa[2]) * int(pb[2]) + int(pa[3]) * int(pb[3]);
#endif
}

// Turing INT8 MMA: native shape is m8n8k16. Emulate m16n8k32 with 4× m8n8k16
// (same approach as llama.cpp ggml-cuda/mma.cuh for sm_75).
__device__ __forceinline__ void mma_m8n8k16_s8(int& d0, int& d1, int a, int b, int c0, int c1) {
#if __CUDA_ARCH__ >= 750
  asm volatile(
      "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%4,%5};\n"
      : "=r"(d0), "=r"(d1)
      : "r"(a), "r"(b), "r"(c0), "r"(c1));
#else
  d0 = c0;
  d1 = c1;
  const signed char* pa = reinterpret_cast<const signed char*>(&a);
  const signed char* pb = reinterpret_cast<const signed char*>(&b);
  // Fallback: incomplete on host/non-Turing; keep linkable.
  (void)pa;
  (void)pb;
#endif
}

__device__ __forceinline__ void mma_m16n8k32_s8_turing(int& d0, int& d1, int& d2, int& d3,
                                                       int a0, int a1, int a2, int a3,
                                                       int b0, int b1,
                                                       int c0, int c1, int c2, int c3) {
  // A is 16×32 int8 (4 ints per 8-row half), B is 8×32 int8 (2 ints).
  mma_m8n8k16_s8(d0, d1, a0, b0, c0, c1);
  mma_m8n8k16_s8(d2, d3, a1, b0, c2, c3);
  mma_m8n8k16_s8(d0, d1, a2, b1, d0, d1);
  mma_m8n8k16_s8(d2, d3, a3, b1, d2, d3);
}

}  // namespace cuda_detail
}  // namespace ninfer
