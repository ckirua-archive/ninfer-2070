// Q8_1 activation quantization (device). Derived from llama.cpp quantize path (MIT).

#pragma once

#include "common.cuh"
#include "ninfer/quant_blocks.h"

namespace ninfer {
namespace cuda_detail {

__global__ void k_quantize_q8_1(const float* x, block_q8_1* y, int K, int N) {
  const int nb = K / QK8_1;
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = nb * N;
  if (tid >= total) return;
  const int n = tid / nb;
  const int b = tid % nb;
  const float* src = x + size_t(n) * K + b * QK8_1;
  float amax = 0.f;
#pragma unroll
  for (int j = 0; j < QK8_1; ++j) amax = fmaxf(amax, fabsf(src[j]));
  const float d = amax / 127.f;
  const float id = d > 0.f ? 1.f / d : 0.f;
  block_q8_1 out;
  out.d = d_float_to_fp16(d);
  int sum = 0;
#pragma unroll
  for (int j = 0; j < QK8_1; ++j) {
    int v = __float2int_rn(src[j] * id);
    v = max(-128, min(127, v));
    out.qs[j] = static_cast<std::int8_t>(v);
    sum += v;
  }
  out.s = d_float_to_fp16(d * float(sum));
  y[size_t(n) * nb + b] = out;
}

inline void launch_quantize_q8_1(const float* d_x, block_q8_1* d_y, int K, int N,
                                 cudaStream_t stream = nullptr) {
  const int total = (K / QK8_1) * N;
  k_quantize_q8_1<<<(total + 255) / 256, 256, 0, stream>>>(d_x, d_y, K, N);
}

}  // namespace cuda_detail
}  // namespace ninfer
