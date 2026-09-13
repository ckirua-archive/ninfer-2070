// Device dequant of Q5_K / Q6_K weight rows (sanity path for cuBLAS).

#pragma once

#include "common.cuh"
#include "ninfer/quant_blocks.h"

namespace ninfer {
namespace cuda_detail {

__device__ inline void dequant_q5_K_block(const block_q5_K& blk, float* out) {
  const std::uint8_t* ql = blk.qs;
  const std::uint8_t* qh = blk.qh;
  const float d = d_fp16_to_fp32(blk.d);
  const float minv = d_fp16_to_fp32(blk.dmin);
  int is = 0;
  std::uint8_t u1 = 1, u2 = 2;
  float* y = out;
  for (int j = 0; j < QK_K; j += 64) {
    std::uint8_t sc, m;
    d_get_scale_min_k4(is + 0, blk.scales, &sc, &m);
    const float d1 = d * sc, m1 = minv * m;
    d_get_scale_min_k4(is + 1, blk.scales, &sc, &m);
    const float d2 = d * sc, m2 = minv * m;
    for (int l = 0; l < 32; ++l) y[l] = d1 * ((ql[l] & 0xF) + (qh[l] & u1 ? 16 : 0)) - m1;
    for (int l = 0; l < 32; ++l) y[32 + l] = d2 * ((ql[l] >> 4) + (qh[l] & u2 ? 16 : 0)) - m2;
    y += 64;
    ql += 32;
    is += 2;
    u1 <<= 2;
    u2 <<= 2;
  }
}

__device__ inline void dequant_q6_K_block(const block_q6_K& blk, float* out) {
  const float d = d_fp16_to_fp32(blk.d);
  const std::uint8_t* ql = blk.ql;
  const std::uint8_t* qh = blk.qh;
  const std::int8_t* sc = blk.scales;
  float* y = out;
  for (int n = 0; n < QK_K; n += 128) {
    for (int l = 0; l < 32; ++l) {
      const int is = l / 16;
      const int q1 = int((ql[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
      const int q2 = int((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
      const int q3 = int((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
      const int q4 = int((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
      y[l + 0] = d * sc[is + 0] * q1;
      y[l + 32] = d * sc[is + 2] * q2;
      y[l + 64] = d * sc[is + 4] * q3;
      y[l + 96] = d * sc[is + 6] * q4;
    }
    y += 128;
    ql += 64;
    qh += 32;
    sc += 8;
  }
}

__global__ void k_dequant_matrix_q5(const block_q5_K* w, float* out, int M, int K) {
  const int row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= M) return;
  const int blocks = K / QK_K;
  float* dst = out + size_t(row) * K;
  const block_q5_K* src = w + size_t(row) * blocks;
  for (int b = 0; b < blocks; ++b) dequant_q5_K_block(src[b], dst + b * QK_K);
}

__global__ void k_dequant_matrix_q6(const block_q6_K* w, float* out, int M, int K) {
  const int row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= M) return;
  const int blocks = K / QK_K;
  float* dst = out + size_t(row) * K;
  const block_q6_K* src = w + size_t(row) * blocks;
  for (int b = 0; b < blocks; ++b) dequant_q6_K_block(src[b], dst + b * QK_K);
}

}  // namespace cuda_detail
}  // namespace ninfer
