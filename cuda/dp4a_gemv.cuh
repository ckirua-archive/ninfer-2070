// Fused DP4A GEMV for decode N ∈ {1,2,4,8}. Q5_K / Q6_K × Q8_1.
// Vec-dot packing inspired by llama.cpp ggml-cuda/vecdotq.cuh (MIT, 3057bb66).

#pragma once

#include "common.cuh"
#include "ninfer/quant_blocks.h"

namespace ninfer {
namespace cuda_detail {

__device__ __forceinline__ float vec_dot_q5_K_q8_1_block(const block_q5_K& w,
                                                         const block_q8_1* xq) {
  const float d = d_fp16_to_fp32(w.d);
  const float minv = d_fp16_to_fp32(w.dmin);
  float sum = 0.f;
  const std::uint8_t* ql = w.qs;
  const std::uint8_t* qh = w.qh;
  int is = 0;
  std::uint8_t u1 = 1, u2 = 2;
  for (int j = 0; j < QK_K; j += 64) {
    std::uint8_t sc, m;
    d_get_scale_min_k4(is + 0, w.scales, &sc, &m);
    const float d1 = d * sc, m1 = minv * m;
    d_get_scale_min_k4(is + 1, w.scales, &sc, &m);
    const float d2 = d * sc, m2 = minv * m;

    const int b0 = j / QK8_1;
#pragma unroll
    for (int part = 0; part < 2; ++part) {
      const float dd = (part == 0) ? d1 : d2;
      const float mm = (part == 0) ? m1 : m2;
      const block_q8_1& bq8 = xq[b0 + part];
      const float d8 = d_fp16_to_fp32(bq8.d);
      const float s8 = d_fp16_to_fp32(bq8.s);
      int sumi = 0;
#pragma unroll
      for (int l = 0; l < 32; l += 4) {
        int qpack = 0;
        auto* pq = reinterpret_cast<signed char*>(&qpack);
#pragma unroll
        for (int t = 0; t < 4; ++t) {
          const int idx = l + t;
          const int q = (part == 0) ? ((ql[idx] & 0xF) + ((qh[idx] & u1) ? 16 : 0))
                                    : ((ql[idx] >> 4) + ((qh[idx] & u2) ? 16 : 0));
          pq[t] = static_cast<signed char>(q);
        }
        const int upack = *reinterpret_cast<const int*>(bq8.qs + l);
        sumi = dp4a(qpack, upack, sumi);
      }
      sum += dd * d8 * float(sumi) - mm * s8;
    }
    ql += 32;
    is += 2;
    u1 <<= 2;
    u2 <<= 2;
  }
  return sum;
}

__device__ __forceinline__ int q6_decode(const std::uint8_t* ql, const std::uint8_t* qh,
                                         int group, int idx) {
  if (group == 0) return int((ql[idx] & 0xF) | (((qh[idx] >> 0) & 3) << 4)) - 32;
  if (group == 1) return int((ql[idx + 32] & 0xF) | (((qh[idx] >> 2) & 3) << 4)) - 32;
  if (group == 2) return int((ql[idx] >> 4) | (((qh[idx] >> 4) & 3) << 4)) - 32;
  return int((ql[idx + 32] >> 4) | (((qh[idx] >> 6) & 3) << 4)) - 32;
}

__device__ __forceinline__ float vec_dot_q6_K_q8_1_block(const block_q6_K& w,
                                                         const block_q8_1* xq) {
  const float d = d_fp16_to_fp32(w.d);
  float sum = 0.f;
  const std::uint8_t* ql = w.ql;
  const std::uint8_t* qh = w.qh;
  const std::int8_t* sc = w.scales;

  for (int n = 0; n < QK_K; n += 128) {
#pragma unroll
    for (int group = 0; group < 4; ++group) {
      const int b = (n + group * 32) / QK8_1;
      const block_q8_1& bq8 = xq[b];
      const float d8 = d_fp16_to_fp32(bq8.d);

      int sumi0 = 0, sumi1 = 0;
#pragma unroll
      for (int l = 0; l < 16; l += 4) {
        int qpack0 = 0, qpack1 = 0;
        auto* p0 = reinterpret_cast<signed char*>(&qpack0);
        auto* p1 = reinterpret_cast<signed char*>(&qpack1);
#pragma unroll
        for (int t = 0; t < 4; ++t) {
          p0[t] = static_cast<signed char>(q6_decode(ql, qh, group, l + t));
          p1[t] = static_cast<signed char>(q6_decode(ql, qh, group, l + 16 + t));
        }
        sumi0 = dp4a(qpack0, *reinterpret_cast<const int*>(bq8.qs + l), sumi0);
        sumi1 = dp4a(qpack1, *reinterpret_cast<const int*>(bq8.qs + l + 16), sumi1);
      }
      const int sc0 = sc[group * 2 + 0];
      const int sc1 = sc[group * 2 + 1];
      sum += d * d8 * (float(sc0) * float(sumi0) + float(sc1) * float(sumi1));
    }
    ql += 64;
    qh += 32;
    sc += 8;
  }
  return sum;
}

// ---- Baseline: one thread owns one full weight row (MMVQ-style stand-in) ----
template <int NCOL>
__global__ void k_q5_dp4a_gemv_row(const block_q5_K* w, const block_q8_1* xq, float* y,
                                   int M, int K) {
  const int row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= M) return;
  const int blocks = K / QK_K;
  const int q8_per = K / QK8_1;
  const block_q5_K* wrow = w + size_t(row) * blocks;
#pragma unroll
  for (int n = 0; n < NCOL; ++n) {
    float acc = 0.f;
    const block_q8_1* xrow = xq + size_t(n) * q8_per;
    for (int b = 0; b < blocks; ++b) {
      acc += vec_dot_q5_K_q8_1_block(wrow[b], xrow + b * (QK_K / QK8_1));
    }
    y[size_t(n) * M + row] = acc;
  }
}

template <int NCOL>
__global__ void k_q6_dp4a_gemv_row(const block_q6_K* w, const block_q8_1* xq, float* y,
                                   int M, int K) {
  const int row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= M) return;
  const int blocks = K / QK_K;
  const int q8_per = K / QK8_1;
  const block_q6_K* wrow = w + size_t(row) * blocks;
#pragma unroll
  for (int n = 0; n < NCOL; ++n) {
    float acc = 0.f;
    const block_q8_1* xrow = xq + size_t(n) * q8_per;
    for (int b = 0; b < blocks; ++b) {
      acc += vec_dot_q6_K_q8_1_block(wrow[b], xrow + b * (QK_K / QK8_1));
    }
    y[size_t(n) * M + row] = acc;
  }
}

// ---- Candidate: one warp cooperates on a row (better K bandwidth on sm_75) ----
template <int NCOL>
__global__ void k_q5_dp4a_gemv_warp(const block_q5_K* w, const block_q8_1* xq, float* y,
                                    int M, int K) {
  const int row = blockIdx.x * blockDim.y + threadIdx.y;
  const int lane = threadIdx.x;
  if (row >= M) return;
  const int blocks = K / QK_K;
  const int q8_per = K / QK8_1;
  const block_q5_K* wrow = w + size_t(row) * blocks;
  float acc[NCOL];
#pragma unroll
  for (int n = 0; n < NCOL; ++n) acc[n] = 0.f;
  for (int b = lane; b < blocks; b += 32) {
#pragma unroll
    for (int n = 0; n < NCOL; ++n) {
      const block_q8_1* xrow = xq + size_t(n) * q8_per;
      acc[n] += vec_dot_q5_K_q8_1_block(wrow[b], xrow + b * (QK_K / QK8_1));
    }
  }
#pragma unroll
  for (int n = 0; n < NCOL; ++n) {
    float v = acc[n];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    if (lane == 0) y[size_t(n) * M + row] = v;
  }
}

template <int NCOL>
__global__ void k_q6_dp4a_gemv_warp(const block_q6_K* w, const block_q8_1* xq, float* y,
                                    int M, int K) {
  const int row = blockIdx.x * blockDim.y + threadIdx.y;
  const int lane = threadIdx.x;
  if (row >= M) return;
  const int blocks = K / QK_K;
  const int q8_per = K / QK8_1;
  const block_q6_K* wrow = w + size_t(row) * blocks;
  float acc[NCOL];
#pragma unroll
  for (int n = 0; n < NCOL; ++n) acc[n] = 0.f;
  for (int b = lane; b < blocks; b += 32) {
#pragma unroll
    for (int n = 0; n < NCOL; ++n) {
      const block_q8_1* xrow = xq + size_t(n) * q8_per;
      acc[n] += vec_dot_q6_K_q8_1_block(wrow[b], xrow + b * (QK_K / QK8_1));
    }
  }
#pragma unroll
  for (int n = 0; n < NCOL; ++n) {
    float v = acc[n];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    if (lane == 0) y[size_t(n) * M + row] = v;
  }
}

inline int dp4a_rows_per_block(MatrixFamily fam, bool candidate) {
  if (!candidate) return 0;  // unused for row kernel
  // Large-M families prefer more concurrent warps; tiny-K (512) fewer rows is fine.
  if (fam == MatrixFamily::HiddenVocab) return 8;
  if (fam == MatrixFamily::HiddenFFN) return 8;
  if (fam == MatrixFamily::HiddenKV) return 4;
  return 4;
}

inline void launch_q5_dp4a(const block_q5_K* w, const block_q8_1* xq, float* y, int M, int K,
                           int N, int threads, bool candidate) {
  const MatrixFamily fam = classify_matrix(M, K);
  if (candidate) {
    const int rpb = dp4a_rows_per_block(fam, true);
    dim3 block(32, rpb);
    dim3 grid((M + rpb - 1) / rpb);
    if (N == 1) k_q5_dp4a_gemv_warp<1><<<grid, block>>>(w, xq, y, M, K);
    else if (N == 2) k_q5_dp4a_gemv_warp<2><<<grid, block>>>(w, xq, y, M, K);
    else if (N == 4) k_q5_dp4a_gemv_warp<4><<<grid, block>>>(w, xq, y, M, K);
    else k_q5_dp4a_gemv_warp<8><<<grid, block>>>(w, xq, y, M, K);
  } else {
    const int th = threads > 0 ? threads : 256;
    const int grid = (M + th - 1) / th;
    if (N == 1) k_q5_dp4a_gemv_row<1><<<grid, th>>>(w, xq, y, M, K);
    else if (N == 2) k_q5_dp4a_gemv_row<2><<<grid, th>>>(w, xq, y, M, K);
    else if (N == 4) k_q5_dp4a_gemv_row<4><<<grid, th>>>(w, xq, y, M, K);
    else k_q5_dp4a_gemv_row<8><<<grid, th>>>(w, xq, y, M, K);
  }
  (void)fam;
}

inline void launch_q6_dp4a(const block_q6_K* w, const block_q8_1* xq, float* y, int M, int K,
                           int N, int threads, bool candidate) {
  const MatrixFamily fam = classify_matrix(M, K);
  if (candidate) {
    const int rpb = dp4a_rows_per_block(fam, true);
    dim3 block(32, rpb);
    dim3 grid((M + rpb - 1) / rpb);
    if (N == 1) k_q6_dp4a_gemv_warp<1><<<grid, block>>>(w, xq, y, M, K);
    else if (N == 2) k_q6_dp4a_gemv_warp<2><<<grid, block>>>(w, xq, y, M, K);
    else if (N == 4) k_q6_dp4a_gemv_warp<4><<<grid, block>>>(w, xq, y, M, K);
    else k_q6_dp4a_gemv_warp<8><<<grid, block>>>(w, xq, y, M, K);
  } else {
    const int th = threads > 0 ? threads : 256;
    const int grid = (M + th - 1) / th;
    if (N == 1) k_q6_dp4a_gemv_row<1><<<grid, th>>>(w, xq, y, M, K);
    else if (N == 2) k_q6_dp4a_gemv_row<2><<<grid, th>>>(w, xq, y, M, K);
    else if (N == 4) k_q6_dp4a_gemv_row<4><<<grid, th>>>(w, xq, y, M, K);
    else k_q6_dp4a_gemv_row<8><<<grid, th>>>(w, xq, y, M, K);
  }
  (void)fam;
}

}  // namespace cuda_detail
}  // namespace ninfer
