// Fused DP4A GEMV for decode N ∈ {1,2,4,8}. Q5_K / Q6_K × Q8_1.
// Vec-dot packing inspired by llama.cpp ggml-cuda/vecdotq.cuh (MIT, 3057bb66).

#pragma once

#include "common.cuh"
#include "ninfer/quant_blocks.h"

namespace ninfer {
namespace cuda_detail {

// ---- Q5_K × Q8_1 block dot (DP4A) ----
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
        signed char* pq = reinterpret_cast<signed char*>(&qpack);
#pragma unroll
        for (int t = 0; t < 4; ++t) {
          const int idx = l + t;
          int q;
          if (part == 0) {
            q = (ql[idx] & 0xF) + ((qh[idx] & u1) ? 16 : 0);
          } else {
            q = (ql[idx] >> 4) + ((qh[idx] & u2) ? 16 : 0);
          }
          pq[t] = static_cast<signed char>(q);
        }
        int upack;
        // qs is int8[32]; load 4 bytes as int
        upack = *reinterpret_cast<const int*>(bq8.qs + l);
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

// ---- Q6_K × Q8_1 block dot (DP4A with per-16 scales) ----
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

      // Two scale groups of 16 within the 32-wide Q8_1 block.
      int sumi0 = 0, sumi1 = 0;
#pragma unroll
      for (int l = 0; l < 16; l += 4) {
        int qpack0 = 0, qpack1 = 0;
        signed char* p0 = reinterpret_cast<signed char*>(&qpack0);
        signed char* p1 = reinterpret_cast<signed char*>(&qpack1);
#pragma unroll
        for (int t = 0; t < 4; ++t) {
          const int i0 = l + t;
          const int i1 = l + 16 + t;
          auto decode = [&](int idx) -> int {
            if (group == 0) return int((ql[idx] & 0xF) | (((qh[idx] >> 0) & 3) << 4)) - 32;
            if (group == 1) return int((ql[idx + 32] & 0xF) | (((qh[idx] >> 2) & 3) << 4)) - 32;
            if (group == 2) return int((ql[idx] >> 4) | (((qh[idx] >> 4) & 3) << 4)) - 32;
            return int((ql[idx + 32] >> 4) | (((qh[idx] >> 6) & 3) << 4)) - 32;
          };
          p0[t] = static_cast<signed char>(decode(i0));
          p1[t] = static_cast<signed char>(decode(i1));
        }
        const int u0 = *reinterpret_cast<const int*>(bq8.qs + l);
        const int u1 = *reinterpret_cast<const int*>(bq8.qs + l + 16);
        sumi0 = dp4a(qpack0, u0, sumi0);
        sumi1 = dp4a(qpack1, u1, sumi1);
      }
      int sc0, sc1;
      if (group == 0) {
        sc0 = sc[0];
        sc1 = sc[1];
      } else if (group == 1) {
        sc0 = sc[2];
        sc1 = sc[3];
      } else if (group == 2) {
        sc0 = sc[4];
        sc1 = sc[5];
      } else {
        sc0 = sc[6];
        sc1 = sc[7];
      }
      sum += d * d8 * (float(sc0) * float(sumi0) + float(sc1) * float(sumi1));
    }
    ql += 64;
    qh += 32;
    sc += 8;
  }
  return sum;
}

// One thread = one output row; loops NCOL columns (decode batch).
template <int NCOL, typename BlockW, typename DotFn>
__device__ void gemv_row(const BlockW* wrow, const block_q8_1* xq, float* y,
                         int M, int K, int row, DotFn dot) {
  const int blocks = K / QK_K;
  const int q8_per = K / QK8_1;
#pragma unroll
  for (int n = 0; n < NCOL; ++n) {
    float acc = 0.f;
    const block_q8_1* xrow = xq + size_t(n) * q8_per;
#pragma unroll 1
    for (int b = 0; b < blocks; ++b) {
      acc += dot(wrow[b], xrow + b * (QK_K / QK8_1));
    }
    y[size_t(n) * M + row] = acc;
  }
}

template <int NCOL>
__global__ void k_q5_dp4a_gemv(const block_q5_K* w, const block_q8_1* xq, float* y, int M, int K) {
  const int row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= M) return;
  const int blocks = K / QK_K;
  gemv_row<NCOL>(w + size_t(row) * blocks, xq, y, M, K, row,
                  [](const block_q5_K& bw, const block_q8_1* x) {
                    return vec_dot_q5_K_q8_1_block(bw, x);
                  });
}

template <int NCOL>
__global__ void k_q6_dp4a_gemv(const block_q6_K* w, const block_q8_1* xq, float* y, int M, int K) {
  const int row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= M) return;
  const int blocks = K / QK_K;
  gemv_row<NCOL>(w + size_t(row) * blocks, xq, y, M, K, row,
                  [](const block_q6_K& bw, const block_q8_1* x) {
                    return vec_dot_q6_K_q8_1_block(bw, x);
                  });
}

// Family-specialized launch: fixed-K hints for the four artifact shapes.
template <typename Kernel>
inline void launch_gemv_ncols(Kernel k1, Kernel k2, Kernel k4, Kernel k8, Kernel kany,
                              int N, int M, int threads) {
  const int blocks = (M + threads - 1) / threads;
  if (N == 1) k1<<<blocks, threads>>>();
  else if (N == 2) k2<<<blocks, threads>>>();
  else if (N == 4) k4<<<blocks, threads>>>();
  else if (N == 8) k8<<<blocks, threads>>>();
  else kany<<<blocks, threads>>>();
}

template <int K_HINT = 0>
inline void launch_q5_dp4a(const block_q5_K* w, const block_q8_1* xq, float* y,
                           int M, int K, int N, int threads) {
  (void)K_HINT;
  const int blocks = (M + threads - 1) / threads;
  if (N == 1) k_q5_dp4a_gemv<1><<<blocks, threads>>>(w, xq, y, M, K);
  else if (N == 2) k_q5_dp4a_gemv<2><<<blocks, threads>>>(w, xq, y, M, K);
  else if (N == 4) k_q5_dp4a_gemv<4><<<blocks, threads>>>(w, xq, y, M, K);
  else if (N == 8) k_q5_dp4a_gemv<8><<<blocks, threads>>>(w, xq, y, M, K);
  else k_q5_dp4a_gemv<8><<<blocks, threads>>>(w, xq, y, M, K);  // caller should not use >8
}

template <int K_HINT = 0>
inline void launch_q6_dp4a(const block_q6_K* w, const block_q8_1* xq, float* y,
                           int M, int K, int N, int threads) {
  (void)K_HINT;
  const int blocks = (M + threads - 1) / threads;
  if (N == 1) k_q6_dp4a_gemv<1><<<blocks, threads>>>(w, xq, y, M, K);
  else if (N == 2) k_q6_dp4a_gemv<2><<<blocks, threads>>>(w, xq, y, M, K);
  else if (N == 4) k_q6_dp4a_gemv<4><<<blocks, threads>>>(w, xq, y, M, K);
  else if (N == 8) k_q6_dp4a_gemv<8><<<blocks, threads>>>(w, xq, y, M, K);
  else k_q6_dp4a_gemv<8><<<blocks, threads>>>(w, xq, y, M, K);
}

}  // namespace cuda_detail
}  // namespace ninfer
