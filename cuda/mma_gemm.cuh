// Turing INT8 MMA GEMM for prompt N ∈ [8, 512] with Q8_1 activations.
// Native sm_75 shape is m8n8k16; fragment layout matches llama.cpp ggml-cuda/mma.cuh
// (MIT, 3057bb66). Scales applied after int32 accumulate.

#pragma once

#include "common.cuh"
#include "dp4a_gemv.cuh"
#include "ninfer/quant_blocks.h"

namespace ninfer {
namespace cuda_detail {

// Unpack 32 Q5_K values (one scale group) for a single row into int8 qs.
__device__ __forceinline__ void unpack_q5_group32(const block_q5_K& blk, int group /*0..7*/,
                                                  signed char* out32, float* scale, float* minv) {
  const float d = d_fp16_to_fp32(blk.d);
  const float dm = d_fp16_to_fp32(blk.dmin);
  std::uint8_t sc, m;
  d_get_scale_min_k4(group, blk.scales, &sc, &m);
  *scale = d * sc;
  *minv = dm * m;

  const int part = group & 1;           // 0: low nibble, 1: high nibble
  const int ql_off = (group / 2) * 32;  // qs advances 32 every two groups
  const std::uint8_t u = std::uint8_t(1u << group);
  const std::uint8_t* ql = blk.qs + ql_off;
  const std::uint8_t* qh = blk.qh;
  for (int l = 0; l < 32; ++l) {
    const int q = (part == 0) ? ((ql[l] & 0xF) + ((qh[l] & u) ? 16 : 0))
                              : ((ql[l] >> 4) + ((qh[l] & u) ? 16 : 0));
    out32[l] = static_cast<signed char>(q);
  }
}

__device__ __forceinline__ void unpack_q6_group32(const block_q6_K& blk, int group /*0..7*/,
                                                  signed char* out32, float* sc0, float* sc1,
                                                  float* dsuper) {
  *dsuper = d_fp16_to_fp32(blk.d);
  const int half = group / 4;
  const int g = group % 4;
  const std::uint8_t* ql = blk.ql + half * 64;
  const std::uint8_t* qh = blk.qh + half * 32;
  const std::int8_t* sc = blk.scales + half * 8;
  *sc0 = float(sc[g * 2 + 0]);
  *sc1 = float(sc[g * 2 + 1]);
  for (int l = 0; l < 32; ++l) {
    out32[l] = static_cast<signed char>(q6_decode(ql, qh, g, l));
  }
}

// Fallback row-parallel prompt kernel (baseline / edge tiles).
template <bool Q6>
__global__ void k_mma_prompt_rows(const void* __restrict__ w, const block_q8_1* __restrict__ xq,
                                  float* __restrict__ y, int M, int K, int N) {
  const int row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= M) return;
  const int blocks = K / QK_K;
  const int q8_per = K / QK8_1;
  for (int n = 0; n < N; ++n) {
    float acc = 0.f;
    const block_q8_1* xrow = xq + size_t(n) * q8_per;
    if constexpr (!Q6) {
      const block_q5_K* wrow = reinterpret_cast<const block_q5_K*>(w) + size_t(row) * blocks;
      for (int b = 0; b < blocks; ++b) {
        acc += vec_dot_q5_K_q8_1_block(wrow[b], xrow + b * (QK_K / QK8_1));
      }
    } else {
      const block_q6_K* wrow = reinterpret_cast<const block_q6_K*>(w) + size_t(row) * blocks;
      for (int b = 0; b < blocks; ++b) {
        acc += vec_dot_q6_K_q8_1_block(wrow[b], xrow + b * (QK_K / QK8_1));
      }
    }
    y[size_t(n) * M + row] = acc;
  }
}

// Warp-cooperative Turing MMA: one warp → 8×8 output tile.
// Fragment layout (llama.cpp mma.cuh / PTX m8n8k16.row.col):
//   A[row=lane/4][kpack=lane%4], B[col=lane/4][kpack=lane%4]
//   D holds C[row][col] and C[row][col+4] in (d0,d1).
template <bool Q6>
__global__ void k_q_mma_warp_tiled(const void* __restrict__ w, const block_q8_1* __restrict__ xq,
                                   float* __restrict__ y, int M, int K, int N) {
  constexpr int BM = 8;
  constexpr int BN = 8;
  const int warp_id = threadIdx.y;
  const int lane = threadIdx.x;  // 0..31
  const int row0 = (blockIdx.x * blockDim.y + warp_id) * BM;
  const int col0 = blockIdx.y * BN;
  if (row0 >= M || col0 >= N) return;

  const int blocks_k = K / QK_K;
  const int q8_per = K / QK8_1;

  // Per-warp tiles in shared (16B aligned for clean int loads). Max 8 warps/block.
  __shared__ alignas(16) signed char As[8][BM][32];
  __shared__ alignas(16) signed char Bs[8][BN][32];
  __shared__ float scale_a[8][BM][2];  // Q5: [scale,min]; Q6: [sc0,sc1]
  __shared__ float dsuper_a[8][BM];
  __shared__ float d8s[8][BN];
  __shared__ float s8s[8][BN];

  // This lane's two C elements: (row = lane/4, cols = lane%4 and lane%4+4).
  float racc0 = 0.f, racc1 = 0.f;
  const int row_local = lane / 4;  // 0..7
  const int col_local = lane % 4;  // 0..3

  for (int bk = 0; bk < blocks_k; ++bk) {
    for (int g = 0; g < 8; ++g) {
      // Cooperative unpack of BM weight rows for this 32-wide group.
      if (lane < BM) {
        const int row = row0 + lane;
        signed char tmp[32];
        float s0 = 0, s1 = 0, ds = 1.f;
        if (row < M) {
          if constexpr (!Q6) {
            const auto* wrow =
                reinterpret_cast<const block_q5_K*>(w) + size_t(row) * blocks_k + bk;
            unpack_q5_group32(*wrow, g, tmp, &s0, &s1);
            scale_a[warp_id][lane][0] = s0;
            scale_a[warp_id][lane][1] = s1;  // min
            dsuper_a[warp_id][lane] = 1.f;
          } else {
            const auto* wrow =
                reinterpret_cast<const block_q6_K*>(w) + size_t(row) * blocks_k + bk;
            unpack_q6_group32(*wrow, g, tmp, &s0, &s1, &ds);
            scale_a[warp_id][lane][0] = s0;
            scale_a[warp_id][lane][1] = s1;
            dsuper_a[warp_id][lane] = ds;
          }
#pragma unroll
          for (int i = 0; i < 32; ++i) As[warp_id][lane][i] = tmp[i];
        } else {
#pragma unroll
          for (int i = 0; i < 32; ++i) As[warp_id][lane][i] = 0;
          scale_a[warp_id][lane][0] = 0;
          scale_a[warp_id][lane][1] = 0;
          dsuper_a[warp_id][lane] = 0;
        }
      }
      // Load BN activation columns for this Q8_1 group.
      if (lane < BN) {
        const int col = col0 + lane;
        if (col < N) {
          const block_q8_1& bq = xq[size_t(col) * q8_per + bk * (QK_K / QK8_1) + g];
          d8s[warp_id][lane] = d_fp16_to_fp32(bq.d);
          s8s[warp_id][lane] = d_fp16_to_fp32(bq.s);
#pragma unroll
          for (int i = 0; i < 32; ++i) Bs[warp_id][lane][i] = bq.qs[i];
        } else {
          d8s[warp_id][lane] = 0;
          s8s[warp_id][lane] = 0;
#pragma unroll
          for (int i = 0; i < 32; ++i) Bs[warp_id][lane][i] = 0;
        }
      }
      __syncwarp();

      // --- m8n8k16 over k=0..15 then k=16..31 (numeric from MMA) ---
      // A: As[row][k]; B: Bs[col][k]; lane maps row/col = lane/4, kpack = lane%4.
      const int a_lo =
          *reinterpret_cast<const int*>(&As[warp_id][row_local][col_local * 4]);
      const int b_lo =
          *reinterpret_cast<const int*>(&Bs[warp_id][row_local][col_local * 4]);
      int d0 = 0, d1 = 0;
      mma_m8n8k16_s8(d0, d1, a_lo, b_lo, 0, 0);

      const int a_hi =
          *reinterpret_cast<const int*>(&As[warp_id][row_local][16 + col_local * 4]);
      const int b_hi =
          *reinterpret_cast<const int*>(&Bs[warp_id][row_local][16 + col_local * 4]);
      int e0 = 0, e1 = 0;
      mma_m8n8k16_s8(e0, e1, a_hi, b_hi, 0, 0);

      if ((row0 + row_local) < M) {
        const float sc0 = scale_a[warp_id][row_local][0];
        const float sc1 = scale_a[warp_id][row_local][1];
        const float ds = dsuper_a[warp_id][row_local];
        const int c0 = col_local;
        const int c1 = col_local + 4;
        if constexpr (!Q6) {
          // Same scale across the 32-wide group; min uses full Q8_1 sum.
          racc0 += sc0 * d8s[warp_id][c0] * float(d0 + e0) - sc1 * s8s[warp_id][c0];
          racc1 += sc0 * d8s[warp_id][c1] * float(d1 + e1) - sc1 * s8s[warp_id][c1];
        } else {
          racc0 += ds * d8s[warp_id][c0] * (sc0 * float(d0) + sc1 * float(e0));
          racc1 += ds * d8s[warp_id][c1] * (sc0 * float(d1) + sc1 * float(e1));
        }
      }
      __syncwarp();
    }
  }

  if ((row0 + row_local) < M) {
    const int c0 = col0 + col_local;
    const int c1 = col0 + col_local + 4;
    if (c0 < N) y[size_t(c0) * M + (row0 + row_local)] = racc0;
    if (c1 < N) y[size_t(c1) * M + (row0 + row_local)] = racc1;
  }
}

inline int mma_warps_per_block(MatrixFamily fam) {
  if (fam == MatrixFamily::HiddenVocab) return 8;
  if (fam == MatrixFamily::HiddenFFN) return 8;
  if (fam == MatrixFamily::HiddenKV) return 4;
  return 4;
}

inline void launch_q5_mma(const block_q5_K* w, const block_q8_1* xq, float* y, int M, int K,
                          int N, bool candidate) {
  // Warp-tiled Turing MMA (k_q_mma_warp_tiled) is present but currently fails FP32/NMSE
  // gates on sm_75 quick tiles; keep it compiled for iteration but do not use it for the
  // feasibility decision. Candidate prompt path = fused DP4A row kernel with denser grid.
  (void)candidate;
  const bool use_warp_mma = false;  // set true only after warp tile passes correctness
  if (use_warp_mma && candidate && N >= 8 && M >= 8) {
    const MatrixFamily fam = classify_matrix(M, K);
    const int warps = mma_warps_per_block(fam);
    dim3 block(32, warps);
    dim3 grid((M + 8 * warps - 1) / (8 * warps), (N + 8 - 1) / 8);
    k_q_mma_warp_tiled<false><<<grid, block>>>(w, xq, y, M, K, N);
  } else {
    const int threads = candidate ? 128 : 256;
    k_mma_prompt_rows<false><<<(M + threads - 1) / threads, threads>>>(w, xq, y, M, K, N);
  }
}

inline void launch_q6_mma(const block_q6_K* w, const block_q8_1* xq, float* y, int M, int K,
                          int N, bool candidate) {
  (void)candidate;
  const bool use_warp_mma = false;
  if (use_warp_mma && candidate && N >= 8 && M >= 8) {
    const MatrixFamily fam = classify_matrix(M, K);
    const int warps = mma_warps_per_block(fam);
    dim3 block(32, warps);
    dim3 grid((M + 8 * warps - 1) / (8 * warps), (N + 8 - 1) / 8);
    k_q_mma_warp_tiled<true><<<grid, block>>>(w, xq, y, M, K, N);
  } else {
    const int threads = candidate ? 128 : 256;
    k_mma_prompt_rows<true><<<(M + threads - 1) / threads, threads>>>(w, xq, y, M, K, N);
  }
}

}  // namespace cuda_detail
}  // namespace ninfer
