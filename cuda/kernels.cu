// NInfer-2070 host wrappers: Q5_K / Q6_K candidate + baseline kernels (sm_75).
// Derived concepts from llama.cpp ggml-cuda mmq/mmvq/mma/quantize (MIT, 3057bb66).

#include "ninfer/kernels.h"

#include "common.cuh"
#include "dequant.cuh"
#include "dp4a_gemv.cuh"
#include "mma_gemm.cuh"
#include "quantize_q8_1.cuh"

#include <cstdio>
#include <cublas_v2.h>
#include <cuda_runtime.h>

namespace ninfer {
namespace {

#define CUDA_CHECK(expr)                                                         \
  do {                                                                           \
    cudaError_t _e = (expr);                                                     \
    if (_e != cudaSuccess) {                                                     \
      std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,         \
                   cudaGetErrorString(_e));                                      \
      return false;                                                              \
    }                                                                            \
  } while (0)

#define CUBLAS_CHECK(expr)                                                       \
  do {                                                                           \
    cublasStatus_t _s = (expr);                                                  \
    if (_s != CUBLAS_STATUS_SUCCESS) {                                           \
      std::fprintf(stderr, "cuBLAS error %s:%d: %d\n", __FILE__, __LINE__,       \
                   (int)_s);                                                     \
      return false;                                                              \
    }                                                                            \
  } while (0)

struct Timed {
  cudaEvent_t a{}, b{};
  Timed() {
    cudaEventCreate(&a);
    cudaEventCreate(&b);
  }
  ~Timed() {
    cudaEventDestroy(a);
    cudaEventDestroy(b);
  }
  void start() { cudaEventRecord(a); }
  float stop_ms() {
    cudaEventRecord(b);
    cudaEventSynchronize(b);
    float ms = 0;
    cudaEventElapsedTime(&ms, a, b);
    return ms;
  }
};

cublasHandle_t& cublas_handle() {
  static cublasHandle_t h = nullptr;
  static bool init = false;
  if (!init) {
    cublasCreate(&h);
    init = true;
  }
  return h;
}

bool ensure_q8(const float* d_x, block_q8_1** d_xq, int K, int N, std::size_t* workspace) {
  const int nb = K / QK8_1;
  const std::size_t bytes = sizeof(block_q8_1) * size_t(nb) * size_t(N);
  CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(d_xq), bytes));
  *workspace += bytes;
  cuda_detail::launch_quantize_q8_1(d_x, *d_xq, K, N);
  CUDA_CHECK(cudaGetLastError());
  return true;
}

// Y[n,m] = sum_k W[m,k] * X[n,k]  via cuBLAS (W,X row-major).
bool cublas_gemm_rowmajor(const float* d_W, const float* d_X, float* d_Y, int M, int K, int N) {
  const float alpha = 1.f, beta = 0.f;
  // Treat row-major W (M×K) as col-major K×M; X (N×K) as col-major K×N.
  // C = A^T * B → M×N, stored col-major = our Y layout (n*M+m).
  CUBLAS_CHECK(cublasSgemm(cublas_handle(), CUBLAS_OP_T, CUBLAS_OP_N, M, N, K, &alpha, d_W, K,
                           d_X, K, &beta, d_Y, M));
  return true;
}

int dp4a_threads_for(KernelKind kind, int M, int K) {
  using cuda_detail::MatrixFamily;
  using cuda_detail::classify_matrix;
  const MatrixFamily fam = classify_matrix(M, K);
  // Candidate prefers slightly smaller blocks for occupancy on 2070; baseline larger.
  if (kind == KernelKind::CandidateDp4a) {
    if (fam == MatrixFamily::HiddenVocab) return 128;
    if (fam == MatrixFamily::HiddenFFN) return 128;
    return 128;
  }
  if (fam == MatrixFamily::HiddenKV) return 128;
  return 256;
}

template <typename LaunchDp4a>
bool run_decode_family(LaunchDp4a launch, const float* d_x, float* d_y, GemmShape shape,
                       KernelResult* timing, bool include_act_quant, std::size_t* ws) {
  block_q8_1* d_xq = nullptr;
  Timed t;
  float ms_q = 0.f;
  if (include_act_quant) {
    t.start();
    if (!ensure_q8(d_x, &d_xq, shape.K, shape.N, ws)) return false;
    ms_q = t.stop_ms();
  } else {
    if (!ensure_q8(d_x, &d_xq, shape.K, shape.N, ws)) return false;
  }
  t.start();
  if (!launch(d_xq)) return false;
  CUDA_CHECK(cudaDeviceSynchronize());
  const float ms_k = t.stop_ms();
  if (timing) {
    timing->ms_kernel = ms_k;
    timing->ms_with_act_quant = ms_k + ms_q;
    timing->workspace_bytes = *ws;
  }
  cudaFree(d_xq);
  return true;
}

bool run_prompt_mma_q5(const block_q5_K* d_w, const float* d_x, float* d_y, GemmShape shape,
                       KernelResult* timing, bool include_act_quant, std::size_t* ws,
                       bool mmq_baseline) {
  Timed t;
  block_q8_1* d_xq = nullptr;
  float ms_q = 0.f;
  if (include_act_quant) {
    t.start();
    if (!ensure_q8(d_x, &d_xq, shape.K, shape.N, ws)) return false;
    ms_q = t.stop_ms();
  } else {
    if (!ensure_q8(d_x, &d_xq, shape.K, shape.N, ws)) return false;
  }
  t.start();
  cuda_detail::launch_q5_mma(d_w, d_xq, d_y, shape.M, shape.K, shape.N, !mmq_baseline);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());
  const float ms = t.stop_ms();
  if (timing) {
    timing->ms_kernel = ms;
    timing->ms_with_act_quant = ms + ms_q;
    timing->workspace_bytes = *ws;
  }
  cudaFree(d_xq);
  return true;
}

bool run_prompt_mma_q6(const block_q6_K* d_w, const float* d_x, float* d_y, GemmShape shape,
                       KernelResult* timing, bool include_act_quant, std::size_t* ws,
                       bool mmq_baseline) {
  Timed t;
  block_q8_1* d_xq = nullptr;
  float ms_q = 0.f;
  if (include_act_quant) {
    t.start();
    if (!ensure_q8(d_x, &d_xq, shape.K, shape.N, ws)) return false;
    ms_q = t.stop_ms();
  } else {
    if (!ensure_q8(d_x, &d_xq, shape.K, shape.N, ws)) return false;
  }
  t.start();
  cuda_detail::launch_q6_mma(d_w, d_xq, d_y, shape.M, shape.K, shape.N, !mmq_baseline);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());
  const float ms = t.stop_ms();
  if (timing) {
    timing->ms_kernel = ms;
    timing->ms_with_act_quant = ms + ms_q;
    timing->workspace_bytes = *ws;
  }
  cudaFree(d_xq);
  return true;
}

}  // namespace

bool cuda_available(int* cc_major, int* cc_minor) {
  int n = 0;
  if (cudaGetDeviceCount(&n) != cudaSuccess || n < 1) return false;
  cudaDeviceProp p{};
  if (cudaGetDeviceProperties(&p, 0) != cudaSuccess) return false;
  if (cc_major) *cc_major = p.major;
  if (cc_minor) *cc_minor = p.minor;
  return p.major > 7 || (p.major == 7 && p.minor >= 5);
}

void* cuda_malloc(std::size_t bytes) {
  void* p = nullptr;
  if (cudaMalloc(&p, bytes) != cudaSuccess) return nullptr;
  return p;
}
void cuda_free(void* p) {
  if (p) cudaFree(p);
}
void cuda_copy_h2d(void* dst, const void* src, std::size_t bytes) {
  cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice);
}
void cuda_copy_d2h(void* dst, const void* src, std::size_t bytes) {
  cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost);
}
void cuda_device_synchronize() { cudaDeviceSynchronize(); }

const char* matrix_family_name(int M, int K) {
  using cuda_detail::MatrixFamily;
  switch (cuda_detail::classify_matrix(M, K)) {
    case MatrixFamily::HiddenHidden: return "3584x3584";
    case MatrixFamily::HiddenKV: return "3584x512";
    case MatrixFamily::HiddenFFN: return "3584x18944";
    case MatrixFamily::HiddenVocab: return "3584x152064";
    default: return "generic";
  }
}

bool run_q5_K_gemm(KernelKind kind, QuantType, const block_q5_K* d_w, const float* d_x, float* d_y,
                   GemmShape shape, KernelResult* timing, bool include_act_quant) {
  if (!cuda_detail::shape_ok_kquant(shape.K) || shape.M <= 0 || shape.N <= 0) return false;
  std::size_t ws = 0;
  Timed t;
  const int M = shape.M, K = shape.K, N = shape.N;

  if (kind == KernelKind::DequantCublas) {
    float* d_f = nullptr;
    const std::size_t fbytes = sizeof(float) * size_t(M) * size_t(K);
    CUDA_CHECK(cudaMalloc(&d_f, fbytes));
    ws += fbytes;
    t.start();
    cuda_detail::k_dequant_matrix_q5<<<(M + 255) / 256, 256>>>(d_w, d_f, M, K);
    CUDA_CHECK(cudaGetLastError());
    if (!cublas_gemm_rowmajor(d_f, d_x, d_y, M, K, N)) {
      cudaFree(d_f);
      return false;
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    const float ms = t.stop_ms();
    if (timing) {
      timing->ms_kernel = ms;
      timing->ms_with_act_quant = ms;
      timing->workspace_bytes = ws;
    }
    cudaFree(d_f);
    return true;
  }

  if (kind == KernelKind::LlamaMmvq || kind == KernelKind::CandidateDp4a) {
    const int th = dp4a_threads_for(kind, M, K);
    const bool candidate = (kind == KernelKind::CandidateDp4a);
    if (N > 8) {
      // Decode path only specializes N=1,2,4,8; larger N → prompt kernels.
      return run_prompt_mma_q5(d_w, d_x, d_y, shape, timing, include_act_quant, &ws,
                               /*mmq_baseline=*/!candidate);
    }
    return run_decode_family(
        [&](block_q8_1* d_xq) -> bool {
          cuda_detail::launch_q5_dp4a(d_w, d_xq, d_y, M, K, N, th, candidate);
          return cudaGetLastError() == cudaSuccess;
        },
        d_x, d_y, shape, timing, include_act_quant, &ws);
  }

  if (kind == KernelKind::LlamaMmq || kind == KernelKind::CandidateMma) {
    return run_prompt_mma_q5(d_w, d_x, d_y, shape, timing, include_act_quant, &ws,
                             kind == KernelKind::LlamaMmq);
  }
  return false;
}

bool run_q6_K_gemm(KernelKind kind, const block_q6_K* d_w, const float* d_x, float* d_y,
                   GemmShape shape, KernelResult* timing, bool include_act_quant) {
  if (!cuda_detail::shape_ok_kquant(shape.K) || shape.M <= 0 || shape.N <= 0) return false;
  std::size_t ws = 0;
  Timed t;
  const int M = shape.M, K = shape.K, N = shape.N;

  if (kind == KernelKind::DequantCublas) {
    float* d_f = nullptr;
    CUDA_CHECK(cudaMalloc(&d_f, sizeof(float) * size_t(M) * size_t(K)));
    ws += sizeof(float) * size_t(M) * size_t(K);
    t.start();
    cuda_detail::k_dequant_matrix_q6<<<(M + 255) / 256, 256>>>(d_w, d_f, M, K);
    CUDA_CHECK(cudaGetLastError());
    if (!cublas_gemm_rowmajor(d_f, d_x, d_y, M, K, N)) {
      cudaFree(d_f);
      return false;
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    const float ms = t.stop_ms();
    if (timing) {
      timing->ms_kernel = ms;
      timing->ms_with_act_quant = ms;
      timing->workspace_bytes = ws;
    }
    cudaFree(d_f);
    return true;
  }

  if (kind == KernelKind::LlamaMmvq || kind == KernelKind::CandidateDp4a) {
    const int th = dp4a_threads_for(kind, M, K);
    const bool candidate = (kind == KernelKind::CandidateDp4a);
    if (N > 8) {
      return run_prompt_mma_q6(d_w, d_x, d_y, shape, timing, include_act_quant, &ws,
                               /*mmq_baseline=*/!candidate);
    }
    return run_decode_family(
        [&](block_q8_1* d_xq) -> bool {
          cuda_detail::launch_q6_dp4a(d_w, d_xq, d_y, M, K, N, th, candidate);
          return cudaGetLastError() == cudaSuccess;
        },
        d_x, d_y, shape, timing, include_act_quant, &ws);
  }

  if (kind == KernelKind::LlamaMmq || kind == KernelKind::CandidateMma) {
    return run_prompt_mma_q6(d_w, d_x, d_y, shape, timing, include_act_quant, &ws,
                             kind == KernelKind::LlamaMmq);
  }
  return false;
}

}  // namespace ninfer
