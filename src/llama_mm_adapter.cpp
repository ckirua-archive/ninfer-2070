// Test-only llama.cpp MMVQ/MMQ comparison adapter.
// Pins local revision 3057bb66 via NINFER_LLAMA_ROOT libraries.
// Decode (N<=8 typically): reports path label MMVQ.
// Prompt/verification batches: reports path label MMQ.
//
// This does NOT reimplement llama kernels; it drives ggml_mul_mat on the
// CUDA backend so the dispatcher selects MMVQ vs MMQ as llama.cpp would.

#include "ninfer/contract.h"
#include "ninfer/timing_stats.h"

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <cuda_runtime.h>

namespace {

struct RunConfig {
  ggml_type wtype = GGML_TYPE_Q5_K;
  int64_t M = 512;
  int64_t K = 512;
  int64_t N = 1;
  int warmups = 10;
  int samples = 30;
  const char* path_label = "MMVQ";  // or MMQ — informational, based on N
};

const char* label_for_n(int64_t N) {
  // llama.cpp CUDA: small batch → MMVQ (decode); larger → MMQ (prompt).
  // Keep labels honest: never call decode baseline MMQ.
  return (N <= 8) ? "MMVQ" : "MMQ";
}

bool run_once(const RunConfig& cfg, float* out_ms, bool sync_copy_out, std::vector<float>* host_out) {
  ggml_backend_t backend = ggml_backend_cuda_init(0);
  if (!backend) {
    std::fprintf(stderr, "ggml_backend_cuda_init failed\n");
    return false;
  }

  const size_t ctx_size = 256 * 1024 * 1024;
  ggml_init_params ip = {
      /*mem_size=*/ctx_size,
      /*mem_buffer=*/nullptr,
      /*no_alloc=*/true,
  };
  ggml_context* ctx = ggml_init(ip);
  if (!ctx) {
    ggml_backend_free(backend);
    return false;
  }

  // Weight: [K, M] in ggml (ne[0]=K cols, ne[1]=M rows). Act: [K, N]. Out: [M, N].
  ggml_tensor* w = ggml_new_tensor_2d(ctx, cfg.wtype, cfg.K, cfg.M);
  ggml_tensor* x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, cfg.K, cfg.N);
  ggml_set_name(w, "w");
  ggml_set_name(x, "x");
  ggml_tensor* y = ggml_mul_mat(ctx, w, x);
  ggml_set_name(y, "y");

  ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
  if (!buf) {
    std::fprintf(stderr, "ggml_backend_alloc_ctx_tensors failed\n");
    ggml_free(ctx);
    ggml_backend_free(backend);
    return false;
  }

  // Fill weights with deterministic bytes (valid enough for timing; correctness vs FP32
  // is handled by ninfer_bench oracles, not this adapter).
  {
    const size_t nbytes = ggml_nbytes(w);
    std::vector<uint8_t> raw(nbytes);
    for (size_t i = 0; i < nbytes; ++i) raw[i] = uint8_t((i * 131u + 17u) & 0xFFu);
    ggml_backend_tensor_set(w, raw.data(), 0, nbytes);
  }
  {
    const size_t ne = size_t(cfg.K) * size_t(cfg.N);
    std::vector<float> xv(ne);
    for (size_t i = 0; i < ne; ++i) xv[i] = std::sin(0.001f * float(i));
    ggml_backend_tensor_set(x, xv.data(), 0, ne * sizeof(float));
  }

  ggml_cgraph* gf = ggml_new_graph(ctx);
  ggml_build_forward_expand(gf, y);

  for (int i = 0; i < cfg.warmups; ++i) {
    if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
      std::fprintf(stderr, "warmup compute failed\n");
      ggml_backend_buffer_free(buf);
      ggml_free(ctx);
      ggml_backend_free(backend);
      return false;
    }
  }

  cudaEvent_t ev0, ev1;
  cudaEventCreate(&ev0);
  cudaEventCreate(&ev1);
  ninfer::TimingStats stats;

  for (int i = 0; i < cfg.samples; ++i) {
    cudaEventRecord(ev0);
    if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
      std::fprintf(stderr, "sample compute failed\n");
      cudaEventDestroy(ev0);
      cudaEventDestroy(ev1);
      ggml_backend_buffer_free(buf);
      ggml_free(ctx);
      ggml_backend_free(backend);
      return false;
    }
    cudaEventRecord(ev1);
    cudaEventSynchronize(ev1);
    float ms = 0.f;
    cudaEventElapsedTime(&ms, ev0, ev1);
    stats.add(ms);
  }

  if (out_ms) *out_ms = stats.median();

  if (sync_copy_out && host_out) {
    host_out->resize(size_t(cfg.M) * size_t(cfg.N));
    ggml_backend_tensor_get(y, host_out->data(), 0, host_out->size() * sizeof(float));
  }

  std::printf(
      "llama_adapter path=%s type=%s M=%lld K=%lld N=%lld median_ms=%.4f p95=%.4f mean=%.4f "
      "ci95_hw=%.4f samples=%zu llama_rev=%s\n",
      cfg.path_label, ggml_type_name(cfg.wtype), (long long)cfg.M, (long long)cfg.K,
      (long long)cfg.N, stats.median(), stats.p95(), stats.mean(), stats.ci95_halfwidth(),
      stats.count(), ninfer::kLlamaCppRev.data());

  cudaEventDestroy(ev0);
  cudaEventDestroy(ev1);
  ggml_backend_buffer_free(buf);
  ggml_free(ctx);
  ggml_backend_free(backend);
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  bool quick = false;
  for (int i = 1; i < argc; ++i) {
    if (std::string(argv[i]) == "--quick") quick = true;
  }

  std::printf("NInfer llama.cpp MMVQ/MMQ adapter (test-only)\n");
  std::printf("Pinned llama.cpp rev %s (build with -DNINFER_LLAMA_ROOT=...)\n",
              ninfer::kLlamaCppRev.data());
  std::printf("NOTE: decode baseline label is MMVQ; prompt/verification is MMQ.\n");

  const int K = quick ? 512 : 3584;
  struct Case {
    ggml_type type;
    int M, N;
  };
  std::vector<Case> cases = {
      {GGML_TYPE_Q5_K, quick ? 512 : 3584, 1},
      {GGML_TYPE_Q5_K, quick ? 256 : 512, 1},
      {GGML_TYPE_Q6_K, quick ? 512 : 3584, 1},
      {GGML_TYPE_Q5_K, quick ? 512 : 3584, quick ? 16 : 64},
      {GGML_TYPE_Q6_K, quick ? 512 : 3584, quick ? 16 : 64},
  };

  int fails = 0;
  for (const auto& c : cases) {
    RunConfig cfg;
    cfg.wtype = c.type;
    cfg.M = c.M;
    cfg.K = K;
    cfg.N = c.N;
    cfg.path_label = label_for_n(c.N);
    cfg.warmups = quick ? 5 : 20;
    cfg.samples = quick ? 10 : 30;
    float ms = 0;
    if (!run_once(cfg, &ms, false, nullptr)) ++fails;
  }
  return fails ? 1 : 0;
}
