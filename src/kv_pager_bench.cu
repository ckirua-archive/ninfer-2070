// A4 micro-spike: recency-hot KV in VRAM + warm blocks in pinned RAM.
// Qwen2 GQA layout only — not a full inference engine, not a GEMM race.
#include "ninfer/contract.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

#define CUDA_CHECK(expr)                                                      \
  do {                                                                        \
    cudaError_t _e = (expr);                                                  \
    if (_e != cudaSuccess) {                                                  \
      std::fprintf(stderr, "CUDA %s:%d: %s\n", __FILE__, __LINE__,            \
                   cudaGetErrorString(_e));                                   \
      std::exit(2);                                                           \
    }                                                                         \
  } while (0)

// q8_0: 32 elems + f16 scale = 34 B / 32 els (matches long-ram CTK/CTV=q8_0).

struct Cfg {
  int seq_len = 41610;      // ~41k needle harness
  int hot_tokens = 4096;    // recency window resident in VRAM
  int tile_tokens = 512;    // H2D DMA tile
  int steps = 48;           // timed decode steps
  int warmup = 4;
  double weight_gib = 5.4;  // Q5_K_M footprint proxy (cudaMalloc)
  bool skip_weight_reserve = false;
};

// Exact integer: 28 * 4 * 128 * 2 * 34/32 = 28672 B/token (all layers, K+V, q8_0).
std::size_t bytes_per_token_exact() {
  return static_cast<std::size_t>(ninfer::kLayers) * ninfer::kNHeadKV *
         ninfer::kHeadDim * 2u * 34u / 32u;
}

__global__ void touch_kv_bytes(const std::uint8_t* __restrict__ data,
                               std::size_t n, unsigned long long* __restrict__ out) {
  // Force a full read of the KV slab (attention-traffic proxy).
  std::size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  std::size_t stride = gridDim.x * blockDim.x;
  unsigned long long acc = 0;
  for (; i < n; i += stride) {
    acc += data[i];
  }
  // Warp-ish reduce into one slot (lossy OK — correctness not the gate).
  for (int offset = 16; offset > 0; offset >>= 1) {
    acc += __shfl_down_sync(0xffffffffu, acc, offset);
  }
  if ((threadIdx.x & 31) == 0) {
    atomicAdd(out, acc);
  }
}

struct RunResult {
  const char* label;
  double ms_per_step;
  double tok_per_s;
  double gib_moved_per_step;
  double gib_s;
  std::size_t hot_bytes;
  std::size_t warm_bytes;
};

double elapsed_ms(std::chrono::steady_clock::time_point a,
                  std::chrono::steady_clock::time_point b) {
  return std::chrono::duration<double, std::milli>(b - a).count();
}

RunResult run_mode(const char* label, const Cfg& cfg) {
  const std::size_t bpt = bytes_per_token_exact();
  const int hot = std::min(cfg.hot_tokens, cfg.seq_len);
  const int warm = cfg.seq_len - hot;
  const std::size_t hot_bytes = static_cast<std::size_t>(hot) * bpt;
  const std::size_t warm_bytes = static_cast<std::size_t>(warm) * bpt;
  const std::size_t tile_bytes =
      static_cast<std::size_t>(cfg.tile_tokens) * bpt;

  void* weight_reserve = nullptr;
  if (!cfg.skip_weight_reserve && cfg.weight_gib > 0.0) {
    const std::size_t wbytes =
        static_cast<std::size_t>(cfg.weight_gib * 1024.0 * 1024.0 * 1024.0);
    cudaError_t e = cudaMalloc(&weight_reserve, wbytes);
    if (e != cudaSuccess) {
      std::fprintf(stderr,
                   "[%s] weight reserve %.2f GiB failed: %s (retry with "
                   "--no-weight-reserve)\n",
                   label, cfg.weight_gib, cudaGetErrorString(e));
      std::exit(3);
    }
  }

  std::uint8_t* d_hot = nullptr;
  if (hot_bytes > 0) {
    CUDA_CHECK(cudaMalloc(&d_hot, hot_bytes));
    CUDA_CHECK(cudaMemset(d_hot, 1, hot_bytes));
  }

  // Staging holds one DMA tile (or full warm if smaller).
  const std::size_t stage_bytes =
      warm_bytes == 0 ? 0
                      : std::min(tile_bytes, warm_bytes);
  std::uint8_t* d_stage = nullptr;
  if (stage_bytes > 0) {
    CUDA_CHECK(cudaMalloc(&d_stage, stage_bytes));
  }

  std::uint8_t* h_warm = nullptr;
  if (warm_bytes > 0) {
    CUDA_CHECK(cudaMallocHost(&h_warm, warm_bytes));
    std::memset(h_warm, 2, warm_bytes);
  }

  unsigned long long* d_sink = nullptr;
  CUDA_CHECK(cudaMalloc(&d_sink, sizeof(unsigned long long)));
  CUDA_CHECK(cudaMemset(d_sink, 0, sizeof(unsigned long long)));

  cudaStream_t stream;
  CUDA_CHECK(cudaStreamCreate(&stream));

  auto one_step = [&]() {
    // Warm path: tile H2D then touch staging (models paged attention fetch).
    if (warm_bytes > 0) {
      std::size_t off = 0;
      while (off < warm_bytes) {
        const std::size_t n = std::min(stage_bytes, warm_bytes - off);
        CUDA_CHECK(cudaMemcpyAsync(d_stage, h_warm + off, n,
                                   cudaMemcpyHostToDevice, stream));
        const int threads = 256;
        const int blocks =
            static_cast<int>(std::min<std::size_t>(
                (n + threads - 1) / threads, 2048));
        touch_kv_bytes<<<blocks, threads, 0, stream>>>(d_stage, n, d_sink);
        off += n;
      }
    }
    // Hot path: touch VRAM-resident recency window (no H2D).
    if (hot_bytes > 0) {
      const int threads = 256;
      const int blocks = static_cast<int>(std::min<std::size_t>(
          (hot_bytes + threads - 1) / threads, 2048));
      touch_kv_bytes<<<blocks, threads, 0, stream>>>(d_hot, hot_bytes, d_sink);
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
  };

  for (int i = 0; i < cfg.warmup; ++i) {
    one_step();
  }

  const auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < cfg.steps; ++i) {
    one_step();
  }
  const auto t1 = std::chrono::steady_clock::now();

  const double total_ms = elapsed_ms(t0, t1);
  const double ms_per = total_ms / cfg.steps;
  // Bytes moved over PCIe this step (warm only); hot is local.
  const double gib_moved = warm_bytes / (1024.0 * 1024.0 * 1024.0);
  const double gib_s = (gib_moved * 1000.0) / ms_per;
  const double tok_s = 1000.0 / ms_per;

  CUDA_CHECK(cudaStreamDestroy(stream));
  if (d_sink) CUDA_CHECK(cudaFree(d_sink));
  if (h_warm) CUDA_CHECK(cudaFreeHost(h_warm));
  if (d_stage) CUDA_CHECK(cudaFree(d_stage));
  if (d_hot) CUDA_CHECK(cudaFree(d_hot));
  if (weight_reserve) CUDA_CHECK(cudaFree(weight_reserve));

  return RunResult{label, ms_per, tok_s, gib_moved, gib_s, hot_bytes,
                   warm_bytes};
}

RunResult run_all_vram(const Cfg& cfg) {
  // Upper bound: entire used KV in VRAM (still reserve weights).
  Cfg c = cfg;
  c.hot_tokens = c.seq_len;
  return run_mode("all-vram-used-kv", c);
}

void print_result(const RunResult& r) {
  std::printf(
      "mode=%-22s  ms/step=%.3f  proxy_tok/s=%.2f  H2D_GiB/step=%.3f  "
      "H2D_GiB/s=%.2f  hot_MiB=%.1f  warm_MiB=%.1f\n",
      r.label, r.ms_per_step, r.tok_per_s, r.gib_moved_per_step, r.gib_s,
      r.hot_bytes / (1024.0 * 1024.0), r.warm_bytes / (1024.0 * 1024.0));
}

void usage(const char* argv0) {
  std::fprintf(
      stderr,
      "Usage: %s [--seq N] [--hot N] [--tile N] [--steps N] "
      "[--weight-gib F] [--no-weight-reserve]\n",
      argv0);
}

}  // namespace

int main(int argc, char** argv) {
  Cfg cfg;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto need = [&](const char* flag) -> const char* {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "missing value for %s\n", flag);
        std::exit(1);
      }
      return argv[++i];
    };
    if (a == "--seq") {
      cfg.seq_len = std::atoi(need("--seq"));
    } else if (a == "--hot") {
      cfg.hot_tokens = std::atoi(need("--hot"));
    } else if (a == "--tile") {
      cfg.tile_tokens = std::atoi(need("--tile"));
    } else if (a == "--steps") {
      cfg.steps = std::atoi(need("--steps"));
    } else if (a == "--weight-gib") {
      cfg.weight_gib = std::atof(need("--weight-gib"));
    } else if (a == "--no-weight-reserve") {
      cfg.skip_weight_reserve = true;
    } else if (a == "-h" || a == "--help") {
      usage(argv[0]);
      return 0;
    } else {
      std::fprintf(stderr, "unknown arg: %s\n", a.c_str());
      usage(argv[0]);
      return 1;
    }
  }

  const std::size_t bpt = bytes_per_token_exact();
  std::printf("ninfer A4 KV-pager microbench (Qwen2 GQA)\n");
  std::printf("layers=%d kv_heads=%d head_dim=%d bytes/token(q8)=%zu (%.1f KiB)\n",
              ninfer::kLayers, ninfer::kNHeadKV, ninfer::kHeadDim, bpt,
              bpt / 1024.0);
  std::printf("seq=%d hot=%d tile=%d steps=%d weight_reserve_GiB=%.2f\n",
              cfg.seq_len, cfg.hot_tokens, cfg.tile_tokens, cfg.steps,
              cfg.skip_weight_reserve ? 0.0 : cfg.weight_gib);
  std::printf("gates: long-ram baseline=5.6 tok/s; A4 GO >=8.4 tok/s (+needle PASS)\n");
  std::printf("note: proxy_tok/s is KV-traffic-only ceiling (no MMVQ/FFN/RoPE).\n\n");

  // 1) All-warm H2D every step (models GPU-attn + full KV in RAM).
  {
    Cfg c = cfg;
    c.hot_tokens = 0;
    auto r = run_mode("all-warm-H2D", c);
    print_result(r);
  }

  // 2) Recency-hot pager (primary A4 design point).
  {
    auto r = run_mode("hot+warm-pager", cfg);
    print_result(r);
  }

  // 3) Larger hot window if VRAM allows after weight reserve.
  if (cfg.hot_tokens < cfg.seq_len) {
    Cfg c = cfg;
    c.hot_tokens = std::min(cfg.seq_len, 16384);
    auto r = run_mode("hot16k+warm-pager", c);
    print_result(r);
  }

  // 4) All used KV in VRAM (capacity upper bound at this needle length).
  {
    auto r = run_all_vram(cfg);
    print_result(r);
  }

  std::printf("\nInterpretation: if hot+warm proxy_tok/s < 8.4, A4 is NO-GO on "
              "bandwidth alone.\n"
              "If proxy >> 8.4 but full needle PASS is unavailable without a "
              "runtime, still NO-GO per plan gate.\n");
  return 0;
}
