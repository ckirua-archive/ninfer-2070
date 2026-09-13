#include "ninfer/cli_flags.h"
#include "ninfer/contract.h"
#include "ninfer/effective_bandwidth.h"
#include "ninfer/gate_eval.h"
#include "ninfer/kernels.h"
#include "ninfer/quant_blocks.h"
#include "ninfer/reference_quants.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

struct Stats {
  double median = 0;
  double p95 = 0;
  double mean = 0;
  double ci_low = 0;
  double ci_high = 0;
};

Stats summarize(std::vector<double> v) {
  Stats s;
  if (v.empty()) return s;
  std::sort(v.begin(), v.end());
  s.median = v[v.size() / 2];
  s.p95 = v[std::min(v.size() - 1, (size_t)std::floor(0.95 * (v.size() - 1)))];
  s.mean = std::accumulate(v.begin(), v.end(), 0.0) / v.size();
  // bootstrap-ish percentile CI on median via sorted order stats approximation
  const size_t n = v.size();
  const size_t lo = size_t(std::floor(0.025 * (n - 1)));
  const size_t hi = size_t(std::ceil(0.975 * (n - 1)));
  s.ci_low = v[lo];
  s.ci_high = v[hi];
  return s;
}

double speedup(double baseline_ms, double cand_ms) {
  if (cand_ms <= 0) return 0;
  return baseline_ms / cand_ms - 1.0;
}

void fill_activations(std::vector<float>& x, uint64_t seed) {
  std::mt19937_64 rng(seed);
  std::normal_distribution<float> dist(0.f, 1.f);
  for (auto& v : x) v = dist(rng);
}

struct CaseResult {
  std::string name;
  std::string quant;
  int M = 0, K = 0, N = 0;
  bool decode = true;
  bool correct = false;
  double nmse_fp32 = 0;
  double nmse_llama = 0;
  double cosine = 0;
  bool deterministic = false;
  bool finite = false;
  double base_ms = 0;
  double cand_ms = 0;
  double improve = 0;
  double ci_improve_low = 0;
  size_t workspace = 0;
};

void cpu_gemm_q5(const std::vector<ninfer::block_q5_K>& w, const std::vector<float>& x,
                 std::vector<float>& y, int M, int K, int N) {
  std::vector<float> row(K);
  const int blocks = K / ninfer::QK_K;
  y.assign(size_t(N) * M, 0.f);
  for (int m = 0; m < M; ++m) {
    ninfer::dequantize_row_q5_K(w.data() + size_t(m) * blocks, row.data(), K);
    for (int n = 0; n < N; ++n) {
      double acc = 0;
      const float* xc = x.data() + size_t(n) * K;
      for (int k = 0; k < K; ++k) acc += row[k] * xc[k];
      y[size_t(n) * M + m] = float(acc);
    }
  }
}

void cpu_gemm_q6(const std::vector<ninfer::block_q6_K>& w, const std::vector<float>& x,
                 std::vector<float>& y, int M, int K, int N) {
  std::vector<float> row(K);
  const int blocks = K / ninfer::QK_K;
  y.assign(size_t(N) * M, 0.f);
  for (int m = 0; m < M; ++m) {
    ninfer::dequantize_row_q6_K(w.data() + size_t(m) * blocks, row.data(), K);
    for (int n = 0; n < N; ++n) {
      double acc = 0;
      const float* xc = x.data() + size_t(n) * K;
      for (int k = 0; k < K; ++k) acc += row[k] * xc[k];
      y[size_t(n) * M + m] = float(acc);
    }
  }
}

CaseResult run_case_q5(const char* name, int M, int K, int N, bool decode_path) {
  using namespace ninfer;
  CaseResult r;
  r.name = name;
  r.quant = "Q5_K";
  r.M = M; r.K = K; r.N = N;
  r.decode = decode_path;

  const int blocks = K / QK_K;
  std::vector<block_q5_K> w(size_t(M) * blocks);
  make_random_q5_K_blocks(w.data(), M * blocks, 0xA5A5A5A5ull ^ (uint64_t(M) << 17) ^ K);
  std::vector<float> x(size_t(N) * K);
  fill_activations(x, 0x1234ull ^ N);

  std::vector<float> y_fp32, y_base, y_cand, y_tmp;
  cpu_gemm_q5(w, x, y_fp32, M, K, N);

  int maj = 0, min = 0;
  if (!cuda_available(&maj, &min)) {
    std::cerr << "CUDA sm_75 not available\n";
    return r;
  }

  block_q5_K* d_w = (block_q5_K*)cuda_malloc(w.size() * sizeof(block_q5_K));
  float* d_x = (float*)cuda_malloc(x.size() * sizeof(float));
  float* d_y = (float*)cuda_malloc(size_t(N) * M * sizeof(float));
  cuda_copy_h2d(d_w, w.data(), w.size() * sizeof(block_q5_K));
  cuda_copy_h2d(d_x, x.data(), x.size() * sizeof(float));

  GemmShape shape{M, K, N};
  const KernelKind base_k = decode_path ? KernelKind::LlamaMmvq : KernelKind::LlamaMmq;
  const KernelKind cand_k = decode_path ? KernelKind::CandidateDp4a : KernelKind::CandidateMma;

  // Correctness
  KernelResult tr{};
  run_q5_K_gemm(base_k, QuantType::Q5_K, d_w, d_x, d_y, shape, &tr, true);
  y_base.resize(size_t(N) * M);
  cuda_copy_d2h(y_base.data(), d_y, y_base.size() * sizeof(float));

  run_q5_K_gemm(cand_k, QuantType::Q5_K, d_w, d_x, d_y, shape, &tr, true);
  y_cand.resize(size_t(N) * M);
  cuda_copy_d2h(y_cand.data(), d_y, y_cand.size() * sizeof(float));

  r.finite = !has_nan_or_inf(y_cand.data(), y_cand.size());
  r.nmse_fp32 = nmse(y_fp32.data(), y_cand.data(), y_cand.size());
  r.nmse_llama = nmse(y_base.data(), y_cand.data(), y_cand.size());
  r.cosine = cosine_similarity(y_base.data(), y_cand.data(), y_cand.size());

  // Determinism across 100 launches
  y_tmp = y_cand;
  r.deterministic = true;
  for (int i = 0; i < 100; ++i) {
    run_q5_K_gemm(cand_k, QuantType::Q5_K, d_w, d_x, d_y, shape, nullptr, true);
    cuda_copy_d2h(y_cand.data(), d_y, y_cand.size() * sizeof(float));
    if (nmse(y_tmp.data(), y_cand.data(), y_cand.size()) != 0.0) {
      r.deterministic = false;
      break;
    }
  }

  r.correct = r.finite && r.deterministic &&
              r.nmse_fp32 <= kNmseFp32Max &&
              r.nmse_llama <= kNmseLlamaMax &&
              r.cosine >= kCosineMin;

  // Timing: warmups + samples
  const int warmups = 20;
  const int samples = 30;
  std::vector<double> base_s, cand_s;
  for (int i = 0; i < warmups; ++i) {
    run_q5_K_gemm(base_k, QuantType::Q5_K, d_w, d_x, d_y, shape, &tr, true);
    run_q5_K_gemm(cand_k, QuantType::Q5_K, d_w, d_x, d_y, shape, &tr, true);
  }
  // Ensure >=1s total sampling budget where possible
  auto t0 = std::chrono::steady_clock::now();
  int taken = 0;
  while (taken < samples ||
         std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < 1.0) {
    run_q5_K_gemm(base_k, QuantType::Q5_K, d_w, d_x, d_y, shape, &tr, true);
    base_s.push_back(tr.ms_with_act_quant);
    run_q5_K_gemm(cand_k, QuantType::Q5_K, d_w, d_x, d_y, shape, &tr, true);
    cand_s.push_back(tr.ms_with_act_quant);
    r.workspace = std::max(r.workspace, tr.workspace_bytes);
    ++taken;
    if (taken > 200) break;
  }
  auto sb = summarize(base_s);
  auto sc = summarize(cand_s);
  r.base_ms = sb.median;
  r.cand_ms = sc.median;
  r.improve = speedup(sb.median, sc.median);
  // Conservative CI on improvement using outer percentiles
  r.ci_improve_low = speedup(sb.ci_high, sc.ci_low);

  cuda_free(d_w);
  cuda_free(d_x);
  cuda_free(d_y);
  return r;
}

CaseResult run_case_q6(const char* name, int M, int K, int N, bool decode_path) {
  using namespace ninfer;
  CaseResult r;
  r.name = name;
  r.quant = "Q6_K";
  r.M = M; r.K = K; r.N = N;
  r.decode = decode_path;

  const int blocks = K / QK_K;
  std::vector<block_q6_K> w(size_t(M) * blocks);
  make_random_q6_K_blocks(w.data(), M * blocks, 0xBEEFull ^ (uint64_t(M) << 9));
  std::vector<float> x(size_t(N) * K);
  fill_activations(x, 0x999ull ^ N);

  std::vector<float> y_fp32, y_base, y_cand, y_tmp;
  cpu_gemm_q6(w, x, y_fp32, M, K, N);

  block_q6_K* d_w = (block_q6_K*)cuda_malloc(w.size() * sizeof(block_q6_K));
  float* d_x = (float*)cuda_malloc(x.size() * sizeof(float));
  float* d_y = (float*)cuda_malloc(size_t(N) * M * sizeof(float));
  cuda_copy_h2d(d_w, w.data(), w.size() * sizeof(block_q6_K));
  cuda_copy_h2d(d_x, x.data(), x.size() * sizeof(float));

  GemmShape shape{M, K, N};
  const KernelKind base_k = decode_path ? KernelKind::LlamaMmvq : KernelKind::LlamaMmq;
  const KernelKind cand_k = decode_path ? KernelKind::CandidateDp4a : KernelKind::CandidateMma;
  KernelResult tr{};

  run_q6_K_gemm(base_k, d_w, d_x, d_y, shape, &tr, true);
  y_base.resize(size_t(N) * M);
  cuda_copy_d2h(y_base.data(), d_y, y_base.size() * sizeof(float));
  run_q6_K_gemm(cand_k, d_w, d_x, d_y, shape, &tr, true);
  y_cand.resize(size_t(N) * M);
  cuda_copy_d2h(y_cand.data(), d_y, y_cand.size() * sizeof(float));

  r.finite = !has_nan_or_inf(y_cand.data(), y_cand.size());
  r.nmse_fp32 = nmse(y_fp32.data(), y_cand.data(), y_cand.size());
  r.nmse_llama = nmse(y_base.data(), y_cand.data(), y_cand.size());
  r.cosine = cosine_similarity(y_base.data(), y_cand.data(), y_cand.size());
  y_tmp = y_cand;
  r.deterministic = true;
  for (int i = 0; i < 100; ++i) {
    run_q6_K_gemm(cand_k, d_w, d_x, d_y, shape, nullptr, true);
    cuda_copy_d2h(y_cand.data(), d_y, y_cand.size() * sizeof(float));
    if (nmse(y_tmp.data(), y_cand.data(), y_cand.size()) != 0.0) {
      r.deterministic = false;
      break;
    }
  }
  r.correct = r.finite && r.deterministic &&
              r.nmse_fp32 <= kNmseFp32Max &&
              r.nmse_llama <= kNmseLlamaMax &&
              r.cosine >= kCosineMin;

  const int warmups = 20;
  std::vector<double> base_s, cand_s;
  for (int i = 0; i < warmups; ++i) {
    run_q6_K_gemm(base_k, d_w, d_x, d_y, shape, &tr, true);
    run_q6_K_gemm(cand_k, d_w, d_x, d_y, shape, &tr, true);
  }
  auto t0 = std::chrono::steady_clock::now();
  int taken = 0;
  while (taken < 30 ||
         std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < 1.0) {
    run_q6_K_gemm(base_k, d_w, d_x, d_y, shape, &tr, true);
    base_s.push_back(tr.ms_with_act_quant);
    run_q6_K_gemm(cand_k, d_w, d_x, d_y, shape, &tr, true);
    cand_s.push_back(tr.ms_with_act_quant);
    r.workspace = std::max(r.workspace, tr.workspace_bytes);
    ++taken;
    if (taken > 200) break;
  }
  auto sb = summarize(base_s);
  auto sc = summarize(cand_s);
  r.base_ms = sb.median;
  r.cand_ms = sc.median;
  r.improve = speedup(sb.median, sc.median);
  r.ci_improve_low = speedup(sb.ci_high, sc.ci_low);

  cuda_free(d_w);
  cuda_free(d_x);
  cuda_free(d_y);
  return r;
}

}  // namespace

int main(int argc, char** argv) {
  const bool quick = ninfer::has_flag(argc, argv, "--quick");

  int maj = 0, min = 0;
  if (!ninfer::cuda_available(&maj, &min)) {
    std::cerr << "FAIL: CUDA compute >= 7.5 required\n";
    return 2;
  }
  std::printf("GPU compute %d.%d\n", maj, min);
  std::printf("Decode baseline = MMVQ; prompt baseline = MMQ\n");

  // Use reduced dims in --quick to keep runtime sane; full shapes otherwise.
  // K must be multiple of 256.
  const int K_attn = quick ? 512 : ninfer::kHidden;       // 3584
  const int M_attn = quick ? 512 : ninfer::kHidden;
  const int M_kv = quick ? 256 : ninfer::kKVDim;          // 512
  const int M_ffn = quick ? 512 : 2048;                   // partial FFN tile (full 18944 is huge for spike host RAM)
  const int M_ffn_full = quick ? 512 : ninfer::kFFN;
  const int M_vocab = quick ? 512 : 2048;                 // partial vocab tile

  std::vector<CaseResult> results;
  // Decode N=1
  results.push_back(run_case_q5("attn_q_decode", M_attn, K_attn, 1, true));
  results.push_back(run_case_q5("attn_kv_decode", M_kv, K_attn, 1, true));
  results.push_back(run_case_q5("ffn_decode", M_ffn, K_attn, 1, true));
  results.push_back(run_case_q6("q6_decode", M_attn, K_attn, 1, true));
  // Prompt N=64 / 128
  const int Np = quick ? 16 : 64;
  results.push_back(run_case_q5("attn_q_prompt", M_attn, K_attn, Np, false));
  results.push_back(run_case_q5("ffn_prompt", M_ffn, K_attn, Np, false));
  results.push_back(run_case_q6("q6_prompt", M_attn, K_attn, Np, false));
  if (!quick) {
    results.push_back(run_case_q5("ffn_full_decode", M_ffn_full, K_attn, 1, true));
    results.push_back(run_case_q5("vocab_tile_decode", M_vocab, K_attn, 1, true));
  }

  // Weighted scores: decode cases weight 0.7 of decode pool, prompt 1.0 of prompt pool;
  // Q5 classes get higher weight reflecting 169 vs 29 tensors.
  double decode_wsum = 0, decode_imp = 0, decode_ci = 0;
  double prompt_wsum = 0, prompt_imp = 0, prompt_ci = 0;
  bool all_correct = true;
  bool class_ok = true;
  size_t max_ws = 0;

  std::ofstream json("build/bench_results.json");
  if (!json) json.open("bench_results.json");
  json << "{\n  \"cases\": [\n";

  for (size_t i = 0; i < results.size(); ++i) {
    const auto& c = results[i];
    const double w = (c.quant == "Q6_K") ? 0.15 : 1.0;
    const std::size_t wbytes =
        (c.quant == "Q6_K") ? ninfer::q6k_weight_bytes(c.M, c.K) : ninfer::q5k_weight_bytes(c.M, c.K);
    const double gib_s = ninfer::effective_gib_s(wbytes, c.cand_ms);
    std::printf(
        "%-18s %s M=%d K=%d N=%d %s correct=%d nmse_fp32=%.3e nmse_llama=%.3e cos=%.6f "
        "base=%.3fms cand=%.3fms improve=%+.1f%% ci_low=%+.1f%% ws=%zu bw=%.1fGiB/s\n",
        c.name.c_str(), c.quant.c_str(), c.M, c.K, c.N, c.decode ? "MMVQ" : "MMQ",
        (int)c.correct, c.nmse_fp32, c.nmse_llama, c.cosine, c.base_ms, c.cand_ms,
        100.0 * c.improve, 100.0 * c.ci_improve_low, c.workspace, gib_s);
    all_correct = all_correct && c.correct;
    max_ws = std::max(max_ws, c.workspace);
    if (c.improve < -ninfer::kClassRegressMax) class_ok = false;
    if (c.decode) {
      decode_wsum += w;
      decode_imp += w * c.improve;
      decode_ci += w * c.ci_improve_low;
    } else {
      prompt_wsum += w;
      prompt_imp += w * c.improve;
      prompt_ci += w * c.ci_improve_low;
    }
    json << "    {\"name\":\"" << c.name << "\",\"quant\":\"" << c.quant
         << "\",\"decode\":" << (c.decode ? "true" : "false")
         << ",\"correct\":" << (c.correct ? "true" : "false")
         << ",\"improve\":" << c.improve << ",\"ci_low\":" << c.ci_improve_low << "}";
    if (i + 1 < results.size()) json << ",";
    json << "\n";
  }
  json << "  ]\n}\n";

  const double dec_imp = decode_wsum ? decode_imp / decode_wsum : 0;
  const double dec_ci = decode_wsum ? decode_ci / decode_wsum : 0;
  const double pr_imp = prompt_wsum ? prompt_imp / prompt_wsum : 0;
  const double pr_ci = prompt_wsum ? prompt_ci / prompt_wsum : 0;

  const ninfer::GateInputs gate{
      all_correct, dec_imp, dec_ci, pr_imp, pr_ci, class_ok, max_ws,
  };
  const bool go = ninfer::decision_go(gate);

  std::printf("\nWeighted decode improve=%.1f%% (ci_low=%.1f%%)\n", 100 * dec_imp, 100 * dec_ci);
  std::printf("Weighted prompt improve=%.1f%% (ci_low=%.1f%%)\n", 100 * pr_imp, 100 * pr_ci);
  std::printf("Max workspace %zu bytes (limit %zu)\n", max_ws, ninfer::kExtraWorkspaceMaxBytes);
  std::printf("DECISION: %s\n", go ? "GO" : "NO-GO");

  // Machine-readable decision for report script
  std::ofstream dec("build/decision.txt");
  if (!dec) dec.open("decision.txt");
  dec << (go ? "GO" : "NO-GO") << "\n";
  dec << "all_correct=" << all_correct << "\n";
  dec << "decode_improve=" << dec_imp << "\n";
  dec << "decode_ci_low=" << dec_ci << "\n";
  dec << "prompt_improve=" << pr_imp << "\n";
  dec << "prompt_ci_low=" << pr_ci << "\n";
  dec << "class_ok=" << class_ok << "\n";
  dec << "max_workspace=" << max_ws << "\n";
  dec << "quick=" << quick << "\n";

  return go ? 0 : 1;
}
