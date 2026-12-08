#include "ninfer/contract.h"
#include "ninfer/fixture_io.h"
#include "ninfer/gguf_reader.h"
#include "ninfer/reference_quants.h"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <string>
#include <sys/stat.h>
#include <vector>

static int g_fails = 0;

#define CHECK(cond, msg) do { \
  if (!(cond)) { std::cerr << "FAIL: " << msg << "\n"; ++g_fails; } \
  else { std::cout << "PASS: " << msg << "\n"; } \
} while (0)

static std::filesystem::path fixture_dir() {
  const std::filesystem::path repo =
      std::filesystem::path(__FILE__).parent_path().parent_path() / "fixtures";
  std::error_code ec;
  std::filesystem::create_directories(repo, ec);
  return repo;
}

int main(int argc, char** argv) {
  using namespace ninfer;
  const char* artifact = nullptr;
  if (const char* env = std::getenv("NINFER_GGUF"); env && *env) artifact = env;
  if (!artifact || !*artifact) artifact = kArtifactPath.data();
  bool skip_artifact = false;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--path" && i + 1 < argc) artifact = argv[++i];
    else if (a == "--skip-artifact") skip_artifact = true;
  }
  if (!skip_artifact && (!artifact || !*artifact)) {
    std::cerr << "SKIP artifact checks: pass --path, set NINFER_GGUF, or --skip-artifact\n";
    skip_artifact = true;
  }

  constexpr int nblocks = 8;
  constexpr int k = nblocks * QK_K;

  CHECK(sizeof(block_q5_K) == 176, "sizeof block_q5_K");
  CHECK(sizeof(block_q6_K) == 210, "sizeof block_q6_K");
  CHECK(sizeof(block_q8_1) == 36, "sizeof block_q8_1");

  std::vector<block_q5_K> q5(nblocks);
  make_random_q5_K_blocks(q5.data(), nblocks, 0xC0FFEEu);
  std::vector<float> y1(k), y2(k);
  dequantize_row_q5_K(q5.data(), y1.data(), k);
  dequantize_row_q5_K(q5.data(), y2.data(), k);
  CHECK(!has_nan_or_inf(y1.data(), y1.size()), "Q5_K synthetic dequant finite");
  CHECK(nmse(y1.data(), y2.data(), y1.size()) == 0.0, "Q5_K synthetic dequant deterministic");
  CHECK(cosine_similarity(y1.data(), y2.data(), y1.size()) >= 0.999999999, "Q5_K synthetic cosine ~1");
  double e = 0;
  for (float v : y1) e += static_cast<double>(v) * v;
  CHECK(e > 0.0, "Q5_K synthetic dequant non-zero energy");

  std::vector<block_q6_K> q6(nblocks);
  make_random_q6_K_blocks(q6.data(), nblocks, 0xBADC0DEu);
  dequantize_row_q6_K(q6.data(), y1.data(), k);
  dequantize_row_q6_K(q6.data(), y2.data(), k);
  CHECK(!has_nan_or_inf(y1.data(), y1.size()), "Q6_K synthetic dequant finite");
  CHECK(nmse(y1.data(), y2.data(), y1.size()) == 0.0, "Q6_K synthetic dequant deterministic");
  CHECK(cosine_similarity(y1.data(), y2.data(), y1.size()) >= 0.999999999, "Q6_K synthetic cosine ~1");
  e = 0;
  for (float v : y1) e += static_cast<double>(v) * v;
  CHECK(e > 0.0, "Q6_K synthetic dequant non-zero energy");

  // Q8_1 quantize smoke + dequant-ish energy via scales
  std::vector<float> x(256);
  for (int i = 0; i < 256; ++i) x[i] = std::sin(0.01f * i) * 3.f;
  std::vector<block_q8_1> q8(256 / QK8_1);
  quantize_row_q8_1(x.data(), q8.data(), 256);
  CHECK(fp16_to_fp32(q8[0].d) > 0.f, "Q8_1 scale positive");

  const auto fix = fixture_dir();
  {
    const auto p5 = fix / "q5k_blocks.bin";
    const auto p6 = fix / "q6k_blocks.bin";
    CHECK(save_binary(p5.string(), q5.data(), q5.size() * sizeof(block_q5_K)),
          "save q5k synthetic fixture");
    CHECK(save_binary(p6.string(), q6.data(), q6.size() * sizeof(block_q6_K)),
          "save q6k synthetic fixture");
    std::vector<block_q5_K> q5b(nblocks);
    std::vector<block_q6_K> q6b(nblocks);
    CHECK(load_binary(p5.string(), q5b.data(), q5b.size() * sizeof(block_q5_K)),
          "reload q5k synthetic fixture");
    CHECK(load_binary(p6.string(), q6b.data(), q6b.size() * sizeof(block_q6_K)),
          "reload q6k synthetic fixture");
    CHECK(std::memcmp(q5.data(), q5b.data(), q5.size() * sizeof(block_q5_K)) == 0,
          "q5k fixture roundtrip identical");
    CHECK(std::memcmp(q6.data(), q6b.data(), q6.size() * sizeof(block_q6_K)) == 0,
          "q6k fixture roundtrip identical");
    std::cout << "Wrote " << p5 << "\nWrote " << p6 << "\n";
  }

  // Captured-real blocks from the pinned Q5_K_M artifact.
  if (!skip_artifact) {
    try {
      auto meta = read_gguf_metadata(artifact);
      struct stat st {};
      CHECK(stat(artifact, &st) == 0, "stat artifact for layout check");
      if (stat(artifact, &st) == 0) {
        validate_tensor_layout(meta, static_cast<std::uint64_t>(st.st_size));
        std::cout << "PASS: artifact tensor layout bounds\n";
      }
      CHECK(meta.count_type(QuantType::Q5_K) == kExpectedQ5K, "artifact Q5_K count");
      CHECK(meta.count_type(QuantType::Q6_K) == kExpectedQ6K, "artifact Q6_K count");
      CHECK(meta.count_type(QuantType::F32) == kExpectedF32, "artifact F32 count");

      const TensorInfo* t5 = find_tensor(meta, "blk.0.attn_q.weight");
      const TensorInfo* t6 = find_tensor(meta, "blk.0.attn_v.weight");
      CHECK(t5 != nullptr && t5->type == QuantType::Q5_K, "artifact Q5_K tensor present");
      CHECK(t6 != nullptr && t6->type == QuantType::Q6_K, "artifact Q6_K tensor present");
      if (t5 && t6) {
        constexpr int real_blocks = 4;
        auto raw5 = read_tensor_bytes(artifact, meta, *t5, 0, real_blocks * sizeof(block_q5_K));
        auto raw6 = read_tensor_bytes(artifact, meta, *t6, 0, real_blocks * sizeof(block_q6_K));
        CHECK(raw5.size() == real_blocks * sizeof(block_q5_K), "Q5_K real bytes size");
        CHECK(raw6.size() == real_blocks * sizeof(block_q6_K), "Q6_K real bytes size");

        std::vector<block_q5_K> rq5(real_blocks);
        std::vector<block_q6_K> rq6(real_blocks);
        std::memcpy(rq5.data(), raw5.data(), raw5.size());
        std::memcpy(rq6.data(), raw6.data(), raw6.size());

        const int rk = real_blocks * QK_K;
        std::vector<float> ry(rk), ry2(rk);
        dequantize_row_q5_K(rq5.data(), ry.data(), rk);
        dequantize_row_q5_K(rq5.data(), ry2.data(), rk);
        CHECK(!has_nan_or_inf(ry.data(), ry.size()), "Q5_K real dequant finite");
        CHECK(nmse(ry.data(), ry2.data(), ry.size()) == 0.0, "Q5_K real dequant deterministic");
        e = 0;
        for (float v : ry) e += static_cast<double>(v) * v;
        CHECK(e > 0.0, "Q5_K real dequant non-zero energy");

        dequantize_row_q6_K(rq6.data(), ry.data(), rk);
        dequantize_row_q6_K(rq6.data(), ry2.data(), rk);
        CHECK(!has_nan_or_inf(ry.data(), ry.size()), "Q6_K real dequant finite");
        CHECK(nmse(ry.data(), ry2.data(), ry.size()) == 0.0, "Q6_K real dequant deterministic");
        e = 0;
        for (float v : ry) e += static_cast<double>(v) * v;
        CHECK(e > 0.0, "Q6_K real dequant non-zero energy");

        // Persist captured-real fixtures for CUDA/kernel work.
        const auto p5 = fix / "q5k_real_blk0_attn_q.bin";
        const auto p6 = fix / "q6k_real_blk0_attn_v.bin";
        CHECK(save_binary(p5.string(), rq5.data(), rq5.size() * sizeof(block_q5_K)),
              "save q5k real fixture");
        CHECK(save_binary(p6.string(), rq6.data(), rq6.size() * sizeof(block_q6_K)),
              "save q6k real fixture");
        std::cout << "Wrote " << p5 << "\nWrote " << p6 << "\n";
      }
    } catch (const std::exception& ex) {
      std::cerr << "FAIL: artifact oracle path: " << ex.what() << "\n";
      ++g_fails;
    }
  } else {
    std::cout << "SKIP: artifact-backed oracle checks\n";
  }

  if (g_fails) {
    std::cerr << g_fails << " failures\n";
    return 1;
  }
  std::cout << "All oracle tests passed\n";
  return 0;
}
