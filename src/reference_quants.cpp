#include "ninfer/reference_quants.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>

namespace ninfer {

void dequantize_row_q5_K(const block_q5_K* x, float* y, std::int64_t k) {
  if (k % QK_K != 0) {
    throw std::invalid_argument("dequantize_row_q5_K: k not multiple of QK_K");
  }
  const std::int64_t nb = k / QK_K;
  for (std::int64_t i = 0; i < nb; ++i) {
    const std::uint8_t* ql = x[i].qs;
    const std::uint8_t* qh = x[i].qh;
    const float d = fp16_to_fp32(x[i].d);
    const float minv = fp16_to_fp32(x[i].dmin);
    int is = 0;
    std::uint8_t sc, m;
    std::uint8_t u1 = 1, u2 = 2;
    for (int j = 0; j < QK_K; j += 64) {
      get_scale_min_k4(is + 0, x[i].scales, &sc, &m);
      const float d1 = d * sc;
      const float m1 = minv * m;
      get_scale_min_k4(is + 1, x[i].scales, &sc, &m);
      const float d2 = d * sc;
      const float m2 = minv * m;
      for (int l = 0; l < 32; ++l) *y++ = d1 * ((ql[l] & 0xF) + (qh[l] & u1 ? 16 : 0)) - m1;
      for (int l = 0; l < 32; ++l) *y++ = d2 * ((ql[l] >> 4) + (qh[l] & u2 ? 16 : 0)) - m2;
      ql += 32;
      is += 2;
      u1 <<= 2;
      u2 <<= 2;
    }
  }
}

void dequantize_row_q6_K(const block_q6_K* x, float* y, std::int64_t k) {
  if (k % QK_K != 0) {
    throw std::invalid_argument("dequantize_row_q6_K: k not multiple of QK_K");
  }
  const std::int64_t nb = k / QK_K;
  for (std::int64_t i = 0; i < nb; ++i) {
    const float d = fp16_to_fp32(x[i].d);
    const std::uint8_t* ql = x[i].ql;
    const std::uint8_t* qh = x[i].qh;
    const std::int8_t* sc = x[i].scales;
    for (int n = 0; n < QK_K; n += 128) {
      for (int l = 0; l < 32; ++l) {
        const int is = l / 16;
        const std::int8_t q1 = static_cast<std::int8_t>((ql[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
        const std::int8_t q2 = static_cast<std::int8_t>((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
        const std::int8_t q3 = static_cast<std::int8_t>((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
        const std::int8_t q4 = static_cast<std::int8_t>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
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
}

void quantize_row_q8_1(const float* x, block_q8_1* y, std::int64_t k) {
  if (k % QK8_1 != 0) {
    throw std::invalid_argument("quantize_row_q8_1: k not multiple of QK8_1");
  }
  const std::int64_t nb = k / QK8_1;
  for (std::int64_t i = 0; i < nb; ++i) {
    float amax = 0.f;
    for (int j = 0; j < QK8_1; ++j) amax = std::max(amax, std::fabs(x[j]));
    const float d = amax / 127.f;
    const float id = d ? 1.f / d : 0.f;
    y[i].d = fp32_to_fp16(d);
    int sum = 0;
    for (int j = 0; j < QK8_1; ++j) {
      const int v = static_cast<int>(std::round(x[j] * id));
      const std::int8_t q = static_cast<std::int8_t>(std::max(-128, std::min(127, v)));
      y[i].qs[j] = q;
      sum += q;
    }
    y[i].s = fp32_to_fp16(d * static_cast<float>(sum));
    x += QK8_1;
  }
}

namespace {
std::uint32_t xorshift(std::uint64_t& s) {
  s ^= s << 13;
  s ^= s >> 7;
  s ^= s << 17;
  return static_cast<std::uint32_t>(s);
}
}  // namespace

void make_random_q5_K_blocks(block_q5_K* out, int nblocks, std::uint64_t seed) {
  for (int b = 0; b < nblocks; ++b) {
    auto& blk = out[b];
    std::memset(&blk, 0, sizeof(blk));
    blk.d = fp32_to_fp16(0.01f + (xorshift(seed) % 1000) / 100000.f);
    blk.dmin = fp32_to_fp16(0.001f + (xorshift(seed) % 1000) / 500000.f);
    for (int i = 0; i < K_SCALE_SIZE; ++i) blk.scales[i] = static_cast<std::uint8_t>(xorshift(seed) & 0xFF);
    // Keep scale nibbles in range for sanity.
    for (int i = 0; i < 4; ++i) {
      blk.scales[i] = (blk.scales[i] & 63);
      blk.scales[i + 4] = (blk.scales[i + 4] & 63);
    }
    for (int i = 0; i < QK_K / 8; ++i) blk.qh[i] = static_cast<std::uint8_t>(xorshift(seed) & 0xFF);
    for (int i = 0; i < QK_K / 2; ++i) blk.qs[i] = static_cast<std::uint8_t>(xorshift(seed) & 0xFF);
  }
}

void make_random_q6_K_blocks(block_q6_K* out, int nblocks, std::uint64_t seed) {
  for (int b = 0; b < nblocks; ++b) {
    auto& blk = out[b];
    std::memset(&blk, 0, sizeof(blk));
    blk.d = fp32_to_fp16(0.01f + (xorshift(seed) % 1000) / 100000.f);
    for (int i = 0; i < QK_K / 16; ++i) {
      int s = static_cast<int>(xorshift(seed) % 64) - 32;
      blk.scales[i] = static_cast<std::int8_t>(s);
    }
    for (int i = 0; i < QK_K / 2; ++i) blk.ql[i] = static_cast<std::uint8_t>(xorshift(seed) & 0xFF);
    for (int i = 0; i < QK_K / 4; ++i) blk.qh[i] = static_cast<std::uint8_t>(xorshift(seed) & 0xFF);
  }
}

double nmse(const float* a, const float* b, std::size_t n) {
  double num = 0.0, den = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
    num += d * d;
    den += static_cast<double>(a[i]) * static_cast<double>(a[i]);
  }
  if (den == 0.0) return num == 0.0 ? 0.0 : 1.0;
  return num / den;
}

double cosine_similarity(const float* a, const float* b, std::size_t n) {
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
    nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
  }
  if (na == 0.0 || nb == 0.0) return (na == 0.0 && nb == 0.0) ? 1.0 : 0.0;
  return dot / (std::sqrt(na) * std::sqrt(nb));
}

bool has_nan_or_inf(const float* a, std::size_t n) {
  for (std::size_t i = 0; i < n; ++i) {
    if (!std::isfinite(a[i])) return true;
  }
  return false;
}

}  // namespace ninfer
