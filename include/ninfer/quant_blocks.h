#pragma once
// Q5_K / Q6_K / Q8_1 block layouts derived from llama.cpp ggml-common.h (MIT).
// See third_party/PROVENANCE.md. Revision pin: 3057bb66.

#include <cmath>
#include <cstdint>
#include <cstring>

namespace ninfer {

inline constexpr int QK_K = 256;
inline constexpr int K_SCALE_SIZE = 12;
inline constexpr int QK8_1 = 32;

using fp16_t = std::uint16_t;

// Host FP16 helpers (IEEE half), sufficient for dequant oracles.
inline float fp16_to_fp32(fp16_t h) {
  const std::uint32_t sign = (h & 0x8000u) << 16;
  const std::uint32_t exp = (h >> 10) & 0x1Fu;
  const std::uint32_t mant = h & 0x3FFu;
  std::uint32_t out;
  if (exp == 0) {
    if (mant == 0) {
      out = sign;
    } else {
      // subnormal
      float m = static_cast<float>(mant) / 1024.f;
      float v = std::ldexp(m, -14);
      std::memcpy(&out, &v, sizeof(out));
      out = (out & 0x7FFFFFFFu) | sign;
    }
  } else if (exp == 31) {
    out = sign | 0x7F800000u | (mant << 13);
  } else {
    out = sign | ((exp + 127 - 15) << 23) | (mant << 13);
  }
  float f;
  std::memcpy(&f, &out, sizeof(f));
  return f;
}

inline fp16_t fp32_to_fp16(float f) {
  std::uint32_t x;
  std::memcpy(&x, &f, sizeof(x));
  const std::uint32_t sign = (x >> 16) & 0x8000u;
  std::int32_t exp = static_cast<std::int32_t>((x >> 23) & 0xFFu) - 127 + 15;
  std::uint32_t mant = x & 0x7FFFFFu;
  if (exp <= 0) {
    if (exp < -10) return static_cast<fp16_t>(sign);
    mant |= 0x800000u;
    const std::uint32_t t = mant >> (1 - exp + 13);
    return static_cast<fp16_t>(sign | t);
  }
  if (exp >= 31) {
    return static_cast<fp16_t>(sign | 0x7C00u);  // Inf
  }
  return static_cast<fp16_t>(sign | (static_cast<std::uint32_t>(exp) << 10) | (mant >> 13));
}

#pragma pack(push, 1)
struct block_q8_1 {
  fp16_t d;
  fp16_t s;  // d * sum(qs)
  std::int8_t qs[QK8_1];
};
static_assert(sizeof(block_q8_1) == 36, "block_q8_1 size");

struct block_q5_K {
  fp16_t d;
  fp16_t dmin;
  std::uint8_t scales[K_SCALE_SIZE];
  std::uint8_t qh[QK_K / 8];
  std::uint8_t qs[QK_K / 2];
};
static_assert(sizeof(block_q5_K) == 176, "block_q5_K size");

struct block_q6_K {
  std::uint8_t ql[QK_K / 2];
  std::uint8_t qh[QK_K / 4];
  std::int8_t scales[QK_K / 16];
  fp16_t d;
};
static_assert(sizeof(block_q6_K) == 210, "block_q6_K size");
#pragma pack(pop)

enum class QuantType : std::int32_t {
  F32 = 0,
  F16 = 1,
  Q4_0 = 2,
  Q4_1 = 3,
  Q5_0 = 6,
  Q5_1 = 7,
  Q8_0 = 8,
  Q8_1 = 9,
  Q2_K = 10,
  Q3_K = 11,
  Q4_K = 12,
  Q5_K = 13,
  Q6_K = 14,
  Q8_K = 15,
};

inline const char* quant_type_name(QuantType t) {
  switch (t) {
    case QuantType::F32: return "F32";
    case QuantType::F16: return "F16";
    case QuantType::Q5_K: return "Q5_K";
    case QuantType::Q6_K: return "Q6_K";
    case QuantType::Q8_0: return "Q8_0";
    case QuantType::Q8_1: return "Q8_1";
    case QuantType::Q4_K: return "Q4_K";
    case QuantType::Q8_K: return "Q8_K";
    default: return "OTHER";
  }
}

inline std::size_t type_block_size(QuantType t) {
  switch (t) {
    case QuantType::F32: return 4;
    case QuantType::F16: return 2;
    case QuantType::Q5_K: return sizeof(block_q5_K);
    case QuantType::Q6_K: return sizeof(block_q6_K);
    case QuantType::Q8_1: return sizeof(block_q8_1);
    default: return 0;
  }
}

inline int type_block_elems(QuantType t) {
  switch (t) {
    case QuantType::F32:
    case QuantType::F16:
      return 1;
    case QuantType::Q5_K:
    case QuantType::Q6_K:
      return QK_K;
    case QuantType::Q8_1:
      return QK8_1;
    default:
      return 0;
  }
}

}  // namespace ninfer
