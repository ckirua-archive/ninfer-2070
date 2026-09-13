#pragma once
// Absorbed from .llm-drafts/15_effective_bandwidth.h
// Q5_K block is 176 bytes (see quant_blocks.h).

#include <cstddef>

namespace ninfer {

inline constexpr std::size_t kQK_K_Bw = 256;
inline constexpr std::size_t kBlockQ5KBytes = 176;
inline constexpr std::size_t kBlockQ6KBytes = 210;

inline double effective_gib_s(std::size_t bytes_moved, double ms) {
  if (ms <= 0.0) return 0.0;
  return (static_cast<double>(bytes_moved) / (ms / 1000.0)) / (1024.0 * 1024.0 * 1024.0);
}

inline std::size_t q5k_weight_bytes(int M, int K) {
  return static_cast<std::size_t>(M) * (static_cast<std::size_t>(K) / kQK_K_Bw) * kBlockQ5KBytes;
}

inline std::size_t q6k_weight_bytes(int M, int K) {
  return static_cast<std::size_t>(M) * (static_cast<std::size_t>(K) / kQK_K_Bw) * kBlockQ6KBytes;
}

}  // namespace ninfer
