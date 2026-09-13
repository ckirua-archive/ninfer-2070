#pragma once
// Absorbed from .llm-drafts/13_weighted_speedup.h

#include <cstddef>

namespace ninfer {

inline double weighted_speedup(const float* speedups, const float* weights, std::size_t n) {
  double sum_speedups = 0.0;
  double sum_weights = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    sum_speedups += static_cast<double>(speedups[i]) * static_cast<double>(weights[i]);
    sum_weights += static_cast<double>(weights[i]);
  }
  if (sum_weights == 0.0) return 0.0;
  return sum_speedups / sum_weights;
}

}  // namespace ninfer
