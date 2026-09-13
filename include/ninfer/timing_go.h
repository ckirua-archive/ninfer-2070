#pragma once
// Absorbed from .llm-drafts/08_timing_go.h

#include <cstddef>

namespace ninfer {

inline float speedup_ratio(float baseline_ms, float candidate_ms) {
  if (candidate_ms <= 0.f) return 0.f;
  return baseline_ms / candidate_ms;
}

inline float improve_fraction(float baseline_ms, float candidate_ms) {
  return speedup_ratio(baseline_ms, candidate_ms) - 1.f;
}

// mean_speedup is baseline/cand; floor is fractional improvement (default 5%).
inline bool meets_ci95_floor(float mean_speedup, float ci95_halfwidth, float floor = 0.05f) {
  return mean_speedup - ci95_halfwidth >= 1.f + floor;
}

inline bool workspace_ok(std::size_t bytes, std::size_t limit = 64ull << 20) {
  return bytes <= limit;
}

}  // namespace ninfer
