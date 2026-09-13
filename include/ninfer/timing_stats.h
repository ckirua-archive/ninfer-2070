#pragma once
// Absorbed from .llm-drafts/02_timing_stats.h (local LLM helper), fixed includes.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numeric>
#include <vector>

namespace ninfer {

struct TimingStats {
  std::vector<float> samples;

  void add(float ms) { samples.push_back(ms); }
  std::size_t count() const { return samples.size(); }

  float mean() const {
    if (samples.empty()) return 0.f;
    return std::accumulate(samples.begin(), samples.end(), 0.f) / float(samples.size());
  }

  float stddev() const {
    if (samples.size() < 2) return 0.f;
    const float m = mean();
    float sum = 0.f;
    for (float s : samples) {
      const float d = s - m;
      sum += d * d;
    }
    return std::sqrt(sum / float(samples.size() - 1));
  }

  float percentile(float p) const {
    if (samples.empty()) return 0.f;
    std::vector<float> sorted = samples;
    std::sort(sorted.begin(), sorted.end());
    p = std::clamp(p, 0.f, 1.f);
    const std::size_t index =
        std::min(sorted.size() - 1, std::size_t(std::floor(p * float(sorted.size() - 1))));
    return sorted[index];
  }

  float median() const { return percentile(0.5f); }
  float p95() const { return percentile(0.95f); }

  // Approximate 95% CI half-width on the mean.
  float ci95_halfwidth() const {
    if (count() == 0) return 0.f;
    return 1.96f * stddev() / std::sqrt(float(count()));
  }
};

}  // namespace ninfer
