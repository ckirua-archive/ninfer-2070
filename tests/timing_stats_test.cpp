#include "ninfer/timing_stats.h"

#include <cmath>
#include <iostream>

int main() {
  ninfer::TimingStats stats;
  int fails = 0;

  stats.add(1.0f);
  stats.add(2.0f);
  stats.add(3.0f);
  stats.add(4.0f);
  stats.add(5.0f);

  if (stats.count() != 5) {
    std::cerr << "FAIL: count() != 5\n";
    ++fails;
  }
  if (std::abs(stats.mean() - 3.0f) > 0.1f) {
    std::cerr << "FAIL: mean() != 3\n";
    ++fails;
  }
  if (std::abs(stats.median() - 3.0f) > 0.1f) {
    std::cerr << "FAIL: median() != 3\n";
    ++fails;
  }
  // With n=5, percentile uses index floor(p*(n-1)) → p95 → index 3 → 4.0
  if (std::abs(stats.p95() - 4.0f) > 0.1f) {
    std::cerr << "FAIL: p95() != 4\n";
    ++fails;
  }
  if (stats.ci95_halfwidth() <= 0.0f) {
    std::cerr << "FAIL: ci95_halfwidth() <= 0\n";
    ++fails;
  }

  if (!fails) std::cout << "PASS: timing_stats\n";
  return fails ? 1 : 0;
}
