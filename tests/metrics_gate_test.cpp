#include "ninfer/reference_quants.h"

#include <cmath>
#include <iostream>
#include <limits>

static int fails = 0;

#define CHECK(condition, message)               \
  do {                                          \
    if (!(condition)) {                         \
      std::cerr << "FAIL: " << message << "\n"; \
      ++fails;                                  \
    } else {                                    \
      std::cout << "PASS: " << message << "\n"; \
    }                                           \
  } while (0)

int main() {
  float identical1[] = {1.0f, 2.0f, 3.0f};
  float identical2[] = {1.0f, 2.0f, 3.0f};
  CHECK(ninfer::nmse(identical1, identical2, 3) == 0.0, "NMSE of identical arrays == 0");

  float scaled1[] = {1.0f, 2.0f, 3.0f};
  float scaled2[] = {2.0f, 4.0f, 6.0f};
  CHECK(std::abs(ninfer::cosine_similarity(scaled1, scaled2, 3) - 1.0) < 1e-6,
        "Cosine of scaled arrays ~ 1");

  float nan_array[] = {1.0f, std::numeric_limits<float>::quiet_NaN(), 3.0f};
  CHECK(ninfer::has_nan_or_inf(nan_array, 3), "NaN detection");

  return fails ? 1 : 0;
}
