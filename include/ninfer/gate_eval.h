#pragma once
// Absorbed from .llm-drafts/14_gate_eval.h

#include "ninfer/contract.h"

#include <cstddef>

namespace ninfer {

struct GateInputs {
  bool all_correct = false;
  double decode_improve = 0;
  double decode_ci_low = 0;
  double prompt_improve = 0;
  double prompt_ci_low = 0;
  bool class_ok = true;
  std::size_t max_workspace = 0;
};

inline bool perf_go(const GateInputs& g) {
  return g.decode_improve >= kPerfImproveMin && g.decode_ci_low >= kPerfCiLowerMin &&
         g.prompt_improve >= kPerfImproveMin && g.prompt_ci_low >= kPerfCiLowerMin &&
         g.class_ok && g.max_workspace <= kExtraWorkspaceMaxBytes;
}

inline bool decision_go(const GateInputs& g) { return g.all_correct && perf_go(g); }

}  // namespace ninfer
