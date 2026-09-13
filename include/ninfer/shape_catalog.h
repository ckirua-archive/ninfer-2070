#pragma once
// Absorbed from .llm-drafts/09_shape_catalog.h

#include "ninfer/kernels.h"

#include <array>

namespace ninfer {

inline constexpr GemmShape kShapeAttn3584{3584, 3584, 1};
inline constexpr GemmShape kShapeKV512{512, 3584, 1};
inline constexpr GemmShape kShapeFfnUp{18944, 3584, 1};
inline constexpr GemmShape kShapeFfnDown{3584, 18944, 1};
inline constexpr GemmShape kShapeLmHead{152064, 3584, 1};

inline constexpr std::array<int, 4> kDecodeN{{1, 2, 4, 8}};
inline constexpr std::array<int, 7> kPromptN{{8, 16, 32, 64, 128, 256, 512}};

}  // namespace ninfer
