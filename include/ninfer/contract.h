#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace ninfer {

// Frozen artifact contract (weights stay outside git).
// Pass the GGUF via CLI `--path` or environment `NINFER_GGUF`.
inline constexpr std::string_view kArtifactFilename =
    "Qwen2.5-Coder-7B-Instruct-Q5_K_M.gguf";
inline constexpr std::string_view kArtifactPath = "";  // no host-local default
inline constexpr std::string_view kArtifactSha256 =
    "98266f7c5ada4873f0a4d117e9fd61f374d1b136542a0f613cb63e4535607a89";
inline constexpr std::uint64_t kArtifactSizeBytes = 5444832032ULL;

inline constexpr int kLayers = 28;
inline constexpr int kHidden = 3584;
inline constexpr int kFFN = 18944;
inline constexpr int kNHead = 28;
inline constexpr int kNHeadKV = 4;
inline constexpr int kHeadDim = 128;
inline constexpr int kVocab = 152064;
inline constexpr int kCtx = 32768;
inline constexpr int kKVDim = kNHeadKV * kHeadDim; // 512

inline constexpr int kExpectedTensors = 339;
inline constexpr int kExpectedQ5K = 169;
inline constexpr int kExpectedQ6K = 29;
inline constexpr int kExpectedF32 = 141;

inline constexpr std::string_view kLlamaCppRev = "3057bb66";
// Informational only — set -DNINFER_LLAMA_ROOT at configure time for the adapter.
inline constexpr std::string_view kLlamaCppPath = "";

// Correctness / perf gates from the accepted plan.
inline constexpr double kNmseFp32Max = 5e-4;
inline constexpr double kNmseLlamaMax = 1e-4;
inline constexpr double kCosineMin = 0.9999;
inline constexpr double kPerfImproveMin = 0.10;
inline constexpr double kPerfCiLowerMin = 0.05;
inline constexpr double kClassRegressMax = 0.05;
inline constexpr std::size_t kExtraWorkspaceMaxBytes = 64ULL * 1024ULL * 1024ULL;

}  // namespace ninfer
