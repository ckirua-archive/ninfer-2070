#pragma once

#include "ninfer/quant_blocks.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace ninfer {

struct TensorInfo {
  std::string name;
  std::vector<std::int64_t> ne;  // dimensions (GGUF order: ne[0] is innermost)
  QuantType type = QuantType::F32;
  std::uint64_t offset = 0;  // relative to tensor data blob
  std::uint64_t nbytes = 0;
  std::uint64_t alignment = 32;
  // Row-major element strides in elements (ne[0] contiguous).
  std::vector<std::int64_t> strides;
};

struct GgufMeta {
  std::uint32_t version = 0;
  std::uint64_t n_tensors = 0;
  std::uint64_t n_kv = 0;
  std::uint32_t alignment = 32;
  std::uint64_t data_offset = 0;
  std::vector<TensorInfo> tensors;

  // Architecture KV snapshot (filled when present).
  std::int64_t n_layer = -1;
  std::int64_t n_embd = -1;
  std::int64_t n_ff = -1;
  std::int64_t n_head = -1;
  std::int64_t n_head_kv = -1;
  std::int64_t n_vocab = -1;
  std::int64_t n_ctx = -1;

  int count_type(QuantType t) const;
};

// Metadata-only reader: does not mmap weight payloads into memory as tensors.
GgufMeta read_gguf_metadata(const std::string& path);

// Read a contiguous byte slice from a tensor's payload (for fixtures/oracles).
// offset_in_tensor is relative to the tensor's data start; does not load the full tensor.
std::vector<std::uint8_t> read_tensor_bytes(const std::string& path,
                                            const GgufMeta& meta,
                                            const TensorInfo& tensor,
                                            std::uint64_t offset_in_tensor,
                                            std::size_t nbytes);

const TensorInfo* find_tensor(const GgufMeta& meta, const std::string& name);

// Bounds/alignment/non-overlap checks for tensor payloads (no SHA).
void validate_tensor_layout(const GgufMeta& meta, std::uint64_t file_size);

// Validate against frozen contract; throws std::runtime_error on drift.
void validate_contract(const GgufMeta& meta, const std::string& path);

std::string format_manifest(const GgufMeta& meta);

}  // namespace ninfer
