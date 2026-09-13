#include "ninfer/gguf_reader.h"
#include "ninfer/contract.h"

#include <array>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <map>
#include <sstream>
#include <stdexcept>
#include <sys/stat.h>

namespace ninfer {
namespace {

[[noreturn]] void fail(const std::string& msg) {
  throw std::runtime_error(msg);
}

template <typename T>
T read_pod(std::ifstream& in) {
  T v{};
  in.read(reinterpret_cast<char*>(&v), sizeof(T));
  if (!in) fail("Unexpected EOF while reading GGUF");
  return v;
}

std::string read_string(std::ifstream& in) {
  const auto n = read_pod<std::uint64_t>(in);
  if (n > (1ULL << 20)) fail("GGUF string length unreasonable: " + std::to_string(n));
  std::string s(n, '\0');
  if (n) {
    in.read(s.data(), static_cast<std::streamsize>(n));
    if (!in) fail("Unexpected EOF reading string");
  }
  return s;
}

std::size_t gguf_type_size(std::int32_t t) {
  switch (t) {
    case 0: return 1;   // UINT8
    case 1: return 1;   // INT8
    case 2: return 2;   // UINT16
    case 3: return 2;   // INT16
    case 4: return 4;   // UINT32
    case 5: return 4;   // INT32
    case 6: return 4;   // FLOAT32
    case 7: return 1;   // BOOL
    case 8: return 0;   // STRING (variable)
    case 9: return 0;   // ARRAY
    case 10: return 8;  // UINT64
    case 11: return 8;  // INT64
    case 12: return 8;  // FLOAT64
    default: return 0;
  }
}

void skip_value(std::ifstream& in, std::int32_t type);

void skip_array(std::ifstream& in) {
  const auto atype = read_pod<std::int32_t>(in);
  const auto n = read_pod<std::uint64_t>(in);
  if (atype == 8) {  // STRING
    for (std::uint64_t i = 0; i < n; ++i) (void)read_string(in);
    return;
  }
  if (atype == 9) fail("Nested GGUF arrays not supported in metadata skipper");
  const auto esz = gguf_type_size(atype);
  if (esz == 0) fail("Unknown array element type " + std::to_string(atype));
  if (n > (1ULL << 40)) fail("GGUF array too large");
  in.seekg(static_cast<std::streamoff>(n * esz), std::ios::cur);
  if (!in) fail("Seek failed skipping array");
}

void skip_value(std::ifstream& in, std::int32_t type) {
  if (type == 8) {
    (void)read_string(in);
    return;
  }
  if (type == 9) {
    skip_array(in);
    return;
  }
  const auto esz = gguf_type_size(type);
  if (esz == 0) fail("Unknown GGUF value type " + std::to_string(type));
  in.seekg(static_cast<std::streamoff>(esz), std::ios::cur);
  if (!in) fail("Seek failed skipping value");
}

std::uint64_t nbytes_for_tensor(QuantType type, const std::vector<std::int64_t>& ne) {
  std::int64_t nelements = 1;
  for (auto d : ne) {
    if (d <= 0) fail("Non-positive tensor dimension");
    nelements *= d;
  }
  const int blck = type_block_elems(type);
  const std::size_t bsz = type_block_size(type);
  if (blck <= 0 || bsz == 0) {
    // Fallback table for types we only count, not kernel.
    switch (type) {
      case QuantType::F32: return static_cast<std::uint64_t>(nelements) * 4;
      case QuantType::F16: return static_cast<std::uint64_t>(nelements) * 2;
      case QuantType::Q4_K: return static_cast<std::uint64_t>(nelements / QK_K) * 144;
      case QuantType::Q8_0: return static_cast<std::uint64_t>(nelements / 32) * 34;
      default:
        fail(std::string("Unsupported type for nbytes: ") + quant_type_name(type));
    }
  }
  if (nelements % blck != 0) fail("Tensor elems not multiple of block size");
  return static_cast<std::uint64_t>(nelements / blck) * bsz;
}

std::string file_sha256(const std::string& path) {
  // Prefer openssl/sha256sum for large files without pulling a crypto dep.
  std::string cmd = "sha256sum -- \"" + path + "\" 2>/dev/null | awk '{print $1}'";
  FILE* p = popen(cmd.c_str(), "r");
  if (!p) fail("Failed to spawn sha256sum");
  char buf[128] = {};
  if (!fgets(buf, sizeof(buf), p)) {
    pclose(p);
    fail("sha256sum produced no output");
  }
  pclose(p);
  std::string hex = buf;
  while (!hex.empty() && (hex.back() == '\n' || hex.back() == '\r')) hex.pop_back();
  return hex;
}

}  // namespace

namespace {
std::uint64_t align_up(std::uint64_t x, std::uint64_t a) {
  return (x + a - 1) / a * a;
}
}  // namespace

int GgufMeta::count_type(QuantType t) const {
  int c = 0;
  for (const auto& ten : tensors) if (ten.type == t) ++c;
  return c;
}

GgufMeta read_gguf_metadata(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) fail("Cannot open GGUF: " + path);

  char magic[4];
  in.read(magic, 4);
  if (std::strncmp(magic, "GGUF", 4) != 0) fail("Bad GGUF magic");

  GgufMeta meta;
  meta.version = read_pod<std::uint32_t>(in);
  if (meta.version != 3) fail("Expected GGUF v3, got " + std::to_string(meta.version));
  meta.n_tensors = read_pod<std::uint64_t>(in);
  meta.n_kv = read_pod<std::uint64_t>(in);

  std::map<std::string, std::int64_t> kv_i64;
  std::map<std::string, std::uint32_t> kv_u32;

  for (std::uint64_t i = 0; i < meta.n_kv; ++i) {
    const std::string key = read_string(in);
    const auto type = read_pod<std::int32_t>(in);
    if (type == 4) {  // UINT32
      kv_u32[key] = read_pod<std::uint32_t>(in);
    } else if (type == 5) {  // INT32
      kv_i64[key] = read_pod<std::int32_t>(in);
    } else if (type == 10) {  // UINT64
      kv_i64[key] = static_cast<std::int64_t>(read_pod<std::uint64_t>(in));
    } else if (type == 11) {  // INT64
      kv_i64[key] = read_pod<std::int64_t>(in);
    } else {
      skip_value(in, type);
    }
  }

  if (kv_u32.count("general.alignment")) meta.alignment = kv_u32["general.alignment"];
  // GGUF stores many arch fields as UINT32; accept both signed/unsigned integer KVs.
  auto pick = [&](const char* a, const char* b) -> std::int64_t {
    if (kv_i64.count(a)) return kv_i64[a];
    if (kv_u32.count(a)) return static_cast<std::int64_t>(kv_u32[a]);
    if (kv_i64.count(b)) return kv_i64[b];
    if (kv_u32.count(b)) return static_cast<std::int64_t>(kv_u32[b]);
    return -1;
  };
  meta.n_layer = pick("qwen2.block_count", "general.block_count");
  meta.n_embd = pick("qwen2.embedding_length", "llama.embedding_length");
  meta.n_ff = pick("qwen2.feed_forward_length", "llama.feed_forward_length");
  meta.n_head = pick("qwen2.attention.head_count", "llama.attention.head_count");
  meta.n_head_kv = pick("qwen2.attention.head_count_kv", "llama.attention.head_count_kv");
  meta.n_ctx = pick("qwen2.context_length", "llama.context_length");
  // vocab often in tokenizer.ggml.tokens array length — approximate from output weight later.
  if (kv_i64.count("qwen2.vocab_size")) meta.n_vocab = kv_i64["qwen2.vocab_size"];
  else if (kv_u32.count("qwen2.vocab_size")) meta.n_vocab = static_cast<std::int64_t>(kv_u32["qwen2.vocab_size"]);

  meta.tensors.reserve(static_cast<std::size_t>(meta.n_tensors));
  for (std::uint64_t i = 0; i < meta.n_tensors; ++i) {
    TensorInfo t;
    t.name = read_string(in);
    const auto n_dims = read_pod<std::uint32_t>(in);
    if (n_dims > 4) fail("n_dims > 4 for " + t.name);
    t.ne.resize(n_dims);
    for (std::uint32_t d = 0; d < n_dims; ++d) t.ne[d] = read_pod<std::int64_t>(in);
    t.type = static_cast<QuantType>(read_pod<std::int32_t>(in));
    t.offset = read_pod<std::uint64_t>(in);
    t.alignment = meta.alignment;
    t.nbytes = nbytes_for_tensor(t.type, t.ne);
    t.strides.assign(n_dims, 1);
    for (std::uint32_t d = 1; d < n_dims; ++d) {
      t.strides[d] = t.strides[d - 1] * t.ne[d - 1];
    }
    meta.tensors.push_back(std::move(t));
  }

  // data_offset: align current header position
  const auto header_end = static_cast<std::uint64_t>(in.tellg());
  meta.data_offset = align_up(header_end, meta.alignment);

  if (meta.n_vocab < 0) {
    for (const auto& t : meta.tensors) {
      if (t.name == "output.weight" || t.name == "token_embd.weight") {
        if (t.ne.size() >= 2) meta.n_vocab = t.ne[1];
      }
    }
  }

  return meta;
}

const TensorInfo* find_tensor(const GgufMeta& meta, const std::string& name) {
  for (const auto& t : meta.tensors) {
    if (t.name == name) return &t;
  }
  return nullptr;
}

std::vector<std::uint8_t> read_tensor_bytes(const std::string& path,
                                           const GgufMeta& meta,
                                           const TensorInfo& tensor,
                                           std::uint64_t offset_in_tensor,
                                           std::size_t nbytes) {
  if (offset_in_tensor > tensor.nbytes ||
      nbytes > static_cast<std::size_t>(tensor.nbytes - offset_in_tensor)) {
    fail("read_tensor_bytes out of range for " + tensor.name);
  }
  std::ifstream in(path, std::ios::binary);
  if (!in) fail("Cannot open GGUF for tensor read: " + path);
  const auto abs = static_cast<std::streamoff>(meta.data_offset + tensor.offset + offset_in_tensor);
  in.seekg(abs);
  if (!in) fail("Seek failed reading tensor " + tensor.name);
  std::vector<std::uint8_t> buf(nbytes);
  if (nbytes) {
    in.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(nbytes));
    if (!in) fail("EOF reading tensor bytes for " + tensor.name);
  }
  return buf;
}

void validate_tensor_layout(const GgufMeta& meta, std::uint64_t file_size) {
  if (meta.data_offset == 0 || meta.data_offset % meta.alignment != 0) {
    fail("Invalid GGUF data_offset / alignment");
  }
  if (meta.data_offset > file_size) {
    fail("data_offset past end of file");
  }
  std::uint64_t prev_end = 0;
  for (const auto& t : meta.tensors) {
    if (t.offset % meta.alignment != 0) {
      fail("Tensor offset not aligned: " + t.name);
    }
    if (t.offset < prev_end) {
      fail("Tensor offsets overlap or unsorted: " + t.name);
    }
    const std::uint64_t end = t.offset + t.nbytes;
    if (end < t.offset) fail("Tensor nbytes overflow: " + t.name);
    if (meta.data_offset + end > file_size) {
      fail("Tensor payload exceeds file: " + t.name);
    }
    // GGUF pads each tensor payload to alignment before the next.
    prev_end = align_up(end, meta.alignment);
  }
}

void validate_contract(const GgufMeta& meta, const std::string& path) {
  struct stat st {};
  if (stat(path.c_str(), &st) != 0) fail("stat failed for artifact");
  if (static_cast<std::uint64_t>(st.st_size) != kArtifactSizeBytes) {
    fail("Artifact size mismatch: got " + std::to_string(st.st_size) +
         " expected " + std::to_string(kArtifactSizeBytes));
  }
  const std::string sha = file_sha256(path);
  if (sha != kArtifactSha256) {
    fail("Artifact SHA-256 mismatch:\n  got  " + sha + "\n  want " + std::string(kArtifactSha256));
  }
  if (static_cast<int>(meta.tensors.size()) != kExpectedTensors) {
    fail("Tensor count drift: " + std::to_string(meta.tensors.size()));
  }
  if (meta.count_type(QuantType::Q5_K) != kExpectedQ5K) {
    fail("Q5_K count drift: " + std::to_string(meta.count_type(QuantType::Q5_K)));
  }
  if (meta.count_type(QuantType::Q6_K) != kExpectedQ6K) {
    fail("Q6_K count drift: " + std::to_string(meta.count_type(QuantType::Q6_K)));
  }
  if (meta.count_type(QuantType::F32) != kExpectedF32) {
    fail("F32 count drift: " + std::to_string(meta.count_type(QuantType::F32)));
  }
  validate_tensor_layout(meta, static_cast<std::uint64_t>(st.st_size));
  auto check = [](const char* name, std::int64_t got, std::int64_t want) {
    if (got < 0) {
      fail(std::string(name) + " missing from GGUF metadata (expected " +
           std::to_string(want) + ")");
    }
    if (got != want) {
      fail(std::string(name) + " mismatch: got " + std::to_string(got) +
           " want " + std::to_string(want));
    }
  };
  check("n_layer", meta.n_layer, kLayers);
  check("n_embd", meta.n_embd, kHidden);
  check("n_ff", meta.n_ff, kFFN);
  check("n_head", meta.n_head, kNHead);
  check("n_head_kv", meta.n_head_kv, kNHeadKV);
  check("n_vocab", meta.n_vocab, kVocab);
  check("n_ctx", meta.n_ctx, kCtx);
}

std::string format_manifest(const GgufMeta& meta) {
  std::ostringstream os;
  os << "# NInfer GGUF tensor manifest\n";
  os << "version=" << meta.version << " alignment=" << meta.alignment
     << " data_offset=" << meta.data_offset << " n_tensors=" << meta.tensors.size() << "\n";
  os << "arch: layer=" << meta.n_layer << " embd=" << meta.n_embd << " ff=" << meta.n_ff
     << " head=" << meta.n_head << " kv=" << meta.n_head_kv << " vocab=" << meta.n_vocab
     << " ctx=" << meta.n_ctx << "\n";
  os << "counts: Q5_K=" << meta.count_type(QuantType::Q5_K)
     << " Q6_K=" << meta.count_type(QuantType::Q6_K)
     << " F32=" << meta.count_type(QuantType::F32) << "\n";
  os << "name\ttype\tne\tstrides\toffset\tnbytes\n";
  for (const auto& t : meta.tensors) {
    os << t.name << '\t' << quant_type_name(t.type) << '\t';
    for (std::size_t i = 0; i < t.ne.size(); ++i) {
      if (i) os << 'x';
      os << t.ne[i];
    }
    os << '\t';
    for (std::size_t i = 0; i < t.strides.size(); ++i) {
      if (i) os << ',';
      os << t.strides[i];
    }
    os << '\t' << t.offset << '\t' << t.nbytes << '\n';
  }
  return os.str();
}

}  // namespace ninfer
