#pragma once
// Absorbed from .llm-drafts/06_fixture_io.h

#include <cstdio>
#include <cstddef>
#include <string>

namespace ninfer {

inline bool load_binary(const std::string& path, void* dst, std::size_t nbytes) {
  std::FILE* file = std::fopen(path.c_str(), "rb");
  if (!file) return false;
  const std::size_t n = std::fread(dst, 1, nbytes, file);
  std::fclose(file);
  return n == nbytes;
}

inline bool save_binary(const std::string& path, const void* src, std::size_t nbytes) {
  std::FILE* file = std::fopen(path.c_str(), "wb");
  if (!file) return false;
  const std::size_t n = std::fwrite(src, 1, nbytes, file);
  std::fclose(file);
  return n == nbytes;
}

}  // namespace ninfer
