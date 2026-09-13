#pragma once
// Absorbed from .llm-drafts/11_cli_flags.h

#include <cstdlib>
#include <cstring>

namespace ninfer {

inline bool has_flag(int argc, char** argv, const char* name) {
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], name) == 0) return true;
  }
  return false;
}

inline const char* get_option(int argc, char** argv, const char* name, const char* fallback) {
  for (int i = 1; i < argc - 1; ++i) {
    if (std::strcmp(argv[i], name) == 0) return argv[i + 1];
  }
  return fallback;
}

inline int get_int_option(int argc, char** argv, const char* name, int fallback) {
  for (int i = 1; i < argc - 1; ++i) {
    if (std::strcmp(argv[i], name) == 0) return std::atoi(argv[i + 1]);
  }
  return fallback;
}

}  // namespace ninfer
