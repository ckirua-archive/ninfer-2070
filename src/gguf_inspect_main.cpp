#include "ninfer/gguf_reader.h"
#include "ninfer/contract.h"

#include <cstdlib>
#include <fstream>
#include <iostream>

int main(int argc, char** argv) {
  const char* path = nullptr;
  if (const char* env = std::getenv("NINFER_GGUF"); env && *env) path = env;
  if (!path || !*path) path = ninfer::kArtifactPath.data();
  const char* out_manifest = nullptr;
  bool check = true;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--path" && i + 1 < argc) path = argv[++i];
    else if (a == "--manifest" && i + 1 < argc) out_manifest = argv[++i];
    else if (a == "--no-check") check = false;
    else if (a == "-h" || a == "--help") {
      std::cout << "Usage: ninfer_gguf_inspect [--path FILE] [--manifest OUT] [--no-check]\n"
                << "  Or set NINFER_GGUF to the Q5_K_M GGUF path.\n";
      return 0;
    }
  }
  if (!path || !*path) {
    std::cerr << "ERROR: pass --path FILE or set NINFER_GGUF\n";
    return 2;
  }

  try {
    auto meta = ninfer::read_gguf_metadata(path);
    if (check) ninfer::validate_contract(meta, path);
    const std::string man = ninfer::format_manifest(meta);
    std::cout << man;
    if (out_manifest) {
      std::ofstream ofs(out_manifest);
      ofs << man;
    }
    std::cout << "\nCONTRACT: " << (check ? "PASS" : "SKIPPED") << "\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "ERROR: " << e.what() << "\n";
    return 1;
  }
}
