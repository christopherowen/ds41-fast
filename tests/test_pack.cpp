#include "ds41_pack.h"
#include "ds41_cpu_ref.hpp"
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>

#define DS41_REQUIRE(cond)                                                                         \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "[FAIL] %s:%d: requirement failed: %s\n", __FILE__, __LINE__,     \
                         #cond);                                                                   \
            std::abort();                                                                          \
        }                                                                                          \
    } while (0)

namespace ds41::pack {
bool verify_pack_file_exact(const std::string& path, size_t* out_tensors_verified);
}

int main(int argc, char** argv) {
    const std::string path = (argc >= 2) ? argv[1] : "build/test_rank0.ds41";
    std::ifstream check(path);
    if (!check.good()) {
        std::printf("[INFO] %s not generated yet; run python3 -B pack/test_pack_roundtrip.py first\n", path.c_str());
        return 0;
    }
    size_t n = 0;
    bool ok = ds41::pack::verify_pack_file_exact(path, &n);
    DS41_REQUIRE(ok);
    if (argc < 2) DS41_REQUIRE(n == 4);
    else DS41_REQUIRE(n > 0);
    std::printf("[PASS] test_pack C++ verifier (%s): %zu tensors verified bit-exact SHA-256 (64 KiB O_DIRECT + hybrid 1b/2b/raw scales)\n",
                path.c_str(), n);
    return 0;
}
