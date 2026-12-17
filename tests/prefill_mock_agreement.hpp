#pragma once

#include "ds41_tp4_runtime.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace prefill_test {

// Reuse the communicator barrier. Inputs stay on each caller's stack until
// every peer has copied them, including on a shape or sequence mismatch.
struct HostGather {
    struct Input {
        const void* ptr;
        size_t bytes;
        uint32_t seq;
    };
    std::array<Input, ds41::kWorldSize> inputs{};

    template<class Barrier>
    bool gather(int rank, const void* in, void* out, size_t bytes, uint32_t seq, Barrier barrier) {
        inputs[rank] = {in, bytes, seq};
        barrier();
        bool ok = true;
        for (size_t r = 0; r < inputs.size(); ++r) {
            const auto& peer = inputs[r];
            if (peer.seq != seq || peer.bytes != bytes) {
                ok = false;
                break;
            }
            if (bytes) std::memcpy(static_cast<uint8_t*>(out) + r * bytes, peer.ptr, bytes);
        }
        barrier();
        return ok;
    }
};

inline void check_dispatch(const ds41::runtime::Ds41Tp4Runtime& rt, int rank, int rows, int mode,
                           int expected_a = -1) {
    const auto& d = rt.last_prefill_diag();
    if (mode == 0) expected_a = rows;
    const bool wrong_split = expected_a >= 0 && (d.ma != expected_a || d.mb != rows - expected_a);
    if (wrong_split || d.pp_mode != mode || d.ma + d.mb != rows || (mode != 0 && (d.ma <= 0 || d.mb <= 0))) {
        std::fprintf(stderr, "rank %d M=%d requested PP=%d got PP=%d ma=%d mb=%d\n",
                     rank, rows, mode, d.pp_mode, d.ma, d.mb);
        std::exit(1);
    }
}

} // namespace prefill_test
