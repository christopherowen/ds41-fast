#pragma once

#include <array>
#include <cstddef>

namespace ds41::gb10 {

// The L1 and (optionally) L14 prefetchers poll the draft mailbox while
// the ring proxy waits for RSAG helpers. Never pin a helper to either CPU.
inline constexpr int engram_prefetch_cpu(int layer_index) noexcept {
    return 7 + layer_index;
}

inline constexpr int default_proxy_cpu(int step_cpu) noexcept {
    return step_cpu == 6 ? 5 : 6;
}

// Keep the caller's affinity mask. A missing entry means the requested
// pool cannot be isolated, so the proxy should reduce the quarter itself.
template <class Allowed>
inline std::array<int, 3> rsag_helper_cpus(std::size_t step_cpu, int proxy_cpu,
                                           Allowed allowed) noexcept {
    std::array<int, 3> cpus{-1, -1, -1};
    std::size_t found = 0;
    for (int cpu : {5, 6, 7, 8, 9, 15, 16, 17, 18, 19}) {
        if (cpu == engram_prefetch_cpu(0) || cpu == engram_prefetch_cpu(1) ||
            cpu == proxy_cpu || static_cast<std::size_t>(cpu) == step_cpu || !allowed(cpu)) continue;
        cpus[found++] = cpu;
        if (found == cpus.size()) break;
    }
    return cpus;
}

} // namespace ds41::gb10
