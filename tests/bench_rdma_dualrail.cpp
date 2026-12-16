// Live Dual-Rail 200G ConnectX-7 RoCE Benchmark (rocep1s0f0 + roceP2p1s0f0, GID 3)
// Tests production src/rdma_direct4.cpp DualRailRoceLink across M=1, 6, 16, 64!

#include "ds41_rdma.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "Usage: %s <server|client> <peer_ip> <port>\n", argv[0]);
        return 1;
    }
    setvbuf(stdout, nullptr, _IONBF, 0);
    ds41::comm::DualRailConfig cfg;
    cfg.is_server = (std::strcmp(argv[1], "server") == 0);
    cfg.peer_ip = argv[2];
    cfg.tcp_port = std::atoi(argv[3]);

    ds41::comm::DualRailRoceLink link;
    if (!link.connect(cfg)) {
        std::fprintf(stderr, "[%s] DualRailRoceLink connect failed!\n", argv[1]);
        return 1;
    }

    const size_t sizes[] = {10240, 61440, 163840, 655360};
    const char* names[] = {"M=1  (10 KiB", "M=6  (60 KiB",
                           "M=16 (160 KiB", "M=64 (640 KiB"};
    const int ITERS = 500;
    if (!cfg.is_server) {
        std::printf("=== LIVE DUAL-RAIL 2x200G RoCE DIRECT-4 (rocep1s0f0 + roceP2p1s0f0, GID 3) ===\n");
    }
    for (int si = 0; si < 4; ++si) {
        for (int i = 0; i < 20; ++i) {
            if (!link.exchange_full_duplex(sizes[si], i + 1)) return 2;
        }
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < ITERS; ++i) {
            if (!link.exchange_full_duplex(sizes[si], 1000 + i)) return 2;
        }
        auto t1 = std::chrono::steady_clock::now();
        double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / ITERS;
        if (!cfg.is_server) {
            double gbps = (double(sizes[si]) * 8.0) / (us * 1000.0);
            const char* rail_label = link.uses_dual_rail(sizes[si]) ? "2-rail" : "1-rail";
            std::printf("  %s, %s) : %6.2f us/hop  (%5.1f Gbps/dir | x80 calls = %.2f ms/step)\n",
                        names[si], rail_label, us, gbps, us * 80.0 / 1000.0);
        }
    }
    return 0;
}
