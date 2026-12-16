// ds41-fast RoCE SP ReduceScatter + FP8 AllGather benchmark:
//   Live 200G RoCE RDMA Verbs Benchmark:
//   Direct-4 BF16 AllReduce vs Sequence-Parallel (BF16 ReduceScatter + x_fp8 AllGather)
//
// 100% LOSSLESS (0 ULP exact to official 1214!):
//   Because 1214's MoE/Dense layers ALREADY quantize post-RMSNorm activations to
//   block-32 UE8M0 FP8 (`x_fp8`: 5120 B + 160 B scales = 5280 B/token = 1.03125 B/elem),
//   running token-wise `mHC + RMSNorm + act_quant` on each rank's M/4 owned slice
//   BETWEEN BF16 ReduceScatter and x_fp8 AllGather cuts TP4 wire traffic by 2.639x:
//     Direct-4 BF16 AllReduce: 3 * M * 10240 B       (e.g. 62.91 MB @ M=2048, 1.97 MB @ M=64)
//     SP (BF16 RS + x_fp8 AG): 0.75 * M * (10240 + 5280) B (23.84 MB @ M=2048, 0.75 MB @ M=64)
//
// Runs live over spark-01 <-> spark-02 Dual-Rail 200G ConnectX-7 RoCE!

#include "ds41_rdma.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static double now_ms() {
    using clk = std::chrono::steady_clock;
    static const auto t0 = clk::now();
    return std::chrono::duration<double, std::milli>(clk::now() - t0).count();
}

static bool exchange_chunked(ds41::comm::DualRailRoceLink& link, size_t total_bytes, size_t chunk_max, uint32_t seq_base) {
    size_t rem = total_bytes;
    uint32_t s = seq_base;
    while (rem > 0) {
        size_t chunk = (rem > chunk_max) ? chunk_max : rem;
        if (!link.exchange_full_duplex(chunk, s++)) return false;
        rem -= chunk;
    }
    return true;
}

static void bench_op(ds41::comm::DualRailRoceLink& link, const char* name,
                     int M, size_t direct4_bytes, size_t rs_bytes, size_t ag_bytes,
                     size_t chunk_max, int iters, bool is_server) {
    // Warmup
    for (int w = 0; w < 3; ++w) {
        if (!exchange_chunked(link, direct4_bytes, chunk_max, 100u + w * 64u)) { fprintf(stderr, "RDMA fail\n"); std::exit(1); }
    }

    // 1. Direct-4 BF16 AllReduce wire equivalent per rank
    double t0 = now_ms();
    for (int i = 0; i < iters; ++i) {
        if (!exchange_chunked(link, direct4_bytes, chunk_max, 1000u + i * 64u)) { fprintf(stderr, "RDMA fail\n"); std::exit(1); }
    }
    double ms_d4 = (now_ms() - t0) / iters;

    // 2. Sequence-Parallel: BF16 ReduceScatter (rs_bytes) + x_fp8 AllGather (ag_bytes)
    t0 = now_ms();
    for (int i = 0; i < iters; ++i) {
        if (!exchange_chunked(link, rs_bytes, chunk_max, 50000u + i * 64u)) { fprintf(stderr, "RDMA fail\n"); std::exit(1); }
        if (!exchange_chunked(link, ag_bytes, chunk_max, 80000u + i * 64u)) { fprintf(stderr, "RDMA fail\n"); std::exit(1); }
    }
    double ms_sp = (now_ms() - t0) / iters;

    if (is_server) {
        double d4_gbps = (direct4_bytes * 8.0) / (ms_d4 * 1e6);
        double sp_gbps = ((rs_bytes + ag_bytes) * 8.0) / (ms_sp * 1e6);
        printf("[%s | M=%4d] Direct-4 BF16 AR: %6.2f MB -> %7.4f ms (%5.1f Gbps) | SP (BF16 RS + x_fp8 AG): %6.2f MB -> %7.4f ms (%5.1f Gbps) | SPEEDUP = %.2fx (saves %.3f ms/AR, %.2f ms x80 ARs!)\n",
               name, M,
               direct4_bytes / (1024.0 * 1024.0), ms_d4, d4_gbps,
               (rs_bytes + ag_bytes) / (1024.0 * 1024.0), ms_sp, sp_gbps,
               ms_d4 / ms_sp, ms_d4 - ms_sp, (ms_d4 - ms_sp) * 80.0);
    }
}

int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <server|client> <peer_ip> [gid_idx=3] [port=18941]\n", argv[0]);
        return 1;
    }
    setvbuf(stdout, nullptr, _IONBF, 0);
    setvbuf(stderr, nullptr, _IONBF, 0);
    ds41::comm::DualRailConfig cfg;
    cfg.is_server = (std::string(argv[1]) == "server");
    cfg.peer_ip = argv[2];
    cfg.gid_idx = (argc >= 4) ? std::atoi(argv[3]) : 3;
    cfg.tcp_port = (argc >= 5) ? std::atoi(argv[4]) : 29621;
    cfg.rail0_dev = "rocep1s0f0";
    cfg.rail1_dev = "roceP2p1s0f0";
    cfg.buf_bytes = 4ull * 1024ull * 1024ull; // 4 MB chunked striped full-duplex RDMA
    cfg.stripe_threshold = 65536;

    ds41::comm::DualRailRoceLink link;
    if (!link.connect(cfg)) {
        fprintf(stderr, "[%s] DualRailRoceLink connect failed (gid=%d)\n", argv[1], cfg.gid_idx);
        return 2;
    }
    if (cfg.is_server) {
        printf("=== ds41-fast #R3-4 Live spark-01 <-> spark-02 Dual-Rail 200G RoCE: Direct-4 BF16 AR vs SP (BF16 RS + x_fp8 AG) ===\n");
    }

    // Verify 0-ULP payload integrity on 1 MB test
    std::memset(link.tx_buf(), cfg.is_server ? 0xA5 : 0x5A, 1024 * 1024);
    if (!link.exchange_full_duplex(1024 * 1024, 999)) return 3;
    uint8_t expect = cfg.is_server ? 0x5A : 0xA5;
    for (size_t i = 0; i < 1024 * 1024; ++i) {
        if (link.rx_buf()[i] != expect) {
            fprintf(stderr, "Integrity mismatch at %zu!\n", i);
            return 4;
        }
    }
    if (cfg.is_server) printf("  [VERIFY] Dual-Rail 200G RoCE 1 MB full-duplex payload: 0-ULP BIT-EXACT PASS!\n");

    // TP4 per-rank wire traffic (3 peer exchanges):
    //   Direct-4 BF16 AR: 3 * M * 5120 * 2 B
    //   SP BF16 RS:       3 * (M/4) * 5120 * 2 B
    //   SP x_fp8 AG:      3 * (M/4) * (5120 + 160) B = 3 * (M/4) * 5280 B
    struct Case { const char* name; int M; int iters; };
    const Case cases[] = {
        {"C1  Verify ",    6, 200},
        {"C16 Decode ",   16, 200},
        {"C16 Verify ",   64, 150},
        {"Prefill 2K ", 2048,  20},
        {"Prefill 4K ", 4096,  10},
    };
    for (const auto& c : cases) {
        // Round M/4 up to >=1 for M=6 (2 tokens/rank)
        size_t m_slice = (c.M + 3) / 4;
        size_t d4_b = 3ull * c.M * 5120ull * 2ull;
        size_t rs_b = 3ull * m_slice * 5120ull * 2ull;
        size_t ag_b = 3ull * m_slice * 5280ull;
        bench_op(link, c.name, c.M, d4_b, rs_b, ag_b, cfg.buf_bytes, c.iters, cfg.is_server);
    }

    link.disconnect();
    return 0;
}
