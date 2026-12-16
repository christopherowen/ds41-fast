// ============================================================================
// tests/bench_live_ring4.cu — Pass 9B Live 4-Rank GB10 GPU Direct-MR Ring
//                             Microbenchmark & 0-ULP Bit-Exact Verifier
//
// Measures 500 back-to-back GPU-polled ops on live 4x GB10 + 2x200G RoCE:
//   1. ALLREDUCE_F32_1HOP    (M=1, 4, 6, 8): OLD 48-block polling vs
//                                            NEW 1-thread wait + float4 vec reduce
//   2. RS_F32_AG_BF16_2ROUND (M=4, 6, 8, 16, 32, 64): 1-thread wait + uint4 vec unpack
//   3. ALLGATHER_BF16_1HOP   (M=6, M=64 x 448 BF16):  1-thread wait + uint4 vec unpack
//   4. ALLGATHER_BYTES_1HOP  (256 KiB, 1 MiB, 4 MiB): 0-drop 3-phase pairwise prefill AG
//
// Also supports `--self-test` on a single idle GB10 GPU (4 in-process Direct-MR
// ranks sharing coherent HOST_NUMA slabs) to live-verify every CUDA kernel with
// 0-ULP bit-exact parity!
//
// Build (GB10 CUDA 13+, sm_121a):
//   nvcc -O3 -std=c++20 -gencode arch=compute_121a,code=sm_121a -DDS41_USE_CUDART=1 -Iinclude
//        tests/bench_live_ring4.cu src/gpu_direct_ring.cpp src/rdma_direct4.cpp
//        -libverbs -lpthread -ldl -o build/bench_live_ring4
//
// Live 4-rank usage:
//   ./build/bench_live_ring4 --rank R
//       --peers 198.51.100.11:29700,198.51.100.12:29700,198.51.100.13:29700,198.51.100.14:29700
//       --verbs rocep1s0f0:3,roceP2p1s0f0:3 [--iters 500] [--warmup 20] [--pin-cpu 6]
// ============================================================================

#include "ds41_gpu_direct_ring.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace ds41::comm;

static_assert(DS41_RING_HAS_1THREAD_WAIT == 1, "Pass 9B requires DS41_RING_HAS_1THREAD_WAIT");
static_assert(DS41_RING_HAS_ALLGATHER_BYTES == 1, "Pass 9B requires DS41_RING_HAS_ALLGATHER_BYTES");
static_assert(DS41_RING_HAS_DEV_STATE == 1, "Pass 11C requires DS41_RING_HAS_DEV_STATE");
static_assert(DS41_RING_HAS_1CTA_FASTPATH == 1, "Pass 11C requires DS41_RING_HAS_1CTA_FASTPATH");

#define CUDA_CHECK(expr)                                                              \
    do {                                                                              \
        cudaError_t err__ = (expr);                                                   \
        if (err__ != cudaSuccess) {                                                   \
            std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n",                      \
                         #expr, __FILE__, __LINE__, cudaGetErrorString(err__));       \
            std::exit(1);                                                             \
        }                                                                             \
    } while (0)

inline uint32_t f32_bits(float v) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &v, sizeof(u));
    return u;
}

inline float deterministic_f32(uint64_t seed, int rank, size_t idx) noexcept {
    uint64_t x = seed ^ (static_cast<uint64_t>(rank + 1) * 0x9E3779B97F4A7C15ull) ^
                 (static_cast<uint64_t>(idx) * 0xBF58476D1CE4E5B9ull);
    x ^= (x >> 30);
    x *= 0xBF58476D1CE4E5B9ull;
    x ^= (x >> 27);
    x *= 0x94D049BB133111EBull;
    x ^= (x >> 31);
    const int32_t s = static_cast<int32_t>(x & 0xFFFFu) - 32768;
    return static_cast<float>(s) * (1.0f / 4096.0f);
}

inline uint16_t deterministic_bf16_bits(uint64_t seed, int rank, size_t idx) noexcept {
    uint64_t x = seed ^ (static_cast<uint64_t>(rank + 1) * 0x9E3779B97F4A7C15ull) ^
                 (static_cast<uint64_t>(idx) * 0xBF58476D1CE4E5B9ull);
    x ^= (x >> 30);
    x *= 0xBF58476D1CE4E5B9ull;
    x ^= (x >> 27);
    x *= 0x94D049BB133111EBull;
    x ^= (x >> 31);
    return static_cast<uint16_t>(x & 0xFFFFu);
}

inline uint8_t deterministic_byte(uint64_t seed, int rank, size_t idx) noexcept {
    uint64_t x = seed ^ (static_cast<uint64_t>(rank + 1) * 0x9E3779B97F4A7C15ull) ^
                 (static_cast<uint64_t>(idx) * 0xBF58476D1CE4E5B9ull);
    x ^= (x >> 30);
    x *= 0xBF58476D1CE4E5B9ull;
    x ^= (x >> 27);
    x *= 0x94D049BB133111EBull;
    x ^= (x >> 31);
    return static_cast<uint8_t>(x & 0xFFu);
}

inline float ref_sum4_f32(float a, float b, float c, float d) noexcept {
    return (a + b) + (c + d);
}

inline unsigned int calc_blocks(size_t work_items, unsigned int max_blocks = 48u) noexcept {
    return static_cast<unsigned int>(
        std::min<size_t>(max_blocks, std::max<size_t>(1u, (work_items + 255u) / 256u)));
}

// ============================================================================
// CLI Parsing
// ============================================================================
struct PeerEndpoint {
    std::string ip;
    int         port = 29700;
};

struct BenchConfig {
    int         rank       = -1;
    int         iters      = 500;
    int         warmup     = 20;
    int         pin_cpu    = 6; // GB10 Cortex-X925 core (5..9, 15..19)
    bool        self_test  = false;
    std::string rail0_dev  = "rocep1s0f0";
    std::string rail1_dev  = "roceP2p1s0f0";
    int         gid_idx    = 3;
    std::array<PeerEndpoint, 4> peers{};
    bool        has_peers  = false;
};

static std::vector<std::string> split_csv(const std::string& s) {
    std::vector<std::string> out;
    size_t start = 0u;
    while (start <= s.size()) {
        const size_t pos = s.find(',', start);
        if (pos == std::string::npos) {
            out.push_back(s.substr(start));
            break;
        }
        out.push_back(s.substr(start, pos - start));
        start = pos + 1u;
    }
    return out;
}

static bool parse_args(int argc, char** argv, BenchConfig& cfg) {
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto need_val = [&]() -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for %s\n", a.c_str());
                std::exit(1);
            }
            return std::string(argv[++i]);
        };
        if (a == "--rank") {
            cfg.rank = std::atoi(need_val().c_str());
        } else if (a == "--iters") {
            cfg.iters = std::atoi(need_val().c_str());
        } else if (a == "--warmup") {
            cfg.warmup = std::atoi(need_val().c_str());
        } else if (a == "--pin-cpu") {
            cfg.pin_cpu = std::atoi(need_val().c_str());
        } else if (a == "--gid") {
            cfg.gid_idx = std::atoi(need_val().c_str());
        } else if (a == "--self-test") {
            cfg.self_test = true;
        } else if (a == "--peers") {
            const auto parts = split_csv(need_val());
            if (parts.size() != 4u) {
                std::fprintf(stderr, "--peers must list exactly 4 endpoints\n");
                return false;
            }
            for (size_t r = 0; r < 4u; ++r) {
                const size_t colon = parts[r].find(':');
                if (colon != std::string::npos) {
                    cfg.peers[r].ip   = parts[r].substr(0, colon);
                    cfg.peers[r].port = std::atoi(parts[r].substr(colon + 1u).c_str());
                } else {
                    cfg.peers[r].ip   = parts[r];
                    cfg.peers[r].port = 29700 + static_cast<int>(r);
                }
            }
            cfg.has_peers = true;
        } else if (a == "--verbs") {
            const auto parts = split_csv(need_val());
            if (parts.empty() || parts.size() > 2u) {
                std::fprintf(stderr, "--verbs must be dev0[:gid],dev1[:gid]\n");
                return false;
            }
            auto parse_dev = [&](const std::string& tok, std::string& dev_out, int& gid_out) {
                const size_t colon = tok.find(':');
                if (colon != std::string::npos) {
                    dev_out = tok.substr(0, colon);
                    gid_out = std::atoi(tok.substr(colon + 1u).c_str());
                } else {
                    dev_out = tok;
                }
            };
            parse_dev(parts[0], cfg.rail0_dev, cfg.gid_idx);
            if (parts.size() == 2u) {
                int gid1 = cfg.gid_idx;
                parse_dev(parts[1], cfg.rail1_dev, gid1);
            } else {
                cfg.rail1_dev = cfg.rail0_dev;
            }
        } else if (a == "--help" || a == "-h") {
            std::printf(
                "Usage:\n"
                "  %s --rank R --peers ip0:p0,ip1:p1,ip2:p2,ip3:p3 --verbs dev0:gid,dev1:gid\n"
                "     [--iters 500] [--warmup 20] [--pin-cpu 6]\n"
                "  %s --self-test [--iters 50]\n",
                argv[0], argv[0]);
            std::exit(0);
        } else {
            std::fprintf(stderr, "Unknown argument: %s\n", a.c_str());
            return false;
        }
    }
    return true;
}

// ============================================================================
// TCP Control Channel (Rank 0 Coordinator + Barrier + DirectSlabMrInfo Exchange)
// ============================================================================
static bool send_all(int fd, const void* buf, size_t len) {
    const auto* p = static_cast<const uint8_t*>(buf);
    size_t sent = 0u;
    while (sent < len) {
        ssize_t n = ::send(fd, p + sent, len - sent, 0);
        if (n <= 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

static bool recv_all(int fd, void* buf, size_t len) {
    auto* p = static_cast<uint8_t*>(buf);
    size_t got = 0u;
    while (got < len) {
        ssize_t n = ::recv(fd, p + got, len - got, 0);
        if (n <= 0) return false;
        got += static_cast<size_t>(n);
    }
    return true;
}

static void set_tcp_nodelay(int fd) {
    int one = 1;
    (void)::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
}

class TcpCtrlMesh {
public:
    ~TcpCtrlMesh() { close_all(); }

    bool init(int rank, const std::array<PeerEndpoint, 4>& peers) {
        rank_ = rank;
        if (rank == 0) {
            int srv = ::socket(AF_INET, SOCK_STREAM, 0);
            if (srv < 0) return false;
            int opt = 1;
            (void)::setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
            sockaddr_in addr{};
            addr.sin_family = AF_INET;
            addr.sin_addr.s_addr = INADDR_ANY;
            addr.sin_port = htons(static_cast<uint16_t>(peers[0].port));
            if (::bind(srv, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 ||
                ::listen(srv, 8) != 0) {
                ::close(srv);
                return false;
            }
            for (int c = 0; c < 3; ++c) {
                int fd = ::accept(srv, nullptr, nullptr);
                if (fd < 0) {
                    ::close(srv);
                    return false;
                }
                set_tcp_nodelay(fd);
                int wrank = -1;
                if (!recv_all(fd, &wrank, sizeof(wrank)) || wrank < 1 || wrank > 3 || worker_fds_[wrank] >= 0) {
                    ::close(fd);
                    ::close(srv);
                    return false;
                }
                worker_fds_[wrank] = fd;
            }
            ::close(srv);
            return true;
        }

        for (int tries = 0; tries < 200; ++tries) {
            int fd = ::socket(AF_INET, SOCK_STREAM, 0);
            if (fd < 0) { ::usleep(50000); continue; }
            sockaddr_in addr{};
            addr.sin_family = AF_INET;
            addr.sin_port = htons(static_cast<uint16_t>(peers[0].port));
            ::inet_pton(AF_INET, peers[0].ip.c_str(), &addr.sin_addr);
            if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0) {
                set_tcp_nodelay(fd);
                if (!send_all(fd, &rank, sizeof(rank))) {
                    ::close(fd);
                    return false;
                }
                rank0_fd_ = fd;
                return true;
            }
            ::close(fd);
            ::usleep(50000);
        }
        return false;
    }

    bool barrier(uint32_t tag) {
        if (rank_ == 0) {
            for (int r = 1; r < 4; ++r) {
                uint32_t rx = 0u;
                if (!recv_all(worker_fds_[r], &rx, sizeof(rx)) || rx != tag) return false;
            }
            for (int r = 1; r < 4; ++r) {
                if (!send_all(worker_fds_[r], &tag, sizeof(tag))) return false;
            }
            return true;
        }
        uint32_t go = 0u;
        return send_all(rank0_fd_, &tag, sizeof(tag)) &&
               recv_all(rank0_fd_, &go, sizeof(go)) &&
               go == tag;
    }

    bool exchange_slabs(
        const std::array<DirectSlabMrInfo, 4>& local_per_peer,
        std::array<DirectSlabMrInfo, 4>& remote_per_peer_out
    ) {
        struct Msg {
            uint32_t magic = 0x534C4142u;
            uint32_t pad   = 0u;
            DirectSlabMrInfo per_peer[4]{};
        };
        Msg local{};
        for (int p = 0; p < 4; ++p) local.per_peer[p] = local_per_peer[p];
        Msg reply{};
        if (rank_ == 0) {
            Msg all[4]{};
            all[0] = local;
            for (int r = 1; r < 4; ++r) {
                if (!recv_all(worker_fds_[r], &all[r], sizeof(Msg)) || all[r].magic != 0x534C4142u) {
                    return false;
                }
            }
            for (int r = 0; r < 4; ++r) {
                Msg out{};
                for (int p = 0; p < 4; ++p) {
                    if (p == r) continue;
                    out.per_peer[p] = all[p].per_peer[r];
                }
                if (r == 0) {
                    reply = out;
                } else if (!send_all(worker_fds_[r], &out, sizeof(Msg))) {
                    return false;
                }
            }
        } else {
            if (!send_all(rank0_fd_, &local, sizeof(Msg)) ||
                !recv_all(rank0_fd_, &reply, sizeof(Msg)) ||
                reply.magic != 0x534C4142u) {
                return false;
            }
        }
        for (int p = 0; p < 4; ++p) remote_per_peer_out[p] = reply.per_peer[p];
        return true;
    }

    void close_all() {
        if (rank0_fd_ >= 0) { ::close(rank0_fd_); rank0_fd_ = -1; }
        for (int r = 0; r < 4; ++r) {
            if (worker_fds_[r] >= 0) { ::close(worker_fds_[r]); worker_fds_[r] = -1; }
        }
    }

private:
    int rank_ = -1;
    int rank0_fd_ = -1;
    int worker_fds_[4]{-1, -1, -1, -1};
};

// ============================================================================
// GPU Direct-MR Collective Dispatch Helpers (Used by Both Live & Self-Test!)
// ============================================================================
static void launch_allreduce_f32_old48(
    GpuDirectRingControl* d_ctrl,
    const float* d_in,
    float* d_out,
    size_t elem_count,
    uint32_t flags,
    cudaStream_t stream
) {
    if (elem_count <= 10240u) {
        ds41_ring_stage_and_signal_f32_kernel<<<1, 512, 0, stream>>>(
            d_ctrl, d_in, GpuDirectRingOp::ALLREDUCE_F32_1HOP,
            static_cast<uint64_t>(elem_count), flags);
    } else {
        const unsigned int sb = calc_blocks((elem_count + 3u) >> 2);
        ds41_ring_stage_tx_f32_kernel<<<sb, 256, 0, stream>>>(
            d_ctrl, d_in, static_cast<uint64_t>(elem_count));
        ds41_ring_signal_ready_kernel<<<1, 1, 0, stream>>>(
            d_ctrl, GpuDirectRingOp::ALLREDUCE_F32_1HOP,
            static_cast<uint64_t>(elem_count), static_cast<uint32_t>(sizeof(float)), flags);
    }
    // Deliberately replicates old 48-SM polling contention for apples-to-apples A/B comparison!
    const unsigned int old_wait_blocks = calc_blocks(elem_count, 48u);
    ds41_ring_wait_and_reduce4_f32_kernel<<<old_wait_blocks, 256, 0, stream>>>(
        d_ctrl, d_out, nullptr, static_cast<uint64_t>(elem_count));
}

static void launch_allreduce_f32_new1t(
    GpuDirectRingControl* d_ctrl,
    GpuRingDevState* d_ds,
    const float* d_in,
    float* d_out,
    size_t elem_count,
    uint32_t flags,
    cudaStream_t stream
) {
    if (elem_count <= 30720u) {
        const unsigned int cta_threads = (elem_count > 10240u) ? 1024u : 512u;
        ds41_ring_stage_and_signal_f32_kernel<<<1, cta_threads, 0, stream>>>(
            d_ctrl, d_in, GpuDirectRingOp::ALLREDUCE_F32_1HOP,
            static_cast<uint64_t>(elem_count), flags, d_ds);
    } else {
        const unsigned int sb = calc_blocks((elem_count + 3u) >> 2);
        if (d_ds) {
            ds41_ring_wait_send_credit_1thread_kernel<<<1, 32, 0, stream>>>(d_ctrl, d_ds);
        }
        ds41_ring_stage_tx_f32_kernel<<<sb, 256, 0, stream>>>(
            d_ctrl, d_in, static_cast<uint64_t>(elem_count), d_ds);
        ds41_ring_signal_ready_kernel<<<1, 1, 0, stream>>>(
            d_ctrl, GpuDirectRingOp::ALLREDUCE_F32_1HOP,
            static_cast<uint64_t>(elem_count), static_cast<uint32_t>(sizeof(float)), flags, d_ds);
    }
    if (elem_count <= 10240u) {
        ds41_ring_wait_and_reduce4_f32_1cta_kernel<<<1, 512, 0, stream>>>(
            d_ctrl, d_out, nullptr, static_cast<uint64_t>(elem_count), 40000000u, 0ull, d_ds, d_in);
    } else {
        ds41_ring_wait_peer_flags_1thread_kernel<<<1, 32, 0, stream>>>(
            d_ctrl, static_cast<uint64_t>(elem_count) * sizeof(float), 40000000u, 0ull, d_ds);
        const unsigned int rb = calc_blocks((elem_count + 3u) >> 2, 48u);
        ds41_ring_reduce4_f32_vec_kernel<<<rb, 256, 0, stream>>>(
            d_ctrl, d_out, nullptr, static_cast<uint64_t>(elem_count), 0ull, d_ds, d_in);
    }
}

static void launch_rsag_bf16_new1t(
    GpuDirectRingControl* d_ctrl,
    GpuRingDevState* d_ds,
    const float* d_in,
    float* d_out_f32,
    size_t elem_count,
    uint32_t flags,
    cudaStream_t stream
) {
    if (elem_count <= 30720u) {
        ds41_ring_stage_and_signal_f32_kernel<<<1, 512, 0, stream>>>(
            d_ctrl, d_in, GpuDirectRingOp::RS_F32_AG_BF16_2ROUND,
            static_cast<uint64_t>(elem_count), flags, d_ds);
    } else {
        const unsigned int sb = calc_blocks((elem_count + 3u) >> 2);
        if (d_ds) {
            ds41_ring_wait_send_credit_1thread_kernel<<<1, 32, 0, stream>>>(d_ctrl, d_ds);
        }
        ds41_ring_stage_tx_f32_kernel<<<sb, 256, 0, stream>>>(
            d_ctrl, d_in, static_cast<uint64_t>(elem_count), d_ds);
        ds41_ring_signal_ready_kernel<<<1, 1, 0, stream>>>(
            d_ctrl, GpuDirectRingOp::RS_F32_AG_BF16_2ROUND,
            static_cast<uint64_t>(elem_count), static_cast<uint32_t>(sizeof(float)), flags, d_ds);
    }
    ds41_ring_wait_bf16ag_1thread_kernel<<<1, 32, 0, stream>>>(
        d_ctrl, static_cast<uint64_t>(elem_count), 40000000u, 0ull, d_ds);
    const unsigned int ub = calc_blocks((elem_count + 7u) >> 3, 48u);
    ds41_ring_unpack_bf16ag_vec_kernel<<<ub, 256, 0, stream>>>(
        d_ctrl, d_out_f32, nullptr, static_cast<uint64_t>(elem_count), 0ull, d_ds);
}

static void launch_allgather_bf16_new1t(
    GpuDirectRingControl* d_ctrl,
    GpuRingDevState* d_ds,
    const __nv_bfloat16* d_in,
    __nv_bfloat16* d_out,
    size_t elem_count,
    uint32_t flags,
    cudaStream_t stream
) {
    if (elem_count <= 20480u) {
        ds41_ring_stage_and_signal_bf16_kernel<<<1, 512, 0, stream>>>(
            d_ctrl, d_in, GpuDirectRingOp::ALLGATHER_BF16_1HOP,
            static_cast<uint64_t>(elem_count), flags, d_ds);
        ds41_ring_wait_and_unpack_allgather_bf16_1cta_kernel<<<1, 512, 0, stream>>>(
            d_ctrl, d_out, static_cast<uint64_t>(elem_count), static_cast<uint64_t>(elem_count),
            1ull, 0ull, 40000000u, 0ull, d_ds);
    } else {
        const unsigned int sb = calc_blocks((elem_count + 7u) >> 3);
        if (d_ds) {
            ds41_ring_wait_send_credit_1thread_kernel<<<1, 32, 0, stream>>>(d_ctrl, d_ds);
        }
        ds41_ring_stage_tx_bf16_kernel<<<sb, 256, 0, stream>>>(
            d_ctrl, d_in, static_cast<uint64_t>(elem_count), d_ds);
        ds41_ring_signal_ready_kernel<<<1, 1, 0, stream>>>(
            d_ctrl, GpuDirectRingOp::ALLGATHER_BF16_1HOP,
            static_cast<uint64_t>(elem_count), static_cast<uint32_t>(sizeof(uint16_t)), flags, d_ds);
        ds41_ring_wait_peer_flags_1thread_kernel<<<1, 32, 0, stream>>>(
            d_ctrl, static_cast<uint64_t>(elem_count) * sizeof(uint16_t), 40000000u, 0ull, d_ds);
        const unsigned int ub = calc_blocks(((4u * elem_count) + 7u) >> 3, 48u);
        ds41_ring_unpack_allgather_bf16_vec_kernel<<<ub, 256, 0, stream>>>(
            d_ctrl, d_out, static_cast<uint64_t>(elem_count), static_cast<uint64_t>(elem_count),
            1ull, 0ull, 0ull, d_ds);
    }
}

static void launch_allgather_bytes_new1t(
    GpuDirectRingControl* d_ctrl,
    GpuRingDevState* d_ds,
    const uint8_t* d_in,
    uint8_t* d_out,
    size_t chunk_bytes,
    uint32_t flags,
    cudaStream_t stream
) {
    const unsigned int sb = calc_blocks((chunk_bytes + 15u) >> 4, 48u);
    if (d_ds) {
        ds41_ring_wait_send_credit_1thread_kernel<<<1, 32, 0, stream>>>(d_ctrl, d_ds);
    }
    ds41_ring_stage_tx_bytes_kernel<<<sb, 256, 0, stream>>>(
        d_ctrl, d_in, static_cast<uint64_t>(chunk_bytes), d_ds);
    ds41_ring_signal_ready_kernel<<<1, 1, 0, stream>>>(
        d_ctrl, GpuDirectRingOp::ALLGATHER_BYTES_1HOP,
        static_cast<uint64_t>(chunk_bytes), 1u, flags, d_ds);
    ds41_ring_wait_peer_flags_1thread_kernel<<<1, 32, 0, stream>>>(
        d_ctrl, static_cast<uint64_t>(chunk_bytes), 40000000u, 0ull, d_ds);
    const unsigned int ub = calc_blocks(((4u * chunk_bytes) + 15u) >> 4, 48u);
    ds41_ring_unpack_allgather_bytes_kernel<<<ub, 256, 0, stream>>>(
        d_ctrl, d_out, static_cast<uint64_t>(chunk_bytes), static_cast<uint64_t>(chunk_bytes),
        0ull, 0ull, 0u, d_ds);
}

// ============================================================================
// Single-GPU 4-Rank In-Process Direct-MR Self-Test (Verifies All GPU Kernels!)
// ============================================================================
class LocalDirectMrFabric {
public:
    void attach_rank(int rank, uint8_t* slab_ptr, size_t slab_bytes) {
        slab_ptrs_[rank]  = slab_ptr;
        slab_bytes_[rank] = slab_bytes;
    }

    bool post_write_with_flag(
        int src_rank, int dst_rank, uint32_t rail,
        size_t local_data_off, size_t remote_data_off, size_t data_bytes,
        size_t remote_flag_off, uint64_t flag_val, uint64_t wr_id
    ) {
        if (src_rank < 0 || src_rank >= 4 || dst_rank < 0 || dst_rank >= 4 || src_rank == dst_rank || rail >= 2u) {
            return false;
        }
        uint8_t* src = slab_ptrs_[src_rank];
        uint8_t* dst = slab_ptrs_[dst_rank];
        if (!src || !dst ||
            local_data_off + data_bytes > slab_bytes_[src_rank] ||
            remote_data_off + data_bytes > slab_bytes_[dst_rank] ||
            remote_flag_off + sizeof(uint64_t) > slab_bytes_[dst_rank]) {
            return false;
        }
        if (data_bytes > 0u) {
            std::memcpy(dst + remote_data_off, src + local_data_off, data_bytes);
        }
        ring_host_to_gpu_dma_fence();
        ring_host_store_release(reinterpret_cast<uint64_t*>(dst + remote_flag_off), flag_val);
        const int pidx = ring_peer_index(src_rank, dst_rank);
        std::lock_guard<std::mutex> lk(cq_mtx_[src_rank][pidx][rail]);
        ready_cqes_[src_rank][pidx][rail].push_back(wr_id);
        return true;
    }

    int poll_send_cq(int src_rank, int dst_rank, uint32_t rail, uint64_t* wr_ids_out, int max_cqes) {
        const int pidx = ring_peer_index(src_rank, dst_rank);
        std::lock_guard<std::mutex> lk(cq_mtx_[src_rank][pidx][rail]);
        auto& q = ready_cqes_[src_rank][pidx][rail];
        int n = 0;
        while (n < max_cqes && !q.empty()) {
            wr_ids_out[n++] = q.front();
            q.erase(q.begin());
        }
        return n;
    }

private:
    uint8_t* slab_ptrs_[4]{nullptr, nullptr, nullptr, nullptr};
    size_t   slab_bytes_[4]{0u, 0u, 0u, 0u};
    std::mutex cq_mtx_[4][3][2];
    std::vector<uint64_t> ready_cqes_[4][3][2];
};

class LocalDirectMrLink {
public:
    LocalDirectMrLink(LocalDirectMrFabric& f, int self_r, int peer_r, size_t cap)
        : fabric_(f), self_(self_r), peer_(peer_r), cap_(cap) {}

    uint8_t* direct_wire_send_ptr() noexcept { return nullptr; }
    uint8_t* direct_wire_recv_ptr() noexcept { return nullptr; }
    size_t   direct_wire_capacity_bytes() const noexcept { return cap_; }
    size_t   stripe_threshold_bytes() const noexcept { return kGpuDirectRingRsbalMinBytes; }
    bool     post_exchange_full_duplex(size_t, uint32_t, bool) { return false; }
    bool     wait_exchange_full_duplex() { return false; }
    bool     direct_slab_ready() const noexcept { return true; }
    bool     post_direct_write_with_flag(
        uint32_t rail, size_t l_off, size_t r_off, size_t nbytes,
        size_t f_off, uint64_t f_val, uint64_t wr_id
    ) {
        return fabric_.post_write_with_flag(self_, peer_, rail, l_off, r_off, nbytes, f_off, f_val, wr_id);
    }
    int poll_direct_send_cq(uint32_t rail, uint64_t* out, int max_cqes) {
        return fabric_.poll_send_cq(self_, peer_, rail, out, max_cqes);
    }

private:
    LocalDirectMrFabric& fabric_;
    int self_ = 0;
    int peer_ = 0;
    size_t cap_ = 0;
};

static int run_single_gpu_self_test(int iters) {
    constexpr size_t kMaxBytes = 4u * 1024u * 1024u; // 4 MiB
    constexpr size_t kMaxF32   = 64u * 5120u;        // M=64 FP32 = 1.25 MiB
    constexpr uint32_t kFlags  = kRingFlagDefault;

    CUDA_CHECK(cudaSetDevice(0));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("=== Pass 9B Single-GPU 4-Rank Direct-MR Self-Test (%s, SM %d.%d, iters=%d) ===\n",
                prop.name, prop.major, prop.minor, iters);

    LocalDirectMrFabric fabric;
    std::array<GpuDirectRingAllocator, 4> allocs;
    std::array<std::array<std::unique_ptr<LocalDirectMrLink>, 3>, 4> links;
    std::array<RdmaDirect4MeshT<LocalDirectMrLink>, 4> meshes;
    std::array<GpuDirectRingProxy, 4> proxies;
    std::array<cudaStream_t, 4> streams{};
    std::array<float*, 4> d_f32_in{};
    std::array<float*, 4> d_f32_out{};
    std::array<__nv_bfloat16*, 4> d_bf16_in{};
    std::array<__nv_bfloat16*, 4> d_bf16_out{};
    std::array<uint8_t*, 4> d_bytes_in{};
    std::array<uint8_t*, 4> d_bytes_out{};

    for (int r = 0; r < 4; ++r) {
        GpuDirectRingSlabConfig scfg{};
        scfg.rank = r;
        scfg.world_size = 4;
        scfg.slot_tx_bytes = kMaxBytes;
        scfg.slot_rx_bytes = kMaxBytes;
        scfg.slot_aux_bytes = 1u * 1024u * 1024u;
        if (!allocs[r].allocate_ring_slab(scfg)) {
            std::fprintf(stderr, "Failed to allocate ring slab rank=%d\n", r);
            return 1;
        }
        if (allocs[r].dev_state() == nullptr) {
            std::fprintf(stderr, "Failed to allocate GPU-HBM GpuRingDevState rank=%d\n", r);
            return 1;
        }
        fabric.attach_rank(r, static_cast<uint8_t*>(allocs[r].slab_host_ptr()), allocs[r].slab_bytes());
        CUDA_CHECK(cudaStreamCreateWithFlags(&streams[r], cudaStreamNonBlocking));
        CUDA_CHECK(cudaMalloc(&d_f32_in[r],  kMaxF32 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_f32_out[r], kMaxF32 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_bf16_in[r],  64u * 448u * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_bf16_out[r], 4u * 64u * 448u * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_bytes_in[r],  kMaxBytes));
        CUDA_CHECK(cudaMalloc(&d_bytes_out[r], 4u * kMaxBytes));
    }
    std::printf("  Allocator backend: %s (slab=%.2f MiB/rank)\n",
                GpuDirectRingAllocator::backend_name(allocs[0].backend()),
                static_cast<double>(allocs[0].slab_bytes()) / (1024.0 * 1024.0));

    for (int r = 0; r < 4; ++r) {
        for (int k = 0; k < 3; ++k) {
            links[r][k] = std::make_unique<LocalDirectMrLink>(fabric, r, ring_peer_rank(r, k), kMaxBytes);
        }
        if (!meshes[r].init(r, links[r][0].get(), links[r][1].get(), links[r][2].get()) ||
            !meshes[r].supports_direct_mr()) {
            std::fprintf(stderr, "Local Direct-MR mesh init failed rank=%d\n", r);
            return 1;
        }
        GpuDirectRingProxyConfig pcfg{};
        pcfg.rank = r;
        pcfg.world_size = 4;
        pcfg.pin_cpu = -1;
        pcfg.enable_direct_mr = true;
        pcfg.rsbal_enabled = true;
        pcfg.rsbal_min_bytes = kGpuDirectRingRsbalMinBytes;
        pcfg.pairwise_min_bytes = kGpuDirectRingPairwiseMinBytes;
        if (!proxies[r].start(allocs[r].control_host(), &meshes[r], pcfg) || !proxies[r].direct_mr_active()) {
            std::fprintf(stderr, "Local Direct-MR proxy start failed rank=%d\n", r);
            return 1;
        }
    }

    auto sync_all = [&](const char* stage_name) {
        for (int r = 0; r < 4; ++r) {
            CUDA_CHECK(cudaStreamSynchronize(streams[r]));
            const uint32_t flt = ring_host_load_acquire_u32(&allocs[r].control_host()->fault);
            if (flt != 0u) {
                auto* ctrl = allocs[r].control_host();
                const uint64_t seq = ctrl->gpu_seq_counter;
                const auto& sl = ctrl->slots[ring_slot_index(seq, ctrl->initial_seq)];
                const auto pst = proxies[r].stats();
                std::fprintf(stderr,
                    "Ring fault during %s on rank=%d code=%u seq=%llu ready=%llu done=%llu "
                    "send_done=%llu aux=%llu flags=[%llu/%llu, %llu/%llu, %llu/%llu] ops=%llu\n",
                    stage_name, r, flt,
                    static_cast<unsigned long long>(seq),
                    static_cast<unsigned long long>(sl.gpu_ready_seq),
                    static_cast<unsigned long long>(sl.cpu_done_seq),
                    static_cast<unsigned long long>(sl.send_done_seq),
                    static_cast<unsigned long long>(sl.local_aux_ready_seq),
                    static_cast<unsigned long long>(sl.peer_rx_flag[0][0].seq),
                    static_cast<unsigned long long>(sl.peer_rx_flag[0][1].seq),
                    static_cast<unsigned long long>(sl.peer_rx_flag[1][0].seq),
                    static_cast<unsigned long long>(sl.peer_rx_flag[1][1].seq),
                    static_cast<unsigned long long>(sl.peer_rx_flag[2][0].seq),
                    static_cast<unsigned long long>(sl.peer_rx_flag[2][1].seq),
                    static_cast<unsigned long long>(pst.ops_completed));
                std::exit(1);
            }
        }
    };

    // On a single GPU simulating 4 ranks, always retire all 4 ranks' stage+signal kernels
    // before launching wait kernels so stream[0]'s GPU polling cannot serialize ahead of
    // streams[1..3]'s stage+signal on the single GPU compute queue!
    // (On 4 separate GB10 Sparks, each rank owns its own GPU so stage+signal+wait+reduce
    //  all run back-to-back in one stream / CUDA Graph.)

    // 1. ALLREDUCE_F32_1HOP (M=1, 4, 6, 8 + odd 5123 & 30723): OLD 48-block vs Pass 11C HBM-state / 1-CTA!
    for (size_t n : {size_t(5120u), size_t(4u * 5120u), size_t(6u * 5120u), size_t(8u * 5120u),
                     size_t(5123u), size_t(30723u)}) {
        const uint64_t seed = 10000ull + n;
        std::array<std::vector<float>, 4> h_in;
        for (int r = 0; r < 4; ++r) {
            h_in[r].resize(n);
            for (size_t i = 0; i < n; ++i) h_in[r][i] = deterministic_f32(seed, r, i);
            CUDA_CHECK(cudaMemcpy(d_f32_in[r], h_in[r].data(), n * sizeof(float), cudaMemcpyHostToDevice));
        }

        // 1a. Verify OLD 48-block polling path (pre-11C baseline without GpuRingDevState)
        for (int r = 0; r < 4; ++r) {
            if (n <= 10240u) {
                ds41_ring_stage_and_signal_f32_kernel<<<1, 512, 0, streams[r]>>>(
                    allocs[r].control_dev(), d_f32_in[r], GpuDirectRingOp::ALLREDUCE_F32_1HOP,
                    static_cast<uint64_t>(n), kFlags);
            } else {
                const unsigned int sb = calc_blocks((n + 3u) >> 2);
                ds41_ring_stage_tx_f32_kernel<<<sb, 256, 0, streams[r]>>>(
                    allocs[r].control_dev(), d_f32_in[r], static_cast<uint64_t>(n));
                ds41_ring_signal_ready_kernel<<<1, 1, 0, streams[r]>>>(
                    allocs[r].control_dev(), GpuDirectRingOp::ALLREDUCE_F32_1HOP,
                    static_cast<uint64_t>(n), static_cast<uint32_t>(sizeof(float)), kFlags);
            }
        }
        sync_all("ar_f32_old48_stage");
        for (int r = 0; r < 4; ++r) {
            const unsigned int old_wait_blocks = calc_blocks(n, 48u);
            ds41_ring_wait_and_reduce4_f32_kernel<<<old_wait_blocks, 256, 0, streams[r]>>>(
                allocs[r].control_dev(), d_f32_out[r], nullptr, static_cast<uint64_t>(n));
        }
        sync_all("ar_f32_old48_wait");
        for (int r = 0; r < 4; ++r) {
            if (!allocs[r].sync_dev_state()) {
                std::fprintf(stderr, "sync_dev_state failed rank=%d\n", r);
                return 1;
            }
            std::vector<float> got(n);
            CUDA_CHECK(cudaMemcpy(got.data(), d_f32_out[r], n * sizeof(float), cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < n; ++i) {
                const float ref = ref_sum4_f32(h_in[0][i], h_in[1][i], h_in[2][i], h_in[3][i]);
                if (f32_bits(got[i]) != f32_bits(ref)) {
                    std::fprintf(stderr, "OLD ALLREDUCE_F32 bit diff n=%zu r=%d i=%zu\n", n, r, i);
                    return 1;
                }
            }
        }

        // 1b. Verify Pass 11C HBM-state / 1-CTA path (`iters` back-to-back!)
        for (int it = 0; it < std::max(1, iters); ++it) {
            for (int r = 0; r < 4; ++r) {
                GpuRingDevState* d_ds = allocs[r].dev_state();
                if (n <= 30720u) {
                    ds41_ring_stage_and_signal_f32_kernel<<<1, 512, 0, streams[r]>>>(
                        allocs[r].control_dev(), d_f32_in[r], GpuDirectRingOp::ALLREDUCE_F32_1HOP,
                        static_cast<uint64_t>(n), kFlags, d_ds);
                } else {
                    const unsigned int sb = calc_blocks((n + 3u) >> 2);
                    ds41_ring_wait_send_credit_1thread_kernel<<<1, 32, 0, streams[r]>>>(
                        allocs[r].control_dev(), d_ds);
                    ds41_ring_stage_tx_f32_kernel<<<sb, 256, 0, streams[r]>>>(
                        allocs[r].control_dev(), d_f32_in[r], static_cast<uint64_t>(n), d_ds);
                    ds41_ring_signal_ready_kernel<<<1, 1, 0, streams[r]>>>(
                        allocs[r].control_dev(), GpuDirectRingOp::ALLREDUCE_F32_1HOP,
                        static_cast<uint64_t>(n), static_cast<uint32_t>(sizeof(float)), kFlags, d_ds);
                }
            }
            sync_all("ar_f32_new1t_stage");
            for (int r = 0; r < 4; ++r) {
                GpuRingDevState* d_ds = allocs[r].dev_state();
                if (n <= 10240u) {
                    ds41_ring_wait_and_reduce4_f32_1cta_kernel<<<1, 512, 0, streams[r]>>>(
                        allocs[r].control_dev(), d_f32_out[r], nullptr,
                        static_cast<uint64_t>(n), 40000000u, 0ull, d_ds, d_f32_in[r]);
                } else {
                    ds41_ring_wait_peer_flags_1thread_kernel<<<1, 32, 0, streams[r]>>>(
                        allocs[r].control_dev(), static_cast<uint64_t>(n) * sizeof(float), 40000000u, 0ull, d_ds);
                    const unsigned int rb = calc_blocks((n + 3u) >> 2, 48u);
                    ds41_ring_reduce4_f32_vec_kernel<<<rb, 256, 0, streams[r]>>>(
                        allocs[r].control_dev(), d_f32_out[r], nullptr, static_cast<uint64_t>(n), 0ull, d_ds, d_f32_in[r]);
                }
            }
            sync_all("ar_f32_new1t_wait");
        }
        for (int r = 0; r < 4; ++r) {
            std::vector<float> got(n);
            CUDA_CHECK(cudaMemcpy(got.data(), d_f32_out[r], n * sizeof(float), cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < n; ++i) {
                const float ref = ref_sum4_f32(h_in[0][i], h_in[1][i], h_in[2][i], h_in[3][i]);
                if (f32_bits(got[i]) != f32_bits(ref)) {
                    std::fprintf(stderr, "NEW 11C ALLREDUCE_F32 bit diff n=%zu r=%d i=%zu\n", n, r, i);
                    return 1;
                }
            }
        }
    }
    std::printf("  [PASS] ALLREDUCE_F32_1HOP (old48 + Pass 11C 1-CTA/HBM-state, M=1,4,6,8 + odd 5123,30723): 0 BIT DIFFS!\n");

    // 2. RS_F32_AG_BF16_2ROUND (M=4, 6, 8, 16, 32, 64 + odd 9999): Pass 11C HBM-state!
    for (size_t n : {size_t(4u * 5120u), size_t(6u * 5120u), size_t(8u * 5120u),
                     size_t(16u * 5120u), size_t(32u * 5120u), size_t(64u * 5120u), size_t(9999u)}) {
        const uint64_t seed = 20000ull + n;
        std::array<std::vector<float>, 4> h_in;
        for (int r = 0; r < 4; ++r) {
            h_in[r].resize(n);
            for (size_t i = 0; i < n; ++i) h_in[r][i] = deterministic_f32(seed, r, i);
            CUDA_CHECK(cudaMemcpy(d_f32_in[r], h_in[r].data(), n * sizeof(float), cudaMemcpyHostToDevice));
        }
        for (int r = 0; r < 4; ++r) {
            GpuRingDevState* d_ds = allocs[r].dev_state();
            if (n <= 30720u) {
                ds41_ring_stage_and_signal_f32_kernel<<<1, 512, 0, streams[r]>>>(
                    allocs[r].control_dev(), d_f32_in[r], GpuDirectRingOp::RS_F32_AG_BF16_2ROUND,
                    static_cast<uint64_t>(n), kFlags, d_ds);
            } else {
                const unsigned int sb = calc_blocks((n + 3u) >> 2);
                ds41_ring_wait_send_credit_1thread_kernel<<<1, 1, 0, streams[r]>>>(
                    allocs[r].control_dev(), d_ds);
                ds41_ring_stage_tx_f32_kernel<<<sb, 256, 0, streams[r]>>>(
                    allocs[r].control_dev(), d_f32_in[r], static_cast<uint64_t>(n), d_ds);
                ds41_ring_signal_ready_kernel<<<1, 1, 0, streams[r]>>>(
                    allocs[r].control_dev(), GpuDirectRingOp::RS_F32_AG_BF16_2ROUND,
                    static_cast<uint64_t>(n), static_cast<uint32_t>(sizeof(float)), kFlags, d_ds);
            }
        }
        sync_all("rsag_stage");
        for (int r = 0; r < 4; ++r) {
            GpuRingDevState* d_ds = allocs[r].dev_state();
            ds41_ring_wait_bf16ag_1thread_kernel<<<1, 1, 0, streams[r]>>>(
                allocs[r].control_dev(), static_cast<uint64_t>(n), 40000000u, 0ull, d_ds);
            const unsigned int ub = calc_blocks((n + 7u) >> 3, 48u);
            ds41_ring_unpack_bf16ag_vec_kernel<<<ub, 256, 0, streams[r]>>>(
                allocs[r].control_dev(), d_f32_out[r], nullptr, static_cast<uint64_t>(n), 0ull, d_ds);
        }
        sync_all("rsag_wait");
        for (int r = 0; r < 4; ++r) {
            std::vector<float> got(n);
            CUDA_CHECK(cudaMemcpy(got.data(), d_f32_out[r], n * sizeof(float), cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < n; ++i) {
                const float ref = bf16_to_float(float_to_bf16_rn(
                    ref_sum4_f32(h_in[0][i], h_in[1][i], h_in[2][i], h_in[3][i])));
                if (f32_bits(got[i]) != f32_bits(ref)) {
                    std::fprintf(stderr, "RS_F32_AG_BF16 bit diff n=%zu r=%d i=%zu\n", n, r, i);
                    return 1;
                }
            }
        }
    }
    std::printf("  [PASS] RS_F32_AG_BF16_2ROUND (Pass 11C HBM-state, M=4,6,8,16,32,64 + odd 9999): 0 BIT DIFFS!\n");

    // 3. ALLGATHER_BF16_1HOP (M=6 1-CTA 2-kernel + M=64 multi-CTA HBM-state): 0 BIT DIFFS!
    for (size_t M : {size_t(6u), size_t(64u)}) {
        const size_t n = M * 448u;
        const uint64_t seed = 30000ull + M;
        std::array<std::vector<uint16_t>, 4> h_in;
        for (int r = 0; r < 4; ++r) {
            h_in[r].resize(n);
            for (size_t i = 0; i < n; ++i) h_in[r][i] = deterministic_bf16_bits(seed, r, i);
            CUDA_CHECK(cudaMemcpy(d_bf16_in[r], h_in[r].data(), n * sizeof(uint16_t), cudaMemcpyHostToDevice));
        }
        for (int r = 0; r < 4; ++r) {
            GpuRingDevState* d_ds = allocs[r].dev_state();
            if (n <= 20480u) {
                ds41_ring_stage_and_signal_bf16_kernel<<<1, 512, 0, streams[r]>>>(
                    allocs[r].control_dev(), d_bf16_in[r], GpuDirectRingOp::ALLGATHER_BF16_1HOP,
                    static_cast<uint64_t>(n), kFlags, d_ds);
            } else {
                const unsigned int sb = calc_blocks((n + 7u) >> 3);
                ds41_ring_wait_send_credit_1thread_kernel<<<1, 1, 0, streams[r]>>>(
                    allocs[r].control_dev(), d_ds);
                ds41_ring_stage_tx_bf16_kernel<<<sb, 256, 0, streams[r]>>>(
                    allocs[r].control_dev(), d_bf16_in[r], static_cast<uint64_t>(n), d_ds);
                ds41_ring_signal_ready_kernel<<<1, 1, 0, streams[r]>>>(
                    allocs[r].control_dev(), GpuDirectRingOp::ALLGATHER_BF16_1HOP,
                    static_cast<uint64_t>(n), static_cast<uint32_t>(sizeof(uint16_t)), kFlags, d_ds);
            }
        }
        sync_all("ag_bf16_stage");
        for (int r = 0; r < 4; ++r) {
            GpuRingDevState* d_ds = allocs[r].dev_state();
            if (n <= 20480u) {
                ds41_ring_wait_and_unpack_allgather_bf16_1cta_kernel<<<1, 512, 0, streams[r]>>>(
                    allocs[r].control_dev(), d_bf16_out[r], static_cast<uint64_t>(n), static_cast<uint64_t>(n),
                    1ull, 0ull, 40000000u, 0ull, d_ds);
            } else {
                ds41_ring_wait_peer_flags_1thread_kernel<<<1, 1, 0, streams[r]>>>(
                    allocs[r].control_dev(), static_cast<uint64_t>(n) * sizeof(uint16_t), 40000000u, 0ull, d_ds);
                const unsigned int ub = calc_blocks(((4u * n) + 7u) >> 3, 48u);
                ds41_ring_unpack_allgather_bf16_vec_kernel<<<ub, 256, 0, streams[r]>>>(
                    allocs[r].control_dev(), d_bf16_out[r], static_cast<uint64_t>(n), static_cast<uint64_t>(n),
                    1ull, 0ull, 0ull, d_ds);
            }
        }
        sync_all("ag_bf16_wait");
        for (int r = 0; r < 4; ++r) {
            std::vector<uint16_t> got(4u * n);
            CUDA_CHECK(cudaMemcpy(got.data(), d_bf16_out[r], 4u * n * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            for (int src = 0; src < 4; ++src) {
                if (std::memcmp(got.data() + static_cast<size_t>(src) * n,
                                h_in[src].data(), n * sizeof(uint16_t)) != 0) {
                    std::fprintf(stderr, "ALLGATHER_BF16 bit diff M=%zu r=%d src=%d\n", M, r, src);
                    return 1;
                }
            }
        }
    }
    std::printf("  [PASS] ALLGATHER_BF16_1HOP (Pass 11C 1-CTA M=6 + HBM-state M=64 x 448 BF16): 0 BIT DIFFS!\n");

    // 4. ALLGATHER_BYTES_1HOP (256 KiB, 300007 B unaligned, 1 MiB, 4 MiB + skip_self=1): Pass 11C HBM-state!
    for (size_t sz : {size_t(256u * 1024u), size_t(300007u), size_t(1u * 1024u * 1024u), size_t(4u * 1024u * 1024u)}) {
        const uint64_t seed = 40000ull + sz;
        std::array<std::vector<uint8_t>, 4> h_in;
        for (int r = 0; r < 4; ++r) {
            h_in[r].resize(sz);
            for (size_t i = 0; i < sz; ++i) h_in[r][i] = deterministic_byte(seed, r, i);
            CUDA_CHECK(cudaMemcpy(d_bytes_in[r], h_in[r].data(), sz, cudaMemcpyHostToDevice));
        }
        const uint32_t skip_self = (sz == 1u * 1024u * 1024u) ? 1u : 0u;
        if (skip_self) {
            for (int r = 0; r < 4; ++r) {
                CUDA_CHECK(cudaMemset(d_bytes_out[r], 0xAA, 4u * sz));
                CUDA_CHECK(cudaMemcpy(d_bytes_out[r] + static_cast<size_t>(r) * sz,
                                      h_in[r].data(), sz, cudaMemcpyHostToDevice));
            }
        }
        for (int r = 0; r < 4; ++r) {
            GpuRingDevState* d_ds = allocs[r].dev_state();
            const unsigned int sb = calc_blocks((sz + 15u) >> 4, 48u);
            ds41_ring_wait_send_credit_1thread_kernel<<<1, 1, 0, streams[r]>>>(
                allocs[r].control_dev(), d_ds);
            ds41_ring_stage_tx_bytes_kernel<<<sb, 256, 0, streams[r]>>>(
                allocs[r].control_dev(), d_bytes_in[r], static_cast<uint64_t>(sz), d_ds);
            ds41_ring_signal_ready_kernel<<<1, 1, 0, streams[r]>>>(
                allocs[r].control_dev(), GpuDirectRingOp::ALLGATHER_BYTES_1HOP,
                static_cast<uint64_t>(sz), 1u, kFlags, d_ds);
        }
        sync_all("ag_bytes_stage");
        for (int r = 0; r < 4; ++r) {
            GpuRingDevState* d_ds = allocs[r].dev_state();
            ds41_ring_wait_peer_flags_1thread_kernel<<<1, 1, 0, streams[r]>>>(
                allocs[r].control_dev(), static_cast<uint64_t>(sz), 40000000u, 0ull, d_ds);
            const unsigned int ub = calc_blocks(((4u * sz) + 15u) >> 4, 48u);
            ds41_ring_unpack_allgather_bytes_kernel<<<ub, 256, 0, streams[r]>>>(
                allocs[r].control_dev(), d_bytes_out[r], static_cast<uint64_t>(sz), static_cast<uint64_t>(sz),
                0ull, 0ull, skip_self, d_ds);
        }
        sync_all("ag_bytes_wait");
        for (int r = 0; r < 4; ++r) {
            std::vector<uint8_t> got(4u * sz);
            CUDA_CHECK(cudaMemcpy(got.data(), d_bytes_out[r], 4u * sz, cudaMemcpyDeviceToHost));
            for (int src = 0; src < 4; ++src) {
                if (std::memcmp(got.data() + static_cast<size_t>(src) * sz, h_in[src].data(), sz) != 0) {
                    std::fprintf(stderr, "ALLGATHER_BYTES byte diff sz=%zu r=%d src=%d\n", sz, r, src);
                    return 1;
                }
            }
        }
    }
    std::printf("  [PASS] ALLGATHER_BYTES_1HOP (Pass 11C HBM-state, 256 KiB, 300007 B, 1 MiB skip_self, 4 MiB): 0 BYTE DIFFS!\n");

    // 5. PREFILL_RS_F32_TO_BF16 with 2-stage pipelining (`seq_lag=1`) + Pass 11C HBM-state!
    {
        constexpr size_t kQElems = 32u * 5120u;     // 163,840 floats/quarter
        constexpr size_t kChunkQ = 16u * 5120u;     // 2 chunks (exercises seq_lag=1!)
        constexpr size_t kTotalF32 = 4u * kQElems;
        std::array<std::vector<float>, 4> h_in;
        std::array<float*, 4> d_rs_in{};
        std::array<__nv_bfloat16*, 4> d_rs_out{};
        for (int r = 0; r < 4; ++r) {
            h_in[r].resize(kTotalF32);
            for (size_t i = 0; i < kTotalF32; ++i) h_in[r][i] = deterministic_f32(55000ull, r, i);
            CUDA_CHECK(cudaMalloc(&d_rs_in[r], kTotalF32 * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_rs_out[r], kQElems * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMemcpy(d_rs_in[r], h_in[r].data(), kTotalF32 * sizeof(float), cudaMemcpyHostToDevice));
        }
        // Prolog: stage+signal chunk 0 and chunk 1 (2 slots in flight!)
        for (size_t ci = 0; ci < 2u; ++ci) {
            const size_t off = ci * kChunkQ;
            for (int r = 0; r < 4; ++r) {
                GpuRingDevState* d_ds = allocs[r].dev_state();
                const unsigned int sb = calc_blocks((3u * kChunkQ + 3u) >> 2, 16u);
                ds41_ring_wait_send_credit_1thread_kernel<<<1, 1, 0, streams[r]>>>(
                    allocs[r].control_dev(), d_ds);
                ds41_ring_stage_prefill_rs_f32_kernel<<<sb, 256, 0, streams[r]>>>(
                    allocs[r].control_dev(), d_rs_in[r], static_cast<uint64_t>(kQElems),
                    static_cast<uint64_t>(off), static_cast<uint64_t>(kChunkQ), d_ds);
                ds41_ring_signal_ready_kernel<<<1, 1, 0, streams[r]>>>(
                    allocs[r].control_dev(), GpuDirectRingOp::PREFILL_RS_F32_TO_BF16,
                    static_cast<uint64_t>(kChunkQ), static_cast<uint32_t>(sizeof(float)),
                    kFlags | kRingFlagOutputBf16, d_ds);
            }
            sync_all(ci == 0 ? "prefill_rs_stage0" : "prefill_rs_stage1");
        }
        // Wait+reduce chunk 0 with `seq_lag=1`, then chunk 1 with `seq_lag=0`!
        for (size_t ci = 0; ci < 2u; ++ci) {
            const size_t off = ci * kChunkQ;
            const uint64_t lag = (ci == 0u) ? 1ull : 0ull;
            for (int r = 0; r < 4; ++r) {
                GpuRingDevState* d_ds = allocs[r].dev_state();
                const unsigned int rb = calc_blocks((kChunkQ + 3u) >> 2, 16u);
                ds41_ring_wait_ready_1thread_kernel<<<1, 1, 0, streams[r]>>>(
                    allocs[r].control_dev(), static_cast<uint64_t>(kChunkQ), 40000000u, lag, d_ds);
                ds41_ring_reduce_rs_f32_to_bf16_kernel<<<rb, 256, 0, streams[r]>>>(
                    allocs[r].control_dev(), d_rs_in[r], d_rs_out[r],
                    static_cast<uint64_t>(kQElems), static_cast<uint64_t>(off),
                    static_cast<uint64_t>(kChunkQ), lag, d_ds);
            }
            sync_all(ci == 0 ? "prefill_rs_wait0_lag1" : "prefill_rs_wait1_lag0");
        }
        for (int r = 0; r < 4; ++r) {
            std::vector<uint16_t> got(kQElems);
            CUDA_CHECK(cudaMemcpy(got.data(), d_rs_out[r], kQElems * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < kQElems; ++i) {
                const size_t gi = static_cast<size_t>(r) * kQElems + i;
                const uint16_t ref = float_to_bf16_rn(
                    ref_sum4_f32(h_in[0][gi], h_in[1][gi], h_in[2][gi], h_in[3][gi]));
                if (got[i] != ref) {
                    std::fprintf(stderr, "PREFILL_RS_F32_TO_BF16 bit diff r=%d i=%zu\n", r, i);
                    return 1;
                }
            }
            CUDA_CHECK(cudaFree(d_rs_in[r]));
            CUDA_CHECK(cudaFree(d_rs_out[r]));
        }
        std::printf("  [PASS] PREFILL_RS_F32_TO_BF16 (Pass 11C HBM-state + 2-stage seq_lag=1): 0 BIT DIFFS!\n");
    }

    // 6. Pure-GPU Local No-Net Overhead Timing & CUDA-Graph Replay Proof (Pass 11C vs Pre-11C!)
    //    Uses a dedicated pre-armed single-rank slab (peer_rx_flag = send_done_seq = local_aux = 1e9)
    //    so GPU waits hit on the very first load -> measures 100% pure GB10 GPU ring kernel overhead!
    {
        GpuDirectRingAllocator bench_alloc;
        GpuDirectRingSlabConfig bcfg{};
        bcfg.rank = 0;
        bcfg.world_size = 4;
        bcfg.slot_tx_bytes = 2u * 1024u * 1024u;
        bcfg.slot_rx_bytes = 2u * 1024u * 1024u;
        bcfg.slot_aux_bytes = 1u * 1024u * 1024u;
        if (!bench_alloc.allocate_ring_slab(bcfg) || bench_alloc.dev_state() == nullptr) {
            std::fprintf(stderr, "Failed to allocate local timing slab\n");
            return 1;
        }
        GpuDirectRingControl* h_ctrl = bench_alloc.control_host();
        h_ctrl->direct_mr_enabled = 1u;
        h_ctrl->rsbal_enabled = 1u;
        h_ctrl->rsbal_min_bytes = kGpuDirectRingRsbalMinBytes;
        constexpr uint64_t kPreArmed = 1000000000ull;
        for (uint32_t s = 0u; s < kGpuDirectRingSlots; ++s) {
            h_ctrl->slots[s].send_done_seq = kPreArmed;
            h_ctrl->slots[s].local_aux_ready_seq = kPreArmed;
            h_ctrl->slots[s].cpu_done_seq = kPreArmed;
            for (uint32_t k = 0u; k < kGpuDirectRingPeers; ++k) {
                h_ctrl->slots[s].peer_rx_flag[k][0].seq = kPreArmed;
                h_ctrl->slots[s].peer_rx_flag[k][1].seq = kPreArmed;
            }
        }
        ring_host_to_gpu_dma_fence();

        GpuDirectRingControl* b_ctrl = bench_alloc.control_dev();
        GpuRingDevState* b_ds = bench_alloc.dev_state();
        cudaStream_t bstream = streams[0];
        cudaEvent_t ev0{}, ev1{};
        CUDA_CHECK(cudaEventCreate(&ev0));
        CUDA_CHECK(cudaEventCreate(&ev1));
        constexpr int kWarm = 50;
        constexpr int kRun  = 500;

        auto time_fn = [&](auto&& fn) -> double {
            for (int i = 0; i < kWarm; ++i) fn();
            CUDA_CHECK(cudaStreamSynchronize(bstream));
            CUDA_CHECK(cudaEventRecord(ev0, bstream));
            for (int i = 0; i < kRun; ++i) fn();
            CUDA_CHECK(cudaEventRecord(ev1, bstream));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
            return (static_cast<double>(ms) * 1000.0) / static_cast<double>(kRun);
        };

        // Measure pre-11C (d_ds = nullptr, 48-block multi-CTA reads from HOST_NUMA ctrl) vs Pass 11C!
        auto pre11c_ar = [&](size_t n) {
            const unsigned int sb = calc_blocks((n + 3u) >> 2, 48u);
            ds41_ring_stage_tx_f32_kernel<<<sb, 256, 0, bstream>>>(b_ctrl, d_f32_in[0], static_cast<uint64_t>(n));
            ds41_ring_signal_ready_kernel<<<1, 1, 0, bstream>>>(
                b_ctrl, GpuDirectRingOp::ALLREDUCE_F32_1HOP, static_cast<uint64_t>(n), sizeof(float), kFlags);
            ds41_ring_wait_peer_flags_1thread_kernel<<<1, 1, 0, bstream>>>(b_ctrl, static_cast<uint64_t>(n) * sizeof(float));
            const unsigned int rb = calc_blocks((n + 3u) >> 2, 48u);
            ds41_ring_reduce4_f32_vec_kernel<<<rb, 256, 0, bstream>>>(b_ctrl, d_f32_out[0], nullptr, static_cast<uint64_t>(n));
        };
        const double pre_m6_us = time_fn([&]() { pre11c_ar(6u * 5120u); });
        (void)bench_alloc.sync_dev_state();

        const double p11c_m1_us = time_fn([&]() {
            launch_allreduce_f32_new1t(b_ctrl, b_ds, d_f32_in[0], d_f32_out[0], 1u * 5120u, kFlags, bstream);
        });
        const double p11c_m6_us = time_fn([&]() {
            launch_allreduce_f32_new1t(b_ctrl, b_ds, d_f32_in[0], d_f32_out[0], 6u * 5120u, kFlags, bstream);
        });
        const double p11c_m64_rsag_us = time_fn([&]() {
            launch_rsag_bf16_new1t(b_ctrl, b_ds, d_f32_in[0], d_f32_out[0], 64u * 5120u, kFlags, bstream);
        });
        const double p11c_ag_bf16_m6_us = time_fn([&]() {
            launch_allgather_bf16_new1t(b_ctrl, b_ds, d_bf16_in[0], d_bf16_out[0], 6u * 448u, kFlags, bstream);
        });

        // CUDA Graph capture + 100x replay test with Pass 11C HBM-state (M=6 1-CTA + M=64 RSAG)
        const uint64_t seq_before_graph = h_ctrl->gpu_seq_counter;
        cudaGraph_t graph{};
        cudaGraphExec_t graph_exec{};
        CUDA_CHECK(cudaStreamBeginCapture(bstream, cudaStreamCaptureModeGlobal));
        launch_allreduce_f32_new1t(b_ctrl, b_ds, d_f32_in[0], d_f32_out[0], 6u * 5120u, kFlags, bstream);
        launch_rsag_bf16_new1t(b_ctrl, b_ds, d_f32_in[0], d_f32_out[0], 64u * 5120u, kFlags, bstream);
        CUDA_CHECK(cudaStreamEndCapture(bstream, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));
        CUDA_CHECK(cudaEventRecord(ev0, bstream));
        for (int g = 0; g < 100; ++g) {
            CUDA_CHECK(cudaGraphLaunch(graph_exec, bstream));
        }
        CUDA_CHECK(cudaEventRecord(ev1, bstream));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float graph_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&graph_ms, ev0, ev1));
        const uint64_t seq_after_graph = h_ctrl->gpu_seq_counter;
        GpuRingDevState h_ds_check{};
        CUDA_CHECK(cudaMemcpy(&h_ds_check, b_ds, sizeof(GpuRingDevState), cudaMemcpyDeviceToHost));
        if (seq_after_graph != seq_before_graph + 200ull ||
            h_ds_check.gpu_seq_counter != seq_after_graph ||
            h_ds_check.fault_cached != 0u || h_ctrl->fault != 0u) {
            std::fprintf(stderr, "CUDA Graph replay seq mismatch: ctrl=%llu ds=%llu expected=%llu fault=%u/%u\n",
                         static_cast<unsigned long long>(seq_after_graph),
                         static_cast<unsigned long long>(h_ds_check.gpu_seq_counter),
                         static_cast<unsigned long long>(seq_before_graph + 200ull),
                         h_ctrl->fault, h_ds_check.fault_cached);
            return 1;
        }
        CUDA_CHECK(cudaGraphExecDestroy(graph_exec));
        CUDA_CHECK(cudaGraphDestroy(graph));
        CUDA_CHECK(cudaEventDestroy(ev0));
        CUDA_CHECK(cudaEventDestroy(ev1));
        bench_alloc.release();

        std::printf("  [PASS] Pass 11C Pure-GPU Local No-Net Overhead (500 iters, CUDA Events):\n");
        std::printf("         Pre-11C M=6  ALLREDUCE_F32_1HOP (HOST_NUMA ctrl): %6.2f us\n", pre_m6_us);
        std::printf("         Pass11C M=1  ALLREDUCE_F32_1HOP (2-kern 1-CTA):   %6.2f us\n", p11c_m1_us);
        std::printf("         Pass11C M=6  ALLREDUCE_F32_1HOP (1-CTA+1W+vec):     %6.2f us (%.2fx faster vs Pre-11C!)\n",
                    p11c_m6_us, pre_m6_us / std::max(p11c_m6_us, 1e-6));
        std::printf("         Pass11C M=64 RS_F32_AG_BF16_2ROUND (HBM-state):   %6.2f us\n", p11c_m64_rsag_us);
        std::printf("         Pass11C M=6  ALLGATHER_BF16_1HOP (2-kern 1-CTA):  %6.2f us\n", p11c_ag_bf16_m6_us);
        std::printf("         CUDA Graph Replay (100x [M=6 AR + M=64 RSAG]):     %6.2f us/pair (seq synced %llu == %llu)\n",
                    (static_cast<double>(graph_ms) * 1000.0) / 100.0,
                    static_cast<unsigned long long>(seq_after_graph),
                    static_cast<unsigned long long>(h_ds_check.gpu_seq_counter));
    }

    for (int r = 0; r < 4; ++r) {
        (void)proxies[r].wait_direct_sends_drained();
        proxies[r].stop();
        CUDA_CHECK(cudaFree(d_f32_in[r]));
        CUDA_CHECK(cudaFree(d_f32_out[r]));
        CUDA_CHECK(cudaFree(d_bf16_in[r]));
        CUDA_CHECK(cudaFree(d_bf16_out[r]));
        CUDA_CHECK(cudaFree(d_bytes_in[r]));
        CUDA_CHECK(cudaFree(d_bytes_out[r]));
        CUDA_CHECK(cudaStreamDestroy(streams[r]));
        allocs[r].release();
    }
    std::printf("ALL PASS 9B SINGLE-GPU DIRECT-MR SELF-TESTS PASSED (0 BIT DIFFS)!\n");
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    setvbuf(stderr, nullptr, _IONBF, 0);

    BenchConfig cfg{};
    if (!parse_args(argc, argv, cfg)) return 1;

    if (cfg.self_test) {
        return run_single_gpu_self_test(cfg.iters > 0 ? std::min(cfg.iters, 50) : 20);
    }

    if (cfg.rank < 0 || cfg.rank >= 4 || !cfg.has_peers) {
        std::fprintf(stderr, "Usage: %s --rank R --peers ip0:p0,ip1:p1,ip2:p2,ip3:p3 --verbs dev0:gid,dev1:gid [--iters 500]\n"
                             "   or: %s --self-test\n", argv[0], argv[0]);
        return 1;
    }

    CUDA_CHECK(cudaSetDevice(0));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));

    // 1. Control TCP mesh (rank 0 coordinator)
    TcpCtrlMesh ctrl_mesh;
    if (!ctrl_mesh.init(cfg.rank, cfg.peers)) {
        std::fprintf(stderr, "[rank=%d] TCP control mesh init failed\n", cfg.rank);
        return 1;
    }

    // 2. Allocate coherent GPU Direct-MR slab (4 MiB TX/RX per slot for prefill AllGather!)
    constexpr size_t kSlotBytes = 4u * 1024u * 1024u;
    GpuDirectRingAllocator ring_alloc;
    GpuDirectRingSlabConfig scfg{};
    scfg.rank = cfg.rank;
    scfg.world_size = 4;
    scfg.slot_tx_bytes = kSlotBytes;
    scfg.slot_rx_bytes = kSlotBytes;
    scfg.slot_aux_bytes = 1u * 1024u * 1024u;
    if (!ring_alloc.allocate_ring_slab(scfg)) {
        std::fprintf(stderr, "[rank=%d] allocate_ring_slab failed\n", cfg.rank);
        return 1;
    }

    // 3. Connect all 6 pairwise DualRailRoceLinks in deterministic pair order
    std::array<std::unique_ptr<DualRailRoceLink>, 4> links;
    const int base_rdma_port = cfg.peers[0].port + 10;
    for (int lo = 0; lo < 4; ++lo) {
        for (int hi = lo + 1; hi < 4; ++hi) {
            if (cfg.rank == lo || cfg.rank == hi) {
                const int peer = (cfg.rank == lo) ? hi : lo;
                DualRailConfig dcfg{};
                dcfg.rail0_dev = cfg.rail0_dev;
                dcfg.rail1_dev = cfg.rail1_dev;
                dcfg.gid_idx   = cfg.gid_idx;
                dcfg.peer_ip   = cfg.peers[static_cast<size_t>(peer)].ip;
                dcfg.tcp_port  = base_rdma_port + lo * 4 + hi;
                dcfg.is_server = (cfg.rank == lo);
                dcfg.buf_bytes = 64u * 1024u; // Fallback wire MR (Direct-MR uses ring_alloc slab!)
                links[static_cast<size_t>(peer)] = std::make_unique<DualRailRoceLink>();
                bool linked = false;
                const int max_attempts = dcfg.is_server ? 1 : 40;
                for (int att = 0; att < max_attempts; ++att) {
                    if (links[static_cast<size_t>(peer)]->connect(dcfg)) {
                        linked = true;
                        break;
                    }
                    if (!dcfg.is_server) {
                        std::this_thread::sleep_for(std::chrono::milliseconds(100));
                    }
                }
                if (!linked) {
                    std::fprintf(stderr, "[rank=%d] DualRailRoceLink connect to peer=%d failed\n", cfg.rank, peer);
                    return 1;
                }
            }
        }
    }
    if (!ctrl_mesh.barrier(0xB9000001u)) {
        std::fprintf(stderr, "[rank=%d] Post-RDMA connect barrier failed\n", cfg.rank);
        return 1;
    }

    // 4. Register coherent slab MRs & exchange DirectSlabMrInfo across all 4 ranks
    std::array<DirectSlabMrInfo, 4> local_mr{};
    std::array<DirectSlabMrInfo, 4> remote_mr{};
    for (int p = 0; p < 4; ++p) {
        if (p == cfg.rank) continue;
        if (!links[static_cast<size_t>(p)]->register_direct_slab(
                ring_alloc.slab_host_ptr(), ring_alloc.slab_bytes(),
                ring_alloc.layout_checksum(), &local_mr[static_cast<size_t>(p)])) {
            std::fprintf(stderr, "[rank=%d] register_direct_slab failed peer=%d\n", cfg.rank, p);
            return 1;
        }
    }
    if (!ctrl_mesh.exchange_slabs(local_mr, remote_mr)) {
        std::fprintf(stderr, "[rank=%d] exchange_slabs failed\n", cfg.rank);
        return 1;
    }
    for (int p = 0; p < 4; ++p) {
        if (p == cfg.rank) continue;
        if (!links[static_cast<size_t>(p)]->bind_remote_direct_slab(remote_mr[static_cast<size_t>(p)])) {
            std::fprintf(stderr, "[rank=%d] bind_remote_direct_slab failed peer=%d\n", cfg.rank, p);
            return 1;
        }
    }

    // 5. Initialize RdmaDirect4Mesh & start pinned Cortex-X925 GpuDirectRingProxy
    RdmaDirect4Mesh mesh;
    if (!mesh.init(cfg.rank,
                   links[static_cast<size_t>(ring_peer_rank(cfg.rank, 0))].get(),
                   links[static_cast<size_t>(ring_peer_rank(cfg.rank, 1))].get(),
                   links[static_cast<size_t>(ring_peer_rank(cfg.rank, 2))].get()) ||
        !mesh.supports_direct_mr()) {
        std::fprintf(stderr, "[rank=%d] RdmaDirect4Mesh Direct-MR init failed\n", cfg.rank);
        return 1;
    }

    GpuDirectRingProxy proxy;
    GpuDirectRingProxyConfig pcfg{};
    pcfg.rank = cfg.rank;
    pcfg.world_size = 4;
    pcfg.pin_cpu = cfg.pin_cpu;
    pcfg.enable_direct_mr = true;
    pcfg.rsbal_enabled = true;
    pcfg.rsbal_min_bytes = GpuDirectRingProxy::parse_rsbal_min_bytes_env();
    pcfg.pairwise_min_bytes = GpuDirectRingProxy::parse_pairwise_min_bytes_env();
    if (!proxy.start(ring_alloc.control_host(), &mesh, pcfg) || !proxy.direct_mr_active()) {
        std::fprintf(stderr, "[rank=%d] GpuDirectRingProxy start failed\n", cfg.rank);
        return 1;
    }

    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    constexpr size_t kMaxF32 = 64u * 5120u;
    float* d_f32_in = nullptr;
    float* d_f32_out = nullptr;
    __nv_bfloat16* d_bf16_in = nullptr;
    __nv_bfloat16* d_bf16_out = nullptr;
    uint8_t* d_bytes_in = nullptr;
    uint8_t* d_bytes_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_f32_in,  kMaxF32 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_f32_out, kMaxF32 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_bf16_in,  64u * 448u * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_bf16_out, 4u * 64u * 448u * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_bytes_in,  kSlotBytes));
    CUDA_CHECK(cudaMalloc(&d_bytes_out, 4u * kSlotBytes));

    GpuDirectRingControl* d_ctrl = ring_alloc.control_dev();
    GpuRingDevState* d_ds        = ring_alloc.dev_state();
    const uint32_t kFlags = kRingFlagDefault;
    uint32_t btag = 0xB9000100u;

    auto check_no_fault = [&](const char* label) {
        CUDA_CHECK(cudaStreamSynchronize(stream));
        const uint32_t flt = ring_host_load_acquire_u32(&ring_alloc.control_host()->fault);
        if (flt != 0u) {
            std::fprintf(stderr, "[rank=%d] Ring fault %u during %s\n", cfg.rank, flt, label);
            std::exit(1);
        }
    };

    if (cfg.rank == 0) {
        std::printf("\n=====================================================================================\n");
        std::printf(" Pass 9B Live 4-Rank GB10 GPU Direct-MR Ring Microbenchmark\n");
        std::printf(" GPU: %s (SM %d.%d) | Slab: %s | Rails: %s,%s (gid=%d)\n",
                    prop.name, prop.major, prop.minor,
                    GpuDirectRingAllocator::backend_name(ring_alloc.backend()),
                    cfg.rail0_dev.c_str(), cfg.rail1_dev.c_str(), cfg.gid_idx);
        std::printf(" Warmup: %d | Timed Iters: %d | Proxy Pin CPU: %d | RSBAL>=%zuB | Pairwise>%zuB\n",
                    cfg.warmup, cfg.iters, cfg.pin_cpu, pcfg.rsbal_min_bytes, pcfg.pairwise_min_bytes);
        std::printf("=====================================================================================\n\n");
    }

    // ------------------------------------------------------------------------
    // 1. ALLREDUCE_F32_1HOP (M=1, 4, 6, 8): OLD 48-SM Polling vs NEW 1-Thread + float4 Vec
    // ------------------------------------------------------------------------
    if (cfg.rank == 0) {
        std::printf("[1] ALLREDUCE_F32_1HOP: OLD 48-Block Polling vs NEW 1-Thread Wait + float4 Vec\n");
    }
    for (size_t M : {size_t(1u), size_t(4u), size_t(6u), size_t(8u)}) {
        const size_t n = M * 5120u;
        const uint64_t seed = 51000ull + M;
        std::vector<float> h_in(n);
        for (size_t i = 0; i < n; ++i) h_in[i] = deterministic_f32(seed, cfg.rank, i);
        CUDA_CHECK(cudaMemcpy(d_f32_in, h_in.data(), n * sizeof(float), cudaMemcpyHostToDevice));

        // 1a. Verify & measure OLD 48-block polling
        ctrl_mesh.barrier(btag++);
        for (int i = 0; i < cfg.warmup; ++i) {
            launch_allreduce_f32_old48(d_ctrl, d_f32_in, d_f32_out, n, kFlags, stream);
        }
        check_no_fault("ar_f32_old_warmup");
        ctrl_mesh.barrier(btag++);

        const auto t0_old = std::chrono::steady_clock::now();
        for (int i = 0; i < cfg.iters; ++i) {
            launch_allreduce_f32_old48(d_ctrl, d_f32_in, d_f32_out, n, kFlags, stream);
        }
        check_no_fault("ar_f32_old_timed");
        const auto t1_old = std::chrono::steady_clock::now();
        const double old_us = std::chrono::duration<double, std::micro>(t1_old - t0_old).count() / cfg.iters;

        // Verify 0-ULP on OLD
        std::vector<float> h_got(n);
        CUDA_CHECK(cudaMemcpy(h_got.data(), d_f32_out, n * sizeof(float), cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < n; ++i) {
            const float ref = ref_sum4_f32(
                deterministic_f32(seed, 0, i), deterministic_f32(seed, 1, i),
                deterministic_f32(seed, 2, i), deterministic_f32(seed, 3, i));
            if (f32_bits(h_got[i]) != f32_bits(ref)) {
                std::fprintf(stderr, "[rank=%d] OLD ALLREDUCE_F32 M=%zu bit diff at %zu\n", cfg.rank, M, i);
                return 1;
            }
        }

        // 1b. Verify & measure Pass 11C HBM-state / 1-CTA path
        if (!ring_alloc.sync_dev_state()) {
            std::fprintf(stderr, "[rank=%d] sync_dev_state failed after old48\n", cfg.rank);
            return 1;
        }
        CUDA_CHECK(cudaMemset(d_f32_out, 0, n * sizeof(float)));
        ctrl_mesh.barrier(btag++);
        for (int i = 0; i < cfg.warmup; ++i) {
            launch_allreduce_f32_new1t(d_ctrl, d_ds, d_f32_in, d_f32_out, n, kFlags, stream);
        }
        check_no_fault("ar_f32_new_warmup");
        ctrl_mesh.barrier(btag++);

        const auto t0_new = std::chrono::steady_clock::now();
        for (int i = 0; i < cfg.iters; ++i) {
            launch_allreduce_f32_new1t(d_ctrl, d_ds, d_f32_in, d_f32_out, n, kFlags, stream);
        }
        check_no_fault("ar_f32_new_timed");
        const auto t1_new = std::chrono::steady_clock::now();
        const double new_us = std::chrono::duration<double, std::micro>(t1_new - t0_new).count() / cfg.iters;

        // Verify 0-ULP on NEW
        CUDA_CHECK(cudaMemcpy(h_got.data(), d_f32_out, n * sizeof(float), cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < n; ++i) {
            const float ref = ref_sum4_f32(
                deterministic_f32(seed, 0, i), deterministic_f32(seed, 1, i),
                deterministic_f32(seed, 2, i), deterministic_f32(seed, 3, i));
            if (f32_bits(h_got[i]) != f32_bits(ref)) {
                std::fprintf(stderr, "[rank=%d] NEW 1T ALLREDUCE_F32 M=%zu bit diff at %zu\n", cfg.rank, M, i);
                return 1;
            }
        }

        if (cfg.rank == 0) {
            const double saved_ms_80 = (old_us - new_us) * 80.0 / 1000.0;
            std::printf("  M=%2zu (%3zu KiB F32) | OLD 48-SM: %6.2f us | NEW 1T+vec: %6.2f us | "
                        "speedup: %4.2fx | x80 calls: %5.2f -> %5.2f ms (save %+5.2f ms) | 0-ULP OK\n",
                        M, (n * sizeof(float)) / 1024u, old_us, new_us,
                        old_us / std::max(new_us, 1e-6),
                        old_us * 80.0 / 1000.0, new_us * 80.0 / 1000.0, saved_ms_80);
        }
    }

    // ------------------------------------------------------------------------
    // 2. RS_F32_AG_BF16_2ROUND (M=4, 6, 8, 16, 32, 64): 1-Thread Wait + uint4 Vec Unpack
    // ------------------------------------------------------------------------
    if (cfg.rank == 0) {
        std::printf("\n[2] RS_F32_AG_BF16_2ROUND (1-Thread Wait + uint4 Vec Unpack)\n");
    }
    for (size_t M : {size_t(4u), size_t(6u), size_t(8u), size_t(16u), size_t(32u), size_t(64u)}) {
        const size_t n = M * 5120u;
        const uint64_t seed = 52000ull + M;
        std::vector<float> h_in(n);
        for (size_t i = 0; i < n; ++i) h_in[i] = deterministic_f32(seed, cfg.rank, i);
        CUDA_CHECK(cudaMemcpy(d_f32_in, h_in.data(), n * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_f32_out, 0, n * sizeof(float)));

        ctrl_mesh.barrier(btag++);
        for (int i = 0; i < cfg.warmup; ++i) {
            launch_rsag_bf16_new1t(d_ctrl, d_ds, d_f32_in, d_f32_out, n, kFlags, stream);
        }
        check_no_fault("rsag_warmup");
        ctrl_mesh.barrier(btag++);

        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < cfg.iters; ++i) {
            launch_rsag_bf16_new1t(d_ctrl, d_ds, d_f32_in, d_f32_out, n, kFlags, stream);
        }
        check_no_fault("rsag_timed");
        const auto t1 = std::chrono::steady_clock::now();
        const double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / cfg.iters;

        std::vector<float> h_got(n);
        CUDA_CHECK(cudaMemcpy(h_got.data(), d_f32_out, n * sizeof(float), cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < n; ++i) {
            const float ref = bf16_to_float(float_to_bf16_rn(ref_sum4_f32(
                deterministic_f32(seed, 0, i), deterministic_f32(seed, 1, i),
                deterministic_f32(seed, 2, i), deterministic_f32(seed, 3, i))));
            if (f32_bits(h_got[i]) != f32_bits(ref)) {
                std::fprintf(stderr, "[rank=%d] RS_F32_AG_BF16 M=%zu bit diff at %zu\n", cfg.rank, M, i);
                return 1;
            }
        }

        if (cfg.rank == 0) {
            std::printf("  M=%2zu (%4zu KiB F32 -> 1.125*S wire) | %6.2f us/op | x80 calls = %5.2f ms/step | 0-ULP OK\n",
                        M, (n * sizeof(float)) / 1024u, us, us * 80.0 / 1000.0);
        }
    }

    // ------------------------------------------------------------------------
    // 3. ALLGATHER_BF16_1HOP (M=6, M=64 x 448 BF16 `wq_a+wkv`): 1-Thread Wait + uint4 Vec Unpack
    // ------------------------------------------------------------------------
    if (cfg.rank == 0) {
        std::printf("\n[3] ALLGATHER_BF16_1HOP (wq_a+wkv = 448 BF16/tok, 1-Thread Wait + uint4 Vec Unpack)\n");
    }
    for (size_t M : {size_t(6u), size_t(64u)}) {
        const size_t n = M * 448u;
        const uint64_t seed = 53000ull + M;
        std::vector<uint16_t> h_in(n);
        for (size_t i = 0; i < n; ++i) h_in[i] = deterministic_bf16_bits(seed, cfg.rank, i);
        CUDA_CHECK(cudaMemcpy(d_bf16_in, h_in.data(), n * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_bf16_out, 0, 4u * n * sizeof(uint16_t)));

        ctrl_mesh.barrier(btag++);
        for (int i = 0; i < cfg.warmup; ++i) {
            launch_allgather_bf16_new1t(d_ctrl, d_ds, d_bf16_in, d_bf16_out, n, kFlags, stream);
        }
        check_no_fault("ag_bf16_warmup");
        ctrl_mesh.barrier(btag++);

        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < cfg.iters; ++i) {
            launch_allgather_bf16_new1t(d_ctrl, d_ds, d_bf16_in, d_bf16_out, n, kFlags, stream);
        }
        check_no_fault("ag_bf16_timed");
        const auto t1 = std::chrono::steady_clock::now();
        const double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / cfg.iters;

        std::vector<uint16_t> h_got(4u * n);
        CUDA_CHECK(cudaMemcpy(h_got.data(), d_bf16_out, 4u * n * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        for (int src = 0; src < 4; ++src) {
            for (size_t i = 0; i < n; ++i) {
                if (h_got[static_cast<size_t>(src) * n + i] != deterministic_bf16_bits(seed, src, i)) {
                    std::fprintf(stderr, "[rank=%d] ALLGATHER_BF16 M=%zu diff src=%d idx=%zu\n", cfg.rank, M, src, i);
                    return 1;
                }
            }
        }

        if (cfg.rank == 0) {
            std::printf("  M=%2zu (%5zu BF16 = %5.1f KiB/rank) | %6.2f us/op | x40 calls = %5.2f ms/step | 0-BIT-DIFF OK\n",
                        M, n, static_cast<double>(n * sizeof(uint16_t)) / 1024.0, us, us * 40.0 / 1000.0);
        }
    }

    // ------------------------------------------------------------------------
    // 4. ALLGATHER_BYTES_1HOP (256 KiB, 1 MiB, 4 MiB Prefill): 0-Drop 3-Phase Pairwise
    // ------------------------------------------------------------------------
    if (cfg.rank == 0) {
        std::printf("\n[4] ALLGATHER_BYTES_1HOP (Prefill Async 0-Drop Direct-MR Ring)\n");
    }
    for (size_t sz : {size_t(256u * 1024u), size_t(1u * 1024u * 1024u), size_t(4u * 1024u * 1024u)}) {
        const uint64_t seed = 54000ull + sz;
        std::vector<uint8_t> h_in(sz);
        for (size_t i = 0; i < sz; ++i) h_in[i] = deterministic_byte(seed, cfg.rank, i);
        CUDA_CHECK(cudaMemcpy(d_bytes_in, h_in.data(), sz, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_bytes_out, 0, 4u * sz));

        ctrl_mesh.barrier(btag++);
        for (int i = 0; i < cfg.warmup; ++i) {
            launch_allgather_bytes_new1t(d_ctrl, d_ds, d_bytes_in, d_bytes_out, sz, kFlags, stream);
        }
        check_no_fault("ag_bytes_warmup");
        ctrl_mesh.barrier(btag++);

        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < cfg.iters; ++i) {
            launch_allgather_bytes_new1t(d_ctrl, d_ds, d_bytes_in, d_bytes_out, sz, kFlags, stream);
        }
        check_no_fault("ag_bytes_timed");
        const auto t1 = std::chrono::steady_clock::now();
        const double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / cfg.iters;

        std::vector<uint8_t> h_got(4u * sz);
        CUDA_CHECK(cudaMemcpy(h_got.data(), d_bytes_out, 4u * sz, cudaMemcpyDeviceToHost));
        for (int src = 0; src < 4; ++src) {
            for (size_t i = 0; i < sz; ++i) {
                if (h_got[static_cast<size_t>(src) * sz + i] != deterministic_byte(seed, src, i)) {
                    std::fprintf(stderr, "[rank=%d] ALLGATHER_BYTES sz=%zu diff src=%d idx=%zu\n", cfg.rank, sz, src, i);
                    return 1;
                }
            }
        }

        if (cfg.rank == 0) {
            const double tx_bytes = 3.0 * static_cast<double>(sz);
            const double uni_gbs  = tx_bytes / (us * 1e3); // bytes/us = MB/s -> /1000 = GB/s
            const double bidir_gbs = 2.0 * uni_gbs;
            const char* mode = (sz > pcfg.pairwise_min_bytes) ? "3-phase pairwise" : "1-shot staggered";
            std::printf("  %4zu KiB/rank (%s) | %7.2f us/op | %5.2f GB/s uni (%5.2f GB/s bidir) | 0-BYTE-DIFF OK\n",
                        sz / 1024u, mode, us, uni_gbs, bidir_gbs);
        }
    }

    ctrl_mesh.barrier(btag++);
    (void)proxy.wait_direct_sends_drained();
    const GpuDirectRingProxyStats pst = proxy.stats();
    if (cfg.rank == 0) {
        std::printf("\n[Proxy Telemetry] ops=%llu | direct_sends=%llu | cqes_reaped=%llu | faults=%llu | pin_ok=%d (cpu=%d)\n",
                    static_cast<unsigned long long>(pst.ops_completed),
                    static_cast<unsigned long long>(pst.direct_sends_posted),
                    static_cast<unsigned long long>(pst.direct_cqes_reaped),
                    static_cast<unsigned long long>(pst.fault_count),
                    pst.pinned_cpu_ok ? 1 : 0, pst.pinned_cpu_id);
        std::printf("ALL LIVE 4-RANK RING BENCHMARKS VERIFIED (0 BIT DIFFS)!\n");
    }

    proxy.stop();
    for (int p = 0; p < 4; ++p) {
        if (links[static_cast<size_t>(p)]) {
            links[static_cast<size_t>(p)]->deregister_direct_slab();
            links[static_cast<size_t>(p)]->disconnect();
        }
    }
    CUDA_CHECK(cudaFree(d_f32_in));
    CUDA_CHECK(cudaFree(d_f32_out));
    CUDA_CHECK(cudaFree(d_bf16_in));
    CUDA_CHECK(cudaFree(d_bf16_out));
    CUDA_CHECK(cudaFree(d_bytes_in));
    CUDA_CHECK(cudaFree(d_bytes_out));
    CUDA_CHECK(cudaStreamDestroy(stream));
    ring_alloc.release();
    return 0;
}
