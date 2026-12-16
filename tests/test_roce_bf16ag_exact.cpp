#include "ds41_rdma.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

using ds41::comm::QuarterPartition;
using ds41::comm::add4_f32_exact_impl;
using ds41::comm::add_f32_exact_impl;
using ds41::comm::bf16_to_f32_vec_impl;
using ds41::comm::bf16_to_float;
using ds41::comm::dual_rail_split_bytes;
using ds41::comm::f32_to_bf16_rn_vec_impl;
using ds41::comm::float_to_bf16_rn;
using ds41::comm::kSingleRailThresholdBytes;
using ds41::comm::make_quarter_partition;

inline uint32_t f32_bits(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

inline float bits_to_f32(uint32_t u) noexcept {
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

// Independent textbook CUDA `__float2bfloat16_rn` reference (mirrors cuda_bf16.hpp bit-for-bit):
//   - Any NaN -> 0x7FFF (canonical qNaN)
//   - +-inf   -> 0x7F80 / 0xFF80
//   - Finite (normal + subnormal + +-0.0): exact IEEE round-to-nearest-even to top 16 bits
uint16_t cuda_ref_float2bfloat16_rn(float f) noexcept {
    const uint32_t u = f32_bits(f);
    const uint32_t exp = (u >> 23) & 0xFFu;
    const uint32_t mant = u & 0x007FFFFFu;
    if (exp == 0xFFu) {
        if (mant != 0u) {
            return 0x7FFFu; // canonical qNaN
        }
        return static_cast<uint16_t>(u >> 16); // +-inf
    }
    const uint32_t hi = u >> 16;
    const uint32_t rem = u & 0xFFFFu;
    const bool round_up = (rem > 0x8000u) || (rem == 0x8000u && ((hi & 1u) != 0u));
    return static_cast<uint16_t>(hi + (round_up ? 1u : 0u));
}

// ============================================================================
// In-Process 4-Rank RoCE Mesh Simulator (exact wire-byte + chunking fidelity)
// ============================================================================
struct SimRoceStats {
    uint64_t total_tx_bytes_per_rank = 0;
    uint64_t rail0_tx_bytes_per_rank = 0;
    uint64_t rail1_tx_bytes_per_rank = 0;
    uint32_t network_rounds = 0;

    void account_tx(size_t nbytes, bool rsbal_enabled) noexcept {
        total_tx_bytes_per_rank += nbytes;
        size_t r0 = 0u, r1 = 0u;
        const bool force_dual = rsbal_enabled && (nbytes >= 8192u);
        (void)dual_rail_split_bytes(nbytes, kSingleRailThresholdBytes, force_dual, r0, r1);
        rail0_tx_bytes_per_rank += r0;
        rail1_tx_bytes_per_rank += r1;
    }
};

struct SimLink {
    std::vector<uint8_t> tx[4]; // indexed by sender rank (only the 2 endpoints use it)
    std::vector<uint8_t> rx[4];
};

// Exact mirror of ClusterMesh::hypercube_allreduce_f32_impl (W=4, 2-hop canonical ((r0+r1)+(r2+r3)))
SimRoceStats sim_hypercube_allreduce_f32(
    std::array<std::vector<float>, 4>& ranks,
    size_t mr_bytes = 16u * 1024u * 1024u
) {
    const size_t n = ranks[0].size();
    const size_t max_elems = std::max<size_t>(1u, mr_bytes / sizeof(float));
    SimRoceStats st{};
    std::array<std::vector<float>, 4> hop1_in;
    for (int r = 0; r < 4; ++r) hop1_in[r].resize(n);

    for (size_t off = 0; off < n; off += max_elems) {
        const size_t cnt = std::min(max_elems, n - off);
        const size_t nbytes = cnt * sizeof(float);

        // Hop 0: pairs (0,1) and (2,3)
        st.total_tx_bytes_per_rank += nbytes;
        st.network_rounds += 1;
        for (int r = 0; r < 4; ++r) {
            const int peer = r ^ 1;
            const float* a = (r < peer) ? (ranks[r].data() + off) : (ranks[peer].data() + off);
            const float* b = (r < peer) ? (ranks[peer].data() + off) : (ranks[r].data() + off);
            add_f32_exact_impl(a, b, hop1_in[r].data() + off, cnt);
        }

        // Hop 1: pairs (0,2) and (1,3)
        st.total_tx_bytes_per_rank += nbytes;
        st.network_rounds += 1;
        for (int r = 0; r < 4; ++r) {
            const int peer = r ^ 2;
            const float* a = (r < peer) ? (hop1_in[r].data() + off) : (hop1_in[peer].data() + off);
            const float* b = (r < peer) ? (hop1_in[peer].data() + off) : (hop1_in[r].data() + off);
            add_f32_exact_impl(a, b, ranks[r].data() + off, cnt);
        }
    }
    return st;
}

// Exact mirror of ClusterMesh::rabenseifner_allreduce_f32 (FP32-RS + optional BF16-AG)
SimRoceStats sim_rabenseifner_allreduce_f32(
    std::array<std::vector<float>, 4>& ranks,
    bool bf16_ag,
    size_t mr_bytes = 16u * 1024u * 1024u
) {
    const size_t n = ranks[0].size();
    if (n < 16u) {
        return sim_hypercube_allreduce_f32(ranks, mr_bytes);
    }

    const QuarterPartition qp = make_quarter_partition(n);
    SimRoceStats st{};

    auto run_step = [&](int peer_xor, bool do_reduce, bool use_bf16,
                        const std::array<size_t, 4>& send_base,
                        const std::array<size_t, 4>& send_tot,
                        const std::array<size_t, 4>& recv_base,
                        const std::array<size_t, 4>& recv_tot) {
        const size_t elem_bytes = use_bf16 ? sizeof(uint16_t) : sizeof(float);
        const size_t max_step_elems = std::max<size_t>(4u, mr_bytes / elem_bytes);
        const size_t chunk_cap = max_step_elems & ~static_cast<size_t>(3u);

        // Compute symmetric chunk count per peer pair (note pair (0,1) has max_tot = max(H0, H1) = H1)
        std::array<size_t, 4> pair_max{};
        for (int r = 0; r < 4; ++r) {
            pair_max[r] = std::max(send_tot[r], recv_tot[r]);
        }

        // Pairwise exchange buffer per rank
        std::array<std::vector<uint8_t>, 4> wire_tx;
        const size_t max_any = *std::max_element(pair_max.begin(), pair_max.end());
        for (size_t off = 0u; off < max_any; off += chunk_cap) {
            // 1. Pack TX buffers for all 4 ranks
            std::array<size_t, 4> s_cnt{}, r_cnt{}, exch_cnt{};
            for (int r = 0; r < 4; ++r) {
                if (off >= pair_max[r]) continue;
                s_cnt[r] = (off < send_tot[r]) ? std::min(chunk_cap, send_tot[r] - off) : 0u;
                r_cnt[r] = (off < recv_tot[r]) ? std::min(chunk_cap, recv_tot[r] - off) : 0u;
                exch_cnt[r] = std::max(s_cnt[r], r_cnt[r]);
                wire_tx[r].assign(exch_cnt[r] * elem_bytes, 0u);
                if (s_cnt[r] > 0u) {
                    const float* src = ranks[r].data() + send_base[r] + off;
                    if (use_bf16) {
                        f32_to_bf16_rn_vec_impl(src, reinterpret_cast<uint16_t*>(wire_tx[r].data()), s_cnt[r]);
                    } else {
                        std::memcpy(wire_tx[r].data(), src, s_cnt[r] * sizeof(float));
                    }
                }
            }

            // Verify symmetry across every peer pair!
            for (int r = 0; r < 4; ++r) {
                const int peer = r ^ peer_xor;
                if (exch_cnt[r] != exch_cnt[peer]) {
                    std::fprintf(stderr, "FATAL: asymmetric Rabenseifner exchange rank=%d peer=%d (%zu vs %zu)\n",
                                 r, peer, exch_cnt[r], exch_cnt[peer]);
                    std::abort();
                }
            }
            if (exch_cnt[0] > 0u || exch_cnt[1] > 0u || exch_cnt[2] > 0u || exch_cnt[3] > 0u) {
                st.network_rounds += 1;
                // Count rank 0's wire traffic + 50/50 dual-rail balance (RSBAL=1)
                st.account_tx(exch_cnt[0] * elem_bytes, /*rsbal_enabled=*/true);
            }

            // 2. Receive & reduce / unpack into each rank's local buffer
            for (int r = 0; r < 4; ++r) {
                if (r_cnt[r] == 0u) continue;
                const int peer = r ^ peer_xor;
                float* dst = ranks[r].data() + recv_base[r] + off;
                if (do_reduce) {
                    const float* rem = reinterpret_cast<const float*>(wire_tx[peer].data());
                    const float* a = (r < peer) ? dst : rem;
                    const float* b = (r < peer) ? rem : dst;
                    add_f32_exact_impl(a, b, dst, r_cnt[r]);
                } else if (use_bf16) {
                    const auto* rem = reinterpret_cast<const uint16_t*>(wire_tx[peer].data());
                    bf16_to_f32_vec_impl(rem, dst, r_cnt[r]);
                } else {
                    std::memcpy(dst, wire_tx[peer].data(), r_cnt[r] * sizeof(float));
                }
            }
        }
    };

    std::array<size_t, 4> h_send_base{}, h_send_len{}, h_keep_base{}, h_keep_len{};
    std::array<size_t, 4> q_send_base{}, q_send_len{}, q_keep_base{}, q_keep_len{};
    for (int r = 0; r < 4; ++r) {
        const int half_keep = r & 1;
        const int half_send = half_keep ^ 1;
        const int q_keep = half_keep * 2 + ((r >> 1) & 1);
        const int q_send = q_keep ^ 1;
        h_send_base[r] = qp.h_off[half_send];
        h_send_len[r]  = qp.h_len[half_send];
        h_keep_base[r] = qp.h_off[half_keep];
        h_keep_len[r]  = qp.h_len[half_keep];
        q_send_base[r] = qp.q_off[q_send];
        q_send_len[r]  = qp.q_len[q_send];
        q_keep_base[r] = qp.q_off[q_keep];
        q_keep_len[r]  = qp.q_len[q_keep];
    }

    // Steps 0..1: Exact FP32 ReduceScatter
    run_step(1, true,  false,   h_send_base, h_send_len, h_keep_base, h_keep_len);
    run_step(2, true,  false,   q_send_base, q_send_len, q_keep_base, q_keep_len);
    // Steps 2..3: AllGather (BF16 when bf16_ag=true, else FP32)
    run_step(2, false, bf16_ag, q_keep_base, q_keep_len, q_send_base, q_send_len);
    run_step(1, false, bf16_ag, h_keep_base, h_keep_len, h_send_base, h_send_len);
    return st;
}

// Exact mirror of ClusterMesh::direct_2round_allreduce_f32 (2-round FP32-RS + optional BF16-AG)
SimRoceStats sim_direct_2round_allreduce_f32(
    std::array<std::vector<float>, 4>& ranks,
    bool bf16_ag,
    size_t mr_bytes = 16u * 1024u * 1024u
) {
    const size_t n = ranks[0].size();
    if (n < 16u) {
        return sim_hypercube_allreduce_f32(ranks, mr_bytes);
    }

    const QuarterPartition qp = make_quarter_partition(n);
    const size_t max_q_len = qp.q_len[3];
    const size_t max_elems_f32 = std::max<size_t>(4u, mr_bytes / sizeof(float));
    const size_t chunk_cap = max_elems_f32 & ~static_cast<size_t>(3u);
    SimRoceStats st{};

    for (size_t q_off_c = 0u; q_off_c < max_q_len; q_off_c += chunk_cap) {
        size_t qc_len[4];
        for (int q = 0; q < 4; ++q) {
            qc_len[q] = (q_off_c < qp.q_len[q]) ? std::min(chunk_cap, qp.q_len[q] - q_off_c) : 0u;
        }

        // Round 1: Direct All-to-All FP32 ReduceScatter over 3 direct peer QPs
        // wire_r1[src_rank][dst_rank] holds the FP32 quarter sent from src_rank to dst_rank
        std::vector<float> wire_r1[4][4];
        for (int r = 0; r < 4; ++r) {
            const int peers[3] = {r ^ 1, r ^ 2, r ^ 3};
            for (int k = 0; k < 3; ++k) {
                const int p = peers[k];
                const size_t exch_cnt = std::max(qc_len[p], qc_len[r]);
                if (exch_cnt == 0u) continue;
                wire_r1[r][p].assign(exch_cnt, 0.0f);
                if (qc_len[p] > 0u) {
                    std::memcpy(wire_r1[r][p].data(),
                                ranks[r].data() + qp.q_off[p] + q_off_c,
                                qc_len[p] * sizeof(float));
                }
                if (r == 0) st.account_tx(exch_cnt * sizeof(float), /*rsbal_enabled=*/true);
            }
        }
        st.network_rounds += 1;

        // Canonical 4-way FP32 sum ((r0 + r1) + (r2 + r3)) on each rank's owned quarter Q_r
        // + pack Round 2 AllGather TX buffers (BF16 or FP32)
        const size_t ag_elem_bytes = bf16_ag ? sizeof(uint16_t) : sizeof(float);
        std::vector<uint8_t> wire_r2[4][4];
        for (int r = 0; r < 4; ++r) {
            if (qc_len[r] > 0u) {
                const float* ptrs[4]{};
                float* own_dst = ranks[r].data() + qp.q_off[r] + q_off_c;
                for (int src = 0; src < 4; ++src) {
                    ptrs[src] = (src == r) ? own_dst : wire_r1[src][r].data();
                }
                add4_f32_exact_impl(ptrs[0], ptrs[1], ptrs[2], ptrs[3], own_dst, qc_len[r]);
            }
            const int peers[3] = {r ^ 1, r ^ 2, r ^ 3};
            for (int k = 0; k < 3; ++k) {
                const int p = peers[k];
                const size_t exch_cnt = std::max(qc_len[p], qc_len[r]);
                if (exch_cnt == 0u) continue;
                wire_r2[r][p].assign(exch_cnt * ag_elem_bytes, 0u);
                if (qc_len[r] > 0u) {
                    const float* own_src = ranks[r].data() + qp.q_off[r] + q_off_c;
                    if (bf16_ag) {
                        f32_to_bf16_rn_vec_impl(
                            own_src, reinterpret_cast<uint16_t*>(wire_r2[r][p].data()), qc_len[r]);
                    } else {
                        std::memcpy(wire_r2[r][p].data(), own_src, qc_len[r] * sizeof(float));
                    }
                }
                if (r == 0) st.account_tx(exch_cnt * ag_elem_bytes, /*rsbal_enabled=*/true);
            }
        }
        st.network_rounds += 1;

        // Unpack all 3 received quarters into each rank's local buffer
        for (int r = 0; r < 4; ++r) {
            const int peers[3] = {r ^ 1, r ^ 2, r ^ 3};
            for (int k = 0; k < 3; ++k) {
                const int p = peers[k];
                if (qc_len[p] == 0u) continue;
                float* dst = ranks[r].data() + qp.q_off[p] + q_off_c;
                if (bf16_ag) {
                    bf16_to_f32_vec_impl(
                        reinterpret_cast<const uint16_t*>(wire_r2[p][r].data()), dst, qc_len[p]);
                } else {
                    std::memcpy(dst, wire_r2[p][r].data(), qc_len[p] * sizeof(float));
                }
            }
        }
    }
    return st;
}

// ============================================================================
// Test 1: Bit-exact float_to_bf16_rn & NEON vector primitives on ALL edge cases
// ============================================================================
void test_float_to_bf16_rn_and_simd() {
    std::vector<uint32_t> edge_u32;
    // 1. All special values, signs, subnormals, overflow boundaries, NaN payloads
    const uint32_t specials[] = {
        0x00000000u, 0x80000000u, // +0.0, -0.0
        0x00000001u, 0x80000001u, // min f32 subnormal
        0x00007FFFu, 0x00008000u, 0x00008001u, // subnormal tie-to-even (0 vs 1)
        0x80007FFFu, 0x80008000u, 0x80008001u,
        0x00017FFFu, 0x00018000u, 0x00018001u, // subnormal tie-to-even (1 vs 2)
        0x80017FFFu, 0x80018000u, 0x80018001u,
        0x007E8000u, 0x007F7FFFu, 0x007F8000u, 0x007FFFFFu, // max subnormal -> min normal
        0x807E8000u, 0x807F7FFFu, 0x807F8000u, 0x807FFFFFu,
        0x00800000u, 0x00808000u, 0x00808001u, 0x00818000u, // min normal
        0x3F800000u, 0x3F807FFFu, 0x3F808000u, 0x3F808001u, // 1.0 even tie
        0x3F817FFFu, 0x3F818000u, 0x3F818001u,              // 1.0+1ulp odd tie
        0xBF800000u, 0xBF807FFFu, 0xBF808000u, 0xBF808001u,
        0xBF817FFFu, 0xBF818000u, 0xBF818001u,
        0x7F7E8000u, 0x7F7F0000u, 0x7F7F7FFFu, 0x7F7F8000u, 0x7F7FFFFFu, // overflow to +inf
        0xFF7E8000u, 0xFF7F0000u, 0xFF7F7FFFu, 0xFF7F8000u, 0xFF7FFFFFu, // overflow to -inf
        0x7F800000u, 0xFF800000u, // +inf, -inf
        0x7F800001u, 0x7FBFFFFFu, 0x7FC00000u, 0x7FC01234u, 0x7FFF8000u, 0x7FFFFFFFu, // +sNaN/+qNaN
        0xFF800001u, 0xFFBFFFFFu, 0xFFC00000u, 0xFFC01234u, 0xFFFF8000u, 0xFFFFFFFFu, // -sNaN/-qNaN
    };
    for (uint32_t u : specials) edge_u32.push_back(u);

    // 2. Every BF16 exponent (0..255) x sign x {even/odd lsb} x {0x0000, 0x7FFF, 0x8000, 0x8001, 0xFFFF}
    const uint32_t lo_pats[] = {0x0000u, 0x0001u, 0x7FFFu, 0x8000u, 0x8001u, 0xFFFFu};
    for (uint32_t sign = 0; sign < 2; ++sign) {
        for (uint32_t exp = 0; exp < 256; ++exp) {
            for (uint32_t mant_hi : {0x00u, 0x01u, 0x3Eu, 0x3Fu, 0x40u, 0x7Eu, 0x7Fu}) {
                for (uint32_t lo : lo_pats) {
                    const uint32_t u = (sign << 31) | (exp << 23) | (mant_hi << 16) | lo;
                    edge_u32.push_back(u);
                }
            }
        }
    }

    // 3. Random 32-bit patterns (100k)
    std::mt19937 rng(0xD5415B01u);
    for (int i = 0; i < 100000; ++i) {
        edge_u32.push_back(rng());
    }

    std::vector<float> src(edge_u32.size());
    std::vector<uint16_t> scalar_out(edge_u32.size());
    std::vector<uint16_t> vec_out(edge_u32.size());
    std::vector<float> expand_out(edge_u32.size());

    for (size_t i = 0; i < edge_u32.size(); ++i) {
        src[i] = bits_to_f32(edge_u32[i]);
        const uint16_t got = float_to_bf16_rn(src[i]);
        const uint16_t ref = cuda_ref_float2bfloat16_rn(src[i]);
        if (got != ref) {
            std::fprintf(stderr, "FAIL float_to_bf16_rn u=0x%08X got=0x%04X ref=0x%04X\n",
                         edge_u32[i], got, ref);
            std::exit(1);
        }
        // Idempotence check: bf16 -> f32 -> bf16 must be bit-identical for EVERY input!
        const uint16_t rt = float_to_bf16_rn(bf16_to_float(got));
        if (rt != got) {
            std::fprintf(stderr, "FAIL bf16 idempotence u=0x%08X b=0x%04X rt=0x%04X\n",
                         edge_u32[i], got, rt);
            std::exit(1);
        }
        scalar_out[i] = got;
    }

    // Verify NEON/vectorized f32_to_bf16_rn_vec_impl & bf16_to_f32_vec_impl across all tail alignments!
    for (size_t trim = 0; trim < 17; ++trim) {
        const size_t n = edge_u32.size() - trim;
        std::fill(vec_out.begin(), vec_out.end(), static_cast<uint16_t>(0xBEEFu));
        f32_to_bf16_rn_vec_impl(src.data(), vec_out.data(), n);
        for (size_t i = 0; i < n; ++i) {
            if (vec_out[i] != scalar_out[i]) {
                std::fprintf(stderr, "FAIL f32_to_bf16_rn_vec_impl trim=%zu idx=%zu u=0x%08X got=0x%04X ref=0x%04X\n",
                             trim, i, edge_u32[i], vec_out[i], scalar_out[i]);
                std::exit(1);
            }
        }
        bf16_to_f32_vec_impl(vec_out.data(), expand_out.data(), n);
        for (size_t i = 0; i < n; ++i) {
            if (f32_bits(expand_out[i]) != (static_cast<uint32_t>(scalar_out[i]) << 16)) {
                std::fprintf(stderr, "FAIL bf16_to_f32_vec_impl trim=%zu idx=%zu\n", trim, i);
                std::exit(1);
            }
        }
    }

    // Verify ALL 65,536 BF16 values round-trip cleanly through bf16_to_float -> float_to_bf16_rn!
    for (uint32_t b = 0; b < 65536u; ++b) {
        const uint16_t b16 = static_cast<uint16_t>(b);
        const uint16_t rt = float_to_bf16_rn(bf16_to_float(b16));
        const bool is_nan = ((b16 & 0x7FFFu) > 0x7F80u);
        const uint16_t expected = is_nan ? 0x7FFFu : b16;
        if (rt != expected) {
            std::fprintf(stderr, "FAIL exhaustive bf16 roundtrip b=0x%04X rt=0x%04X exp=0x%04X\n",
                         b16, rt, expected);
            std::exit(1);
        }
    }

    // Verify NEON add_f32_exact_impl & add4_f32_exact_impl bit-for-bit against scalar
    const size_t n_add = 1039; // odd length covering 16, 8, 4, and scalar tails
    std::vector<float> a(n_add), b(n_add), c(n_add), d(n_add), out2(n_add), out4(n_add);
    std::uniform_real_distribution<float> dist(-100.0f, 100.0f);
    for (size_t i = 0; i < n_add; ++i) {
        a[i] = dist(rng); b[i] = dist(rng); c[i] = dist(rng); d[i] = dist(rng);
    }
    add_f32_exact_impl(a.data(), b.data(), out2.data(), n_add);
    add4_f32_exact_impl(a.data(), b.data(), c.data(), d.data(), out4.data(), n_add);
    for (size_t i = 0; i < n_add; ++i) {
        const float ref2 = a[i] + b[i];
        const float ref4 = (a[i] + b[i]) + (c[i] + d[i]);
        if (f32_bits(out2[i]) != f32_bits(ref2) || f32_bits(out4[i]) != f32_bits(ref4)) {
            std::fprintf(stderr, "FAIL SIMD add mismatch at i=%zu\n", i);
            std::exit(1);
        }
    }
    std::printf("[PASS] test_float_to_bf16_rn_and_simd (%zu edge/random inputs + all 65536 BF16 codes + NEON exact)\n",
                edge_u32.size());
}

// ============================================================================
// Test 2: Adversarial + Edge-Case 0-ULP Verification across all 4 ranks
// ============================================================================
void verify_case_0ulp(
    const char* label,
    const std::array<std::vector<float>, 4>& init_ranks,
    size_t mr_bytes,
    bool check_wire_ratio
) {
    const size_t n = init_ranks[0].size();
    const size_t S = n * sizeof(float);

    auto ref_hc = init_ranks;
    const SimRoceStats st_hc = sim_hypercube_allreduce_f32(ref_hc, mr_bytes);

    // 1. Rabenseifner FP32-RS + FP32-AG -> MUST have 0 FP32 bit diffs across all 4 ranks!
    auto rab_f32 = init_ranks;
    const SimRoceStats st_rab_f32 = sim_rabenseifner_allreduce_f32(rab_f32, false, mr_bytes);

    // 2. Rabenseifner FP32-RS + BF16-AG -> MUST have 0 BF16 bit diffs across all 4 ranks!
    auto rab_bf16 = init_ranks;
    const SimRoceStats st_rab_bf16 = sim_rabenseifner_allreduce_f32(rab_bf16, true, mr_bytes);

    // 3. Direct 2-Round FP32-RS + FP32-AG -> MUST have 0 FP32 bit diffs across all 4 ranks!
    auto d2r_f32 = init_ranks;
    const SimRoceStats st_d2r_f32 = sim_direct_2round_allreduce_f32(d2r_f32, false, mr_bytes);

    // 4. Direct 2-Round FP32-RS + BF16-AG -> MUST have 0 BF16 bit diffs across all 4 ranks!
    auto d2r_bf16 = init_ranks;
    const SimRoceStats st_d2r_bf16 = sim_direct_2round_allreduce_f32(d2r_bf16, true, mr_bytes);

    for (int r = 0; r < 4; ++r) {
        for (size_t i = 0; i < n; ++i) {
            const uint32_t u_ref = f32_bits(ref_hc[0][i]);
            const uint32_t u_hc  = f32_bits(ref_hc[r][i]);
            const uint32_t u_rf  = f32_bits(rab_f32[r][i]);
            const uint32_t u_df  = f32_bits(d2r_f32[r][i]);
            const bool ref_is_nan = ((u_ref & 0x7FFFFFFFu) > 0x7F800000u);

            // Rank invariance & full FP32 0-ULP exactness when BF16-AG is off
            if (!ref_is_nan) {
                if (u_hc != u_ref || u_rf != u_ref || u_df != u_ref) {
                    std::fprintf(stderr,
                        "FAIL [%s] FP32 mismatch rank=%d i=%zu ref=0x%08X hc=0x%08X rab_f32=0x%08X d2r_f32=0x%08X\n",
                        label, r, i, u_ref, u_hc, u_rf, u_df);
                    std::exit(1);
                }
            } else {
                const bool hc_nan = ((u_hc & 0x7FFFFFFFu) > 0x7F800000u);
                const bool rf_nan = ((u_rf & 0x7FFFFFFFu) > 0x7F800000u);
                const bool df_nan = ((u_df & 0x7FFFFFFFu) > 0x7F800000u);
                if (!hc_nan || !rf_nan || !df_nan) {
                    std::fprintf(stderr, "FAIL [%s] NaN lost in FP32 path rank=%d i=%zu\n", label, r, i);
                    std::exit(1);
                }
            }

            // Consumer-rounded BF16 0-ULP BIT-EXACT comparison:
            //   bf16(hypercube) == bf16(rabenseifner_fp32rs_bf16ag) == bf16(direct_2round_fp32rs_bf16ag)
            const uint16_t b_ref = float_to_bf16_rn(ref_hc[r][i]);
            const uint16_t b_rab = float_to_bf16_rn(rab_bf16[r][i]);
            const uint16_t b_d2r = float_to_bf16_rn(d2r_bf16[r][i]);
            if (b_rab != b_ref || b_d2r != b_ref) {
                std::fprintf(stderr,
                    "FAIL [%s] BF16-AG 0-ULP mismatch rank=%d i=%zu ref=0x%04X rab=0x%04X d2r=0x%04X "
                    "(r0=0x%08X r1=0x%08X r2=0x%08X r3=0x%08X)\n",
                    label, r, i, b_ref, b_rab, b_d2r,
                    f32_bits(init_ranks[0][i]), f32_bits(init_ranks[1][i]),
                    f32_bits(init_ranks[2][i]), f32_bits(init_ranks[3][i]));
                std::exit(1);
            }
        }
    }

    if (check_wire_ratio && n >= 16u && (n % 16u) == 0u) {
        // Verify exact theoretical wire ratios: HC=2.0*S, Rab-FP32=1.5*S, Rab-BF16=1.125*S, D2R-FP32=1.5*S, D2R-BF16=1.125*S
        if (st_hc.total_tx_bytes_per_rank != 2u * S ||
            st_rab_f32.total_tx_bytes_per_rank != (3u * S) / 2u ||
            st_rab_bf16.total_tx_bytes_per_rank != (9u * S) / 8u ||
            st_d2r_f32.total_tx_bytes_per_rank != (3u * S) / 2u ||
            st_d2r_bf16.total_tx_bytes_per_rank != (9u * S) / 8u) {
            std::fprintf(stderr,
                "FAIL [%s] wire volume mismatch S=%zu hc=%llu rab_f32=%llu rab_bf16=%llu d2r_f32=%llu d2r_bf16=%llu\n",
                label, S,
                static_cast<unsigned long long>(st_hc.total_tx_bytes_per_rank),
                static_cast<unsigned long long>(st_rab_f32.total_tx_bytes_per_rank),
                static_cast<unsigned long long>(st_rab_bf16.total_tx_bytes_per_rank),
                static_cast<unsigned long long>(st_d2r_f32.total_tx_bytes_per_rank),
                static_cast<unsigned long long>(st_d2r_bf16.total_tx_bytes_per_rank));
            std::exit(1);
        }
        // Verify single-chunk Direct 2-Round takes EXACTLY 2 network rounds!
        if ((n / 4u) * sizeof(float) <= mr_bytes - 64u && st_d2r_bf16.network_rounds != 2u) {
            std::fprintf(stderr, "FAIL [%s] Direct 2-Round expected 2 rounds, got %u\n",
                         label, st_d2r_bf16.network_rounds);
            std::exit(1);
        }
        // Verify exact 50/50 dual-rail balance (RSBAL=1) whenever quarter BF16 >= 8 KiB (M >= 4 / all M >= 16)!
        if ((n / 4u) * sizeof(uint16_t) >= 8192u) {
            if (st_rab_bf16.rail0_tx_bytes_per_rank != st_rab_bf16.rail1_tx_bytes_per_rank ||
                st_d2r_bf16.rail0_tx_bytes_per_rank != st_d2r_bf16.rail1_tx_bytes_per_rank) {
                std::fprintf(stderr,
                    "FAIL [%s] RSBAL 50/50 dual-rail imbalance: rab=(%llu,%llu) d2r=(%llu,%llu)\n",
                    label,
                    static_cast<unsigned long long>(st_rab_bf16.rail0_tx_bytes_per_rank),
                    static_cast<unsigned long long>(st_rab_bf16.rail1_tx_bytes_per_rank),
                    static_cast<unsigned long long>(st_d2r_bf16.rail0_tx_bytes_per_rank),
                    static_cast<unsigned long long>(st_d2r_bf16.rail1_tx_bytes_per_rank));
                std::exit(1);
            }
        }
    }
}

void test_pathological_edge_tensors() {
    std::mt19937 rng(0x5B00BEEFu);
    const uint32_t edge_pool[] = {
        0x00000000u, 0x80000000u, // +-0.0
        0x00000001u, 0x80000001u, // tiny subnormals
        0x00008000u, 0x80008000u, // subnormal tie
        0x007FFFFFu, 0x807FFFFFu, // max subnormal
        0x00800000u, 0x80800000u, // min normal
        0x3F800000u, 0xBF800000u, // +-1.0
        0x3F804000u, 0x3F808000u, // exact BF16 half-ULP ties when summed!
        0x3F814000u, 0x3F818000u,
        0x3C000000u, 0xBC000000u, // +-2^-7
        0x4B000000u, 0xCB000000u, // +-2^23 (cancellation stress!)
        0x7F7F0000u, 0xFF7F0000u, // near max finite -> overflow on sum
        0x7F800000u, 0xFF800000u, // +-inf (+inf + -inf -> NaN!)
        0x7F800001u, 0x7FC01234u, 0xFF800001u, 0xFFFFFFFFu, // sNaN & qNaN
    };
    const size_t pool_n = sizeof(edge_pool) / sizeof(edge_pool[0]);

    // Test small/odd/non-16B-aligned lengths (including <16 fallback, Q3 tails, and forced multi-chunking!)
    const size_t odd_sizes[] = {1, 2, 3, 4, 7, 15, 16, 17, 19, 31, 32, 33, 63, 100, 1023, 5121};
    for (size_t n : odd_sizes) {
        std::array<std::vector<float>, 4> ranks;
        for (int r = 0; r < 4; ++r) {
            ranks[r].resize(n);
            for (size_t i = 0; i < n; ++i) {
                if ((i & 3u) == 0u) {
                    ranks[r][i] = bits_to_f32(edge_pool[(i + static_cast<size_t>(r) * 7u) % pool_n]);
                } else {
                    std::uniform_real_distribution<float> d(-50.0f, 50.0f);
                    ranks[r][i] = d(rng);
                }
            }
        }
        char lbl[64];
        std::snprintf(lbl, sizeof(lbl), "edge_n=%zu", n);
        verify_case_0ulp(lbl, ranks, /*mr_bytes=*/16u * 1024u * 1024u, false);
        // Also force aggressive multi-chunking (mr_bytes = 256 B = 64 floats / 128 bf16s)!
        if (n >= 16u) {
            std::snprintf(lbl, sizeof(lbl), "edge_chunked_n=%zu", n);
            verify_case_0ulp(lbl, ranks, /*mr_bytes=*/256u, false);
        }
    }

    // Negative control: prove naive BF16-before-sum IS lossy while FP32-RS + BF16-AG is 0-ULP!
    {
        const size_t n = 4096;
        std::array<std::vector<float>, 4> ranks;
        for (int r = 0; r < 4; ++r) ranks[r].resize(n);
        std::uniform_real_distribution<float> d(-10.0f, 10.0f);
        for (size_t i = 0; i < n; ++i) {
            for (int r = 0; r < 4; ++r) ranks[r][i] = d(rng);
        }
        verify_case_0ulp("neg_ctrl_exact", ranks, 16u * 1024u * 1024u, true);

        size_t naive_bf16_diffs = 0;
        for (size_t i = 0; i < n; ++i) {
            const float exact_sum = (ranks[0][i] + ranks[1][i]) + (ranks[2][i] + ranks[3][i]);
            const float s01_bf16 = bf16_to_float(float_to_bf16_rn(
                bf16_to_float(float_to_bf16_rn(ranks[0][i])) + bf16_to_float(float_to_bf16_rn(ranks[1][i]))));
            const float s23_bf16 = bf16_to_float(float_to_bf16_rn(
                bf16_to_float(float_to_bf16_rn(ranks[2][i])) + bf16_to_float(float_to_bf16_rn(ranks[3][i]))));
            const uint16_t naive_b = float_to_bf16_rn(s01_bf16 + s23_bf16);
            if (naive_b != float_to_bf16_rn(exact_sum)) {
                ++naive_bf16_diffs;
            }
        }
        if (naive_bf16_diffs == 0) {
            std::fprintf(stderr, "FAIL negative control expected naive BF16-sum diffs > 0\n");
            std::exit(1);
        }
        std::printf("[PASS] test_pathological_edge_tensors (16 odd/chunked sizes + neg-ctrl naive BF16-sum had %zu/%zu diffs vs 0 diffs for FP32-RS/BF16-AG!)\n",
                    naive_bf16_diffs, n);
    }
}

// ============================================================================
// Test 3: Production DS41 Hidden=5120 Batch Sizes M = 1, 6, 17, 64, 89, 128, 2048, 4096, 8192
// ============================================================================
void test_production_hidden5120_sizes() {
    constexpr size_t kH = 5120u;
    constexpr size_t kRoceBufBytes = 16u * 1024u * 1024u;
    // Covers C1 (1, 6), C8 (16, 17, 32), C16 (64, 89, 96), and prefill (128, 2048, 4096, 8192)!
    const size_t m_sizes[] = {1, 6, 16, 17, 32, 64, 89, 96, 128, 2048, 4096, 8192};

    std::mt19937 rng(0xD5411214u);
    for (size_t M : m_sizes) {
        const size_t n = M * kH;
        std::array<std::vector<float>, 4> ranks;
        // Fast deterministic realistic residual generator + injected ties/subnormals/inf/NaN
        for (int r = 0; r < 4; ++r) {
            ranks[r].resize(n);
            uint32_t s = 0x9E3779B9u ^ (static_cast<uint32_t>(r) * 0x85EBCA6Bu) ^ static_cast<uint32_t>(M * 2654435761u);
            float* p = ranks[r].data();
            for (size_t i = 0; i < n; ++i) {
                s ^= s << 13; s ^= s >> 17; s ^= s << 5;
                // Realistic residual magnitudes ~[-8.0, +8.0] with occasional outliers
                const int32_t si = static_cast<int32_t>(s);
                float v = static_cast<float>(si) * (1.0f / 268435456.0f); // [-8, +8]
                if ((i & 4095u) == 0u) v *= 64.0f; // outlier channel
                p[i] = v;
            }
            // Inject exact BF16 tie boundaries, subnormals, +-0.0, +-inf, NaN into every quarter!
            if (n >= 64u) {
                const size_t q = n / 4u;
                for (size_t qi = 0; qi < 4u; ++qi) {
                    const size_t base = qi * q;
                    p[base + 0] = (r == 0) ? bits_to_f32(0x3F800000u) : ((r == 1) ? bits_to_f32(0x37800000u) : 0.0f); // exact 1.0 + 0.5ulp tie
                    p[base + 1] = bits_to_f32((r & 1) ? 0x00008000u : 0x00000001u); // subnormals
                    p[base + 2] = (r & 1) ? -0.0f : 0.0f;
                    p[base + 3] = (r == 0) ? bits_to_f32(0x7F800000u) : 1.0f; // +inf
                    p[base + 4] = (r == 0) ? bits_to_f32(0x7F800000u) : ((r == 2) ? bits_to_f32(0xFF800000u) : 0.0f); // +inf + -inf = NaN
                    p[base + 5] = (r == 3) ? bits_to_f32(0xFF800001u) : 0.5f; // -sNaN
                }
            }
        }

        char lbl[64];
        std::snprintf(lbl, sizeof(lbl), "M=%zu_x_5120", M);
        // For M=2048,4096,8192 this naturally exercises multi-chunking across kRoceBufBytes=16MiB!
        verify_case_0ulp(lbl, ranks, kRoceBufBytes, true);
        // For M=89 (C16), also verify forced multi-chunking (mr_bytes = 64 KiB)!
        if (M == 89u) {
            verify_case_0ulp("M=89_forced_64KiB_chunks", ranks, 64u * 1024u, true);
        }
        std::printf("[PASS] 0-ULP bit-exact %s (n=%zu, S=%.2f MiB | HC=2.0*S, Rab-BF16AG=1.125*S, Direct2R-BF16AG=1.125*S: 0 bit diffs!)\n",
                    lbl, n, static_cast<double>(n * sizeof(float)) / (1024.0 * 1024.0));
    }
    (void)rng;
}

} // namespace

int main() {
    std::printf("=== ds41-fast Pass 5B: 0-ULP FP32-RS / BF16-AG RoCE Exactness Tests ===\n");
    test_float_to_bf16_rn_and_simd();
    test_pathological_edge_tensors();
    test_production_hidden5120_sizes();
    std::printf("ALL ROCE FP32-RS/BF16-AG 0-ULP TESTS PASSED (0 BIT DIFFERENCES)!\n");
    return 0;
}
