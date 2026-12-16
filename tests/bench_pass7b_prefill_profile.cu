// ============================================================================
// tests/bench_pass7b_prefill_profile.cu — Pass 7B Real 40-Layer Prefill
//   Compute Profiler & 0-ULP Bit-Exact Parity Harness (`rank1.ds41` on GB10)
//
// Build on spark-02:
//   PATH=/usr/local/cuda/bin:$PATH nvcc -std=c++17 -O3 \
//     -gencode arch=compute_121a,code=sm_121a -DDS41_CUDA_MALLOC_SLAB=1 \
//     -DDS41_USE_CUDART=1 -I. -Iinclude \
//     tests/bench_pass7b_prefill_profile.cu src/ds41_tp4_runtime.cu \
//     src/pack_vmm_loader.cpp -lpthread -o build/bench_pass7b_prefill_profile
// ============================================================================

#include "ds41_tp4_runtime.hpp"
#include "ds41_vmm_loader.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {

#define CHECK_CUDA(expr)                                                            \
    do {                                                                            \
        cudaError_t _e = (expr);                                                    \
        if (_e != cudaSuccess) {                                                    \
            std::fprintf(stderr, "CUDA FAIL %s:%d: %s\n", __FILE__, __LINE__,       \
                         cudaGetErrorString(_e));                                   \
            std::exit(1);                                                           \
        }                                                                           \
    } while (0)

__global__ void mock_rs_f32_to_bf16_kernel(
    const float* __restrict__ src,
    uint16_t* __restrict__ dst,
    size_t n_elems
) {
    const size_t n4 = n_elems >> 2;
    const auto* s4 = reinterpret_cast<const float4*>(src);
    auto* d2 = reinterpret_cast<uint2*>(dst);
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n4; i += stride) {
        const float4 v = s4[i];
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(v.x, v.y);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(v.z, v.w);
        uint32_t u0, u1;
        memcpy(&u0, &b0, 4);
        memcpy(&u1, &b1, 4);
        d2[i] = make_uint2(u0, u1);
    }
    const size_t tail = n4 << 2;
    for (size_t i = tail + static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n_elems; i += stride) {
        __nv_bfloat16 b = __float2bfloat16_rn(src[i]);
        uint16_t u;
        memcpy(&u, &b, 2);
        dst[i] = u;
    }
}

__global__ void mock_ag_replicate_u4_kernel(
    const uint8_t* __restrict__ in_q,
    uint8_t* __restrict__ out_full,
    size_t qb,
    int self_rank
) {
    const size_t n16 = qb >> 4;
    const auto* s16 = reinterpret_cast<const uint4*>(in_q);
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (int r = 0; r < 4; ++r) {
        uint8_t* dst_r = out_full + static_cast<size_t>(r) * qb;
        if (r == self_rank && dst_r == in_q) continue;
        auto* d16 = reinterpret_cast<uint4*>(dst_r);
        for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n16; i += stride) {
            d16[i] = s16[i];
        }
        const size_t tail = n16 << 4;
        for (size_t i = tail + static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < qb; i += stride) {
            dst_r[i] = in_q[i];
        }
    }
}

ds41::runtime::Tp4CommHooks make_zero_cost_mock_comm(int rank) {
    ds41::runtime::Tp4CommHooks h;
    h.sp_prefill_enabled = true;
    h.sp_w2_overlap_enabled = true;
    h.allreduce_f32 = [](float*, size_t, cudaStream_t, uint32_t) -> bool {
        return true;
    };
    h.allreduce_f32_bf16ag = [](float*, size_t, cudaStream_t, uint32_t) -> bool {
        return true;
    };
    h.reducescatter_f32_to_bf16 = [rank](
        const float* d_in, uint16_t* d_out_bf16, size_t total_elems, cudaStream_t s, uint32_t
    ) -> bool {
        const size_t q = total_elems / 4u;
        const int blocks = static_cast<int>(std::min<size_t>(192u, ((q >> 2) + 255u) / 256u + 1u));
        mock_rs_f32_to_bf16_kernel<<<blocks, 256, 0, s>>>(d_in + static_cast<size_t>(rank) * q, d_out_bf16, q);
        return true;
    };
    h.allgather_bytes = [rank](
        const void* d_in_q, void* d_out_full, size_t qb, cudaStream_t s, uint32_t
    ) -> bool {
        const int blocks = static_cast<int>(std::min<size_t>(192u, ((qb >> 4) + 255u) / 256u + 1u));
        mock_ag_replicate_u4_kernel<<<blocks, 256, 0, s>>>(
            static_cast<const uint8_t*>(d_in_q), static_cast<uint8_t*>(d_out_full), qb, rank);
        return true;
    };
    h.allreduce_argmax = [](ds41::runtime::DistributedArgmaxCandidate*, int, uint32_t) -> bool {
        return true;
    };
    return h;
}

std::vector<int32_t> make_tokens(int n, uint32_t seed = 0x5EED7B01u) {
    std::vector<int32_t> toks(static_cast<size_t>(n));
    uint32_t x = seed;
    for (int i = 0; i < n; ++i) {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        toks[static_cast<size_t>(i)] = static_cast<int32_t>(100u + (x % 60000u));
    }
    return toks;
}

void print_profile(const char* label, int tokens, double unprof_ms, const ds41::runtime::RuntimeOpProfile& p) {
    const double sum_gpu =
        p.mhc_attn_ms + p.mhc_ffn_ms + p.attn_qkv_ms + p.attn_comp_ms +
        p.attn_idx_ms + p.attn_flash_ms + p.attn_wo_ms + p.moe_router_csr_ms +
        p.moe_shared_ms + p.moe_routed_w1w3_ms + p.moe_routed_w2_ms + p.moe_combine_ms +
        p.lm_head_gemm_ms + p.lm_head_argmax_ms;
    const double avg_act_e = (p.layers_profiled > 0)
        ? (static_cast<double>(p.active_experts_sum) / static_cast<double>(p.layers_profiled))
        : 0.0;
    const double tok_s = (unprof_ms > 0.0) ? (1000.0 * tokens / unprof_ms) : 0.0;
    std::printf("\n=== %s (tokens=%d, layers=%d, avg_active_E=%.1f) ===\n",
                label, tokens, p.layers_profiled, avg_act_e);
    std::printf("  UNPROFILED GPU/WALL TOTAL : %7.2f ms  (%8.1f tok/s)\n", unprof_ms, tok_s);
    std::printf("  PROFILED OP SUM           : %7.2f ms  (host_meta=%.2f, sp_rs_host=%.2f, sp_ag_host=%.2f)\n",
                sum_gpu, p.host_meta_ms, p.sp_rs_ms, p.sp_ag_ms);
    auto row = [&](const char* name, double ms) {
        std::printf("    %-18s : %7.2f ms  (%5.1f%%)\n", name, ms, (sum_gpu > 0.0 ? 100.0 * ms / sum_gpu : 0.0));
    };
    row("mhc_attn",        p.mhc_attn_ms);
    row("mhc_ffn",         p.mhc_ffn_ms);
    row("attn_qkv",        p.attn_qkv_ms);
    row("attn_comp",       p.attn_comp_ms);
    row("attn_idx",        p.attn_idx_ms);
    row("attn_flash",      p.attn_flash_ms);
    row("attn_wo",         p.attn_wo_ms);
    row("moe_router_csr",  p.moe_router_csr_ms);
    row("moe_shared",      p.moe_shared_ms);
    row("moe_routed_w1w3", p.moe_routed_w1w3_ms);
    row("moe_routed_w2",   p.moe_routed_w2_ms);
    row("moe_combine",     p.moe_combine_ms);
    row("lm_head_gemm",    p.lm_head_gemm_ms);
    row("lm_head_argmax",  p.lm_head_argmax_ms);
    std::fflush(stdout);
}

struct PrefillRunResult {
    double total_ms = 0.0;
    std::vector<double> chunk_ms;
    ds41::runtime::RuntimeOpProfile prof;
    std::vector<ds41::runtime::RuntimeOpProfile> chunk_profs;
};

PrefillRunResult run_prefill_bench(
    ds41::runtime::Ds41Tp4Runtime& rt,
    const std::vector<int32_t>& toks,
    int total_len,
    int chunk_sz,
    bool do_profile,
    int reps = 1
) {
    PrefillRunResult res;
    const int n_chunks = (total_len + chunk_sz - 1) / chunk_sz;
    std::vector<int32_t> slots(static_cast<size_t>(chunk_sz), 0);
    std::vector<int32_t> pos(static_cast<size_t>(chunk_sz), 0);

    double best_total = 1e30;
    std::vector<double> best_chunks(static_cast<size_t>(n_chunks), 0.0);

    for (int rep = 0; rep < reps; ++rep) {
        rt.kv_pool().reset_slot(0);
        rt.set_op_profiler(nullptr);
        CHECK_CUDA(cudaDeviceSynchronize());

        double tot = 0.0;
        std::vector<double> cms(static_cast<size_t>(n_chunks), 0.0);
        for (int c = 0; c < n_chunks; ++c) {
            const int off = c * chunk_sz;
            const int m = std::min(chunk_sz, total_len - off);
            for (int i = 0; i < m; ++i) pos[static_cast<size_t>(i)] = off + i;

            ds41::runtime::ForwardOutput out;
            out.skip_lm_head = (c + 1 < n_chunks);
            out.lm_head_last_row_only = (c + 1 == n_chunks);

            std::string err;
            auto t0 = std::chrono::steady_clock::now();
            if (!rt.forward_tokens(slots.data(), toks.data() + off, pos.data(), m,
                                   nullptr, &out, nullptr, nullptr, &err,
                                   static_cast<uint32_t>(total_len))) {
                std::fprintf(stderr, "forward_tokens FAILED (chunk %d/%d, M=%d): %s\n", c, n_chunks, m, err.c_str());
                std::exit(1);
            }
            CHECK_CUDA(cudaStreamSynchronize(rt.stream()));
            auto t1 = std::chrono::steady_clock::now();
            cms[static_cast<size_t>(c)] = std::chrono::duration<double, std::milli>(t1 - t0).count();
            tot += cms[static_cast<size_t>(c)];
        }
        if (tot < best_total) {
            best_total = tot;
            best_chunks = cms;
        }
    }
    res.total_ms = best_total;
    res.chunk_ms = best_chunks;

    if (do_profile) {
        rt.kv_pool().reset_slot(0);
        res.prof.reset();
        res.chunk_profs.resize(static_cast<size_t>(n_chunks));
        for (int c = 0; c < n_chunks; ++c) {
            const int off = c * chunk_sz;
            const int m = std::min(chunk_sz, total_len - off);
            for (int i = 0; i < m; ++i) pos[static_cast<size_t>(i)] = off + i;

            ds41::runtime::ForwardOutput out;
            out.skip_lm_head = (c + 1 < n_chunks);
            out.lm_head_last_row_only = (c + 1 == n_chunks);

            res.chunk_profs[static_cast<size_t>(c)].reset();
            rt.set_op_profiler(&res.chunk_profs[static_cast<size_t>(c)]);
            std::string err;
            if (!rt.forward_tokens(slots.data(), toks.data() + off, pos.data(), m,
                                   nullptr, &out, nullptr, nullptr, &err,
                                   static_cast<uint32_t>(total_len))) {
                std::fprintf(stderr, "profile forward_tokens FAILED: %s\n", err.c_str());
                std::exit(1);
            }
            CHECK_CUDA(cudaStreamSynchronize(rt.stream()));
            const auto& cp = res.chunk_profs[static_cast<size_t>(c)];
            res.prof.host_meta_ms       += cp.host_meta_ms;
            res.prof.mhc_attn_ms        += cp.mhc_attn_ms;
            res.prof.mhc_ffn_ms         += cp.mhc_ffn_ms;
            res.prof.attn_qkv_ms        += cp.attn_qkv_ms;
            res.prof.attn_comp_ms       += cp.attn_comp_ms;
            res.prof.attn_idx_ms        += cp.attn_idx_ms;
            res.prof.attn_flash_ms      += cp.attn_flash_ms;
            res.prof.attn_wo_ms         += cp.attn_wo_ms;
            res.prof.moe_router_csr_ms  += cp.moe_router_csr_ms;
            res.prof.moe_shared_ms      += cp.moe_shared_ms;
            res.prof.moe_routed_w1w3_ms += cp.moe_routed_w1w3_ms;
            res.prof.moe_routed_w2_ms   += cp.moe_routed_w2_ms;
            res.prof.moe_combine_ms     += cp.moe_combine_ms;
            res.prof.lm_head_gemm_ms    += cp.lm_head_gemm_ms;
            res.prof.lm_head_argmax_ms  += cp.lm_head_argmax_ms;
            res.prof.sp_ag_ms           += cp.sp_ag_ms;
            res.prof.sp_rs_ms           += cp.sp_rs_ms;
            res.prof.layers_profiled    += cp.layers_profiled;
            res.prof.calls_profiled     += cp.calls_profiled;
            res.prof.active_experts_sum += cp.active_experts_sum;
        }
        rt.set_op_profiler(nullptr);
    }
    return res;
}

struct ParityCaseOutput {
    std::string name;
    int32_t sampled_tok = -1;
    double  sampled_score = 0.0;
    std::vector<float> last_logits;         // [V_local]
    std::vector<uint16_t> last_hidden_bf16; // [5120]
};

ParityCaseOutput run_parity_case(
    ds41::runtime::Ds41Tp4Runtime& rt,
    const std::vector<int32_t>& toks,
    const char* name,
    int total_len,
    int chunk_sz,
    bool sp_on,
    bool ced_on,
    int v_local
) {
    setenv("DS41_SP_PREFILL", sp_on ? "1" : "0", 1);
    setenv("DS41_CED_PREFILL", ced_on ? "1" : "0", 1);
    rt.kv_pool().reset_slot(0);
    rt.set_op_profiler(nullptr);

    const int n_chunks = (total_len + chunk_sz - 1) / chunk_sz;
    std::vector<int32_t> slots(static_cast<size_t>(chunk_sz), 0);
    std::vector<int32_t> pos(static_cast<size_t>(chunk_sz), 0);

    ParityCaseOutput res;
    res.name = name;
    res.last_logits.resize(static_cast<size_t>(v_local), 0.0f);
    res.last_hidden_bf16.resize(static_cast<size_t>(ds41::kHiddenSize), 0u);

    for (int c = 0; c < n_chunks; ++c) {
        const int off = c * chunk_sz;
        const int m = std::min(chunk_sz, total_len - off);
        for (int i = 0; i < m; ++i) pos[static_cast<size_t>(i)] = off + i;

        ds41::runtime::ForwardOutput out;
        const bool is_last = (c + 1 == n_chunks);
        out.skip_lm_head = !is_last;
        out.lm_head_last_row_only = is_last;
        if (is_last) {
            out.h_local_logits_out = res.last_logits.data();
            out.h_local_logits_rows = 1;
        }
        std::string err;
        if (!rt.forward_tokens(slots.data(), toks.data() + off, pos.data(), m,
                               nullptr, &out, nullptr, nullptr, &err,
                               ced_on ? static_cast<uint32_t>(total_len) : 0u)) {
            std::fprintf(stderr, "Parity case %s FAILED: %s\n", name, err.c_str());
            std::exit(1);
        }
        if (is_last) {
            res.sampled_tok = out.sampled[static_cast<size_t>(m - 1)].token_id;
            res.sampled_score = out.sampled[static_cast<size_t>(m - 1)].best_score;
            CHECK_CUDA(cudaMemcpy(res.last_hidden_bf16.data(), rt.d_slot_last_hidden(),
                                  static_cast<size_t>(ds41::kHiddenSize) * sizeof(uint16_t),
                                  cudaMemcpyDeviceToHost));
        }
    }
    return res;
}

} // namespace

int main(int argc, char** argv) {
    std::string pack_path = "/path/to/models/ds41-pack-tp4/rank1.ds41";
    std::string dump_ref_path;
    std::string check_ref_path;
    bool quick_4k = false;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--pack") == 0 && i + 1 < argc) {
            pack_path = argv[++i];
        } else if (std::strcmp(argv[i], "--dump-ref") == 0 && i + 1 < argc) {
            dump_ref_path = argv[++i];
        } else if (std::strcmp(argv[i], "--check-ref") == 0 && i + 1 < argc) {
            check_ref_path = argv[++i];
        } else if (std::strcmp(argv[i], "--quick-4k") == 0) {
            quick_4k = true;
        }
    }

    std::printf("=== Pass 7B Real 40L Prefill Profiler (`%s`) ===\n", pack_path.c_str());
    auto t_load0 = std::chrono::steady_clock::now();
    ds41::pack::PackVmmLoader loader;
    if (!loader.load_file(pack_path, true)) {
        std::fprintf(stderr, "Failed to load pack: %s\n", pack_path.c_str());
        return 1;
    }
    auto t_load1 = std::chrono::steady_clock::now();
    std::printf("Loaded pack: %.2f GiB in %.2f s (%.2f GB/s, slab_is_device=%d)\n",
                static_cast<double>(loader.payload_bytes()) / (1024.0 * 1024.0 * 1024.0),
                std::chrono::duration<double>(t_load1 - t_load0).count(),
                loader.last_load_gb_s(), int(loader.slab_is_device()));

    ds41::runtime::Ds41ModelWeights weights;
    std::string err;
    if (!weights.bind_from_pack(loader, /*rank=*/1, /*world_size=*/4, /*require_all_40=*/true, &err)) {
        std::fprintf(stderr, "bind_from_pack failed: %s\n", err.c_str());
        return 1;
    }
    (void)weights.build_cert_int8_head_from_bf16(&err);
    std::printf("Bound %d layers (rank=%d/%d, head_rows=%d, cert_int8=%d)\n",
                weights.num_bound_layers(), weights.rank(), weights.world_size(),
                weights.head_weight().rows, int(weights.has_cert_int8_head()));
    std::fflush(stdout);

    ds41::runtime::ForwardConfig cfg;
    cfg.max_slots = 1;
    cfg.kv_pool_tokens = 32768;
    cfg.max_batch_tokens = (dump_ref_path.empty() && check_ref_path.empty() && !quick_4k) ? 8192 : 4096;
    cfg.max_model_len = 32768;
    cfg.start_layer = 0;
    cfg.end_layer = 40;
    cfg.run_embed = true;
    cfg.run_lm_head = true;

    ds41::runtime::Ds41Tp4Runtime rt;
    if (!rt.init(&weights, cfg, make_zero_cost_mock_comm(/*rank=*/1), ds41::runtime::EngramRuntimeProvider{}, &err)) {
        std::fprintf(stderr, "Ds41Tp4Runtime::init failed: %s\n", err.c_str());
        return 1;
    }

    const std::vector<int32_t> toks = make_tokens(16384);

    if (!dump_ref_path.empty() || !check_ref_path.empty()) {
        const int v_local = weights.head_weight().rows;
        std::vector<ParityCaseOutput> cases;
        cases.push_back(run_parity_case(rt, toks, "4K_SP1_CED1", 4096, 4096, true,  true,  v_local));
        cases.push_back(run_parity_case(rt, toks, "4K_SP0_CED0", 4096, 4096, false, false, v_local));
        cases.push_back(run_parity_case(rt, toks, "8K_SP1_CED1", 8192, 4096, true,  true,  v_local));
        cases.push_back(run_parity_case(rt, toks, "8K_SP0_CED0", 8192, 4096, false, false, v_local));

        if (!dump_ref_path.empty()) {
            std::ofstream ofs(dump_ref_path, std::ios::binary);
            if (!ofs) { std::fprintf(stderr, "Cannot open %s for write\n", dump_ref_path.c_str()); return 1; }
            uint32_t nc = static_cast<uint32_t>(cases.size());
            ofs.write(reinterpret_cast<const char*>(&nc), 4);
            for (const auto& c : cases) {
                uint32_t nl = static_cast<uint32_t>(c.last_logits.size());
                uint32_t nh = static_cast<uint32_t>(c.last_hidden_bf16.size());
                ofs.write(reinterpret_cast<const char*>(&c.sampled_tok), 4);
                ofs.write(reinterpret_cast<const char*>(&c.sampled_score), 8);
                ofs.write(reinterpret_cast<const char*>(&nl), 4);
                ofs.write(reinterpret_cast<const char*>(c.last_logits.data()), static_cast<std::streamsize>(nl * 4));
                ofs.write(reinterpret_cast<const char*>(&nh), 4);
                ofs.write(reinterpret_cast<const char*>(c.last_hidden_bf16.data()), static_cast<std::streamsize>(nh * 2));
                std::printf("[DUMP] %-12s tok=%d score=%.6f\n", c.name.c_str(), c.sampled_tok, c.sampled_score);
            }
            return 0;
        } else {
            std::ifstream ifs(check_ref_path, std::ios::binary);
            if (!ifs) { std::fprintf(stderr, "Cannot open %s for read\n", check_ref_path.c_str()); return 1; }
            uint32_t nc = 0;
            ifs.read(reinterpret_cast<char*>(&nc), 4);
            if (nc != cases.size()) { std::fprintf(stderr, "Ref case count mismatch\n"); return 1; }
            bool all_exact = true;
            for (const auto& c : cases) {
                int32_t ref_tok = -1; double ref_score = 0.0;
                uint32_t nl = 0, nh = 0;
                ifs.read(reinterpret_cast<char*>(&ref_tok), 4);
                ifs.read(reinterpret_cast<char*>(&ref_score), 8);
                ifs.read(reinterpret_cast<char*>(&nl), 4);
                std::vector<float> ref_logits(nl);
                ifs.read(reinterpret_cast<char*>(ref_logits.data()), static_cast<std::streamsize>(nl * 4));
                ifs.read(reinterpret_cast<char*>(&nh), 4);
                std::vector<uint16_t> ref_hid(nh);
                ifs.read(reinterpret_cast<char*>(ref_hid.data()), static_cast<std::streamsize>(nh * 2));

                int logit_bit_diffs = 0;
                float max_logit_diff = 0.0f;
                for (size_t i = 0; i < nl; ++i) {
                    uint32_t a, b;
                    std::memcpy(&a, &c.last_logits[i], 4);
                    std::memcpy(&b, &ref_logits[i], 4);
                    if (a != b) ++logit_bit_diffs;
                    max_logit_diff = std::fmax(max_logit_diff, std::fabs(c.last_logits[i] - ref_logits[i]));
                }
                int hid_bit_diffs = 0;
                for (size_t i = 0; i < nh; ++i) {
                    if (c.last_hidden_bf16[i] != ref_hid[i]) ++hid_bit_diffs;
                }
                const bool exact = (c.sampled_tok == ref_tok) && (logit_bit_diffs == 0) && (hid_bit_diffs == 0);
                std::printf("[%s] %-12s tok=%d(ref=%d) logit_bit_diffs=%d max_diff=%.3e hid_bit_diffs=%d\n",
                            exact ? "0-ULP PASS" : "FAIL", c.name.c_str(),
                            c.sampled_tok, ref_tok, logit_bit_diffs, max_logit_diff, hid_bit_diffs);
                if (!exact) all_exact = false;
            }
            return all_exact ? 0 : 1;
        }
    }

    // Default benchmark & profile mode
    setenv("DS41_SP_PREFILL", "1", 1);
    setenv("DS41_CED_PREFILL", "1", 1);
    setenv("DS41_SP_W2_OVERLAP", "1", 1);

    // Warmup
    (void)run_prefill_bench(rt, toks, 4096, 4096, false, 1);

    // 1. 4K (1x4096, SP=1, CED=1, W2_OVERLAP=1)
    auto r4k = run_prefill_bench(rt, toks, 4096, 4096, true, 3);
    print_profile("4K (1x4096, SP=1, CED=1, W2_OVERLAP=1)", 4096, r4k.total_ms, r4k.prof);

    if (quick_4k) {
        setenv("DS41_SP_W2_OVERLAP", "0", 1);
        auto r4k_no = run_prefill_bench(rt, toks, 4096, 4096, true, 3);
        print_profile("4K (1x4096, SP=1, CED=1, W2_OVERLAP=0)", 4096, r4k_no.total_ms, r4k_no.prof);
        return 0;
    }

    // 1b. 4K with W2_OVERLAP=0
    setenv("DS41_SP_W2_OVERLAP", "0", 1);
    auto r4k_no = run_prefill_bench(rt, toks, 4096, 4096, true, 3);
    print_profile("4K (1x4096, SP=1, CED=1, W2_OVERLAP=0)", 4096, r4k_no.total_ms, r4k_no.prof);
    setenv("DS41_SP_W2_OVERLAP", "1", 1);

    // 2. 8K (2x4096, SP=1, CED=1)
    auto r8k = run_prefill_bench(rt, toks, 8192, 4096, true, 2);
    print_profile("8K TOTAL (2x4096, SP=1, CED=1)", 8192, r8k.total_ms, r8k.prof);
    print_profile("8K CHUNK 0 (ctx 0..4095, CED stop@L20)", 4096, r8k.chunk_ms[0], r8k.chunk_profs[0]);
    print_profile("8K CHUNK 1 (ctx 4096..8191, final)", 4096, r8k.chunk_ms[1], r8k.chunk_profs[1]);

    // 3. 16K (4x4096, SP=1, CED=1)
    auto r16k = run_prefill_bench(rt, toks, 16384, 4096, true, 1);
    print_profile("16K TOTAL (4x4096, SP=1, CED=1)", 16384, r16k.total_ms, r16k.prof);
    print_profile("16K CHUNK 2 (steady-state ctx 8192..12287, CED stop@L20)", 4096, r16k.chunk_ms[2], r16k.chunk_profs[2]);
    print_profile("16K CHUNK 3 (final ctx 12288..16383)", 4096, r16k.chunk_ms[3], r16k.chunk_profs[3]);

    // 4. Chunk-size comparison (M=2048 vs M=4096 vs M=8192)
    auto r4k_2k = run_prefill_bench(rt, toks, 4096, 2048, false, 2);
    auto r8k_2k = run_prefill_bench(rt, toks, 8192, 2048, false, 2);
    auto r8k_8k = run_prefill_bench(rt, toks, 8192, 8192, true,  2);

    std::printf("\n=== CHUNK-SIZE COMPARISON (SP=1, CED=1) ===\n");
    std::printf("  4K as 2x2048 : %7.2f ms (%8.1f tok/s)\n", r4k_2k.total_ms, 4096000.0 / r4k_2k.total_ms);
    std::printf("  4K as 1x4096 : %7.2f ms (%8.1f tok/s)\n", r4k.total_ms,    4096000.0 / r4k.total_ms);
    std::printf("  8K as 4x2048 : %7.2f ms (%8.1f tok/s)\n", r8k_2k.total_ms, 8192000.0 / r8k_2k.total_ms);
    std::printf("  8K as 2x4096 : %7.2f ms (%8.1f tok/s)\n", r8k.total_ms,    8192000.0 / r8k.total_ms);
    std::printf("  8K as 1x8192 : %7.2f ms (%8.1f tok/s)\n", r8k_8k.total_ms, 8192000.0 / r8k_8k.total_ms);
    print_profile("8K SINGLE-CHUNK (1x8192, SP=1, CED=1)", 8192, r8k_8k.total_ms, r8k_8k.prof);

    return 0;
}
