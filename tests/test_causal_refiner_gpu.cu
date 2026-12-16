// ============================================================================
// tests/test_causal_refiner_gpu.cu — GB10 GPU Parity & Latency Benchmark
// ============================================================================
// Loads the REAL Pass 15M `.ds41` pack (`dspark_p15m_causal_full_k8.ds41`),
// compares our CUDA `CausalDsparkRefiner` (BF16 & load-time per-row INT8) +
// `launch_dspark_markov_argmax_batched` (`V_local=32320`, `D_mk=320`, `K=8`)
// directly against PyTorch reference outputs on real `val_features_4096.pt`
// anchors, and benchmarks GB10 latency for bc = 1, 4, 8, 16 (K = 8)!
// ============================================================================

#include "ds41_causal_refiner.cuh"
#include "ds41_dspark_int8_head.cuh"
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

using namespace ds41::causal_refiner;

static void check_cuda(cudaError_t ce, const char* msg) {
    if (ce != cudaSuccess) {
        std::fprintf(stderr, "CUDA ERROR [%s]: %s\n", msg, cudaGetErrorString(ce));
        std::exit(1);
    }
}

struct FixtureHeader {
    uint32_t magic;      // 0x43524638 ("CRF8")
    int32_t  B;          // 16
    int32_t  K;          // 8
    int32_t  V_local;    // 32320
    int32_t  vocab_off;  // 0
    int32_t  n_embed_rows; // compacted embed rows for the test tokens
    float    logit_scale[8];
};

static bool load_pack_refiner_and_markov(
    const std::string& pack_path,
    HostRawRefinerPack& out_raw,
    std::vector<uint16_t>& out_mk_embed,
    int& out_mk_embed_rows,
    std::vector<uint16_t>& out_mk_head,
    int& out_mk_head_rows
) {
    ds41::pack::PackVmmLoader ldr;
    if (!ldr.load_file(pack_path, /*use_o_direct=*/false)) {
        std::fprintf(stderr, "Failed to load pack: %s\n", pack_path.c_str());
        return false;
    }
    for (int i = 0; i < kNumTensors; ++i) {
        const auto& sp = kTensorManifest[static_cast<size_t>(i)];
        const std::string name = std::string("mtp.2.causal_refiner.") + sp.suffix;
        const auto* e = ldr.find(name);
        if (!e) {
            std::fprintf(stderr, "Missing tensor in pack: %s\n", name.c_str());
            return false;
        }
        if (!ldr.copy_tensor_to_host(e, out_raw.raw[static_cast<size_t>(i)])) {
            std::fprintf(stderr, "Failed to read tensor: %s\n", name.c_str());
            return false;
        }
        out_raw.dtype[static_cast<size_t>(i)] = e->dtype;
        std::memcpy(out_raw.sha256[static_cast<size_t>(i)].data(), e->sha256, 32u);
    }
    const auto* e_emb = ldr.find("mtp.2.markov_head.embed.weight");
    const auto* e_hd  = ldr.find("mtp.2.markov_head.head.weight");
    if (!e_emb || !e_hd) {
        std::fprintf(stderr, "Missing markov_head.{embed,head}.weight in pack\n");
        return false;
    }
    std::vector<uint8_t> b_emb, b_hd;
    if (!ldr.copy_tensor_to_host(e_emb, b_emb) || !ldr.copy_tensor_to_host(e_hd, b_hd)) {
        return false;
    }
    out_mk_embed_rows = static_cast<int>(e_emb->shape[0]);
    out_mk_head_rows  = static_cast<int>(e_hd->shape[0]);
    out_mk_embed.resize(b_emb.size() / 2);
    out_mk_head.resize(b_hd.size() / 2);
    std::memcpy(out_mk_embed.data(), b_emb.data(), b_emb.size());
    std::memcpy(out_mk_head.data(),  b_hd.data(),  b_hd.size());
    return true;
}

static void benchmark_mode(
    const char* label,
    const DeviceRefinerWeights& rw,
    DeviceRefinerScratch& rs,
    const __nv_bfloat16* d_x_norm,
    const __nv_bfloat16* d_mk_embed, int mk_embed_rows,
    const __nv_bfloat16* d_mk_head,  int mk_head_rows,
    const __nv_bfloat16* d_embed_w,  int embed_rows,
    const float* d_base_logits,
    const int32_t* d_prev_toks_init,
    int V_local,
    cudaStream_t stream
) {
    int32_t* d_prev = nullptr;
    float* d_conf = nullptr;
    double* d_part_s = nullptr;
    int32_t* d_part_id = nullptr;
    ds41::runtime::dspark_int8::DsparkStepOut* d_pack = nullptr;
    uint64_t* d_seeds = nullptr;
    uint64_t* d_pos = nullptr;
    float* d_temps = nullptr;
    check_cuda(cudaMalloc(&d_prev, 16 * sizeof(int32_t)), "bm prev");
    check_cuda(cudaMalloc(&d_conf, 16 * sizeof(float)), "bm conf");
    check_cuda(cudaMalloc(&d_part_s, 16 * 64 * sizeof(double)), "bm ps");
    check_cuda(cudaMalloc(&d_part_id, 16 * 64 * sizeof(int32_t)), "bm pid");
    check_cuda(cudaMalloc(&d_pack, 16 * 8 * sizeof(ds41::runtime::dspark_int8::DsparkStepOut)), "bm pack");
    check_cuda(cudaMalloc(&d_seeds, 16 * sizeof(uint64_t)), "bm seeds");
    check_cuda(cudaMalloc(&d_pos, 16 * sizeof(uint64_t)), "bm pos");
    check_cuda(cudaMalloc(&d_temps, 16 * sizeof(float)), "bm temps");
    check_cuda(cudaMemset(d_seeds, 0, 16 * sizeof(uint64_t)), "bm seeds z");
    check_cuda(cudaMemset(d_pos, 0, 16 * sizeof(uint64_t)), "bm pos z");
    check_cuda(cudaMemset(d_temps, 0, 16 * sizeof(float)), "bm temps z");

    int sm_count = 48;
    cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, 0);
    const int n_ctas = std::min(64, std::max(1, sm_count));

    cudaEvent_t ev0, ev1;
    check_cuda(cudaEventCreate(&ev0), "ev0");
    check_cuda(cudaEventCreate(&ev1), "ev1");

    const int bcs[4] = {1, 4, 8, 16};
    for (int bc : bcs) {
        check_cuda(cudaMemcpy(d_prev, d_prev_toks_init, static_cast<size_t>(bc) * sizeof(int32_t),
                              cudaMemcpyDeviceToDevice), "copy prev");

        // 1. Capture CUDA Graph of Refiner-only (precompute_ctx + 8x launch_step)
        cudaGraph_t g_ref = nullptr;
        cudaGraphExec_t ge_ref = nullptr;
        check_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "cap ref");
        launch_precompute_ctx(rw, rs, d_x_norm, bc, stream);
        for (int j = 0; j < 8; ++j) {
            launch_step(rw, rs, d_prev, d_mk_embed, mk_embed_rows, d_embed_w, embed_rows, d_conf, bc, j, stream);
        }
        check_cuda(cudaStreamEndCapture(stream, &g_ref), "end ref");
        check_cuda(cudaGraphInstantiate(&ge_ref, g_ref, 0), "inst ref");
        cudaGraphDestroy(g_ref);

        // 2. Capture CUDA Graph of Refiner + Fused Markov-320 Argmax (K=8, V_local=32320)
        cudaGraph_t g_full = nullptr;
        cudaGraphExec_t ge_full = nullptr;
        check_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "cap full");
        launch_precompute_ctx(rw, rs, d_x_norm, bc, stream);
        for (int j = 0; j < 8; ++j) {
            launch_step(rw, rs, d_prev, d_mk_embed, mk_embed_rows, d_embed_w, embed_rows, d_conf, bc, j, stream);
            const int j_base = (j < 5) ? j : 4;
            ds41::runtime::dspark_int8::launch_dspark_markov_argmax_batched(
                d_base_logits, rs.d_trivial_idx, rs.d_q_bf16, bc,
                d_mk_head, mk_head_rows, d_seeds, d_pos, d_temps, 0.0,
                d_part_s, d_part_id, bc, 8, j, V_local, 0, kDMk, n_ctas, stream,
                nullptr, 1.0f, rw.h_logit_scale[j], 5, j_base, rs.d_bs_scaled);
            ds41::runtime::dspark_int8::dspark_argmax_final_pack_kernel<><<<bc, 64, 0, stream>>>(
                d_part_s, d_part_id, d_conf, d_pack, nullptr, bc, n_ctas, j * bc);
        }
        check_cuda(cudaStreamEndCapture(stream, &g_full), "end full");
        check_cuda(cudaGraphInstantiate(&ge_full, g_full, 0), "inst full");
        cudaGraphDestroy(g_full);

        const int warmup = 20;
        const int iters  = 200;

        // Warmup + Time Refiner-only (Graph)
        for (int i = 0; i < warmup; ++i) check_cuda(cudaGraphLaunch(ge_ref, stream), "w ref");
        check_cuda(cudaStreamSynchronize(stream), "sync");
        check_cuda(cudaEventRecord(ev0, stream), "ev0");
        for (int i = 0; i < iters; ++i) check_cuda(cudaGraphLaunch(ge_ref, stream), "t ref");
        check_cuda(cudaEventRecord(ev1, stream), "ev1");
        check_cuda(cudaEventSynchronize(ev1), "sync");
        float ms_ref_graph = 0.0f;
        check_cuda(cudaEventElapsedTime(&ms_ref_graph, ev0, ev1), "et");
        ms_ref_graph /= iters;

        // Warmup + Time Refiner-only (Eager)
        for (int i = 0; i < warmup; ++i) {
            launch_precompute_ctx(rw, rs, d_x_norm, bc, stream);
            for (int j = 0; j < 8; ++j)
                launch_step(rw, rs, d_prev, d_mk_embed, mk_embed_rows, d_embed_w, embed_rows, d_conf, bc, j, stream);
        }
        check_cuda(cudaStreamSynchronize(stream), "sync");
        check_cuda(cudaEventRecord(ev0, stream), "ev0");
        for (int i = 0; i < iters; ++i) {
            launch_precompute_ctx(rw, rs, d_x_norm, bc, stream);
            for (int j = 0; j < 8; ++j)
                launch_step(rw, rs, d_prev, d_mk_embed, mk_embed_rows, d_embed_w, embed_rows, d_conf, bc, j, stream);
        }
        check_cuda(cudaEventRecord(ev1, stream), "ev1");
        check_cuda(cudaEventSynchronize(ev1), "sync");
        float ms_ref_eager = 0.0f;
        check_cuda(cudaEventElapsedTime(&ms_ref_eager, ev0, ev1), "et");
        ms_ref_eager /= iters;

        // Warmup + Time Full (Refiner + Fused Markov-320 Argmax, Graph)
        for (int i = 0; i < warmup; ++i) check_cuda(cudaGraphLaunch(ge_full, stream), "w full");
        check_cuda(cudaStreamSynchronize(stream), "sync");
        check_cuda(cudaEventRecord(ev0, stream), "ev0");
        for (int i = 0; i < iters; ++i) check_cuda(cudaGraphLaunch(ge_full, stream), "t full");
        check_cuda(cudaEventRecord(ev1, stream), "ev1");
        check_cuda(cudaEventSynchronize(ev1), "sync");
        float ms_full_graph = 0.0f;
        check_cuda(cudaEventElapsedTime(&ms_full_graph, ev0, ev1), "et");
        ms_full_graph /= iters;

        std::printf("[BENCH %s] bc=%2d K=8: refiner_graph=%.4f ms (%.4f ms/step) | refiner_eager=%.4f ms | refiner+mk320_graph=%.4f ms\n",
                    label, bc, ms_ref_graph, ms_ref_graph / 8.0f, ms_ref_eager, ms_full_graph);

        cudaGraphExecDestroy(ge_ref);
        cudaGraphExecDestroy(ge_full);
    }

    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    cudaFree(d_prev);
    cudaFree(d_conf);
    cudaFree(d_part_s);
    cudaFree(d_part_id);
    cudaFree(d_pack);
    cudaFree(d_seeds);
    cudaFree(d_pos);
    cudaFree(d_temps);
}

int main(int argc, char** argv) {
    const std::string pack_path = (argc > 1) ? argv[1] : "/path/to/ds41-p15m-causal/dspark_p15m_causal_full_k8.ds41";
    const std::string fix_path  = (argc > 2) ? argv[2] : "build/causal_ref_fixture.bin";

    std::printf("=== test_causal_refiner_gpu ===\npack: %s\nfixture: %s\n", pack_path.c_str(), fix_path.c_str());

    // 1. Load real .ds41 pack
    HostRawRefinerPack raw_pack{};
    std::vector<uint16_t> h_mk_embed, h_mk_head;
    int mk_embed_rows = 0, mk_head_rows = 0;
    if (!load_pack_refiner_and_markov(pack_path, raw_pack, h_mk_embed, mk_embed_rows, h_mk_head, mk_head_rows)) {
        return 1;
    }

    // 2. Load PyTorch reference fixture
    std::ifstream f(fix_path, std::ios::binary);
    if (!f) {
        std::fprintf(stderr, "Failed to open fixture: %s\n", fix_path.c_str());
        return 1;
    }
    FixtureHeader hdr{};
    f.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    if (!f || hdr.magic != 0x43524638u) {
        std::fprintf(stderr, "Invalid fixture header/magic\n");
        return 1;
    }
    const int B = hdr.B;
    const int K = hdr.K;
    const int V_local = hdr.V_local;

    std::vector<uint16_t> h_x_norm(static_cast<size_t>(B) * kNSlots * kDIn);
    std::vector<float>    h_base_logits(static_cast<size_t>(B) * kNSlots * V_local);
    std::vector<int32_t>  h_prev_toks(static_cast<size_t>(B) * K);      // real vocab IDs for mk_embed
    std::vector<int32_t>  h_prev_emb_idx(static_cast<size_t>(B) * K);   // compacted row IDs for h_embed_sub
    std::vector<uint16_t> h_embed_sub(static_cast<size_t>(hdr.n_embed_rows) * kDIn);

    // PyTorch BF16 reference outputs
    std::vector<float>   ref_bf_q(static_cast<size_t>(B) * K * kDMk);
    std::vector<float>   ref_bf_bs(static_cast<size_t>(B) * K);
    std::vector<float>   ref_bf_conf(static_cast<size_t>(B) * K);
    std::vector<float>   ref_bf_logits(static_cast<size_t>(B) * K * V_local);
    std::vector<int32_t> ref_bf_top1(static_cast<size_t>(B) * K);

    // PyTorch INT8 reference outputs
    std::vector<float>   ref_i8_q(static_cast<size_t>(B) * K * kDMk);
    std::vector<float>   ref_i8_bs(static_cast<size_t>(B) * K);
    std::vector<float>   ref_i8_conf(static_cast<size_t>(B) * K);
    std::vector<float>   ref_i8_logits(static_cast<size_t>(B) * K * V_local);
    std::vector<int32_t> ref_i8_top1(static_cast<size_t>(B) * K);

    auto read_vec = [&](auto& v) {
        f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(v[0])));
    };
    read_vec(h_x_norm);
    read_vec(h_base_logits);
    read_vec(h_prev_toks);
    read_vec(h_prev_emb_idx);
    read_vec(h_embed_sub);
    read_vec(ref_bf_q);
    read_vec(ref_bf_bs);
    read_vec(ref_bf_conf);
    read_vec(ref_bf_logits);
    read_vec(ref_bf_top1);
    read_vec(ref_i8_q);
    read_vec(ref_i8_bs);
    read_vec(ref_i8_conf);
    read_vec(ref_i8_logits);
    read_vec(ref_i8_top1);
    if (!f) {
        std::fprintf(stderr, "Truncated fixture file\n");
        return 1;
    }

    // Build a small [V_full, 5120] sparse-populated or remapped test?
    // Wait: launch_step indexes BOTH d_mk_embed[prev_tok] AND d_embed_weight[prev_tok] with the SAME prev_tok!
    // So we compact BOTH d_mk_embed_sub and d_embed_sub by h_prev_emb_idx!
    std::vector<uint16_t> h_mk_embed_sub(static_cast<size_t>(hdr.n_embed_rows) * kDMk, 0u);
    for (int b = 0; b < B; ++b) {
        for (int j = 0; j < K; ++j) {
            const int tok = h_prev_toks[static_cast<size_t>(b) * K + j];
            const int cid = h_prev_emb_idx[static_cast<size_t>(b) * K + j];
            if (tok >= 0 && tok < mk_embed_rows && cid >= 0 && cid < hdr.n_embed_rows) {
                std::memcpy(h_mk_embed_sub.data() + static_cast<size_t>(cid) * kDMk,
                            h_mk_embed.data() + static_cast<size_t>(tok) * kDMk,
                            kDMk * sizeof(uint16_t));
            }
        }
    }

    // 3. Upload test inputs + sharded mk_head [V_local, 320] to GPU
    __nv_bfloat16 *d_x_norm = nullptr, *d_mk_emb_sub = nullptr, *d_mk_head = nullptr, *d_emb_sub = nullptr;
    float *d_base_logits = nullptr, *d_draft_logits_out = nullptr, *d_conf = nullptr;
    int32_t *d_prev_step = nullptr, *d_part_id = nullptr;
    double *d_part_s = nullptr;
    ds41::runtime::dspark_int8::DsparkStepOut* d_pack = nullptr;
    uint64_t *d_seeds = nullptr, *d_pos = nullptr;
    float *d_temps = nullptr;

    check_cuda(cudaMalloc(&d_x_norm, h_x_norm.size() * sizeof(uint16_t)), "x_norm");
    check_cuda(cudaMalloc(&d_mk_emb_sub, h_mk_embed_sub.size() * sizeof(uint16_t)), "mk_emb_sub");
    check_cuda(cudaMalloc(&d_mk_head, static_cast<size_t>(V_local) * kDMk * sizeof(uint16_t)), "mk_head");
    check_cuda(cudaMalloc(&d_emb_sub, h_embed_sub.size() * sizeof(uint16_t)), "emb_sub");
    check_cuda(cudaMalloc(&d_base_logits, h_base_logits.size() * sizeof(float)), "base_logits");
    check_cuda(cudaMalloc(&d_draft_logits_out, static_cast<size_t>(B) * K * V_local * sizeof(float)), "draft_out");
    check_cuda(cudaMalloc(&d_conf, static_cast<size_t>(B) * sizeof(float)), "conf");
    check_cuda(cudaMalloc(&d_prev_step, static_cast<size_t>(B) * sizeof(int32_t)), "prev_step");
    check_cuda(cudaMalloc(&d_part_s, static_cast<size_t>(B) * 64 * sizeof(double)), "part_s");
    check_cuda(cudaMalloc(&d_part_id, static_cast<size_t>(B) * 64 * sizeof(int32_t)), "part_id");
    check_cuda(cudaMalloc(&d_pack, static_cast<size_t>(B) * K * sizeof(ds41::runtime::dspark_int8::DsparkStepOut)), "pack");
    check_cuda(cudaMalloc(&d_seeds, static_cast<size_t>(B) * sizeof(uint64_t)), "seeds");
    check_cuda(cudaMalloc(&d_pos, static_cast<size_t>(B) * sizeof(uint64_t)), "pos");
    check_cuda(cudaMalloc(&d_temps, static_cast<size_t>(B) * sizeof(float)), "temps");

    check_cuda(cudaMemcpy(d_x_norm, h_x_norm.data(), h_x_norm.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "H2D x");
    check_cuda(cudaMemcpy(d_mk_emb_sub, h_mk_embed_sub.data(), h_mk_embed_sub.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "H2D mke");
    check_cuda(cudaMemcpy(d_mk_head, h_mk_head.data() + static_cast<size_t>(hdr.vocab_off) * kDMk,
                          static_cast<size_t>(V_local) * kDMk * sizeof(uint16_t), cudaMemcpyHostToDevice), "H2D mkh");
    check_cuda(cudaMemcpy(d_emb_sub, h_embed_sub.data(), h_embed_sub.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "H2D emb");
    check_cuda(cudaMemcpy(d_base_logits, h_base_logits.data(), h_base_logits.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D bl");
    check_cuda(cudaMemset(d_seeds, 0, static_cast<size_t>(B) * sizeof(uint64_t)), "z seeds");
    check_cuda(cudaMemset(d_pos, 0, static_cast<size_t>(B) * sizeof(uint64_t)), "z pos");
    check_cuda(cudaMemset(d_temps, 0, static_cast<size_t>(B) * sizeof(float)), "z temps");

    cudaStream_t stream = nullptr;
    check_cuda(cudaStreamCreate(&stream), "stream");

    DeviceRefinerScratch rs{};
    std::string err;
    if (!alloc_refiner_scratch(rs, B, &err)) {
        std::fprintf(stderr, "alloc_refiner_scratch failed: %s\n", err.c_str());
        return 1;
    }

    int sm_count = 48;
    cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, 0);
    const int n_ctas = std::min(64, std::max(1, sm_count));

    auto run_parity_check = [&](bool use_int8,
                                const std::vector<float>& ref_q,
                                const std::vector<float>& ref_bs,
                                const std::vector<float>& ref_conf,
                                const std::vector<float>& ref_logits,
                                const std::vector<int32_t>& ref_top1,
                                float max_q_tol, float max_logit_tol, float max_conf_tol) -> bool {
        DeviceRefinerWeights rw{};
        const auto t0 = std::chrono::steady_clock::now();
        if (!upload_refiner_weights(raw_pack, use_int8, 0.0f, rw, &err)) {
            std::fprintf(stderr, "upload_refiner_weights failed: %s\n", err.c_str());
            return false;
        }
        const double load_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();

        std::printf("\n--- Parity Check (%s) | slab=%.2f MB | load+quant=%.2f ms | ls[0]=%.4f ---\n",
                    use_int8 ? "INT8" : "BF16",
                    static_cast<double>(rw.mat_slab_bytes) / 1e6, load_ms, rw.h_logit_scale[0]);

        // Run parity for BOTH bc=1 (individually) AND bc=B (16 batched) to verify BC_TILE=1 & BC_TILE=8!
        for (int mode_bc : {1, B}) {
            const int n_chunks = B / mode_bc;
            float max_q_diff = 0.0f, max_bs_diff = 0.0f, max_cf_diff = 0.0f, max_l_diff = 0.0f;
            int top1_match = 0, top1_tot = 0;

            std::vector<uint16_t> h_q(static_cast<size_t>(mode_bc) * kDMk);
            std::vector<float> h_bs(static_cast<size_t>(mode_bc));
            std::vector<float> h_cf(static_cast<size_t>(mode_bc));
            std::vector<float> h_l_all(static_cast<size_t>(mode_bc) * K * V_local);
            std::vector<ds41::runtime::dspark_int8::DsparkStepOut> h_pack(static_cast<size_t>(mode_bc) * K);

            for (int c = 0; c < n_chunks; ++c) {
                const int b0 = c * mode_bc;
                launch_precompute_ctx(rw, rs, d_x_norm + static_cast<size_t>(b0 * kNSlots) * kDIn, mode_bc, stream);
                for (int j = 0; j < K; ++j) {
                    std::vector<int32_t> h_pt(static_cast<size_t>(mode_bc));
                    for (int bi = 0; bi < mode_bc; ++bi) {
                        h_pt[static_cast<size_t>(bi)] = h_prev_emb_idx[static_cast<size_t>(b0 + bi) * K + j];
                    }
                    check_cuda(cudaMemcpyAsync(d_prev_step, h_pt.data(), static_cast<size_t>(mode_bc) * sizeof(int32_t),
                                               cudaMemcpyHostToDevice, stream), "H2D pt");
                    launch_step(rw, rs, d_prev_step, d_mk_emb_sub, hdr.n_embed_rows,
                                d_emb_sub, hdr.n_embed_rows, d_conf, mode_bc, j, stream);

                    const int j_base = (j < 5) ? j : 4;
                    ds41::runtime::dspark_int8::launch_dspark_markov_argmax_batched(
                        d_base_logits + static_cast<size_t>(b0 * kNSlots) * V_local,
                        rs.d_trivial_idx, rs.d_q_bf16, mode_bc,
                        d_mk_head, V_local, d_seeds, d_pos, d_temps, 0.0,
                        d_part_s, d_part_id, mode_bc, K, j, V_local, hdr.vocab_off, kDMk, n_ctas, stream,
                        d_draft_logits_out, 1.0f, rw.h_logit_scale[j], 5, j_base, rs.d_bs_scaled);
                    ds41::runtime::dspark_int8::dspark_argmax_final_pack_kernel<><<<mode_bc, 64, 0, stream>>>(
                        d_part_s, d_part_id, d_conf, d_pack, nullptr, mode_bc, n_ctas, j * mode_bc);

                    check_cuda(cudaMemcpyAsync(h_q.data(), rs.d_q_bf16, h_q.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream), "D2H q");
                    check_cuda(cudaMemcpyAsync(h_bs.data(), rs.d_bs_scaled, h_bs.size() * sizeof(float), cudaMemcpyDeviceToHost, stream), "D2H bs");
                    check_cuda(cudaMemcpyAsync(h_cf.data(), d_conf, h_cf.size() * sizeof(float), cudaMemcpyDeviceToHost, stream), "D2H cf");
                    check_cuda(cudaStreamSynchronize(stream), "sync step");

                    for (int bi = 0; bi < mode_bc; ++bi) {
                        const int gb = b0 + bi;
                        max_bs_diff = std::max(max_bs_diff, std::fabs(h_bs[bi] - ref_bs[static_cast<size_t>(gb) * K + j]));
                        max_cf_diff = std::max(max_cf_diff, std::fabs(h_cf[bi] - ref_conf[static_cast<size_t>(gb) * K + j]));
                        for (int d = 0; d < kDMk; ++d) {
                            const float qv = bf16_to_f32(h_q[static_cast<size_t>(bi) * kDMk + d]);
                            const float rv = ref_q[(static_cast<size_t>(gb) * K + j) * kDMk + d];
                            max_q_diff = std::max(max_q_diff, std::fabs(qv - rv));
                        }
                    }
                }
                check_cuda(cudaMemcpyAsync(h_l_all.data(), d_draft_logits_out, h_l_all.size() * sizeof(float), cudaMemcpyDeviceToHost, stream), "D2H logits");
                check_cuda(cudaMemcpyAsync(h_pack.data(), d_pack, h_pack.size() * sizeof(ds41::runtime::dspark_int8::DsparkStepOut), cudaMemcpyDeviceToHost, stream), "D2H pack");
                check_cuda(cudaStreamSynchronize(stream), "sync chunk");

                for (int bi = 0; bi < mode_bc; ++bi) {
                    const int gb = b0 + bi;
                    for (int j = 0; j < K; ++j) {
                        const auto& pk = h_pack[static_cast<size_t>(j) * mode_bc + bi];
                        if (pk.token_id == ref_top1[static_cast<size_t>(gb) * K + j]) ++top1_match;
                        ++top1_tot;
                        const float* gl = h_l_all.data() + (static_cast<size_t>(bi) * K + j) * V_local;
                        const float* rl = ref_logits.data() + (static_cast<size_t>(gb) * K + j) * V_local;
                        for (int v = 0; v < V_local; ++v) {
                            max_l_diff = std::max(max_l_diff, std::fabs(gl[v] - rl[v]));
                        }
                    }
                }
            }
            std::printf("  [bc=%2d] max_abs_diff: q=%.6f bs_sc=%.6f conf=%.6f logits=%.6f | top1=%d/%d (%.2f%%)\n",
                        mode_bc, max_q_diff, max_bs_diff, max_cf_diff, max_l_diff,
                        top1_match, top1_tot, 100.0 * top1_match / std::max(1, top1_tot));
            if (max_q_diff > max_q_tol || max_l_diff > max_logit_tol || max_cf_diff > max_conf_tol || top1_match != top1_tot) {
                std::fprintf(stderr, "PARITY FAIL (%s, bc=%d)\n", use_int8 ? "INT8" : "BF16", mode_bc);
                free_refiner_weights(rw);
                return false;
            }
        }

        // Benchmark latency on this mode!
        std::vector<int32_t> h_pt0(static_cast<size_t>(B));
        for (int b = 0; b < B; ++b) h_pt0[b] = h_prev_emb_idx[static_cast<size_t>(b) * K];
        check_cuda(cudaMemcpy(d_prev_step, h_pt0.data(), h_pt0.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "H2D pt0");
        benchmark_mode(use_int8 ? "INT8" : "BF16", rw, rs, d_x_norm,
                       d_mk_emb_sub, hdr.n_embed_rows, d_mk_head, V_local,
                       d_emb_sub, hdr.n_embed_rows, d_base_logits, d_prev_step, V_local, stream);

        free_refiner_weights(rw);
        return true;
    };

    bool ok = true;
    // BF16 vs PyTorch BF16: tight parity (< 2e-2 logits, < 1e-2 q, < 1e-3 conf, 100% top-1!)
    ok &= run_parity_check(/*use_int8=*/false, ref_bf_q, ref_bf_bs, ref_bf_conf, ref_bf_logits, ref_bf_top1,
                           1e-2f, 2e-2f, 1e-3f);
    // INT8 vs PyTorch INT8: exact INT8 parity (<= 1 BF16 ULP flip on q_j -> < 5e-2 logits, < 1e-3 conf, 100% top-1!)
    ok &= run_parity_check(/*use_int8=*/true,  ref_i8_q, ref_i8_bs, ref_i8_conf, ref_i8_logits, ref_i8_top1,
                           1.6e-2f, 5e-2f, 1e-3f);

    // Also report INT8 vs BF16 cross-parity on PyTorch references!
    int cross_top1 = 0;
    float max_cross_cf = 0.0f;
    for (int i = 0; i < B * K; ++i) {
        if (ref_i8_top1[i] == ref_bf_top1[i]) ++cross_top1;
        max_cross_cf = std::max(max_cross_cf, std::fabs(ref_i8_conf[i] - ref_bf_conf[i]));
    }
    std::printf("\n[INT8 vs BF16 Cross-Parity] top1_agree=%d/%d (%.2f%%), max_conf_diff=%.6f\n",
                cross_top1, B * K, 100.0 * cross_top1 / (B * K), max_cross_cf);

    free_refiner_scratch(rs);
    cudaStreamDestroy(stream);
    cudaFree(d_x_norm);
    cudaFree(d_mk_emb_sub);
    cudaFree(d_mk_head);
    cudaFree(d_emb_sub);
    cudaFree(d_base_logits);
    cudaFree(d_draft_logits_out);
    cudaFree(d_conf);
    cudaFree(d_prev_step);
    cudaFree(d_part_s);
    cudaFree(d_part_id);
    cudaFree(d_pack);
    cudaFree(d_seeds);
    cudaFree(d_pos);
    cudaFree(d_temps);

    if (ok) {
        std::printf("\nPASS: test_causal_refiner_gpu\n");
        return 0;
    }
    return 1;
}
