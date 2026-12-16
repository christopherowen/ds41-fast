// src/engine/08_gpu_workspace.cuh — Bringup GpuWorkspace fallback for no-pack unit tests
#ifndef DS41_ENGINE_TU
#error "src/engine/08_gpu_workspace.cuh must only be included from src/ds41_engine.cu"
#endif

// ============================================================================
// Bringup GpuWorkspace Fallback (preserved intact for no-pack unit tests!)
// ============================================================================
struct GpuWorkspace {
    static constexpr int kNumGraphBuckets = 11;
    static constexpr int kGraphBuckets[11] = {1, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64};

    cudaStream_t stream = nullptr;
    float* d_x = nullptr;
    float* d_xnorm = nullptr;
    __nv_bfloat16* d_norm_w = nullptr;
    float* d_mhc_in = nullptr;
    float* d_mhc_out = nullptr;
    float* d_raw_scores = nullptr;
    float* d_gate_bias = nullptr;
    int32_t* d_eids = nullptr;
    float* d_rw = nullptr;
    float* d_act = nullptr;
    float* d_dn = nullptr;
    float* d_out = nullptr;
    uint8_t* d_w1 = nullptr;
    uint8_t* d_w3 = nullptr;
    uint8_t* d_w2 = nullptr;
    uint8_t* d_s1b = nullptr;
    uint8_t* d_s3b = nullptr;
    uint8_t* d_s2b = nullptr;
    uint32_t* d_s1o = nullptr;
    uint32_t* d_s3o = nullptr;
    uint32_t* d_s2o = nullptr;
    uint8_t* d_xf8 = nullptr;
    uint8_t* d_xs = nullptr;
    uint8_t* d_af8 = nullptr;
    uint8_t* d_as = nullptr;
    int32_t* d_ae = nullptr;
    int32_t* d_offs = nullptr;
    int32_t* d_rows = nullptr;
    float* d_pair_rw = nullptr;
    int32_t* d_tok_to_pairs = nullptr;
    int32_t* d_active_m = nullptr;
    int32_t* h_active_m = nullptr;
    cudaGraphExec_t bucket_graphs[kNumGraphBuckets]{};
    int weight_slab_experts = 6;
    bool initialized = false;

    GpuWorkspace() = default;
    ~GpuWorkspace() { destroy(); }
    GpuWorkspace(const GpuWorkspace&) = delete;
    GpuWorkspace& operator=(const GpuWorkspace&) = delete;

    static int select_bucket_index(int M) noexcept {
        for (int i = 0; i < kNumGraphBuckets; ++i) {
            if (M <= kGraphBuckets[i]) return i;
        }
        return -1;
    }

    bool init(const ds41::pack::PackVmmLoader* pack_loader) {
        if (initialized) destroy();
        auto fail = [&]() -> bool {
            destroy();
            return false;
        };
        if (cudaStreamCreate(&stream) != cudaSuccess) return fail();
        const int H = ds41::kHiddenSize;
        const int I = ds41::kMoeInterPerRank;
        const int E = ds41::kNumRoutedExperts;
        const int K = ds41::kTopK;
        const int max_m = 64;
        const int max_pairs = max_m * K;
        const int max_active = E;
        weight_slab_experts = K;

        auto alloc = [](auto** p, size_t bytes) -> bool {
            if (cudaMalloc(reinterpret_cast<void**>(p), bytes) != cudaSuccess) return false;
            return cudaMemset(*p, 0, bytes) == cudaSuccess;
        };
        if (!alloc(&d_x, size_t(max_m) * H * sizeof(float))) return fail();
        if (!alloc(&d_xnorm, size_t(max_m) * H * sizeof(float))) return fail();
        if (!alloc(&d_norm_w, size_t(H) * sizeof(__nv_bfloat16))) return fail();
        if (!alloc(&d_mhc_in, size_t(max_m) * 16 * sizeof(float))) return fail();
        if (!alloc(&d_mhc_out, size_t(max_m) * 16 * sizeof(float))) return fail();
        if (!alloc(&d_raw_scores, size_t(max_m) * E * sizeof(float))) return fail();
        if (!alloc(&d_gate_bias, size_t(E) * sizeof(float))) return fail();
        if (!alloc(&d_eids, size_t(max_pairs) * sizeof(int32_t))) return fail();
        if (!alloc(&d_rw, size_t(max_pairs) * sizeof(float))) return fail();
        if (!alloc(&d_act, size_t(max_pairs) * I * sizeof(float))) return fail();
        if (!alloc(&d_dn, size_t(max_pairs) * H * sizeof(float))) return fail();
        if (!alloc(&d_out, size_t(max_m) * H * sizeof(float))) return fail();
        if (!alloc(&d_xf8, size_t(max_m) * H)) return fail();
        if (!alloc(&d_xs, size_t(max_m) * (H / 32))) return fail();
        if (!alloc(&d_af8, size_t(max_pairs) * I)) return fail();
        if (!alloc(&d_as, size_t(max_pairs) * (I / 32))) return fail();

        if (!alloc(&d_w1, size_t(weight_slab_experts) * I * (H / 2))) return fail();
        if (!alloc(&d_w3, size_t(weight_slab_experts) * I * (H / 2))) return fail();
        if (!alloc(&d_w2, size_t(weight_slab_experts) * H * (I / 2))) return fail();
        const size_t s1_row = 2 + (H / 32 + 7) / 8;
        const size_t s2_row = 2 + (I / 32 + 7) / 8;
        if (!alloc(&d_s1b, size_t(weight_slab_experts) * I * s1_row)) return fail();
        if (!alloc(&d_s3b, size_t(weight_slab_experts) * I * s1_row)) return fail();
        if (!alloc(&d_s2b, size_t(weight_slab_experts) * H * s2_row)) return fail();
        if (!alloc(&d_s1o, size_t(weight_slab_experts) * I * sizeof(uint32_t))) return fail();
        if (!alloc(&d_s3o, size_t(weight_slab_experts) * I * sizeof(uint32_t))) return fail();
        if (!alloc(&d_s2o, size_t(weight_slab_experts) * H * sizeof(uint32_t))) return fail();
        if (!alloc(&d_ae, size_t(max_active) * sizeof(int32_t))) return fail();
        if (!alloc(&d_offs, size_t(max_active + 1) * sizeof(int32_t))) return fail();
        if (!alloc(&d_rows, size_t(max_pairs) * sizeof(int32_t))) return fail();
        if (!alloc(&d_pair_rw, size_t(max_pairs) * sizeof(float))) return fail();
        if (!alloc(&d_tok_to_pairs, size_t(max_pairs) * sizeof(int32_t))) return fail();
        if (!alloc(&d_active_m, sizeof(int32_t))) return fail();
        if (cudaMallocHost(reinterpret_cast<void**>(&h_active_m), sizeof(int32_t)) != cudaSuccess) return fail();
        *h_active_m = 0;

        std::vector<uint32_t> s1o(size_t(weight_slab_experts) * I), s2o(size_t(weight_slab_experts) * H);
        std::vector<uint8_t> s1b(size_t(weight_slab_experts) * I * s1_row, 0u), s2b(size_t(weight_slab_experts) * H * s2_row, 0u);
        for (size_t r = 0; r < s1o.size(); ++r) {
            s1o[r] = static_cast<uint32_t>(r * s1_row);
            s1b[r * s1_row] = 1u; s1b[r * s1_row + 1] = 127u;
        }
        for (size_t r = 0; r < s2o.size(); ++r) {
            s2o[r] = static_cast<uint32_t>(r * s2_row);
            s2b[r * s2_row] = 1u; s2b[r * s2_row + 1] = 127u;
        }
        if (cudaMemcpy(d_s1o, s1o.data(), s1o.size() * sizeof(uint32_t), cudaMemcpyHostToDevice) != cudaSuccess) return fail();
        if (cudaMemcpy(d_s3o, s1o.data(), s1o.size() * sizeof(uint32_t), cudaMemcpyHostToDevice) != cudaSuccess) return fail();
        if (cudaMemcpy(d_s2o, s2o.data(), s2o.size() * sizeof(uint32_t), cudaMemcpyHostToDevice) != cudaSuccess) return fail();
        if (cudaMemcpy(d_s1b, s1b.data(), s1b.size(), cudaMemcpyHostToDevice) != cudaSuccess) return fail();
        if (cudaMemcpy(d_s3b, s1b.data(), s1b.size(), cudaMemcpyHostToDevice) != cudaSuccess) return fail();
        if (cudaMemcpy(d_s2b, s2b.data(), s2b.size(), cudaMemcpyHostToDevice) != cudaSuccess) return fail();

        if (pack_loader) {
            if (const auto* nw = pack_loader->find("norm.weight")) {
                if (nw->data_nbytes == size_t(H) * sizeof(__nv_bfloat16)) {
                    const uint8_t* ptr = pack_loader->tensor_data(nw);
                    if (!ptr || cudaMemcpy(d_norm_w, ptr, nw->data_nbytes, cudaMemcpyDefault) != cudaSuccess) {
                        return fail();
                    }
                }
            }
        }

        initialized = true;
        return true;
    }

    bool run_gpu_step_kernels(int M) {
        if (!initialized || M <= 0 || M > kGraphBuckets[kNumGraphBuckets - 1]) return false;
        const int bucket_idx = select_bucket_index(M);
        if (bucket_idx < 0) return false;

        const int bucket_m = kGraphBuckets[bucket_idx];
        const int H = ds41::kHiddenSize;
        const int I = ds41::kMoeInterPerRank;
        const int K = ds41::kTopK;
        const int max_active = std::min(bucket_m * K, ds41::kNumRoutedExperts);
        const int total_pairs = bucket_m * K;

        if (bucket_graphs[bucket_idx] == nullptr) {
            cudaGraph_t g = nullptr;
            if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) != cudaSuccess) return false;
            ds41::cuda::ds41_mhc_sinkhorn20_kernel<<<bucket_m, 16, 0, stream>>>(d_mhc_in, d_mhc_out, bucket_m);
            ds41::cuda::ds41_rmsnorm_bf16_kernel<<<bucket_m, 256, 0, stream>>>(d_x, d_norm_w, d_xnorm, H, ds41::kRmsNormEps);
            ds41::cuda::ds41_canonical_router_topk6_kernel<<<bucket_m, 32, 0, stream>>>(d_raw_scores, d_gate_bias, d_eids, d_rw, bucket_m);
            ds41::cuda::ds41_device_pack_routed_pairs_devm_kernel<<<1, 1, 0, stream>>>(
                d_eids, d_rw, bucket_m, d_active_m, K, max_active, weight_slab_experts,
                d_ae, d_offs, d_rows, d_pair_rw, d_tok_to_pairs);
            ds41::cuda::ds41_act_quant_mxfp8_kernel<<<(bucket_m * (H / 32) + 3) / 4, 128, 0, stream>>>(d_xnorm, d_xf8, d_xs, bucket_m, H);
            ds41::cuda::ds41_moe_blackwell_mxfp8_fp4_w1w3_swiglu_kernel<1><<<dim3((I + 31) / 32, max_active), 128, 0, stream>>>(
                d_xf8, d_xs, d_rows, d_offs, d_ae, d_w1, d_s1o, d_s1b, d_w3, d_s3o, d_s3b, d_act, H, I);
            ds41::cuda::ds41_act_quant_mxfp8_kernel<<<(total_pairs * (I / 32) + 3) / 4, 128, 0, stream>>>(d_act, d_af8, d_as, total_pairs, I);
            ds41::cuda::ds41_moe_blackwell_w2_smem_resident_kernel<1, 8, true><<<dim3((H + 255) / 256, max_active), 128, 0, stream>>>(
                d_af8, d_as, d_rows, d_pair_rw, d_offs, d_ae, d_w2, d_s2o, d_s2b, nullptr, nullptr, H, d_dn);
            ds41::cuda::ds41_moe_lockfree_gather_reduce_f32_kernel<<<dim3((H + 255) / 256, bucket_m), 256, 0, stream>>>(
                d_dn, d_tok_to_pairs, d_out, bucket_m, d_active_m, H, K);
            ds41_bound_padded_rows_kernel<<<bucket_m, 256, 0, stream>>>(d_out, d_active_m, bucket_m, H);
            if (cudaStreamEndCapture(stream, &g) != cudaSuccess) return false;
            cudaGraphExec_t exec = nullptr;
            if (cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0) != cudaSuccess) {
                cudaGraphDestroy(g);
                return false;
            }
            cudaGraphDestroy(g);
            bucket_graphs[bucket_idx] = exec;
        }

        *h_active_m = static_cast<int32_t>(M);
        if (cudaMemcpyAsync(d_active_m, h_active_m, sizeof(int32_t),
                            cudaMemcpyHostToDevice, stream) != cudaSuccess) {
            (void)cudaStreamSynchronize(stream);
            return false;
        }
        if (cudaGraphLaunch(bucket_graphs[bucket_idx], stream) != cudaSuccess) {
            (void)cudaStreamSynchronize(stream);
            return false;
        }
        return cudaStreamSynchronize(stream) == cudaSuccess;
    }

    void destroy() {
        if (stream) {
            (void)cudaStreamSynchronize(stream);
        }
        for (int i = 0; i < kNumGraphBuckets; ++i) {
            if (bucket_graphs[i]) {
                cudaGraphExecDestroy(bucket_graphs[i]);
                bucket_graphs[i] = nullptr;
            }
        }
        if (h_active_m) { cudaFreeHost(h_active_m); h_active_m = nullptr; }
        auto freep = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        freep(d_active_m);
        freep(d_x); freep(d_xnorm); freep(d_norm_w); freep(d_mhc_in); freep(d_mhc_out);
        freep(d_raw_scores); freep(d_gate_bias); freep(d_eids); freep(d_rw);
        freep(d_act); freep(d_dn); freep(d_out);
        freep(d_xf8); freep(d_xs); freep(d_af8); freep(d_as);
        freep(d_w1); freep(d_w3); freep(d_w2);
        freep(d_s1b); freep(d_s3b); freep(d_s2b);
        freep(d_s1o); freep(d_s3o); freep(d_s2o);
        freep(d_ae); freep(d_offs); freep(d_rows);
        freep(d_pair_rw); freep(d_tok_to_pairs);
        if (stream) { cudaStreamDestroy(stream); stream = nullptr; }
        initialized = false;
    }
};

