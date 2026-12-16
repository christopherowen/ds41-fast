// Synthetic GB10 graph replay. No NIC, model pack or remote processes.
#include "ds41_decode_ar_overlap.hpp"
#include "ds41_decode_fused.cuh"
#include "ds41_dspark_fast_body.cuh"
#include <cassert>
#include <initializer_list>
#include <vector>

using namespace ds41;
using namespace ds41::comm;

#define CUDA_OK(call) do { cudaError_t e = (call); if (e != cudaSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(e)); std::exit(1); } } while (0)

template<class T>
struct Device {
    T* p{};
    explicit Device(size_t n = 1) {
        CUDA_OK(cudaMalloc(&p, n * sizeof(T)));
        CUDA_OK(cudaMemset(p, 0, n * sizeof(T)));
        CUDA_OK(cudaStreamSynchronize(nullptr));
    }
    Device(const Device&) = delete;
    ~Device() { CUDA_OK(cudaFree(p)); }
    void put(const T* src, size_t n = 1) {
        CUDA_OK(cudaMemcpy(p, src, n * sizeof(T), cudaMemcpyHostToDevice));
        CUDA_OK(cudaStreamSynchronize(nullptr));
    }
    T get() const {
        T t{};
        CUDA_OK(cudaMemcpy(&t, p, sizeof(T), cudaMemcpyDeviceToHost));
        return t;
    }
};

template<class Launch, class Before, class After>
void replay(cudaStream_t s, Launch launch, Before before, After after) {
    cudaGraph_t graph{};
    cudaGraphExec_t exec{};
    CUDA_OK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
    launch();
    CUDA_OK(cudaGetLastError());
    CUDA_OK(cudaStreamEndCapture(s, &graph));
    CUDA_OK(cudaGraphInstantiate(&exec, graph, 0));
    for (int i = 0; i < 6; ++i) {
        before(i);
        CUDA_OK(cudaGraphLaunch(exec, s));
        CUDA_OK(cudaStreamSynchronize(s));
        after(i);
    }
    CUDA_OK(cudaGraphExecDestroy(exec));
    CUDA_OK(cudaGraphDestroy(graph));
}

void test_meta(cudaStream_t s) {
    using namespace dspark_p17f;
    DsparkCoalescedMetaSlab* h = nullptr;
    CUDA_OK(cudaMallocHost(&h, sizeof(*h)));
    Device<DsparkCoalescedMetaSlab> d;
    Device<int32_t> ids(5), commits(8);
    replay(s, [&] {
        CUDA_OK(cudaMemcpyAsync(d.p, h, sizeof(*h), cudaMemcpyHostToDevice, s));
        dspark_unpack_meta_slab_kernel<><<<1, 256, 0, s>>>(d.p, nullptr, nullptr, nullptr,
            ids.p, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, commits.p, nullptr, 1, 5, 8);
    }, [&](int i) {
        *h = {};
        for (int j = 0; j < 5; ++j) h->draft_ids[j] = 31*i+j;
        for (int j = 0; j < 8; ++j) h->commit_slots[j] = j <= i ? i : -1;
    }, [&](int) {
        int32_t x[8];
        CUDA_OK(cudaMemcpy(x, ids.p, 5*sizeof(int32_t), cudaMemcpyDeviceToHost));
        assert(!std::memcmp(x, h->draft_ids, 5*sizeof(int32_t)));
        CUDA_OK(cudaMemcpy(x, commits.p, sizeof(x), cudaMemcpyDeviceToHost));
        assert(!std::memcmp(x, h->commit_slots, sizeof(x)));
    });
    CUDA_OK(cudaFreeHost(h));
}

__global__ void publish_ag(GpuDirectRingControl* ctrl, GpuRingDevState* ds, int n) {
    ds41_ring_signal_ready_device(ctrl, GpuDirectRingOp::ALLGATHER_BF16_1HOP,
                                  n, 2, kRingFlagDefault | kRingLocalPdlConsumer, ds);
}

// Compare the first two identical rows in every tensor at all batch sizes.
void compare_prefix(std::vector<uint8_t>& baseline, const std::vector<uint8_t>& result,
                    int m, std::initializer_list<int> strides) {
    std::vector<uint8_t> prefix;
    size_t off = 0;
    for (int stride : strides) {
        prefix.insert(prefix.end(), result.begin()+off, result.begin()+off+2*stride);
        off += m*stride;
    }
    assert(off == result.size());
    if (baseline.empty()) baseline = prefix;
    assert(prefix == baseline);
}

void test_qkv(cudaStream_t s, int m, std::vector<uint8_t>& baseline) {
    const int n = 448*m, q = kQLoraRank*m, k = kHeadDim*m;
    Device<GpuDirectRingControl> ctrl;
    Device<GpuRingDevState> ds;
    Device<__nv_bfloat16> ag(4*n), qw(kQLoraRank), kw(kHeadDim), qr(q), kv(k);
    Device<uint64_t> row(p38a::Stride);
    Device<uint8_t> act(q), scales(q/32);
    Device<int32_t> pos(m);
    Device<float> freq(32);
    std::vector<__nv_bfloat16> data(4*n);
    for (int r = 0; r < 4; ++r) {
        for (int j = 0; j < 320*m; ++j)
            data[r*n+j] = __float2bfloat16(((j*19+r*17)%113-55)/64.f);
        for (int j = 0; j < 128*m; ++j)
            data[r*n+320*m+j] = __float2bfloat16(((j*13+r*11)%97-45)/64.f);
    }
    ag.put(data.data(), data.size());
    std::vector<__nv_bfloat16> weights(kQLoraRank);
    for (int j = 0; j < kQLoraRank; ++j) weights[j] = __float2bfloat16((j%65+32)/64.f);
    qw.put(weights.data(), kQLoraRank);
    kw.put(weights.data()+7, kHeadDim);
    std::vector<int32_t> positions(m);
    for (int j = 0; j < m; ++j) positions[j] = 100+j;
    pos.put(positions.data(), m);
    std::vector<float> f(32, .03f);
    freq.put(f.data(), 32);
    auto post = [&](bool direct) {
        decode_fused::launch_fused_qkv_post_norms_p12(direct ? nullptr : ag.p, qr.p, kv.p,
            qw.p, pack::DTYPE_BF16, kw.p, pack::DTYPE_BF16, pos.p, freq.p, act.p, scales.p,
            m, kRmsNormEps, s, direct ? 1 : 0, direct ? ctrl.p : nullptr, direct ? ds.p : nullptr);
    };
    auto read = [&] {
        std::vector<uint8_t> bytes(2*q + 2*k + q + q/32);
        CUDA_OK(cudaMemcpy(bytes.data(), qr.p, 2*q, cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(bytes.data()+2*q, kv.p, 2*k, cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(bytes.data()+2*q+2*k, act.p, q, cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(bytes.data()+3*q+2*k, scales.p, q/32, cudaMemcpyDeviceToHost));
        return bytes;
    };
    post(false);
    CUDA_OK(cudaStreamSynchronize(s));
    const auto reference = read();
    compare_prefix(baseline, reference, m, {2*kQLoraRank, 2*kHeadDim, kQLoraRank, kQLoraRank/32});
    replay(s, [&] {
        publish_ag<<<1,1,0,s>>>(ctrl.p, ds.p, n);
        ds41_ring_wait_peer_flags_1thread_kernel<<<1,32,0,s>>>(ctrl.p, 2*n, 100000, 0, ds.p);
        post(true);
        p38a::qkv_norm_done_kernel<<<1,1,0,s>>>(row.p, ds.p);
    }, [&](int i) {
        GpuDirectRingControl host{};
        GpuRingDevState state{};
        const auto slot = ring_slot_index(i+1);
        state.self_rank = i%4;
        state.gpu_seq_counter = i;
        state.profile_decode_wait = state.direct_mr_enabled = 1;
        state.tx_buf[slot] = reinterpret_cast<uint8_t*>(ag.p + state.self_rank*n);
        for (int j = 0; j < 3; ++j) {
            host.slots[slot].peer_rx_flag[j][0].seq = i+1;
            state.rx_buf[slot][j] = reinterpret_cast<uint8_t*>(ag.p + ring_peer_rank(state.self_rank, j)*n);
        }
        ctrl.put(&host);
        ds.put(&state);
        CUDA_OK(cudaMemsetAsync(qr.p, 0xa5, 2*q, s));
        CUDA_OK(cudaMemsetAsync(kv.p, 0xa5, 2*k, s));
        CUDA_OK(cudaMemsetAsync(act.p, 0xa5, q, s));
        CUDA_OK(cudaMemsetAsync(scales.p, 0xa5, q/32, s));
    }, [&](int i) {
        const auto slot = ring_slot_index(i+1);
        const auto state = ds.get();
        assert(!state.fault_cached && (state.slot_flags[slot] & kRingLocalPdlConsumer));
        assert(ctrl.get().slots[slot].flags == kRingFlagDefault);
        uint64_t marks[p38a::Stride];
        CUDA_OK(cudaMemcpy(marks, row.p, sizeof(marks), cudaMemcpyDeviceToHost));
        assert(marks[p38a::QPoll] && marks[p38a::QPoll] <= marks[p38a::QDone] &&
               marks[p38a::QDone] <= marks[p38a::QNorm]);
        assert(read() == reference);
    });
}

void test_ar(cudaStream_t s, int m, std::vector<uint8_t>& baseline) {
    using namespace pdl_epilogue;
    constexpr int H = kHiddenSize;
    const int n = m*H;
    Device<GpuDirectRingControl> ctrl;
    Device<GpuRingDevState> ds;
    Device<PdlEpilogueScratch> scratch;
    Device<__nv_bfloat16> h4(4*n), norm(H), out(4*n), x(n), quarters(n);
    Device<float> src(4*n), post(4*m), comb(16*m), mix(4*m), rs(m);
    Device<uint8_t> act(n), scales(n/32);
    Device<uint64_t> marks(4);
    std::vector<float> fp(4*n);
    std::vector<__nv_bfloat16> bf(n), ones(H, __float2bfloat16(1.0f));
    for (int j = 0; j < n; ++j) {
        for (int r = 0; r < 4; ++r) fp[r*n+j] = ((j*13+r*7)%89-44) / 123.f;
        bf[j] = __float2bfloat16((fp[j] + fp[n+j]) + (fp[2*n+j] + fp[3*n+j]));
    }
    src.put(fp.data(), fp.size());
    quarters.put(bf.data(), n);
    norm.put(ones.data(), H);
    std::vector<float> coeff(4*m, .5f);
    post.put(coeff.data(), coeff.size());
    mix.put(coeff.data(), coeff.size());

    std::vector<uint8_t> reference;
    for (bool rsag : {false, true}) {
        GpuDirectRingControl host{};
        GpuRingDevState state{};
        state.profile_decode_wait = state.direct_mr_enabled = state.rsbal_enabled = 1;
        state.rx_capacity_bytes = kRingSlotRxBytes;
        state.rsbal_min_bytes = kGpuDirectRingRsbalMinBytes;
        uint64_t prev = 0;
        replay(s, [&] {
            if (rsag) {
                ds41_ring_wait_bf16ag_1thread_kernel<<<1, 256, 0, s>>>(
                    ctrl.p, n, 100000, 0, ds.p, norm.p, H*2);
                CUDA_OK(launch_ring_unpack_bf16ag_fused_mhc_epilogue(true, ctrl.p, ds.p, 0,
                    h4.p, post.p, comb.p, mix.p, norm.p, out.p, rs.p, x.p,
                    act.p, scales.p, scratch.p, m, H, kRmsNormEps, s));
            } else {
                ds41_ring_wait_peer_flags_1thread_kernel<<<1, 32, 0, s>>>(ctrl.p, n*4, 100000, 0, ds.p);
                CUDA_OK(launch_ring_reduce4_f32_fused_mhc_epilogue(true, ctrl.p, ds.p, 0, nullptr,
                    h4.p, post.p, comb.p, mix.p, norm.p, out.p, rs.p, x.p,
                    act.p, scales.p, scratch.p, m, H, kRmsNormEps, s));
            }
            p38a::end_kernel<<<1,1,0,s>>>(marks.p, marks.p+1, ds.p);
        }, [&](int i) {
            const auto seq = state.gpu_seq_counter = i + 1;
            const auto slot = ring_slot_index(seq);
            state.self_rank = i % 4;
            state.slot_op[slot] = static_cast<uint32_t>(rsag ? GpuDirectRingOp::RS_F32_AG_BF16_2ROUND
                                                             : GpuDirectRingOp::ALLREDUCE_F32_1HOP);
            state.slot_flags[slot] = kRingFlagDefault | ((i & 1) ? kRingLocalPdlConsumer : 0u);
            state.tx_buf[slot] = reinterpret_cast<uint8_t*>(src.p + state.self_rank*n);
            state.aux_buf[slot] = reinterpret_cast<uint8_t*>(quarters.p + state.self_rank*n/4);
            host.slots[slot].local_aux_ready_seq = seq;
            for (int k = 0; k < 3; ++k) {
                const int r = ring_peer_rank(state.self_rank, k);
                state.rx_buf[slot][k] = rsag ? reinterpret_cast<uint8_t*>(quarters.p + r*n/4)
                                             : reinterpret_cast<uint8_t*>(src.p + r*n);
                for (auto& f : host.slots[slot].peer_rx_flag[k]) f.seq = seq;
            }
            ctrl.put(&host);
            ds.put(&state);
            CUDA_OK(cudaMemsetAsync(out.p, 0xa5+i, 4*n*sizeof(__nv_bfloat16), s));
        }, [&](int) {
            uint64_t t[4];
            CUDA_OK(cudaMemcpy(t, marks.p, sizeof(t), cudaMemcpyDeviceToHost));
            assert(prev < t[1] && t[1] <= t[2] && t[2] <= t[0]);
            assert(t[3] == state.slot_op[ring_slot_index(state.gpu_seq_counter)]);
            prev = t[0];
            assert(!ds.get().fault_cached);
            std::vector<uint8_t> result;
            auto append = [&](const void* ptr, size_t bytes) {
                const size_t off = result.size();
                result.resize(off + bytes);
                CUDA_OK(cudaMemcpy(result.data()+off, ptr, bytes, cudaMemcpyDeviceToHost));
            };
            append(out.p, 8*n);
            append(rs.p, 4*m);
            append(x.p, 2*n);
            append(act.p, n);
            append(scales.p, n/32);
            if (reference.empty()) reference = result;
            assert(result == reference);
        });
    }
    compare_prefix(baseline, reference, m, {8*H, 4, 2*H, H, H/32});
    // Withhold the second rail. A successful first-rail acquire cannot complete this wait.
    GpuDirectRingControl host{};
    GpuRingDevState state{};
    state.gpu_seq_counter = state.direct_mr_enabled = 1;
    state.slot_flags[0] = kRingFlagForceDualRail;
    state.slot_op[0] = static_cast<uint32_t>(GpuDirectRingOp::ALLREDUCE_F32_1HOP);
    for (auto& peer : host.slots[0].peer_rx_flag) peer[0].seq = 1;
    ctrl.put(&host);
    ds.put(&state);
    ds41_ring_wait_peer_flags_1thread_kernel<<<1, 32, 0, s>>>(ctrl.p, n*4, 64, 0, ds.p);
    CUDA_OK(cudaStreamSynchronize(s));
    assert(ds.get().fault_cached && (ctrl.get().fault == kRingStatusTimeout));
}

int main() {
    cudaStream_t s{};
    CUDA_OK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    test_meta(s);
    std::vector<uint8_t> qkv, ar;
    for (int m : {2, 6, 8}) {
        test_qkv(s, m, qkv);
        test_ar(s, m, ar);
    }
    CUDA_OK(cudaStreamDestroy(s));
    std::puts("PASS p38a metadata replay, QKV and one-hop/RSAG mHC parity, PDL and timeout");
}
