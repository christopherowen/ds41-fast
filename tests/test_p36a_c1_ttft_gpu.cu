// make test-p36a-gpu on GB10. One layer, synthetic CSR, no pack or NIC.
// TX measurements stop at the Direct-MR producer doorbell.
#include "ds41_decode_moe_lpt.cuh"
#include "ds41_decode_fused.cuh"
#include "ds41_dspark_int8_head.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <type_traits>
#include <vector>

namespace {
using namespace ds41;
namespace lpt = ds41::decode_moe_lpt;
namespace draft = ds41::runtime::dspark_int8;
constexpr int H = kHiddenSize, I = kMoeInterPerRank, E = kNumRoutedExperts, SM = 48;
constexpr int Max = 128, Pairs = Max * kTopK, Replays = 11;
static_assert(I == 576 && H == 5120 && E == 384);

#define CUDA(expr) do { cudaError_t ec = (expr); if (ec != cudaSuccess) { \
    std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #expr, cudaGetErrorString(ec)); \
    std::exit(1); } } while (0)

void check(bool ok, const char* msg) {
    if (!ok) { std::fprintf(stderr, "FAIL %s\n", msg); std::exit(1); }
}

struct Arena {
    std::vector<void*> ptrs;
    template<class T> T* alloc(size_t n) {
        void* p;
        CUDA(cudaMalloc(&p, sizeof(T) * n));
        ptrs.push_back(p);
        return static_cast<T*>(p);
    }
    template<class T> T* upload(const std::vector<T>& data) {
        auto* p = alloc<T>(data.size());
        CUDA(cudaMemcpy(p, data.data(), data.size() * sizeof(T), cudaMemcpyHostToDevice));
        return p;
    }
    ~Arena() { for (auto* p : ptrs) CUDA(cudaFree(p)); }
};

template<class T> std::vector<T> read(const T* p, size_t n) {
    std::vector<T> v(n);
    CUDA(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    return v;
}

template<class T> void exact(const std::vector<T>& a, const std::vector<T>& b, const char* what) {
    check(a.size() == b.size(), what);
    for (size_t i = 0; i < a.size(); ++i) {
        if (std::memcmp(&a[i], &b[i], sizeof(T))) {
            std::fprintf(stderr, "%s mismatch at %zu\n", what, i);
            std::exit(1);
        }
    }
}

template<class Launch> float median_us(cudaStream_t s, Launch launch) {
    cudaGraph_t graph{};
    cudaGraphExec_t exec{};
    cudaEvent_t begin{}, end{};
    CUDA(cudaEventCreate(&begin));
    CUDA(cudaEventCreate(&end));
    CUDA(cudaDeviceSynchronize());
    CUDA(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
    launch();
    CUDA(cudaGetLastError());
    CUDA(cudaStreamEndCapture(s, &graph));
    CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    std::vector<float> times;
    for (int i = 0; i < Replays; ++i) {
        CUDA(cudaEventRecord(begin, s));
        CUDA(cudaGraphLaunch(exec, s));
        CUDA(cudaEventRecord(end, s));
        CUDA(cudaEventSynchronize(end));
        float ms = 0;
        CUDA(cudaEventElapsedTime(&ms, begin, end));
        if (i >= 2) times.push_back(ms * 1000);
    }
    CUDA(cudaGraphExecDestroy(exec));
    CUDA(cudaGraphDestroy(graph));
    CUDA(cudaEventDestroy(begin));
    CUDA(cudaEventDestroy(end));
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

void stamps(cudaStream_t s) {
    Arena a;
    auto* p = a.alloc<uint64_t>(p36a::StampCount);
    cudaGraph_t graph{};
    cudaGraphExec_t exec{};
    CUDA(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
    for (int i = 0; i < p36a::StampCount; ++i)
        p36a::stamp_kernel<<<1, 1, 0, s>>>(p + i);
    CUDA(cudaStreamEndCapture(s, &graph));
    CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    uint64_t prev = 0;
    for (int i = 0; i < 3; ++i) {
        CUDA(cudaGraphLaunch(exec, s));
        CUDA(cudaStreamSynchronize(s));
        auto t = read(p, p36a::StampCount);
        check(t[0] > prev && p36a::summarize(t.data(), 0, kNumLayers).valid, "stale graph stamps");
        prev = t.back();
        std::printf("marker-only span_us=%.3f\n", (prev - t.front()) * 0.001);
    }
    CUDA(cudaGraphExecDestroy(exec));
    CUDA(cudaGraphDestroy(graph));
}

struct Route {
    int ids[Pairs], active[E], offs[E+1], rows[Pairs], map[Pairs], n;
    float weights[Pairs], rw[Pairs];
    uint32_t ctr[2];
    uint8_t slot[Pairs];
};

// The reference retains the pair-prefix loop. The comparison covers both
// directions of the permutation, all weight bits, padding and both counters.
void router(cudaStream_t s, int m, bool hot, Route* r) {
    Arena a;
    std::vector<float> scores(m * E);
    for (int row = 0; row < m; ++row) {
        // First and last rows identical. Hot case spans every M16/M32 tile.
        const int base = hot || row == m - 1 ? 0 : (row * 6) % E;
        for (int k = 0; k < kTopK; ++k)
            scores[row * E + base + k] = 0.25f * (1 + (k % 3));
    }
    auto* raw = a.upload(scores);
    auto* bias = a.upload(std::vector<float>(E, 0));
    auto* tap = a.alloc<uint16_t>(Pairs);
    CUDA(cudaMemset(r, 0xa5, sizeof(Route)));
    auto ref_us = median_us(s, [&] {
        auto legacy = [&](auto threads, auto cap) {
            constexpr int T = decltype(threads)::value;
            decode_fused::rt_router_topk6_csr_pdl_p15i_kernel<false,T,decltype(cap)::value,false>
                <<<1, T, 0, s>>>(raw, bias, pack::DTYPE_F32, r->ids, r->weights, r->active, r->offs,
                                r->rows, r->rw, r->map, r->slot, &r->n, r->ctr, m);
        };
        if (m <= 8) legacy(std::integral_constant<int,256>{}, std::integral_constant<int,16>{});
        else legacy(std::integral_constant<int,512>{}, std::integral_constant<int,128>{});
    });
    const auto ref = read(r, 1);
    CUDA(cudaMemset(r, 0xa5, sizeof(Route)));
    CUDA(cudaMemset(tap, 0xff, Pairs * sizeof(uint16_t)));
    auto mask_us = median_us(s, [&] {
        decode_fused::launch_router_topk6_csr_p15i(raw, bias, pack::DTYPE_F32, r->ids,
            r->weights, r->active, r->offs, r->rows, r->rw, r->map, r->slot,
            &r->n, r->ctr, m, s, 0, tap);
    });
    exact(ref, read(r, 1), "CSR");
    auto taps = read(tap, m * kTopK);
    for (int i = 0; i < m * kTopK; ++i) {
        check(taps[i] == ref[0].ids[i], "tap");
        check(ref[0].rows[ref[0].map[i]] == i / kTopK, "pair row");
    }
    std::printf("CSR M=%d active=%d scan_us=%.3f mask_tap_us=%.3f\n", m, ref[0].n, ref_us, mask_us);
}

__global__ void random_bits(uint32_t* p, int n, uint32_t seed) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        uint32_t v = (i + seed) * 0x9e3779b9u;
        v ^= v >> 16;
        p[i] = v * 0x7feb352du;
    }
}

struct Matrix {
    const uint8_t** w;
    const uint8_t** sc;
    const uint32_t** off;
    Matrix(Arena& a, int n, int k, int seed) {
        const size_t bytes = size_t(n) * k / 2;
        auto* w0 = a.alloc<uint8_t>(E * bytes);
        random_bits<<<1024,256>>>(reinterpret_cast<uint32_t*>(w0), E * bytes / 4, seed);
        // Alternate raw E8M0 experts with mixed hybrid 1/2/literal rows.
        const int blocks = k / 32, stride = n * (blocks + 2);
        std::vector<uint8_t> scales(E * stride);
        std::vector<uint32_t> offsets(E * n);
        std::mt19937 rng(seed);
        for (int e = 0; e < E; ++e) {
            int cursor = 0;
            auto* p = scales.data() + e * stride;
            for (int row = 0; row < n; ++row) {
                offsets[e*n+row] = cursor;
                const int mode = e % 2 ? row % 3 : 0;
                if (e % 2) p[cursor++] = mode;
                if (mode) p[cursor++] = 120 + rng() % 3;
                const int count = mode ? (blocks * mode + 7) / 8 : blocks;
                for (int i = 0; i < count; ++i)
                    p[cursor++] = mode ? rng() & 255 : 120 + rng() % 5;
            }
        }
        auto* sc0 = a.upload(scales);
        auto* off0 = a.upload(offsets);
        std::vector<const uint8_t*> weights, s;
        std::vector<const uint32_t*> o;
        for (int e = 0; e < E; ++e) {
            weights.push_back(w0 + e * bytes);
            s.push_back(sc0 + e * stride);
            o.push_back(e % 2 ? off0 + e*n : nullptr);
        }
        w = a.upload(weights);
        sc = a.upload(s);
        off = a.upload(o);
    }
};

template<class Kernel> void occupancy(Kernel k, const char* name, int threads) {
    CUDA(cudaFuncSetAttribute(k, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
    cudaFuncAttributes attr{};
    int ctas = 0;
    CUDA(cudaFuncGetAttributes(&attr, k));
    CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&ctas, k, threads, 0));
    std::printf("%s regs=%d smem=%zu local=%zu CTAs/SM=%d\n",
                name, attr.numRegs, attr.sharedSizeBytes, attr.localSizeBytes, ctas);
    check(ctas > 0, "nonresident kernel");
}

void moe(cudaStream_t s) {
    occupancy(lpt::rt_moe_decode_w1w3_lpt_kernel<false,false,0>, "compact W13", 128);
    occupancy(lpt::rt_moe_decode_w1w3_lpt_kernel<false,false,1>, "compact W13 TX", 128);
    occupancy(lpt::rt_moe_decode_w2_lpt_kernel<I,false,true,true,0>, "M32 ticket W2", 128);
    occupancy(lpt::rt_moe_decode_w2_lpt_kernel<I,false,true,true,1>, "M32 ticket W2 TX", 128);
    occupancy(decode_fused::rt_router_topk6_csr_pdl_p15i_kernel<false,512,128>, "CSR128", 512);
    Arena a;
    Matrix w1(a,I,H,23), w3(a,I,H,937), w2(a,H,I,1597);
    auto* r = a.alloc<Route>(1);
    auto* act = a.alloc<uint8_t>(Pairs * I);
    auto* sc = a.alloc<uint8_t>(Pairs * I/32);
    auto* state = a.upload(std::vector<uint32_t>(lpt::kLptStateU32Count, 0));
    auto* tickets = a.upload(std::vector<uint32_t>(Max * H/64, 0));
    auto* out = a.alloc<float>(Max * H);
    auto* tx = a.alloc<float>(Max * H);
    auto* ctrl = a.alloc<comm::GpuDirectRingControl>(1);
    auto* ds = a.alloc<comm::GpuRingDevState>(1);
    std::vector<uint8_t> xv(Max * H), sv(Max * H/32);
    std::vector<float> sh(Max * H);
    std::mt19937 rng(42);
    for (auto& v : xv) v = (rng() & 0x3f) | (rng() & 0x80);
    for (auto& v : sv) v = 124 + rng() % 4;
    for (auto& v : sh) v = (int(rng() % 1001) - 500) / 8192.0f;

    std::vector<float> solo;
    for (int m : {1,4,5,6,7,8,16,32,33,40,48,49,60,64,65,80,95,96,97,128}) {
        if (m > 1) {
            std::copy_n(xv.begin(), H, xv.begin() + (m-1)*H);
            std::copy_n(sv.begin(), H/32, sv.begin() + (m-1)*H/32);
            std::copy_n(sh.begin(), H, sh.begin() + (m-1)*H);
        }
        Arena rows;
        auto* x = rows.upload(xv);
        auto* xs = rows.upload(sv);
        auto* shared = rows.upload(sh);
        for (bool hot : {true,false}) {
            router(s, m, hot, r);
            if (m != 1 && (m < 33 || m > 96)) continue;
            const size_t n = m * kTopK * I;
            auto poison = [&](int byte) {
                CUDA(cudaMemset(act, byte, n));
                CUDA(cudaMemset(sc, byte, n/32));
                CUDA(cudaMemset(out, 0xff, m * H * sizeof(float)));
                CUDA(cudaMemset(tx, 0xff, m * H * sizeof(float)));
            };
            auto p13 = [&](bool compact) {
                // In production the router resets both counters.
                CUDA(cudaMemsetAsync(r->ctr, 0, 2 * sizeof(uint32_t), s));
                if (compact) {
                    lpt::launch_decode_w1w3_lpt(x,xs,r->rows,r->rw,r->offs,r->active,
                        w1.w,w1.sc,w1.off,w3.w,w3.sc,w3.off,act,sc,m,H,I,SM,&r->n,r->ctr,s,0,true);
                } else {
                    decode_moe_opt::launch_decode_w1w3_p13c(x,xs,r->rows,r->rw,r->offs,r->active,
                        w1.w,w1.sc,w1.off,w3.w,w3.sc,w3.off,act,sc,m,H,I,SM,&r->n,r->ctr,s,0);
                }
                decode_moe_opt::launch_decode_w2_fused_combine_p13c(act,sc,r->offs,r->active,&r->n,
                    w2.w,w2.sc,w2.off,r->rows,r->slot,shared,out,tickets,r->ctr+1,m,I,H,SM,s,0);
            };
            // Initialize the launcher's per-specialization carveout outside capture.
            CUDA(cudaDeviceSynchronize());
            p13(false);
            CUDA(cudaStreamSynchronize(s));
            poison(0x55);
            float base = median_us(s, [&] { p13(false); });
            auto ref = read(out, m*H);
            auto fp8 = read(act, n), scales = read(sc, n/32);
            for (float v : ref) check(std::isfinite(v), "nonfinite P13C");
            if (solo.empty()) solo = ref;
            for (int row : {0, m-1})
                check(!std::memcmp(ref.data() + row*H, solo.data(), H*sizeof(float)), "BINV vs M=1");
            if (m == 1) continue;
            auto compare = [&](float* dst) {
                exact(fp8, read(act, n), "W13 activation");
                exact(scales, read(sc, n/32), "W13 scale");
                exact(ref, read(dst, m*H), "W2 result");
                for (auto t : read(tickets, Max*H/64)) check(!t, "stale ticket");
                for (auto t : read(state, lpt::kLptStateU32Count)) check(!t, "stale LPT counter");
            };
            poison(0xaa);
            float hybrid = median_us(s, [&] { p13(true); });
            compare(out);
            for (int direct : {0,1}) {
                comm::GpuDirectRingControl control{};
                comm::GpuRingDevState dev{};
                control.direct_mr_enabled = dev.direct_mr_enabled = 1;
                for (unsigned j = 0; j < comm::kGpuDirectRingSlots; ++j) {
                    control.slots[j].send_done_seq = 100000;
                    dev.tx_buf[j] = reinterpret_cast<uint8_t*>(tx);
                }
                CUDA(cudaMemcpy(ctrl, &control, sizeof(control), cudaMemcpyHostToDevice));
                CUDA(cudaMemcpy(ds, &dev, sizeof(dev), cudaMemcpyHostToDevice));
                lpt::LptDirectMrSink sink{};
                if (direct) {
                    sink.mode = lpt::LptDirectMrMode::DIRECT_MR_1WAVE;
                    sink.op = comm::GpuDirectRingOp::RS_F32_AG_BF16_2ROUND;
                    sink.M = m;
                    sink.ring_ds = ds;
                    sink.ring_ctrl = ctrl;
                }
                poison(0x33);
                auto run = [&](auto tag) {
                    constexpr int D = decltype(tag)::value;
                    const int grid = lpt::lpt_fused_grid(m, H, SM, 4);
                    lpt::rt_moe_decode_w1w3_lpt_kernel<false,false,D><<<grid,128,0,s>>>(
                        x,xs,r->rows,r->rw,r->offs,r->active,w1.w,w1.sc,w1.off,w3.w,w3.sc,w3.off,
                        act,sc,H,I,&r->n,state,sink);
                    lpt::rt_moe_decode_w2_lpt_kernel<I,false,true,true,D><<<grid,128,0,s>>>(
                        act,sc,r->offs,r->active,&r->n,w2.w,w2.sc,w2.off,r->rows,r->slot,
                        shared,nullptr,out,tickets,state,H,sink);
                };
                float pair = median_us(s, [&] {
                    if (direct) run(std::integral_constant<int,1>{});
                    else run(std::integral_constant<int,0>{});
                });
                compare(direct ? tx : out);
                if (direct) {
                    CUDA(cudaMemcpy(&control, ctrl, sizeof(control), cudaMemcpyDeviceToHost));
                    const auto& slot = control.slots[comm::ring_slot_index(Replays, 0)];
                    check(!control.fault && control.gpu_seq_counter == Replays &&
                          slot.gpu_ready_seq == Replays && slot.elem_count == uint64_t(m*H), "TX ready");
                }
                std::printf("PASS M=%d hot=%d tx=%d P13C_us=%.2f compact_plus_P13C_us=%.2f mode4_us=%.2f\n",
                            m, int(hot), direct, base, hybrid, pair);
            }
        }
    }
}

using Mail = engram_dpf::DsparkStreamMailbox;
__global__ void separate_publish(const draft::DsparkStepOut* out, Mail* mb, int j) {
    if (!threadIdx.x) draft::publish_single(mb, j, out[j].token_id);
}

void mailbox(cudaStream_t s) {
    constexpr int K = 5;
    Arena a;
    Mail *h, *d;
    CUDA(cudaHostAlloc(reinterpret_cast<void**>(&h), sizeof(Mail), cudaHostAllocMapped));
    CUDA(cudaHostGetDevicePointer(reinterpret_cast<void**>(&d), h, 0));
    std::vector<draft::DsparkStepOut> scores;
    for (int j = 0; j < K; ++j)
        for (int r = 0; r < 4; ++r) scores.push_back({double(r/2), 10*j+4-r, float(r)});
    auto* in = a.upload(scores);
    auto* out = a.alloc<draft::DsparkStepOut>(K);
    auto* prev = a.alloc<int>(1);
    std::vector<draft::DsparkStepOut> ref;
    for (bool fuse : {false,true}) {
        h->arm_host(1+fuse, 1, K);
        std::fill_n(h->tokens, K, -1);
        std::fill_n(h->alt_tokens, K, 42);
        std::fill_n(h->alt2_tokens, K, 42);
        float us = median_us(s, [&] {
            for (int j = 0; j < K; ++j) {
                draft::dspark_reduce4_argmax_pack_kernel<><<<1,32,0,s>>>(
                    in + j*4, out, prev, 1, 2, j, fuse ? d : nullptr);
                if (!fuse) separate_publish<<<1,32,0,s>>>(out,d,j);
            }
        });
        check(h->load_published_acquire() == K && read(prev,1)[0] == 41, "publication");
        for (int j = 0; j < K; ++j)
            check(h->tokens[j] == 10*j+1 && h->alt_tokens[j] == -1 && h->alt2_tokens[j] == -1, "token");
        if (!fuse) ref = read(out,K);
        else exact(ref, read(out,K), "winner payload");
        std::printf("PASS mailbox K=%d fused=%d us=%.3f\n", K, int(fuse), us);
    }
    CUDA(cudaFreeHost(h));
}
} // namespace

int main() {
    cudaDeviceProp prop{};
    CUDA(cudaGetDeviceProperties(&prop, 0));
    check(prop.major == 12 && prop.minor == 1 && prop.multiProcessorCount == SM, "GB10 required");
    cudaStream_t stream{};
    CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    stamps(stream);
    mailbox(stream);
    moe(stream);
    CUDA(cudaStreamDestroy(stream));
}
