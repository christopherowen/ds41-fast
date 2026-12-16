// ============================================================================
// tests/bench_cluster_runtime_opt.cu — Targeted GB10 Microbenchmark & 0-ULP
//   Bit-Exactness Verifier for Live 4-Spark Cluster Runtime Optimizations:
//     1. cudaHostAlloc(Mapped) + ibv_reg_mr (TX/RX) probe on GB10
//     2. hypercube_allreduce_f32 BEFORE vs AFTER (M=6 x86, M=2048 x80) + 0-ULP
//     3. hypercube_gather_disjoint_bf16 NEON OR + 0-ULP
//     4. ExternalEngramStore::fetch BEFORE (O(N^2), scalar dequant, unpinned,
//        8x mc=256, no cache) vs AFTER (O(N) CSR, 16MiB slab, 128KiB LUT,
//        8-thread pool, pinned H2D, HotCache cold/warm) on real NVMe io_uring
// ============================================================================

#include "ds41_config.h"
#include "ds41_engram_hot_cache.hpp"
#include "ds41_engram_uring.hpp"
#include "ds41_rdma.hpp"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <infiniband/verbs.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

__global__ void bench_ar_copy_f4(float* __restrict__ dst, const float* __restrict__ src, size_t n) {
    const size_t n4 = n >> 2;
    auto* d4 = reinterpret_cast<float4*>(dst);
    const auto* s4 = reinterpret_cast<const float4*>(src);
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n4; i += stride) {
        d4[i] = s4[i];
    }
    const size_t tail = n4 << 2;
    for (size_t i = tail + static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        dst[i] = src[i];
    }
}

__global__ void bench_ar_add_mapped_f32(
    float* __restrict__ dst, const float* __restrict__ a, const float* __restrict__ b, size_t n
) {
    const size_t n4 = n >> 2;
    auto* d4 = reinterpret_cast<float4*>(dst);
    const auto* a4 = reinterpret_cast<const float4*>(a);
    const auto* b4 = reinterpret_cast<const float4*>(b);
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n4; i += stride) {
        float4 va = a4[i];
        float4 vb = b4[i];
        float4 vc;
        vc.x = __fadd_rn(va.x, vb.x);
        vc.y = __fadd_rn(va.y, vb.y);
        vc.z = __fadd_rn(va.z, vb.z);
        vc.w = __fadd_rn(va.w, vb.w);
        d4[i] = vc;
    }
    const size_t tail = n4 << 2;
    for (size_t i = tail + static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        dst[i] = __fadd_rn(a[i], b[i]);
    }
}

inline int ar_blocks(size_t n) noexcept {
    size_t b = (((n + 3u) >> 2) + 255u) / 256u;
    if (b == 0u) b = 1u;
    if (b > 256u) b = 256u;
    return static_cast<int>(b);
}

class BenchPool {
public:
    explicit BenchPool(int nthreads = 8) : nthreads_(nthreads) {
        for (int w = 1; w < nthreads_; ++w) {
            workers_.emplace_back([this, w]() { loop(w); });
        }
    }
    ~BenchPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            ++gen_;
        }
        cv_.notify_all();
        for (auto& t : workers_) t.join();
    }
    template <typename Fn>
    void parallel_for(size_t total, size_t min_slice, Fn&& fn) {
        if (total < min_slice * 2u) { fn(0u, total); return; }
        int active = std::min<int>(nthreads_, static_cast<int>(total / min_slice));
        if (active <= 1) { fn(0u, total); return; }
        std::function<void(size_t, size_t)> wrapped(std::ref(fn));
        {
            std::lock_guard<std::mutex> lk(mu_);
            cur_fn_ = &wrapped;
            cur_total_ = total;
            cur_active_ = active;
            rem_.store(active - 1, std::memory_order_release);
            ++gen_;
        }
        cv_.notify_all();
        fn(0u, total / static_cast<size_t>(active));
        while (rem_.load(std::memory_order_acquire) > 0) {
            for (int sp = 0; sp < 256; ++sp) {
                if (rem_.load(std::memory_order_acquire) == 0) break;
#if defined(__aarch64__)
                asm volatile("yield" ::: "memory");
#endif
            }
            if (rem_.load(std::memory_order_acquire) == 0) break;
            std::unique_lock<std::mutex> lk(dmu_);
            dcv_.wait(lk, [&]() { return rem_.load(std::memory_order_acquire) == 0; });
        }
        std::lock_guard<std::mutex> lk(mu_);
        cur_fn_ = nullptr;
    }

private:
    void loop(int w) {
        uint64_t seen = 0;
        for (;;) {
            const std::function<void(size_t, size_t)>* fn = nullptr;
            size_t tot = 0;
            int act = 0;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&]() { return gen_ != seen; });
                seen = gen_;
                if (stop_) return;
                fn = cur_fn_;
                tot = cur_total_;
                act = cur_active_;
            }
            if (fn && w < act) {
                size_t s = (tot * static_cast<size_t>(w)) / static_cast<size_t>(act);
                size_t e = (tot * static_cast<size_t>(w + 1)) / static_cast<size_t>(act);
                if (s < e) (*fn)(s, e);
                if (rem_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                    std::lock_guard<std::mutex> dlk(dmu_);
                    dcv_.notify_one();
                }
            }
        }
    }
    int nthreads_;
    bool stop_ = false;
    uint64_t gen_ = 0;
    const std::function<void(size_t, size_t)>* cur_fn_ = nullptr;
    size_t cur_total_ = 0;
    int cur_active_ = 0;
    std::atomic<int> rem_{0};
    std::mutex mu_, dmu_;
    std::condition_variable cv_, dcv_;
    std::vector<std::thread> workers_;
};

inline float host_ue8m0_to_float(uint8_t s) noexcept {
    if (s == 255u) return 0.0f;
    if (s == 0u) {
        uint32_t b = 0x00400000u;
        float f = 0.0f;
        std::memcpy(&f, &b, sizeof(f));
        return f;
    }
    uint32_t b = static_cast<uint32_t>(s) << 23;
    float f = 0.0f;
    std::memcpy(&f, &b, sizeof(f));
    return f;
}

inline float host_fp8_e4m3_to_float(uint8_t code) noexcept {
    __nv_fp8_e4m3 f8;
    std::memcpy(&f8, &code, 1);
    return static_cast<float>(f8);
}

static uint16_t g_dequant_lut[256][256];

void init_lut() {
    for (int s = 0; s < 256; ++s) {
        const float sc = host_ue8m0_to_float(static_cast<uint8_t>(s));
        for (int w = 0; w < 256; ++w) {
            const __nv_bfloat16 bf = __float2bfloat16(host_fp8_e4m3_to_float(static_cast<uint8_t>(w)) * sc);
            uint16_t bits = 0;
            std::memcpy(&bits, &bf, sizeof(bits));
            g_dequant_lut[s][w] = bits;
        }
    }
}

void dequant_scalar(const uint8_t* w256, const uint8_t* s8, __nv_bfloat16* dst256) noexcept {
    for (int blk = 0; blk < 8; ++blk) {
        const float sc = host_ue8m0_to_float(s8[blk]);
        for (int j = 0; j < 32; ++j) {
            const int d = blk * 32 + j;
            dst256[d] = __float2bfloat16(host_fp8_e4m3_to_float(w256[d]) * sc);
        }
    }
}

void dequant_lut(const uint8_t* w256, const uint8_t* s8, __nv_bfloat16* dst256) noexcept {
    auto* dst = reinterpret_cast<uint16_t*>(dst256);
    for (int blk = 0; blk < 8; ++blk) {
        const uint16_t* lut = g_dequant_lut[s8[blk]];
        const uint8_t* w = w256 + blk * 32;
        uint16_t* d = dst + blk * 32;
        for (int j = 0; j < 32; ++j) d[j] = lut[w[j]];
    }
}

void probe_ibv_pinned_mr() {
    printf("=== 1. GB10 cudaHostAlloc(Mapped) + ibv_reg_mr Probe ===\n");
    int n = 0;
    ibv_device** list = ibv_get_device_list(&n);
    if (!list || n == 0) { printf("  [SKIP] no ibv HCAs\n"); return; }
    ibv_context* ctx = ibv_open_device(list[0]);
    const char* dev_name = ibv_get_device_name(list[0]);
    ibv_free_device_list(list);
    ibv_pd* pd = ibv_alloc_pd(ctx);
    const size_t mr_bytes = 16u * 1024u * 1024u;

    void* h_tx = nullptr;
    void* h_rx = nullptr;
    void* d_tx = nullptr;
    void* d_rx = nullptr;
    cudaError_t e1 = cudaHostAlloc(&h_tx, mr_bytes, cudaHostAllocMapped);
    cudaError_t e2 = cudaHostAlloc(&h_rx, mr_bytes * 2u, cudaHostAllocMapped);
    bool g1 = (e1 == cudaSuccess && cudaHostGetDevicePointer(&d_tx, h_tx, 0) == cudaSuccess);
    bool g2 = (e2 == cudaSuccess && cudaHostGetDevicePointer(&d_rx, h_rx, 0) == cudaSuccess);
    ibv_mr* tx_mr = g1 ? ibv_reg_mr(pd, h_tx, mr_bytes, IBV_ACCESS_LOCAL_WRITE) : nullptr;
    ibv_mr* rx_mr = g2 ? ibv_reg_mr(pd, h_rx, mr_bytes * 2u, IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE) : nullptr;
    printf("  HCA=%s | 16MiB TX MR=%s (dev=%p) | 32MiB 2-slot RX MR=%s (dev=%p)\n",
           dev_name, tx_mr ? "PASS" : "FAIL", d_tx, rx_mr ? "PASS" : "FAIL", d_rx);
    if (tx_mr) ibv_dereg_mr(tx_mr);
    if (rx_mr) ibv_dereg_mr(rx_mr);
    if (h_tx) cudaFreeHost(h_tx);
    if (h_rx) cudaFreeHost(h_rx);
    ibv_dealloc_pd(pd);
    ibv_close_device(ctx);
}

void bench_allreduce(BenchPool& pool) {
    printf("\n=== 2. hypercube_allreduce_f32 (Non-RoCE Host+GPU Path) BEFORE vs AFTER ===\n");
    constexpr size_t kOldRoceBytes = 4u * 1024u * 1024u;
    constexpr size_t kNewRoceBytes = 16u * 1024u * 1024u;
    constexpr size_t kMaxElems = 2048u * 5120u; // 10,485,760 floats = 41.94 MB

    float* d_buf = nullptr;
    cudaMalloc(&d_buf, kMaxElems * sizeof(float));
    cudaStream_t stream = nullptr, d2h_stream = nullptr;
    cudaEvent_t hop1_ev = nullptr;
    cudaStreamCreate(&stream);
    cudaStreamCreateWithFlags(&d2h_stream, cudaStreamNonBlocking);
    cudaEventCreateWithFlags(&hop1_ev, cudaEventDisableTiming);

    // Simulated peer buffers for 4 ranks
    std::vector<float> r0_init(kMaxElems), r1_init(kMaxElems), r23_init(kMaxElems);
    for (size_t i = 0; i < kMaxElems; ++i) {
        r0_init[i]  = static_cast<float>((static_cast<int>(i * 2654435761u) % 20000) - 10000) * 1e-3f;
        r1_init[i]  = static_cast<float>((static_cast<int>(i * 2246822519u) % 20000) - 10000) * 1e-3f;
        r23_init[i] = static_cast<float>((static_cast<int>(i * 3266489917u) % 20000) - 10000) * 1e-3f;
    }

    // OLD buffers (unpinned std::vector + 4 MiB posix_memalign MRs)
    std::vector<float> h_ar_buf, h_ar_pair;
    float *old_tx0 = nullptr, *old_rx0 = nullptr, *old_tx1 = nullptr, *old_rx1 = nullptr;
    if (posix_memalign((void**)&old_tx0, 4096, kOldRoceBytes) ||
        posix_memalign((void**)&old_rx0, 4096, kOldRoceBytes) ||
        posix_memalign((void**)&old_tx1, 4096, kOldRoceBytes) ||
        posix_memalign((void**)&old_rx1, 4096, kOldRoceBytes)) {
        std::abort();
    }

    // NEW buffers (16 MiB cudaHostAllocMapped MRs)
    float *new_tx0 = nullptr, *new_rx0 = nullptr, *new_tx1 = nullptr, *new_rx1 = nullptr;
    float *d_tx0 = nullptr, *d_rx0 = nullptr, *d_tx1 = nullptr, *d_rx1 = nullptr;
    cudaHostAlloc(&new_tx0, kNewRoceBytes, cudaHostAllocMapped);
    cudaHostAlloc(&new_rx0, kNewRoceBytes, cudaHostAllocMapped);
    cudaHostAlloc(&new_tx1, kNewRoceBytes, cudaHostAllocMapped);
    cudaHostAlloc(&new_rx1, kNewRoceBytes, cudaHostAllocMapped);
    cudaHostGetDevicePointer(&d_tx0, new_tx0, 0);
    cudaHostGetDevicePointer(&d_rx0, new_rx0, 0);
    cudaHostGetDevicePointer(&d_tx1, new_tx1, 0);
    cudaHostGetDevicePointer(&d_rx1, new_rx1, 0);

    // 0-ULP Bit-exactness verification at M=2048 (41.94 MB, 3 chunks)
    {
        std::vector<float> got_old(kMaxElems), got_new(kMaxElems);
        // Run OLD path (rank 0: (r0 + r1) + r23)
        cudaMemcpy(d_buf, r0_init.data(), kMaxElems * sizeof(float), cudaMemcpyHostToDevice);
        cudaStreamSynchronize(stream);
        h_ar_buf.resize(kMaxElems);
        cudaMemcpy(h_ar_buf.data(), d_buf, kMaxElems * sizeof(float), cudaMemcpyDeviceToHost);
        const size_t max_e = kOldRoceBytes / sizeof(float);
        h_ar_pair.resize(max_e);
        for (size_t off = 0; off < kMaxElems; off += max_e) {
            const size_t cnt = std::min(max_e, kMaxElems - off);
            std::memcpy(old_tx0, h_ar_buf.data() + off, cnt * sizeof(float));
            std::memcpy(old_rx0, r1_init.data() + off, cnt * sizeof(float));
            for (size_t i = 0; i < cnt; ++i) h_ar_pair[i] = h_ar_buf[off + i] + old_rx0[i];
            std::memcpy(old_tx1, h_ar_pair.data(), cnt * sizeof(float));
            std::memcpy(old_rx1, r23_init.data() + off, cnt * sizeof(float));
            for (size_t i = 0; i < cnt; ++i) h_ar_buf[off + i] = h_ar_pair[i] + old_rx1[i];
        }
        cudaMemcpyAsync(d_buf, h_ar_buf.data(), kMaxElems * sizeof(float), cudaMemcpyHostToDevice, stream);
        cudaStreamSynchronize(stream);
        cudaMemcpy(got_old.data(), d_buf, kMaxElems * sizeof(float), cudaMemcpyDeviceToHost);

        // Run NEW path (mapped float4 D2H + 8t NEON Hop0 + fused GPU float4 __fadd_rn Hop1)
        cudaMemcpy(d_buf, r0_init.data(), kMaxElems * sizeof(float), cudaMemcpyHostToDevice);
        cudaStreamSynchronize(stream);
        const size_t nmax = kNewRoceBytes / sizeof(float);
        bool pending = false;
        for (size_t off = 0; off < kMaxElems; off += nmax) {
            const size_t cnt = std::min(nmax, kMaxElems - off);
            const int blk = ar_blocks(cnt);
            cudaStream_t cst = (off == 0) ? stream : d2h_stream;
            bench_ar_copy_f4<<<blk, 256, 0, cst>>>(d_tx0, d_buf + off, cnt);
            cudaStreamSynchronize(cst);
            std::memcpy(new_rx0, r1_init.data() + off, cnt * sizeof(float));
            if (pending) { cudaEventSynchronize(hop1_ev); pending = false; }
            pool.parallel_for(cnt, 16384u, [&](size_t s, size_t e) {
                ds41::comm::ds41_add_f32_exact(new_tx0 + s, new_rx0 + s, new_tx1 + s, e - s);
            });
            std::memcpy(new_rx1, r23_init.data() + off, cnt * sizeof(float));
            ds41::engram::host_to_gpu_dma_fence();
            bench_ar_add_mapped_f32<<<blk, 256, 0, stream>>>(d_buf + off, d_tx1, d_rx1, cnt);
            cudaEventRecord(hop1_ev, stream);
            pending = true;
        }
        cudaStreamSynchronize(stream);
        cudaMemcpy(got_new.data(), d_buf, kMaxElems * sizeof(float), cudaMemcpyDeviceToHost);

        size_t diffs = 0;
        for (size_t i = 0; i < kMaxElems; ++i) {
            uint32_t u0, u1;
            std::memcpy(&u0, &got_old[i], 4);
            std::memcpy(&u1, &got_new[i], 4);
            if (u0 != u1) ++diffs;
        }
        printf("  0-ULP Bit-Exactness (M=2048, 10.49M f32, 3 chunks): diffs=%zu (%s)\n",
               diffs, diffs == 0 ? "PASS" : "FAIL");
        if (diffs != 0) std::exit(1);
    }

    // Timing helper (pre-fills rx0/rx1 once so we isolate pure non-RoCE D2H+memcpy+reduce+H2D overhead!)
    std::memcpy(old_rx0, r1_init.data(), kOldRoceBytes);
    std::memcpy(old_rx1, r23_init.data(), kOldRoceBytes);
    std::memcpy(new_rx0, r1_init.data(), kNewRoceBytes);
    std::memcpy(new_rx1, r23_init.data(), kNewRoceBytes);

    struct Case { const char* name; size_t M; int calls_per_step; int iters; };
    Case cases[] = {
        {"Decode M=6 (120 KB)",     6,    86, 5},
        {"Prefill M=2048 (42 MB)",  2048, 80, 1},
    };
    for (const auto& c : cases) {
        const size_t ne = c.M * 5120u;
        const size_t old_max = kOldRoceBytes / sizeof(float);
        const size_t new_max = kNewRoceBytes / sizeof(float);

        // Warmup
        h_ar_buf.resize(ne);
        h_ar_pair.resize(std::min(ne, old_max));

        auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < c.iters; ++it) {
            for (int call = 0; call < c.calls_per_step; ++call) {
                cudaStreamSynchronize(stream);
                h_ar_buf.resize(ne);
                cudaMemcpy(h_ar_buf.data(), d_buf, ne * sizeof(float), cudaMemcpyDeviceToHost);
                h_ar_pair.resize(std::min(ne, old_max));
                for (size_t off = 0; off < ne; off += old_max) {
                    const size_t cnt = std::min(old_max, ne - off);
                    const size_t nb = cnt * sizeof(float);
                    std::memcpy(old_tx0, h_ar_buf.data() + off, nb);
                    for (size_t i = 0; i < cnt; ++i) h_ar_pair[i] = h_ar_buf[off + i] + old_rx0[i];
                    std::memcpy(old_tx1, h_ar_pair.data(), nb);
                    for (size_t i = 0; i < cnt; ++i) h_ar_buf[off + i] = h_ar_pair[i] + old_rx1[i];
                }
                cudaMemcpyAsync(d_buf, h_ar_buf.data(), ne * sizeof(float), cudaMemcpyHostToDevice, stream);
            }
            cudaStreamSynchronize(stream);
        }
        auto t1 = std::chrono::steady_clock::now();

        for (int it = 0; it < c.iters; ++it) {
            for (int call = 0; call < c.calls_per_step; ++call) {
                const bool multi = (ne > new_max);
                bool pending = false;
                for (size_t off = 0; off < ne; off += new_max) {
                    const size_t cnt = std::min(new_max, ne - off);
                    const int blk = ar_blocks(cnt);
                    if (off == 0u) {
                        bench_ar_copy_f4<<<blk, 256, 0, stream>>>(d_tx0, d_buf, cnt);
                        cudaStreamSynchronize(stream);
                    } else {
                        bench_ar_copy_f4<<<blk, 256, 0, d2h_stream>>>(d_tx0, d_buf + off, cnt);
                        cudaStreamSynchronize(d2h_stream);
                    }
                    if (multi && pending) { cudaEventSynchronize(hop1_ev); pending = false; }
                    if (cnt >= 65536u) {
                        ds41::engram::host_to_gpu_dma_fence();
                        cudaStream_t add_st = (multi && d2h_stream) ? d2h_stream : stream;
                        bench_ar_add_mapped_f32<<<blk, 256, 0, add_st>>>(d_tx1, d_tx0, d_rx0, cnt);
                        cudaStreamSynchronize(add_st);
                    } else {
                        ds41::comm::ds41_add_f32_exact(new_tx0, new_rx0, new_tx1, cnt);
                    }
                    ds41::engram::host_to_gpu_dma_fence();
                    bench_ar_add_mapped_f32<<<blk, 256, 0, stream>>>(d_buf + off, d_tx1, d_rx1, cnt);
                    cudaEventRecord(hop1_ev, stream);
                    pending = true;
                }
            }
            cudaStreamSynchronize(stream);
        }
        auto t2 = std::chrono::steady_clock::now();

        const double old_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / c.iters;
        const double new_ms = std::chrono::duration<double, std::milli>(t2 - t1).count() / c.iters;
        printf("  %-24s x%2d calls: BEFORE=%7.2f ms (%6.1f us/call) | AFTER=%6.2f ms (%5.1f us/call) | %.2fx faster\n",
               c.name, c.calls_per_step, old_ms, old_ms * 1000.0 / c.calls_per_step,
               new_ms, new_ms * 1000.0 / c.calls_per_step, old_ms / std::max(new_ms, 1e-6));
    }

    // Also verify ds41_or_u16_exact 0-ULP bit-exactness on 12.5M BF16s (M=2048 Engram gather!)
    {
        const size_t n16 = 2048u * 6144u;
        std::vector<uint16_t> a(n16), b(n16), out(n16);
        for (size_t i = 0; i < n16; ++i) {
            if ((i & 3u) == 0u) { a[i] = static_cast<uint16_t>(i * 131u + 7u); b[i] = 0u; }
            else { a[i] = 0u; b[i] = static_cast<uint16_t>(i * 257u + 13u); }
        }
        auto t0 = std::chrono::steady_clock::now();
        for (size_t i = 0; i < n16; ++i) out[i] = static_cast<uint16_t>(a[i] | b[i]);
        auto t1 = std::chrono::steady_clock::now();
        std::vector<uint16_t> out_neon(n16);
        auto t2 = std::chrono::steady_clock::now();
        ds41::comm::ds41_or_u16_exact(a.data(), b.data(), out_neon.data(), n16);
        auto t3 = std::chrono::steady_clock::now();
        size_t diffs = 0;
        for (size_t i = 0; i < n16; ++i) if (out[i] != out_neon[i]) ++diffs;
        printf("  Engram BF16 OR (M=2048, 25MB): scalar=%.2fms | 1t-NEON=%.2fms | diffs=%zu (%s)\n",
               std::chrono::duration<double, std::milli>(t1 - t0).count(),
               std::chrono::duration<double, std::milli>(t3 - t2).count(),
               diffs, diffs == 0 ? "PASS" : "FAIL");
        if (diffs != 0) std::exit(1);
    }

    cudaEventDestroy(hop1_ev);
    cudaStreamDestroy(d2h_stream);
    cudaStreamDestroy(stream);
    cudaFreeHost(new_tx0); cudaFreeHost(new_rx0); cudaFreeHost(new_tx1); cudaFreeHost(new_rx1);
    free(old_tx0); free(old_rx0); free(old_tx1); free(old_rx1);
    cudaFree(d_buf);
}

void bench_engram(BenchPool& pool, const std::string& shard_path) {
    printf("\n=== 3. ExternalEngramStore::fetch (Real NVMe O_DIRECT io_uring) BEFORE vs AFTER ===\n");
    constexpr uint64_t kPages = 40000; // 160 MiB packed4k shard = 600,000 rows
    constexpr uint64_t kLocalRows = kPages * ds41::engram::kRowsPerPackedPage;
    constexpr uint64_t kTotalRows = kLocalRows * 4u; // TP4 shard (rank 0 owns [0 .. kLocalRows))

    // Create deterministic 160 MiB 4 KiB packed NVMe shard file
    {
        int fd = ::open(shard_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (fd < 0) { std::perror("open shard"); std::exit(1); }
        std::vector<uint8_t> chunk(1024u * ds41::engram::kPageBytes);
        for (uint64_t p0 = 0; p0 < kPages; p0 += 1024u) {
            uint64_t pn = std::min<uint64_t>(1024u, kPages - p0);
            for (uint64_t j = 0; j < pn; ++j) {
                uint8_t* page = chunk.data() + j * ds41::engram::kPageBytes;
                uint64_t seed = (p0 + j + 1u) * 0x9E3779B97F4A7C15ULL;
                for (size_t r = 0; r < ds41::engram::kRowsPerPackedPage; ++r) {
                    uint8_t* row = page + r * ds41::engram::kPhysicalRowBytes;
                    for (size_t b = 0; b < 256u; ++b) {
                        row[b] = static_cast<uint8_t>(((seed >> (b & 31u)) ^ (r * 37u + b * 13u)) & 0x7Fu);
                    }
                    for (size_t s = 0; s < 8u; ++s) {
                        row[256u + s] = static_cast<uint8_t>(120u + ((seed + r + s) & 15u));
                    }
                }
            }
            ssize_t w = ::write(fd, chunk.data(), pn * ds41::engram::kPageBytes);
            if (w != static_cast<ssize_t>(pn * ds41::engram::kPageBytes)) { std::perror("write shard"); std::exit(1); }
        }
        ::fsync(fd);
        ::close(fd);
    }

    // Open OLD reader (slab=8MiB, qd=256) and NEW reader (slab=16MiB, qd=512)
    ds41::engram::RawUringEngramReader old_rdr, new_rdr;
    {
        ds41::engram::ReaderOptions ro{};
        ro.use_o_direct = true; ro.enable_io_uring = true; ro.register_staging_slab = true;
        ro.ring_depth = 256u; ro.slab_bytes = 8u * 1024u * 1024u;
        if (!old_rdr.open(shard_path, ro)) { fprintf(stderr, "old_rdr open failed\n"); std::exit(1); }
    }
    {
        ds41::engram::ReaderOptions ro{};
        ro.use_o_direct = true; ro.enable_io_uring = true; ro.register_staging_slab = true;
        ro.ring_depth = 512u; ro.slab_bytes = 16u * 1024u * 1024u;
        if (!new_rdr.open(shard_path, ro)) { fprintf(stderr, "new_rdr open failed\n"); std::exit(1); }
    }
    printf("  Shard: %llu pages (%.0f MiB) | old(uring=%d,odirect=%d,8MiB) | new(uring=%d,odirect=%d,16MiB)\n",
           static_cast<unsigned long long>(kPages),
           static_cast<double>(kPages * 4096u) / (1024.0 * 1024.0),
           old_rdr.using_io_uring(), old_rdr.is_o_direct(),
           new_rdr.using_io_uring(), new_rdr.is_o_direct());

    __nv_bfloat16* d_engram = nullptr;
    cudaMalloc(&d_engram, 256u * 6144u * sizeof(__nv_bfloat16));
    cudaStream_t stream = nullptr;
    cudaStreamCreate(&stream);

    __nv_bfloat16* h_new_pin = nullptr;
    cudaHostAlloc(&h_new_pin, 2048u * 6144u * sizeof(__nv_bfloat16), cudaHostAllocMapped);

    ds41::engram::EngramHotCache cache;
    {
        ds41::engram::HotCacheConfig hc{};
        hc.entry_bytes = ds41::engram::kPhysicalRowBytes;
        hc.tier1_budget_bytes = 0;
        hc.tier2_budget_bytes = 256ull * 1024ull * 1024ull;
        hc.combined_budget_bytes = hc.tier2_budget_bytes;
        hc.verify_integrity = false;
        cache.init(hc);
    }

    auto make_row_ids = [&](int M, uint64_t seed) {
        std::vector<uint64_t> ids(static_cast<size_t>(M) * 24u);
        for (size_t i = 0; i < ids.size(); ++i) {
            // Realistic mix: 40% Zipf-like hot rows + 60% uniform across full table
            uint64_t h = ds41::engram::detail::splitmix64(seed + i * 0x9E3779B97F4A7C15ULL);
            if ((h % 10u) < 4u) {
                ids[i] = (h >> 8) % 2000u; // hot common n-grams
            } else {
                ids[i] = (h >> 8) % kTotalRows;
            }
        }
        return ids;
    };

    auto run_old = [&](const std::vector<uint64_t>& row_ids, int M, std::vector<__nv_bfloat16>& full_out) {
        full_out.resize(static_cast<size_t>(M) * 6144u);
        std::vector<__nv_bfloat16> h_buf;
        auto lease = old_rdr.acquire_slab_lease();
        const size_t max_slab_pages = lease.bytes() / 4096u;
        // Mirrors run_engram_layer calling fetch_rows in chunks of 256!
        for (int m0 = 0; m0 < M; m0 += 256) {
            const int mc = std::min(256, M - m0);
            const size_t tot_rows = static_cast<size_t>(mc) * 24u;
            const size_t tot_elems = tot_rows * 256u;
            h_buf.assign(tot_elems, __float2bfloat16(0.0f));
            struct LocalTask { size_t out_idx; uint64_t page_off; uint32_t in_page; };
            std::vector<LocalTask> tasks;
            std::unordered_map<uint64_t, size_t> page_to_slot;
            std::vector<uint64_t> unique_pages;
            for (size_t idx = 0; idx < tot_rows; ++idx) {
                uint64_t gid = row_ids[static_cast<size_t>(m0) * 24u + idx];
                if (gid >= kLocalRows) continue;
                uint64_t p_off = ds41::engram::packed_page_file_offset(gid);
                uint32_t in_p = ds41::engram::packed_row_offset_in_page(gid);
                tasks.push_back({idx, p_off, in_p});
                if (page_to_slot.find(p_off) == page_to_slot.end()) {
                    page_to_slot[p_off] = unique_pages.size();
                    unique_pages.push_back(p_off);
                }
            }
            for (size_t p0 = 0; p0 < unique_pages.size(); p0 += max_slab_pages) {
                const size_t pn = std::min(max_slab_pages, unique_pages.size() - p0);
                std::vector<ds41::engram::ReadRequest> reqs(pn);
                for (size_t j = 0; j < pn; ++j) {
                    reqs[j].file_offset = unique_pages[p0 + j];
                    reqs[j].dst_buf = lease.slice(j * 4096u, 4096u);
                    reqs[j].byte_len = 4096u;
                }
                old_rdr.read_batch(reqs.data(), static_cast<uint32_t>(pn));
                for (const auto& t : tasks) {
                    size_t pidx = page_to_slot[t.page_off];
                    if (pidx < p0 || pidx >= p0 + pn) continue;
                    const auto* ptr = static_cast<const uint8_t*>(lease.slice((pidx - p0) * 4096u, 4096u));
                    dequant_scalar(ptr + t.in_page, ptr + t.in_page + 256u, h_buf.data() + t.out_idx * 256u);
                }
            }
            cudaMemcpyAsync(d_engram, h_buf.data(), tot_elems * 2u, cudaMemcpyHostToDevice, stream);
            std::memcpy(full_out.data() + static_cast<size_t>(m0) * 6144u, h_buf.data(), tot_elems * 2u);
        }
        cudaStreamSynchronize(stream);
    };

    auto run_new = [&](const std::vector<uint64_t>& row_ids, int M, bool use_cache) {
        const size_t tot_rows = static_cast<size_t>(M) * 24u;
        const size_t tot_elems = tot_rows * 256u;
        const size_t tot_bytes = tot_elems * 2u;
        auto* dst_b = reinterpret_cast<uint8_t*>(h_new_pin);
        if (tot_bytes >= 262144u) {
            pool.parallel_for(tot_bytes, 65536u, [&](size_t s, size_t e) { std::memset(dst_b + s, 0, e - s); });
        } else {
            std::memset(dst_b, 0, tot_bytes);
        }

        std::vector<uint32_t> owned_idx;
        std::vector<uint64_t> owned_gids;
        owned_idx.reserve(tot_rows / 4u + 64u);
        owned_gids.reserve(owned_idx.capacity());
        for (size_t idx = 0; idx < tot_rows; ++idx) {
            if (row_ids[idx] < kLocalRows) {
                owned_idx.push_back(static_cast<uint32_t>(idx));
                owned_gids.push_back(row_ids[idx]);
            }
        }
        const size_t K = owned_idx.size();
        std::vector<uint8_t> raw_rows(K * 264u);
        std::vector<uint32_t> miss_idx;
        ds41::engram::ResolveBatchResult res;
        if (use_cache) {
            std::vector<ds41::engram::EngramLookup> lks(K);
            for (size_t i = 0; i < K; ++i) {
                lks[i].key = {1u, 0u, 1u, owned_gids[i]};
                lks[i].dst_buf = raw_rows.data() + i * 264u;
                lks[i].byte_len = 264u;
            }
            cache.resolve_batch(lks.data(), static_cast<uint32_t>(K), res);
            miss_idx.reserve(res.misses.size());
            for (const auto& m : res.misses) miss_idx.push_back(m.lookup_index);
        } else {
            miss_idx.resize(K);
            for (size_t i = 0; i < K; ++i) miss_idx[i] = static_cast<uint32_t>(i);
        }

        if (!miss_idx.empty()) {
            struct MissTask { uint32_t raw_i; uint32_t page_i; uint32_t in_p; };
            std::vector<MissTask> tasks;
            tasks.reserve(miss_idx.size());
            std::unordered_map<uint64_t, uint32_t> p2s;
            p2s.reserve(miss_idx.size());
            std::vector<uint64_t> upages;
            std::vector<uint32_t> pcnts;
            for (uint32_t ri : miss_idx) {
                uint64_t lr = owned_gids[ri];
                uint64_t poff = ds41::engram::packed_page_file_offset(lr);
                uint32_t inp = ds41::engram::packed_row_offset_in_page(lr);
                uint32_t pidx = 0;
                auto it = p2s.find(poff);
                if (it == p2s.end()) {
                    pidx = static_cast<uint32_t>(upages.size());
                    p2s.emplace(poff, pidx);
                    upages.push_back(poff);
                    pcnts.push_back(1u);
                } else {
                    pidx = it->second;
                    ++pcnts[pidx];
                }
                tasks.push_back({ri, pidx, inp});
            }
            std::vector<uint32_t> poffs(upages.size() + 1u, 0u);
            for (size_t p = 0; p < upages.size(); ++p) poffs[p + 1u] = poffs[p] + pcnts[p];
            std::vector<uint32_t> cur = poffs;
            std::vector<MissTask> bkt(tasks.size());
            for (const auto& t : tasks) bkt[cur[t.page_i]++] = t;

            auto lease = new_rdr.acquire_slab_lease();
            const size_t max_sp = lease.bytes() / 4096u;
            std::vector<ds41::engram::ReadRequest> reqs;
            for (size_t p0 = 0; p0 < upages.size(); p0 += max_sp) {
                const size_t pn = std::min(max_sp, upages.size() - p0);
                reqs.resize(pn);
                for (size_t j = 0; j < pn; ++j) {
                    reqs[j].file_offset = upages[p0 + j];
                    reqs[j].dst_buf = lease.slice(j * 4096u, 4096u);
                    reqs[j].byte_len = 4096u;
                }
                new_rdr.read_batch(reqs.data(), static_cast<uint32_t>(pn));
                const auto* base = static_cast<const uint8_t*>(lease.data());
                for (uint32_t ti = poffs[p0]; ti < poffs[p0 + pn]; ++ti) {
                    const auto& t = bkt[ti];
                    std::memcpy(raw_rows.data() + static_cast<size_t>(t.raw_i) * 264u,
                                base + static_cast<size_t>(t.page_i - p0) * 4096u + t.in_p, 264u);
                }
            }
            if (use_cache && !res.misses.empty()) {
                std::unordered_set<uint64_t> seen;
                std::vector<ds41::engram::EngramMiss> uniq;
                for (const auto& m : res.misses) {
                    if (seen.insert(m.key.ngram_hash).second) uniq.push_back(m);
                }
                cache.commit_misses(uniq);
            }
        }

        if (K >= 512u) {
            pool.parallel_for(K, 128u, [&](size_t s, size_t e) {
                for (size_t i = s; i < e; ++i) {
                    const uint8_t* r = raw_rows.data() + i * 264u;
                    dequant_lut(r, r + 256u, h_new_pin + static_cast<size_t>(owned_idx[i]) * 256u);
                }
            });
        } else {
            for (size_t i = 0; i < K; ++i) {
                const uint8_t* r = raw_rows.data() + i * 264u;
                dequant_lut(r, r + 256u, h_new_pin + static_cast<size_t>(owned_idx[i]) * 256u);
            }
        }

        for (int m0 = 0; m0 < M; m0 += 256) {
            const int mc = std::min(256, M - m0);
            cudaMemcpyAsync(d_engram, h_new_pin + static_cast<size_t>(m0) * 6144u,
                            static_cast<size_t>(mc) * 6144u * 2u, cudaMemcpyHostToDevice, stream);
        }
        cudaStreamSynchronize(stream);
    };

    // 1. M=2048 Prefill (1 layer, x2 for both L1+L14)
    {
        auto ids = make_row_ids(2048, 12345ULL);
        std::vector<__nv_bfloat16> ref_out;
        auto t0 = std::chrono::steady_clock::now();
        run_old(ids, 2048, ref_out);
        auto t1 = std::chrono::steady_clock::now();
        cache.clear_tier2();
        auto t2 = std::chrono::steady_clock::now();
        run_new(ids, 2048, true); // cold
        auto t3 = std::chrono::steady_clock::now();
        // Verify 0-ULP bit-exactness on COLD pass!
        size_t diffs_cold = 0;
        const auto* p_ref = reinterpret_cast<const uint16_t*>(ref_out.data());
        const auto* p_new = reinterpret_cast<const uint16_t*>(h_new_pin);
        for (size_t i = 0; i < ref_out.size(); ++i) if (p_ref[i] != p_new[i]) ++diffs_cold;

        auto t4 = std::chrono::steady_clock::now();
        run_new(ids, 2048, true); // warm (HotCache replay)
        auto t5 = std::chrono::steady_clock::now();
        size_t diffs_warm = 0;
        for (size_t i = 0; i < ref_out.size(); ++i) if (p_ref[i] != p_new[i]) ++diffs_warm;

        double old_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        double cold_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
        double warm_ms = std::chrono::duration<double, std::milli>(t5 - t4).count();
        printf("  Prefill M=2048 (1L): BEFORE=%.2f ms | AFTER(cold)=%.2f ms (%.1fx) | AFTER(warm)=%.2f ms (%.1fx) | diffs=%zu/%zu (%s)\n",
               old_ms, cold_ms, old_ms / std::max(cold_ms, 1e-6),
               warm_ms, old_ms / std::max(warm_ms, 1e-6),
               diffs_cold, diffs_warm, (diffs_cold == 0 && diffs_warm == 0) ? "PASS" : "FAIL");
        if (diffs_cold != 0 || diffs_warm != 0) std::exit(1);
    }

    // 2. M=6 Decode (exact apples-to-apples across 50 Zipf-mix batches, plus warm cache replay)
    {
        std::vector<std::vector<uint64_t>> batches;
        batches.reserve(50);
        for (int it = 0; it < 50; ++it) batches.push_back(make_row_ids(6, 90000ULL + it * 1000ULL));

        std::vector<__nv_bfloat16> ref_out;
        run_old(batches[0], 6, ref_out);
        auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < 50; ++it) run_old(batches[it], 6, ref_out);
        auto t1 = std::chrono::steady_clock::now();

        cache.clear_tier2();
        auto t2 = std::chrono::steady_clock::now();
        for (int it = 0; it < 50; ++it) run_new(batches[it], 6, true);
        auto t3 = std::chrono::steady_clock::now();

        // Warm cache replay over the same 50 batches
        auto t4 = std::chrono::steady_clock::now();
        for (int it = 0; it < 50; ++it) run_new(batches[it], 6, true);
        auto t5 = std::chrono::steady_clock::now();

        double old_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / 50.0;
        double cold_ms = std::chrono::duration<double, std::milli>(t3 - t2).count() / 50.0;
        double warm_ms = std::chrono::duration<double, std::milli>(t5 - t4).count() / 50.0;
        printf("  Decode  M=6    (1L): BEFORE(Zipf-mix)=%.3f ms | AFTER(Zipf-mix)=%.3f ms (%.1fx) | AFTER(warm)=%.3f ms (%.1fx)\n",
               old_ms, cold_ms, old_ms / std::max(cold_ms, 1e-6),
               warm_ms, old_ms / std::max(warm_ms, 1e-6));
    }

    cudaStreamDestroy(stream);
    cudaFreeHost(h_new_pin);
    cudaFree(d_engram);
    old_rdr.close();
    new_rdr.close();
    ::unlink(shard_path.c_str());
}

} // namespace

int main() {
    init_lut();
    BenchPool pool(8);
    probe_ibv_pinned_mr();
    bench_allreduce(pool);
    bench_engram(pool, "/tmp/ds41_cluster_opt/engram_bench_160m.bin");
    printf("\n[ALL BENCHMARKS & 0-ULP CHECKS PASSED]\n");
    return 0;
}
