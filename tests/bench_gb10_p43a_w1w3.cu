// nvcc -O3 -std=c++17 -arch=sm_121a -I. -Iinclude tests/bench_gb10_p43a_w1w3.cu -lcuda -o /tmp/p43a
// Standalone, no model files. Time the production queue build + W1W3.
// Also compare the prebuilt queue path used by the packed A/B CSR scan.
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#include "ds41_prefill_w1w3_p24d.cuh"

namespace ds41::runtime {
#include "ds41_prefill_csr_scan_ab.cuh"
}

namespace {
namespace w = ds41::prefill_w1w3_p24d;
constexpr int E = ds41::kNumRoutedExperts, H = ds41::kHiddenSize, K = ds41::kTopK;
constexpr int I = 576, stride = 5376, scale_bytes = 2 + H / 256;
static_assert(E == 384 && H == 5120 && K == 6);

#define CUDA_OK(call) do { cudaError_t err = (call); if (err != cudaSuccess) { \
    std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #call, cudaGetErrorString(err)); \
    std::exit(1); } } while (0)

template<class T> struct Device {
    T* p = nullptr;
    explicit Device(size_t n) { CUDA_OK(cudaMalloc(&p, n * sizeof(T))); }
    explicit Device(const std::vector<T>& v) : Device(v.size()) {
        CUDA_OK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
    Device(const Device&) = delete;
    ~Device() { CUDA_OK(cudaFree(p)); }
};

__device__ unsigned mix(unsigned x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    return x * 0x846ca68bu;
}

__global__ void fill_weights(uint8_t* data, unsigned seed) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < E * I * (H / 2);
         i += gridDim.x * blockDim.x)
        data[i] = mix(i + seed) >> 24; // two E2M1 values
}

// Hybrid mode 1: a UE8M0 base and 160 one-bit deltas per output column.
__global__ void fill_scales(uint8_t* s, uint32_t* off, const uint8_t** sp,
                            const uint32_t** op, unsigned seed) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= E * I) return;
    if (row < E) {
        sp[row] = s + row * I * scale_bytes;
        op[row] = off + row * I;
    }
    off[row] = (row % I) * scale_bytes;
    uint8_t* dst = s + row * scale_bytes;
    dst[0] = 1;
    dst[1] = 120 + mix(seed + row) % 3;
    for (int j = 2; j < scale_bytes; ++j) dst[j] = mix(seed + row * scale_bytes + j) >> 24;
}

struct Weights {
    Device<uint8_t> data{E * I * (H / 2)}, scales{E * I * scale_bytes};
    Device<uint32_t> offsets{E * I};
    Device<const uint8_t*> sp{E};
    Device<const uint32_t*> op{E};
    uint8_t tm[128];
    explicit Weights(unsigned seed) {
        fill_weights<<<1024, 256>>>(data.p, seed);
        fill_scales<<<(E * I + 255) / 256, 256>>>(scales.p, offsets.p, sp.p, op.p, seed);
        CUDA_OK(cudaGetLastError());
        CUtensorMap t{};
        if (!ds41::prefill_moe_tma::encode_tma_2d_u8_raw(t, data.p, H / 2, E * I, H / 2,
                64, 96, CU_TENSOR_MAP_SWIZZLE_64B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B)) {
            std::fprintf(stderr, "Stacked TMA encoding failed\n");
            std::exit(1);
        }
        std::memcpy(tm, &t, sizeof(t));
    }
};

__global__ void fill_input(uint8_t* x, int m) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < m * stride; i += gridDim.x * blockDim.x) {
        const unsigned r = mix(i + 1009u) >> 24;
        x[i] = i % stride < H ? (r & 0xbf) : 124 + r % 3;
    }
}

size_t bit_diffs(const std::vector<uint8_t>& ref, const uint8_t* gpu) {
    std::vector<uint8_t> got(ref.size());
    CUDA_OK(cudaMemcpy(got.data(), gpu, got.size(), cudaMemcpyDeviceToHost));
    size_t bits = 0;
    for (size_t j = 0; j < ref.size(); ++j) bits += __builtin_popcount(ref[j] ^ got[j]);
    return bits;
}

void bench(int m, const Weights& w1, const Weights& w3) {
    const int split = m == 16384 ? 9344 : m / 2;
    const bool sized = ds41::p41h::encoder_sized(m, m != 16384, -1, ds41::p41h::kSizedMaxM);
    const int pairs = m * K, cap = ds41::p37b::queue_capacity(w::compute_max_work_items(m, I), 3);
    std::mt19937 rng(43);
    std::vector<double> prob(E);
    for (int e = 0; e < E; ++e) prob[e] = std::pow(e + 1., -0.85);
    // Expert IDs are not popularity ranks. Sample six distinct experts per token.
    std::shuffle(prob.begin(), prob.end(), rng);
    std::discrete_distribution<int> pick(prob.begin(), prob.end());
    std::vector<std::vector<int>> by_expert(E);
    std::vector<int> a(ds41::runtime::kP16aCsrBlocks * E), b(a.size());
    for (int t = 0; t < m; ++t) {
        for (int k = 0; k < K; ++k) {
            int e;
            do { e = pick(rng); } while (!by_expert[e].empty() && by_expert[e].back() == t);
            by_expert[e].push_back(t);
            ++(t < split ? a : b)[e];
        }
    }
    std::vector<int> ids(E), offs(E + 1, pairs), rows;
    std::vector<float> rw(pairs);
    int active = 0, detached = 0;
    for (int e = 0; e < E; ++e) {
        const auto& tokens = by_expert[e];
        if (tokens.empty()) continue;
        offs[active] = int(rows.size());
        ids[active++] = e;
        rows.insert(rows.end(), tokens.begin(), tokens.end());
        detached += sized && tokens.size() > 96 && ds41::p37b::tail_tile(int(tokens.size()), -1) < 96;
    }
    for (float& v : rw) v = (1 + rng() % 63) / 192.f;
    Device<int> d_rows(rows), d_offs(offs), d_ids(ids), nactive(1), jobs(1), mid(E + 1);
    Device<float> d_rw(rw);
    Device<w::P24dWorkItem> items(cap);
    Device<uint8_t> x(m * stride), out(pairs * I), sc(pairs * I / 32);
    CUDA_OK(cudaMemcpy(nactive.p, &active, sizeof(active), cudaMemcpyHostToDevice));
    fill_input<<<512, 256>>>(x.p, m);
    CUDA_OK(cudaGetLastError());

    auto run = [&](bool candidate, bool ready = false) {
        w::launch_prefill_moe_w1w3_p24d(x.p, x.p + H, d_rows.p, d_rw.p, d_offs.p, d_ids.p,
            nactive.p, items.p, jobs.p, cap, m, nullptr, w1.sp.p, w1.op.p, nullptr, w3.sp.p, w3.op.p,
            w1.tm, w3.tm, true, out.p, sc.p, H, I, nullptr, x.p + split * stride, split, stride,
            -1, ready, sized, -1, false, candidate);
        CUDA_OK(cudaGetLastError());
    };
    auto main_queue = [&] {
        int n = 0;
        CUDA_OK(cudaMemcpy(&n, jobs.p, sizeof(n), cudaMemcpyDeviceToHost));
        if (n <= 0 || n > w::compute_max_work_items(m, I)) {
            std::fprintf(stderr, "M=%d invalid M96 queue size %d\n", m, n);
            std::exit(2);
        }
        std::vector<uint8_t> bytes(n * sizeof(w::P24dWorkItem));
        CUDA_OK(cudaMemcpy(bytes.data(), items.p, bytes.size(), cudaMemcpyDeviceToHost));
        return bytes;
    };

    std::vector<uint8_t> ref(pairs * I), scales(pairs * I / 32);
    CUDA_OK(cudaMemset(out.p, 0x55, ref.size()));
    CUDA_OK(cudaMemset(sc.p, 0x55, scales.size()));
    run(false);
    auto previous = main_queue();
    CUDA_OK(cudaMemcpy(ref.data(), out.p, ref.size(), cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(scales.data(), sc.p, scales.size(), cudaMemcpyDeviceToHost));
    for (bool ready : {false, true}) {
        CUDA_OK(cudaMemset(items.p, 0, cap * sizeof(w::P24dWorkItem)));
        CUDA_OK(cudaMemset(jobs.p, 0, sizeof(int)));
        CUDA_OK(cudaMemset(out.p, 0xaa, ref.size()));
        CUDA_OK(cudaMemset(sc.p, 0xaa, scales.size()));
        if (ready) {
            Device<int> da(a), db(b);
            const w::CsrWork96 work{items.p, jobs.p, 3, cap, false, sized, -1, 1, true};
            ds41::runtime::rt_moe_pack_csr_scan_ab_kernel<false><<<1, E>>>(
                da.p, db.p, d_ids.p, d_offs.p, mid.p, nactive.p, 0, 0,
                nullptr, nullptr, nullptr, nullptr, work);
            CUDA_OK(cudaGetLastError());
        }
        run(true, ready);
        // P43A must differ from baseline on this skew, and both P43A
        // builders must emit the same sequence of work items.
        auto current = main_queue();
        if ((current == previous) != ready) {
            std::fprintf(stderr, "M=%d %s\n", m, ready ? "CSR queue mismatch" : "P43A inactive");
            std::exit(2);
        }
        previous.swap(current);
        const size_t fp = bit_diffs(ref, out.p), ue = bit_diffs(scales, sc.p);
        std::printf("M=%d %s FP8_bit_diffs=%zu UE8M0_bit_diffs=%zu\n",
                    m, ready ? "CSR" : "standalone", fp, ue);
        if (fp || ue) std::exit(2);
    }

    cudaEvent_t start, stop;
    CUDA_OK(cudaEventCreate(&start));
    CUDA_OK(cudaEventCreate(&stop));
    std::vector<float> ms[2];
    // Each pass streams >1 GiB of weights. Alternate order to limit clock bias.
    for (int rep = -3; rep < 15; ++rep) {
        for (int j = 0; j < 2; ++j) {
            const int which = j ^ (rep & 1);
            CUDA_OK(cudaEventRecord(start));
            run(which != 0);
            CUDA_OK(cudaEventRecord(stop));
            CUDA_OK(cudaEventSynchronize(stop));
            float dt;
            CUDA_OK(cudaEventElapsedTime(&dt, start, stop));
            if (rep >= 0) ms[which].push_back(dt);
        }
    }
    for (auto& sample : ms) std::sort(sample.begin(), sample.end());
    const double base = ms[0][7], fast = ms[1][7];
    std::printf("M=%d active=%d sized=%d rejoined=%d 0-ULP P24D=%.6f ms P43A=%.6f ms "
                "speedup=%.6fx saved=%+.6f ms/layer\n", m, active, int(sized), detached,
                base, fast, base / fast, base - fast);
    CUDA_OK(cudaEventDestroy(start));
    CUDA_OK(cudaEventDestroy(stop));
}
} // namespace

int main() {
    setenv("DS41_BATCH_INVARIANT_EXACT", "1", 1);
    setenv("DS41_PP_W1W3_P43A", "1", 1);
    unsetenv("DS41_W1W3_P24D_GRP");
    unsetenv("DS41_P24D_MTILE_REUSE");
    CUDA_OK(cudaSetDevice(0));
    cudaDeviceProp dev{};
    CUDA_OK(cudaGetDeviceProperties(&dev, 0));
    if (dev.major != 12 || dev.minor != 1 || dev.multiProcessorCount != 48) {
        std::fprintf(stderr, "Expected GB10 sm_121a with 48 SMs, got %s\n", dev.name);
        return 1;
    }
    w::init_prefill_w1w3_p24d_kernel_attributes();
    const Weights w1(12893), w3(789107);
    std::puts("Zipf 0.85, top-6, 384 experts, H=5120 I_rank=576, hybrid M1, median of 15");
    for (int m : {4096, 8192, 16384}) {
        if (!w::env_w1w3_p43a() || !w::use_p43a(m, H, I, false, 1, -1)) return 1;
        bench(m, w1, w3);
    }
}
