// nvcc -std=c++17 -O3 -arch=sm_121a -Iinclude tests/bench_gb10_p43b_prefill_fuse.cu -o /tmp/p43b
// No model, engine, or TP peers needed. Compare the production P21B + P13D
// path with the same mHC and router kernels specialized for P43B.
#include "mhc_gpu_fixture.cuh"
#include "ds41_prefill_attn_opt.cuh"
#include "ds41_prefill_mhc_p21b.cuh"
#include "ds41_prefill_pingpong.hpp"

namespace ds41::runtime {
namespace {
#define DS41_PREFILL_MHC_P21B_DEFINE_KERNELS 1
#include "ds41_prefill_mhc_p21b.cuh"
#undef DS41_PREFILL_MHC_P21B_DEFINE_KERNELS

using BF = __nv_bfloat16;
using Count = unsigned long long;
constexpr int H = kHiddenSize, E = kNumRoutedExperts;
constexpr int AG = prefill_p21b::kMoeAgRowBytes;
constexpr int MAX_ROWS = 16384;

template<class T>
struct Buffer {
    T* p;
    explicit Buffer(size_t n) { CHECK_CUDA(cudaMalloc(&p, sizeof(T) * n)); }
    ~Buffer() { CHECK_CUDA(cudaFree(p)); }
    Buffer(const Buffer&) = delete;
};

template<class T>
__global__ void fill(T* dst, int n, unsigned seed, float center, float span) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        unsigned v = i + seed;
        v = (v ^ (v >> 16)) * 0x7feb352du;
        v = (v ^ (v >> 15)) * 0x846ca68bu;
        const float u = float(int((v ^ (v >> 16)) & 65535) - 32768) / 32768.f;
        dst[i] = T(center + span * u);
    }
}

// Reuse the production register arithmetic to expose the otherwise private
// normalized BF16 tile for parity only. This kernel is outside all timings.
__global__ void check_norm(BF* mix, const BF* norm, const float* inv, int rows) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < rows * (H / 8); i += blockDim.x * gridDim.x) {
        const int row = i / (H / 8), col = i * 8 % H;
        uint4 v = reinterpret_cast<uint4*>(mix)[i];
        prefill_attn_opt::pa_ffn_norm_p43b(v, *reinterpret_cast<const uint4*>(norm + col),
                                           inv[row], row, col, rows, false, {});
        reinterpret_cast<uint4*>(mix)[i] = v;
    }
}

__global__ void bitdiff(const unsigned* a, const unsigned* b, int words, Count* out) {
    unsigned local = 0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < words; i += gridDim.x * blockDim.x)
        local += __popc(a[i] ^ b[i]);
    if (local) atomicAdd(out, Count(local));
}

struct Output {
    Buffer<BF> x{MAX_ROWS * H};
    Buffer<float> coeff{MAX_ROWS * 24}, scores{MAX_ROWS * E};
    Buffer<uint8_t> fp8{MAX_ROWS * H}, sc{MAX_ROWS * (H / 32)}, packed{MAX_ROWS * AG};
    void poison(int rows, int stride, int value) {
        CHECK_CUDA(cudaMemset(x.p, value, rows * H * 2));
        CHECK_CUDA(cudaMemset(coeff.p, value, rows * 24 * 4));
        CHECK_CUDA(cudaMemset(scores.p, value, rows * E * 4));
        CHECK_CUDA(cudaMemset(fp8.p, value, rows * H));
        CHECK_CUDA(cudaMemset(sc.p, value, rows * (H / 32)));
        CHECK_CUDA(cudaMemset(packed.p, value, rows * stride));
        // Top-6 and padding must not be touched by either kernel.
        CHECK_CUDA(cudaMemset2D(packed.p + H + H / 32, stride, 0x39, stride - H - H / 32, rows));
    }
};

struct Bench {
    Buffer<BF> h4{MAX_ROWS * 4 * H}, sub{MAX_ROWS * H}, norm{H}, gate{E * H};
    Buffer<float> pm{MAX_ROWS * 4}, post{MAX_ROWS * 4}, comb{MAX_ROWS * 16};
    Buffer<float> fn{24 * 4 * H}, scale{3}, base{24}, inv{MAX_ROWS};
    Buffer<uint4> hilo{prefill_p21b::kHcFnHiloScratchBytes / sizeof(uint4)};
    Buffer<BF> scratch{96 * 16 * H};
    Buffer<Count> diffs{1};
    Output ref, opt;

    Bench() {
        fill<<<1024, 256>>>(h4.p, MAX_ROWS * 4 * H, 3, 0.f, 2.f);
        fill<<<1024, 256>>>(sub.p, MAX_ROWS * H, 7, 0.f, 1.f);
        fill<<<32, 256>>>(norm.p, H, 91, 1.f, 0.75f);
        fill<<<256, 256>>>(gate.p, E * H, 8, 0.f, 0.03f);
        fill<<<256, 256>>>(pm.p, MAX_ROWS * 4, 11, 0.5f, 0.5f);
        fill<<<256, 256>>>(post.p, MAX_ROWS * 4, 15, 1.f, 1.f);
        fill<<<256, 256>>>(comb.p, MAX_ROWS * 16, 29, 0.25f, 0.25f);
        fill<<<256, 256>>>(fn.p, 24 * 4 * H, 37, 0.f, 0.005f);
        fill<<<1, 32>>>(scale.p, 3, 42, 0.5f, 0.25f);
        fill<<<1, 32>>>(base.p, 24, 55, 0.f, 1.f);
        CHECK_CUDA(cudaMemset(pm.p, 0, 4 * sizeof(float))); // zero row / scale floor
        const BF extremes[] = {__float2bfloat16(1e-22f), __float2bfloat16(1e19f)};
        CHECK_CUDA(cudaMemcpy(h4.p + 4 * H, extremes, sizeof(extremes), cudaMemcpyHostToDevice));
        rt_mhc_presplit_hc_fn_f32_p21b_kernel<<<H / 64, 256>>>(fn.p, hilo.p, H);
        CHECK_CUDA(cudaDeviceSynchronize());
    }

    template<bool Fuse>
    void run(int rows, int offset, int stride, bool local, bool separate) {
        Output& o = Fuse ? opt : ref;
        const int grid = prefill_p21b::mhc_p21b_grid(rows, 48, 1);
        auto* x = o.x.p + offset * H;
        auto* c = o.coeff.p + offset * 24;
        auto* scores = o.scores.p + offset * E;
        auto* fp8 = local ? o.fp8.p + offset * H : nullptr;
        auto* sc = local ? o.sc.p + offset * (H / 32) : nullptr;
        auto* packed = o.packed.p + offset * stride;
        rt_mhc_p21b_128t_kernel<0, Fuse><<<grid, 128>>>(
            h4.p + offset * 4 * H, sub.p + offset * H, post.p + offset * 4, comb.p + offset * 16,
            nullptr, nullptr, nullptr, pm.p + offset * 4, hilo.p, scale.p, pack::DTYPE_F32,
            base.p, pack::DTYPE_F32, norm.p, nullptr, c, c + rows * 4, c + rows * 8,
            separate ? scratch.p : nullptr, x, fp8, sc, packed, rows, H, kRmsNormEps,
            1, true, 0, 0, stride, inv.p + offset);
        CHECK_CUDA(cudaGetLastError());
        if constexpr (Fuse) {
            prefill_attn_opt::launch_ffn_router_p43b(x, gate.p, scores, rows,
                {norm.p, inv.p + offset, fp8, sc, packed, stride}, nullptr);
            CHECK_CUDA(cudaGetLastError());
        } else {
            CHECK_CUDA((prefill_attn_opt::launch_prefill_bf16_opt<false, 2>(
                x, gate.p, scores, rows, E, H, 1.f, nullptr, nullptr)));
        }
    }

    void test(int m, int rows, int split, int stride, bool local, const char* label, bool separate = true) {
        auto layer = [&](auto fuse) {
            constexpr bool F = decltype(fuse)::value;
            run<F>(split ? split : rows, 0, stride, local, separate);
            if (split) run<F>(rows - split, split, stride, local, true);
        };
        ref.poison(rows, stride, 0xaa);
        opt.poison(rows, stride, 0x55);
        layer(std::false_type{});
        layer(std::true_type{});
        check_norm<<<512, 256>>>(opt.x.p, norm.p, inv.p, rows);
        CHECK_CUDA(cudaGetLastError());
        auto compare = [&](const char* name, const void* a, const void* b, int bytes) {
            CHECK_CUDA(cudaMemset(diffs.p, 0, sizeof(Count)));
            bitdiff<<<512, 256>>>(static_cast<const unsigned*>(a), static_cast<const unsigned*>(b),
                                   bytes / 4, diffs.p);
            Count count;
            CHECK_CUDA(cudaMemcpy(&count, diffs.p, sizeof(count), cudaMemcpyDeviceToHost));
            if (count) {
                std::fprintf(stderr, "FAIL M=%d %s %s bit_diffs=%llu\n", m, label, name, count);
                std::exit(1);
            }
        };
        compare("mHC", ref.coeff.p, opt.coeff.p, rows * 24 * 4);
        compare("BF16", ref.x.p, opt.x.p, rows * H * 2);
        compare("router", ref.scores.p, opt.scores.p, rows * E * 4);
        compare("packed", ref.packed.p, opt.packed.p, rows * stride);
        if (local) {
            compare("FP8", ref.fp8.p, opt.fp8.p, rows * H);
            compare("scales", ref.sc.p, opt.sc.p, rows * (H / 32));
        }
        if (split) {
            // BINV: compare both halves to an unsplit baseline on identical inputs.
            run<false>(rows, 0, stride, false, true);
            compare("BINV BF16", ref.x.p, opt.x.p, rows * H * 2);
            compare("BINV router", ref.scores.p, opt.scores.p, rows * E * 4);
            compare("BINV packed", ref.packed.p, opt.packed.p, rows * stride);
        }
        std::printf("M=%d H=%d %s rows=%d split=%d bit_diffs=0 (0-ULP)", m, H, label, rows, split);
        if (!separate) { std::puts(""); return; }
        cudaEvent_t start, stop;
        CHECK_CUDA(cudaEventCreate(&start));
        CHECK_CUDA(cudaEventCreate(&stop));
        auto time40 = [&](auto fuse) {
            layer(fuse);
            CHECK_CUDA(cudaEventRecord(start));
            for (int i = 0; i < 40; ++i) layer(fuse);
            CHECK_CUDA(cudaEventRecord(stop));
            CHECK_CUDA(cudaEventSynchronize(stop));
            float ms;
            CHECK_CUDA(cudaEventElapsedTime(&ms, start, stop));
            return ms;
        };
        float a[5], b[5];
        for (int i = 0; i < 5; ++i) {
            if (i % 2 == 0) a[i] = time40(std::false_type{});
            b[i] = time40(std::true_type{});
            if (i % 2 != 0) a[i] = time40(std::false_type{});
        }
        std::sort(a, a + 5);
        std::sort(b, b + 5);
        std::printf(" base=%.6f ms P43B=%.6f ms saved=%.6f ms | 40L base=%.6f ms P43B=%.6f ms saved=%.6f ms\n",
                    a[2] / 40., b[2] / 40., (a[2] - b[2]) / 40., a[2], b[2], a[2] - b[2]);
        CHECK_CUDA(cudaEventDestroy(start));
        CHECK_CUDA(cudaEventDestroy(stop));
    }
};
} // namespace
} // namespace ds41::runtime

int main() {
    ds41::runtime::Bench bench;
    std::puts("FFN mHC through router scores, median of five 40-layer runs, no collectives");
    bench.test(2052, 513, 0, ds41::prefill_p21b::kMoeAgLegacyRowBytes, true, "tail/in-place", false);
    for (int m : {4096, 8192, 16384}) {
        bench.test(m, m, 0, ds41::prefill_p21b::kMoeAgRowBytes, true, "full");
        bench.test(m, m / 4, 0, ds41::prefill_p21b::kMoeAgLegacyRowBytes, true, "TP4 single");
        const auto split = ds41::pingpong::compute_h16_asymmetric_split(m);
        bench.test(m, m / 4, split.a_tokens / 4, ds41::prefill_p21b::kMoeAgRowBytes, false, "TP4 ping-pong");
    }
}
