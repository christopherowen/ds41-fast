// nvcc -O3 -std=c++17 -gencode arch=compute_121a,code=sm_121a -Iinclude tests/test_w1w3_hybrid_raw_gpu.cu -lcuda -o raw
// Each W1/W3 implementation must emit identical FP8 activations and scales
// with an unpacked UE8M0 matrix or a hybrid stream containing the same rows.
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#include "ds41_pack.h"
#include "ds41_prefill_w1w3_tiled.cuh"

namespace {
namespace w = ds41::prefill_w1w3_p24d;
namespace t = ds41::prefill_moe_tma;
constexpr int H = 5120, I = 192, E = 6, M = 129, K = H / 32;
constexpr int pairs = E * M, cap = 4096;

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(2);
    }
}

template<class T> struct Buffer {
    T* p = nullptr;
    explicit Buffer(size_t n) { check(cudaMallocManaged(&p, sizeof(T)*n)); }
    Buffer(const Buffer&) = delete;
    ~Buffer() { check(cudaFree(p)); }
};

struct Weights {
    Buffer<uint8_t> data{E*I*H/2}, raw{E*I*K}, encoded{E*I*(K+1)};
    Buffer<uint32_t> offsets{E*I};
    Buffer<const uint8_t*> plain{E}, hybrid{E};
    Buffer<const uint32_t*> rows{E};
    uint8_t tm[128];

    explicit Weights(unsigned seed) {
        std::mt19937 rng(seed);
        for (int i=0; i<E*I*H/2; ++i) data.p[i] = uint8_t(rng());
        CUtensorMap map{};
        if (!t::encode_tma_2d_u8_raw(map, data.p, H/2, E*I, H/2, 64, 96,
                CU_TENSOR_MAP_SWIZZLE_64B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B)) {
            std::fprintf(stderr, "Cannot encode TMA descriptor\n");
            std::exit(2);
        }
        std::memcpy(tm, &map, sizeof(tm));
        for (int e=0; e<E; ++e) {
            uint8_t* dst = encoded.p + e*I*(K+1);
            plain.p[e] = raw.p + e*I*K;
            hybrid.p[e] = dst;
            rows.p[e] = offsets.p + e*I;
            for (int c=0; c<I; ++c) {
                // Raw rows at both ends and inside the stream. Odd row
                // lengths also exercise unaligned compressed payloads.
                const bool fallback = c == I-1 || c % 41 == 0;
                const int width = 1 + (c & 1);
                const int row = e*I + c;
                offsets.p[row] = uint32_t(dst - hybrid.p[e]);
                *dst++ = fallback ? ds41::pack::kScaleRowRaw :
                    (width == 1 ? ds41::pack::kScaleRow1Bit : ds41::pack::kScaleRow2Bit);
                if (!fallback) {
                    *dst++ = 120;
                    std::memset(dst, 0, width*K/8);
                }
                for (int k=0; k<K; ++k) {
                    uint8_t v = fallback ? 118 + (k*7 + row)%9 : 120 + rng()%(1 << width);
                    raw.p[row*K+k] = v;
                    if (fallback) dst[k] = v;
                    else dst[k*width/8] |= uint8_t((v-120) << (k*width%8));
                }
                dst += fallback ? K : width*K/8;
            }
        }
    }
};
} // namespace

int main() {
    check(cudaSetDevice(0));
    w::init_prefill_w1w3_p24d_kernel_attributes();
    t::init_prefill_moe_tma_kernel_attributes();
    Weights w1(8917), w3(1291);
    Buffer<uint8_t> x(M*H), xs(M*K), out(pairs*I), scales(pairs*I/32);
    Buffer<float> rw(pairs);
    Buffer<int> tokens(pairs), offsets(E+1), ids(E), active(1), jobs(1);
    Buffer<int> expert(2*E), first(2*E), count(1);
    Buffer<w::P24dWorkItem> items(cap);
    std::mt19937 rng(104);
    for (int i=0; i<M*H; ++i) x.p[i] = uint8_t(rng() & 0xbf);
    for (int i=0; i<M*K; ++i) xs.p[i] = uint8_t(124 + rng()%3);
    for (int i=0; i<pairs; ++i) {
        tokens.p[i] = i%M;
        rw.p[i] = 1.f/6;
    }
    for (int i=0; i<E; ++i) {
        offsets.p[i] = i*M;
        ids.p[i] = i;
        expert.p[2*i] = expert.p[2*i+1] = i;
        first.p[2*i] = 0;
        first.p[2*i+1] = 128;
    }
    offsets.p[E] = pairs;
    *active.p = E;
    *count.p = 2*E;
    bool ok = true;
    for (int path=0; path<3; ++path) {
        std::vector<uint8_t> ref, sc;
        for (int mask=0; mask<4; ++mask) {
            auto* s1 = mask & 1 ? w1.hybrid.p : w1.plain.p;
            auto* s3 = mask & 2 ? w3.hybrid.p : w3.plain.p;
            auto* o1 = mask & 1 ? w1.rows.p : nullptr;
            auto* o3 = mask & 2 ? w3.rows.p : nullptr;
            check(cudaMemset(out.p, mask ? 0x55 : 0xaa, pairs*I));
            check(cudaMemset(scales.p, mask ? 0x55 : 0xaa, pairs*I/32));
            if (path == 0) {
                t::launch_prefill_moe_w1w3_tma(x.p, xs.p, tokens.p, rw.p, offsets.p, ids.p,
                    expert.p, first.p, count.p, 2*E, 128, nullptr, s1, o1, nullptr, s3, o3,
                    w1.tm, w3.tm, true, out.p, scales.p, H, I, nullptr);
            } else {
                w::launch_prefill_moe_w1w3_p24d(x.p, xs.p, tokens.p, rw.p, offsets.p, ids.p,
                    active.p, items.p, jobs.p, cap, M, nullptr, s1, o1, nullptr, s3, o3,
                    w1.tm, w3.tm, true, out.p, scales.p, H, I, nullptr, nullptr, 0, 0, path-1);
            }
            check(cudaGetLastError());
            check(cudaDeviceSynchronize());
            if (!mask) {
                ref.assign(out.p, out.p+pairs*I);
                sc.assign(scales.p, scales.p+pairs*I/32);
                continue;
            }
            const bool same = std::equal(ref.begin(), ref.end(), out.p) &&
                              std::equal(sc.begin(), sc.end(), scales.p);
            std::printf("%s mask=%d %s\n", path == 0 ? "P18C" : path == 1 ? "P24D384" : "P24DWS",
                        mask, same ? "PASS" : "FAIL");
            ok &= same;
        }
    }
    return ok ? 0 : 1;
}
