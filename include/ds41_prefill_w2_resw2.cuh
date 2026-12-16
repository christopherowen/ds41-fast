#pragma once

// Pass 42C. A queue entry owns a complete (compact expert, N256) projection.
// The queue is in ascending expert order, like the six canonical router slots.
// A waiting CTA can therefore depend only on work already claimed. Do not use
// blockIdx or a load-balanced W1/W3 tile order to assign these jobs.
#include "ds41_config.h"
#include "ds41_prefill_w2_direct_mr_plan.hpp"
#ifdef __CUDACC__
#include "ds41_gpu_direct_ring.hpp"
#include <cuda_runtime.h>
#define DS41_RES_HD __host__ __device__ __forceinline__
#else
#define DS41_RES_HD inline
#endif

namespace ds41::prefill_p42a {

constexpr int M = 64, N = 256, K = 576, Blocks = K / 32;
constexpr int Threads = 512, Warps = Threads / 32, Groups = (Blocks + 3) / 4;
constexpr int Accumulators = M * N / Threads;
static_assert(kTopK == 6 && kHiddenSize == 5120 && Warps == 16 && Accumulators == 32);

struct alignas(16) Shared {
    uint8_t w[N * K / 2];
    uint32_t sfb[Groups][N];
    union {
        uint8_t a[2][M * 128];
        float out[Warps * N];
    };
    uint32_t sfa[Groups][M];
    int32_t token[M];
    uint8_t slot[M];
    int job;
};
static_assert(sizeof(Shared) <= 96 * 1024);

inline bool enabled() noexcept {
    const char* s = std::getenv("DS41_W2_P42A_RESW2");
    return s && s[0] == '1' && s[1] == '\0';
}

constexpr bool supported(int major, int minor, size_t optin) {
    return major == 12 && minor == 1 && optin >= sizeof(Shared);
}

constexpr bool eligible(bool ready, int mode, int binv, int rows, int h, int k,
                        uintptr_t act, uintptr_t scales) {
    return ready && (mode == 1 || mode == 4) && binv == 1 && rows > 0 && rows <= 16384 &&
           h == kHiddenSize && k == K && act && !(act & 15u) && scales && !(scales & 1u);
}

// Units are 16-byte vectors. Exchange adjacent blocks in every other
// four-column group so an eight-column B fragment spans all eight bank groups.
DS41_RES_HD constexpr int weight_vec(int col, int kb) {
    return col * Blocks + (kb ^ ((col >> 2) & 1));
}
DS41_RES_HD constexpr int act_vec(int row, int vec) {
    return row * 8 + (vec ^ (row & 7));
}
DS41_RES_HD constexpr int out_vec(int row, int vec) {
    return row * (N / 4) + (vec ^ ((row & 3) << 1));
}

// Raw rows have no tag. Offset tables point at tag 0 (literal), 1 or 2
// (base plus little-endian packed deltas). Match P24A's 255 sentinel.
DS41_RES_HD uint32_t scale_word(const uint8_t* src, bool tagged, int group) {
    const unsigned mode = tagged ? src[0] : 255u;
    const int first = 4 * group;
    uint32_t word = 0;
#ifdef __CUDACC__
    #pragma unroll
#endif
    for (int j = 0; j < 4; ++j) {
        const int b = first + j;
        unsigned v = 127;
        if (b < Blocks) {
            if (mode == 1) v = src[1] + ((src[2 + b / 8] >> (b % 8)) & 1u);
            else if (mode == 2) v = src[1] + ((src[2 + b / 4] >> (2 * (b % 4))) & 3u);
            else v = src[b + (mode != 255u)];
        }
        word |= v << (8 * j);
    }
    return word;
}

struct Band {
    int first, count;       // absolute N256 tile and fresh scratch width in tiles
    int stride, col_base;   // output row stride and absolute column origin, in floats
    bool in_band, discard;
    constexpr bool valid() const {
        return first >= 0 && first < kHiddenSize / N && count >= 1 &&
               count <= prefill_p16b::kDirectMrMaxSubNt && first + count <= kHiddenSize / N &&
               col_base >= 0 && col_base <= first * N && col_base % N == 0 &&
               stride % N == 0 && (first + count) * N - col_base <= stride;
    }
};

#ifdef __CUDACC__
struct Inputs {
    const uint8_t *act, *scale;
    const int32_t* tokens;
    const uint8_t* slots;
    const int32_t *starts, *ends, *active;
    int token_base;
    const uint8_t* const* weights;
    const uint8_t* const* scales;
    const uint32_t* const* offsets;
};

struct Output {
    const float* shared;
    float* scratch;
    uint32_t* tickets;
    float* local;
    uint32_t* counter;
    const comm::GpuRingDevState* ring = nullptr;
    int desc = 0, q_rows = 0, split = 0, a_rows = 0, b_rows = 0;
    // Nonzero only for two separately reserved A and B descriptors.
    size_t local_b_delta = 0;
};

__device__ __forceinline__ void copy16(void* dst, const void* src) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(addr), "l"(src) : "memory");
}

template<int Byte>
__device__ __forceinline__ void mma(float4& d, uint4 a, uint2 b, uint32_t sa, uint32_t sb) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    constexpr uint16_t bid = Byte, zero = 0;
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, "
        "%10, {%11,%12}, %13, {%14,%15};"
        : "+f"(d.x), "+f"(d.y), "+f"(d.z), "+f"(d.w)
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y),
          "r"(sa), "h"(bid), "h"(zero), "r"(sb), "h"(bid), "h"(zero));
#endif
}

// Each warp covers all 64 rows and 16 distinct columns. Reuse each
// expanded B fragment across up to four m16n8s, including partial tiles.
template<int Group, int Byte>
__device__ __forceinline__ void k32(const Shared& s, float4 (&d)[4][2], int valid) {
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int col0 = (threadIdx.x >> 5) * 16 + g;
    uint2 b[2];
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int c = col0 + 8 * j;
        const auto* p = reinterpret_cast<const uint16_t*>(s.w + 16 * weight_vec(c, Group * 4 + Byte));
        const uint32_t x = uint32_t(p[t]) | (uint32_t(p[t + 4]) << 16);
        const uint32_t lo = (x & 0x0f0f0f0fu) << 2, hi = (x & 0xf0f0f0f0u) >> 2;
        b[j] = make_uint2(__byte_perm(lo, hi, 0x5140), __byte_perm(lo, hi, 0x7362));
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) if (16 * i < valid) {
        const int idx = act_vec(i * 16 + (lane & 15), Byte * 2 + (lane >> 4));
        const auto addr = uint32_t(__cvta_generic_to_shared(s.a[Group & 1] + 16 * idx));
        uint4 a;
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w) : "r"(addr) : "memory");
        const uint32_t sa = s.sfa[Group][16 * i + g + 8 * (t & 1)];
        #pragma unroll
        for (int j = 0; j < 2; ++j)
            mma<Byte>(d[i][j], a, b[j], sa, s.sfb[Group][col0 + j * 8]);
    }
}

template<int Group>
__device__ __forceinline__ void project(Shared& s, const uint8_t* x, float4 (&d)[4][2], int valid) {
    if constexpr (Group + 1 < Groups) {
        const int r = threadIdx.x / 8, v = threadIdx.x % 8;
        if (r < valid && (Group < 3 || v < 4))
            copy16(s.a[(Group + 1) & 1] + 16 * act_vec(r, v), x + r * K + (Group + 1) * 128 + v * 16);
        asm volatile("cp.async.commit_group;" ::: "memory");
    }
    k32<Group, 0>(s, d, valid);
    k32<Group, 1>(s, d, valid);
    if constexpr (Group < 4) {
        k32<Group, 2>(s, d, valid);
        k32<Group, 3>(s, d, valid);
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        project<Group + 1>(s, x, d, valid);
    }
}

__device__ __forceinline__ float4 add(float4 a, float4 b) {
    return make_float4(__fadd_rn(a.x, b.x), __fadd_rn(a.y, b.y),
                       __fadd_rn(a.z, b.z), __fadd_rn(a.w, b.w));
}

// One warp per row. Only the sixth contribution may touch registered TX
// memory. Scratch and tickets always use the unsplit, launch-local token.
__device__ __forceinline__ void scatter(const Shared& s, Output o, Band band, int nt, int row,
                                        float4 a, float4 b) {
    const int lane = threadIdx.x & 31;
    const int tok = s.token[row], col = (band.first + nt) * N;
    const unsigned slot = s.slot[row];
    const size_t index = size_t(tok) * band.count + nt;
    uint32_t* ticket = o.tickets + index;
    float4* acc = reinterpret_cast<float4*>(o.scratch + index * N);
    if (slot || band.in_band || o.shared) {
        const float4* src = slot || band.in_band ? acc :
            reinterpret_cast<const float4*>(o.shared + size_t(tok) * kHiddenSize + col);
        a = add(__ldcg(src + lane), a);
        b = add(__ldcg(src + lane + 32), b);
    }
    if (slot < 5) {
        __stcg(acc + lane, a);
        __stcg(acc + lane + 32, b);
        asm volatile("fence.acq_rel.gpu;" ::: "memory");
        __syncwarp();
        if (!lane) asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(ticket), "r"(slot + 1) : "memory");
        return;
    }
    const int offset = col - band.col_base;
    float* dest;
    if (!o.ring) {
        dest = o.local + size_t(tok) * band.stride + offset;
    } else {
        const bool dual = o.local_b_delta != 0, to_b = dual && tok >= o.split;
        const auto& tx = o.ring->direct_tx_slot[(o.desc + int(to_b)) % comm::kGpuDirectRingSlots];
        const int rows = to_b ? o.b_rows : o.q_rows;
        const auto m = prefill_p16b::w2_direct_mr_map_token(
            to_b ? tok - o.split : tok, tx.self_rank, rows, band.stride, offset,
            dual ? 0 : o.split, o.a_rows, o.b_rows);
        if (m.peer_k < 0) dest = o.local + (to_b ? o.local_b_delta : 0) + m.elem_off;
        else dest = tx.ok && tx.tx_base ?
            tx.tx_base + size_t(m.peer_k) * rows * band.stride + m.elem_off : nullptr;
    }
    if (dest) {
        auto* p = reinterpret_cast<float4*>(dest);
        __stcg(p + lane, a);
        __stcg(p + lane + 32, b);
    }
    __syncwarp();
    if (band.discard && lane < 8)
        asm volatile("discard.global.L2 [%0], 128;" ::
                     "l"(reinterpret_cast<uint8_t*>(acc) + lane * 128) : "memory");
    if (!lane) *ticket = 0;
}

static __global__ __launch_bounds__(Threads, 1) void resident(Inputs in, Output o, Band band) {
    extern __shared__ Shared storage[];
    Shared& s = storage[0];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int r = tid / 8, v = tid % 8;
    for (;;) {
        if (!tid) s.job = atomicAdd(o.counter, 1u);
        __syncthreads();
        const int job = s.job;
        if (job >= kNumRoutedExperts * band.count) return;
        const int ei = job / band.count, nt = job % band.count;
        const int begin = in.starts[ei], end = in.ends ? in.ends[ei] : in.starts[ei + 1];
        // An empty compact suffix or an expert absent from this half must
        // still finish reading the queue word before thread zero reuses it.
        if (begin == end) { __syncthreads(); continue; }
        const int expert = in.active[ei], col = (band.first + nt) * N;
        const uint8_t* w = in.weights[expert] + col * (K / 2);
        #pragma unroll
        for (int i = 0; i < N * Blocks / Threads; ++i) {
            const int pos = i * Threads + tid;
            copy16(s.w + 16 * weight_vec(pos / Blocks, pos % Blocks), w + 16 * pos);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
        if (tid < N) {
            const uint32_t* offsets = in.offsets ? in.offsets[expert] : nullptr;
            const auto* src = in.scales[expert] + (offsets ? offsets[col + tid] : (col + tid) * Blocks);
            #pragma unroll
            for (int i = 0; i < Groups; ++i) s.sfb[i][tid] = scale_word(src, offsets != nullptr, i);
        }

        for (int base = begin; base < end; base += M) {
            const int valid = min(M, end - base);
            const uint8_t* x = in.act + size_t(base) * K;
            const int idx = act_vec(r, v) * 16;
            if (r < valid) copy16(s.a[0] + idx, x + r * K + v * 16);
            else {
                *reinterpret_cast<uint4*>(s.a[0] + idx) = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(s.a[1] + idx) = make_uint4(0, 0, 0, 0);
            }
            asm volatile("cp.async.commit_group;" ::: "memory");
            if (tid < valid) {
                s.token[tid] = in.tokens[base + tid] - in.token_base;
                s.slot[tid] = in.slots[base + tid];
            }
            if (tid < M) {
                #pragma unroll
                for (int i = 0; i < Groups; ++i)
                    s.sfa[i][tid] = tid < valid ?
                        scale_word(in.scale + size_t(base + tid) * Blocks, false, i) : 0x7f7f7f7fu;
            }
            float4 d[4][2] = {};
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
            project<0>(s, x, d, valid);
            __syncthreads(); // Both A stages are now a single 16-row FP32 strip.
            #pragma unroll
            for (int i = 0; i < 4; ++i) if (16 * i < valid) {
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int c = warp * 16 + j * 8 + (lane & 3) * 2;
                    auto store = [&](int row, float2 pair) {
                        const int pos = 4 * out_vec(row, c / 4) + (c & 3);
                        *reinterpret_cast<float2*>(s.out + pos) = pair;
                    };
                    store(lane / 4, make_float2(d[i][j].x, d[i][j].y));
                    store(lane / 4 + 8, make_float2(d[i][j].z, d[i][j].w));
                }
                __syncthreads();
                // Reuse the same eight accumulator registers after transposition.
                const float4* frag = reinterpret_cast<const float4*>(s.out);
                d[i][0] = frag[out_vec(warp, lane)];
                d[i][1] = frag[out_vec(warp, lane + 32)];
                __syncthreads();
            }
            // Lanes 0..3 poll independent rows. A late predecessor for one
            // token cannot delay publishing the other three ready tickets.
            unsigned pending = 0;
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                if (warp + 16 * i < valid) pending |= 1u << i;
            const int row = warp + lane * 16;
            while (pending) {
                bool ready = false;
                if (pending & (1u << lane)) {
                    const unsigned slot = s.slot[row];
                    ready = slot == 0;
                    if (slot) {
                        const auto* ticket = o.tickets + size_t(s.token[row]) * band.count + nt;
                        uint32_t value;
                        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];"
                                     : "=r"(value) : "l"(ticket) : "memory");
                        ready = value == slot;
                    }
                }
                const unsigned mask = __ballot_sync(0xffffffffu, ready);
                if (!mask) { __nanosleep(32); continue; }
                __syncwarp();
                #pragma unroll
                for (int i = 0; i < 4; ++i)
                    if (mask & (1u << i))
                        scatter(s, o, band, nt, warp + i * 16, d[i][0], d[i][1]);
                pending &= ~mask;
            }
            __syncthreads(); // All warps are done with token/slot and resident weights.
        }
    }
}

// Configure exactly the function in this TU once at runtime initialization.
// The launch path is allocation-free and contains no device queries.
static inline cudaError_t configure(bool& ready) {
    ready = false;
    int dev, major, minor, optin;
    cudaError_t err = cudaGetDevice(&dev);
    if (err == cudaSuccess) err = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
    if (err == cudaSuccess) err = cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
    if (err == cudaSuccess) err = cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
    if (err != cudaSuccess || !supported(major, minor, optin)) return err;
    err = cudaFuncSetAttribute(resident, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(Shared));
    ready = err == cudaSuccess;
    return err;
}

static inline cudaError_t launch(Inputs in, Output o, Band band, int blocks, cudaStream_t stream) {
    if (!band.valid() || blocks <= 0 || !o.local || !o.tickets || !o.counter || !o.scratch ||
        (o.ring && o.q_rows <= 0)) return cudaErrorInvalidValue;
    resident<<<blocks, Threads, sizeof(Shared), stream>>>(in, o, band);
    return cudaGetLastError();
}
#endif
} // namespace ds41::prefill_p42a
#undef DS41_RES_HD
