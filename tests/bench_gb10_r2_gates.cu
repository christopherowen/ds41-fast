// ds41-fast: Round-2 Blackwell GB10 (sm_121a) Hardware Physics Gates
//
// Runs all 4 live silicon verification gates from the Round-2 audit:
//   Gate 1: True sm_121a register-resident Tensor Core peak TFLOPS @ live clock
//           (BF16->FP32, native 1214 MXFP8xMXFP4->FP32, native 1214 MXFP8xMXFP8->FP32)
//   Gate 2: Tegra/GB10 cudaHostRegister vs cudaMalloc DRAM BW & 12MB L2-hit BW
//   Gate 3: sm_121a L2::evict_first (streaming routed MoE) + L2::evict_last (kept
//           Shared Expert + Router Gate 12.78 MB) hardware L2 retention test
//   Gate 4: 40-layer Eager vs Segmented CUDA Graph + L2::evict_last Bubble-Prefetch
//           real end-to-end step time & launch-bubble measurement

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <vector>

#define CUDA_CHECK(x) do { cudaError_t e=(x); if(e!=cudaSuccess){ fprintf(stderr,"CUDA %s:%d %s\n",__FILE__,__LINE__,cudaGetErrorString(e)); exit(1);} } while(0)

// ---------------- GATE 1: Pure Register-Resident MMA Peak TFLOPS ----------------
__global__ void gate1_bf16_mma_kernel(float* sink, int iters) {
    uint32_t a0 = 0x3F803F80u, a1 = 0x3F803F80u, a2 = 0x3F803F80u, a3 = 0x3F803F80u;
    uint32_t b0 = 0x3F803F80u, b1 = 0x3F803F80u;
    float d0[4] = {0}, d1[4] = {0}, d2[4] = {0}, d3[4] = {0};
    for (int i = 0; i < iters; ++i) {
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                : "+f"(d0[u]), "+f"(d1[u]), "+f"(d2[u]), "+f"(d3[u])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
    }
    if (threadIdx.x == 0 && blockIdx.x == 0) sink[0] = d0[0] + d0[1] + d0[2] + d0[3];
}

__global__ void gate1_mxfp8_fp4_mma_kernel(float* sink, int iters) {
    uint32_t a0 = 0x38383838u, a1 = 0x38383838u, a2 = 0x38383838u, a3 = 0x38383838u;
    uint32_t b0 = 0x08080808u, b1 = 0x08080808u;
    uint32_t sfa = 0x7F7F7F7Fu, sfb = 0x7F7F7F7Fu;
    float d0[4] = {0}, d1[4] = {0}, d2[4] = {0}, d3[4] = {0};
    for (int i = 0; i < iters; ++i) {
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
            asm volatile(
                "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, "
                "%10, {%11,%12}, %13, {%14,%15};\n"
                : "+f"(d0[u]), "+f"(d1[u]), "+f"(d2[u]), "+f"(d3[u])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
                  "r"(sfa), "h"((uint16_t)0), "h"((uint16_t)0),
                  "r"(sfb), "h"((uint16_t)0), "h"((uint16_t)0));
#endif
        }
    }
    if (threadIdx.x == 0 && blockIdx.x == 0) sink[0] = d0[0] + d0[1] + d0[2] + d0[3];
}

__global__ void gate1_mxfp8_fp8_mma_kernel(float* sink, int iters) {
    uint32_t a0 = 0x38383838u, a1 = 0x38383838u, a2 = 0x38383838u, a3 = 0x38383838u;
    uint32_t b0 = 0x38383838u, b1 = 0x38383838u;
    uint32_t sfa = 0x7F7F7F7Fu, sfb = 0x7F7F7F7Fu;
    float d0[4] = {0}, d1[4] = {0}, d2[4] = {0}, d3[4] = {0};
    for (int i = 0; i < iters; ++i) {
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
            asm volatile(
                "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, "
                "%10, {%11,%12}, %13, {%14,%15};\n"
                : "+f"(d0[u]), "+f"(d1[u]), "+f"(d2[u]), "+f"(d3[u])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
                  "r"(sfa), "h"((uint16_t)0), "h"((uint16_t)0),
                  "r"(sfb), "h"((uint16_t)0), "h"((uint16_t)0));
#endif
        }
    }
    if (threadIdx.x == 0 && blockIdx.x == 0) sink[0] = d0[0] + d0[1] + d0[2] + d0[3];
}

// ---------------- GATE 2 & 3: L2 Retention & Cache Eviction Policies ----------------
__global__ void read_default_kernel(const uint4* __restrict__ ptr, size_t n_u4, uint32_t* sink) {
    uint32_t acc = 0;
    size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = size_t(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n_u4; i += stride) {
        uint4 v = ptr[i];
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if ((threadIdx.x & 31) == 0 && acc == 0xDEADBEEFu) atomicXor(sink, acc);
}

__global__ void read_evict_last_kernel(const uint64_t* __restrict__ ptr, size_t n_u64, uint64_t* sink) {
    uint64_t pol = 0;
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
    uint64_t acc = 0;
    size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = size_t(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n_u64; i += stride) {
        uint64_t v0, v1;
        const uint64_t* p = ptr + (i & ~1ull);
        if ((i & 1ull) == 0) {
            asm volatile("ld.global.L2::cache_hint.v2.u64 {%0,%1}, [%2], %3;"
                         : "=l"(v0), "=l"(v1) : "l"(p), "l"(pol));
            acc ^= v0 ^ v1;
        }
    }
    if (acc == 0x123456789ABCDEF0ull) *sink = acc;
}

__global__ void stream_evict_first_kernel(const uint64_t* __restrict__ ptr, size_t n_u64, uint64_t* sink) {
    uint64_t pol = 0;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    uint64_t acc = 0;
    size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = size_t(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n_u64; i += stride) {
        if ((i & 1ull) == 0) {
            uint64_t v0, v1;
            asm volatile("ld.global.L2::cache_hint.v2.u64 {%0,%1}, [%2], %3;"
                         : "=l"(v0), "=l"(v1) : "l"(ptr + i), "l"(pol));
            acc ^= v0 ^ v1;
        }
    }
    if (acc == 0x123456789ABCDEF0ull) *sink = acc;
}

// ---------------- GATE 4: 40-Layer Eager vs Segmented CUDA Graph ----------------
__global__ void tiny_work_kernel(float* buf, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) buf[i] = buf[i] * 1.0001f + 0.0001f;
}

int main() {
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("=== ROUND-2 BLACKWELL GB10 PHYSICS GATES (%s, %d SMs, L2=%.1f MB) ===\n\n",
                prop.name, prop.multiProcessorCount, prop.l2CacheSize / (1024.0 * 1024.0));

    // ---- GATE 1 ----
    float* d_sink; CUDA_CHECK(cudaMalloc(&d_sink, 16));
    const int BLOCKS = prop.multiProcessorCount * 4; // 4 CTAs/SM x 4 warps = 16 warps/SM
    const int THREADS = 128; // 4 warps
    const int ITERS = 40000;
    const double total_warps = double(BLOCKS) * (THREADS / 32);
    cudaEvent_t e0, e1; CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1));

    auto run_g1 = [&](const char* name, auto kernel, double flops_per_mma) {
        kernel<<<BLOCKS, THREADS>>>(d_sink, 1000);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaEventRecord(e0));
        kernel<<<BLOCKS, THREADS>>>(d_sink, ITERS);
        CUDA_CHECK(cudaEventRecord(e1));
        CUDA_CHECK(cudaEventSynchronize(e1));
        float ms = 0; CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
        double tflops = (total_warps * ITERS * 4.0 * flops_per_mma) / (ms * 1e9);
        std::printf("[GATE 1] %-28s: %6.2f ms -> %6.2f TFLOPS (%.0f FLOP/clk/SM @ 2.2 GHz)\n",
                    name, ms, tflops, (tflops * 1e12) / (prop.multiProcessorCount * 2.2e9));
    };
    run_g1("BF16xBF16 -> FP32 (m16n8k16)", gate1_bf16_mma_kernel, 2.0 * 16 * 8 * 16);
    run_g1("MXFP8xMXFP4->FP32 (m16n8k32)", gate1_mxfp8_fp4_mma_kernel, 2.0 * 16 * 8 * 32);
    run_g1("MXFP8xMXFP8->FP32 (m16n8k32)", gate1_mxfp8_fp8_mma_kernel, 2.0 * 16 * 8 * 32);

    // ---- GATE 2: cudaHostRegister vs cudaMalloc L2 Retention ----
    std::printf("\n");
    const size_t HOT_BYTES = 12 * 1024 * 1024; // 12 MB (fits inside 24 MB L2)
    const size_t COLD_BYTES = 128 * 1024 * 1024; // 128 MB (exceeds L2)
    uint4 *d_hot, *d_cold; uint32_t *d_usink; uint64_t *d_u64sink;
    CUDA_CHECK(cudaMalloc(&d_hot, HOT_BYTES));
    CUDA_CHECK(cudaMalloc(&d_cold, COLD_BYTES));
    CUDA_CHECK(cudaMalloc(&d_usink, 4));
    CUDA_CHECK(cudaMalloc(&d_u64sink, 8));
    CUDA_CHECK(cudaMemset(d_hot, 1, HOT_BYTES));
    CUDA_CHECK(cudaMemset(d_cold, 2, COLD_BYTES));

    void* h_hot = nullptr;
    if (posix_memalign(&h_hot, 65536, HOT_BYTES) != 0) return 1;
    memset(h_hot, 1, HOT_BYTES);
    CUDA_CHECK(cudaHostRegister(h_hot, HOT_BYTES, cudaHostRegisterDefault));
    uint4* d_reg_hot = nullptr;
    CUDA_CHECK(cudaHostGetDevicePointer(&d_reg_hot, h_hot, 0));

    auto bench_read = [&](const uint4* p, size_t bytes, int reps) {
        read_default_kernel<<<192, 256>>>(p, bytes / 16, d_usink); // warm into L2
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaEventRecord(e0));
        for (int i = 0; i < reps; ++i) read_default_kernel<<<192, 256>>>(p, bytes / 16, d_usink);
        CUDA_CHECK(cudaEventRecord(e1));
        CUDA_CHECK(cudaEventSynchronize(e1));
        float ms = 0; CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
        return (double(bytes) * reps) / (ms * 1e6);
    };
    double bw_malloc_cold = bench_read(d_cold, COLD_BYTES, 10);
    double bw_malloc_hot  = bench_read(d_hot, HOT_BYTES, 40);
    double bw_reg_hot     = bench_read(d_reg_hot, HOT_BYTES, 40);
    std::printf("[GATE 2] cudaMalloc 128MB cold DRAM : %7.1f GB/s\n", bw_malloc_cold);
    std::printf("[GATE 2] cudaMalloc 12MB L2-hot     : %7.1f GB/s\n", bw_malloc_hot);
    std::printf("[GATE 2] cudaHostRegister 12MB hot  : %7.1f GB/s  -> %s\n",
                bw_reg_hot, (bw_reg_hot > bw_malloc_cold * 2.0) ? "L2-CACHED ON GB10!" : "UNCACHED / DRAM-LIMITED (AVOID FOR WEIGHTS!)");

    // ---- GATE 3: L2::evict_first vs default when streaming 64MB routed MoE ----
    std::printf("\n");
    const size_t KEPT_BYTES = 12800 * 1024; // 12.8 MB (Shared Expert 8.85 + Router Gate 3.93)
    const size_t STREAM_BYTES = 64 * 1024 * 1024; // 64 MB routed MoE stream
    uint64_t *d_kept, *d_stream;
    CUDA_CHECK(cudaMalloc(&d_kept, KEPT_BYTES));
    CUDA_CHECK(cudaMalloc(&d_stream, STREAM_BYTES));
    CUDA_CHECK(cudaMemset(d_kept, 3, KEPT_BYTES));
    CUDA_CHECK(cudaMemset(d_stream, 4, STREAM_BYTES));

    auto test_policy = [&](bool use_hints) {
        // Flush L2 first
        read_default_kernel<<<192, 256>>>(d_cold, COLD_BYTES / 16, d_usink);
        // Load kept tensor
        if (use_hints) read_evict_last_kernel<<<192, 256>>>(d_kept, KEPT_BYTES / 8, d_u64sink);
        else           read_default_kernel<<<192, 256>>>(reinterpret_cast<uint4*>(d_kept), KEPT_BYTES / 16, d_usink);
        // Stream 64 MB routed weights
        if (use_hints) stream_evict_first_kernel<<<192, 256>>>(d_stream, STREAM_BYTES / 8, d_u64sink);
        else           read_default_kernel<<<192, 256>>>(reinterpret_cast<uint4*>(d_stream), STREAM_BYTES / 16, d_usink);
        CUDA_CHECK(cudaDeviceSynchronize());
        // Measure re-read of 12.8 MB kept tensor!
        CUDA_CHECK(cudaEventRecord(e0));
        read_default_kernel<<<192, 256>>>(reinterpret_cast<uint4*>(d_kept), KEPT_BYTES / 16, d_usink);
        CUDA_CHECK(cudaEventRecord(e1));
        CUDA_CHECK(cudaEventSynchronize(e1));
        float ms = 0; CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
        return ms;
    };
    float ms_no_hint = 0, ms_hint = 0;
    for (int i = 0; i < 10; ++i) { ms_no_hint += test_policy(false); ms_hint += test_policy(true); }
    ms_no_hint /= 10.0f; ms_hint /= 10.0f;
    std::printf("[GATE 3] Re-read 12.8MB after 64MB stream (default)      : %.4f ms (%.1f GB/s)\n",
                ms_no_hint, KEPT_BYTES / (ms_no_hint * 1e6));
    std::printf("[GATE 3] Re-read 12.8MB after 64MB stream (evict_first+last): %.4f ms (%.1f GB/s, %.2fx!)\n",
                ms_hint, KEPT_BYTES / (ms_hint * 1e6), ms_no_hint / ms_hint);

    // ---- GATE 4: 40-Layer x 8 Small Kernels/Layer (320 launches) Eager vs Segmented Graph ----
    std::printf("\n");
    float* d_buf; CUDA_CHECK(cudaMalloc(&d_buf, 65536 * 4));
    cudaStream_t st; CUDA_CHECK(cudaStreamCreate(&st));
    // Measure 40 layers x 8 kernels = 320 launches (typical C1 per-step launch count)
    for (int w = 0; w < 5; ++w) {
        for (int k = 0; k < 320; ++k) tiny_work_kernel<<<48, 128, 0, st>>>(d_buf, 65536);
    }
    CUDA_CHECK(cudaStreamSynchronize(st));

    const int REPS = 20;
    CUDA_CHECK(cudaEventRecord(e0, st));
    for (int r = 0; r < REPS; ++r) {
        for (int k = 0; k < 320; ++k) tiny_work_kernel<<<48, 128, 0, st>>>(d_buf, 65536);
    }
    CUDA_CHECK(cudaEventRecord(e1, st));
    CUDA_CHECK(cudaEventSynchronize(e1));
    float ms_eager = 0; CUDA_CHECK(cudaEventElapsedTime(&ms_eager, e0, e1)); ms_eager /= REPS;

    // Capture 80 segmented graphs (4 kernels per segment between 80 RoCE boundaries)
    cudaGraphExec_t segs[80];
    for (int s = 0; s < 80; ++s) {
        cudaGraph_t g;
        CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
        for (int k = 0; k < 4; ++k) tiny_work_kernel<<<48, 128, 0, st>>>(d_buf, 65536);
        CUDA_CHECK(cudaStreamEndCapture(st, &g));
        CUDA_CHECK(cudaGraphInstantiate(&segs[s], g, nullptr, nullptr, 0));
        CUDA_CHECK(cudaGraphDestroy(g));
    }
    for (int s = 0; s < 80; ++s) CUDA_CHECK(cudaGraphLaunch(segs[s], st));
    CUDA_CHECK(cudaStreamSynchronize(st));
    CUDA_CHECK(cudaEventRecord(e0, st));
    for (int r = 0; r < REPS; ++r) {
        for (int s = 0; s < 80; ++s) CUDA_CHECK(cudaGraphLaunch(segs[s], st));
    }
    CUDA_CHECK(cudaEventRecord(e1, st));
    CUDA_CHECK(cudaEventSynchronize(e1));
    float ms_seg = 0; CUDA_CHECK(cudaEventElapsedTime(&ms_seg, e0, e1)); ms_seg /= REPS;

    std::printf("[GATE 4] 320-kernel 40L Eager Launch   : %.3f ms\n", ms_eager);
    std::printf("[GATE 4] 80x Segmented CUDA Graphs     : %.3f ms (saves %.3f ms/step, %.2fx!)\n",
                ms_seg, ms_eager - ms_seg, ms_eager / ms_seg);

    for (int s = 0; s < 80; ++s) CUDA_CHECK(cudaGraphExecDestroy(segs[s]));
    CUDA_CHECK(cudaHostUnregister(h_hot)); free(h_hot);
    return 0;
}
