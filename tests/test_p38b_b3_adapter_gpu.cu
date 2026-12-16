// GB10 standalone qualification. Time the entire B3 graph on already gathered
// packets, including one batched projection and five serial warp evaluators.
#include <cuda_runtime.h>
#include "ds41_dspark_b3_adapter.hpp"
#include <algorithm>
#include <cstdio>

#define CUDA_OK(call) do { const cudaError_t status = (call); if (status != cudaSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(status)); std::exit(1); } } while (0)

namespace b = ds41::b3;

// Inspect the clean scores separately, outside the timed graph.
__global__ void inspect_clean(const uint16_t* w, const float* ctx, const b::Packet* pkt,
                              float* clean) {
    __shared__ b::Scratch scratch;
    __shared__ b::Result result;
    const int row = blockIdx.x;
    b::evaluate_warp(w, ctx+row*b::C, pkt[row], scratch, result);
    if (threadIdx.x < b::N) clean[row*b::N+threadIdx.x] = scratch.clean[threadIdx.x];
}

template<class T>
T* upload(const std::vector<T>& data) {
    T* dev = nullptr;
    CUDA_OK(cudaMalloc(&dev, data.size()*sizeof(T)));
    CUDA_OK(cudaMemcpy(dev, data.data(), data.size()*sizeof(T), cudaMemcpyHostToDevice));
    return dev;
}

static float time_graph(cudaStream_t stream, cudaGraphExec_t exec) {
    constexpr int repetitions = 1000;
    for (int i = 0; i < 50; ++i) CUDA_OK(cudaGraphLaunch(exec, stream));
    cudaEvent_t start, stop;
    CUDA_OK(cudaEventCreate(&start));
    CUDA_OK(cudaEventCreate(&stop));
    CUDA_OK(cudaEventRecord(start, stream));
    for (int i = 0; i < repetitions; ++i) CUDA_OK(cudaGraphLaunch(exec, stream));
    CUDA_OK(cudaEventRecord(stop, stream));
    CUDA_OK(cudaEventSynchronize(stop));
    float ms = 0.f;
    CUDA_OK(cudaEventElapsedTime(&ms, start, stop));
    CUDA_OK(cudaEventDestroy(start));
    CUDA_OK(cudaEventDestroy(stop));
    return ms*1000.f/repetitions;
}

int main() {
    b::Adapter model;
    std::string err;
    if (!b::load_env(model, &err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 1;
    }
    const bool trained = model.enabled();
    if (!trained) {
        model.weights.resize(b::Count);
        uint32_t state = 38;
        for (auto& h : model.weights) {
            state = state*1664525u + 1013904223u;
            h = uint16_t(((state >> 16) & 0x8000) | (0x1c00 + (state & 0xfff)));
        }
        model.weights[b::Scale] = 0x4200;
    }
    cudaDeviceProp prop{};
    CUDA_OK(cudaGetDeviceProperties(&prop, 0));
    std::printf("%s sm_%d%d %s\n", prop.name, prop.major, prop.minor,
                trained ? "DS41C16C export" : "synthetic FP16 weights");

    constexpr int B = 8, K = b::K, rows = B*K;
    std::vector<__nv_bfloat16> x(rows*b::H);
    std::vector<b::Packet> packets(rows);
    for (int row = 0; row < rows; ++row) {
        auto& a = packets[row];
        a.n = b::N;
        a.depth = row%K;
        a.seed = 0xfedcb98712345678ULL + row/K;
        a.pos = 0x123456789ULL + row;
        a.conf = row%7 ? (row%11)*.1f : -1.f;
        a.lse = 4.25f;
        for (int i = 0; i < b::N; ++i) {
            const int shard = i < 12 ? 0 : (i < 14 ? 1 : i-12);
            a.id[i] = shard*(b::V/4) + (row*397+i*31)%(b::V/4);
            a.v[i] = 2.f-i/8.f;
        }
        a.prev = a.id[row%b::N];
        for (int i = 0; i < b::H; ++i)
            x[row*b::H+i] = __float2bfloat16(((i+row*7)%23-11)/16.f);
    }
    auto* weights = upload(model.weights);
    auto* input = upload(x);
    auto* pkt = upload(packets);
    std::vector<float> projected(rows*b::C);
    std::vector<float> clean(rows*b::N);
    std::vector<b::Result> results(rows);
    auto* ctx = upload(projected);
    auto* scores = upload(clean);
    auto* out = upload(results);
    cudaStream_t stream;
    CUDA_OK(cudaStreamCreate(&stream));
    b::Result solo[K]{};
    bool pass = true;
    for (int batch : {1,B}) {
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        b::project<><<<dim3(b::C,batch*K),256,0,stream>>>(weights, input, ctx);
        for (int j = 0; j < K; ++j)
            b::score_depth<><<<batch,32,0,stream>>>(weights, ctx, pkt, out, K, j);
        CUDA_OK(cudaGetLastError());
        CUDA_OK(cudaStreamEndCapture(stream, &graph));
        CUDA_OK(cudaGraphInstantiate(&exec, graph, 0));
        const float us = time_graph(stream, exec);
        inspect_clean<<<batch*K,32,0,stream>>>(weights, ctx, pkt, scores);
        CUDA_OK(cudaStreamSynchronize(stream));
        CUDA_OK(cudaMemcpy(clean.data(), scores, batch*K*b::N*sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(results.data(), out, batch*K*sizeof(b::Result), cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(projected.data(), ctx, batch*K*b::C*sizeof(float), cudaMemcpyDeviceToHost));
        float worst = 0.f;
        auto compare = [&](float got, float ref) {
            const float delta = std::abs(got-ref);
            pass &= delta <= 1e-6f;
            worst = std::max(worst, delta);
        };
        for (int row = 0; row < batch*K; ++row) {
            float hidden[b::H], host_ctx[b::C];
            for (int i = 0; i < b::H; ++i) hidden[i] = __bfloat162float(x[row*b::H+i]);
            b::project_host(model.weights.data(), hidden, host_ctx);
            for (int c = 0; c < b::C; ++c) compare(projected[row*b::C+c], host_ctx[c]);
            b::Scratch scratch{};
            const auto ref = b::evaluate(model.weights.data(), host_ctx, packets[row], scratch);
            for (int i = 0; i < b::N; ++i) compare(clean[row*b::N+i], scratch.clean[i]);
            const auto& got = results[row];
            for (int i = 0; i < 3; ++i) pass &= got.id[i] == ref.id[i] && got.id[i] >= 0;
            for (int i = 0; i < 4; ++i) compare(got.prob[i], ref.prob[i]);
            if (batch == 1) solo[row] = got;
            else if (row < K) pass &= std::memcmp(&solo[row], &got, sizeof(got)) == 0;
        }
        std::printf("B=%d K=%d B3 %.3f us/step max_abs_error=%.9g\n", batch, K, us, worst);
        if (batch == 1) pass &= us > 0.f && us < 100.f;
        CUDA_OK(cudaGraphExecDestroy(exec));
        CUDA_OK(cudaGraphDestroy(graph));
    }
    CUDA_OK(cudaStreamDestroy(stream));
    CUDA_OK(cudaFree(weights));
    CUDA_OK(cudaFree(input));
    CUDA_OK(cudaFree(pkt));
    CUDA_OK(cudaFree(ctx));
    CUDA_OK(cudaFree(scores));
    CUDA_OK(cudaFree(out));
    if (!pass) std::fprintf(stderr, "B3 failed the C1 latency, parity or batch invariance gate\n");
    return pass ? 0 : 1;
}
