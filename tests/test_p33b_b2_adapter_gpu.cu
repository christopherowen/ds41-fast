// GB10: measure incremental K=5 graph cost against the original Bayes scorer.
// Input is a real DS41C16B export. Synthetic packets exercise the exact live
// projection/reduction kernels without a model pack, TP4 peers or a trace.
#include "ds41_dspark_fast_body.cuh"
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CUDA_OK(call) do { cudaError_t e = (call); if (e != cudaSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(e)); std::exit(1); } } while (0)

namespace b2 = ds41::b2;
namespace gt = ds41::gumbel_top8;
using ds41::dspark_p17f::dspark_reduce_asym_top16_lse_pack_p17f_kernel;

template<class T>
T* upload(const std::vector<T>& data) {
    T* dev = nullptr;
    const auto bytes = data.size() * sizeof(T);
    CUDA_OK(cudaMalloc(&dev, bytes));
    CUDA_OK(cudaMemcpy(dev, data.data(), bytes, cudaMemcpyHostToDevice));
    return dev;
}

int main(int argc, char** argv) {
    b2::Adapter model;
    std::string err;
    if (argc != 2 || !b2::load(argv[1], model, &err)) {
        std::fprintf(stderr, "Expected DS41C16B path. %s\n", err.c_str());
        return 1;
    }
    constexpr int K = 5, B = 8, iterations = 1000;
    auto* w = upload(model.weights);
    std::vector<__nv_bfloat16> hidden(B*K*b2::H);
    for (size_t i = 0; i < hidden.size(); ++i)
        hidden[i] = __float2bfloat16((static_cast<int>(i % 23)-11)/16.f);
    auto* x = upload(hidden);
    auto* ctx = upload(std::vector<float>(B*K*b2::C));
    auto* out = upload(std::vector<gt::DsparkTop8Out>(B*K));
    auto* temperatures = upload(std::vector<float>(B, 1.f));
    auto* seeds = upload(std::vector<uint64_t>(B, 33));
    auto* positions = upload(std::vector<uint64_t>(B, 123));
    cudaStream_t stream;
    CUDA_OK(cudaStreamCreate(&stream));
    gt::DsparkTop8Out solo[K]{};
    for (int batch : {1, B}) {
        std::vector<gt::RankTop12LseCand> packets(4*batch);
        for (int rank = 0; rank < 4; ++rank) {
            for (int bi = 0; bi < batch; ++bi) {
                auto& row = packets[rank*batch+bi];
                row.res_lse = -2.f;
                for (int k = 0; k < gt::asym_rank_k_local(rank, 4); ++k) {
                    row.id[k] = rank*(b2::V/4) + k + bi*53;
                    row.v[k] = 2.f - (rank*7+k)*0.125f;
                }
            }
        }
        auto* ranks = upload(packets);
        auto bench = [&](bool enabled) {
            cudaGraph_t graph;
            cudaGraphExec_t exec;
            CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
            if (enabled)
                b2::project<><<<dim3(b2::C, batch*K), 256, 0, stream>>>(w, x, ctx);
            for (int j = 0; j < K; ++j) {
                if (enabled) {
                    dspark_reduce_asym_top16_lse_pack_p17f_kernel<true><<<batch, 32, 0, stream>>>(
                        ranks, 4, seeds, positions, temperatures, nullptr, nullptr, gt::Top8SwitchConfig{},
                        j, out, nullptr, batch, j*batch, nullptr, w, ctx, K);
                } else {
                    dspark_reduce_asym_top16_lse_pack_p17f_kernel<><<<batch, 32, 0, stream>>>(
                        ranks, 4, seeds, positions, temperatures, nullptr, nullptr, gt::Top8SwitchConfig{},
                        j, out, nullptr, batch, j*batch);
                }
            }
            CUDA_OK(cudaStreamEndCapture(stream, &graph));
            CUDA_OK(cudaGraphInstantiate(&exec, graph, 0));
            for (int i = 0; i < 50; ++i) CUDA_OK(cudaGraphLaunch(exec, stream));
            cudaEvent_t start, stop;
            CUDA_OK(cudaEventCreate(&start));
            CUDA_OK(cudaEventCreate(&stop));
            CUDA_OK(cudaEventRecord(start, stream));
            for (int i = 0; i < iterations; ++i) CUDA_OK(cudaGraphLaunch(exec, stream));
            CUDA_OK(cudaEventRecord(stop, stream));
            CUDA_OK(cudaEventSynchronize(stop));
            float ms = 0;
            CUDA_OK(cudaEventElapsedTime(&ms, start, stop));
            CUDA_OK(cudaEventDestroy(start));
            CUDA_OK(cudaEventDestroy(stop));
            CUDA_OK(cudaGraphExecDestroy(exec));
            CUDA_OK(cudaGraphDestroy(graph));
            return ms*1000.f/iterations;
        };
        const float base = bench(false);
        const float adapted = bench(true);
        std::printf("B=%d K=5 baseline=%.3f us B2=%.3f us incremental=%.3f us\n",
                    batch, base, adapted, adapted-base);
        if (batch == 1 && adapted-base >= 15.f) return 1;
        std::vector<gt::DsparkTop8Out> got(batch*K);
        CUDA_OK(cudaMemcpy(got.data(), out, got.size()*sizeof(*out), cudaMemcpyDeviceToHost));
        for (int j = 0; j < K; ++j) {
            const auto& row = got[batch*j];
            if (batch == 1) solo[j] = row;
            if (row.is_bayes_top16() || row.primary_id < 0 ||
                std::memcmp(&solo[j], &row, sizeof(row))) {
                std::fprintf(stderr, "B2 batch parity failed at depth %d\n", j);
                return 1;
            }
        }
        CUDA_OK(cudaFree(ranks));
    }
    CUDA_OK(cudaStreamDestroy(stream));
    CUDA_OK(cudaFree(w));
    CUDA_OK(cudaFree(x));
    CUDA_OK(cudaFree(ctx));
    CUDA_OK(cudaFree(out));
    CUDA_OK(cudaFree(temperatures));
    CUDA_OK(cudaFree(seeds));
    CUDA_OK(cudaFree(positions));
}
