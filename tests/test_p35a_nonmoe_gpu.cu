// Standalone sm_121a graph replay checks. No model pack or NIC required.
#include <type_traits>
#include "mhc_gpu_fixture.cuh"
#include "ds41_dspark_int8_head.cuh"

namespace ds41::runtime {
namespace {
#include "ds41_tap_quant.cuh"

template<class T> struct Buffer {
    T* ptr = nullptr;
    explicit Buffer(size_t n) { CHECK_CUDA(cudaMalloc(&ptr, n * sizeof(T))); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { CHECK_CUDA(cudaFree(ptr)); }
    void upload(const std::vector<T>& data) {
        CHECK_CUDA(cudaMemcpy(ptr, data.data(), data.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
    std::vector<T> read(size_t n) const {
        std::vector<T> out(n);
        CHECK_CUDA(cudaMemcpy(out.data(), ptr, n * sizeof(T), cudaMemcpyDeviceToHost));
        return out;
    }
};

template<class T>
void exact(const char* label, const std::vector<T>& ref, const std::vector<T>& got) {
    if (ref.size() != got.size()) std::exit(1);
    for (size_t i = 0; i < ref.size(); ++i) {
        if (std::memcmp(&ref[i], &got[i], sizeof(T)) != 0) {
            std::fprintf(stderr, "%s bit mismatch at %zu\n", label, i);
            std::exit(1);
        }
    }
}

template<class Launch>
float median_ms(cudaStream_t stream, Launch launch) {
    cudaGraph_t graph{};
    cudaGraphExec_t exec{};
    cudaEvent_t start{}, stop{};
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));
    CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    launch();
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
    CHECK_CUDA(cudaGraphInstantiate(&exec, graph, 0));
    std::vector<float> times;
    for (int i = -3; i < 13; ++i) {
        CHECK_CUDA(cudaEventRecord(start, stream));
        CHECK_CUDA(cudaGraphLaunch(exec, stream));
        CHECK_CUDA(cudaEventRecord(stop, stream));
        CHECK_CUDA(cudaEventSynchronize(stop));
        float ms = 0;
        CHECK_CUDA(cudaEventElapsedTime(&ms, start, stop));
        if (i >= 0) times.push_back(ms);
    }
    CHECK_CUDA(cudaGraphExecDestroy(exec));
    CHECK_CUDA(cudaGraphDestroy(graph));
    CHECK_CUDA(cudaEventDestroy(start));
    CHECK_CUDA(cudaEventDestroy(stop));
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

void test_seed(cudaStream_t stream, std::mt19937& rng) {
    constexpr int D = 3 * kHiddenSize;
    for (int m : {8, 16, 32, 64, 96, 128}) {
        const int n = m * D;
        Buffer<__nv_bfloat16> taps(n), tmp(n);
        Buffer<int32_t> ids(m);
        Buffer<uint8_t> ref(n + n / 32), got(n + n / 32);
        std::vector<__nv_bfloat16> x(n);
        std::vector<int32_t> index(m);
        for (auto& v : x) v = __float2bfloat16(static_cast<float>(int(rng() % 8192) - 4096) / 512);
        for (int i = 0; i < m; ++i) index[i] = i < m - 3 ? m - 1 - i : 0;
        taps.upload(x);
        ids.upload(index);
        const float base = median_ms(stream, [&] {
            rt_gather_slot_taps_kernel<<<dim3((D / 8 + 255) / 256, m), 256, 0, stream>>>(
                taps.ptr, ids.ptr, tmp.ptr, m, D);
            launch_act_quant_mxfp8(tmp.ptr, ref.ptr, ref.ptr + n, m, D, stream);
        });
        const float fused = median_ms(stream, [&] {
            launch_gather_quant_taps(taps.ptr, ids.ptr, got.ptr, got.ptr + n, m, D, stream);
        });
        exact("seed FP8 + scales", ref.read(n + n / 32), got.read(n + n / 32));
        std::printf("seed M=%d base_ms=%.6f fused_ms=%.6f diffs=0\n", m, base, fused);
    }
}

void test_support(cudaStream_t stream, std::mt19937& rng) {
    constexpr int V = 32320;
    using Packet = gumbel_top8::RankTop12LseCand;
    Buffer<float> temp(1), logits(8 * V);
    Buffer<Packet> ref(8), got(8);
    std::vector<float> x(8 * V);
    for (auto& v : x) v = float(int(rng() % 1024) - 512) / 32.0f; // ties
    x[0] = -INFINITY;
    logits.upload(x);
    for (int k : {1, 3, 5, 8}) {
        temp.upload({k == 3 ? 0.0f : 1.0f});
        const float base = median_ms(stream, [&] {
            for (int j = 0; j < k; ++j)
                dspark_int8::dspark_local_asym_lse_strided_pack_kernel<12><<<1, 256, 0, stream>>>(
                    logits.ptr, temp.ptr, ref.ptr, 1, k, j, V, V, j);
        });
        CHECK_CUDA(cudaMemset(got.ptr, 0xa5, k * sizeof(Packet)));
        const float parallel = median_ms(stream, [&] {
            dspark_int8::launch_c1_sparse_support(logits.ptr, temp.ptr, got.ptr, k, V, V, stream);
        });
        exact("all Top12 IDs, values and LSE", ref.read(k), got.read(k));
        std::printf("support K=%d base_ms=%.6f parallel_ms=%.6f diffs=0\n", k, base, parallel);
    }
}

void test_mhc(cudaStream_t stream, std::mt19937& rng) {
    constexpr int H = kHiddenSize, D = kHcMult * H, layers = 2 * kNumLayers;
    constexpr int W = D * 24, stride = 24 * 40 + 24;
    Buffer<float> bank(layers * W), scale(3), bias(24), rsqrt(8);
    Buffer<__nv_bfloat16> input(8 * D);
    Buffer<uint32_t> counter(32);
    Buffer<float> ref(layers * 8 * stride), got(layers * 8 * stride);
    std::vector<float> weights(W);
    std::vector<__nv_bfloat16> x(8 * D);
    for (auto& v : x) v = __float2bfloat16(float(int(rng() % 8192) - 4096) / 4096);
    input.upload(x);
    scale.upload({0.015f, 0.02f, 0.01f});
    bias.upload(std::vector<float>(24, 0.05f));
    rsqrt.upload({1, 0.8f, 0.9f, 1.1f, 0.6f, 1.4f, 0.7f, 1.2f});
    for (int l = 0; l < layers; ++l) {
        for (float& v : weights) v = float(int(rng() % 65536) - 32768) / 777777.0f;
        CHECK_CUDA(cudaMemcpy(bank.ptr + l * W, weights.data(), W * sizeof(float), cudaMemcpyHostToDevice));
    }
    std::vector<float> first;
    for (int m = 1; m <= 8; ++m) {
        const int n = layers * m * stride;
        auto measure = [&](auto paired, float* dst) {
            constexpr bool pair_rows = decltype(paired)::value;
            CHECK_CUDA(cudaMemset(dst, paired ? 0xa5 : 0x5a, n * sizeof(float)));
            CHECK_CUDA(cudaMemset(counter.ptr, 0, sizeof(uint32_t)));
            const float ms = median_ms(stream, [&] {
                for (int l = 0; l < layers; ++l) {
                    float* split = dst + l * m * stride;
                    float* pre = split + m * 24 * 40;
                    rt_mhc_project_hilo_tc_split40_kernel<1, true, pair_rows>
                        <<<dim3(3, 1, 40), 128, 0, stream>>>(
                            input.ptr, bank.ptr + l * W, split, m, H, counter.ptr, rsqrt.ptr,
                            scale.ptr, pack::DTYPE_F32, bias.ptr, pack::DTYPE_F32,
                            pre, pre + m * 4, pre + m * 8);
                }
            });
            if (counter.read(1)[0] != 0) std::exit(1);
            return ms;
        };
        const float base = measure(std::false_type{}, ref.ptr);
        const float paired = measure(std::true_type{}, got.ptr);
        const auto result = got.read(n);
        exact("split40/pre/post/comb", ref.read(n), result);
        std::vector<float> row0;
        for (int l = 0; l < layers; ++l) {
            auto pre = result.begin() + l * m * stride + m * 24 * 40;
            row0.insert(row0.end(), pre, pre + 4);
            row0.insert(row0.end(), pre + m * 4, pre + m * 4 + 4);
            row0.insert(row0.end(), pre + m * 8, pre + m * 8 + 16);
        }
        if (m == 1) first = row0;
        exact("mHC BINV", first, row0);
        std::printf("mHC M=%d 80_sublayers base_ms=%.6f paired_ms=%.6f diffs=0\n", m, base, paired);
    }
}
} // namespace
} // namespace ds41::runtime

int main() {
    cudaDeviceProp dev{};
    CHECK_CUDA(cudaGetDeviceProperties(&dev, 0));
    std::printf("device=%s sm_%d%d SMs=%d\n", dev.name, dev.major, dev.minor, dev.multiProcessorCount);
    if (dev.major != 12 || dev.minor != 1) return 2;
    cudaStream_t stream{};
    CHECK_CUDA(cudaStreamCreate(&stream));
    std::mt19937 rng(3501);
    ds41::runtime::test_seed(stream, rng);
    ds41::runtime::test_support(stream, rng);
    ds41::runtime::test_mhc(stream, rng);
    CHECK_CUDA(cudaStreamDestroy(stream));
}
