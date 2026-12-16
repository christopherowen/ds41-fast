// GB10 differential test and M=6 graph benchmark. Synthetic rank packets
// exercise all four row offsets without a model pack or network traffic.
#include "ds41_decode_fused.cuh"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define GPU(...) do { const cudaError_t e_ = (__VA_ARGS__); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "CUDA failure at line %d: %s\n", __LINE__, cudaGetErrorString(e_)); \
    std::exit(2); } } while (0)

namespace {
using namespace ds41;
using namespace ds41::decode_fused;
using BF = __nv_bfloat16;
using Bytes = std::vector<uint8_t>;
constexpr int Mmax = 8, Q = kQLoraRank, D = kHeadDim, H = kHiddenSize;
constexpr int N = kHeadsPerRank * D, O = kOLoraRank, G = kOGroups / kWorldSize;
constexpr int K = N / G, R = Q / 4, V = D / 4, Packet = R + V;
constexpr int Wqb = N * Q, Woa = G * O * K, Qkv = Packet * H;
constexpr DenseLoad modes[] = {DenseLoad::P12, DenseLoad::Async, DenseLoad::Wide};
static_assert(G == 2 && K == 4096 && Qkv * 4 <= Wqb && Woa <= Wqb);

template<class T>
struct Device {
    T* p{};
    explicit Device(size_t n) { GPU(cudaMalloc(&p, n * sizeof(T))); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    ~Device() { GPU(cudaFree(p)); }
    void put(const T* src, size_t n) {
        GPU(cudaMemcpy(p, src, n * sizeof(T), cudaMemcpyHostToDevice));
    }
    void append(Bytes& dst, size_t n) const {
        const size_t start = dst.size();
        dst.resize(start + n * sizeof(T));
        GPU(cudaMemcpy(dst.data() + start, p, n * sizeof(T), cudaMemcpyDeviceToHost));
    }
};

__global__ void fill(uint8_t* p, unsigned n, unsigned seed, bool scales) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    for (; i < n; i += gridDim.x * blockDim.x) {
        unsigned x = i ^ seed;
        x = (x ^ (x >> 16)) * 0x7feb352du;
        x = (x ^ (x >> 15)) * 0x846ca68bu;
        x ^= x >> 16;
        // Finite signed E4M3, including subnormals and both zeros.
        p[i] = scales ? uint8_t(119 + x % 9) : uint8_t((x & 128) | ((x >> 8) % 127));
    }
}

struct Fixture {
    cudaStream_t stream{};
    static constexpr int weight_bytes = kNumLayers * Wqb;
    Device<uint8_t> w{weight_bytes}, sw{weight_bytes / 1024};
    Device<uint8_t> a{Mmax * N}, sa{Mmax * N / 32};
    Device<BF> ag{Mmax * Packet * 4}, qr{Mmax * Q}, kv{Mmax * D}, out{Mmax * N};
    Device<uint8_t> qa{Mmax * Q}, qs{Mmax * Q / 32}, mid{Mmax * G * O}, ms{Mmax * G * O / 32};
    Device<BF> qw{Q}, kw{D};
    Device<int32_t> pos{Mmax};
    Device<float> freq{32};
    Device<comm::GpuRingDevState> ring{1};
    Device<comm::GpuDirectRingControl> ctrl{1};
    Device<wormhole::WormholeSharedWaveSync> wave{1};
    Device<BF> scratch{Mmax * Packet};

    Fixture() {
        GPU(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        fill<<<1024, 256>>>(w.p, weight_bytes, 17, false);
        fill<<<128, 256>>>(sw.p, weight_bytes / 1024, 29, true);
        fill<<<32, 256>>>(a.p, Mmax * N, 41, false);
        fill<<<8, 256>>>(sa.p, Mmax * N / 32, 53, true);
        GPU(cudaGetLastError());
        GPU(cudaDeviceSynchronize());
        std::array<BF, Q> weights{};
        for (int j = 0; j < Q; ++j) weights[j] = __float2bfloat16((j % 97 - 43) / 32.f);
        qw.put(weights.data(), Q);
        kw.put(weights.data() + 11, D);
        const int32_t positions[] = {0, 1, 257, 1024, 8191, 65535, 99999, 131071};
        pos.put(positions, Mmax);
        float f[32];
        for (int j = 0; j < 32; ++j) f[j] = (j + 1) / 33.f;
        freq.put(f, 32);
        GPU(cudaDeviceSynchronize());
    }
    ~Fixture() { GPU(cudaStreamDestroy(stream)); }

    void shard(DenseLoad mode, int m, int pdl, int rank, int layer = 0,
               int first = 0, bool direct = false) {
        const int base = layer * 4 * Qkv, kvbase = base + Q * H;
        QkvDirectMrSink sink{};
        if (direct) sink = {ctrl.p, ring.p, wave.p, comm::kRingFlagDefault};
        GPU(launch_fused_qkv_shard_mxfp8_p12(a.p + first * H, sa.p + first * H / 32,
            w.p + base, sw.p + base / 1024, w.p + kvbase, sw.p + kvbase / 1024,
            direct ? scratch.p : ag.p + rank * m * Packet, m, R, V, H,
            rank * R, rank * V, stream, pdl, sink, mode));
    }
    void norm(DenseLoad mode, int m, int pdl, bool direct = false, int first = 0) {
        GPU(launch_fused_qkv_post_norms_p12(direct ? nullptr : ag.p, qr.p, kv.p,
            qw.p, pack::DTYPE_BF16, kw.p, pack::DTYPE_BF16, pos.p + first, freq.p, qa.p, qs.p,
            m, kRmsNormEps, stream, pdl, nullptr, direct ? ring.p : nullptr, mode));
    }
    void query(DenseLoad mode, int m, int pdl, int layer = 0, int off = 0, int first = 0) {
        GPU(launch_wq_b_rope_p12(qa.p, qs.p, w.p + layer * Wqb, sw.p + layer * Wqb / 1024,
            out.p, m, N, Q, off, pos.p + first, freq.p, stream, pdl, mode));
    }
    void output(DenseLoad mode, int m, int pdl, int layer = 0, int off = 0, int first = 0) {
        GPU(launch_wo_a_fp8_p12(a.p + first * N, sa.p + first * N / 32, w.p + layer * Woa, sw.p + layer * Woa / 1024,
            mid.p, ms.p, m, O, K, G, off, stream, pdl, mode));
    }

    // Snapshot one row at a time to compare every prefix against the
    // same input at M=1, including both disjoint fields in each TX packet.
    std::vector<Bytes> run(DenseLoad mode, int m, int pdl, bool direct, bool offset, int first = 0) {
        if (direct) {
            comm::GpuRingDevState state{};
            state.self_rank = m % 4;
            // Simulate one credited local slot, with peer packets already resident.
            state.direct_mr_credit_seq = 1;
            GPU(cudaMemsetAsync(ctrl.p, 0, sizeof(*ctrl.p), stream));
            GPU(cudaMemsetAsync(wave.p, 0, sizeof(*wave.p), stream));
            const auto slot = comm::ring_slot_index(1);
            auto packet = [&](int rank) { return reinterpret_cast<uint8_t*>(ag.p + rank * m * Packet); };
            state.tx_buf[slot] = packet(state.self_rank);
            for (int j = 0; j < 3; ++j) state.rx_buf[slot][j] = packet(comm::ring_peer_rank(state.self_rank, j));
            ring.put(&state, 1);
            GPU(cudaDeviceSynchronize());
        }
        const int poison = mode == DenseLoad::P12 ? 0x5a : 0xa5;
        GPU(cudaMemsetAsync(ag.p, poison, 2 * m * Packet * 4, stream));
        GPU(cudaMemsetAsync(qr.p, poison, 2 * m * Q, stream));
        GPU(cudaMemsetAsync(kv.p, poison, 2 * m * D, stream));
        GPU(cudaMemsetAsync(qa.p, poison, m * Q, stream));
        GPU(cudaMemsetAsync(qs.p, poison, m * Q / 32, stream));
        GPU(cudaMemsetAsync(out.p, poison, 2 * m * N, stream));
        GPU(cudaMemsetAsync(mid.p, poison, m * G * O, stream));
        GPU(cudaMemsetAsync(ms.p, poison, m * G * O / 32, stream));
        const int local = m % 4;
        for (int r = 0; r < 4; ++r) if (r != local) shard(mode, m, pdl, r, 0, first);
        shard(mode, m, pdl, local, 0, first, direct);
        norm(mode, m, pdl, direct, first);
        query(mode, m, pdl, 0, offset ? 3 * N : 0, first);
        output(mode, m, pdl, 0, offset ? 3 * G * O : 0, first);
        GPU(cudaStreamSynchronize(stream));
        if (direct) {
            comm::GpuRingDevState state{};
            GPU(cudaMemcpy(&state, ring.p, sizeof(state), cudaMemcpyDeviceToHost));
            if (state.gpu_seq_counter != 1 || state.fault_cached) {
                std::fprintf(stderr, "QKV direct publication failed M=%d mode=%d\n", m, int(mode));
                std::exit(1);
            }
        }

        std::vector<Bytes> rows(m);
        auto collect = [&](const auto& buf, int stride, int repeat = 1) {
            Bytes bytes;
            buf.append(bytes, m * stride * repeat);
            auto ptr = bytes.begin();
            auto field = [&](int width) {
                for (auto& row : rows) {
                    row.insert(row.end(), ptr, ptr + width);
                    ptr += width;
                }
            };
            for (int r = 0; r < repeat; ++r) {
                if (repeat == 4) { field(2 * R); field(2 * V); }
                else field(int(bytes.size()) / m);
            }
        };
        collect(ag, Packet, 4);
        collect(qr, Q);
        collect(kv, D);
        collect(qa, Q);
        collect(qs, Q / 32);
        collect(out, N);
        collect(mid, G * O);
        collect(ms, G * O / 32);
        return rows;
    }
};

void parity(Fixture& f) {
    for (bool offset : {false, true}) {
        std::array<Bytes, Mmax> ref;
        for (int i = 0; i < Mmax; ++i) ref[i] = f.run(DenseLoad::P12, 1, 0, false, offset, i)[0];
        for (int m = 1; m <= Mmax; ++m) {
            for (auto mode : modes) for (int pdl : {0, 1}) {
                const auto rows = f.run(mode, m, pdl, pdl != 0, offset);
                for (int i = 0; i < m; ++i) {
                    if (rows[i] == ref[i]) continue;
                    const auto byte = std::mismatch(rows[i].begin(), rows[i].end(),
                                                    ref[i].begin(), ref[i].end()).first - rows[i].begin();
                    std::fprintf(stderr, "Mismatch mode=%d M=%d pdl=%d offset=%d row=%d byte=%td\n",
                                 int(mode), m, pdl, int(offset), i, byte);
                    std::exit(1);
                }
            }
        }
    }
    std::puts("Pass 41B byte parity and batch invariance passed for M=1..8");
}

// Each replay streams 40 distinct layers. Weights alone exceed L2 for
// every projection. Norms reuse the same four packets, with no wire time.
template<class F>
void benchmark(Fixture& fixture, const char* name, int bytes, F launch) {
    const auto stream = fixture.stream;
    cudaGraphExec_t exec[3]{};
    for (auto mode : modes) {
        cudaGraph_t graph{};
        GPU(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        for (int l = 0; l < kNumLayers; ++l) launch(mode, l);
        GPU(cudaStreamEndCapture(stream, &graph));
        GPU(cudaGraphInstantiate(&exec[int(mode)], graph, 0));
        GPU(cudaGraphDestroy(graph));
        GPU(cudaGraphLaunch(exec[int(mode)], stream));
        GPU(cudaStreamSynchronize(stream));
    }
    cudaEvent_t start{}, stop{};
    GPU(cudaEventCreate(&start));
    GPU(cudaEventCreate(&stop));
    constexpr int samples = 21;
    float times[3][samples]{};
    for (int i = 0; i < samples; ++i) {
        for (int j = 0; j < 3; ++j) {
            const int path = (i + j) % 3;
            GPU(cudaEventRecord(start, stream));
            GPU(cudaGraphLaunch(exec[path], stream));
            GPU(cudaEventRecord(stop, stream));
            GPU(cudaEventSynchronize(stop));
            GPU(cudaEventElapsedTime(&times[path][i], start, stop));
        }
    }
    for (int path = 0; path < 3; ++path) {
        GPU(cudaGraphExecDestroy(exec[path]));
        std::sort(times[path], times[path] + samples);
        const double ms = times[path][samples / 2];
        std::printf("%-10s mode=%d M=6 %dL median %.4f ms  delta %+.4f ms",
                    name, path, kNumLayers, ms, ms - times[0][samples / 2]);
        if (bytes) {
            const double mb = double(bytes + bytes / 1024) * kNumLayers / 1e6;
            std::printf("  %.3f MB incl. scales  %.1f GB/s  245 GB/s target %.4f ms",
                        mb, mb / ms, mb / 245.);
        }
        std::puts("");
    }
    GPU(cudaEventDestroy(start));
    GPU(cudaEventDestroy(stop));
}

template<class Kernel>
void occupancy(const char* name, Kernel fn, int blocks, int sms) {
    int active{};
    cudaFuncAttributes attrs{};
    GPU(cudaFuncGetAttributes(&attrs, fn));
    GPU(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, fn, 128, 0));
    if (active <= 0) std::exit(2);
    std::printf("%s wide: %d regs, %zu shared bytes, %d resident CTAs/SM, %d CTAs, %.2f waves\n",
                name, attrs.numRegs, attrs.sharedSizeBytes, active, blocks, double(blocks) / (active * sms));
}
} // namespace

int main() {
    cudaDeviceProp prop{};
    GPU(cudaGetDeviceProperties(&prop, 0));
    if (prop.major != 12 || prop.minor != 1 || !ds41::decode_fused::decode_tide_enabled()) {
        std::fprintf(stderr, "Requires SM121a and DS41_DECODE_TIDE enabled\n");
        return 2;
    }
    std::printf("%s, %d SMs\n", prop.name, prop.multiProcessorCount);
    occupancy("WQ_B", rt_linear_mxfp8_tc_decode_p12_kernel<true, 1, 4, 8, 2, 1, D, true, 8, DenseLoad::Wide>,
              N / 32, prop.multiProcessorCount);
    occupancy("WO_A", rt_linear_mxfp8_tc_decode_p12_kernel<true, 1, 4, 16, 2, 3, 512, true, 8, DenseLoad::Wide>,
              O * G / 32, prop.multiProcessorCount);
    occupancy("QKV", rt_fused_qkv_shard_mxfp8_p12_kernel<1, 4, 16, 2, true, 8, DenseLoad::Wide>,
              Packet / 8, prop.multiProcessorCount);
    Fixture f;
    parity(f);
    f.run(DenseLoad::P12, 6, 0, false, false);
    benchmark(f, "WQ_B", Wqb, [&](DenseLoad path, int layer) { f.query(path, 6, 1, layer); });
    benchmark(f, "WO_A", Woa, [&](DenseLoad path, int layer) { f.output(path, 6, 1, layer); });
    benchmark(f, "QKV", Qkv, [&](DenseLoad path, int layer) { f.shard(path, 6, 1, 0, layer); });
    benchmark(f, "norms", 0, [&](DenseLoad path, int) { f.norm(path, 6, 1); });
}
