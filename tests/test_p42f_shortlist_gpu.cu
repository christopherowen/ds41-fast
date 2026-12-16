// Standalone CUDA graph replay. Four simulated shards share a device.
#include "ds41_dspark_fast_body.cuh"
#include "ds41_dspark_gumbel_1ag.cuh"
#include <cassert>
#include <cstdio>

namespace sl = ds41::gumbel_1ag;
namespace gt = ds41::gumbel_top8;

static void check(cudaError_t status) {
    if (status == cudaSuccess) return;
    std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
    std::abort();
}

template<class T> static T* allocate(size_t n) {
    T* p = nullptr;
    check(cudaMallocManaged(&p, sizeof(T)*n));
    return p;
}

int main() {
    constexpr int V = ds41::kVocabSize / 4, K = 5;
    auto* logits = allocate<float>(4*K*V);
    auto* weights = allocate<int8_t>(V*256);
    auto* scales = allocate<float>(V);
    auto* emb = allocate<__nv_bfloat16>(4*V*256);
    auto* prev = allocate<int32_t>(1);
    auto* temp = allocate<float>(1);
    auto* seed = allocate<uint64_t>(1);
    auto* pos = allocate<uint64_t>(1);
    auto* scratch = allocate<uint64_t>(sl::kTiles*K*sl::kLocal);
    auto* gathered = allocate<sl::ShortlistCandI8>(4*K*sl::kLocal);
    auto* packets = allocate<gt::RankTop12LseCand>(4*K);
    auto* out = allocate<gt::DsparkTop8Out>(K);
    // Concentrate all winners in one stripe. Use exactly representable sums.
    for (int v = 0; v < V; ++v) {
        scales[v] = 1.f / 256;
        for (int d = 0; d < 256; ++d)
            weights[v*256+d] = (d == 0 ? (v/256)%31 - 15 : 0);
    }
    for (int v = 0; v < 4*V; ++v)
        for (int d = 0; d < 256; ++d) emb[v*256+d] = __float2bfloat16(d == 0 ? float(v%7)-3 : 0.f);
    for (int row = 0; row < 4*K; ++row) {
        std::fill_n(logits+row*V, V, -100.f);
        for (int c = 0; c < 65; ++c)
            logits[row*V + V-1-256*c] = float((row+1)%5);
    }
    *pos = 317;
    *seed = 19;
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    for (int r = 0; r < 4; ++r) {
        sl::select_tiles<<<dim3(sl::kTiles,K),256,0,stream>>>(logits+r*K*V, scratch, V);
        sl::pack_rows<<<K,256,0,stream>>>(scratch, weights, scales, gathered+r*K*sl::kLocal, r*V);
    }
    for (int j = 0; j < K; ++j) {
        sl::score_rows<<<32,256,0,stream>>>(gathered, prev, emb, 4*V, K, j, 1.f, 1.f, scratch);
        sl::pack_top16<<<1,256,0,stream>>>(scratch,temp,packets+4*j);
        ds41::dspark_p17f::dspark_reduce_asym_top16_lse_pack_p17f_kernel<><<<1,32,0,stream>>>(
            packets+4*j,4,seed,pos,temp,nullptr,nullptr,gt::Top8SwitchConfig{},j,out,prev,1,j);
    }
    check(cudaStreamEndCapture(stream, &graph));
    check(cudaGraphInstantiate(&exec, graph, 0));
    for (int replay = 0; replay < 2; ++replay) {
        *temp = float(replay);
        int p = *prev = 1 + 4*replay;
        check(cudaGraphLaunch(exec,stream));
        check(cudaStreamSynchronize(stream));
        for (int j = 0; j < K; ++j) {
            std::vector<uint64_t> expected;
            for (int r = 0; r < 4; ++r) {
                const int row = r*K+j;
                for (int i = 0; i < sl::kLocal; ++i) {
                    const int v = V-1-256*(64-i);
                    assert(gathered[row*sl::kLocal+i].tok_id == r*V+v);
                    const float score = logits[row*V+v]+(p%7-3)*weights[v*256]*scales[v];
                    expected.push_back(sl::key(score,r*V+v));
                }
            }
            std::sort(expected.rbegin(), expected.rend());
            gt::Top8Cand merged[16];
            double tail;
            assert(gt::gather_top16_lse_from_asym_ranks(packets+4*j,4,merged,tail,1.) == 16);
            for (int i = 0; i < 16; ++i) assert(sl::key(merged[i].logit, merged[i].id) == expected[i]);
            double mass = 0.;
            for (size_t i = 16; i < expected.size(); ++i) mass += std::exp(double(sl::value(expected[i])));
            assert(std::abs(std::log(mass) - tail) < 1e-5);
            p = out[j].primary_id;
            assert(p >= 0 && p < 4*V && (replay || p == merged[0].id));
        }
    }
    check(cudaGraphExecDestroy(exec));
    check(cudaGraphDestroy(graph));
    check(cudaStreamDestroy(stream));
    for (void* p : std::vector<void*>{logits,weights,scales,emb,prev,temp,seed,pos,scratch,gathered,packets,out})
        check(cudaFree(p));
    std::puts("PASS P42F four-shard shortlist and P17F graph replay");
}
