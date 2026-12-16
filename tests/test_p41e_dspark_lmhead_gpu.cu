// Standalone sm_121a differential tests. All encoding, allocation, transfers
// and correctness checks are outside the CUDA event timing intervals.
#include "ds41_dspark_body_opt.cuh"
#include "ds41_dspark_fast_body.cuh"
#include "ds41_pb_cert_bv_cuda.cuh"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

namespace p = ds41::p37d;
namespace head = ds41::runtime::dspark_int8;
namespace draft = ds41::dspark_p17f;
namespace body = ds41::dspark_body_opt;
namespace pb = ds41::pb_cert;
using bf = __nv_bfloat16;

#define CHECK(...) do { if (!(__VA_ARGS__)) { \
    std::fprintf(stderr,"FAIL line %d: %s\n",__LINE__,#__VA_ARGS__); std::exit(1); } } while (0)
#define GPU(...) do { const auto err = (__VA_ARGS__); if (err != cudaSuccess) { \
    std::fprintf(stderr,"CUDA line %d: %s\n",__LINE__,cudaGetErrorString(err)); std::exit(2); } } while (0)

namespace {
constexpr int H = 5120, V = 32320;
std::mt19937 rng(41);

template<class T>
struct Buffer {
    T* d = nullptr;
    explicit Buffer(size_t n) { GPU(cudaMalloc(&d,n*sizeof(T))); }
    explicit Buffer(const std::vector<T>& h) : Buffer(h.size()) { put(h); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { GPU(cudaFree(d)); }
    void put(const std::vector<T>& h) {
        GPU(cudaMemcpy(d,h.data(),h.size()*sizeof(T),cudaMemcpyHostToDevice));
    }
    std::vector<T> get(size_t n) const {
        std::vector<T> h(n);
        GPU(cudaMemcpy(h.data(),d,n*sizeof(T),cudaMemcpyDeviceToHost));
        return h;
    }
};

std::vector<bf> activations(int count) {
    std::vector<bf> v(count);
    for (auto& f : v) f = __float2bfloat16(float(int(rng()%2049)-1024)/1024.f);
    return v;
}

template<class T>
void exact(const Buffer<T>& a, const Buffer<T>& b, int n) {
    CHECK(std::memcmp(a.get(n).data(),b.get(n).data(),n*sizeof(T)) == 0);
}

template<class F>
void time_ms(const char* label, F run) {
    cudaEvent_t start,stop;
    GPU(cudaEventCreate(&start));
    GPU(cudaEventCreate(&stop));
    run();
    GPU(cudaEventRecord(start));
    for (int i = 0; i < 50; ++i) run();
    GPU(cudaEventRecord(stop));
    GPU(cudaEventSynchronize(stop));
    float ms = 0;
    GPU(cudaEventElapsedTime(&ms,start,stop));
    std::printf("%s %.4f ms\n",label,ms/50);
    GPU(cudaEventDestroy(start));
    GPU(cudaEventDestroy(stop));
}

template<class F>
void replay(F run) {
    cudaStream_t stream;
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    GPU(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    GPU(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
    run(stream);
    GPU(cudaStreamEndCapture(stream,&graph));
    GPU(cudaGraphInstantiate(&exec,graph,0));
    for (int i = 0; i < 2; ++i) GPU(cudaGraphLaunch(exec,stream));
    GPU(cudaStreamSynchronize(stream));
    GPU(cudaGraphExecDestroy(exec));
    GPU(cudaGraphDestroy(graph));
    GPU(cudaStreamDestroy(stream));
}

std::vector<int> top8(const float* scores) {
    std::vector<int> ids(V);
    std::iota(ids.begin(),ids.end(),0);
    std::partial_sort(ids.begin(),ids.begin()+8,ids.end(),[&](int a, int b) {
        return scores[a] > scores[b] || (scores[a] == scores[b] && a < b);
    });
    ids.resize(8);
    return ids;
}

void proposals() {
    std::vector<int8_t> raw(V*H);
    std::normal_distribution<float> normal(0,27);
    for (auto& q : raw) q = int8_t(std::clamp(int(std::round(normal(rng))),-127,127));
    for (int i = 0; i < 256; ++i) raw[i] = int8_t(i-128);
    Buffer<int8_t> w(raw);
    Buffer<float> scales(std::vector<float>(V,0.001f)), ref(V*8), out(V*8);
    Buffer<bf> x(activations(8*H));
    draft::DsparkHostState state{};
    setenv("DS41_DSPARK_HEAD_PACKED5","1",1);
    GPU(draft::prepare_packed7(state,w.d,scales.d,V,H));
    unsetenv("DS41_DSPARK_HEAD_PACKED5");
    CHECK(state.packed7.tiles && state.packed7.draft5 && state.packed_scale == scales.d);
    CHECK(w.get(raw.size()) == raw);
    const p::HeadView exact_view = state.packed7;
    auto baseline = [&](int m) {
        CHECK(head::launch_dspark_int8_head(x.d,w.d,scales.d,ref.d,m,V,H,nullptr));
    };
    auto packed = [&](int m, auto view, cudaStream_t stream) {
        CHECK(head::launch_head_5120<7>(x.d,nullptr,scales.d,out.d,m,V,stream,view));
    };
    for (int m = 1; m <= 8; ++m) {
        baseline(m);
        packed(m,exact_view,nullptr);
        exact(ref,out,m*V);
    }
    time_ms("DSpark raw M=5",[&] { baseline(5); });
    time_ms("DSpark packed7 M=5",[&] { packed(5,exact_view,nullptr); });
    time_ms("DSpark packed5 + refinement M=5",[&] { packed(5,state.packed7,nullptr); });
    replay([&](cudaStream_t stream) { packed(5,state.packed7,stream); });
    auto captured = out.get(5*V);
    packed(5,state.packed7,nullptr);
    CHECK(out.get(5*V) == captured);

    int winners = 0, hits = 0;
    constexpr int trials = 512;
    for (int it = 0; it < trials; it += 8) {
        x.put(activations(8*H));
        baseline(8);
        packed(8,state.packed7,nullptr);
        const auto a = ref.get(8*V), b = out.get(8*V);
        for (int r = 0; r < 8; ++r) {
            const auto u = top8(a.data()+r*V), v = top8(b.data()+r*V);
            winners += u[0] == v[0];
            for (int k = 0; k < 8; ++k) hits += u[k] == v[k];
        }
    }
    std::printf("packed5 synthetic argmax %d/%d, ordered top-8 %d/%d\n",
                winners,trials,hits,trials*8);
    CHECK(winners*1000 > trials*997 && hits*1000 > trials*8*997);
    const int8_t* restored = nullptr;
    GPU(draft::restore_raw_head(state.packed7,restored,nullptr));
    state.release_packed7();
    CHECK(!state.packed7.tiles && !state.packed7.draft5);
    std::vector<int8_t> roundtrip(raw.size());
    GPU(cudaMemcpy(roundtrip.data(),restored,raw.size(),cudaMemcpyDeviceToHost));
    CHECK(roundtrip == raw && w.get(raw.size()) == raw);
    GPU(cudaFree(const_cast<int8_t*>(restored)));
}

void screening(int n) {
    const auto l = pb::PbCertHeadLayout::make(n);
    std::vector<int32_t> indices(H);
    std::iota(indices.begin(),indices.end(),0);
    Buffer<int32_t> idx(indices);
    Buffer<bf> w(activations(n*H)), xo(activations(8*64)), xr(activations(8*l.K_rem));
    Buffer<uint16_t> wo(n*64);
    Buffer<int8_t> q(l.w_int8_bytes());
    Buffer<uint8_t> bs(l.blk_scale_bytes());
    Buffer<float> rs(n), en(n), wn(n), ref(n*8), out(n*8);
    Buffer<float> rem(std::vector<float>(8,40.f)), full(std::vector<float>(8,42.f));
    pb::cuda::launch_pack_lm_head_pb_cert_int8_o64(w.d,idx.d,idx.d+64,wo.d,q.d,bs.d,
        rs.d,en.d,wn.d,l,nullptr);
    GPU(cudaDeviceSynchronize());
    pb::PbCertHeadDeviceView h{l,idx.d,idx.d+64,wo.d,q.d,bs.d,rs.d,en.d,wn.d};
    head::PbPacked7 copy{};
    GPU(head::prepare_pb_packed7(copy,h));
    const int8_t* invalid = nullptr;
    CHECK(draft::restore_raw_head(copy.view,invalid,nullptr) == cudaErrorInvalidValue);
    CHECK(!invalid);
    const std::vector<int> init(8,pb::cuda::pbc_neg_inf_ordered_int());
    Buffer<int> hi(init), hi_ref(init);
    auto baseline = [&](int m) {
        pb::cuda::launch_pb_cert_int8_o64_gemv(xo.d,xr.d,h,rem.d,full.d,ref.d,hi_ref.d,m,nullptr);
    };
    auto run = [&](int m, cudaStream_t stream, bool force = false) {
        return head::launch_pb_cert_packed7(xo.d,xr.d,h,copy,rem.d,full.d,out.d,hi.d,m,stream,force);
    };
    CHECK(!run(9,nullptr) && !run(1,nullptr,true));
    h.w_int8 = q.d+16;
    CHECK(!run(1,nullptr));
    h.w_int8 = q.d;
    for (int m = 1; m <= 8; ++m) {
        hi.put(init);
        hi_ref.put(init);
        baseline(m);
        if (m == 6) replay([&](cudaStream_t stream) { CHECK(run(m,stream)); });
        else CHECK(run(m,nullptr));
        exact(ref,out,m*n);
        exact(hi_ref,hi,8);
    }
    if (n == V) {
        time_ms("PB-Cert raw M=6",[&] { baseline(6); });
        time_ms("PB-Cert packed7 M=6",[&] { CHECK(run(6,nullptr)); });
    }
    copy.release();
    CHECK(!run(1,nullptr));
}

void router(int m) {
    constexpr int e = 128;
    Buffer<bf> x(activations(m*H)), w(activations(e*H));
    GPU(cudaMemset(x.d,0,H*sizeof(bf))); // tie all experts on the first token
    Buffer<float> raw(m*e), ref(m*e), bias(std::vector<float>(e,0.f)), rw(3*m), pair(3*m);
    Buffer<int> ids(3*m), active(e), offs(e+1), rows(3*m), map(3*m), count(1);
    Buffer<unsigned> ctr(2);
    Buffer<uint8_t> slots(3*m);
    body::launch_dspark_router_topk3_csr(x.d,w.d,bias.d,ds41::pack::DTYPE_F32,raw.d,ids.d,
        rw.d,active.d,offs.d,rows.d,pair.d,map.d,slots.d,count.d,ctr.d,m,e,H,nullptr);
    if (m <= 16) {
        body::dspark_router_bf16_tc_kernel<1><<<e/8,128>>>(x.d,w.d,ref.d,m,e,H);
        exact(ref,raw,m*e);
    }
    const auto a = active.get(e), o = offs.get(e+1), t = rows.get(3*m), inv = map.get(3*m);
    const auto id = ids.get(3*m);
    const auto scores = raw.get(m*e), weights = rw.get(3*m), sorted = pair.get(3*m);
    const auto slot = slots.get(3*m);
    std::vector<int> order(e);
    for (int r = 0; r < m; ++r) {
        std::iota(order.begin(),order.end(),0);
        std::stable_sort(order.begin(),order.end(),[&](int i,int j) {
            return scores[r*e+i] > scores[r*e+j];
        });
        std::sort(order.begin(),order.begin()+3);
        for (int k = 0; k < 3; ++k) CHECK(id[3*r+k] == order[k]);
    }
    int total = 0, experts = 0;
    CHECK(o[0] == 0);
    for (int j = 0; j < e; ++j) {
        const int start = total;
        for (int i = 0; i < 3*m; ++i) if (id[i] == j) {
            CHECK(t[total] == i/3 && slot[total] == i%3 && inv[i] == total);
            CHECK(sorted[total] == weights[i]);
            ++total;
        }
        if (total != start) {
            CHECK(a[experts] == j && o[experts+1] == total);
            ++experts;
        }
    }
    CHECK(experts == count.get(1)[0] && total == 3*m);
}
// Closed-form routed W2. Each token visits three experts in order,
// with exact powers of two for every MX scale and unit FP4 weights.
// Test both short tails and a second 32-row tile, then reuse the tickets.
void routed_w2(int m, int k) {
    constexpr int n = 128;
    std::vector<int> tokens(3*m);
    std::vector<uint8_t> slots(3*m), scales(3*m*k/32);
    for (int i = 0; i < 3*m; ++i) {
        tokens[i] = i%m;
        slots[i] = uint8_t(i/m);
        std::fill_n(scales.begin()+i*(k/32),k/32,uint8_t(127+(i%m)%4+i/m));
    }
    Buffer<int> ids(tokens), active(std::vector<int>{0,1,2}), offsets(std::vector<int>{0,m,2*m,3*m});
    Buffer<int> count(std::vector<int>{3});
    Buffer<uint8_t> slot(slots), a(std::vector<uint8_t>(3*m*k,0x38)), sa(scales);
    Buffer<uint8_t> w(std::vector<uint8_t>(n*k/2,0x22)), sw(std::vector<uint8_t>(n*k/32,127));
    Buffer<const uint8_t*> weights(std::vector<const uint8_t*>(3,w.d));
    Buffer<const uint8_t*> weight_scales(std::vector<const uint8_t*>(3,sw.d));
    Buffer<unsigned> tickets(std::vector<unsigned>(m*n/64,0)), ctr(1);
    Buffer<float> shared(std::vector<float>(m*n,0.25f)), out(m*n);
    for (int pass = 0; pass < 2; ++pass) {
        GPU(cudaMemset(ctr.d,0,sizeof(unsigned)));
        body::launch_dspark_moe_w2_fused_combine(a.d,sa.d,offsets.d,active.d,count.d,
            weights.d,weight_scales.d,nullptr,ids.d,slot.d,shared.d,out.d,tickets.d,ctr.d,
            m,3,3,k,n,48,nullptr);
        const auto result = out.get(m*n);
        for (int i = 0; i < m*n; ++i) CHECK(result[i] == 0.25f + k*7*(1 << ((i/n)%4)));
        CHECK(tickets.get(m*n/64) == std::vector<unsigned>(m*n/64,0));
    }
}
} // namespace

int main() {
    for (int m : {1,5,16,33,96,128}) router(m);
    for (int m : {1,5,17,49}) for (int k : {512,576}) routed_w2(m,k);
    proposals();
    screening(7);
    screening(V);
    GPU(cudaDeviceSynchronize());
    std::puts("P41E GPU checks passed");
}
