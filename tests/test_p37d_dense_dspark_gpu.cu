// Standalone GB10 differential benchmark. All allocation/encoding, parity
// checks and cache eviction are outside the timed interval.
// Even when benchmarking a build with the opt-in raw path enabled,
// keep the public launcher as the original GEMV oracle in this TU.
#undef DS41_P37D_RAW_HEAD
#undef DS41_P37D_ROLLOUT
#include "ds41_decode_fused.cuh"
#include "ds41_dspark_fast_body.cuh"
#include "ds41_z2b_mxfp8.cuh"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <vector>

namespace p = ds41::p37d;
namespace z = ds41::z2b;
namespace head = ds41::runtime::dspark_int8;
namespace gt = ds41::gumbel_top8;
namespace roll = ds41::dspark_p17f;
namespace b2 = ds41::b2;

#define REQUIRE(...) do { if (!(__VA_ARGS__)) { \
    std::fprintf(stderr,"FAIL line %d: %s\n",__LINE__,#__VA_ARGS__); std::exit(1); } } while (0)
#define GPU(...) do { const cudaError_t err_ = (__VA_ARGS__); if (err_ != cudaSuccess) { \
    std::fprintf(stderr,"CUDA line %d: %s\n",__LINE__,cudaGetErrorString(err_)); std::exit(2); } } while (0)

namespace {
constexpr int V = 32320, H = 5120, rows = 8;
constexpr int batches[] = {1,4,5,6,8};
using bf = __nv_bfloat16;

template<class T>
struct Buffer {
    T* d = nullptr;
    explicit Buffer(size_t n) {
        if (n) GPU(cudaMalloc(&d,n*sizeof(T)));
    }
    explicit Buffer(const std::vector<T>& h) : Buffer(h.size()) {
        if (d) GPU(cudaMemcpy(d,h.data(),h.size()*sizeof(T),cudaMemcpyHostToDevice));
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { if (d) GPU(cudaFree(d)); }
};

std::vector<uint8_t> download(const void* ptr, size_t bytes) {
    std::vector<uint8_t> h(bytes);
    GPU(cudaMemcpy(h.data(),ptr,bytes,cudaMemcpyDeviceToHost));
    return h;
}

void exact(const char* label, const std::vector<uint8_t>& x, const std::vector<uint8_t>& y) {
    REQUIRE(x.size() == y.size());
    const auto at = std::mismatch(x.begin(),x.end(),y.begin()).first-x.begin();
    if (size_t(at) != x.size()) {
        std::fprintf(stderr,"%s first differing byte %td: %02x vs %02x\n",label,at,x[at],y[at]);
        std::exit(1);
    }
}

__global__ void evict(const uint4* data, unsigned count, unsigned* sink) {
    const unsigned tid = blockIdx.x*blockDim.x+threadIdx.x;
    unsigned sum = 0;
    for (unsigned i = tid; i < count; i += gridDim.x*blockDim.x) {
        const uint4 a = data[i];
        sum ^= a.x ^ a.y ^ a.z ^ a.w;
    }
    sink[tid] = sum;
}

struct Timer {
    static constexpr unsigned words = (64u<<20)/sizeof(uint4);
    Buffer<uint4> flush{words};
    Buffer<unsigned> sink{256*256};
    cudaEvent_t start,stop;
    Timer() {
        GPU(cudaMemset(flush.d,0xa5,words*sizeof(uint4)));
        GPU(cudaEventCreate(&start));
        GPU(cudaEventCreate(&stop));
    }
    ~Timer() { GPU(cudaEventDestroy(start)); GPU(cudaEventDestroy(stop)); }

    template<class F>
    float sample(F& fn, bool cold) {
        if (cold) evict<<<256,256>>>(flush.d,words,sink.d);
        GPU(cudaEventRecord(start));
        fn();
        GPU(cudaPeekAtLastError());
        GPU(cudaEventRecord(stop));
        GPU(cudaEventSynchronize(stop));
        float ms = 0;
        GPU(cudaEventElapsedTime(&ms,start,stop));
        return ms;
    }

    template<class A, class B>
    void compare(const char* label, int m, A baseline, B candidate, bool cold = true) {
        std::vector<float> a,b,d;
        for (int i = -5; i < 31; ++i) {
            float x,y;
            if (i%2) { x = sample(baseline,cold); y = sample(candidate,cold); }
            else     { y = sample(candidate,cold); x = sample(baseline,cold); }
            if (i >= 0) { a.push_back(x); b.push_back(y); d.push_back(x-y); }
        }
        auto median = [](std::vector<float>& v) {
            std::sort(v.begin(),v.end());
            return v[v.size()/2];
        };
        std::printf("%-26s M=%d base_ms=%.6f candidate_ms=%.6f paired_saved_ms=%+.6f\n",
                    label,m,median(a),median(b),median(d));
    }
};

template<int Bits>
__global__ void verify_head(p::HeadView v, const int8_t* raw, unsigned* errors) {
    const unsigned i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= unsigned(v.rows*v.cols/16)) return;
    const auto lane = p::decode_lane<Bits>(v,i/32,i%32);
    const auto ref = reinterpret_cast<const uint4*>(raw)[i];
    if (lane.x != ref.x || lane.y != ref.y || lane.z != ref.z || lane.w != ref.w)
        atomicAdd(errors,1u);
}

void packed_rollout(const bf* x, const int8_t* w, const float* scale, p::HeadView packed);

void test_resident_head() {
    constexpr int n = 7;
    std::vector<int8_t> bytes(n*H);
    for (size_t i = 0; i < bytes.size(); ++i)
        bytes[i] = i%503 == 0 ? -128 : int8_t(int(i%128)-64);
    Buffer<float> scales(std::vector<float>(n,1.f));
    roll::DsparkHostState state{};
    {
        Buffer<int8_t> src(bytes);
        GPU(roll::prepare_packed7(state,src.d,scales.d,n,H));
        REQUIRE(state.packed7.tiles && state.packed_scale == scales.d);
    }
    const int8_t* restored = nullptr;
    GPU(roll::restore_raw_head(state.packed7,restored,nullptr));
    state.release_packed7();
    REQUIRE(!state.packed7.tiles && !state.packed_scale);
    exact("packed-only to raw",{bytes.begin(),bytes.end()},download(restored,bytes.size()));
    GPU(cudaFree(const_cast<int8_t*>(restored)));

    // Every lane needs a patch. The raw matrix must remain the only copy.
    Buffer<int8_t> dense(std::vector<int8_t>(n*H,127));
    GPU(roll::prepare_packed7(state,dense.d,scales.d,n,H));
    REQUIRE(!state.packed7.tiles && !state.packed_scale);
}

template<int Bits>
void head_case(Timer& timer, const std::vector<int8_t>& raw, const int8_t* w,
               const bf* x, const float* scale, const std::vector<uint8_t>& solo) {
    p::PackedHead h;
    if constexpr (Bits != 8) {
        REQUIRE(p::pack_head(raw.data(),V,H,Bits,h) && p::valid_head(h));
        std::printf("INT8 s%d bytes=%zu ratio=%.6f\n",Bits,h.bytes(),double(h.bytes())/raw.size());
    }
    Buffer<uint8_t> storage(h.bytes());
    p::HeadView v{};
    if constexpr (Bits != 8) {
        REQUIRE(head::upload_packed_head(h,storage.d,h.bytes()-1,v) == cudaErrorInvalidValue);
        GPU(head::upload_packed_head(h,storage.d,h.bytes(),v));
        Buffer<unsigned> errors(1);
        GPU(cudaMemset(errors.d,0,sizeof(unsigned)));
        verify_head<Bits><<<(V*H/16+255)/256,256>>>(v,w,errors.d);
        unsigned count;
        GPU(cudaMemcpy(&count,errors.d,sizeof(count),cudaMemcpyDeviceToHost));
        REQUIRE(count == 0);
    }
    if constexpr (Bits == 7) packed_rollout(x,w,scale,v);
    Buffer<float> old(rows*V), out(rows*V);
    for (int m = 1; m <= rows; ++m) {
        const size_t bytes = size_t(m)*V*sizeof(float);
        auto ref = [&] { REQUIRE(head::launch_dspark_int8_head(x,w,scale,old.d,m,V,H,nullptr)); };
        auto run = [&] { REQUIRE(head::launch_head_5120<Bits>(x,w,scale,out.d,m,V,nullptr,v)); };
        GPU(cudaMemset(out.d,0xff,bytes));
        ref(); run();
        const auto result = download(out.d,bytes);
        exact("INT8 logits",download(old.d,bytes),result);
        exact("INT8 BINV",{solo.begin(),solo.begin()+bytes},result);
        if (std::find(std::begin(batches),std::end(batches),m) != std::end(batches))
            timer.compare(Bits == 8 ? "INT8 raw two loads" : Bits == 6 ? "INT8 packed6" : "INT8 packed7",m,ref,run);
    }
}

void bench_head(Timer& timer) {
    std::mt19937 rng(37);
    std::vector<int8_t> raw(V*H);
    if (const char* path = std::getenv("P37D_HEAD_I8")) {
        std::ifstream f(path,std::ios::binary);
        REQUIRE(f.read(reinterpret_cast<char*>(raw.data()),raw.size()) && f.peek() == EOF);
        std::puts("Head weights from P37D_HEAD_I8, synthetic activations/scales");
    } else {
        std::puts("Synthetic head: Gaussian sigma=24 with injected extrema");
        std::normal_distribution<float> normal(0,24);
        for (auto& v : raw) v = int8_t(std::clamp(int(std::round(normal(rng))),-128,127));
        for (int i = 0; i < 256; ++i) raw[i] = int8_t(i-128);
    }
    std::vector<bf> x(rows*H);
    std::vector<float> scale(V);
    for (auto& a : x) a = __float2bfloat16((int(rng()%2049)-1024)/317.f);
    for (auto& a : scale) a = (1+rng()%127)/65536.f;
    Buffer<bf> dx(x);
    Buffer<int8_t> dw(raw);
    Buffer<float> ds(scale), solo(rows*V);
    for (int i = 0; i < rows; ++i)
        REQUIRE(head::launch_dspark_int8_head(dx.d+i*H,dw.d,ds.d,solo.d+i*V,1,V,H,nullptr));
    auto y = download(solo.d,rows*V*sizeof(float));
    head_case<8>(timer,raw,dw.d,dx.d,ds.d,y);
    head_case<6>(timer,raw,dw.d,dx.d,ds.d,y);
    head_case<7>(timer,raw,dw.d,dx.d,ds.d,y);
}

template<bool BF16>
void bench_dense(Timer& timer, const char* name, int n, int k, int groups = 1, int split = 0) {
    std::mt19937 rng(n+k);
    std::vector<uint8_t> w(n*k), s(w.size()/1024), a(rows*k*groups), sa(a.size()/32);
    // 1/8 broad exponents with no E4M3 NaNs. Independent signs, mantissas and scales.
    for (auto& v : w) {
        const unsigned e = rng()%8 ? 8+rng()%3 : rng()%15;
        v = uint8_t((rng()&0x87) | (e<<3));
    }
    for (auto& v : a) v = uint8_t((rng()&0x87) | ((rng()%15)<<3));
    for (auto& v : s) v = uint8_t(119+rng()%7);
    for (auto& v : sa) v = uint8_t(120+rng()%8);
    Buffer<uint8_t> dw(w), ds(s), da(a), dsa(sa);
    z::Z2bBlob blob;
    z::Z2bEncodeOptions opt;
    opt.verify_host_roundtrip = true;
    REQUIRE(z::encode_mxfp8(w.data(),s.data(),n,k,z::ScaleMode::Block32x32Raw8,opt,blob));
    REQUIRE(blob.compressed);
    std::vector<uint16_t> mid;
    if (k == H) REQUIRE(p::make_midpoints(blob,mid));
    Buffer<uint16_t> dm(mid);
    z::Z2bDeviceTensor t;
    GPU(z::upload_z2b_tensor(blob,t));
    uint32_t errors = 0;
    GPU(z::verify_z2b_roundtrip_gpu(t.view,dw.d,ds.d,nullptr,&errors));
    REQUIRE(!errors);
    std::printf("%s N=%d K=%d groups=%d raw=%zu compressed=%zu bytes\n",
                name,n,k,groups,w.size()+s.size(),t.bytes+2*mid.size());
    const size_t elem = BF16 ? 2 : 4;
    Buffer<uint8_t> raw(rows*n*elem), current(rows*n*elem), out(rows*n*elem);
    z::Z2bDecodeLaunchConfig cfg{};
    cfg.out_bf16 = BF16;
    cfg.enable_pdl = false;
    cfg.groups = groups;
    const int ng = n/groups;
    auto reference = [&](int m) {
        if (split) {
            ds41::decode_fused::launch_fused_qkv_shard_mxfp8_p12(
                da.d,dsa.d,dw.d,ds.d,dw.d+split*k,ds.d+split*k/1024,
                reinterpret_cast<bf*>(raw.d),m,split,n-split,k,0,0,nullptr,0);
            return;
        }
        auto launch = [&](auto step, auto stages) {
            constexpr int warps = BF16 ? 4 : 2;
            ds41::decode_fused::rt_linear_mxfp8_tc_decode_p12_kernel<
                BF16,1,warps,decltype(step)::value,decltype(stages)::value,0,512,false,8>
                <<<dim3(ng/(warps*8),1,groups),warps*32>>>(
                    da.d,dsa.d,dw.d,ds.d,raw.d,m,ng,k,0,0,k,k*groups,k,n,ng,ng);
        };
        if (k == 576) launch(std::integral_constant<int,6>{},std::integral_constant<int,2>{});
        else if (k == 1280) launch(std::integral_constant<int,8>{},std::integral_constant<int,3>{});
        else launch(std::integral_constant<int,16>{},std::integral_constant<int,2>{});
    };
    // Canonicalize split TX packets only for the offline comparisons.
    auto canonical = [&](const uint8_t* d, int m, bool tx) {
        auto y = download(d,m*n*elem);
        if (tx) {
            const auto tmp = y;
            for (int i = 0; i < m; ++i) {
                std::memcpy(y.data()+i*n*elem,tmp.data()+i*split*elem,split*elem);
                std::memcpy(y.data()+(i*n+split)*elem,tmp.data()+(m*split+i*(n-split))*elem,(n-split)*elem);
            }
        }
        return y;
    };
    std::vector<uint8_t> solo;
    if (k == 576) {
        REQUIRE(p::launch_dense<BF16>(da.d,dsa.d+1,t.view,out.d,1,nullptr) == cudaErrorInvalidValue);
    }
    for (int i = 0; i < rows; ++i) {
        // Keep the true 18-byte W2 stride to exercise halfword-aligned odd rows.
        const auto* row_scales = dsa.d + i*(k/32)*groups;
        GPU(p::launch_dense<BF16>(da.d+i*k*groups,row_scales,t.view,out.d,
                                  1,nullptr,dm.d,split,groups));
        auto row = download(out.d,n*elem);
        solo.insert(solo.end(),row.begin(),row.end());
    }
    for (int m : batches) {
        auto ref = [&] { reference(m); };
        auto base = [&] { GPU(z::launch_linear_z2b_mxfp8_decode(da.d,dsa.d,t.view,current.d,m,cfg)); };
        auto run = [&] { GPU(p::launch_dense<BF16>(da.d,dsa.d,t.view,out.d,m,nullptr,dm.d,split,groups)); };
        GPU(cudaMemset(out.d,0xff,m*n*elem));
        ref(); base(); run();
        auto y = canonical(out.d,m,split != 0);
        exact(name,canonical(raw.d,m,split != 0),y);
        exact("existing Z2B",canonical(current.d,m,false),y);
        exact("Z2B BINV",{solo.begin(),solo.begin()+m*n*elem},y);
        timer.compare(name,m,ref,run);
        timer.compare("  vs existing Z2B",m,base,run);
    }
    if (n == 1152 && k == H) {
        constexpr int width = 576;
        Buffer<uint32_t> ctr0(width/32), ctr1(width/32);
        const std::vector<uint8_t> zero(width/32*sizeof(uint32_t),0);
        GPU(cudaMemset(ctr0.d,0,zero.size()));
        GPU(cudaMemset(ctr1.d,0,zero.size()));
        Buffer<uint8_t> y0(rows*width), y1(rows*width), s0(rows*width/32), s1(rows*width/32);
        p::SharedOutput ep{ctr1.d,y1.d,s1.d};
        auto fused = [&](int m, int i) {
            GPU(p::launch_dense<false,true>(da.d+i*k,dsa.d+i*k/32,t.view,out.d,m,nullptr,
                                            dm.d,width,1,ep));
        };
        std::vector<uint8_t> single_y, single_s;
        for (int i = 0; i < rows; ++i) {
            fused(1,i);
            const auto ry = download(y1.d,width), rs = download(s1.d,width/32);
            single_y.insert(single_y.end(),ry.begin(),ry.end());
            single_s.insert(single_s.end(),rs.begin(),rs.end());
        }
        for (int m : batches) {
            auto ref = [&] {
                ds41::decode_fused::launch_shared_w1w3_swiglu_quant_p12(da.d,dsa.d,
                    dw.d,ds.d,dw.d+width*k,ds.d+width*k/1024,reinterpret_cast<float*>(raw.d),
                    ctr0.d,y0.d,s0.d,m,width,k,nullptr,0);
            };
            auto run = [&] { fused(m,0); };
            ref(); run();
            const auto y = download(y1.d,m*width), sc = download(s1.d,m*width/32);
            exact("gate/up",download(raw.d,m*n*4),download(out.d,m*n*4));
            exact("SwiGLU E4M3",download(y0.d,m*width),y);
            exact("SwiGLU scales",download(s0.d,m*width/32),sc);
            exact("SwiGLU BINV",{single_y.begin(),single_y.begin()+m*width},y);
            exact("scale BINV",{single_s.begin(),single_s.begin()+m*width/32},sc);
            timer.compare("fused W1+W3 SwiGLU",m,ref,run);
            exact("counter reset",zero,download(ctr1.d,zero.size()));
        }
    }
    z::free_z2b_tensor(t);
}

using Packet = gt::RankTop12LseCand;
using Choice = gt::DsparkTop8Out;
constexpr int depth = 5, blocks = 48, dim = 256, slots = 16;

std::vector<Packet> peers(int batch, bool hybrid) {
    std::vector<Packet> ranks(4*batch);
    for (int r = 0; r < 4; ++r) {
        for (int i = 0; i < batch; ++i) {
            Packet& t = ranks[r*batch+i];
            t.res_lse = -1.f+i/8.f;
            t.res_max = -2.f;
            t.res_sum = 1.f;
            for (int k = 0; k < (hybrid ? 12 : gt::asym_rank_k_local(r,4)); ++k) {
                t.id[k] = r*V+11*k+i;
                t.v[k] = 4.f - (k/2+r)*.25f + i*.0625f;
            }
        }
    }
    return ranks;
}

struct RollInputs {
    Buffer<bf> embedding{size_t(4)*V*dim}, markov{V*dim};
    Buffer<float> logits{depth*V}, ctx{slots*depth*b2::C};
    Buffer<uint16_t> weights{b2::Count};
    Buffer<uint64_t> seeds{std::vector<uint64_t>(slots,2741)}, pos{std::vector<uint64_t>(slots,165)};
    Buffer<int32_t> first{std::vector<int32_t>(1,23)};
    RollInputs() {
        std::mt19937 rng(401);
        std::vector<bf> a(4*V*dim);
        for (auto& x : a) x = __float2bfloat16((int(rng()%31)-15)/64.f);
        GPU(cudaMemcpy(embedding.d,a.data(),a.size()*sizeof(bf),cudaMemcpyHostToDevice));
        GPU(cudaMemcpy(markov.d,a.data()+V*dim,V*dim*sizeof(bf),cudaMemcpyHostToDevice));
        std::vector<float> f(depth*V);
        for (auto& x : f) x = (int(rng()%1025)-512)/128.f;
        GPU(cudaMemcpy(logits.d,f.data(),f.size()*sizeof(float),cudaMemcpyHostToDevice));
        GPU(cudaMemcpy(ctx.d,f.data(),slots*depth*b2::C*sizeof(float),cudaMemcpyHostToDevice));
        GPU(cudaMemcpy(weights.d,a.data(),b2::Count*sizeof(uint16_t),cudaMemcpyHostToDevice));
    }
};

// P42B. Use the same body logits and two different previous tokens.
// Compare both coupled steps with separate one-history INT8 scans.
void paired_rollout_parity(RollInputs& in) {
    std::mt19937 rng(42);
    std::vector<int8_t> weights(V*dim);
    for (auto& x : weights) x = int(rng()%255)-127;
    Buffer<int8_t> head_i8(weights);
    Buffer<float> scales(std::vector<float>(V, .001f)), temp(std::vector<float>(2, 1.f));
    Buffer<int32_t> prev(std::vector<int32_t>{23,45,23,45});
    Buffer<Packet> part(2*blocks), rank(2);
    Buffer<Choice> paired(depth+2), serial(depth+2);
    auto step = [&](int j, int count, int32_t* history, Choice* picks, int offset) {
        roll::launch_dspark_markov_asym_p17f_part(
            in.logits.d,history,in.embedding.d,4*V,in.markov.d,V,temp.d,part.d,
            count,depth,j,V,0,dim,blocks,12,nullptr,nullptr,1.f,1.f,count == 2 ? 0 : -1,
            -1,nullptr,nullptr,nullptr,nullptr,head_i8.d,scales.d);
        roll::launch_dspark_asym_lse_final_pack_p17f(part.d,rank.d,count,blocks,0,12,nullptr);
        roll::dspark_reduce_asym_top16_lse_pack_p17f_kernel<><<<count,32>>>(
            rank.d,1,in.seeds.d,in.pos.d,temp.d,nullptr,nullptr,gt::Top8SwitchConfig{},j,
            picks,history,count,offset,nullptr,nullptr,nullptr,0,nullptr,count == 2 ? depth+j-1 : -1);
        GPU(cudaPeekAtLastError());
    };
    for (int j = 1; j <= 2; ++j) {
        step(j,2,prev.d,paired.d,j);
        step(j,1,prev.d+2,serial.d,j);
        step(j,1,prev.d+3,serial.d,depth+j-1);
        for (int row : {j,depth+j-1})
            exact("paired Markov proposal",download(paired.d+row,sizeof(Choice)),
                  download(serial.d+row,sizeof(Choice)));
        exact("paired Markov feedback",download(prev.d,2*sizeof(int32_t)),download(prev.d+2,2*sizeof(int32_t)));
    }
}

struct Trace {
    Buffer<Packet> part{depth*blocks};
    Buffer<Packet> ranks;
    Buffer<Choice> picks{depth};
    Buffer<int32_t> next{depth};
    explicit Trace(bool hybrid) : ranks(4*depth) {
        const auto peer = peers(1,hybrid);
        for (int j = 0; j < depth; ++j)
            GPU(cudaMemcpy(ranks.d+j*4,peer.data(),4*sizeof(Packet),cudaMemcpyHostToDevice));
    }
};

void exact_trace(const Trace& a, const Trace& b) {
    auto compare = [](const char* label, auto* x, auto* y, size_t count) {
        exact(label,download(x,count*sizeof(*x)),download(y,count*sizeof(*y)));
    };
    compare("partial",a.part.d,b.part.d,depth*blocks);
    compare("rank packets",a.ranks.d,b.ranks.d,4*depth);
    compare("picks",a.picks.d,b.picks.d,depth);
    compare("feedback",a.next.d,b.next.d,depth);
}

template<bool Fast, bool B2, bool Hybrid>
void chain(RollInputs& in, Trace& t, const float* temp, const float* logits, cudaStream_t stream = nullptr) {
    gt::Top8SwitchConfig cfg{};
    cfg.bayes_top16 = true;
    cfg.hybrid_toprace = Hybrid;
    constexpr int clean = Hybrid ? 8 : 12, race = Hybrid ? 4 : 0;
    for (int j = 0; j < depth; ++j) {
        auto* prev = j ? t.next.d+j-1 : in.first.d;
        auto* part = t.part.d+j*blocks;
        auto* ranks = t.ranks.d+j*4;
        if constexpr (Fast) {
            static_assert(roll::kP37dRollout);
            roll::launch_dspark_markov_asym_p17f_part(
                logits,prev,in.embedding.d,4*V,in.markov.d,V,temp,part,1,depth,j,V,0,dim,blocks,12,
                stream,nullptr,1.f,1.f,-1,-1,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,
                in.seeds.d,in.pos.d,race);
            roll::launch_dspark_asym_lse_final_pack_p17f(
                part,ranks,1,blocks,0,12,stream,in.seeds.d,in.pos.d,temp,j,race);
        } else {
            roll::dspark_markov_asym_p17f_part_kernel<1,32,32,256,12,false,clean,race,false>
                <<<blocks,1024,0,stream>>>(logits,prev,in.embedding.d,4*V,in.markov.d,V,temp,part,
                    nullptr,1,depth,j,V,0,dim,blocks,1.f,1.f,-1,-1,nullptr,nullptr,nullptr,nullptr,
                    nullptr,nullptr,nullptr,in.seeds.d,in.pos.d);
            roll::dspark_asym_lse_final_pack_p17f_kernel<12,clean,race,false><<<1,256,0,stream>>>(
                part,ranks,1,blocks,0,in.seeds.d,in.pos.d,temp,j);
        }
        roll::dspark_reduce_asym_top16_lse_pack_p17f_kernel<B2,Fast><<<1,32,0,stream>>>(
            ranks,4,in.seeds.d,in.pos.d,temp,nullptr,nullptr,cfg,j,t.picks.d,t.next.d+j,
            1,j,nullptr,in.weights.d,in.ctx.d,depth);
    }
}

// One real local shard and three fixed peers. No host handoff between the
// projection, Markov update, rank merge and feedback into the next step.
void packed_rollout(const bf* x, const int8_t* w, const float* scale, p::HeadView packed) {
    RollInputs in;
    Buffer<float> raw(depth*V), out(depth*V);
    cudaStream_t stream;
    GPU(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    auto check = [&](auto hybrid, auto b2_enabled, float temperature) {
        constexpr bool Hybrid = decltype(hybrid)::value, B2 = decltype(b2_enabled)::value;
        Buffer<float> temp(std::vector<float>{temperature});
        Trace a(Hybrid), b(Hybrid);
        // The reference projects each request row alone, the candidate batches all five.
        for (int j = 0; j < depth; ++j)
            REQUIRE(head::launch_dspark_int8_head(x+j*H,w,scale,raw.d+j*V,1,V,H,nullptr));
        chain<false,B2,Hybrid>(in,a,temp.d,raw.d);
        GPU(cudaDeviceSynchronize());
        GPU(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
        REQUIRE(head::launch_head_5120<7>(x,nullptr,scale,out.d,depth,V,stream,packed));
        chain<true,B2,Hybrid>(in,b,temp.d,out.d,stream);
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        GPU(cudaStreamEndCapture(stream,&graph));
        GPU(cudaGraphInstantiate(&exec,graph,0));
        for (int rep = 0; rep < 2; ++rep) {
            GPU(cudaMemsetAsync(out.d,0xff,depth*V*sizeof(float),stream));
            GPU(cudaMemsetAsync(b.next.d,0xff,depth*sizeof(int32_t),stream));
            GPU(cudaGraphLaunch(exec,stream));
            GPU(cudaStreamSynchronize(stream));
            exact("logits into rollout",download(raw.d,depth*V*sizeof(float)),download(out.d,depth*V*sizeof(float)));
            exact_trace(a,b);
        }
        GPU(cudaGraphExecDestroy(exec));
        GPU(cudaGraphDestroy(graph));
    };
    check(std::false_type{},std::false_type{},0.f);
    check(std::false_type{},std::false_type{},1.f);
    check(std::false_type{},std::true_type{},1.f);
    check(std::true_type{},std::false_type{},0.7f);
    GPU(cudaStreamDestroy(stream));
    std::puts("Packed7 + five-step warp rollout byte parity passed (CUDA graph replay)");
}

template<bool B2, bool Hybrid>
void bench_chain(Timer& timer, RollInputs& in, const char* label, float temperature) {
    Buffer<float> temp(std::vector<float>(1,temperature));
    Trace a(Hybrid), b(Hybrid);
    auto baseline = [&] { chain<false,B2,Hybrid>(in,a,temp.d,in.logits.d); };
    auto candidate = [&] { chain<true,B2,Hybrid>(in,b,temp.d,in.logits.d); };
    baseline();
    for (int rep = 0; rep < 2; ++rep) {
        candidate();
        exact_trace(a,b);
    }
    timer.compare(label,1,baseline,candidate,false);
}

// Independent of Markov batch tiling, move the same request between a solo
// warp and a mixed batch. Include duplicate fallback and invalid candidates.
template<bool B2>
void reducer_parity(Timer& timer, RollInputs& in) {
    gt::Top8SwitchConfig cfg{};
    cfg.bayes_top16 = true;
    for (int batch : {1,4,6,8,16}) {
        Buffer<Packet> data(peers(batch,false));
        Buffer<float> temps(std::vector<float>(batch,1.f));
        Buffer<Choice> baseline(batch), candidate(batch);
        auto ref = [&] {
            roll::dspark_reduce_asym_top16_lse_pack_p17f_kernel<B2,false><<<batch,32>>>(
                data.d,4,in.seeds.d,in.pos.d,temps.d,nullptr,nullptr,cfg,2,baseline.d,nullptr,batch,
                0,nullptr,in.weights.d,in.ctx.d,depth);
        };
        auto run = [&] {
            roll::dspark_reduce_asym_top16_lse_pack_p17f_kernel<B2,true><<<batch,32>>>(
                data.d,4,in.seeds.d,in.pos.d,temps.d,nullptr,nullptr,cfg,2,candidate.d,nullptr,batch,
                0,nullptr,in.weights.d,in.ctx.d,depth);
        };
        ref(); run();
        exact("scorer",download(baseline.d,batch*sizeof(Choice)),download(candidate.d,batch*sizeof(Choice)));
        timer.compare(B2 ? "B2 reducer" : "Bayes reducer",batch,ref,run,false);
    }
    const int m = slots;
    auto h = peers(m,false);
    h[m+1].id[0] = h[1].id[0];
    h[2].id[1] = -1;
    h[3].v[0] = -0.f; h[3].v[1] = 0.f;
    h[4].v[0] = INFINITY;
    h[5].v[0] = NAN;
    std::vector<float> temps(m,1.f);
    temps[3] = 0.f;
    temps[6] = 0.7f;
    Buffer<float> t(temps);
    Buffer<Packet> input(h);
    Buffer<Choice> ref(m), out(m), solo(1);
    roll::dspark_reduce_asym_top16_lse_pack_p17f_kernel<B2,false><<<m,32>>>(
        input.d,4,in.seeds.d,in.pos.d,t.d,nullptr,nullptr,cfg,2,ref.d,nullptr,m,0,nullptr,
        in.weights.d,in.ctx.d,depth);
    roll::dspark_reduce_asym_top16_lse_pack_p17f_kernel<B2,true><<<m,32>>>(
        input.d,4,in.seeds.d,in.pos.d,t.d,nullptr,nullptr,cfg,2,out.d,nullptr,m,0,nullptr,
        in.weights.d,in.ctx.d,depth);
    exact("batched reducer",download(ref.d,m*sizeof(Choice)),download(out.d,m*sizeof(Choice)));
    for (int i = 0; i < m; ++i) {
        Buffer<Packet> one(std::vector<Packet>{h[i],h[m+i],h[2*m+i],h[3*m+i]});
        roll::dspark_reduce_asym_top16_lse_pack_p17f_kernel<B2,true><<<1,32>>>(
            one.d,4,in.seeds.d+i,in.pos.d+i,t.d+i,nullptr,nullptr,cfg,2,solo.d,nullptr,1,0,nullptr,
            in.weights.d,in.ctx.d+i*depth*b2::C,depth);
        exact("reducer BINV",download(out.d+i,sizeof(Choice)),download(solo.d,sizeof(Choice)));
    }
}
} // namespace

int main() {
    cudaDeviceProp device{};
    GPU(cudaGetDeviceProperties(&device,0));
    std::printf("%s sm_%d%d %d SMs, L2=%d bytes. Median of 31 alternating pairs.\n",
                device.name,device.major,device.minor,device.multiProcessorCount,device.l2CacheSize);
    REQUIRE(device.major == 12 && device.minor == 1);
    test_resident_head();
    Timer timer;
    bench_head(timer);
    bench_dense<true>(timer,"shard QKV",448,5120,1,320);
    bench_dense<true>(timer,"full QKV",1792,5120,1,1280);
    bench_dense<false>(timer,"shared W1",576,5120);
    bench_dense<false>(timer,"shared W1+W3",1152,5120);
    bench_dense<true>(timer,"WQ_B",8192,1280);
    bench_dense<true>(timer,"WO_A",2048,4096,2);
    bench_dense<false>(timer,"WO_B",5120,2048);
    bench_dense<false>(timer,"shared W2",5120,576);
    RollInputs in;
    paired_rollout_parity(in);
    reducer_parity<false>(timer,in);
    reducer_parity<true>(timer,in);
    bench_chain<false,false>(timer,in,"5-step greedy",0.f);
    bench_chain<false,false>(timer,in,"5-step Bayes",1.f);
    bench_chain<true,false>(timer,in,"5-step B2",1.f);
    bench_chain<false,true>(timer,in,"5-step hybrid",0.7f);
    GPU(cudaDeviceSynchronize());
    std::puts("Pass 37D byte parity, repeatability and batch checks passed");
}
