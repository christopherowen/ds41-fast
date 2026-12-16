#include "ds41_dspark_packed_head.hpp"
#include "ds41_z2b_mxfp8.cuh"
#include <cassert>
#include <cstdio>
#include <cmath>
#include <fstream>
#include <random>

namespace p = ds41::p37d;
namespace z = ds41::z2b;

static void test_dispatch() {
#ifndef DS41_P37D_ROLLOUT
    static_assert(p::kWarpRollout);
#endif
    constexpr auto flag = "DS41_DSPARK_HEAD_PACKED7";
    unsetenv(flag);
    assert(p::env_dspark_head_packed7());
    setenv(flag,"0",1);
    assert(!p::env_dspark_head_packed7());
    setenv(flag,"1",1);
    assert(p::env_dspark_head_packed7());
    unsetenv(flag);
    for (int m = 0; m <= 9; ++m)
        assert(p::can_launch_packed7(m,32320,5120,false,false) == (m >= 1 && m <= 8));
    assert(!p::can_launch_packed7(5,32320,5120,true,false));
    assert(!p::can_launch_packed7(5,32320,5120,false,true));
    assert(!p::can_launch_packed7(5,32320,4096,false,false));

    alignas(4) uint8_t scales[8*18]{};
    for (unsigned i = 0; i < 8; ++i) {
        const auto* row = scales+i*18;
        assert(p::aligned_activation_scales(row,576));
        assert(!p::aligned_activation_scales(row+1,576));
        assert(p::aligned_activation_scales(row,5120) == (i%2 == 0));
    }
}

static void test_scores() {
    auto key = [](float score, int id) {
        uint32_t bits;
        std::memcpy(&bits,&score,sizeof(bits));
        return p::score_key(bits,id);
    };
    assert(key(-0.f,1) == key(0.f,0));
    assert(key(-INFINITY,0) > key(INFINITY,-1));
    std::mt19937 rng(37);
    for (int i = 0; i < 10000; ++i) {
        int32_t best = -1, winner = -1, max_key = INT32_MIN;
        float value = 0;
        for (int j = 0; j < 32; ++j) {
            const int id = rng()%4 ? 31-j : -1;
            const uint32_t bits = rng();
            float v;
            std::memcpy(&v,&bits,sizeof(v));
            if (i%2 || std::isnan(v)) v = float(int(rng()%5)-2);
            if (id >= 0 && (best < 0 || v > value || (v == value && id < best))) {
                value = v;
                best = id;
            }
            const auto score = key(v,id);
            if (score > max_key || (score == max_key && id < winner)) {
                max_key = score;
                winner = id;
            }
        }
        assert(winner == best);
    }
}

static size_t check_head(const std::vector<int8_t>& raw, int k, int bits) {
    p::PackedHead h;
    assert(p::pack_head(raw.data(), int(raw.size()/k), k, bits, h));
    assert(p::valid_head(h));
    const auto v = h.view();
    for (unsigned t = 0; t < h.tiles.size(); ++t) {
        for (unsigned lane = 0; lane < 32; ++lane) {
            const auto words = bits == 6 ? p::decode_lane<6>(v,t,lane) : p::decode_lane<7>(v,t,lane);
            static_assert(sizeof(words) == 16);
            assert(!std::memcmp(&words, raw.data()+512*t+16*lane, 16));
        }
    }
    const size_t size = h.bytes();
    ++h.tiles.back().offset;
    assert(!p::valid_head(h));
    --h.tiles.back().offset;
    h.patches.push_back(1);
    assert(!p::valid_head(h));
    h.low.pop_back();
    assert(!p::valid_head(h));
    return size;
}

static void test_head() {
    p::PackedHead h;
    int8_t x = 0;
    assert(!p::pack_head(nullptr, 1, 512, 6, h));
    assert(!p::pack_head(&x, 1, 64, 6, h));
    assert(!p::pack_head(&x, 1, 512, 5, h));
    assert(!p::head_shape(0,512,7) && !p::head_shape(INT32_MAX,512,7));
    for (int bits : {6,7}) {
        std::vector<int8_t> v(256*512);
        assert(check_head(v,512,bits) == size_t(256)*(8+64*bits));
        // Every possible value in every byte position and every exception lane.
        for (size_t i = 0; i < v.size(); ++i) v[i] = int8_t(i/512 + i);
        check_head(v,512,bits);
        std::fill(v.begin(),v.end(),-128);
        assert(check_head(v,512,bits) == v.size()+8*256);
        for (size_t i = 0; i < v.size(); ++i)
            v[i] = (i%512)/16 == (i/512)%32 ? -128 : 0;
        assert(check_head(v,512,bits) == size_t(256)*(8+64*bits+2*(8-bits)));
        std::mt19937 rng(37);
        v.resize(97*5120);
        for (auto& b : v) b = int8_t(rng()%5 ? int(rng()%59)-29 : int(rng()%256)-128);
        check_head(v,5120,bits);
    }
}

// Independently replay the eight warp starts from the indexed escape stream.
// Check the actual MMA fragment byte mapping, including non-word-aligned starts.
static void test_dense(int n, bool constant) {
    constexpr unsigned k = 5120;
    std::vector<uint8_t> w(n*k), s(n*k/1024);
    std::mt19937 rng(n);
    for (auto& v : w) v = constant ? 0 : uint8_t(rng()%8 ? (rng()&135) | ((5+rng()%3)<<3) : rng());
    for (auto& v : s) v = uint8_t(100+rng()%32);
    z::Z2bEncodeOptions opt;
    opt.verify_host_roundtrip = true;
    opt.threads = 4;
    z::Z2bBlob blob;
    assert(z::encode_mxfp8(w.data(),s.data(),n,k,z::ScaleMode::Block32x32Raw8,opt,blob));
    std::vector<uint16_t> mid;
    assert(p::make_midpoints(blob,mid) && mid.size() == size_t(n/2));
    const auto v = z::make_view(blob.bytes.data(),blob.hdr);
    assert(!std::memcmp(v.scale,s.data(),s.size()));
    bool unaligned = false;
    for (unsigned r = 0; r < v.N/8; ++r) {
        for (unsigned warp = 0; warp < 8; ++warp) {
            const unsigned g = r*4+warp/2;
            unsigned pos = (warp%2) ? mid[g] : 0;
            unaligned |= (pos%32 != 0);
            auto read = [&](unsigned q) {
                const unsigned idx = v.boff[g]+q;
                return idx < v.boff[g+1] ? v.esc[idx] : 0u;
            };
            for (unsigned panel = warp*10; panel < warp*10+10; ++panel) {
                for (unsigned lane = 0; lane < 32; ++lane) {
                    unsigned a,b,c;
                    z::detail::read_panel_lane(v.panels,80,v.panel_layout,r,panel,lane,a,b,c);
                    const unsigned q = pos/32;
                    const auto f = z::lane_decode_prism(a,b,c,z::funnel_r(read(q),read(q+1),pos),
                        z::funnel_r(read(q+1),read(q+2),pos),v.t0);
                    const uint32_t words[] = {f.x,f.y,f.z,f.w};
                    for (int j = 0; j < 4; ++j) {
                        const unsigned index = (8*r+lane/4)*k + 64*panel + 16*j + 4*(lane%4);
                        assert(!std::memcmp(&words[j],w.data()+index,4));
                    }
                    pos += 4*z::esc_count(c);
                }
            }
            if (warp%2) assert((pos+31)/32 == v.boff[g+1]-v.boff[g]);
            else assert(pos == mid[g]);
        }
    }
    assert(unaligned != constant);
    ++blob.hdr.K;
    assert(!p::make_midpoints(blob,mid) && mid.empty());
    blob.bytes.resize(32);
    assert(!p::make_midpoints(blob,mid));
}

int main(int argc, char** argv) {
    test_dispatch();
    test_scores();
    test_head();
    test_dense(32,true);
    for (int n : {448,576,1152,1792}) test_dense(n,false);
    if (argc == 2) {
        std::ifstream f(argv[1], std::ios::binary);
        std::vector<int8_t> w(32320*5120);
        if (!f.read(reinterpret_cast<char*>(w.data()),w.size()) || f.peek() != EOF) {
            std::fprintf(stderr,"Expected exactly %zu raw row-major INT8 bytes\n",w.size());
            return 1;
        }
        std::printf("INT8 raw=%zu zeros=%zu in_s6=%zu in_s7=%zu packed6=%zu packed7=%zu bytes\n",
            w.size(),size_t(std::count(w.begin(),w.end(),0)),
            size_t(std::count_if(w.begin(),w.end(),[](int v){ return v>=-32 && v<32; })),
            size_t(std::count_if(w.begin(),w.end(),[](int v){ return v>=-64 && v<64; })),
            check_head(w,5120,6),check_head(w,5120,7));
    }
    std::puts("Pass 37D INT8 + indexed Z2B fragments: byte-exact");
}
