#include "ds41_pack.h"
#include "ds41_cpu_ref.hpp"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace ds41::pack {

// Minimal self-contained SHA-256 for zero-dependency offline pack verification
struct Sha256 {
    uint32_t state[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    uint64_t bitlen = 0;
    uint8_t  buf[64]{};
    size_t   buflen = 0;

    static inline uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32 - n)); }

    void transform(const uint8_t block[64]) {
        static constexpr uint32_t K[64] = {
            0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
            0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
            0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
            0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
            0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
            0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
            0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
            0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (uint32_t(block[4*i]) << 24) | (uint32_t(block[4*i+1]) << 16) |
                   (uint32_t(block[4*i+2]) << 8) | uint32_t(block[4*i+3]);
        }
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr(w[i-15], 7) ^ rotr(w[i-15], 18) ^ (w[i-15] >> 3);
            uint32_t s1 = rotr(w[i-2], 17) ^ rotr(w[i-2], 19) ^ (w[i-2] >> 10);
            w[i] = w[i-16] + s0 + w[i-7] + s1;
        }
        uint32_t a=state[0], b=state[1], c=state[2], d=state[3], e=state[4], f=state[5], g=state[6], h=state[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t t1 = h + S1 + ch + K[i] + w[i];
            uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t t2 = S0 + maj;
            h=g; g=f; f=e; e=d+t1; d=c; c=b; b=a; a=t1+t2;
        }
        state[0]+=a; state[1]+=b; state[2]+=c; state[3]+=d;
        state[4]+=e; state[5]+=f; state[6]+=g; state[7]+=h;
    }

    void update(const uint8_t* data, size_t len) {
        for (size_t i = 0; i < len; ++i) {
            buf[buflen++] = data[i];
            if (buflen == 64) { transform(buf); bitlen += 512; buflen = 0; }
        }
    }

    void finish(uint8_t out[32]) {
        bitlen += buflen * 8;
        buf[buflen++] = 0x80u;
        if (buflen > 56) {
            while (buflen < 64) buf[buflen++] = 0;
            transform(buf);
            buflen = 0;
        }
        while (buflen < 56) buf[buflen++] = 0;
        for (int i = 7; i >= 0; --i) buf[buflen++] = static_cast<uint8_t>((bitlen >> (i * 8)) & 0xFFu);
        transform(buf);
        for (int i = 0; i < 8; ++i) {
            out[4*i]   = static_cast<uint8_t>((state[i] >> 24) & 0xFFu);
            out[4*i+1] = static_cast<uint8_t>((state[i] >> 16) & 0xFFu);
            out[4*i+2] = static_cast<uint8_t>((state[i] >> 8) & 0xFFu);
            out[4*i+3] = static_cast<uint8_t>(state[i] & 0xFFu);
        }
    }
};

// Verify a rank{r}.ds41 pack file: alignment, magic, 1-bit scale decode, and per-tensor SHA-256!
bool verify_pack_file_exact(const std::string& path, size_t* out_tensors_verified) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;

    PackHeader hdr{};
    f.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    if (!f || std::memcmp(hdr.magic, kPackMagic, 8) != 0) return false;
    if (hdr.version != kPackVersion) return false;
    if ((hdr.data_offset % kPackAlign) != 0 || (hdr.total_file_bytes % kPackAlign) != 0) return false;

    std::vector<TensorEntry> entries(hdr.num_tensors);
    f.seekg(static_cast<std::streamoff>(hdr.table_offset));
    f.read(reinterpret_cast<char*>(entries.data()), static_cast<std::streamsize>(hdr.num_tensors * sizeof(TensorEntry)));
    if (!f) return false;

    for (const auto& e : entries) {
        std::vector<uint8_t> stored(e.data_nbytes);
        f.seekg(static_cast<std::streamoff>(e.data_offset));
        f.read(reinterpret_cast<char*>(stored.data()), static_cast<std::streamsize>(e.data_nbytes));
        if (!f) return false;

        std::vector<uint8_t> logical;
        if (e.dtype == DTYPE_SCALE_HYB) {
            if (e.ndim != 2) return false;
            logical = ds41::ref::decode_ue8m0_scales_hybrid(
                stored.data(), stored.size(), static_cast<int>(e.shape[0]), static_cast<int>(e.shape[1]));
        } else {
            logical = std::move(stored);
        }
        if (logical.size() != e.logical_nbytes) return false;

        uint8_t digest[32];
        Sha256 h;
        h.update(logical.data(), logical.size());
        h.finish(digest);
        if (std::memcmp(digest, e.sha256, 32) != 0) return false;
    }

    if (out_tensors_verified) *out_tensors_verified = entries.size();
    return true;
}

} // namespace ds41::pack
