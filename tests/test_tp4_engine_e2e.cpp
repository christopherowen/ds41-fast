// ============================================================================
// tests/test_tp4_engine_e2e.cpp — End-to-End Live GB10 Verification of
//   `build/libds41_fast.so` Production TP4 Runtime + Dual-Rail 200G RoCE Mesh
//   + Rank-0 TCP Lockstep Control + RawUringEngramReader (4 KiB 15-row/page)
//
// Modes:
//   1. Single-rank pack + Engram NVMe E2E (default):
//      ./test_tp4_engine_e2e --mode single --lib ./build/libds41_fast.so --work-dir /tmp/ds41_e2e
//
//   2. Multi-rank (2-rank or 4-rank) live RoCE + TCP lockstep E2E:
//      Rank 0 (spark-01 / 198.51.100.11):
//        ./test_tp4_engine_e2e --mode mesh --lib ./build/libds41_fast.so
//          --rank 0 --world-size 2 --peers 198.51.100.11:29610,198.51.100.12:29610
//          --verbs rocep1s0f0:3,roceP2p1s0f0:3 --work-dir /tmp/ds41_e2e_r0
//      Rank 1 (spark-02 / 198.51.100.12):
//        ./test_tp4_engine_e2e --mode mesh --lib ./build/libds41_fast.so
//          --rank 1 --world-size 2 --peers 198.51.100.11:29610,198.51.100.12:29610
//          --verbs rocep1s0f0:3,roceP2p1s0f0:3 --work-dir /tmp/ds41_e2e_r1
// ============================================================================

#include "ds41_config.h"
#include "ds41_fast.h"
#include "ds41_pack.h"

#include <dlfcn.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {

#define REQ_CHECK(cond, msg)                                                                  \
    do {                                                                                      \
        if (!(cond)) {                                                                        \
            std::fprintf(stderr, "[FAIL] %s:%d: %s (%s)\n", __FILE__, __LINE__, (msg), #cond); \
            std::exit(1);                                                                     \
        }                                                                                     \
    } while (0)

struct Sha256 {
    uint32_t state[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    uint64_t bitlen = 0;
    uint8_t buf[64]{};
    size_t buflen = 0;

    static inline uint32_t rotr(uint32_t x, uint32_t n) noexcept {
        return (x >> n) | (x << (32u - n));
    }

    void transform(const uint8_t block[64]) noexcept {
        static constexpr uint32_t K[64] = {
            0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
            0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
            0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
            0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
            0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
            0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
            0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
            0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u,
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(block[4 * i]) << 24) |
                   (static_cast<uint32_t>(block[4 * i + 1]) << 16) |
                   (static_cast<uint32_t>(block[4 * i + 2]) << 8) |
                   static_cast<uint32_t>(block[4 * i + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
        uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = h + S1 + ch + K[i] + w[i];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            h = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
        }
        state[0] += a; state[1] += b; state[2] += c; state[3] += d;
        state[4] += e; state[5] += f; state[6] += g; state[7] += h;
    }

    void update(const uint8_t* data, size_t len) noexcept {
        size_t i = 0;
        if (buflen > 0) {
            while (i < len && buflen < 64) buf[buflen++] = data[i++];
            if (buflen == 64) { transform(buf); bitlen += 512; buflen = 0; }
        }
        while (i + 64 <= len) { transform(data + i); bitlen += 512; i += 64; }
        while (i < len) buf[buflen++] = data[i++];
    }

    void finish(uint8_t out[32]) noexcept {
        bitlen += static_cast<uint64_t>(buflen) * 8ULL;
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
            out[4 * i + 0] = static_cast<uint8_t>((state[i] >> 24) & 0xFFu);
            out[4 * i + 1] = static_cast<uint8_t>((state[i] >> 16) & 0xFFu);
            out[4 * i + 2] = static_cast<uint8_t>((state[i] >> 8) & 0xFFu);
            out[4 * i + 3] = static_cast<uint8_t>(state[i] & 0xFFu);
        }
    }
};

uint16_t f32_to_bf16(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16) & 1u;
    return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16);
}

uint64_t align_up(uint64_t v, uint64_t a) noexcept {
    return (v + a - 1u) / a * a;
}

struct PackTensorSpec {
    std::string name;
    uint32_t dtype;
    uint32_t section;
    std::vector<uint64_t> shape;
    std::vector<uint8_t> data;
};

// Builds a real, SHA-256 verified 2-layer (L0 + L1 with Engram projections!) .ds41 pack
// + matching 4 KiB 15-row-per-page `engram_L1_rank{r}.bin` file for live GPU + RoCE + io_uring E2E!
void build_synthetic_2layer_pack_and_engram(
    const std::string& work_dir,
    uint32_t rank,
    uint32_t world_size,
    std::string& out_pack_path
) {
    ::mkdir(work_dir.c_str(), 0755);
    out_pack_path = work_dir + "/rank" + std::to_string(rank) + ".ds41";

    const int H = ds41::kHiddenSize;            // 5120
    const int V_embed = 512;                    // compact valid vocab for fast test
    const int V_head_local = 256 / static_cast<int>(world_size); // row-sharded LM head
    const int H_local = ds41::kNumHeads / static_cast<int>(world_size);
    const int o_groups_local = ds41::kOGroups / static_cast<int>(world_size);
    const int I_rank = 64;                      // valid multiple of 32 for MXFP4 MoE!
    const int I_shared = 64;                    // valid multiple of 32 for FP8 shared expert!

    std::vector<PackTensorSpec> specs;
    auto add_bf16 = [&](const std::string& name, uint32_t sec, std::vector<uint64_t> sh, float fill_val, bool vary_rows = false) {
        size_t n = 1;
        for (uint64_t d : sh) n *= static_cast<size_t>(d);
        std::vector<uint8_t> buf(n * 2);
        auto* p = reinterpret_cast<uint16_t*>(buf.data());
        if (!vary_rows) {
            uint16_t bv = f32_to_bf16(fill_val);
            for (size_t i = 0; i < n; ++i) p[i] = bv;
        } else {
            const size_t cols = (sh.size() >= 2) ? static_cast<size_t>(sh[1]) : 1u;
            const size_t rows = n / cols;
            for (size_t r = 0; r < rows; ++r) {
                float v = fill_val * (0.25f + 0.01f * static_cast<float>((r + rank * 7u) % 31u));
                uint16_t bv = f32_to_bf16(v);
                for (size_t c = 0; c < cols; ++c) p[r * cols + c] = bv;
            }
        }
        specs.push_back({name, ds41::pack::DTYPE_BF16, sec, std::move(sh), std::move(buf)});
    };
    auto add_f32 = [&](const std::string& name, uint32_t sec, std::vector<uint64_t> sh, float fill_val) {
        size_t n = 1;
        for (uint64_t d : sh) n *= static_cast<size_t>(d);
        std::vector<uint8_t> buf(n * 4);
        auto* p = reinterpret_cast<float*>(buf.data());
        for (size_t i = 0; i < n; ++i) p[i] = fill_val;
        specs.push_back({name, ds41::pack::DTYPE_F32, sec, std::move(sh), std::move(buf)});
    };
    auto add_fp8 = [&](const std::string& name_base, uint32_t sec, int rows, int cols, uint8_t wbyte, uint8_t sbyte) {
        std::vector<uint8_t> w(static_cast<size_t>(rows) * cols, wbyte);
        std::vector<uint8_t> s(static_cast<size_t>(rows / 32) * (cols / 32), sbyte);
        specs.push_back({name_base + ".weight", ds41::pack::DTYPE_F8_E4M3, sec,
                         {static_cast<uint64_t>(rows), static_cast<uint64_t>(cols)}, std::move(w)});
        specs.push_back({name_base + ".scale", ds41::pack::DTYPE_F8_E8M0, sec,
                         {static_cast<uint64_t>(rows / 32), static_cast<uint64_t>(cols / 32)}, std::move(s)});
    };

    // Global tensors
    add_bf16("embed.weight", ds41::pack::SEC_EMBED_HEAD, {static_cast<uint64_t>(V_embed), static_cast<uint64_t>(H)}, 0.15f, true);
    add_bf16("norm.weight", ds41::pack::SEC_MHC_NORMS, {static_cast<uint64_t>(H)}, 1.0f);
    // Distinct per-row head weights so sampled argmax is non-trivial and deterministic across ranks!
    {
        std::vector<uint8_t> buf(static_cast<size_t>(V_head_local) * H * 2);
        auto* p = reinterpret_cast<uint16_t*>(buf.data());
        for (int r = 0; r < V_head_local; ++r) {
            const int global_tok = static_cast<int>(rank) * V_head_local + r;
            // Favor token IDs in [32..96] so EOS (1) is not prematurely sampled!
            float bias = (global_tok == 47) ? 0.35f : (global_tok == 63 ? 0.32f : 0.05f * std::sin(static_cast<float>(global_tok + 1)));
            uint16_t bv = f32_to_bf16(bias);
            for (int c = 0; c < H; ++c) p[static_cast<size_t>(r) * H + c] = bv;
        }
        specs.push_back({"head.weight", ds41::pack::DTYPE_BF16, ds41::pack::SEC_EMBED_HEAD,
                         {static_cast<uint64_t>(V_head_local), static_cast<uint64_t>(H)}, std::move(buf)});
    }

    // 2 full layers: L0 (SWA) and L1 (SWA + Engram!)
    for (int L = 0; L < 2; ++L) {
        const std::string p = "layers." + std::to_string(L) + ".";
        add_bf16(p + "hc_attn_fn", ds41::pack::SEC_MHC_NORMS, {24u, static_cast<uint64_t>(4 * H)}, 0.002f);
        add_f32(p + "hc_attn_scale", ds41::pack::SEC_MHC_NORMS, {3u}, 0.1f);
        add_f32(p + "hc_attn_base", ds41::pack::SEC_MHC_NORMS, {24u}, 0.0f);
        add_bf16(p + "hc_ffn_fn", ds41::pack::SEC_MHC_NORMS, {24u, static_cast<uint64_t>(4 * H)}, 0.002f);
        add_f32(p + "hc_ffn_scale", ds41::pack::SEC_MHC_NORMS, {3u}, 0.1f);
        add_f32(p + "hc_ffn_base", ds41::pack::SEC_MHC_NORMS, {24u}, 0.0f);
        add_bf16(p + "attn_norm.weight", ds41::pack::SEC_MHC_NORMS, {static_cast<uint64_t>(H)}, 1.0f);
        add_bf16(p + "ffn_norm.weight", ds41::pack::SEC_MHC_NORMS, {static_cast<uint64_t>(H)}, 1.0f);

        const std::string ap = p + "attn.";
        add_fp8(ap + "wq_a", ds41::pack::SEC_DENSE_ATTN, ds41::kQLoraRank, H, 0x38u, 123u);
        add_bf16(ap + "q_norm.weight", ds41::pack::SEC_DENSE_ATTN, {static_cast<uint64_t>(ds41::kQLoraRank)}, 1.0f);
        add_fp8(ap + "wq_b", ds41::pack::SEC_DENSE_ATTN, H_local * ds41::kHeadDim, ds41::kQLoraRank, 0x38u, 123u);
        add_fp8(ap + "wkv", ds41::pack::SEC_DENSE_ATTN, ds41::kHeadDim, H, 0x38u, 123u);
        add_bf16(ap + "kv_norm.weight", ds41::pack::SEC_DENSE_ATTN, {static_cast<uint64_t>(ds41::kHeadDim)}, 1.0f);
        add_f32(ap + "attn_sink", ds41::pack::SEC_DENSE_ATTN, {static_cast<uint64_t>(H_local)}, 0.0f);
        add_fp8(ap + "wo_a", ds41::pack::SEC_DENSE_ATTN, o_groups_local * ds41::kOLoraRank, 4096, 0x38u, 123u);
        add_fp8(ap + "wo_b", ds41::pack::SEC_DENSE_ATTN, H, o_groups_local * ds41::kOLoraRank, 0x38u, 123u);

        const std::string fp = p + "ffn.";
        add_bf16(fp + "gate.weight", ds41::pack::SEC_MOE_EXPERTS, {static_cast<uint64_t>(ds41::kNumRoutedExperts), static_cast<uint64_t>(H)}, 0.01f, true);
        add_f32(fp + "gate.bias", ds41::pack::SEC_MOE_EXPERTS, {static_cast<uint64_t>(ds41::kNumRoutedExperts)}, 0.0f);
        add_fp8(fp + "shared_experts.w1", ds41::pack::SEC_SHARED_FFN, I_shared, H, 0x38u, 123u);
        add_fp8(fp + "shared_experts.w3", ds41::pack::SEC_SHARED_FFN, I_shared, H, 0x38u, 123u);
        add_fp8(fp + "shared_experts.w2", ds41::pack::SEC_SHARED_FFN, H, I_shared, 0x38u, 123u);

        // 384 MXFP4 routed experts (inter_rank = 64 -> compact ~180 MB per layer!)
        std::vector<uint8_t> ew1(static_cast<size_t>(I_rank) * (H / 2), 0x22u);
        std::vector<uint8_t> es1(static_cast<size_t>(I_rank) * (H / 32), 124u);
        std::vector<uint8_t> ew2(static_cast<size_t>(H) * (I_rank / 2), 0x22u);
        std::vector<uint8_t> es2(static_cast<size_t>(H) * (I_rank / 32), 124u);
        for (int e = 0; e < ds41::kNumRoutedExperts; ++e) {
            const std::string ep = fp + "experts." + std::to_string(e) + ".";
            specs.push_back({ep + "w1.weight", ds41::pack::DTYPE_MXFP4_I8, ds41::pack::SEC_MOE_EXPERTS,
                             {static_cast<uint64_t>(I_rank), static_cast<uint64_t>(H / 2)}, ew1});
            specs.push_back({ep + "w1.scale", ds41::pack::DTYPE_F8_E8M0, ds41::pack::SEC_MOE_EXPERTS,
                             {static_cast<uint64_t>(I_rank), static_cast<uint64_t>(H / 32)}, es1});
            specs.push_back({ep + "w3.weight", ds41::pack::DTYPE_MXFP4_I8, ds41::pack::SEC_MOE_EXPERTS,
                             {static_cast<uint64_t>(I_rank), static_cast<uint64_t>(H / 2)}, ew1});
            specs.push_back({ep + "w3.scale", ds41::pack::DTYPE_F8_E8M0, ds41::pack::SEC_MOE_EXPERTS,
                             {static_cast<uint64_t>(I_rank), static_cast<uint64_t>(H / 32)}, es1});
            specs.push_back({ep + "w2.weight", ds41::pack::DTYPE_MXFP4_I8, ds41::pack::SEC_MOE_EXPERTS,
                             {static_cast<uint64_t>(H), static_cast<uint64_t>(I_rank / 2)}, ew2});
            specs.push_back({ep + "w2.scale", ds41::pack::DTYPE_F8_E8M0, ds41::pack::SEC_MOE_EXPERTS,
                             {static_cast<uint64_t>(H), static_cast<uint64_t>(I_rank / 32)}, es2});
        }

        if (L == 1) {
            const std::string engp = p + "engram.";
            add_bf16(engp + "q_weight", ds41::pack::SEC_ENGRAM_PROJ, {4u, static_cast<uint64_t>(H)}, 1.0f);
            add_bf16(engp + "k_weight", ds41::pack::SEC_ENGRAM_PROJ, {4u, static_cast<uint64_t>(H)}, 1.0f);
            add_fp8(engp + "wkv", ds41::pack::SEC_ENGRAM_PROJ, 25600, 6144, 0x38u, 121u);
        }
    }

    // Assemble aligned .ds41 file with valid SHA-256 per tensor
    const uint64_t table_off = sizeof(ds41::pack::PackHeader);
    const uint64_t table_bytes = specs.size() * sizeof(ds41::pack::TensorEntry);
    const uint64_t data_off = align_up(table_off + table_bytes, ds41::pack::kPackAlign);

    std::vector<ds41::pack::TensorEntry> entries(specs.size());
    uint64_t cur_off = data_off;
    for (size_t i = 0; i < specs.size(); ++i) {
        cur_off = align_up(cur_off, 256u);
        ds41::pack::TensorEntry te{};
        std::snprintf(te.name, sizeof(te.name), "%s", specs[i].name.c_str());
        te.dtype = specs[i].dtype;
        te.section = specs[i].section;
        te.ndim = static_cast<uint32_t>(specs[i].shape.size());
        te.flags = 0u;
        for (size_t d = 0; d < specs[i].shape.size() && d < 4; ++d) {
            te.shape[d] = specs[i].shape[d];
        }
        te.data_offset = cur_off;
        te.data_nbytes = specs[i].data.size();
        te.logical_nbytes = specs[i].data.size();
        Sha256 sh;
        sh.update(specs[i].data.data(), specs[i].data.size());
        sh.finish(te.sha256);
        entries[i] = te;
        cur_off += te.data_nbytes;
    }
    const uint64_t total_file_bytes = align_up(cur_off, ds41::pack::kPackAlign);

    ds41::pack::PackHeader hdr{};
    std::memcpy(hdr.magic, ds41::pack::kPackMagic, 8);
    hdr.version = ds41::pack::kPackVersion;
    hdr.rank = rank;
    hdr.world_size = world_size;
    hdr.flags = ds41::pack::PACK_FLAG_ENGRAM_EXTERNAL;
    hdr.num_tensors = specs.size();
    hdr.table_offset = table_off;
    hdr.data_offset = data_off;
    hdr.total_file_bytes = total_file_bytes;
    for (int i = 0; i < 32; ++i) hdr.checkpoint_sha256[i] = static_cast<uint8_t>(0xA0 + i);

    std::ofstream fout(out_pack_path, std::ios::binary | std::ios::trunc);
    REQ_CHECK(fout.good(), "failed to open pack output file");
    fout.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    fout.write(reinterpret_cast<const char*>(entries.data()), static_cast<std::streamsize>(table_bytes));
    std::vector<char> zeros(65536, 0);
    auto write_pad = [&](uint64_t target) {
        uint64_t pos = static_cast<uint64_t>(fout.tellp());
        while (pos < target) {
            uint64_t step = std::min<uint64_t>(zeros.size(), target - pos);
            fout.write(zeros.data(), static_cast<std::streamsize>(step));
            pos += step;
        }
    };
    write_pad(data_off);
    for (size_t i = 0; i < specs.size(); ++i) {
        write_pad(entries[i].data_offset);
        fout.write(reinterpret_cast<const char*>(specs[i].data.data()),
                   static_cast<std::streamsize>(specs[i].data.size()));
    }
    write_pad(total_file_bytes);
    fout.close();
    REQ_CHECK(fout.good(), "failed to finalize pack file");

    // Also build a 4 KiB 15-row-per-page `engram_L1_rank{r}.bin` (256 pages = 1 MiB, 3840 local rows)!
    const std::string eng_path = work_dir + "/engram_L1_rank" + std::to_string(rank) + ".bin";
    constexpr size_t kNumPages = 256u;
    std::vector<uint8_t> pages(kNumPages * 4096u, 0u);
    for (size_t pg = 0; pg < kNumPages; ++pg) {
        uint8_t* p = pages.data() + pg * 4096u;
        for (size_t r = 0; r < 15u; ++r) {
            uint8_t* row = p + r * 264u;
            std::memset(row, 0x38u, 256u);       // FP8 E4M3 1.0
            std::memset(row + 256u, 122u, 8u);   // UE8M0 2^-5
        }
    }
    std::ofstream eout(eng_path, std::ios::binary | std::ios::trunc);
    REQ_CHECK(eout.good(), "failed to create engram_L1 packed4k file");
    eout.write(reinterpret_cast<const char*>(pages.data()), static_cast<std::streamsize>(pages.size()));
    eout.close();
    REQ_CHECK(eout.good(), "failed to write engram_L1 packed4k file");
}

struct EngineApi {
    void* handle = nullptr;
    decltype(&ds41_engine_create) create = nullptr;
    decltype(&ds41_engine_destroy) destroy = nullptr;
    decltype(&ds41_engine_info) info = nullptr;
    decltype(&ds41_engine_submit) submit = nullptr;
    decltype(&ds41_engine_cancel) cancel = nullptr;
    decltype(&ds41_engine_step) step = nullptr;
    decltype(&ds41_engine_health_generate) health = nullptr;
    decltype(&ds41_engine_metrics) metrics = nullptr;

    void load(const std::string& so_path) {
        handle = dlopen(so_path.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!handle) {
            std::fprintf(stderr, "dlopen(%s) failed: %s\n", so_path.c_str(), dlerror());
            std::exit(1);
        }
        create  = reinterpret_cast<decltype(&ds41_engine_create)>(dlsym(handle, "ds41_engine_create"));
        destroy = reinterpret_cast<decltype(&ds41_engine_destroy)>(dlsym(handle, "ds41_engine_destroy"));
        info    = reinterpret_cast<decltype(&ds41_engine_info)>(dlsym(handle, "ds41_engine_info"));
        submit  = reinterpret_cast<decltype(&ds41_engine_submit)>(dlsym(handle, "ds41_engine_submit"));
        cancel  = reinterpret_cast<decltype(&ds41_engine_cancel)>(dlsym(handle, "ds41_engine_cancel"));
        step    = reinterpret_cast<decltype(&ds41_engine_step)>(dlsym(handle, "ds41_engine_step"));
        health  = reinterpret_cast<decltype(&ds41_engine_health_generate)>(dlsym(handle, "ds41_engine_health_generate"));
        metrics = reinterpret_cast<decltype(&ds41_engine_metrics)>(dlsym(handle, "ds41_engine_metrics"));
        REQ_CHECK(create && destroy && info && submit && cancel && step && health && metrics,
                  "dlsym failed for one or more ds41 C ABI symbols");
    }

    ~EngineApi() {
        if (handle) dlclose(handle);
    }
};

void run_rank0_workload(EngineApi& api, ds41_engine_t* eng, const char* tag) {
    REQ_CHECK(api.health(eng, 5000) == DS41_OK, "health_generate must succeed on initialized TP4 runtime");
    REQ_CHECK(api.health(eng, 0) == DS41_ERR_INTERNAL, "timeout_ms=0 health_generate must return error");

    // Submit 3 concurrent requests: req 201 (greedy 4 toks), req 202 (T=0.8 Philox 4 toks), req 203 (cancelled)
    ds41_req_params_t p1{201, 42, 0.0f, 1.0f, 0, 4, 75, 1};
    ds41_req_params_t p2{202, 99, 0.8f, 1.0f, 0, 4, 50, 0};
    ds41_req_params_t p3{203, 7, 0.0f, 1.0f, 0, 6, 50, 0};
    int32_t pr1[6] = {0, 10, 20, 30, 40, 50};
    int32_t pr2[4] = {0, 11, 22, 33};
    int32_t pr3[3] = {0, 12, 24};

    REQ_CHECK(api.submit(eng, &p1, pr1, 6) == DS41_OK, "submit 201 failed");
    REQ_CHECK(api.submit(eng, &p2, pr2, 4) == DS41_OK, "submit 202 failed");
    REQ_CHECK(api.submit(eng, &p3, pr3, 3) == DS41_OK, "submit 203 failed");
    REQ_CHECK(api.cancel(eng, 203) == DS41_OK, "cancel 203 failed");

    // Verify health_generate mid-flight never corrupts active requests!
    REQ_CHECK(api.health(eng, 5000) == DS41_OK, "mid-flight health_generate failed");

    ds41_step_token_t toks[32];
    size_t n = 0;
    std::vector<int32_t> r1_toks, r2_toks;
    bool r1_done = false, r2_done = false, r3_can = false;

    auto t0 = std::chrono::steady_clock::now();
    for (int iter = 0; iter < 32; ++iter) {
        REQ_CHECK(api.step(eng, toks, 32, &n) == DS41_OK, "ds41_engine_step failed");
        for (size_t k = 0; k < n; ++k) {
            if (toks[k].request_id == 201) {
                r1_toks.push_back(toks[k].token_id);
                if (toks[k].is_finished) r1_done = true;
            } else if (toks[k].request_id == 202) {
                r2_toks.push_back(toks[k].token_id);
                if (toks[k].is_finished) r2_done = true;
            } else if (toks[k].request_id == 203 && toks[k].is_finished && toks[k].finish_reason == 3) {
                r3_can = true;
            }
        }
        if (r1_done && r2_done && r3_can) break;
    }
    REQ_CHECK(r1_done && !r1_toks.empty(), "req 201 did not complete");
    REQ_CHECK(r2_done && !r2_toks.empty(), "req 202 did not complete");
    REQ_CHECK(r3_can, "req 203 cancel completion missing");

    ds41_metrics_t m1{};
    REQ_CHECK(api.metrics(eng, &m1) == DS41_OK, "metrics failed");
    REQ_CHECK(m1.active_slots == 0, "all slots must be released after completion");
    REQ_CHECK(m1.emitted_tokens_total >= r1_toks.size() + r2_toks.size(), "emitted_tokens_total mismatch");

    // Slot-reuse verification (submits req 204 reusing freed slot 0 + verifying greedy determinism!)
    ds41_req_params_t p4{204, 42, 0.0f, 1.0f, 0, 4, 75, 1};
    REQ_CHECK(api.submit(eng, &p4, pr1, 6) == DS41_OK, "submit 204 (slot reuse) failed");
    std::vector<int32_t> r4_toks;
    bool r4_done = false;
    for (int iter = 0; iter < 16 && !r4_done; ++iter) {
        REQ_CHECK(api.step(eng, toks, 32, &n) == DS41_OK, "step 204 failed");
        for (size_t k = 0; k < n; ++k) {
            if (toks[k].request_id == 204) {
                r4_toks.push_back(toks[k].token_id);
                if (toks[k].is_finished) r4_done = true;
            }
        }
    }
    REQ_CHECK(r4_done && r4_toks == r1_toks,
              "slot-reuse greedy output MUST be bit-identical to req 201 (clean KV reset + 0-ULP determinism!)");

    // Pass 10C: C16 concurrent short-prompt burst (16 x 35 tokens = 560 tokens)
    // Verifies all 16 requests prefill and emit token 0 on the VERY FIRST step,
    // complete cleanly, and match single-slot execution bit-for-bit!
    constexpr int kBurstReqs = 16;
    constexpr int kBurstPromptLen = 35;
    std::vector<std::vector<int32_t>> burst_prompts(kBurstReqs, std::vector<int32_t>(kBurstPromptLen));
    for (int i = 0; i < kBurstReqs; ++i) {
        for (int p = 0; p < kBurstPromptLen; ++p) {
            burst_prompts[static_cast<size_t>(i)][static_cast<size_t>(p)] =
                1 + ((i * 19 + p * 7) % 240);
        }
        ds41_req_params_t pb{
            static_cast<uint64_t>(300 + i),
            static_cast<uint64_t>(1000 + i),
            (i % 4 == 0) ? 0.0f : 0.7f,
            1.0f,
            0,
            3,
            50,
            0
        };
        REQ_CHECK(api.submit(eng, &pb, burst_prompts[static_cast<size_t>(i)].data(), kBurstPromptLen) == DS41_OK,
                  "C16 burst submit failed");
    }

    std::vector<std::vector<int32_t>> burst_toks(kBurstReqs);
    std::vector<bool> burst_done(kBurstReqs, false);
    ds41_step_token_t btoks[64];
    size_t bn = 0;
    REQ_CHECK(api.step(eng, btoks, 64, &bn) == DS41_OK, "C16 burst step 0 failed");
    int first_step_emitted = 0;
    for (size_t k = 0; k < bn; ++k) {
        REQ_CHECK(btoks[k].request_id >= 300 && btoks[k].request_id < 300 + kBurstReqs,
                  "unexpected request_id in C16 burst");
        const size_t idx = static_cast<size_t>(btoks[k].request_id - 300);
        burst_toks[idx].push_back(btoks[k].token_id);
        if (btoks[k].is_finished) burst_done[idx] = true;
        ++first_step_emitted;
    }
    const char* bp_env = std::getenv("DS41_BATCH_PREFILL");
    const bool bp_on = (!bp_env || std::atoi(bp_env) != 0);
    if (bp_on) {
        REQ_CHECK(first_step_emitted == kBurstReqs,
                  "DS41_BATCH_PREFILL=1 must emit all 16 first tokens on step 0");
    }

    for (int iter = 0; iter < 32; ++iter) {
        bool all_done = true;
        for (int i = 0; i < kBurstReqs; ++i) {
            if (!burst_done[static_cast<size_t>(i)]) { all_done = false; break; }
        }
        if (all_done) break;
        REQ_CHECK(api.step(eng, btoks, 64, &bn) == DS41_OK, "C16 burst decode step failed");
        for (size_t k = 0; k < bn; ++k) {
            const size_t idx = static_cast<size_t>(btoks[k].request_id - 300);
            burst_toks[idx].push_back(btoks[k].token_id);
            if (btoks[k].is_finished) burst_done[idx] = true;
        }
    }
    for (int i = 0; i < kBurstReqs; ++i) {
        REQ_CHECK(burst_done[static_cast<size_t>(i)] && !burst_toks[static_cast<size_t>(i)].empty(),
                  "C16 burst request did not complete");
    }

    // Re-run req 300 alone (single-slot prefill) and confirm exact first-token & full sequence parity!
    ds41_req_params_t p300_ref{400, 1000, 0.0f, 1.0f, 0, 3, 50, 0};
    REQ_CHECK(api.submit(eng, &p300_ref, burst_prompts[0].data(), kBurstPromptLen) == DS41_OK,
              "submit 400 (single-slot ref) failed");
    std::vector<int32_t> ref300_toks;
    bool ref300_done = false;
    for (int iter = 0; iter < 16 && !ref300_done; ++iter) {
        REQ_CHECK(api.step(eng, btoks, 64, &bn) == DS41_OK, "step 400 failed");
        for (size_t k = 0; k < bn; ++k) {
            if (btoks[k].request_id == 400) {
                ref300_toks.push_back(btoks[k].token_id);
                if (btoks[k].is_finished) ref300_done = true;
            }
        }
    }
    REQ_CHECK(ref300_done && ref300_toks == burst_toks[0],
              "C16 batched prefill output for req 300 MUST match single-slot reference bit-for-bit!");

    auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - t0).count();

    ds41_metrics_t m2{};
    REQ_CHECK(api.metrics(eng, &m2) == DS41_OK, "final metrics failed");
    REQ_CHECK(m2.active_slots == 0, "final active_slots must be 0");

    std::printf(
        "[PASS] %s: r201=%zu toks (first=%d), r202=%zu toks (first=%d), r203=cancelled, "
        "r204==r201 (exact KV reset & 0-ULP!), steps=%llu, accepted=%llu, elapsed=%lld ms\n",
        tag,
        r1_toks.size(), r1_toks.empty() ? -1 : r1_toks[0],
        r2_toks.size(), r2_toks.empty() ? -1 : r2_toks[0],
        static_cast<unsigned long long>(m2.steps_total),
        static_cast<unsigned long long>(m2.accepted_tokens_total),
        static_cast<long long>(elapsed_ms));
    std::fflush(stdout);
}

} // namespace

int main(int argc, char** argv) {
    std::string mode = "single";
    std::string lib_path = "./build/libds41_fast.so";
    std::string work_dir = "/tmp/ds41_tp4_e2e";
    std::string peers;
    std::string verbs = "rocep1s0f0:3,roceP2p1s0f0:3";
    std::string existing_pack;
    uint32_t rank = 0;
    uint32_t world_size = 1;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need_val = [&]() -> std::string {
            REQ_CHECK(i + 1 < argc, "missing flag value");
            return std::string(argv[++i]);
        };
        if (a == "--mode") mode = need_val();
        else if (a == "--lib") lib_path = need_val();
        else if (a == "--work-dir") work_dir = need_val();
        else if (a == "--peers") peers = need_val();
        else if (a == "--verbs") verbs = need_val();
        else if (a == "--existing-pack") existing_pack = need_val();
        else if (a == "--rank") rank = static_cast<uint32_t>(std::atoi(need_val().c_str()));
        else if (a == "--world-size") world_size = static_cast<uint32_t>(std::atoi(need_val().c_str()));
        else {
            std::fprintf(stderr, "Unknown arg: %s\n", a.c_str());
            return 2;
        }
    }

    if (mode == "single") {
        rank = 0;
        world_size = 1;
    }

    std::string pack_path = existing_pack;
    if (pack_path.empty()) {
        build_synthetic_2layer_pack_and_engram(work_dir, rank, world_size, pack_path);
        std::printf("[INFO] rank=%u/%u generated 2-layer pack '%s' + 4KiB engram_L1_rank%u.bin\n",
                    rank, world_size, pack_path.c_str(), rank);
        std::fflush(stdout);
    }

    EngineApi api;
    api.load(lib_path);

    ds41_init_cfg_t cfg{};
    cfg.abi_version = DS41_ABI_VERSION;
    cfg.rank = rank;
    cfg.world_size = world_size;
    cfg.max_slots = 16;
    cfg.max_model_len = 4096;
    cfg.kv_pool_tokens = 8192;
    cfg.min_free_ram_mib = 8192;
    cfg.reuse_exact = 1;
    cfg.enable_skeleton_sam = 1;
    cfg.enable_conf_alloc = 1;
    cfg.enable_prefill_repl = 1;
    cfg.pack_path = pack_path.c_str();
    cfg.peers = peers.empty() ? nullptr : peers.c_str();
    cfg.verbs = verbs.empty() ? nullptr : verbs.c_str();

    ds41_engine_t* eng = nullptr;
    ds41_status_t st = api.create(&cfg, &eng);
    REQ_CHECK(st == DS41_OK && eng != nullptr, "ds41_engine_create failed");

    ds41_engine_info_t info{};
    REQ_CHECK(api.info(eng, &info) == DS41_OK, "ds41_engine_info failed");
    REQ_CHECK(info.abi_version == DS41_ABI_VERSION, "abi_version mismatch");
    if (existing_pack.empty()) {
        REQ_CHECK(std::strcmp(info.engine_name, "ds41-fast-sm121a-v0.6-bringup") == 0,
                  "partial 2-layer pack must report ds41-fast-sm121a-v0.6-bringup");
    }
    std::printf("[INFO] rank=%u/%u engine_name='%s' digest=0x%016llx\n",
                rank, world_size, info.engine_name, static_cast<unsigned long long>(info.startup_digest));
    std::fflush(stdout);

    if (rank == 0) {
        std::string tag = (world_size == 1)
            ? "Single-Rank 2-Layer Pack + Engram io_uring E2E"
            : ("TP" + std::to_string(world_size) + " Live Dual-Rail RoCE + Lockstep E2E (Rank 0)");
        run_rank0_workload(api, eng, tag.c_str());
    } else {
        // Worker rank: exact same loop semantics as `ds41-serve --worker`!
        ds41_step_token_t toks[16];
        size_t n = 0;
        uint64_t poll_iters = 0;
        while (true) {
            ds41_status_t wrc = api.step(eng, toks, 16, &n);
            if (wrc == DS41_OK) {
                REQ_CHECK(n == 0, "worker step must always return out_count == 0");
                ++poll_iters;
                continue;
            }
            if (wrc == DS41_ERR_NOT_FOUND) {
                // Graceful CMD_SHUTDOWN from Rank 0!
                break;
            }
            REQ_CHECK(false, "unexpected worker step error");
        }
        ds41_metrics_t wm{};
        REQ_CHECK(api.metrics(eng, &wm) == DS41_OK, "worker metrics failed");
        REQ_CHECK(wm.steps_total >= 4, "worker must have executed lockstep forward steps");
        std::printf("[PASS] TP%u Worker Rank %u: lockstep_steps=%llu, poll_iters=%llu, clean CMD_SHUTDOWN!\n",
                    world_size, rank,
                    static_cast<unsigned long long>(wm.steps_total),
                    static_cast<unsigned long long>(poll_iters));
        std::fflush(stdout);
    }

    api.destroy(eng);
    return 0;
}
