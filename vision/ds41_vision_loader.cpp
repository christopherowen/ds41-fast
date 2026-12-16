// ============================================================================
// vision/ds41_vision_loader.cpp — Fail-closed DS41PACK v1 Vision Pack Verifier
//                                 & Single-Slab CUDA Weight Loader
// ============================================================================

#include "ds41_vision.hpp"
#include "../include/ds41_pack.h"
#include "../include/ds41_engram_prewarm.hpp" // NIST-verified SHA-256

#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace ds41::vision {

namespace {

struct TensorSpec {
    std::string name;
    uint32_t    ndim;
    uint64_t    shape[4];
    uint64_t    nbytes;
};

std::vector<TensorSpec> build_expected_specs() {
    using C = VisionConfig1214;
    std::vector<TensorSpec> s;
    s.reserve(C::kExpectedTensors);
    auto add1 = [&](const std::string& n, uint64_t d0) {
        s.push_back({n, 1u, {d0, 0, 0, 0}, d0 * 2ULL});
    };
    auto add2 = [&](const std::string& n, uint64_t d0, uint64_t d1) {
        s.push_back({n, 2u, {d0, d1, 0, 0}, d0 * d1 * 2ULL});
    };

    add2("vision.patch_embed.proj.weight", C::kHidden, C::kPatchDim);
    add1("vision.patch_embed.proj.bias", C::kHidden);
    for (uint32_t i = 0u; i < C::kNumLayers; ++i) {
        const std::string b = "vision.blocks." + std::to_string(i) + ".";
        add1(b + "norm1.weight", C::kHidden);
        add2(b + "attn.wqkv.weight", 3ULL * C::kHidden, C::kHidden);
        add1(b + "attn.wqkv.bias", 3ULL * C::kHidden);
        add2(b + "attn.wo.weight", C::kHidden, C::kHidden);
        add1(b + "attn.wo.bias", C::kHidden);
        add1(b + "norm2.weight", C::kHidden);
        add2(b + "mlp.w1.weight", 2ULL * C::kMlpInter, C::kHidden);
        add2(b + "mlp.w2.weight", C::kHidden, C::kMlpInter);
    }
    add1("vision.norm.weight", C::kHidden);
    add2("aligner.w1.weight", C::kTextHidden, C::kAlignerInDim);
    add1("aligner.w1.bias", C::kTextHidden);
    add2("aligner.w2.weight", C::kTextHidden, C::kTextHidden);
    add1("aligner.w2.bias", C::kTextHidden);
    add1("image_start", C::kTextHidden);
    add1("image_newline", C::kTextHidden);
    add1("image_end", C::kTextHidden);
    return s;
}

inline bool set_err(std::string* err_out, const std::string& msg) {
    if (err_out) *err_out = msg;
    return false;
}

struct ParsedPack {
    ds41::pack::PackHeader header{};
    uint64_t file_size = 0ULL;
    std::vector<ds41::pack::TensorEntry> entries;
    std::unordered_map<std::string, size_t> name_to_idx;
};

bool parse_and_validate_index(const char* pack_path, ParsedPack& out, std::string* err_out) {
    if (!pack_path || !pack_path[0]) {
        return set_err(err_out, "empty vision pack path");
    }
    std::ifstream ifs(pack_path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        return set_err(err_out, std::string("failed to open vision pack: ") + pack_path);
    }
    const std::streamoff fsz = ifs.tellg();
    if (fsz < static_cast<std::streamoff>(sizeof(ds41::pack::PackHeader))) {
        return set_err(err_out, "vision pack truncated before header");
    }
    out.file_size = static_cast<uint64_t>(fsz);
    ifs.seekg(0, std::ios::beg);
    if (!ifs.read(reinterpret_cast<char*>(&out.header), sizeof(out.header))) {
        return set_err(err_out, "failed to read vision pack header");
    }
    if (std::memcmp(out.header.magic, ds41::pack::kPackMagic, 8) != 0) {
        return set_err(err_out, "invalid DS41PACK magic in vision pack");
    }
    if (out.header.version != ds41::pack::kPackVersion) {
        return set_err(err_out, "unsupported vision pack version");
    }
    if (out.header.num_tensors != VisionConfig1214::kExpectedTensors) {
        return set_err(err_out, "vision pack num_tensors != 266");
    }
    if (out.header.data_offset % ds41::pack::kPackAlign != 0ULL) {
        return set_err(err_out, "vision pack data_offset not 64 KiB aligned");
    }
    if (out.header.total_file_bytes != out.file_size) {
        return set_err(err_out, "vision pack file size mismatch vs header");
    }
    const uint64_t table_bytes = out.header.num_tensors * sizeof(ds41::pack::TensorEntry);
    if (out.header.table_offset + table_bytes > out.header.data_offset ||
        out.header.data_offset > out.file_size) {
        return set_err(err_out, "vision pack table/data offsets out of bounds");
    }

    out.entries.resize(static_cast<size_t>(out.header.num_tensors));
    ifs.seekg(static_cast<std::streamoff>(out.header.table_offset), std::ios::beg);
    if (!ifs.read(reinterpret_cast<char*>(out.entries.data()), static_cast<std::streamsize>(table_bytes))) {
        return set_err(err_out, "failed to read vision pack tensor table");
    }

    const auto specs = build_expected_specs();
    std::unordered_map<std::string, const TensorSpec*> spec_map;
    spec_map.reserve(specs.size());
    for (const auto& sp : specs) spec_map.emplace(sp.name, &sp);

    out.name_to_idx.clear();
    out.name_to_idx.reserve(out.entries.size());
    uint64_t total_logical = 0ULL;

    for (size_t i = 0u; i < out.entries.size(); ++i) {
        const auto& e = out.entries[i];
        const size_t nlen = ::strnlen(e.name, sizeof(e.name));
        if (nlen == 0u || nlen == sizeof(e.name)) {
            return set_err(err_out, "invalid tensor name in vision pack");
        }
        const std::string name(e.name, nlen);
        auto sit = spec_map.find(name);
        if (sit == spec_map.end()) {
            return set_err(err_out, "unexpected tensor in vision pack: " + name);
        }
        if (!out.name_to_idx.emplace(name, i).second) {
            return set_err(err_out, "duplicate tensor in vision pack: " + name);
        }
        const TensorSpec& sp = *sit->second;
        if (e.dtype != ds41::pack::DTYPE_BF16) {
            return set_err(err_out, "non-BF16 tensor in vision pack: " + name);
        }
        if (e.section != ds41::pack::SEC_VISION_VIT) {
            return set_err(err_out, "tensor not in SEC_VISION_VIT: " + name);
        }
        if (e.ndim != sp.ndim) {
            return set_err(err_out, "ndim mismatch for tensor: " + name);
        }
        for (uint32_t d = 0u; d < sp.ndim; ++d) {
            if (e.shape[d] != sp.shape[d]) {
                return set_err(err_out, "shape mismatch for tensor: " + name);
            }
        }
        if (e.data_nbytes != sp.nbytes || e.logical_nbytes != sp.nbytes) {
            return set_err(err_out, "byte length mismatch for tensor: " + name);
        }
        if (e.data_offset % 256ULL != 0ULL ||
            e.data_offset < out.header.data_offset ||
            e.data_offset + e.data_nbytes > out.file_size) {
            return set_err(err_out, "out-of-bounds or unaligned data_offset for tensor: " + name);
        }
        total_logical += e.logical_nbytes;
    }

    if (out.name_to_idx.size() != VisionConfig1214::kExpectedTensors ||
        total_logical != VisionConfig1214::kExpectedBytes) {
        return set_err(err_out, "vision pack tensor set or total byte count incomplete");
    }
    return true;
}

} // namespace

bool verify_vision_pack_host(
    const char* pack_path,
    VisionPackSummary* out_summary,
    std::string* err_out
) {
    ParsedPack parsed;
    if (!parse_and_validate_index(pack_path, parsed, err_out)) return false;

    std::ifstream ifs(pack_path, std::ios::binary);
    if (!ifs) return set_err(err_out, "failed to reopen vision pack for SHA-256 verification");

    std::vector<uint8_t> buf;
    uint64_t total_logical = 0ULL;
    for (const auto& e : parsed.entries) {
        buf.resize(static_cast<size_t>(e.data_nbytes));
        ifs.seekg(static_cast<std::streamoff>(e.data_offset), std::ios::beg);
        if (!ifs.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(e.data_nbytes))) {
            return set_err(err_out, std::string("short read verifying tensor: ") + e.name);
        }
        const auto got = ds41::engram_pw::detail::sha256_bytes(buf.data(), buf.size());
        if (std::memcmp(got.data(), e.sha256, 32) != 0) {
            return set_err(err_out, std::string("SHA-256 mismatch for vision tensor: ") + e.name);
        }
        total_logical += e.logical_nbytes;
    }

    if (out_summary) {
        out_summary->num_tensors = static_cast<uint32_t>(parsed.entries.size());
        out_summary->logical_bytes = total_logical;
        out_summary->file_bytes = parsed.file_size;
        out_summary->cosharded_vit = (parsed.header.flags & ds41::pack::PACK_FLAG_COSHARDED_VIT_1214) != 0u;
        std::memcpy(out_summary->checkpoint_sha256, parsed.header.checkpoint_sha256, 32);
    }
    return true;
}

bool pack_has_all_vision_tensors(
    const ds41::pack::PackVmmLoader& loader,
    std::string* err_out
) {
    const auto specs = build_expected_specs();
    for (const auto& sp : specs) {
        const ds41::pack::TensorEntry* e = loader.find(sp.name);
        if (!e) {
            return set_err(err_out, "pack missing vision tensor: " + sp.name);
        }
        if (e->dtype != ds41::pack::DTYPE_BF16) {
            return set_err(err_out, "pack vision tensor is not BF16: " + sp.name);
        }
        if (e->ndim != sp.ndim) {
            return set_err(err_out, "pack vision tensor ndim mismatch: " + sp.name);
        }
        for (uint32_t d = 0u; d < sp.ndim; ++d) {
            if (e->shape[d] != sp.shape[d]) {
                return set_err(err_out, "pack vision tensor shape mismatch: " + sp.name);
            }
        }
        if (e->data_nbytes != sp.nbytes || e->logical_nbytes != sp.nbytes) {
            return set_err(err_out, "pack vision tensor byte count mismatch: " + sp.name);
        }
        if (loader.tensor_data(e) == nullptr) {
            return set_err(err_out, "pack vision tensor data pointer is null: " + sp.name);
        }
    }
    return true;
}

bool verify_vision_checkpoint_match(
    const uint8_t vision_ckpt_sha256[32],
    const uint8_t lm_ckpt_sha256[32],
    bool allow_synthetic,
    std::string* err_out
) {
    if (!vision_ckpt_sha256 || !lm_ckpt_sha256) {
        return set_err(err_out, "null checkpoint_sha256 pointer");
    }
    bool all_zero = true;
    for (size_t i = 0u; i < 32u; ++i) {
        if (vision_ckpt_sha256[i] != 0u) {
            all_zero = false;
            break;
        }
    }
    if (all_zero && !allow_synthetic) {
        return set_err(err_out, "vision pack has all-zero checkpoint_sha256 (synthetic packs disallowed in production)");
    }
    static constexpr const char kDefaultSynthTag[] = "synthetic-vision-1214-seed-1214";
    const auto synth_sha = ds41::engram_pw::detail::sha256_bytes(
        reinterpret_cast<const uint8_t*>(kDefaultSynthTag), sizeof(kDefaultSynthTag) - 1u);
    if (!allow_synthetic && std::memcmp(vision_ckpt_sha256, synth_sha.data(), 32u) == 0) {
        return set_err(err_out, "synthetic vision pack rejected in production (set DS41_ALLOW_SYNTHETIC_VISION_PACK=1 for test mode)");
    }
    if (!allow_synthetic && std::memcmp(vision_ckpt_sha256, lm_ckpt_sha256, 32u) != 0) {
        return set_err(err_out, "vision pack checkpoint_sha256 does not match loaded LM pack");
    }
    return true;
}

#if defined(__CUDACC__) || defined(DS41_USE_CUDART)

static inline uint64_t align256(uint64_t v) noexcept {
    return (v + 255ULL) & ~255ULL;
}

void free_vision_weights(VisionWeights1214& w) noexcept {
    if (w.d_slab != nullptr && !w.zero_copy) {
        cudaFree(w.d_slab);
    }
    w = VisionWeights1214{};
}

bool bind_vision_weights_from_pack(
    const ds41::pack::PackVmmLoader& loader,
    VisionWeights1214& out,
    std::string* err_out
) {
    free_vision_weights(out);
    if (!pack_has_all_vision_tensors(loader, err_out)) {
        return false;
    }

    auto ptr_of = [&](const std::string& name) -> const __nv_bfloat16* {
        const ds41::pack::TensorEntry* e = loader.find(name);
        return e ? reinterpret_cast<const __nv_bfloat16*>(loader.tensor_data(e)) : nullptr;
    };

    VisionWeights1214 tmp{};
    tmp.d_slab        = nullptr;
    tmp.slab_bytes    = 0u;
    tmp.zero_copy     = true;
    tmp.patch_proj_w  = ptr_of("vision.patch_embed.proj.weight");
    tmp.patch_proj_b  = ptr_of("vision.patch_embed.proj.bias");
    for (uint32_t i = 0u; i < VisionConfig1214::kNumLayers; ++i) {
        const std::string b = "vision.blocks." + std::to_string(i) + ".";
        tmp.blocks[i].norm1_w = ptr_of(b + "norm1.weight");
        tmp.blocks[i].wqkv_w  = ptr_of(b + "attn.wqkv.weight");
        tmp.blocks[i].wqkv_b  = ptr_of(b + "attn.wqkv.bias");
        tmp.blocks[i].wo_w    = ptr_of(b + "attn.wo.weight");
        tmp.blocks[i].wo_b    = ptr_of(b + "attn.wo.bias");
        tmp.blocks[i].norm2_w = ptr_of(b + "norm2.weight");
        tmp.blocks[i].mlp_w1  = ptr_of(b + "mlp.w1.weight");
        tmp.blocks[i].mlp_w2  = ptr_of(b + "mlp.w2.weight");
    }
    tmp.final_norm_w  = ptr_of("vision.norm.weight");
    tmp.aligner_w1_w  = ptr_of("aligner.w1.weight");
    tmp.aligner_w1_b  = ptr_of("aligner.w1.bias");
    tmp.aligner_w2_w  = ptr_of("aligner.w2.weight");
    tmp.aligner_w2_b  = ptr_of("aligner.w2.bias");
    tmp.image_start   = ptr_of("image_start");
    tmp.image_newline = ptr_of("image_newline");
    tmp.image_end     = ptr_of("image_end");
    if (!tmp.valid()) {
        return set_err(err_out, "zero-copy vision binding incomplete");
    }
    out = tmp;
    return true;
}

bool load_vision_pack_cuda(
    const char* pack_path,
    VisionWeights1214& out,
    cudaStream_t stream,
    std::string* err_out,
    const uint8_t* expected_checkpoint_sha256,
    bool allow_synthetic
) {
    free_vision_weights(out);
    ParsedPack parsed;
    if (!parse_and_validate_index(pack_path, parsed, err_out)) return false;

    if (expected_checkpoint_sha256 != nullptr) {
        if (!verify_vision_checkpoint_match(
                parsed.header.checkpoint_sha256, expected_checkpoint_sha256, allow_synthetic, err_out)) {
            return false;
        }
    } else if (!allow_synthetic) {
        // Standalone load without LM reference still rejects all-zero/default synthetic packs unless opted in.
        if (!verify_vision_checkpoint_match(
                parsed.header.checkpoint_sha256, parsed.header.checkpoint_sha256, false, err_out)) {
            return false;
        }
    }

    std::ifstream ifs(pack_path, std::ios::binary);
    if (!ifs) return set_err(err_out, "failed to open vision pack for CUDA upload");

    // Compute single 256B-aligned contiguous slab layout
    uint64_t slab_bytes = 0ULL;
    std::vector<uint64_t> slab_offs(parsed.entries.size(), 0ULL);
    for (size_t i = 0u; i < parsed.entries.size(); ++i) {
        slab_offs[i] = slab_bytes;
        slab_bytes = align256(slab_bytes + parsed.entries[i].data_nbytes);
    }

    struct ScopedCudaMem {
        void* p = nullptr;
        ~ScopedCudaMem() noexcept {
            if (p) (void)cudaFree(p);
        }
        ScopedCudaMem(const ScopedCudaMem&) = delete;
        ScopedCudaMem& operator=(const ScopedCudaMem&) = delete;
        explicit ScopedCudaMem(void* ptr = nullptr) noexcept : p(ptr) {}
        void* release() noexcept {
            void* q = p;
            p = nullptr;
            return q;
        }
    };

    void* d_slab_raw = nullptr;
    const cudaError_t cerr = cudaMalloc(&d_slab_raw, static_cast<size_t>(slab_bytes));
    if (cerr != cudaSuccess || !d_slab_raw) {
        return set_err(err_out, std::string("cudaMalloc for vision slab failed: ") + cudaGetErrorString(cerr));
    }
    ScopedCudaMem slab_guard(d_slab_raw);

    std::vector<uint8_t> h_buf;
    for (size_t i = 0u; i < parsed.entries.size(); ++i) {
        const auto& e = parsed.entries[i];
        h_buf.resize(static_cast<size_t>(e.data_nbytes));
        ifs.seekg(static_cast<std::streamoff>(e.data_offset), std::ios::beg);
        if (!ifs.read(reinterpret_cast<char*>(h_buf.data()), static_cast<std::streamsize>(e.data_nbytes))) {
            return set_err(err_out, std::string("short read loading vision tensor: ") + e.name);
        }
        const auto got = ds41::engram_pw::detail::sha256_bytes(h_buf.data(), h_buf.size());
        if (std::memcmp(got.data(), e.sha256, 32) != 0) {
            return set_err(err_out, std::string("SHA-256 mismatch loading vision tensor: ") + e.name);
        }
        void* dst = static_cast<uint8_t*>(slab_guard.p) + slab_offs[i];
        const cudaError_t mc = cudaMemcpyAsync(dst, h_buf.data(), h_buf.size(), cudaMemcpyHostToDevice, stream);
        if (mc != cudaSuccess) {
            return set_err(err_out, std::string("cudaMemcpyAsync vision tensor failed: ") + cudaGetErrorString(mc));
        }
        // Sync before reusing h_buf for next tensor (total < 1 GB, takes < 100 ms once at startup)
        const cudaError_t sc = cudaStreamSynchronize(stream);
        if (sc != cudaSuccess) {
            return set_err(err_out, std::string("cudaStreamSynchronize vision upload failed: ") + cudaGetErrorString(sc));
        }
    }

    auto ptr_of = [&](const std::string& name) -> const __nv_bfloat16* {
        const size_t idx = parsed.name_to_idx.at(name);
        return reinterpret_cast<const __nv_bfloat16*>(static_cast<const uint8_t*>(slab_guard.p) + slab_offs[idx]);
    };

    VisionWeights1214 tmp{};
    tmp.d_slab        = slab_guard.p;
    tmp.slab_bytes    = static_cast<size_t>(slab_bytes);
    tmp.zero_copy     = false;
    tmp.patch_proj_w  = ptr_of("vision.patch_embed.proj.weight");
    tmp.patch_proj_b  = ptr_of("vision.patch_embed.proj.bias");
    for (uint32_t i = 0u; i < VisionConfig1214::kNumLayers; ++i) {
        const std::string b = "vision.blocks." + std::to_string(i) + ".";
        tmp.blocks[i].norm1_w = ptr_of(b + "norm1.weight");
        tmp.blocks[i].wqkv_w  = ptr_of(b + "attn.wqkv.weight");
        tmp.blocks[i].wqkv_b  = ptr_of(b + "attn.wqkv.bias");
        tmp.blocks[i].wo_w    = ptr_of(b + "attn.wo.weight");
        tmp.blocks[i].wo_b    = ptr_of(b + "attn.wo.bias");
        tmp.blocks[i].norm2_w = ptr_of(b + "norm2.weight");
        tmp.blocks[i].mlp_w1  = ptr_of(b + "mlp.w1.weight");
        tmp.blocks[i].mlp_w2  = ptr_of(b + "mlp.w2.weight");
    }
    tmp.final_norm_w  = ptr_of("vision.norm.weight");
    tmp.aligner_w1_w  = ptr_of("aligner.w1.weight");
    tmp.aligner_w1_b  = ptr_of("aligner.w1.bias");
    tmp.aligner_w2_w  = ptr_of("aligner.w2.weight");
    tmp.aligner_w2_b  = ptr_of("aligner.w2.bias");
    tmp.image_start   = ptr_of("image_start");
    tmp.image_newline = ptr_of("image_newline");
    tmp.image_end     = ptr_of("image_end");
    if (!tmp.valid()) {
        return set_err(err_out, "vision weights binding incomplete");
    }
    tmp.d_slab = slab_guard.release();
    out = tmp;
    return true;
}

#endif // defined(__CUDACC__) || defined(DS41_USE_CUDART)

} // namespace ds41::vision
