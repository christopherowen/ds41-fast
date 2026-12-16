#include "ds41_kv_nvme_l2.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <iostream>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(cond)                                                                             \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond);              \
            ++g_failures;                                                                       \
        }                                                                                       \
    } while (0)

#define CHECK_EQ(a, b)                                                                          \
    do {                                                                                        \
        const auto _va = (a);                                                                   \
        const auto _vb = (b);                                                                   \
        if (!(_va == _vb)) {                                                                    \
            std::fprintf(stderr, "FAIL [%s:%d]: %s == %s\n", __FILE__, __LINE__, #a, #b);       \
            ++g_failures;                                                                       \
        }                                                                                       \
    } while (0)

void remove_tree_recursive(const std::string& path) {
    struct stat st{};
    if (::lstat(path.c_str(), &st) != 0) return;
    if (S_ISDIR(st.st_mode) && !S_ISLNK(st.st_mode)) {
        DIR* dir = ::opendir(path.c_str());
        if (dir) {
            struct dirent* ent = nullptr;
            while ((ent = ::readdir(dir)) != nullptr) {
                const std::string name(ent->d_name);
                if (name == "." || name == "..") continue;
                remove_tree_recursive(path + "/" + name);
            }
            ::closedir(dir);
        }
        (void)::rmdir(path.c_str());
    } else {
        (void)::unlink(path.c_str());
    }
}

class TempDir {
public:
    explicit TempDir(const char* prefix = "ds41_kv_l2_test_") {
        std::string tmpl = std::string("/tmp/") + prefix + "XXXXXX";
        std::vector<char> buf(tmpl.begin(), tmpl.end());
        buf.push_back('\0');
        char* res = ::mkdtemp(buf.data());
        CHECK(res != nullptr);
        if (res != nullptr) {
            path_ = res;
            (void)::chmod(path_.c_str(), 0700);
        }
    }
    ~TempDir() {
        if (!path_.empty()) {
            remove_tree_recursive(path_);
        }
    }
    TempDir(const TempDir&) = delete;
    TempDir& operator=(const TempDir&) = delete;

    const std::string& path() const noexcept { return path_; }

private:
    std::string path_;
};

uint64_t splitmix64(uint64_t& s) noexcept {
    uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

void fill_deterministic_bytes(std::vector<uint8_t>& buf, uint64_t seed) {
    uint64_t s = seed;
    size_t i = 0;
    while (i + 8 <= buf.size()) {
        const uint64_t v = splitmix64(s);
        std::memcpy(buf.data() + i, &v, 8);
        i += 8;
    }
    if (i < buf.size()) {
        const uint64_t v = splitmix64(s);
        std::memcpy(buf.data() + i, &v, buf.size() - i);
    }
}

ds41::kv_l2::KeyContext make_default_ctx(uint32_t rank = 0u) {
    ds41::kv_l2::KeyContext ctx;
    for (size_t i = 0; i < 32; ++i) {
        ctx.pack_manifest_sha256[i] = static_cast<uint8_t>(0xA0u + i);
    }
    ctx.rank            = rank;
    ctx.world_size      = 4u;
    ctx.page_tokens     = ds41::kv_l2::kDefaultPageTokens; // 128
    ctx.kv_layout_flags = ds41::kv_l2::kDefaultKvLayoutFlags;
    ctx.namespace_id    = 0ULL;
    return ctx;
}

std::vector<int32_t> make_tokens(size_t num_pages, uint32_t page_tokens, int32_t base_id = 100) {
    std::vector<int32_t> toks(num_pages * page_tokens);
    for (size_t i = 0; i < toks.size(); ++i) {
        toks[i] = base_id + static_cast<int32_t>((i * 2654435761ULL) % 129000ULL);
    }
    return toks;
}

ds41::kv_l2::PagePayload make_canonical_payload(uint64_t seed, size_t swa_meta_bytes = 0u) {
    ds41::kv_l2::PagePayload p;
    p.mla_kv.resize(static_cast<size_t>(ds41::kv_l2::kCanonicalMlaKvBytes));     // 92,160 B
    p.indexer.resize(static_cast<size_t>(ds41::kv_l2::kCanonicalIndexerBytes));  // 21,760 B
    p.swa_meta.resize(swa_meta_bytes);
    fill_deterministic_bytes(p.mla_kv, seed ^ 0x1111111111111111ULL);
    fill_deterministic_bytes(p.indexer, seed ^ 0x2222222222222222ULL);
    if (swa_meta_bytes > 0u) {
        fill_deterministic_bytes(p.swa_meta, seed ^ 0x3333333333333333ULL);
    }
    return p;
}

bool flip_file_byte(const std::string& path, uint64_t offset) {
    const int fd = ::open(path.c_str(), O_RDWR);
    if (fd < 0) return false;
    uint8_t b = 0u;
    const ssize_t r = ::pread(fd, &b, 1u, static_cast<off_t>(offset));
    if (r != 1) {
        ::close(fd);
        return false;
    }
    b ^= 0x01u;
    const ssize_t w = ::pwrite(fd, &b, 1u, static_cast<off_t>(offset));
    ::close(fd);
    return w == 1;
}

// ============================================================================
// Test 0: Cryptographic Primitives (NIST SHA-256 + iSCSI CRC32C HW==SW Parity)
// ============================================================================
void test_crypto_primitives() {
    using namespace ds41::kv_l2;

    // Official NIST FIPS 180-4 SHA-256 test vectors
    {
        const auto d_empty = sha256_bytes("", 0);
        CHECK_EQ(page_key_to_hex(d_empty),
                 std::string("e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"));

        const char* abc = "abc";
        const auto d_abc = sha256_bytes(abc, 3);
        CHECK_EQ(page_key_to_hex(d_abc),
                 std::string("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"));

        const char* long_vec = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
        const auto d_long = sha256_bytes(long_vec, std::strlen(long_vec));
        CHECK_EQ(page_key_to_hex(d_long),
                 std::string("248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"));
    }

    // Verify ARM64 HW SHA-256 compression matches pure scalar compression bit-for-bit
    {
        std::vector<uint8_t> block(64u * 17u);
        fill_deterministic_bytes(block, 0xCAFEBABE12345678ULL);
        uint32_t st_sw[8] = {
            0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
            0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
        };
        uint32_t st_hw[8];
        std::memcpy(st_hw, st_sw, sizeof(st_sw));
        for (size_t i = 0; i < 17; ++i) {
            Sha256::compress_scalar(st_sw, block.data() + i * 64u);
            Sha256::compress(st_hw, block.data() + i * 64u);
        }
        CHECK_EQ(std::memcmp(st_sw, st_hw, sizeof(st_sw)), 0);
    }

    // Official iSCSI Castagnoli CRC32C check value for "123456789" == 0xE3069283
    {
        const char* digits = "123456789";
        const uint32_t c_sw = detail::crc32c_sw_update(0u, reinterpret_cast<const uint8_t*>(digits), 9u);
        const uint32_t c_fn = crc32c(digits, 9u);
        CHECK_EQ(c_sw, 0xE3069283u);
        CHECK_EQ(c_fn, 0xE3069283u);

        // Verify HW == SW CRC32C across varied alignments and lengths 0..257
        std::vector<uint8_t> buf(512u);
        fill_deterministic_bytes(buf, 0xDEADBEEF99887766ULL);
        for (size_t off = 0; off < 8; ++off) {
            for (size_t len = 0; len <= 257; ++len) {
                const uint32_t sw = detail::crc32c_sw_update(0u, buf.data() + off, len);
                const uint32_t hw = crc32c(buf.data() + off, len);
                CHECK_EQ(sw, hw);
            }
        }
    }

    std::printf("[PASS] Test 0: Cryptographic primitives (NIST SHA-256 + CRC32C HW==SW parity)\n");
}

// ============================================================================
// Test 1: Bit-exact roundtrip (0 bit diffs) across multi-page prefixes (1..64)
// ============================================================================
void test_bit_exact_roundtrip() {
    using namespace ds41::kv_l2;

    const StorageMode modes[2] = {StorageMode::PerPage, StorageMode::PackedSegment};
    const size_t page_counts[4] = {1u, 3u, 16u, 64u};

    for (StorageMode mode : modes) {
        TempDir tmp("ds41_t1_");
        Config cfg;
        cfg.dir          = tmp.path();
        cfg.max_bytes    = 256ULL * 1024ULL * 1024ULL;
        cfg.storage_mode = mode;

        NvmeKvL2Store store;
        std::string err;
        CHECK(store.open(cfg, &err));
        const KeyContext ctx = make_default_ctx(0u);

        for (size_t np : page_counts) {
            const auto toks = make_tokens(np, ctx.page_tokens, static_cast<int32_t>(1000 + np * 31));
            std::vector<PagePayload> payloads;
            payloads.reserve(np);
            for (size_t p = 0; p < np; ++p) {
                const size_t swa_sz = (p + 1 == np) ? 256u : 0u; // Include SWA metadata on tail page
                payloads.push_back(make_canonical_payload(0x10000ULL * np + p, swa_sz));
            }

            const auto wres = store.write_prefix_pages(ctx, toks.data(), toks.size(), payloads, &err);
            CHECK(wres.ok);
            CHECK_EQ(wres.total_pages, static_cast<uint32_t>(np));
            CHECK_EQ(wres.written_pages, static_cast<uint32_t>(np));
            CHECK_EQ(wres.skipped_existing, 0u);

            // Second write of identical prefix deduplicates cleanly
            const auto wres2 = store.write_prefix_pages(ctx, toks.data(), toks.size(), payloads, &err);
            CHECK(wres2.ok);
            CHECK_EQ(wres2.written_pages, 0u);
            CHECK_EQ(wres2.skipped_existing, static_cast<uint32_t>(np));

            // Read back and verify 0-bit-diff exact equality across MLA + CSA2 + SWA
            const auto rres = store.read_prefix_pages(ctx, toks.data(), toks.size(), UINT32_MAX, &err);
            CHECK_EQ(rres.stop_status, ReadStatus::Ok);
            CHECK_EQ(rres.hit_pages, static_cast<uint32_t>(np));
            CHECK_EQ(rres.pages.size(), np);
            for (size_t p = 0; p < np; ++p) {
                CHECK(rres.pages[p] == payloads[p]);
                CHECK_EQ(rres.page_keys[p], wres.page_keys[p]);
            }
        }

        const Stats st = store.stats();
        CHECK(st.hit_pages == (1u + 3u + 16u + 64u));
        CHECK(st.corrupt_pages == 0u);
        CHECK(st.bytes_read > 0u);
        CHECK(st.bytes_written > 0u);
        store.close();
    }

    std::printf("[PASS] Test 1: Bit-exact roundtrip (0 bit diffs, 1..64 pages, PerPage & PackedSegment)\n");
}

// ============================================================================
// Test 2: Cryptographic Lineage Invalidation (0-ULP Fail-Closed)
// ============================================================================
void test_cryptographic_lineage_invalidation() {
    using namespace ds41::kv_l2;

    TempDir tmp("ds41_t2_");
    Config cfg;
    cfg.dir       = tmp.path();
    cfg.max_bytes = 64ULL * 1024ULL * 1024ULL;

    NvmeKvL2Store store;
    CHECK(store.open(cfg));

    constexpr size_t kPages = 12u;
    const KeyContext ctx = make_default_ctx(0u);
    const auto toks = make_tokens(kPages, ctx.page_tokens, 5000);
    std::vector<PagePayload> payloads;
    for (size_t p = 0; p < kPages; ++p) {
        payloads.push_back(make_canonical_payload(0x2000ULL + p));
    }

    const auto wres = store.write_prefix_pages(ctx, toks.data(), toks.size(), payloads);
    CHECK(wres.ok);
    CHECK_EQ(wres.written_pages, static_cast<uint32_t>(kPages));

    // 2A: Flip 1 token at page 0 -> pages 0..N MUST ALL miss!
    {
        auto toks_flip0 = toks;
        toks_flip0[17] ^= 1;
        const auto keys_orig  = compute_prefix_keys(ctx, toks.data(), toks.size());
        const auto keys_flip0 = compute_prefix_keys(ctx, toks_flip0.data(), toks_flip0.size());
        for (size_t p = 0; p < kPages; ++p) {
            CHECK(keys_orig[p] != keys_flip0[p]);
            CHECK(!store.contains(keys_flip0[p]));
        }
        const auto rres = store.read_prefix_pages(ctx, toks_flip0.data(), toks_flip0.size());
        CHECK_EQ(rres.hit_pages, 0u);
        CHECK_EQ(rres.stop_status, ReadStatus::Miss);
    }

    // 2B: Flip 1 token at page 5 -> pages 0..4 hit bit-exact, pages 5..11 ALL miss!
    {
        auto toks_flip5 = toks;
        toks_flip5[5u * ctx.page_tokens + 63u] += 1;
        const auto rres = store.read_prefix_pages(ctx, toks_flip5.data(), toks_flip5.size());
        CHECK_EQ(rres.hit_pages, 5u);
        CHECK_EQ(rres.stop_status, ReadStatus::Miss);
        for (size_t p = 0; p < 5u; ++p) {
            CHECK(rres.pages[p] == payloads[p]);
        }
        const auto keys_flip5 = compute_prefix_keys(ctx, toks_flip5.data(), toks_flip5.size());
        for (size_t p = 5u; p < kPages; ++p) {
            CHECK(!store.contains(keys_flip5[p]));
        }
    }

    // 2C: Flip 1 bit of pack_manifest_sha256 -> total miss!
    {
        KeyContext ctx_bad_pack = ctx;
        ctx_bad_pack.pack_manifest_sha256[31] ^= 0x01u;
        const auto rres = store.read_prefix_pages(ctx_bad_pack, toks.data(), toks.size());
        CHECK_EQ(rres.hit_pages, 0u);
        CHECK_EQ(rres.stop_status, ReadStatus::Miss);
    }

    // 2D: Change rank (0 -> 1), world_size (4 -> 2), kv_layout_flags, namespace_id -> ALL miss!
    {
        KeyContext ctx_rank1 = ctx;
        ctx_rank1.rank = 1u;
        CHECK_EQ(store.read_prefix_pages(ctx_rank1, toks.data(), toks.size()).hit_pages, 0u);

        KeyContext ctx_ws2 = ctx;
        ctx_ws2.world_size = 2u;
        CHECK_EQ(store.read_prefix_pages(ctx_ws2, toks.data(), toks.size()).hit_pages, 0u);

        KeyContext ctx_flags = ctx;
        ctx_flags.kv_layout_flags |= KV_LAYOUT_SWA_RING_META;
        CHECK_EQ(store.read_prefix_pages(ctx_flags, toks.data(), toks.size()).hit_pages, 0u);

        KeyContext ctx_ns = ctx;
        ctx_ns.namespace_id = 0x123456789ABCDEF0ULL; // e.g., GLP namespace isolation
        CHECK_EQ(store.read_prefix_pages(ctx_ns, toks.data(), toks.size()).hit_pages, 0u);
    }

    // 2E: Direct read_page with mismatched context against a stored key fails closed with ContextMismatch
    {
        KeyContext ctx_wrong = ctx;
        ctx_wrong.rank = 3u;
        PagePayload out;
        const ReadStatus st = store.read_page(ctx_wrong, wres.page_keys[0], kRootPageKey, out);
        CHECK_EQ(st, ReadStatus::ContextMismatch);
    }

    store.close();
    std::printf("[PASS] Test 2: Cryptographic lineage invalidation (token/pack/rank/world/flags/ns)\n");
}

// ============================================================================
// Test 3: Fail-Closed Corruption Detection (Truncate, Payload Flip, Header Flip)
// ============================================================================
void test_corruption_detection() {
    using namespace ds41::kv_l2;

    // 3A: PerPage mode corruption tests
    {
        TempDir tmp("ds41_t3_perpage_");
        Config cfg;
        cfg.dir          = tmp.path();
        cfg.max_bytes    = 64ULL * 1024ULL * 1024ULL;
        cfg.storage_mode = StorageMode::PerPage;

        NvmeKvL2Store store;
        CHECK(store.open(cfg));

        const KeyContext ctx = make_default_ctx(0u);
        const auto toks = make_tokens(6u, ctx.page_tokens, 9000);
        std::vector<PagePayload> payloads;
        for (size_t p = 0; p < 6u; ++p) {
            payloads.push_back(make_canonical_payload(0x3000ULL + p, 128u));
        }
        const auto wres = store.write_prefix_pages(ctx, toks.data(), toks.size(), payloads);
        CHECK(wres.ok);

        // (i) Truncate page 1 file mid-payload -> Truncated, counted, clean miss
        {
            const std::string p1 = store.page_file_path(wres.page_keys[1]);
            CHECK(::truncate(p1.c_str(), 1024) == 0);
            PagePayload out;
            const ReadStatus st = store.read_page(ctx, wres.page_keys[1], wres.page_keys[0], out);
            CHECK_EQ(st, ReadStatus::Truncated);
        }

        // (ii) Truncate page 2 file below header size -> Truncated, no crash
        {
            const std::string p2 = store.page_file_path(wres.page_keys[2]);
            CHECK(::truncate(p2.c_str(), 32) == 0);
            PagePayload out;
            const ReadStatus st = store.read_page(ctx, wres.page_keys[2], wres.page_keys[1], out);
            CHECK_EQ(st, ReadStatus::Truncated);
        }

        // (iii) Flip 1 byte in MLA payload of page 3 -> CorruptPayload
        {
            const std::string p3 = store.page_file_path(wres.page_keys[3]);
            CHECK(flip_file_byte(p3, sizeof(PageRecordHeader) + 4096u));
            PagePayload out;
            const ReadStatus st = store.read_page(ctx, wres.page_keys[3], wres.page_keys[2], out);
            CHECK_EQ(st, ReadStatus::CorruptPayload);
        }

        // (iv) Flip 1 byte in CSA2 Indexer payload of page 4 -> CorruptPayload
        {
            const std::string p4 = store.page_file_path(wres.page_keys[4]);
            CHECK(flip_file_byte(p4, sizeof(PageRecordHeader) + kCanonicalMlaKvBytes + 512u));
            PagePayload out;
            const ReadStatus st = store.read_page(ctx, wres.page_keys[4], wres.page_keys[3], out);
            CHECK_EQ(st, ReadStatus::CorruptPayload);
        }

        // (v) Flip 1 byte in PageRecordHeader of page 5 -> CorruptHeader
        {
            const std::string p5 = store.page_file_path(wres.page_keys[5]);
            CHECK(flip_file_byte(p5, 24u)); // Inside header fields
            PagePayload out;
            const ReadStatus st = store.read_page(ctx, wres.page_keys[5], wres.page_keys[4], out);
            CHECK_EQ(st, ReadStatus::CorruptHeader);
        }

        // Page 0 remained untouched and still verifies bit-exact!
        {
            PagePayload out0;
            CHECK_EQ(store.read_page(ctx, wres.page_keys[0], kRootPageKey, out0), ReadStatus::Ok);
            CHECK(out0 == payloads[0]);
        }

        // Prefix read stops cleanly at page 1 (which was evicted on corruption -> hit_pages == 1)
        {
            const auto rres = store.read_prefix_pages(ctx, toks.data(), toks.size());
            CHECK_EQ(rres.hit_pages, 1u);
            CHECK_EQ(rres.stop_status, ReadStatus::Miss);
        }

        const Stats st = store.stats();
        CHECK_EQ(st.corrupt_pages, 5u);
        CHECK_EQ(st.rejected_pages, 5u);
        store.close();
    }

    // 3B: PackedSegment mode corruption: flip 1 byte in page 4 inside contiguous segment
    //     -> pages 0..3 hit bit-exact, page 4 fails closed with CorruptPayload!
    {
        TempDir tmp("ds41_t3_seg_");
        Config cfg;
        cfg.dir          = tmp.path();
        cfg.max_bytes    = 64ULL * 1024ULL * 1024ULL;
        cfg.storage_mode = StorageMode::PackedSegment;

        NvmeKvL2Store store;
        CHECK(store.open(cfg));

        const KeyContext ctx = make_default_ctx(0u);
        const auto toks = make_tokens(8u, ctx.page_tokens, 12000);
        std::vector<PagePayload> payloads;
        for (size_t p = 0; p < 8u; ++p) {
            payloads.push_back(make_canonical_payload(0x4000ULL + p));
        }
        const auto wres = store.write_prefix_pages(ctx, toks.data(), toks.size(), payloads);
        CHECK(wres.ok);

        uint64_t off4 = 0, sz4 = 0;
        const std::string seg_path = store.entry_file_path(wres.page_keys[4], &off4, &sz4);
        CHECK(!seg_path.empty());
        CHECK(flip_file_byte(seg_path, off4 + sizeof(PageRecordHeader) + 777u));

        const auto rres = store.read_prefix_pages(ctx, toks.data(), toks.size());
        CHECK_EQ(rres.hit_pages, 4u);
        CHECK_EQ(rres.stop_status, ReadStatus::CorruptPayload);
        for (size_t p = 0; p < 4u; ++p) {
            CHECK(rres.pages[p] == payloads[p]);
        }
        CHECK_EQ(store.stats().corrupt_pages, 1u);
        store.close();
    }

    std::printf("[PASS] Test 3: Fail-closed corruption detection (truncate, payload flip, header flip)\n");
}

// ============================================================================
// Test 4: Bounded LRU Quota Eviction + Restart Reload Persistence + Env Config
// ============================================================================
void test_lru_quota_and_restart_persistence() {
    using namespace ds41::kv_l2;

    // 4A: Verify Config::from_env() reads DS41_KV_L2_* variables cleanly
    {
        ::setenv("DS41_KV_L2_DIR", "/tmp/ds41_env_probe", 1);
        ::setenv("DS41_KV_L2_MAX_GIB", "16", 1);
        ::setenv("DS41_KV_L2_ENABLE", "1", 1);
        ::setenv("DS41_KV_L2_ODIRECT", "0", 1);
        const Config ecfg = Config::from_env();
        CHECK_EQ(ecfg.dir, std::string("/tmp/ds41_env_probe"));
        CHECK_EQ(ecfg.max_bytes, 16ULL * kBytesPerGiB);
        CHECK_EQ(ecfg.enable, true);
        CHECK_EQ(ecfg.use_o_direct, false);
        ::unsetenv("DS41_KV_L2_DIR");
        ::unsetenv("DS41_KV_L2_MAX_GIB");
        ::unsetenv("DS41_KV_L2_ENABLE");
        ::unsetenv("DS41_KV_L2_ODIRECT");

        const Config dcfg = Config::from_env();
        CHECK_EQ(dcfg.enable, false);
        CHECK_EQ(dcfg.use_o_direct, true);
        CHECK_EQ(dcfg.max_bytes, 64ULL * kBytesPerGiB);
    }

    // 4B: Hard LRU quota eviction + touch promotion + close/reopen persistence
    {
        TempDir tmp("ds41_t4_lru_");
        // Each canonical 128-token page is 256 + 92160 + 21760 = 114176 B -> 4K rounded = 114,688 B (28 * 4 KiB)
        const uint64_t kRecBytes = 114688ULL;
        const uint64_t kMaxPages = 10ULL;

        Config cfg;
        cfg.dir          = tmp.path();
        cfg.max_bytes    = kMaxPages * kRecBytes;
        cfg.storage_mode = StorageMode::PerPage;

        const KeyContext ctx = make_default_ctx(0u);
        std::vector<std::vector<int32_t>> page_toks(24u);
        std::vector<PageKey> keys(24u);
        std::vector<PagePayload> payloads(24u);
        for (size_t i = 0; i < 24u; ++i) {
            page_toks[i] = make_tokens(1u, ctx.page_tokens, static_cast<int32_t>(30000 + i * 200));
            keys[i]      = compute_page_key(ctx, kRootPageKey, page_toks[i].data());
            payloads[i]  = make_canonical_payload(0x5000ULL + i);
        }

        {
            NvmeKvL2Store store;
            CHECK(store.open(cfg));

            // Insert pages 0..19 -> quota holds 10 pages, so 0..9 must be evicted, 10..19 survive
            for (size_t i = 0; i < 20u; ++i) {
                CHECK(store.write_page(ctx, keys[i], kRootPageKey, payloads[i]));
                CHECK(store.used_disk_bytes() <= cfg.max_bytes);
            }
            CHECK_EQ(store.cached_page_count(), static_cast<size_t>(kMaxPages));
            CHECK_EQ(store.stats().evictions, 10u);

            for (size_t i = 0; i < 10u; ++i) CHECK(!store.contains(keys[i]));
            for (size_t i = 10u; i < 20u; ++i) CHECK(store.contains(keys[i]));

            // Touch pages 10 and 11 (making them MRU so 12..15 become coldest!)
            PagePayload tmp_out;
            CHECK_EQ(store.read_page(ctx, keys[10], kRootPageKey, tmp_out), ReadStatus::Ok);
            CHECK(tmp_out == payloads[10]);
            CHECK_EQ(store.read_page(ctx, keys[11], kRootPageKey, tmp_out), ReadStatus::Ok);
            CHECK(tmp_out == payloads[11]);

            // Insert 4 new pages 20..23 -> must evict 12, 13, 14, 15 while keeping 10, 11, 16..19, 20..23!
            for (size_t i = 20u; i < 24u; ++i) {
                CHECK(store.write_page(ctx, keys[i], kRootPageKey, payloads[i]));
                CHECK(store.used_disk_bytes() <= cfg.max_bytes);
            }
            CHECK_EQ(store.cached_page_count(), static_cast<size_t>(kMaxPages));
            CHECK_EQ(store.stats().evictions, 14u);
            store.close();
        }

        // Reopen from same directory (simulating clean process restart)
        {
            NvmeKvL2Store reopened;
            CHECK(reopened.open(cfg));
            CHECK_EQ(reopened.cached_page_count(), static_cast<size_t>(kMaxPages));
            CHECK(reopened.used_disk_bytes() <= cfg.max_bytes);

            // Surviving hot pages MUST hit bit-exact: {10, 11, 16, 17, 18, 19, 20, 21, 22, 23}
            const size_t hot_ids[10]  = {10, 11, 16, 17, 18, 19, 20, 21, 22, 23};
            const size_t cold_ids[14] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 13, 14, 15};

            for (size_t id : hot_ids) {
                PagePayload out;
                CHECK_EQ(reopened.read_page(ctx, keys[id], kRootPageKey, out), ReadStatus::Ok);
                CHECK(out == payloads[id]);
            }
            for (size_t id : cold_ids) {
                PagePayload out;
                CHECK_EQ(reopened.read_page(ctx, keys[id], kRootPageKey, out), ReadStatus::Miss);
            }
            reopened.close();
        }

        // Crash recovery test: delete index.bin and reopen -> rebuilds cleanly from on-disk .kvp files!
        {
            CHECK(::unlink((tmp.path() + "/index.bin").c_str()) == 0);
            NvmeKvL2Store recovered;
            CHECK(recovered.open(cfg));
            CHECK_EQ(recovered.cached_page_count(), static_cast<size_t>(kMaxPages));
            PagePayload out;
            CHECK_EQ(recovered.read_page(ctx, keys[23], kRootPageKey, out), ReadStatus::Ok);
            CHECK(out == payloads[23]);
            recovered.close();
        }

        // Corrupt index.bin -> fails closed on index CRC and rebuilds cleanly from disk!
        {
            CHECK(flip_file_byte(tmp.path() + "/index.bin", 16u));
            NvmeKvL2Store recovered;
            CHECK(recovered.open(cfg));
            CHECK_EQ(recovered.cached_page_count(), static_cast<size_t>(kMaxPages));
            PagePayload out;
            CHECK_EQ(recovered.read_page(ctx, keys[10], kRootPageKey, out), ReadStatus::Ok);
            CHECK(out == payloads[10]);
            recovered.close();
        }
    }

    // 4C: PackedSegment quota eviction + restart reload persistence
    {
        TempDir tmp("ds41_t4_seg_");
        const uint64_t kRecBytes = 114688ULL;
        Config cfg;
        cfg.dir          = tmp.path();
        cfg.max_bytes    = 8ULL * kRecBytes; // Holds 2 segments of 4 pages each
        cfg.storage_mode = StorageMode::PackedSegment;

        const KeyContext ctx = make_default_ctx(0u);
        const auto tA = make_tokens(4u, ctx.page_tokens, 41000);
        const auto tB = make_tokens(4u, ctx.page_tokens, 42000);
        const auto tC = make_tokens(4u, ctx.page_tokens, 43000);
        std::vector<PagePayload> pA, pB, pC;
        for (size_t i = 0; i < 4u; ++i) {
            pA.push_back(make_canonical_payload(0x6100ULL + i));
            pB.push_back(make_canonical_payload(0x6200ULL + i));
            pC.push_back(make_canonical_payload(0x6300ULL + i));
        }

        {
            NvmeKvL2Store store;
            CHECK(store.open(cfg));
            CHECK(store.write_prefix_pages(ctx, tA.data(), tA.size(), pA).ok);
            CHECK(store.write_prefix_pages(ctx, tB.data(), tB.size(), pB).ok);
            CHECK_EQ(store.cached_page_count(), 8u);
            CHECK(store.used_disk_bytes() <= cfg.max_bytes);

            // Writing segment C (4 pages) MUST evict coldest segment A (4 pages)
            CHECK(store.write_prefix_pages(ctx, tC.data(), tC.size(), pC).ok);
            CHECK_EQ(store.cached_page_count(), 8u);
            CHECK(store.used_disk_bytes() <= cfg.max_bytes);
            CHECK_EQ(store.stats().evictions, 4u);
            store.close();
        }

        {
            NvmeKvL2Store reopened;
            CHECK(reopened.open(cfg));
            CHECK_EQ(reopened.cached_page_count(), 8u);
            CHECK_EQ(reopened.read_prefix_pages(ctx, tA.data(), tA.size()).hit_pages, 0u);
            const auto rB = reopened.read_prefix_pages(ctx, tB.data(), tB.size());
            const auto rC = reopened.read_prefix_pages(ctx, tC.data(), tC.size());
            CHECK_EQ(rB.hit_pages, 4u);
            CHECK_EQ(rC.hit_pages, 4u);
            for (size_t i = 0; i < 4u; ++i) {
                CHECK(rB.pages[i] == pB[i]);
                CHECK(rC.pages[i] == pC[i]);
            }
            reopened.close();
        }
    }

    std::printf("[PASS] Test 4: Bounded LRU quota eviction + restart reload + index rebuild + env config\n");
}

// ============================================================================
// Test 5: 4-Rank Lockstep Prefix Agreement Under Asymmetric Eviction/Corruption
// ============================================================================
void test_four_rank_lockstep_agreement() {
    using namespace ds41::kv_l2;

    // Pure unit checks on agree_lockstep_prefix_pages
    {
        const uint32_t sym[4] = {16u, 16u, 16u, 16u};
        CHECK_EQ(agree_lockstep_prefix_pages(sym, 4), 16u);

        const uint32_t asym[4] = {16u, 16u, 7u, 16u};
        CHECK_EQ(agree_lockstep_prefix_pages(asym, 4), 7u);
        const auto det = agree_lockstep_prefix_detailed(asym, 4);
        CHECK_EQ(det.agreed_pages, 7u);
        CHECK_EQ(det.max_rank_pages, 16u);
        CHECK_EQ(det.limiting_rank, 2);
        CHECK(det.had_asymmetry);

        const uint32_t zero_r0[4] = {0u, 12u, 12u, 12u};
        CHECK_EQ(agree_lockstep_prefix_pages(zero_r0, 4), 0u);

        // Fail-closed invalid inputs
        CHECK_EQ(agree_lockstep_prefix_pages(nullptr, 4), 0u);
        CHECK_EQ(agree_lockstep_prefix_pages(sym, 0), 0u);
        CHECK_EQ(agree_lockstep_prefix_pages(sym, -1), 0u);
    }

    // End-to-end 4-rank simulation with independent NVMe stores per rank
    {
        TempDir d0("ds41_t5_r0_"), d1("ds41_t5_r1_"), d2("ds41_t5_r2_"), d3("ds41_t5_r3_");
        const std::string dirs[4] = {d0.path(), d1.path(), d2.path(), d3.path()};

        NvmeKvL2Store stores[4];
        KeyContext    ctxs[4];
        constexpr size_t kPages = 16u;
        const auto toks = make_tokens(kPages, kDefaultPageTokens, 77777);

        std::vector<PagePayload> expected[4];
        PrefixWriteResult wres[4];

        for (int r = 0; r < 4; ++r) {
            Config cfg;
            cfg.dir       = dirs[r];
            cfg.max_bytes = 64ULL * 1024ULL * 1024ULL;
            CHECK(stores[r].open(cfg));
            ctxs[r] = make_default_ctx(static_cast<uint32_t>(r));
            expected[r].reserve(kPages);
            for (size_t p = 0; p < kPages; ++p) {
                expected[r].push_back(make_canonical_payload(0x900000ULL * static_cast<uint64_t>(r + 1) + p));
            }
            wres[r] = stores[r].write_prefix_pages(ctxs[r], toks.data(), toks.size(), expected[r]);
            CHECK(wres[r].ok);
            CHECK_EQ(wres[r].written_pages, static_cast<uint32_t>(kPages));
        }

        // Case A: Asymmetric corruption on rank 2 at page 7 -> cluster MUST agree on 7 pages!
        {
            const std::string r2_p7 = stores[2].page_file_path(wres[2].page_keys[7]);
            CHECK(flip_file_byte(r2_p7, sizeof(PageRecordHeader) + 333u));

            PrefixReadResult rres[4];
            uint32_t rank_hits[4] = {};
            for (int r = 0; r < 4; ++r) {
                rres[r]      = stores[r].read_prefix_pages(ctxs[r], toks.data(), toks.size());
                rank_hits[r] = rres[r].hit_pages;
            }
            CHECK_EQ(rank_hits[0], 16u);
            CHECK_EQ(rank_hits[1], 16u);
            CHECK_EQ(rank_hits[2], 7u);
            CHECK_EQ(rank_hits[3], 16u);
            CHECK_EQ(rres[2].stop_status, ReadStatus::CorruptPayload);

            const uint32_t agreed = agree_lockstep_prefix_pages(rank_hits, 4);
            CHECK_EQ(agreed, 7u);

            // Every rank trims to [0..agreed) and matches its exact rank-local KV state
            for (int r = 0; r < 4; ++r) {
                CHECK(rres[r].pages.size() >= agreed);
                for (uint32_t p = 0; p < agreed; ++p) {
                    CHECK(rres[r].pages[p] == expected[r][p]);
                }
            }
        }

        // Case B: Asymmetric eviction on rank 3 at page 4 -> cluster now agrees on 4 pages!
        {
            CHECK(stores[3].evict_page(wres[3].page_keys[4]));

            uint32_t rank_hits[4] = {};
            for (int r = 0; r < 4; ++r) {
                rank_hits[r] = stores[r].read_prefix_pages(ctxs[r], toks.data(), toks.size()).hit_pages;
            }
            CHECK_EQ(rank_hits[0], 16u);
            CHECK_EQ(rank_hits[1], 16u);
            CHECK_EQ(rank_hits[2], 7u);
            CHECK_EQ(rank_hits[3], 4u);
            CHECK_EQ(agree_lockstep_prefix_pages(rank_hits, 4), 4u);
        }

        for (int r = 0; r < 4; ++r) stores[r].close();
    }

    std::printf("[PASS] Test 5: 4-rank lockstep prefix agreement under asymmetric corruption & eviction\n");
}

// ============================================================================
// Test 6: Security Checks & Sequential Throughput Measurement (64K Context)
// ============================================================================
void test_security_and_throughput() {
    using namespace ds41::kv_l2;

    // 6A: Security checks
    {
        TempDir base("ds41_t6_sec_");

        // Reject symlink directory
        const std::string real_dir = base.path() + "/real_dir";
        const std::string link_dir = base.path() + "/link_dir";
        CHECK(::mkdir(real_dir.c_str(), 0700) == 0);
        CHECK(::symlink(real_dir.c_str(), link_dir.c_str()) == 0);

        {
            NvmeKvL2Store s;
            Config cfg;
            cfg.dir = link_dir;
            std::string err;
            CHECK(!s.open(cfg, &err));
            CHECK(!err.empty());
        }

        // Reject group/world-accessible directory (mode 0755)
        const std::string wide_dir = base.path() + "/wide_0755";
        CHECK(::mkdir(wide_dir.c_str(), 0755) == 0);
        CHECK(::chmod(wide_dir.c_str(), 0755) == 0);
        {
            NvmeKvL2Store s;
            Config cfg;
            cfg.dir = wide_dir;
            std::string err;
            CHECK(!s.open(cfg, &err));
            CHECK(!err.empty());
        }

        // Reject path traversal
        {
            NvmeKvL2Store s;
            Config cfg;
            cfg.dir = base.path() + "/../escape_dir";
            std::string err;
            CHECK(!s.open(cfg, &err));
        }

        // Reject symlinked page file inside valid store (O_NOFOLLOW)
        {
            const std::string good_dir = base.path() + "/good_0700";
            NvmeKvL2Store s;
            Config cfg;
            cfg.dir = good_dir;
            CHECK(s.open(cfg));
            const KeyContext ctx = make_default_ctx(0u);
            const auto toks = make_tokens(1u, ctx.page_tokens, 4242);
            const auto payload = make_canonical_payload(0xABCDULL);
            const PageKey key = compute_page_key(ctx, kRootPageKey, toks.data());
            CHECK(s.write_page(ctx, key, kRootPageKey, payload));

            const std::string ppath = s.page_file_path(key);
            const std::string moved = base.path() + "/decoy.kvp";
            CHECK(::rename(ppath.c_str(), moved.c_str()) == 0);
            CHECK(::symlink(moved.c_str(), ppath.c_str()) == 0);

            PagePayload out;
            const ReadStatus st = s.read_page(ctx, key, kRootPageKey, out);
            CHECK(st != ReadStatus::Ok);
            s.close();
        }
    }

    // 6B: Sequential Throughput Benchmark (64K Context = 512 canonical 128-tok pages = ~58.7 MiB/rank)
    {
        constexpr size_t kNumPages64K = 512u; // 512 * 128 = 65,536 tokens
        const KeyContext ctx = make_default_ctx(0u);
        const auto toks = make_tokens(kNumPages64K, ctx.page_tokens, 100000);
        std::vector<PagePayload> payloads;
        payloads.reserve(kNumPages64K);
        for (size_t p = 0; p < kNumPages64K; ++p) {
            payloads.push_back(make_canonical_payload(0x77770000ULL + p));
        }

        const struct {
            StorageMode mode;
            const char* name;
        } bench_modes[2] = {
            {StorageMode::PerPage,       "PerPage"},
            {StorageMode::PackedSegment, "PackedSegment"},
        };

        for (const auto& bm : bench_modes) {
            TempDir tmp("ds41_t6_bench_");
            Config cfg;
            cfg.dir          = tmp.path();
            cfg.max_bytes    = 512ULL * 1024ULL * 1024ULL;
            cfg.storage_mode = bm.mode;

            NvmeKvL2Store store;
            CHECK(store.open(cfg));

            const auto tw0 = std::chrono::steady_clock::now();
            const auto wres = store.write_prefix_pages(ctx, toks.data(), toks.size(), payloads);
            const auto tw1 = std::chrono::steady_clock::now();
            CHECK(wres.ok);
            CHECK_EQ(wres.written_pages, static_cast<uint32_t>(kNumPages64K));

            const auto tr0 = std::chrono::steady_clock::now();
            const auto rres = store.read_prefix_pages(ctx, toks.data(), toks.size());
            const auto tr1 = std::chrono::steady_clock::now();
            CHECK_EQ(rres.hit_pages, static_cast<uint32_t>(kNumPages64K));
            CHECK_EQ(rres.stop_status, ReadStatus::Ok);
            // Spot-check first, middle, last page bit-exact
            CHECK(rres.pages[0] == payloads[0]);
            CHECK(rres.pages[kNumPages64K / 2u] == payloads[kNumPages64K / 2u]);
            CHECK(rres.pages[kNumPages64K - 1u] == payloads[kNumPages64K - 1u]);

            const Stats st = store.stats();
            const double write_ms = std::chrono::duration<double, std::milli>(tw1 - tw0).count();
            const double read_ms  = std::chrono::duration<double, std::milli>(tr1 - tr0).count();
            const double mib      = static_cast<double>(st.disk_bytes_read) / (1024.0 * 1024.0);
            const double eff_toks = (65536.0 / (read_ms * 1e-3));

            std::printf("  [BENCH %-13s] 64K ctx (%zu pages, %.2f MiB): "
                        "write=%.2f ms (%.1f MiB/s, stats=%.1f MiB/s), "
                        "read+CRC32C+SHA256=%.2f ms (%.1f MiB/s, stats=%.1f MiB/s, eff=%.0f tok/s)\n",
                        bm.name, kNumPages64K, mib,
                        write_ms, mib / (write_ms * 1e-3), st.write_mb_per_s(),
                        read_ms, mib / (read_ms * 1e-3), st.read_mb_per_s(), eff_toks);
            CHECK(st.read_mb_per_s() > 0.0);
            CHECK(st.write_mb_per_s() > 0.0);
            store.close();
        }
    }

    std::printf("[PASS] Test 6: Security checks & 64K sequential throughput measurement\n");
}

} // namespace

int main() {
    std::printf("=== ds41-fast Pass 16A: Persistent NVMe L2 Prefix KV-Cache Host Verification ===\n");
    test_crypto_primitives();
    test_bit_exact_roundtrip();
    test_cryptographic_lineage_invalidation();
    test_corruption_detection();
    test_lru_quota_and_restart_persistence();
    test_four_rank_lockstep_agreement();
    test_security_and_throughput();

    if (g_failures != 0) {
        std::fprintf(stderr, "FAILED with %d error(s)\n", g_failures);
        return 1;
    }
    std::printf("=== ALL 7 TEST SUITES PASSED (0 failures, 0-ULP bit-exact) ===\n");
    return 0;
}
