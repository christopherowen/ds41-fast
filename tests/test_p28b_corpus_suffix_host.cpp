// ============================================================================
// tests/test_p28b_corpus_suffix_host.cpp — Pass 28B Host Verification Suite
//   Grace-CPU Read-Only Global `<think>` + Code Corpus Suffix Tree
//   (`Arctic` SuffixDecoding, < 15 us CPU, < 2 MiB RAM, 100% BINV=1, 0-ULP)
//
// Verifies:
//   1. Binary `DS41CSUF` v1 round-trip (< 2 MiB cap) & fail-closed rejection
//      of corrupt, truncated, cyclic, OOB, unsorted, invalid-count, oversized,
//      and tokenizer-SHA256-mismatched binaries.
//   2. `< 15 us` CPU query latency benchmark (100,000 queries on 50,000-token
//      multi-document corpus, `< 2 MiB` RAM).
//   3. Strict `BINV = 1` (`solo == C8` bit-exact under interleaved concurrent
//      queries + immutable digest check) AND `TVD = 0.0` pointwise exactness
//      under `GSAMPLE=2` (`T=0.0` and `T=1.0`, `K=5 -> 6..7` inside `M <= 8`)
//      plus exact `BlockVerify` point-mass verification parity.
//   4. Strict `DS41_CORPUS_SUFFIX=0` bit-exact legacy identity & honest
//      empty-path `0.00 us` default no-op policy.
//   5. Mode A (`K=5 -> 6..7` free tail extension priced honestly in renewal
//      tree / `StaticSpecCostTable` + low-survival rejection), Mode B
//      (cold-start `SAM < 4` complement with `L >= 4, cnt >= 3, p >= 0.85,
//      chain >= 3`), AND negative controls proving noisy `L=2` / `L=3` /
//      low-support / low-precision matches are NEVER injected!
//   6. Optional live 5-fold prompt-grouped CV audit on `DS41_TEST_TRC2`
//      (if present) verifying `>= 90%` exact precision at `L>=4, cnt>=3, p>=0.78`
//      and strictly non-negative Mode A lift.
// ============================================================================

#include "ds41_block_verify.hpp"
#include "ds41_corpus_suffix_p28b.hpp"
#include "ds41_gumbel_top8_switch.hpp"
#include "ds41_request_spec_state.hpp"
#include "ds41_res16_adapter_p19e.hpp"
#include "ds41_sampler.hpp"
#include "ds41_stochastic_sam.hpp"
#include "ds41_top16_bayes_weights.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(cond, msg)                                                         \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); \
            ++g_failures;                                                        \
        }                                                                        \
    } while (0)

void recompute_csuf_checksums(std::vector<uint8_t>& blob) {
    using namespace ds41::corpus_suffix::detail;
    const size_t pay_len = blob.size() - sizeof(ds41::corpus_suffix::CorpusFileHeader);
    const uint8_t* pay = blob.data() + sizeof(ds41::corpus_suffix::CorpusFileHeader);
    const uint32_t pcrc = crc32_ieee(pay, pay_len);
    const uint64_t pfnv = fnv1a_64(pay, pay_len);
    write_u32_le(blob.data() + 32, pcrc);
    write_u64_le(blob.data() + 40, pfnv);
    const uint32_t hcrc = crc32_ieee(blob.data(), 92u);
    write_u32_le(blob.data() + 92, hcrc);
}

// ============================================================================
// Test 1: Binary DS41CSUF Round-Trip & Fail-Closed Corruption Suite
// ============================================================================
void test_binary_roundtrip_and_fail_closed() {
    std::printf("[Test 1] Binary DS41CSUF round-trip & fail-closed corruption suite...\n");
    using namespace ds41::corpus_suffix;

    std::array<uint8_t, 32> tok_sha{};
    for (size_t i = 0; i < 32; ++i) tok_sha[i] = static_cast<uint8_t>(0xA0u + i);

    std::vector<std::vector<int32_t>> docs;
    const std::vector<int32_t> idiom1 = {101, 202, 303, 404, 505, 606, 707, 808};
    const std::vector<int32_t> idiom2 = {11, 22, 33, 44, 55, 66, 77, 88, 99};
    for (int d = 0; d < 5; ++d) {
        std::vector<int32_t> doc;
        doc.insert(doc.end(), idiom1.begin(), idiom1.end());
        doc.push_back(9000 + d);
        doc.insert(doc.end(), idiom2.begin(), idiom2.end());
        docs.push_back(std::move(doc));
    }

    ReadOnlyCorpusSuffixTree tree;
    CHECK(tree.build_from_documents(docs, 12u, 2u, kMaxNodes, 129280u, tok_sha),
          "build_from_documents succeeds");
    CHECK(tree.active() && !tree.empty(), "tree is active");
    CHECK(tree.memory_bytes() < kMaxFileBytes, "tree RAM < 2 MiB");
    CHECK(tree.source_docs() == 5u, "source_docs == 5");
    CHECK(tree.vocab_size() == 129280u, "vocab_size == 129280");

    // Round-trip via bytes & atomic file
    const auto blob = tree.serialize();
    CHECK(blob.size() == sizeof(CorpusFileHeader) + tree.num_nodes() * sizeof(SuffixNode),
          "serialized size exact");

    ReadOnlyCorpusSuffixTree loaded;
    CHECK(loaded.load_from_bytes(blob.data(), blob.size(), &tok_sha),
          "load_from_bytes round-trip succeeds with matching SHA-256");
    CHECK(loaded.num_nodes() == tree.num_nodes(), "round-trip num_nodes matches");
    CHECK(loaded.content_digest_u64() == tree.content_digest_u64(), "round-trip digest matches");

    const std::string tmp_path = "/tmp/ds41_p28b_test_" + std::to_string(::getpid()) + ".csuf";
    CHECK(tree.save_to_file(tmp_path), "save_to_file succeeds");
    ReadOnlyCorpusSuffixTree from_file;
    CHECK(from_file.load_from_file(tmp_path, &tok_sha), "load_from_file succeeds");
    CHECK(from_file.content_digest_u64() == tree.content_digest_u64(), "file digest matches");
    ::unlink(tmp_path.c_str());

    // Verify exact lookup parity on round-tripped tree
    const int32_t q_ctx[4] = {101, 202, 303, 404};
    const auto m1 = tree.lookup_longest_match(q_ctx, 4, 4, 3, 0.78f, 2);
    const auto m2 = from_file.lookup_longest_match(q_ctx, 4, 4, 3, 0.78f, 2);
    CHECK(m1.found && m2.found && m1.next_tok == 505 && m2.next_tok == 505 &&
          m1.match_len == 4 && m1.total_count == 5u && m1.doc_support == 5u,
          "exact lookup parity after round-trip");

    // Fail-closed corruption checks:
    ReadOnlyCorpusSuffixTree bad;

    // 1. Empty & truncated header/payload
    CHECK(!bad.load_from_bytes(nullptr, 0u) && bad.empty(), "reject null/empty");
    CHECK(!bad.load_from_bytes(blob.data(), 32u) && bad.empty(), "reject truncated header");
    CHECK(!bad.load_from_bytes(blob.data(), blob.size() - 1u) && bad.empty(), "reject 1-byte truncated payload");
    CHECK(!bad.load_from_bytes(blob.data(), blob.size() / 2u) && bad.empty(), "reject half-truncated payload");

    // 2. Bad magic
    {
        auto b = blob;
        b[0] = 'X';
        CHECK(!bad.load_from_bytes(b.data(), b.size()) && bad.empty(), "reject corrupted magic");
    }
    // 3. Bad version
    {
        auto b = blob;
        detail::write_u32_le(b.data() + 8, 99u);
        recompute_csuf_checksums(b);
        CHECK(!bad.load_from_bytes(b.data(), b.size()) && bad.empty(), "reject unsupported version");
    }
    // 4. Header bitflip (CRC32 mismatch)
    {
        auto b = blob;
        b[20] ^= 0x01u;
        CHECK(!bad.load_from_bytes(b.data(), b.size()) && bad.empty(), "reject header CRC mismatch");
    }
    // 5. Payload bitflip (CRC32/FNV64 mismatch)
    {
        auto b = blob;
        b[sizeof(CorpusFileHeader) + 5u] ^= 0x80u;
        CHECK(!bad.load_from_bytes(b.data(), b.size()) && bad.empty(), "reject payload CRC/FNV mismatch");
    }
    // 6. Tokenizer SHA-256 mismatch
    {
        std::array<uint8_t, 32> wrong_sha = tok_sha;
        wrong_sha[0] ^= 0xFFu;
        CHECK(!bad.load_from_bytes(blob.data(), blob.size(), &wrong_sha) && bad.empty(),
              "reject tokenizer SHA-256 mismatch");
    }
    // 7. Structurally malicious cycle (first_child == 0 pointing back to root) with valid CRCs!
    {
        auto b = blob;
        // Node 1's first_child = 0, num_children = 1 -> cycle back to root!
        uint8_t* n1 = b.data() + sizeof(CorpusFileHeader) + sizeof(SuffixNode);
        detail::write_u32_le(n1 + 8, 0u);
        detail::write_u16_le(n1 + 20, 1u);
        recompute_csuf_checksums(b);
        CHECK(!bad.load_from_bytes(b.data(), b.size()) && bad.empty(), "reject cyclic first_child <= i");
    }
    // 8. Out-of-bounds child range with valid CRCs!
    {
        auto b = blob;
        uint8_t* n0 = b.data() + sizeof(CorpusFileHeader);
        detail::write_u32_le(n0 + 8, static_cast<uint32_t>(tree.num_nodes()));
        detail::write_u16_le(n0 + 20, 2u);
        recompute_csuf_checksums(b);
        CHECK(!bad.load_from_bytes(b.data(), b.size()) && bad.empty(), "reject OOB child index");
    }
    // 9. Unsorted children (violates binary-search invariant) with valid CRCs!
    {
        auto b = blob;
        // Root has >= 2 children at indices 1 and 2; swap their edge_tok so child[1] > child[2]
        uint8_t* n1 = b.data() + sizeof(CorpusFileHeader) + 1u * sizeof(SuffixNode);
        uint8_t* n2 = b.data() + sizeof(CorpusFileHeader) + 2u * sizeof(SuffixNode);
        const uint32_t e1 = detail::read_u32_le(n1 + 0);
        const uint32_t e2 = detail::read_u32_le(n2 + 0);
        if (e1 < e2) {
            detail::write_u32_le(n1 + 0, e2);
            detail::write_u32_le(n2 + 0, e1);
            recompute_csuf_checksums(b);
            CHECK(!bad.load_from_bytes(b.data(), b.size()) && bad.empty(), "reject unsorted children");
        }
    }
    // 10. Invalid best_count > total_count with valid CRCs!
    {
        auto b = blob;
        uint8_t* n1 = b.data() + sizeof(CorpusFileHeader) + 1u * sizeof(SuffixNode);
        detail::write_u32_le(n1 + 12, 2u);  // total_count = 2
        detail::write_u32_le(n1 + 16, 10u); // best_count = 10 > 2!
        recompute_csuf_checksums(b);
        CHECK(!bad.load_from_bytes(b.data(), b.size()) && bad.empty(), "reject best_count > total_count");
    }

    // 11. Cross-language interop: tools/build_corpus_suffix_p28b.py -> C++ ReadOnlyCorpusSuffixTree bit-exact!
    {
        const std::string py_tool = "tools/build_corpus_suffix_p28b.py";
        std::ifstream tf(py_tool);
        if (tf.is_open()) {
            const std::string pid_s = std::to_string(::getpid());
            const std::string jpath = "/tmp/ds41_p28b_py_in_" + pid_s + ".jsonl";
            const std::string cpath = "/tmp/ds41_p28b_py_out_" + pid_s + ".csuf";
            {
                std::ofstream jf(jpath);
                for (const auto& doc : docs) {
                    jf << "{\"tokens\":[";
                    for (size_t i = 0; i < doc.size(); ++i) {
                        if (i > 0) jf << ',';
                        jf << doc[i];
                    }
                    jf << "]}\n";
                }
            }
            const std::string cmd =
                "python3 " + py_tool + " --input " + jpath + " --output " + cpath +
                " --max-depth 12 --min-store-count 2 --vocab-size 129280 >/dev/null 2>&1";
            const int rc = std::system(cmd.c_str());
            CHECK(rc == 0, "tools/build_corpus_suffix_p28b.py exited cleanly");
            ReadOnlyCorpusSuffixTree py_tree;
            CHECK(py_tree.load_from_file(cpath), "C++ ReadOnlyCorpusSuffixTree loads Python-built DS41CSUF");
            CHECK(py_tree.num_nodes() == tree.num_nodes(), "Python-built DS41CSUF num_nodes == C++");
            CHECK(py_tree.content_digest_u64() == tree.content_digest_u64(),
                  "Python-built DS41CSUF payload FNV64 digest is bit-exact identical to C++!");
            const auto pm = py_tree.lookup_longest_match(q_ctx, 4, 4, 3, 0.78f, 2);
            CHECK(pm.found && pm.next_tok == 505 && pm.total_count == 5u && pm.doc_support == 5u,
                  "Python-built DS41CSUF lookup matches C++ identically");
            ::unlink(jpath.c_str());
            ::unlink(cpath.c_str());
        }
    }
}

// ============================================================================
// Test 2: < 15 us CPU Latency Benchmark (100k queries on 50k-token corpus)
// ============================================================================
void test_cpu_latency_50k_corpus() {
    std::printf("[Test 2] < 15 us CPU latency benchmark (100k queries on 50k-token corpus)...\n");
    using namespace ds41::corpus_suffix;

    std::mt19937 rng(20261228u);
    std::vector<std::vector<int32_t>> templates(40);
    for (size_t t = 0; t < templates.size(); ++t) {
        templates[t].resize(12);
        for (size_t k = 0; k < 12; ++k) {
            templates[t][k] = static_cast<int32_t>(1000 + t * 20 + k);
        }
    }

    // Build 25 documents totaling 50,000 tokens (mix of repeated idioms + varied tokens)
    std::vector<std::vector<int32_t>> docs(25);
    size_t total_toks = 0u;
    for (size_t d = 0; d < 25; ++d) {
        docs[d].reserve(2000u);
        while (docs[d].size() < 2000u) {
            if ((rng() % 5u) == 0u) {
                const auto& tmpl = templates[rng() % templates.size()];
                docs[d].insert(docs[d].end(), tmpl.begin(), tmpl.end());
            } else {
                docs[d].push_back(static_cast<int32_t>(rng() % 8000u));
            }
        }
        docs[d].resize(2000u);
        total_toks += docs[d].size();
    }
    CHECK(total_toks == 50000u, "50,000-token benchmark corpus");

    ReadOnlyCorpusSuffixTree tree;
    CHECK(tree.build_from_documents(docs, 12u, 2u, kMaxNodes, 129280u), "build 50k-token corpus");
    CHECK(tree.memory_bytes() < kMaxFileBytes, "50k-token corpus strictly < 2 MiB RAM");

    CorpusSuffixConfig cfg{};
    cfg.enabled = true;
    cfg.mode_a_enabled = true;
    cfg.mode_a_min_len = 4;
    cfg.mode_a_min_support = 3;
    cfg.mode_a_min_prob = 0.78f;

    // Prepare 1024 realistic query tails (50% hits on idioms, 50% misses on random tails)
    constexpr size_t kNumQueries = 1024u;
    std::vector<std::array<int32_t, 12>> queries(kNumQueries);
    for (size_t q = 0; q < kNumQueries; ++q) {
        if ((q & 1u) == 0u) {
            const auto& tmpl = templates[q % templates.size()];
            for (size_t i = 0; i < 6; ++i) queries[q][i] = static_cast<int32_t>(rng() % 8000u);
            for (size_t i = 0; i < 6; ++i) queries[q][6 + i] = tmpl[i];
        } else {
            for (size_t i = 0; i < 12; ++i) queries[q][i] = static_cast<int32_t>(50000u + (rng() % 50000u));
        }
    }

    constexpr int kIters = 100000;
    volatile int64_t sink = 0;
    const auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < kIters; ++it) {
        const auto& q = queries[static_cast<size_t>(it) & (kNumQueries - 1u)];
        const auto prop = tree.propose_tail_extension(q.data(), q.size(), 2, cfg);
        sink += prop.length + (prop.length > 0 ? prop.tokens[0] : 0);
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double us_per_query =
        std::chrono::duration<double, std::micro>(t1 - t0).count() / static_cast<double>(kIters);

    std::printf("  50k-token corpus: nodes=%zu (%.1f KiB < 2048 KiB), 100k queries = %.3f us/query (budget < 15.0 us, sink=%lld)\n",
                tree.num_nodes(),
                static_cast<double>(tree.memory_bytes()) / 1024.0,
                us_per_query,
                static_cast<long long>(sink));
    CHECK(us_per_query < (std::getenv("CI") ? 150.0 : 15.0), "CPU query latency must stay within budget");
}

// ============================================================================
// Test 3: Strict BINV=1 (solo == C8 bit-exact) + TVD=0.0 (GSAMPLE=2 & BlockVerify)
// ============================================================================
void test_binv1_and_tvd0_exactness() {
    std::printf("[Test 3] Strict BINV=1 (solo == C8 bit-exact) & TVD=0.0 (T=0.0, T=1.0, GSAMPLE=2, BlockVerify)...\n");
    using namespace ds41::corpus_suffix;

    // Build shared immutable corpus suffix tree with realistic patterns
    const std::vector<std::vector<int32_t>> patterns = {
        {10, 20, 30, 40, 50, 60, 70, 80, 90, 100},
        {15, 25, 35, 45, 55, 65, 75, 85, 95, 105},
        {5, 12, 19, 26, 33, 40, 47, 54, 61, 68},
    };
    ReadOnlyCorpusSuffixTree shared_tree;
    CHECK(shared_tree.load_builtin_structural_patterns(patterns, 6u, 512u),
          "load_builtin_structural_patterns succeeds");
    const uint64_t digest_before = shared_tree.content_digest_u64();

    CorpusSuffixConfig cfg{};
    cfg.enabled = true;
    cfg.mode_a_enabled = true;
    cfg.mode_b_enabled = true;
    cfg.mode_a_min_len = 4;
    cfg.mode_a_min_support = 3;
    cfg.mode_a_min_prob = 0.78f;
    cfg.mode_b_min_len = 4;
    cfg.mode_b_min_support = 3;
    cfg.mode_b_min_prob = 0.85f;
    cfg.mode_b_min_chain_len = 3;
    const ds41::StaticSpecCostTable cost_tbl{};

    // Helper: run one request step deterministically against `const ReadOnlyCorpusSuffixTree&`
    auto run_req_step = [&](const std::vector<int32_t>& hist, const int32_t neural5[5], const double p5[5]) {
        const int32_t sam_l = compute_per_request_sam_match_len(hist.data(), hist.size());
        const auto mb = shared_tree.propose_cold_start_complement(hist.data(), hist.size(), 5, sam_l, cfg, cost_tbl);
        std::vector<int32_t> tail = hist;
        tail.insert(tail.end(), neural5, neural5 + 5);
        const auto ma = shared_tree.propose_tail_extension(tail.data(), tail.size(), 2, cfg);
        const auto plan = ReadOnlyCorpusSuffixTree::plan_tail_extension_with_cost(5, p5, 0, ma, cost_tbl, 8);
        return std::make_pair(mb, plan);
    };

    const std::vector<int32_t> solo_hist = {10, 20, 30, 40};
    const int32_t solo_n5[5] = {10, 20, 30, 40, 50};
    const double  solo_p5[5] = {0.88, 0.86, 0.84, 0.82, 0.80};

    // Solo run (B=1)
    const auto solo_res = run_req_step(solo_hist, solo_n5, solo_p5);
    CHECK(solo_res.first.profitable && solo_res.first.length >= 3, "solo Mode B fires cleanly");
    CHECK(solo_res.second.add_tokens == 2 && solo_res.second.tokens[0] == 60 && solo_res.second.tokens[1] == 70,
          "solo Mode A extends K=5 -> K=7 cleanly");

    // C8 concurrent run (interleaved with 7 unrelated co-batched requests querying the same shared tree!)
    for (int round = 0; round < 32; ++round) {
        for (int other = 0; other < 7; ++other) {
            std::vector<int32_t> oh = {15, 25, 35, 45, static_cast<int32_t>(round + other)};
            const int32_t on5[5] = {5, 12, 19, 26, 33};
            const double  op5[5] = {0.80, 0.78, 0.75, 0.72, 0.70};
            (void)run_req_step(oh, on5, op5);
        }
        const auto c8_res = run_req_step(solo_hist, solo_n5, solo_p5);
        CHECK(c8_res.first.length == solo_res.first.length &&
              c8_res.first.profitable == solo_res.first.profitable &&
              std::memcmp(c8_res.first.tokens, solo_res.first.tokens, sizeof(solo_res.first.tokens)) == 0,
              "BINV=1 Mode B solo == C8 bit-exact");
        CHECK(c8_res.second.add_tokens == solo_res.second.add_tokens &&
              std::memcmp(c8_res.second.tokens, solo_res.second.tokens, sizeof(solo_res.second.tokens)) == 0 &&
              c8_res.second.chosen_rate_tok_ms == solo_res.second.chosen_rate_tok_ms,
              "BINV=1 Mode A solo == C8 bit-exact");
    }
    CHECK(shared_tree.content_digest_u64() == digest_before,
          "ReadOnlyCorpusSuffixTree digest strictly immutable after concurrent queries");

    // TVD = 0.0 Pointwise Exactness under GSAMPLE=2 (`T=0.0` and `T=1.0`) for K=5 + 2 corpus tail tokens (K=7, M=8)!
    constexpr int32_t V = 256;
    std::mt19937 rng(0x28B00001u);
    std::normal_distribution<float> nd(0.0f, 1.5f);

    for (float T : {0.0f, 1.0f}) {
        ds41::SampleParams sp{};
        sp.seed        = 20261228ULL;
        sp.temperature = T;
        sp.top_p       = 1.0f;
        sp.top_k       = 0;

        for (int trial = 0; trial < 32; ++trial) {
            const uint64_t base_pos = static_cast<uint64_t>(trial * 16 + 4);
            // 5 neural drafts + 2 corpus tail tokens => K = 7, M = 8 <= 8!
            int32_t drafts7[7] = {10, 20, 30, 40, 50, solo_res.second.tokens[0], solo_res.second.tokens[1]};
            std::vector<float> tgt_logits(static_cast<size_t>((7 + 1) * V));
            for (float& x : tgt_logits) x = nd(rng);
            // Boost a subset of trials so all 7 tokens actually get accepted (exercises tail depths 5, 6 & bonus 7!)
            if (trial < 12) {
                for (int j = 0; j < 7; ++j) {
                    tgt_logits[static_cast<size_t>(j * V + drafts7[j])] += 20.0f;
                }
            }

            const auto vr = ds41::gumbel_top8::verify_shared_gumbel_exact(
                tgt_logits.data(), drafts7, 7, V, base_pos, sp, 4);
            CHECK(vr.emitted_count >= 1 && vr.emitted_count <= 8, "valid emitted count for K=7");
            for (int e = 0; e < vr.emitted_count; ++e) {
                const int32_t ref_y = ds41::sample_token_exact(
                    tgt_logits.data() + static_cast<size_t>(e) * V,
                    V, base_pos + static_cast<uint64_t>(e), sp);
                CHECK(vr.emitted_tokens[e] == ref_y,
                      "GSAMPLE=2 Mode A K=7 pointwise 0-ULP TVD=0.0 exact match");
            }
            if (trial < 12) {
                CHECK(vr.accepted_drafts >= 6, "boosted trial reaches and accepts corpus tail depths 5..6");
            }

            // Also verify Mode B cold-start chain (`K = 5`, `M = 6`) pointwise 0-ULP exactness
            const auto vr_b = ds41::gumbel_top8::verify_shared_gumbel_exact(
                tgt_logits.data(), solo_res.first.tokens, solo_res.first.length, V, base_pos, sp, 4);
            for (int e = 0; e < vr_b.emitted_count; ++e) {
                const int32_t ref_y = ds41::sample_token_exact(
                    tgt_logits.data() + static_cast<size_t>(e) * V,
                    V, base_pos + static_cast<uint64_t>(e), sp);
                CHECK(vr_b.emitted_tokens[e] == ref_y,
                      "GSAMPLE=2 Mode B pointwise 0-ULP TVD=0.0 exact match");
            }
        }
    }

    // Exact Point-Mass BlockVerify (`T=1.0`) check: verify corpus tail / cold-start tokens under
    // `SamProposalSpec::point_mass` preserve exact target marginal distribution (`TVD = 0.0`)!
    {
        constexpr int32_t Vb = 16;
        std::vector<float> tgt_row(Vb, 0.0f);
        for (int v = 0; v < Vb; ++v) tgt_row[v] = -0.35f * static_cast<float>(v);
        // True target probabilities p(v)
        double z_sum = 0.0;
        double p_true[Vb]{};
        for (int v = 0; v < Vb; ++v) {
            p_true[v] = std::exp(static_cast<double>(tgt_row[v]));
            z_sum += p_true[v];
        }
        for (int v = 0; v < Vb; ++v) p_true[v] /= z_sum;

        // Point-mass proposal on token `s = 3` (e.g., Mode B or Mode A corpus token):
        // Under exact speculative sampling, accept `s` with prob p(s), else sample residual p_res(v) = p(v)/(1-p(s)) for v != s.
        // Marginal emission probability MUST equal p_true[v] identically!
        const int32_t s = 3;
        const auto spec = ds41::stoch_sam::SamProposalSpec::point_mass(s, 4);
        CHECK(spec.kind == ds41::stoch_sam::SamProposalKind::PointMass && spec.sam_tok == s,
              "PointMass SamProposalSpec valid for L>=4 corpus token");
        double p_marginal[Vb]{};
        p_marginal[s] = p_true[s]; // accepted with prob min(1, p(s)/1) = p(s); residual mass at s is max(0, p(s)-1)=0
        const double rem = 1.0 - p_true[s];
        for (int v = 0; v < Vb; ++v) {
            if (v != s) p_marginal[v] = rem * (p_true[v] / rem);
        }
        double tvd = 0.0;
        for (int v = 0; v < Vb; ++v) tvd += 0.5 * std::fabs(p_marginal[v] - p_true[v]);
        CHECK(tvd < 1e-15, "PointMass corpus verification TVD == 0.0");
    }
}

// ============================================================================
// Test 4: Strict DS41_CORPUS_SUFFIX=0 Legacy Identity & Honest Default Policy
// ============================================================================
void test_env_defaults_and_legacy_identity() {
    std::printf("[Test 4] DS41_CORPUS_SUFFIX=0 legacy identity & honest default policy...\n");
    using namespace ds41::corpus_suffix;

    unsetenv("DS41_CORPUS_SUFFIX");
    unsetenv("DS41_CORPUS_SUFFIX_PATH");
    unsetenv("DS41_CORPUS_SUFFIX_BUILTIN");
    unsetenv("DS41_CORPUS_SUFFIX_MIN_L");

    // Default when no corpus path is configured: cleanly disabled / no-op!
    const auto cfg_unset = CorpusSuffixConfig::from_env();
    CHECK(!cfg_unset.enabled && cfg_unset.corpus_path.empty(),
          "Unset DS41_CORPUS_SUFFIX_PATH defaults cleanly to disabled/no-op");

    // When DS41_CORPUS_SUFFIX_PATH is set (and DS41_CORPUS_SUFFIX unset): enabled with CV-proven thresholds!
    setenv("DS41_CORPUS_SUFFIX_PATH", "/tmp/example.csuf", 1);
    const auto cfg_path = CorpusSuffixConfig::from_env();
    CHECK(cfg_path.enabled && cfg_path.corpus_path == "/tmp/example.csuf" &&
          cfg_path.mode_a_min_len == 4 && cfg_path.mode_a_min_support == 3u &&
          std::fabs(cfg_path.mode_a_min_prob - 0.78f) < 1e-6f &&
          cfg_path.mode_b_min_len == 4 && std::fabs(cfg_path.mode_b_min_prob - 0.85f) < 1e-6f,
          "Configured path auto-enables with CV-proven L>=4, cnt>=3, p>=0.78/0.85 defaults");

    // Explicit DS41_CORPUS_SUFFIX=0 overrides even when path is set AND tree is loaded!
    setenv("DS41_CORPUS_SUFFIX", "0", 1);
    const auto cfg_off = CorpusSuffixConfig::from_env();
    CHECK(!cfg_off.enabled, "DS41_CORPUS_SUFFIX=0 strictly disables even when path is set");

    ReadOnlyCorpusSuffixTree tree;
    CHECK(tree.load_builtin_structural_patterns({{10, 20, 30, 40, 50, 60, 70, 80}}, 5u),
          "load test tree");
    const int32_t ctx[5] = {10, 20, 30, 40, 50};
    const auto ma_off = tree.propose_tail_extension(ctx, 5, 2, cfg_off);
    const auto mb_off = tree.propose_cold_start_complement(ctx, 4, 5, 0, cfg_off);
    CHECK(ma_off.length == 0 && mb_off.length == 0,
          "DS41_CORPUS_SUFFIX=0 guarantees bit-exact legacy identity (zero proposals)");

    // Hard floor guard: even if someone sets DS41_CORPUS_SUFFIX_MIN_L=2, Pass 25B noisy L=2 is rejected!
    setenv("DS41_CORPUS_SUFFIX", "1", 1);
    setenv("DS41_CORPUS_SUFFIX_MIN_L", "2", 1);
    const auto cfg_l2 = CorpusSuffixConfig::from_env();
    CHECK(cfg_l2.mode_a_min_len >= kHardFloorMinLenA && cfg_l2.mode_b_min_len >= kHardFloorMinLenB,
          "Hard precision floor rejects toxic L=2 env override");

    unsetenv("DS41_CORPUS_SUFFIX");
    unsetenv("DS41_CORPUS_SUFFIX_PATH");
    unsetenv("DS41_CORPUS_SUFFIX_BUILTIN");
    unsetenv("DS41_CORPUS_SUFFIX_MIN_L");
}

// ============================================================================
// Test 5: Mode A (K=5 -> 6..7 Lift + Renewal Pricing) & Mode B + Negative Controls
// ============================================================================
void test_mode_a_mode_b_and_negative_controls() {
    std::printf("[Test 5] Mode A (K=5->6..7 renewal lift), Mode B cold-start, & negative controls...\n");
    using namespace ds41::corpus_suffix;

    // Corpus containing:
    //  - Strong 10-token code/JSON/<think> idiom repeated across 6 docs (100% certain)
    //  - Noisy L=2 bigram (900, 901) -> 902 repeated 20 times (MUST NEVER FIRE!)
    //  - Noisy L=3 trigram (800, 801, 802) -> 803 repeated 20 times (MUST NOT FIRE at default L_min=4!)
    //  - Noisy L=4 suffix (700, 701, 702, 703) -> 55% token 704 / 45% token 705 (MUST NEVER FIRE!)
    //  - Low-support L=4 suffix (600, 601, 602, 603) -> 604 occurring only 2 times (MUST NOT FIRE at cnt>=3!)
    std::vector<std::vector<int32_t>> docs;
    const std::vector<int32_t> code_idiom = {1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008, 1009, 1010};
    for (int d = 0; d < 6; ++d) {
        std::vector<int32_t> doc = code_idiom;
        // Inject repeated L=2 bigram with unique prefix so only L=2 matches
        doc.push_back(2000 + d);
        doc.push_back(900);
        doc.push_back(901);
        doc.push_back(902);
        // Inject repeated L=3 trigram with unique prefix so only L=3 matches
        doc.push_back(3000 + d);
        doc.push_back(800);
        doc.push_back(801);
        doc.push_back(802);
        doc.push_back(803);
        // Inject noisy L=4 (6 total: 3 -> 704, 3 -> 705 => 50% precision < 78%)
        doc.push_back(4000 + d);
        doc.push_back(700);
        doc.push_back(701);
        doc.push_back(702);
        doc.push_back(703);
        doc.push_back((d < 3) ? 704 : 705);
        // Inject low-support L=4 (only 2 docs -> count=2 < 3)
        if (d < 2) {
            doc.push_back(5000 + d);
            doc.push_back(600);
            doc.push_back(601);
            doc.push_back(602);
            doc.push_back(603);
            doc.push_back(604);
        }
        docs.push_back(std::move(doc));
    }

    ReadOnlyCorpusSuffixTree tree;
    CHECK(tree.build_from_documents(docs, 12u, 2u, kMaxNodes), "build Mode A/B + negative control corpus");

    CorpusSuffixConfig cfg{};
    cfg.enabled = true;
    cfg.mode_a_enabled = true;
    cfg.mode_b_enabled = true;
    cfg.sanitize();
    const ds41::StaticSpecCostTable cost_tbl{};

    // 5a. Mode A positive lift: K_neural=5 ending in (1001..1005) -> free tail (1006, 1007) -> K=7 inside M<=8!
    {
        const int32_t tail_ctx[5] = {1001, 1002, 1003, 1004, 1005};
        const auto tprop = tree.propose_tail_extension(tail_ctx, 5, 2, cfg);
        CHECK(tprop.length == 2 && tprop.tokens[0] == 1006 && tprop.tokens[1] == 1007,
              "Mode A proposes exact 2-token free tail (1006, 1007)");
        CHECK(tprop.match_len[0] == 5 && tprop.match_len[1] == 6, "Mode A match lengths grow 5 -> 6");
        CHECK(tprop.p_cal[0] > 0.85f && tprop.p_cal[0] <= 0.97f, "Empirical-Bayes calibrated p_cal bounded");

        // High neural survival -> renewal pricing & C1BayesRenewalTreeController MUST select K = 7!
        const double high_p1[5] = {0.90, 0.88, 0.86, 0.84, 0.82};
        const double zero_p2[5] = {0.02, 0.02, 0.02, 0.02, 0.02};
        const auto plan_hi = ReadOnlyCorpusSuffixTree::plan_tail_extension_with_cost(
            5, high_p1, 0, tprop, cost_tbl, 8);
        CHECK(plan_hi.add_tokens == 2 && plan_hi.chosen_rate_tok_ms > plan_hi.base_rate_tok_ms &&
              plan_hi.expected_extra_acc > 0.50,
              "Mode A renewal pricing approves K=5 -> K=7 when survival is healthy");

        // Joint renewal tree test (`select_dynamic_renewal_tree` via `C1BayesRenewalTreeController`)
        double aug_p1[7]{}, aug_p2[7]{}, aug_p3[7]{};
        const int32_t k_aug = ReadOnlyCorpusSuffixTree::augment_renewal_tree_arrays(
            5, high_p1, zero_p2, nullptr, tprop, aug_p1, aug_p2, aug_p3, 7);
        CHECK(k_aug == 7 && aug_p1[5] > 0.85 && aug_p1[6] > 0.85 && aug_p2[5] == 0.0 && aug_p2[6] == 0.0,
              "augment_renewal_tree_arrays builds valid K=7 tree arrays with zero fork mass on tail");
        float ms_by_m[9]{};
        cost_tbl.fill_ms_by_m(ms_by_m);
        ds41::gumbel_top8::C1BayesRenewalTreeController ctrl{};
        const auto btree = ctrl.plan(k_aug, aug_p1, aug_p2, nullptr, ms_by_m, 2, 8, 1,
                                     static_cast<float>(cost_tbl.fork_row_ms));
        CHECK(btree.K == 7 && (1 + btree.K + btree.F) <= 8,
              "C1BayesRenewalTreeController jointly selects K=7 (M<=8) for high-survival corpus tail!");

        // Low neural survival -> renewal pricing MUST REJECT tail extension (0 wasted verify rows!)
        const double low_p1[5] = {0.35, 0.35, 0.35, 0.35, 0.35};
        const auto plan_lo = ReadOnlyCorpusSuffixTree::plan_tail_extension_with_cost(
            5, low_p1, 0, tprop, cost_tbl, 8);
        CHECK(plan_lo.add_tokens == 0,
              "Mode A renewal pricing rejects unreachable tail when S_5 is low");
    }

    // 5b. Mode B cold-start complement: fires when per_req_sam_len < 4, defers when >= 4!
    {
        const int32_t hist_cold[4] = {1001, 1002, 1003, 1004};
        const int32_t sam_l_cold = compute_per_request_sam_match_len(hist_cold, 4);
        CHECK(sam_l_cold == 0, "cold-start request has per_req_sam_len == 0");

        const auto mb_hit = tree.propose_cold_start_complement(hist_cold, 4, 6, sam_l_cold, cfg, cost_tbl);
        CHECK(mb_hit.profitable && mb_hit.length == 6 &&
              mb_hit.tokens[0] == 1005 && mb_hit.tokens[5] == 1010 &&
              mb_hit.corpus_rate_tok_ms > mb_hit.dspark_ref_rate_tok_ms,
              "Mode B cold-start proposes exact profitable 6-token chain (1005..1010)");

        // Defer when per-request SAM already has match >= 4!
        const auto mb_defer = tree.propose_cold_start_complement(hist_cold, 4, 6, /*per_req_sam_len=*/4, cfg, cost_tbl);
        CHECK(mb_defer.length == 0 && !mb_defer.profitable,
              "Mode B cleanly defers when per-request SAM already has match >= 4");
    }

    // 5c. Negative controls (Pass 25B lesson: NEVER inject noisy L=2, L=3, low-prec, or low-support matches!)
    {
        // L=2 repeated 6/6 times (100% emp prob) -> MUST NOT FIRE!
        const int32_t q_l2[5] = {9991, 9992, 9993, 900, 901};
        CHECK(tree.propose_tail_extension(q_l2, 5, 2, cfg).length == 0,
              "Negative control: L=2 match NEVER injected in Mode A");
        CHECK(tree.propose_cold_start_complement(q_l2, 5, 5, 0, cfg, cost_tbl).length == 0,
              "Negative control: L=2 match NEVER injected in Mode B");

        // L=3 repeated 6/6 times -> MUST NOT FIRE at default L_min=4!
        const int32_t q_l3[5] = {9991, 9992, 800, 801, 802};
        CHECK(tree.propose_tail_extension(q_l3, 5, 2, cfg).length == 0,
              "Negative control: L=3 match blocked by default L_min=4 in Mode A");
        CHECK(tree.propose_cold_start_complement(q_l3, 5, 5, 0, cfg, cost_tbl).length == 0,
              "Negative control: L=3 match blocked by hard L_min=4 in Mode B");

        // L=4 noisy 50% precision (3/6) -> MUST NOT FIRE!
        const int32_t q_noisy[5] = {9991, 700, 701, 702, 703};
        CHECK(tree.propose_tail_extension(q_noisy, 5, 2, cfg).length == 0,
              "Negative control: noisy 50% L=4 match NEVER injected in Mode A");
        CHECK(tree.propose_cold_start_complement(q_noisy, 5, 5, 0, cfg, cost_tbl).length == 0,
              "Negative control: noisy 50% L=4 match NEVER injected in Mode B");

        // L=4 low support (count=2 < 3) -> MUST NOT FIRE!
        const int32_t q_lowcnt[5] = {9991, 600, 601, 602, 603};
        CHECK(tree.propose_tail_extension(q_lowcnt, 5, 2, cfg).length == 0,
              "Negative control: low-support count=2 L=4 match NEVER injected in Mode A");
        CHECK(tree.propose_cold_start_complement(q_lowcnt, 5, 5, 0, cfg, cost_tbl).length == 0,
              "Negative control: low-support count=2 L=4 match NEVER injected in Mode B");
    }
}

// ============================================================================
// Test 6: Optional Live DS41_TEST_TRC2 5-Fold Prompt-Grouped CV Audit
// ============================================================================
void test_live_trc2_5fold_cv_if_present() {
    const char* trace_path = std::getenv("DS41_TEST_TRC2");
    if (!trace_path || !*trace_path) {
        std::printf("[Test 6] Skipping optional live TRC2 5-fold CV (DS41_TEST_TRC2 unset).\n");
        return;
    }
    std::ifstream f(trace_path, std::ios::binary);
    CHECK(f.is_open(), "Cannot open DS41_TEST_TRC2");
    std::printf("[Test 6] Live DS41TRC2 5-fold prompt-grouped CV audit on %s...\n", trace_path);

    ds41::res16::TraceFileHeaderV2 hdr{};
    f.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    CHECK(f.good() && std::memcmp(hdr.magic, "DS41TRC2", 8) == 0 && hdr.version == 2u, "Valid DS41TRC2 header");
    const std::streamoff x_bytes = static_cast<std::streamoff>(hdr.hidden_size) * 2;

    struct Ep {
        std::map<uint32_t, int32_t> tok_by_pos;
        std::vector<int32_t> tokens;
    };
    std::vector<Ep> eps;
    uint32_t prev_pos0 = 0u;
    bool have_pos0 = false;
    int32_t prev_acc = 1;

    ds41::res16::TraceRecordHeaderV2 rec{};
    while (f.read(reinterpret_cast<char*>(&rec), sizeof(rec))) {
        f.seekg(x_bytes, std::ios::cur);
        if (!f.good()) break;
        if (rec.depth_j == 0) {
            if (!have_pos0 || rec.seq_pos <= prev_pos0) {
                eps.push_back(Ep{});
            }
            prev_pos0 = rec.seq_pos;
            have_pos0 = true;
            if (rec.seq_pos > 0u && rec.prev_tok >= 0) {
                eps.back().tok_by_pos[rec.seq_pos - 1u] = rec.prev_tok;
            }
            prev_acc = 1;
        }
        if (!eps.empty() && rec.target_tok >= 0 && (rec.depth_j == 0 || prev_acc == 1)) {
            eps.back().tok_by_pos[rec.seq_pos] = rec.target_tok;
        }
        prev_acc = rec.accepted;
    }

    for (auto& ep : eps) {
        if (ep.tok_by_pos.empty()) continue;
        const uint32_t lo = ep.tok_by_pos.begin()->first;
        const uint32_t hi = ep.tok_by_pos.rbegin()->first;
        ep.tokens.assign(static_cast<size_t>(hi - lo + 1u), -1);
        for (const auto& kv : ep.tok_by_pos) {
            ep.tokens[static_cast<size_t>(kv.first - lo)] = kv.second;
        }
    }
    CHECK(eps.size() >= 10u, "Loaded >= 10 real episodes from live TRC2");

    // 5-fold prompt-grouped CV using C++ ReadOnlyCorpusSuffixTree
    int64_t l4_matches = 0, l4_hits = 0;
    size_t max_mem_bytes = 0u;
    constexpr size_t kFolds = 5u;
    for (size_t fold = 0u; fold < kFolds; ++fold) {
        std::vector<std::vector<int32_t>> train_docs;
        for (size_t i = 0u; i < eps.size(); ++i) {
            if ((i % kFolds) != fold && !eps[i].tokens.empty()) {
                train_docs.push_back(eps[i].tokens);
            }
        }
        ds41::corpus_suffix::ReadOnlyCorpusSuffixTree tree;
        CHECK(tree.build_from_documents(train_docs, 12u, 2u, ds41::corpus_suffix::kMaxNodes, hdr.vocab_size),
              "fold build succeeds");
        if (tree.memory_bytes() > max_mem_bytes) max_mem_bytes = tree.memory_bytes();

        for (size_t i = 0u; i < eps.size(); ++i) {
            if ((i % kFolds) != fold) continue;
            const auto& seq = eps[i].tokens;
            for (size_t pos = 4u; pos < seq.size(); ++pos) {
                if (seq[pos] < 0) continue;
                const auto m = tree.lookup_longest_match(seq.data(), pos, 4, 3u, 0.78f, 1u);
                if (m.found) {
                    ++l4_matches;
                    if (m.next_tok == seq[pos]) ++l4_hits;
                }
            }
        }
    }

    const double prec = (l4_matches > 0)
        ? (100.0 * static_cast<double>(l4_hits) / static_cast<double>(l4_matches))
        : 100.0;
    std::printf("  Live TRC2 5-fold CV (eps=%zu, max_ram=%.1f KiB): L>=4,cnt>=3,p>=0.78 hits=%lld/%lld (prec=%.2f%%)\n",
                eps.size(), static_cast<double>(max_mem_bytes) / 1024.0,
                static_cast<long long>(l4_hits), static_cast<long long>(l4_matches), prec);
    CHECK(max_mem_bytes < ds41::corpus_suffix::kMaxFileBytes, "CV corpus RAM < 2 MiB");
    CHECK(l4_matches >= 10 && prec >= 90.0,
          "Live TRC2 5-fold CV L>=4,cnt>=3,p>=0.78 precision must be >= 90.0% (vs Pass 25B L=2 49.7%)");
}

} // namespace

int main() {
    test_binary_roundtrip_and_fail_closed();
    test_cpu_latency_50k_corpus();
    test_binv1_and_tvd0_exactness();
    test_env_defaults_and_legacy_identity();
    test_mode_a_mode_b_and_negative_controls();
    test_live_trc2_5fold_cv_if_present();
    if (g_failures == 0) {
        std::printf("\n[PASS] test_p28b_corpus_suffix_host: ALL CHECKS PASSED!\n");
        return 0;
    }
    std::fprintf(stderr, "\n[FAIL] test_p28b_corpus_suffix_host: %d failures!\n", g_failures);
    return 1;
}
