#include "ds41_sparknet_config.hpp"

#include <cassert>
#include <cstdio>
#include <string>

int main() {
    using namespace ds41::sparknet_bridge;

    // 1. CIDR parsing checks
    {
        uint32_t net = 0;
        int pfx = -1;
        assert(parse_cidr_v4("192.0.2.0/24", net, pfx));
        assert(net == 0xC0000200u);
        assert(pfx == 24);
        assert(!parse_cidr_v4("192.0.2.0", net, pfx));
        assert(!parse_cidr_v4("192.0.2.0/33", net, pfx));
        assert(!parse_cidr_v4("192.0.2.0/-1", net, pfx));
        assert(!parse_cidr_v4("192.0.2.0/24a", net, pfx));
        assert(!parse_cidr_v4("not-an-ip/24", net, pfx));
    }

    // 2. 4-node switchless ring4 map parsing (RFC 5737 documentation addresses)
    const std::string ring4_json = R"({
      "schema_version": 1,
      "nodes": [
        {
          "name": "spark-01\\",
          "rank": 0,
          "roce_peer_hcas": {
            "1": ["rocep1s0f0", "roceP2p1s0f0"],
            "3": ["rocep1s0f1", "roceP2p1s0f1"]
          },
          "roce_subnets": {
            "rocep1s0f0": "192.0.2.0/30",
            "roceP2p1s0f0": "192.0.2.4/30",
            "rocep1s0f1": "192.0.2.8/30",
            "roceP2p1s0f1": "192.0.2.12/30"
          }
        },
        {
          "name": "spark-02",
          "rank": 1,
          "roce_peer_hcas": {
            "2": ["rocep1s0f0", "roceP2p1s0f0"],
            "0": ["rocep1s0f1", "roceP2p1s0f1"]
          },
          "roce_subnets": {
            "rocep1s0f0": "192.0.2.16/30",
            "roceP2p1s0f0": "192.0.2.20/30",
            "rocep1s0f1": "192.0.2.0/30",
            "roceP2p1s0f1": "192.0.2.4/30"
          }
        },
        {
          "name": "spark-03",
          "rank": 2,
          "roce_peer_hcas": {
            "3": ["rocep1s0f0", "roceP2p1s0f0"],
            "1": ["rocep1s0f1", "roceP2p1s0f1"]
          },
          "roce_subnets": {
            "rocep1s0f0": "192.0.2.24/30",
            "roceP2p1s0f0": "192.0.2.28/30",
            "rocep1s0f1": "192.0.2.16/30",
            "roceP2p1s0f1": "192.0.2.20/30"
          }
        },
        {
          "name": "spark-04",
          "rank": 3,
          "roce_peer_hcas": {
            "0": ["rocep1s0f0", "roceP2p1s0f0"],
            "2": ["rocep1s0f1", "roceP2p1s0f1"]
          },
          "roce_subnets": {
            "rocep1s0f0": "192.0.2.8/30",
            "roceP2p1s0f0": "192.0.2.12/30",
            "rocep1s0f1": "192.0.2.24/30",
            "roceP2p1s0f1": "192.0.2.28/30"
          }
        }
      ]
    })";

    for (int r = 0; r < 4; ++r) {
        SparknetRankConfig cfg{};
        std::string err;
        assert(load_rank_config_from_json_text(ring4_json, r, -1, cfg, err));
        assert(cfg.world == 4);
        assert(cfg.rank == r);
        assert(cfg.ring4 == 1);
        assert(cfg.n_hca == 4);
        assert(cfg.n_stripes == 2);
        const int next = (r + 1) % 4;
        const int prev = (r + 3) % 4;
        const int opp = (r + 2) % 4;
        assert(cfg.route_hca[next * 2 + 0] == 0);
        assert(cfg.route_hca[next * 2 + 1] == 1);
        assert(cfg.route_hca[prev * 2 + 0] == 2);
        assert(cfg.route_hca[prev * 2 + 1] == 3);
        // Self and opposite rank must have NO direct routes in ring4 mode!
        assert(cfg.route_hca[r * 2 + 0] == -1);
        assert(cfg.route_hca[r * 2 + 1] == -1);
        assert(cfg.route_hca[opp * 2 + 0] == -1);
        assert(cfg.route_hca[opp * 2 + 1] == -1);
    }

    // 3. Valid switched/direct 3-peer config (with escaped \\" in note field)
    {
        const std::string switched_json = R"({
          "nodes": [
            {
              "note": "switched\\\"",
              "rank": 0,
              "roce_peer_hcas": {
                "1": ["rocep1s0f0", "roceP2p1s0f0"],
                "2": ["rocep1s0f0", "roceP2p1s0f0"],
                "3": ["rocep1s0f0", "roceP2p1s0f0"]
              },
              "roce_subnets": {
                "rocep1s0f0": "192.0.2.0/24",
                "roceP2p1s0f0": "198.51.100.0/24"
              }
            }
          ]
        })";
        SparknetRankConfig cfg{};
        std::string err;
        assert(load_rank_config_from_json_text(switched_json, 0, -1, cfg, err));
        assert(cfg.ring4 == 0);
        assert(cfg.n_hca == 2);
        assert(cfg.n_stripes == 2);
        for (int p = 1; p < 4; ++p) {
            assert(cfg.route_hca[p * 2 + 0] == 0);
            assert(cfg.route_hca[p * 2 + 1] == 1);
        }
    }

    // 4. Reject out-of-range rank & invalid ring4_override
    {
        SparknetRankConfig cfg{};
        std::string err;
        assert(!load_rank_config_from_json_text(ring4_json, 4, -1, cfg, err));
        assert(!err.empty());
        err.clear();
        assert(!load_rank_config_from_json_text(ring4_json, -1, -1, cfg, err));
        assert(!err.empty());
        err.clear();
        assert(!load_rank_config_from_json_text(ring4_json, 0, 5, cfg, err));
        assert(!err.empty());
    }

    // 5. Reject non-numeric peer key (must NOT silently coerce via atoi->0!)
    {
        const std::string bad_peer_key = R"({
          "nodes": [{
            "rank": 1,
            "roce_peer_hcas": {
              "foo": ["rocep1s0f0"],
              "2": ["rocep1s0f0"]
            },
            "roce_subnets": { "rocep1s0f0": "192.0.2.0/30" }
          }]
        })";
        SparknetRankConfig cfg{};
        std::string err;
        assert(!load_rank_config_from_json_text(bad_peer_key, 1, -1, cfg, err));
        assert(!err.empty());
    }

    // 6. Reject out-of-range, self-rank, and duplicate peer keys
    {
        const std::string self_peer = R"({
          "nodes": [{
            "rank": 0,
            "roce_peer_hcas": {
              "0": ["rocep1s0f0"],
              "1": ["rocep1s0f0"]
            },
            "roce_subnets": { "rocep1s0f0": "192.0.2.0/30" }
          }]
        })";
        const std::string dup_peer = R"({
          "nodes": [{
            "rank": 0,
            "roce_peer_hcas": {
              "1": ["rocep1s0f0"],
              "1": ["rocep1s0f0"]
            },
            "roce_subnets": { "rocep1s0f0": "192.0.2.0/30" }
          }]
        })";
        const std::string oob_peer = R"({
          "nodes": [{
            "rank": 0,
            "roce_peer_hcas": {
              "1": ["rocep1s0f0"],
              "9": ["rocep1s0f0"]
            },
            "roce_subnets": { "rocep1s0f0": "192.0.2.0/30" }
          }]
        })";
        SparknetRankConfig cfg{};
        std::string err;
        assert(!load_rank_config_from_json_text(self_peer, 0, -1, cfg, err));
        assert(!load_rank_config_from_json_text(dup_peer, 0, -1, cfg, err));
        assert(!load_rank_config_from_json_text(oob_peer, 0, -1, cfg, err));
    }

    // 7. Reject unterminated '{' or '['
    {
        const std::string unterminated_obj = R"({
          "nodes": [{
            "rank": 0,
            "roce_peer_hcas": { "1": ["rocep1s0f0"], "3": ["rocep1s0f0"] },
            "roce_subnets": { "rocep1s0f0": "192.0.2.0/30" }
        )";
        const std::string unterminated_arr = R"({
          "nodes": [{
            "rank": 0,
            "roce_peer_hcas": { "1": ["rocep1s0f0"], "3": ["rocep1s0f0"] },
            "roce_subnets": { "rocep1s0f0": "192.0.2.0/30" }
          }
        })";
        SparknetRankConfig cfg{};
        std::string err;
        assert(!load_rank_config_from_json_text(unterminated_obj, 0, -1, cfg, err));
        assert(!load_rank_config_from_json_text(unterminated_arr, 0, -1, cfg, err));
    }

    // 8. Reject mismatched stripe counts across peers
    {
        const std::string mismatched_stripes = R"({
          "nodes": [{
            "rank": 0,
            "roce_peer_hcas": {
              "1": ["rocep1s0f0", "roceP2p1s0f0"],
              "3": ["rocep1s0f0"]
            },
            "roce_subnets": {
              "rocep1s0f0": "192.0.2.0/30",
              "roceP2p1s0f0": "192.0.2.4/30"
            }
          }]
        })";
        SparknetRankConfig cfg{};
        std::string err;
        assert(!load_rank_config_from_json_text(mismatched_stripes, 0, -1, cfg, err));
        assert(!err.empty());
    }

    // 9. Reject non-neighbor ring4 pair (e.g. rank 0 with peers 1 and 2 instead of 1 and 3)
    {
        const std::string non_neighbor_ring4 = R"({
          "nodes": [{
            "rank": 0,
            "roce_peer_hcas": {
              "1": ["rocep1s0f0"],
              "2": ["rocep1s0f1"]
            },
            "roce_subnets": {
              "rocep1s0f0": "192.0.2.0/30",
              "rocep1s0f1": "192.0.2.4/30"
            }
          }]
        })";
        SparknetRankConfig cfg{};
        std::string err;
        assert(!load_rank_config_from_json_text(non_neighbor_ring4, 0, -1, cfg, err));
        assert(!err.empty());
        // Also reject forcing ring4=1 on a 3-peer switched config
        err.clear();
        const std::string three_peer_ring4_override = R"({
          "nodes": [{
            "rank": 0,
            "roce_peer_hcas": {
              "1": ["rocep1s0f0"],
              "2": ["rocep1s0f0"],
              "3": ["rocep1s0f0"]
            },
            "roce_subnets": { "rocep1s0f0": "192.0.2.0/24" }
          }]
        })";
        assert(!load_rank_config_from_json_text(three_peer_ring4_override, 0, 1, cfg, err));
    }

    // 10. Reject missing HCA in roce_subnets and malformed rank token
    {
        const std::string missing_hca = R"({
          "nodes": [{
            "rank": 0,
            "roce_peer_hcas": { "1": ["rocep1s0f0"], "3": ["roce_missing"] },
            "roce_subnets": { "rocep1s0f0": "192.0.2.0/30" }
          }]
        })";
        const std::string bad_rank = R"({
          "nodes": [{
            "rank": 0abc,
            "roce_peer_hcas": { "1": ["rocep1s0f0"], "3": ["rocep1s0f0"] },
            "roce_subnets": { "rocep1s0f0": "192.0.2.0/30" }
          }]
        })";
        SparknetRankConfig cfg{};
        std::string err;
        assert(!load_rank_config_from_json_text(missing_hca, 0, -1, cfg, err));
        assert(!load_rank_config_from_json_text(bad_rank, 0, -1, cfg, err));
    }

    std::printf("PASS: test_sparknet_config_host\n");
    return 0;
}
