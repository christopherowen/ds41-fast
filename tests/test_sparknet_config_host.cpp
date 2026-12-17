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
        assert(!parse_cidr_v4("not-an-ip/24", net, pfx));
    }

    // 2. 4-node switchless ring4 map parsing (RFC 5737 documentation addresses)
    const std::string ring4_json = R"({
      "schema_version": 1,
      "nodes": [
        {
          "name": "spark-01",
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

    // 3. Reject missing rank
    {
        SparknetRankConfig cfg{};
        std::string err;
        assert(!load_rank_config_from_json_text(ring4_json, 4, -1, cfg, err));
        assert(!err.empty());
    }

    std::printf("PASS: test_sparknet_config_host\n");
    return 0;
}
