// Pure-C++ parser for sparknet (dgx-spark-networking) node topology JSON maps.
// Used by ds41_sparknet_transport.cuh and host unit tests (no CUDA dependency).
#pragma once

#include <arpa/inet.h>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace ds41 {
namespace sparknet_bridge {

static constexpr int kSparknetWorld = 4;
static constexpr int kSparknetMaxLocalHcas = 4;
static constexpr int kSparknetMaxStripes = 4;

struct SparknetRankConfig {
    int world = kSparknetWorld;
    int rank = 0;
    int ring4 = 1;  // 0 = direct/switched, 1 = ring4 host relay, 2 = mesh4
    int n_hca = 0;
    int n_stripes = 2;
    int traffic_class = 0;
    std::array<std::string, kSparknetMaxLocalHcas> hca_names{};
    std::array<uint32_t, kSparknetMaxLocalHcas> gid_network{};
    std::array<int, kSparknetMaxLocalHcas> gid_prefix{};
    std::array<int, kSparknetWorld * kSparknetMaxStripes> route_hca{};
};

inline bool parse_cidr_v4(const std::string& cidr, uint32_t& out_net_host, int& out_prefix) {
    const size_t slash = cidr.find('/');
    if (slash == std::string::npos) return false;
    const std::string ip_str = cidr.substr(0, slash);
    const std::string pfx_str = cidr.substr(slash + 1);
    if (ip_str.empty() || pfx_str.empty()) return false;
    struct in_addr addr{};
    if (inet_pton(AF_INET, ip_str.c_str(), &addr) != 1) return false;
    char* end = nullptr;
    long pfx = std::strtol(pfx_str.c_str(), &end, 10);
    if (!end || *end != '\0' || pfx < 0 || pfx > 32) return false;
    out_net_host = ntohl(addr.s_addr);
    out_prefix = static_cast<int>(pfx);
    return true;
}

inline bool load_rank_config_from_json_text(
    const std::string& text,
    int rank,
    int ring4_override,
    SparknetRankConfig& out,
    std::string& err
) {
    if (rank < 0 || rank >= kSparknetWorld) {
        err = "rank out of range for TP4 sparknet map: " + std::to_string(rank);
        return false;
    }
    const size_t nodes_key = text.find("\"nodes\"");
    if (nodes_key == std::string::npos) {
        err = "DS41_SPARKNET_MAP missing \"nodes\" array";
        return false;
    }
    size_t pos = text.find('[', nodes_key);
    if (pos == std::string::npos) {
        err = "DS41_SPARKNET_MAP malformed \"nodes\" array";
        return false;
    }
    ++pos;
    size_t node_start = std::string::npos;
    size_t node_end = std::string::npos;
    while (pos < text.size()) {
        while (pos < text.size() && (text[pos] == ' ' || text[pos] == '\n' || text[pos] == '\r' ||
                                     text[pos] == '\t' || text[pos] == ',')) {
            ++pos;
        }
        if (pos >= text.size() || text[pos] == ']') break;
        if (text[pos] != '{') {
            err = "DS41_SPARKNET_MAP unexpected token in nodes array";
            return false;
        }
        const size_t obj_beg = pos;
        int depth = 0;
        bool in_str = false;
        while (pos < text.size()) {
            const char c = text[pos];
            if (c == '"' && (pos == 0 || text[pos - 1] != '\\')) in_str = !in_str;
            else if (!in_str) {
                if (c == '{') ++depth;
                else if (c == '}') {
                    --depth;
                    if (depth == 0) {
                        ++pos;
                        break;
                    }
                }
            }
            ++pos;
        }
        const std::string obj = text.substr(obj_beg, pos - obj_beg);
        const size_t rk = obj.find("\"rank\"");
        if (rk != std::string::npos) {
            size_t col = obj.find(':', rk + 6);
            if (col != std::string::npos) {
                ++col;
                while (col < obj.size() && (obj[col] == ' ' || obj[col] == '\t')) ++col;
                char* end = nullptr;
                long val = std::strtol(obj.c_str() + col, &end, 10);
                if (end != obj.c_str() + col && static_cast<int>(val) == rank) {
                    node_start = obj_beg;
                    node_end = pos;
                    break;
                }
            }
        }
    }
    if (node_start == std::string::npos) {
        err = "DS41_SPARKNET_MAP has no node entry for rank " + std::to_string(rank);
        return false;
    }
    const std::string node = text.substr(node_start, node_end - node_start);

    auto extract_block = [&](const std::string& key, char open_ch, char close_ch) -> std::string {
        const size_t k = node.find("\"" + key + "\"");
        if (k == std::string::npos) return {};
        const size_t b = node.find(open_ch, k + key.size() + 2);
        if (b == std::string::npos) return {};
        int d = 0;
        bool in_s = false;
        for (size_t i = b; i < node.size(); ++i) {
            const char c = node[i];
            if (c == '"' && (i == 0 || node[i - 1] != '\\')) in_s = !in_s;
            else if (!in_s) {
                if (c == open_ch) ++d;
                else if (c == close_ch && --d == 0) {
                    return node.substr(b, i - b + 1);
                }
            }
        }
        return {};
    };

    const std::string peer_hcas_blk = extract_block("roce_peer_hcas", '{', '}');
    const std::string subnets_blk = extract_block("roce_subnets", '{', '}');
    if (peer_hcas_blk.empty() || subnets_blk.empty()) {
        err = "rank " + std::to_string(rank) + " missing roce_peer_hcas or roce_subnets in DS41_SPARKNET_MAP";
        return false;
    }

    std::vector<std::pair<std::string, std::string>> hca_cidrs;
    {
        size_t p = 1;
        while (p < subnets_blk.size()) {
            const size_t k1 = subnets_blk.find('"', p);
            if (k1 == std::string::npos) break;
            const size_t k2 = subnets_blk.find('"', k1 + 1);
            if (k2 == std::string::npos) break;
            const size_t v1 = subnets_blk.find('"', k2 + 1);
            if (v1 == std::string::npos) break;
            const size_t v2 = subnets_blk.find('"', v1 + 1);
            if (v2 == std::string::npos) break;
            hca_cidrs.emplace_back(subnets_blk.substr(k1 + 1, k2 - k1 - 1),
                                   subnets_blk.substr(v1 + 1, v2 - v1 - 1));
            p = v2 + 1;
        }
    }
    if (hca_cidrs.empty() || hca_cidrs.size() > static_cast<size_t>(kSparknetMaxLocalHcas)) {
        err = "invalid HCA count in roce_subnets: " + std::to_string(hca_cidrs.size());
        return false;
    }

    out = SparknetRankConfig{};
    out.world = kSparknetWorld;
    out.rank = rank;
    out.n_hca = static_cast<int>(hca_cidrs.size());
    out.route_hca.fill(-1);
    for (int h = 0; h < out.n_hca; ++h) {
        out.hca_names[static_cast<size_t>(h)] = hca_cidrs[static_cast<size_t>(h)].first;
        if (!parse_cidr_v4(hca_cidrs[static_cast<size_t>(h)].second,
                           out.gid_network[static_cast<size_t>(h)],
                           out.gid_prefix[static_cast<size_t>(h)])) {
            err = "invalid CIDR in roce_subnets: " + hca_cidrs[static_cast<size_t>(h)].second;
            return false;
        }
    }

    auto find_hca_idx = [&](const std::string& name) -> int {
        for (int h = 0; h < out.n_hca; ++h) {
            if (out.hca_names[static_cast<size_t>(h)] == name) return h;
        }
        return -1;
    };

    std::array<std::vector<int>, kSparknetWorld> peer_lanes{};
    int peer_count = 0;
    int detected_stripes = 0;
    {
        size_t p = 1;
        while (p < peer_hcas_blk.size()) {
            const size_t k1 = peer_hcas_blk.find('"', p);
            if (k1 == std::string::npos) break;
            const size_t k2 = peer_hcas_blk.find('"', k1 + 1);
            if (k2 == std::string::npos) break;
            const int peer_r = std::atoi(peer_hcas_blk.substr(k1 + 1, k2 - k1 - 1).c_str());
            const size_t a1 = peer_hcas_blk.find('[', k2 + 1);
            const size_t a2 = (a1 != std::string::npos) ? peer_hcas_blk.find(']', a1 + 1) : std::string::npos;
            if (a1 == std::string::npos || a2 == std::string::npos) break;
            if (peer_r >= 0 && peer_r < kSparknetWorld && peer_r != rank) {
                ++peer_count;
                size_t q = a1 + 1;
                while (q < a2) {
                    const size_t s1 = peer_hcas_blk.find('"', q);
                    if (s1 == std::string::npos || s1 >= a2) break;
                    const size_t s2 = peer_hcas_blk.find('"', s1 + 1);
                    if (s2 == std::string::npos || s2 > a2) break;
                    const std::string hname = peer_hcas_blk.substr(s1 + 1, s2 - s1 - 1);
                    const int hidx = find_hca_idx(hname);
                    if (hidx < 0) {
                        err = "HCA '" + hname + "' in roce_peer_hcas missing from roce_subnets";
                        return false;
                    }
                    peer_lanes[static_cast<size_t>(peer_r)].push_back(hidx);
                    q = s2 + 1;
                }
                if (detected_stripes == 0) {
                    detected_stripes = static_cast<int>(peer_lanes[static_cast<size_t>(peer_r)].size());
                }
            }
            p = a2 + 1;
        }
    }
    if (detected_stripes < 1 || detected_stripes > kSparknetMaxStripes) {
        err = "invalid stripe count in roce_peer_hcas";
        return false;
    }
    out.n_stripes = detected_stripes;
    out.ring4 = (ring4_override >= 0) ? ring4_override : ((peer_count == 2) ? 1 : 0);
    for (int p = 0; p < kSparknetWorld; ++p) {
        if (static_cast<int>(peer_lanes[static_cast<size_t>(p)].size()) == out.n_stripes) {
            for (int l = 0; l < out.n_stripes; ++l) {
                out.route_hca[static_cast<size_t>(p * out.n_stripes + l)] =
                    peer_lanes[static_cast<size_t>(p)][static_cast<size_t>(l)];
            }
        }
    }
    return true;
}

inline bool load_rank_config_from_json(
    const std::string& path,
    int rank,
    int ring4_override,
    SparknetRankConfig& out,
    std::string& err
) {
    std::ifstream ifs(path);
    if (!ifs) {
        err = "cannot open DS41_SPARKNET_MAP: " + path;
        return false;
    }
    std::ostringstream ss;
    ss << ifs.rdbuf();
    return load_rank_config_from_json_text(ss.str(), rank, ring4_override, out, err);
}

}  // namespace sparknet_bridge
}  // namespace ds41
