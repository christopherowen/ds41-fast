#pragma once
#include "ds41_pack.h"
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace ds41::pack {

// ============================================================================
// PackVmmLoader — 64 KiB Aligned O_DIRECT Streaming Weight Loader
//
// Avoids the Linux 0.5 GB/s mmap page-fault boot trap by reading 64 KiB
// aligned chunks directly into pre-allocated 64 KiB aligned host/unified
// slabs via O_DIRECT (falls back cleanly to standard pread on macOS/tmpfs).
// ============================================================================
class PackVmmLoader {
public:
    PackVmmLoader() = default;
    ~PackVmmLoader();

    PackVmmLoader(const PackVmmLoader&) = delete;
    PackVmmLoader& operator=(const PackVmmLoader&) = delete;

    // Opens a rank{r}.ds41 pack file, validates magic/alignment, and streams
    // the entire payload slab into 64 KiB aligned memory via O_DIRECT.
    bool load_file(const std::string& path, bool use_o_direct = true);

    const PackHeader& header() const { return hdr_; }
    const TensorEntry* find(const std::string& name) const;
    const uint8_t* tensor_data(const TensorEntry* e) const;
    bool slab_is_device() const { return slab_is_device_; }
    bool copy_tensor_to_host(const TensorEntry* e, std::vector<uint8_t>& out) const;
    size_t payload_bytes() const { return payload_bytes_; }
    double last_load_gb_s() const { return last_gb_s_; }
    size_t num_tensors() const { return entries_.size(); }

private:
    PackHeader hdr_{};
    std::vector<TensorEntry> entries_;
    std::unordered_map<std::string, size_t> name_map_;
    uint8_t* slab_ = nullptr;
    bool slab_is_device_ = false;
    size_t payload_bytes_ = 0;
    double last_gb_s_ = 0.0;
};

} // namespace ds41::pack
