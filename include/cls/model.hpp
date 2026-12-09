#pragma once

#include "cls/format.hpp"
#include "cls/scanner.hpp"

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace cls {

struct ModelInfo {
    std::string model_name;
    FileHeader header{};
    std::vector<BlockEntry> blocks;
    bool has_footer = false;
    FileFooter footer{};
    std::uint64_t computed_checksum = 0;
    bool checksum_ok = false;
};

struct BuildOptions {
    DType core_dtype = DType::FP32;
    std::uint32_t alignment = kDefaultAlignment;
};

struct BuildReport {
    std::filesystem::path output;
    std::uint32_t block_count = 0;
    std::uint64_t total_bytes = 0;
    std::vector<std::string> categories;
};

// Builds an initial model.cls from a scanned training set.
// Current implementation stores the selected source text as read-only data blocks
// (Core + one block per All category). This is a safe, low-RAM foundation; it
// does NOT claim to have trained neural weights.
BuildReport build_model_from_scan(const ScanResult& scan, const std::filesystem::path& output,
                                  const BuildOptions& options = {}, std::string* error = nullptr);

bool read_model_info(const std::filesystem::path& path, ModelInfo* out, std::string* error = nullptr);
bool compare_models(const std::filesystem::path& left, const std::filesystem::path& right,
                    std::vector<std::string>* lines, std::string* error = nullptr);

std::string block_kind_name(BlockKind kind);
std::string dtype_name(DType dtype);

} // namespace cls
