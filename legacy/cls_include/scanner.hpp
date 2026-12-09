#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace cls {

struct ScanEntry {
    std::string category;      // "Core" or top-level under All
    std::string relative_path; // normalized, forward slashes
    std::filesystem::path absolute_path;
    std::uint64_t size_bytes = 0;
    std::uint64_t content_hash = 0; // FNV-1a over bytes
};

struct ScanResult {
    std::filesystem::path root;
    std::vector<ScanEntry> entries;
    std::vector<std::string> warnings;
    std::uint64_t total_bytes = 0;
};

struct ScanOptions {
    bool include_core = true;
    bool include_all = true;
    bool recursive = true;
    std::string extension = ".txt"; // lowercase comparison
};

// Deterministically scans TrainingSet/Core and TrainingSet/All.
// - Only Core and All roots are considered.
// - Only .txt files (by default).
// - Entries sorted by (category, relative_path).
ScanResult scan_training_set(const std::filesystem::path& root, const ScanOptions& options = {});

std::string normalize_rel_path(const std::filesystem::path& p);

} // namespace cls
