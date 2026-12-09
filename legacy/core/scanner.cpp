#include "cls/scanner.hpp"

#include "cls/format.hpp"

#include <algorithm>
#include <cctype>
#include <fstream>
#include <system_error>

namespace cls {

namespace {
std::string to_lower_ascii(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s;
}

bool has_extension(const std::filesystem::path& p, const std::string& ext_lower) {
    return to_lower_ascii(p.extension().string()) == ext_lower;
}

std::uint64_t hash_file(const std::filesystem::path& path, std::uint64_t* out_size) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        if (out_size) *out_size = 0;
        return 0;
    }
    std::uint64_t hash = 14695981039346656037ull;
    std::uint64_t total = 0;
    char buffer[64 * 1024];
    while (in.good()) {
        in.read(buffer, sizeof(buffer));
        std::streamsize got = in.gcount();
        if (got <= 0) break;
        total += static_cast<std::uint64_t>(got);
        for (std::streamsize i = 0; i < got; ++i) {
            hash ^= static_cast<std::uint64_t>(static_cast<unsigned char>(buffer[i]));
            hash *= 1099511628211ull;
        }
    }
    if (out_size) *out_size = total;
    return hash;
}

void scan_tree(const std::filesystem::path& base_root, const std::filesystem::path& current,
               const std::string& category, const ScanOptions& options, ScanResult* out) {
    std::error_code ec;
    if (!std::filesystem::exists(current, ec)) return;

    std::vector<std::filesystem::directory_entry> children;
    std::filesystem::directory_options it_opts = std::filesystem::directory_options::skip_permission_denied;
    if (options.recursive) {
        for (std::filesystem::recursive_directory_iterator it(current, it_opts, ec), end; it != end; it.increment(ec)) {
            if (ec) { out->warnings.push_back("Tarama hatası: " + ec.message()); ec.clear(); continue; }
            if (it->is_regular_file(ec)) children.push_back(*it);
        }
    } else {
        for (std::filesystem::directory_iterator it(current, it_opts, ec), end; it != end; it.increment(ec)) {
            if (ec) { out->warnings.push_back("Tarama hatası: " + ec.message()); ec.clear(); continue; }
            if (it->is_regular_file(ec)) children.push_back(*it);
        }
    }

    std::sort(children.begin(), children.end(), [](const auto& a, const auto& b) {
        return a.path().generic_string() < b.path().generic_string();
    });

    for (const auto& entry : children) {
        const auto& p = entry.path();
        if (!has_extension(p, to_lower_ascii(options.extension))) continue;
        ScanEntry se;
        se.category = category;
        se.absolute_path = p;
        se.relative_path = normalize_rel_path(std::filesystem::relative(p, base_root, ec));
        if (ec) { se.relative_path = normalize_rel_path(p.filename()); ec.clear(); }
        se.content_hash = hash_file(p, &se.size_bytes);
        out->total_bytes += se.size_bytes;
        out->entries.push_back(std::move(se));
    }
}

} // namespace

std::string normalize_rel_path(const std::filesystem::path& p) {
    std::string s = p.generic_string();
    // Remove leading "./" if any.
    while (s.rfind("./", 0) == 0) s.erase(0, 2);
    return s;
}

ScanResult scan_training_set(const std::filesystem::path& root, const ScanOptions& options) {
    ScanResult result;
    result.root = root;
    std::error_code ec;

    const std::filesystem::path core = root / "Core";
    if (options.include_core && std::filesystem::exists(core, ec) && std::filesystem::is_directory(core, ec)) {
        scan_tree(root, core, "Core", options, &result);
    } else if (options.include_core) {
        result.warnings.push_back("Core dizini bulunamadı veya dizin değil.");
    }

    const std::filesystem::path all = root / "All";
    if (options.include_all && std::filesystem::exists(all, ec) && std::filesystem::is_directory(all, ec)) {
        std::vector<std::filesystem::directory_entry> categories;
        for (std::filesystem::directory_iterator it(all, std::filesystem::directory_options::skip_permission_denied, ec), end;
             it != end; it.increment(ec)) {
            if (ec) { result.warnings.push_back("All tarama hatası: " + ec.message()); ec.clear(); continue; }
            if (it->is_directory(ec)) categories.push_back(*it);
        }
        std::sort(categories.begin(), categories.end(), [](const auto& a, const auto& b) {
            return a.path().filename().generic_string() < b.path().filename().generic_string();
        });
        for (const auto& cat : categories) {
            const std::string name = cat.path().filename().generic_string();
            scan_tree(root, cat.path(), name, options, &result);
        }
    } else if (options.include_all) {
        result.warnings.push_back("All dizini bulunamadı veya dizin değil.");
    }

    std::sort(result.entries.begin(), result.entries.end(), [](const ScanEntry& a, const ScanEntry& b) {
        if (a.category != b.category) return a.category < b.category;
        return a.relative_path < b.relative_path;
    });

    return result;
}

} // namespace cls
