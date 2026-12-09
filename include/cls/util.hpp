#pragma once

#include <cstdint>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace cls {

class Error : public std::runtime_error {
public:
    explicit Error(const std::string& what) : std::runtime_error(what) {}
};

template <typename T>
inline bool checked_add(T a, T b, T& out) {
    if (b > std::numeric_limits<T>::max() - a) return false;
    out = static_cast<T>(a + b);
    return true;
}

template <typename T>
inline bool checked_mul(T a, T b, T& out) {
    if (a != 0 && b > std::numeric_limits<T>::max() / a) return false;
    out = static_cast<T>(a * b);
    return true;
}

inline std::uint64_t fnv1a64(const void* data, std::size_t size) {
    constexpr std::uint64_t kOffset = 1469598103934665603ull;
    constexpr std::uint64_t kPrime = 1099511628211ull;
    const auto* bytes = static_cast<const unsigned char*>(data);
    std::uint64_t hash = kOffset;
    for (std::size_t i = 0; i < size; ++i) {
        hash ^= bytes[i];
        hash *= kPrime;
    }
    return hash;
}

inline std::uint64_t fnv1a64(std::string_view text) {
    return fnv1a64(text.data(), text.size());
}

std::string trim(std::string_view text);
std::string to_lower(std::string_view text);
bool starts_with(std::string_view text, std::string_view prefix);
bool ends_with(std::string_view text, std::string_view suffix);
std::vector<std::string> split(std::string_view text, char delimiter);

// Strict numeric parsing. The whole string must be consumed.
std::uint64_t parse_u64(std::string_view text, std::string_view what);
std::int64_t parse_i64(std::string_view text, std::string_view what);
double parse_double(std::string_view text, std::string_view what);

std::string format_bytes(std::uint64_t bytes);
std::string format_duration(double seconds);

std::filesystem::path path_from_utf8(std::string_view text);
std::string path_to_utf8(const std::filesystem::path& path);

std::string read_text_file(const std::filesystem::path& path);
std::vector<std::uint8_t> read_binary_file(const std::filesystem::path& path);

// Writes a temporary file next to the target and atomically replaces the
// target. The target directory must exist.
void write_file_atomic(const std::filesystem::path& path, const void* data, std::size_t size);

inline std::string hex_u64(std::uint64_t value) {
    static constexpr char kDigits[] = "0123456789abcdef";
    std::string out(16, '0');
    for (int i = 15; i >= 0; --i) {
        out[static_cast<std::size_t>(i)] = kDigits[value & 0xFu];
        value >>= 4;
    }
    return out;
}

} // namespace cls
