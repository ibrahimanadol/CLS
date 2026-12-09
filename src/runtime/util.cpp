#include "cls/util.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <system_error>

#if defined(_WIN32)
#include <windows.h>
#endif

namespace cls {

std::string trim(std::string_view text) {
    std::size_t begin = 0;
    while (begin < text.size() && std::isspace(static_cast<unsigned char>(text[begin]))) ++begin;
    std::size_t end = text.size();
    while (end > begin && std::isspace(static_cast<unsigned char>(text[end - 1]))) --end;
    return std::string(text.substr(begin, end - begin));
}

std::string to_lower(std::string_view text) {
    std::string out(text);
    std::transform(out.begin(), out.end(), out.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return out;
}

bool starts_with(std::string_view text, std::string_view prefix) {
    return text.size() >= prefix.size() && text.substr(0, prefix.size()) == prefix;
}

bool ends_with(std::string_view text, std::string_view suffix) {
    return text.size() >= suffix.size() && text.substr(text.size() - suffix.size()) == suffix;
}

std::vector<std::string> split(std::string_view text, char delimiter) {
    std::vector<std::string> parts;
    std::size_t start = 0;
    while (start <= text.size()) {
        const std::size_t pos = text.find(delimiter, start);
        if (pos == std::string_view::npos) {
            parts.emplace_back(text.substr(start));
            break;
        }
        parts.emplace_back(text.substr(start, pos - start));
        start = pos + 1;
    }
    return parts;
}

std::uint64_t parse_u64(std::string_view text, std::string_view what) {
    const std::string value = trim(text);
    if (value.empty()) throw Error("missing value for " + std::string(what));
    std::uint64_t out = 0;
    const auto result = std::from_chars(value.data(), value.data() + value.size(), out);
    if (result.ec != std::errc() || result.ptr != value.data() + value.size()) {
        throw Error("invalid " + std::string(what) + ": '" + value + "'");
    }
    return out;
}

std::int64_t parse_i64(std::string_view text, std::string_view what) {
    const std::string value = trim(text);
    if (value.empty()) throw Error("missing value for " + std::string(what));
    std::int64_t out = 0;
    const auto result = std::from_chars(value.data(), value.data() + value.size(), out);
    if (result.ec != std::errc() || result.ptr != value.data() + value.size()) {
        throw Error("invalid " + std::string(what) + ": '" + value + "'");
    }
    return out;
}

double parse_double(std::string_view text, std::string_view what) {
    const std::string value = trim(text);
    if (value.empty()) throw Error("missing value for " + std::string(what));
    char* end = nullptr;
    errno = 0;
    const double out = std::strtod(value.c_str(), &end);
    if (errno != 0 || end != value.c_str() + value.size() || !std::isfinite(out)) {
        throw Error("invalid " + std::string(what) + ": '" + value + "'");
    }
    return out;
}

std::string format_bytes(std::uint64_t bytes) {
    static const char* kUnits[] = {"B", "KiB", "MiB", "GiB", "TiB"};
    double value = static_cast<double>(bytes);
    std::size_t unit = 0;
    while (value >= 1024.0 && unit + 1 < std::size(kUnits)) {
        value /= 1024.0;
        ++unit;
    }
    char buffer[64];
    if (unit == 0) {
        std::snprintf(buffer, sizeof(buffer), "%llu B", static_cast<unsigned long long>(bytes));
    } else {
        std::snprintf(buffer, sizeof(buffer), "%.1f %s", value, kUnits[unit]);
    }
    return buffer;
}

std::string format_duration(double seconds) {
    char buffer[64];
    if (seconds < 1.0) {
        std::snprintf(buffer, sizeof(buffer), "%.1f ms", seconds * 1000.0);
    } else if (seconds < 60.0) {
        std::snprintf(buffer, sizeof(buffer), "%.2f s", seconds);
    } else {
        std::snprintf(buffer, sizeof(buffer), "%.1f min", seconds / 60.0);
    }
    return buffer;
}

std::filesystem::path path_from_utf8(std::string_view text) {
#if defined(__cpp_lib_char8_t)
    return std::filesystem::path(std::u8string(reinterpret_cast<const char8_t*>(text.data()),
                                                reinterpret_cast<const char8_t*>(text.data()) + text.size()));
#else
    return std::filesystem::u8path(text.begin(), text.end());
#endif
}

std::string path_to_utf8(const std::filesystem::path& path) {
    const auto text = path.u8string();
    return std::string(reinterpret_cast<const char*>(text.data()), text.size());
}

std::string read_text_file(const std::filesystem::path& path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) throw Error("cannot open file: " + path_to_utf8(path));
    std::string data((std::istreambuf_iterator<char>(stream)), std::istreambuf_iterator<char>());
    if (stream.bad()) throw Error("failed while reading file: " + path_to_utf8(path));
    return data;
}

std::vector<std::uint8_t> read_binary_file(const std::filesystem::path& path) {
    std::ifstream stream(path, std::ios::binary | std::ios::ate);
    if (!stream) throw Error("cannot open file: " + path_to_utf8(path));
    const std::streamoff size = stream.tellg();
    if (size < 0) throw Error("cannot determine file size: " + path_to_utf8(path));
    std::vector<std::uint8_t> data(static_cast<std::size_t>(size));
    stream.seekg(0);
    if (!data.empty()) stream.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(data.size()));
    if (!stream) throw Error("failed while reading file: " + path_to_utf8(path));
    return data;
}

void write_file_atomic(const std::filesystem::path& path, const void* data, std::size_t size) {
    std::filesystem::path temp = path;
    temp += ".tmp";
#if defined(_WIN32)
    {
        std::ofstream stream(temp, std::ios::binary | std::ios::trunc);
        if (!stream) throw Error("cannot create file: " + path_to_utf8(temp));
        stream.write(static_cast<const char*>(data), static_cast<std::streamsize>(size));
        stream.flush();
        if (!stream) throw Error("failed while writing file: " + path_to_utf8(temp));
    }
    if (!MoveFileExW(temp.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        const DWORD code = GetLastError();
        std::filesystem::remove(temp);
        throw Error("cannot replace file: " + path_to_utf8(path) + " (win32=" + std::to_string(code) + ")");
    }
#else
    {
        std::ofstream stream(temp, std::ios::binary | std::ios::trunc);
        if (!stream) throw Error("cannot create file: " + path_to_utf8(temp));
        stream.write(static_cast<const char*>(data), static_cast<std::streamsize>(size));
        stream.flush();
        if (!stream) throw Error("failed while writing file: " + path_to_utf8(temp));
    }
    std::error_code ec;
    std::filesystem::rename(temp, path, ec);
    if (ec) {
        std::filesystem::remove(temp);
        throw Error("cannot replace file: " + path_to_utf8(path) + ": " + ec.message());
    }
#endif
}

} // namespace cls
