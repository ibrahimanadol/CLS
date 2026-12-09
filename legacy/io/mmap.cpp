#include "cls/mmap.hpp"

#include <cstddef>
#include <fstream>
#include <string>
#include <utility>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#elif defined(__EMSCRIPTEN__)
// Emscripten's virtual filesystem does not provide the same lazy file paging as
// desktop mmap; use a read-only owned buffer for the small WASM target.
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace cls {

namespace {
void set_error(std::string* error, const std::string& message) {
    if (error) *error = message;
}

#if defined(_WIN32)
std::wstring utf8_to_wide(const std::string& utf8) {
    if (utf8.empty()) return std::wstring();
    int len = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, utf8.c_str(), -1, nullptr, 0);
    if (len <= 0) {
        // Fallback: best effort with system ACP behavior disabled by returning empty.
        return std::wstring();
    }
    std::wstring wide(static_cast<size_t>(len), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, utf8.c_str(), -1, wide.data(), len);
    wide.resize(static_cast<size_t>(len - 1));
    return wide;
}
#endif
} // namespace

ReadOnlyMMap::~ReadOnlyMMap() { close(); }

ReadOnlyMMap::ReadOnlyMMap(ReadOnlyMMap&& other) noexcept {
    data_ = other.data_;
    size_ = other.size_;
#if defined(_WIN32)
    file_handle_ = other.file_handle_;
    mapping_handle_ = other.mapping_handle_;
    other.file_handle_ = nullptr;
    other.mapping_handle_ = nullptr;
#elif defined(__EMSCRIPTEN__)
    owned_data_ = std::move(other.owned_data_);
    data_ = owned_data_.empty() ? nullptr : owned_data_.data();
    other.data_ = nullptr; other.size_ = 0;
#else
    fd_ = other.fd_;
    other.fd_ = -1;
#endif
    other.data_ = nullptr;
    other.size_ = 0;
}

ReadOnlyMMap& ReadOnlyMMap::operator=(ReadOnlyMMap&& other) noexcept {
    if (this == &other) return *this;
    close();
    data_ = other.data_;
    size_ = other.size_;
#if defined(_WIN32)
    file_handle_ = other.file_handle_;
    mapping_handle_ = other.mapping_handle_;
    other.file_handle_ = nullptr;
    other.mapping_handle_ = nullptr;
#elif defined(__EMSCRIPTEN__)
    owned_data_ = std::move(other.owned_data_);
    data_ = owned_data_.empty() ? nullptr : owned_data_.data();
    other.data_ = nullptr; other.size_ = 0;
#else
    fd_ = other.fd_;
    other.fd_ = -1;
#endif
    other.data_ = nullptr;
    other.size_ = 0;
    return *this;
}

bool ReadOnlyMMap::open(const std::string& path, std::string* error) {
    close();
#if defined(_WIN32)
    std::wstring wide = utf8_to_wide(path);
    if (wide.empty()) {
        set_error(error, "Path UTF-8 dönüştürülemedi: " + path);
        return false;
    }
    HANDLE file = CreateFileW(wide.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                              FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file == INVALID_HANDLE_VALUE) {
        set_error(error, "Dosya açılamadı (read-only): " + path);
        return false;
    }

    LARGE_INTEGER file_size{};
    if (!GetFileSizeEx(file, &file_size) || file_size.QuadPart < 0) {
        CloseHandle(file);
        set_error(error, "Dosya boyutu okunamadı: " + path);
        return false;
    }
    if (file_size.QuadPart == 0) {
        // Empty file: keep as opened-but-empty view.
        file_handle_ = file;
        mapping_handle_ = nullptr;
        data_ = nullptr;
        size_ = 0;
        return true;
    }

    HANDLE mapping = CreateFileMappingW(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (mapping == nullptr) {
        CloseHandle(file);
        set_error(error, "Read-only mapping oluşturulamadı: " + path);
        return false;
    }

    void* view = MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0);
    if (view == nullptr) {
        CloseHandle(mapping);
        CloseHandle(file);
        set_error(error, "MapViewOfFile(FILE_MAP_READ) başarısız: " + path);
        return false;
    }

    file_handle_ = file;
    mapping_handle_ = mapping;
    data_ = static_cast<const std::byte*>(view);
    size_ = static_cast<std::size_t>(file_size.QuadPart);
    return true;
#elif defined(__EMSCRIPTEN__)
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) { set_error(error, "Read-only dosya acilamadi: " + path); return false; }
    const auto end = in.tellg();
    if (end < 0) { set_error(error, "Dosya boyutu alinamadi: " + path); return false; }
    owned_data_.resize(static_cast<std::size_t>(end));
    in.seekg(0, std::ios::beg);
    if (!owned_data_.empty()) in.read(reinterpret_cast<char*>(owned_data_.data()), static_cast<std::streamsize>(owned_data_.size()));
    if (!in && !in.eof()) { owned_data_.clear(); set_error(error, "Dosya okunamadi: " + path); return false; }
    data_ = owned_data_.empty() ? nullptr : owned_data_.data();
    size_ = owned_data_.size();
    return true;
#else
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) {
        set_error(error, "Dosya açılamadı (read-only): " + path);
        return false;
    }
    struct stat st {};
    if (::fstat(fd_, &st) != 0 || st.st_size < 0) {
        ::close(fd_);
        fd_ = -1;
        set_error(error, "Dosya boyutu okunamadı: " + path);
        return false;
    }
    if (st.st_size == 0) {
        size_ = 0;
        data_ = nullptr;
        return true;
    }
    void* view = ::mmap(nullptr, static_cast<size_t>(st.st_size), PROT_READ, MAP_PRIVATE, fd_, 0);
    if (view == MAP_FAILED) {
        ::close(fd_);
        fd_ = -1;
        set_error(error, "mmap(PROT_READ) başarısız: " + path);
        return false;
    }
    data_ = static_cast<const std::byte*>(view);
    size_ = static_cast<size_t>(st.st_size);
    return true;
#endif
}

void ReadOnlyMMap::close() {
#if defined(_WIN32)
    if (data_ != nullptr) {
        UnmapViewOfFile(data_);
    }
    if (mapping_handle_ != nullptr) {
        CloseHandle(static_cast<HANDLE>(mapping_handle_));
    }
    if (file_handle_ != nullptr) {
        CloseHandle(static_cast<HANDLE>(file_handle_));
    }
#elif defined(__EMSCRIPTEN__)
    owned_data_.clear();
#else
    if (data_ != nullptr && size_ > 0) {
        ::munmap(const_cast<std::byte*>(data_), size_);
    }
    if (fd_ >= 0) {
        ::close(fd_);
    }
#endif
    reset();
}

void ReadOnlyMMap::reset() noexcept {
    data_ = nullptr;
    size_ = 0;
#if defined(_WIN32)
    file_handle_ = nullptr;
    mapping_handle_ = nullptr;
#elif defined(__EMSCRIPTEN__)
    owned_data_.clear();
#else
    fd_ = -1;
#endif
}

} // namespace cls
