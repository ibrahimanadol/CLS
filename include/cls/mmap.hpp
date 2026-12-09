#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#if defined(__EMSCRIPTEN__)
#include <vector>
#endif

namespace cls {

class ReadOnlyMMap {
public:
    ReadOnlyMMap() = default;
    ~ReadOnlyMMap();
    ReadOnlyMMap(const ReadOnlyMMap&) = delete;
    ReadOnlyMMap& operator=(const ReadOnlyMMap&) = delete;
    ReadOnlyMMap(ReadOnlyMMap&& other) noexcept;
    ReadOnlyMMap& operator=(ReadOnlyMMap&& other) noexcept;

    // Opens a file as read-only mapping. Never opens writable handles/mappings.
    bool open(const std::string& path, std::string* error = nullptr);
    void close();

    bool is_open() const { return data_ != nullptr; }
    const std::byte* data() const { return data_; }
    std::size_t size() const { return size_; }
    std::string_view bytes() const {
        return std::string_view(reinterpret_cast<const char*>(data_), size_);
    }

private:
    void reset() noexcept;

    const std::byte* data_ = nullptr;
    std::size_t size_ = 0;
#if defined(_WIN32)
    void* file_handle_ = nullptr;    // HANDLE
    void* mapping_handle_ = nullptr; // HANDLE
#elif defined(__EMSCRIPTEN__)
    std::vector<std::byte> owned_data_;
#else
    int fd_ = -1;
#endif
};

} // namespace cls
