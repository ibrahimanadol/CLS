#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace cls {

inline constexpr std::array<char, 4> kMagic = {'C', 'L', 'S', '2'};
inline constexpr std::uint32_t kFormatVersion = 1;
inline constexpr std::uint32_t kDefaultAlignment = 64;

enum class BlockKind : std::uint32_t {
    Core = 1,
    Expert = 2,
    Metadata = 3,
    Weights = 4, // learned model parameters (e.g. byte n-gram tables)
    Neural = 5,  // native recurrent neural model payload
};

enum class DType : std::uint32_t {
    FP32 = 1,
    FP16 = 2,
    Q8 = 3,
    Q4 = 4,
};

#pragma pack(push, 1)
struct FileHeader {
    std::array<char, 4> magic = kMagic;
    std::uint32_t version = kFormatVersion;
    std::uint32_t header_size = sizeof(FileHeader);
    std::uint32_t flags = 0;
    std::uint64_t file_size = 0;
    std::uint32_t block_count = 0;
    std::uint32_t reserved = 0;
    std::uint64_t block_table_offset = 0;
    std::uint64_t block_table_size = 0;
    std::uint64_t build_timestamp_utc = 0;
};

struct BlockEntry {
    std::uint64_t id = 0;
    BlockKind kind = BlockKind::Metadata;
    DType dtype = DType::FP32;
    std::uint64_t offset = 0;
    std::uint64_t size = 0;
    std::uint64_t content_hash = 0; // FNV-1a 64 for now
    std::array<char, 64> name = {};
};

struct FileFooter {
    std::uint64_t checksum = 0; // simple FNV-1a over header+table+payload
    std::uint64_t reserved = 0;
};
#pragma pack(pop)

static_assert(sizeof(FileHeader) == 56, "FileHeader must be stable");
static_assert(sizeof(BlockEntry) == 104, "BlockEntry must be stable");

inline std::uint64_t fnv1a64(const void* data, std::size_t size) {
    const auto* bytes = static_cast<const unsigned char*>(data);
    std::uint64_t hash = 14695981039346656037ull;
    for (std::size_t i = 0; i < size; ++i) {
        hash ^= static_cast<std::uint64_t>(bytes[i]);
        hash *= 1099511628211ull;
    }
    return hash;
}

inline std::uint64_t align_up_u64(std::uint64_t value, std::uint64_t alignment) {
    if (alignment == 0) return value;
    const std::uint64_t rem = value % alignment;
    return rem == 0 ? value : (value + (alignment - rem));
}

} // namespace cls
