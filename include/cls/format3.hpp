#pragma once

#include <cstddef>
#include <cstdint>

// CLS3 is a self-describing, mmap-friendly model container. All integers are
// little-endian. Sections are 64-byte aligned. The format is intentionally
// simple enough to inspect and validate from a small C/C++ implementation.
namespace cls {

inline constexpr std::uint32_t kCls3Version = 1;
inline constexpr std::uint32_t kCls3Alignment = 64;
inline constexpr std::uint64_t kCls3MaxSectionCount = 64;
inline constexpr std::uint64_t kCls3MaxTensorRank = 4;
inline constexpr std::uint64_t kCls3MaxTensors = 1'000'000;
inline constexpr std::uint64_t kCls3MaxExperts = 100'000;

enum class SectionType : std::uint32_t {
    Metadata = 1,
    Tokenizer = 2,
    TensorTable = 3,
    TensorData = 4,
    ExpertTable = 5,
};

enum class DType : std::uint32_t {
    F32 = 0,
    F16 = 1,
    BF16 = 2,
    Q8_0 = 3,
    Q4_0 = 4,
};

const char* dtype_name(DType dtype);
bool dtype_from_name(const char* name, DType& out);
std::uint64_t dtype_element_size(DType dtype);
// Bytes needed for `count` elements, including quantization block padding.
std::uint64_t dtype_byte_size(DType dtype, std::uint64_t count);

#pragma pack(push, 1)
struct FileHeader {
    std::uint8_t magic[4];
    std::uint16_t version;
    std::uint16_t header_size;
    std::uint32_t flags;
    std::uint32_t section_count;
    std::uint32_t reserved;
    std::uint64_t file_size;
    std::uint64_t file_hash;
    std::uint64_t reserved2;
    std::uint32_t reserved3;
};
static_assert(sizeof(FileHeader) == 48, "CLS3 header layout changed");

struct SectionEntry {
    std::uint32_t type;
    std::uint32_t flags;
    std::uint64_t offset;
    std::uint64_t size;
    std::uint64_t hash;
};
static_assert(sizeof(SectionEntry) == 32, "CLS3 section entry layout changed");

struct TensorEntry {
    char name[64];
    std::uint32_t dtype;
    std::uint32_t rank;
    std::uint64_t dims[4];
    std::uint64_t offset; // relative to the tensor-data section
    std::uint64_t size;
    std::uint64_t hash;
};
static_assert(sizeof(TensorEntry) == 128, "CLS3 tensor entry layout changed");

struct ExpertEntryRecord {
    char name[48];
    std::uint32_t type; // 0 = core, 1 = lora
    std::uint32_t rank;
    std::uint64_t param_offset;
    std::uint64_t param_count;
    float weight;
    std::uint32_t reserved;
};
static_assert(sizeof(ExpertEntryRecord) == 80, "CLS3 expert entry layout changed");

struct FileFooter {
    std::uint8_t magic[4];
    std::uint32_t version;
    std::uint32_t section_count;
    std::uint64_t file_hash;
    std::uint64_t reserved;
    std::uint32_t reserved2;
};
static_assert(sizeof(FileFooter) == 32, "CLS3 footer layout changed");
#pragma pack(pop)

inline constexpr char kCls3Magic[4] = {'C', 'L', 'S', '3'};
inline constexpr char kCls3FooterMagic[4] = {'F', 'I', 'M', '3'};

} // namespace cls
