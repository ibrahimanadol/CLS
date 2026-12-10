#include "cls/cls3.hpp"
#include "cls/log.hpp"
#include "cls/util.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <set>
#include <sstream>

#if defined(_WIN32)
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace cls {

const char* dtype_name(DType dtype) {
    switch (dtype) {
    case DType::F32: return "f32";
    case DType::F16: return "f16";
    case DType::BF16: return "bf16";
    case DType::Q8_0: return "q8_0";
    case DType::Q4_0: return "q4_0";
    }
    return "unknown";
}

bool dtype_from_name(const char* name, DType& out) {
    if (!name) return false;
    if (std::strcmp(name, "f32") == 0) { out = DType::F32; return true; }
    if (std::strcmp(name, "f16") == 0) { out = DType::F16; return true; }
    if (std::strcmp(name, "bf16") == 0) { out = DType::BF16; return true; }
    if (std::strcmp(name, "q8_0") == 0) { out = DType::Q8_0; return true; }
    if (std::strcmp(name, "q4_0") == 0) { out = DType::Q4_0; return true; }
    return false;
}

std::uint64_t dtype_element_size(DType dtype) {
    switch (dtype) {
    case DType::F32: return 4;
    case DType::F16:
    case DType::BF16: return 2;
    case DType::Q8_0: return 34;
    case DType::Q4_0: return 18;
    }
    return 0;
}

std::uint64_t dtype_byte_size(DType dtype, std::uint64_t count) {
    switch (dtype) {
    case DType::F32:
    case DType::F16:
    case DType::BF16: {
        std::uint64_t bytes = 0;
        if (!checked_mul(count, dtype_element_size(dtype), bytes)) {
            throw Error("tensor size overflow");
        }
        return bytes;
    }
    case DType::Q8_0:
    case DType::Q4_0: {
        const std::uint64_t blocks = (count + 31) / 32;
        std::uint64_t bytes = 0;
        if (!checked_mul(blocks, dtype_element_size(dtype), bytes)) {
            throw Error("quantized tensor size overflow");
        }
        return bytes;
    }
    }
    throw Error("unsupported tensor dtype");
}

const char* verify_mode_name(VerifyMode mode) {
    switch (mode) {
    case VerifyMode::None: return "none";
    case VerifyMode::Header: return "header";
    case VerifyMode::Full: return "full";
    }
    return "header";
}

std::uint64_t TensorInfo::element_count() const {
    std::uint64_t count = 1;
    for (const auto dim : shape) {
        if (!checked_mul(count, dim, count)) throw Error("tensor element count overflow: " + name);
    }
    return count;
}

namespace {

#if defined(_WIN32)
class Mapping {
public:
    ~Mapping() { close(); }
    void open(const std::filesystem::path& path) {
        file_ = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                            FILE_ATTRIBUTE_NORMAL, nullptr);
        if (file_ == INVALID_HANDLE_VALUE) {
            throw Error("cannot open model file: " + path_to_utf8(path) +
                        " (win32=" + std::to_string(GetLastError()) + ")");
        }
        LARGE_INTEGER size{};
        if (!GetFileSizeEx(file_, &size) || size.QuadPart < 0) {
            close();
            throw Error("cannot determine model size: " + path_to_utf8(path));
        }
        size_ = static_cast<std::uint64_t>(size.QuadPart);
        if (size_ == 0) {
            close();
            throw Error("model file is empty: " + path_to_utf8(path));
        }
        mapping_ = CreateFileMappingW(file_, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!mapping_) {
            close();
            throw Error("cannot map model file: " + path_to_utf8(path) +
                        " (win32=" + std::to_string(GetLastError()) + ")");
        }
        data_ = static_cast<const std::uint8_t*>(MapViewOfFile(mapping_, FILE_MAP_READ, 0, 0, 0));
        if (!data_) {
            close();
            throw Error("cannot map model view: " + path_to_utf8(path) +
                        " (win32=" + std::to_string(GetLastError()) + ")");
        }
    }
    void close() {
        if (data_) { UnmapViewOfFile(data_); data_ = nullptr; }
        if (mapping_) { CloseHandle(mapping_); mapping_ = nullptr; }
        if (file_ != INVALID_HANDLE_VALUE) { CloseHandle(file_); file_ = INVALID_HANDLE_VALUE; }
        size_ = 0;
    }
    const std::uint8_t* data() const { return data_; }
    std::uint64_t size() const { return size_; }
private:
    HANDLE file_ = INVALID_HANDLE_VALUE;
    HANDLE mapping_ = nullptr;
    const std::uint8_t* data_ = nullptr;
    std::uint64_t size_ = 0;
};
#else
class Mapping {
public:
    ~Mapping() { close(); }
    void open(const std::filesystem::path& path) {
        fd_ = ::open(path.c_str(), O_RDONLY);
        if (fd_ < 0) throw Error("cannot open model file: " + path_to_utf8(path));
        struct stat st {};
        if (fstat(fd_, &st) != 0 || st.st_size <= 0) {
            close();
            throw Error("cannot determine model size: " + path_to_utf8(path));
        }
        size_ = static_cast<std::uint64_t>(st.st_size);
        void* view = mmap(nullptr, static_cast<std::size_t>(size_), PROT_READ, MAP_PRIVATE, fd_, 0);
        if (view == MAP_FAILED) {
            close();
            throw Error("cannot map model file: " + path_to_utf8(path));
        }
        data_ = static_cast<const std::uint8_t*>(view);
    }
    void close() {
        if (data_) { munmap(const_cast<std::uint8_t*>(data_), static_cast<std::size_t>(size_)); data_ = nullptr; }
        if (fd_ >= 0) { ::close(fd_); fd_ = -1; }
        size_ = 0;
    }
    const std::uint8_t* data() const { return data_; }
    std::uint64_t size() const { return size_; }
private:
    int fd_ = -1;
    const std::uint8_t* data_ = nullptr;
    std::uint64_t size_ = 0;
};
#endif

std::string read_fixed_string(const char* data, std::size_t capacity) {
    std::size_t length = 0;
    while (length < capacity && data[length] != '\0') ++length;
    return std::string(data, length);
}

void copy_fixed_string(char* target, std::size_t capacity, const std::string& value) {
    if (value.size() >= capacity) {
        throw Error("name is too long (max " + std::to_string(capacity - 1) + " bytes): " + value);
    }
    std::memset(target, 0, capacity);
    std::memcpy(target, value.data(), value.size());
}

template <typename T>
const T* at(const std::uint8_t* base, std::uint64_t size, std::uint64_t offset, std::string_view what) {
    std::uint64_t end = 0;
    if (!checked_add(offset, static_cast<std::uint64_t>(sizeof(T)), end) || end > size) {
        throw Error("truncated " + std::string(what));
    }
    return reinterpret_cast<const T*>(base + offset);
}

float half_to_float(std::uint16_t half) {
    const std::uint32_t sign = (half & 0x8000u) << 16;
    const std::uint32_t exponent = (half >> 10) & 0x1Fu;
    const std::uint32_t mantissa = half & 0x3FFu;
    std::uint32_t bits = 0;
    if (exponent == 0) {
        if (mantissa == 0) {
            bits = sign;
        } else {
            float value = static_cast<float>(mantissa) / 1024.0f;
            value *= std::ldexp(1.0f, -14);
            if (sign) value = -value;
            return value;
        }
    } else if (exponent == 31) {
        bits = sign | 0x7F800000u | (mantissa << 13);
    } else {
        bits = sign | ((exponent + 127 - 15) << 23) | (mantissa << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

float bf16_to_float(std::uint16_t value) {
    const std::uint32_t bits = static_cast<std::uint32_t>(value) << 16;
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

} // namespace

struct ModelFile::Impl {
    Mapping mapping;
    FileHeader header{};
    std::vector<SectionEntry> sections;
    std::map<std::string, std::string> metadata;
    std::vector<TensorInfo> tensors;
    std::vector<ExpertInfo> experts;
    std::vector<std::uint8_t> tokenizer;
    std::filesystem::path path;
    VerifyMode verify_mode = VerifyMode::Header;

    const SectionEntry* section(SectionType type) const {
        for (const auto& entry : sections) {
            if (entry.type == static_cast<std::uint32_t>(type)) return &entry;
        }
        return nullptr;
    }
};

ModelFile::ModelFile() : impl_(std::make_unique<Impl>()) {}
ModelFile::~ModelFile() = default;
ModelFile::ModelFile(ModelFile&&) noexcept = default;
ModelFile& ModelFile::operator=(ModelFile&&) noexcept = default;

bool ModelFile::is_open() const { return impl_ && impl_->mapping.size() != 0; }
const std::filesystem::path& ModelFile::path() const { return impl_->path; }
std::uint64_t ModelFile::file_size() const { return impl_->mapping.size(); }
std::uint32_t ModelFile::model_version() const { return impl_->header.version; }
const std::map<std::string, std::string>& ModelFile::metadata() const { return impl_->metadata; }
const std::vector<TensorInfo>& ModelFile::tensors() const { return impl_->tensors; }
const std::vector<ExpertInfo>& ModelFile::experts() const { return impl_->experts; }
const std::vector<std::uint8_t>& ModelFile::tokenizer_section() const { return impl_->tokenizer; }

std::string ModelFile::metadata_value(std::string_view key, std::string default_value) const {
    const auto it = impl_->metadata.find(std::string(key));
    return it == impl_->metadata.end() ? std::move(default_value) : it->second;
}

const TensorInfo* ModelFile::find_tensor(std::string_view name) const {
    for (const auto& tensor : impl_->tensors) {
        if (tensor.name == name) return &tensor;
    }
    return nullptr;
}

const float* ModelFile::f32_data(std::string_view name) const {
    const TensorInfo* tensor = find_tensor(name);
    if (!tensor) throw Error("tensor not found: " + std::string(name));
    if (tensor->dtype != DType::F32) {
        throw Error("tensor '" + tensor->name + "' is " + dtype_name(tensor->dtype) + ", expected f32");
    }
    return reinterpret_cast<const float*>(tensor->data);
}

std::vector<float> ModelFile::tensor_as_f32(std::string_view name) const {
    const TensorInfo* tensor = find_tensor(name);
    if (!tensor) throw Error("tensor not found: " + std::string(name));
    const std::uint64_t count = tensor->element_count();
    std::vector<float> out(static_cast<std::size_t>(count));
    if (tensor->dtype == DType::F32) {
        std::memcpy(out.data(), tensor->data, static_cast<std::size_t>(count * 4));
    } else if (tensor->dtype == DType::F16) {
        const auto* source = reinterpret_cast<const std::uint16_t*>(tensor->data);
        for (std::uint64_t i = 0; i < count; ++i) out[i] = half_to_float(source[i]);
    } else if (tensor->dtype == DType::BF16) {
        const auto* source = reinterpret_cast<const std::uint16_t*>(tensor->data);
        for (std::uint64_t i = 0; i < count; ++i) out[i] = bf16_to_float(source[i]);
    } else if (tensor->dtype == DType::Q8_0) {
        // 32 values per block: fp16 scale followed by 32 signed int8 values.
        const std::uint64_t blocks = (count + 31) / 32;
        const auto* source = tensor->data;
        std::uint64_t written = 0;
        for (std::uint64_t block = 0; block < blocks; ++block) {
            std::uint16_t scale_bits = 0;
            std::memcpy(&scale_bits, source, sizeof(scale_bits));
            const float scale = half_to_float(scale_bits);
            source += sizeof(scale_bits);
            const auto* values = reinterpret_cast<const std::int8_t*>(source);
            for (int i = 0; i < 32 && written < count; ++i, ++written) {
                out[written] = static_cast<float>(values[i]) * scale;
            }
            source += 32;
        }
    } else if (tensor->dtype == DType::Q4_0) {
        // 32 values per block: fp16 scale followed by 16 packed signed nibbles.
        const std::uint64_t blocks = (count + 31) / 32;
        const auto* source = tensor->data;
        std::uint64_t written = 0;
        for (std::uint64_t block = 0; block < blocks; ++block) {
            std::uint16_t scale_bits = 0;
            std::memcpy(&scale_bits, source, sizeof(scale_bits));
            const float scale = half_to_float(scale_bits);
            source += sizeof(scale_bits);
            for (int i = 0; i < 16 && written < count; ++i, ++written) {
                const std::uint8_t packed = source[i];
                const int low = packed & 0x0F;
                const int high = (packed >> 4) & 0x0F;
                out[written] = static_cast<float>(low <= 7 ? low : low - 16) * scale;
                if (written + 1 < count) {
                    ++written;
                    out[written] = static_cast<float>(high <= 7 ? high : high - 16) * scale;
                }
            }
            source += 16;
        }
    } else {
        throw Error("tensor '" + tensor->name + "' uses " + dtype_name(tensor->dtype) +
                    ", which is not supported by this build yet");
    }
    return out;
}

ModelFile ModelFile::open(const std::filesystem::path& path, VerifyMode mode) {
    ModelFile model;
    Impl& impl = *model.impl_;
    impl.path = path;
    impl.verify_mode = mode;
    impl.mapping.open(path);

    const std::uint8_t* base = impl.mapping.data();
    const std::uint64_t size = impl.mapping.size();
    const auto fail = [&](const std::string& message) -> ModelFile {
        throw Error(path_to_utf8(path) + ": " + message);
    };

    if (size < sizeof(FileHeader) + sizeof(FileFooter)) {
        fail("file is too small to be a CLS3 model");
    }
    std::memcpy(&impl.header, base, sizeof(FileHeader));
    if (std::memcmp(impl.header.magic, kCls3Magic, 4) != 0) fail("invalid CLS3 magic");
    if (impl.header.version != kCls3Version) {
        fail("unsupported CLS3 version " + std::to_string(impl.header.version));
    }
    if (impl.header.header_size != sizeof(FileHeader)) fail("invalid header size");
    if (impl.header.file_size != size) fail("file size mismatch in header");
    if (impl.header.section_count == 0 || impl.header.section_count > kCls3MaxSectionCount) {
        fail("invalid section count");
    }

    const FileFooter* footer = reinterpret_cast<const FileFooter*>(base + size - sizeof(FileFooter));
    if (std::memcmp(footer->magic, kCls3FooterMagic, 4) != 0) fail("invalid CLS3 footer");
    if (footer->version != kCls3Version) fail("invalid footer version");
    if (footer->section_count != impl.header.section_count) fail("footer section count mismatch");
    if (footer->file_hash != impl.header.file_hash) fail("footer checksum mismatch");

    const std::uint64_t directory_offset = impl.header.header_size;
    std::uint64_t directory_size = 0;
    if (!checked_mul(static_cast<std::uint64_t>(impl.header.section_count), sizeof(SectionEntry), directory_size)) {
        fail("section directory overflow");
    }
    std::uint64_t directory_end = 0;
    if (!checked_add(directory_offset, directory_size, directory_end) || directory_end > size - sizeof(FileFooter)) {
        fail("section directory out of bounds");
    }

    impl.sections.resize(impl.header.section_count);
    std::memcpy(impl.sections.data(), base + directory_offset, static_cast<std::size_t>(directory_size));

    std::set<std::uint32_t> seen_types;
    std::vector<SectionEntry> ordered = impl.sections;
    std::sort(ordered.begin(), ordered.end(), [](const SectionEntry& a, const SectionEntry& b) {
        return a.offset < b.offset;
    });
    std::uint64_t previous_end = directory_end;
    for (const auto& entry : ordered) {
        if (entry.type == 0 || entry.type > 5) fail("unknown section type");
        if (!seen_types.insert(entry.type).second) fail("duplicate section type");
        if (entry.offset % kCls3Alignment != 0) fail("misaligned section");
        std::uint64_t end = 0;
        if (!checked_add(entry.offset, entry.size, end) || end > size - sizeof(FileFooter)) {
            fail("section out of bounds");
        }
        if (entry.offset < previous_end) fail("overlapping sections");
        previous_end = end;
        if (mode == VerifyMode::Full) {
            const std::uint64_t actual = fnv1a64(base + entry.offset, static_cast<std::size_t>(entry.size));
            if (actual != entry.hash) fail("section checksum mismatch");
        }
    }

    if (mode == VerifyMode::Full) {
        const std::uint64_t actual = fnv1a64(base + directory_offset,
                                             static_cast<std::size_t>(directory_size) +
                                             (size - sizeof(FileFooter) - directory_end));
        if (actual != impl.header.file_hash) fail("file checksum mismatch");
    }

    const SectionEntry* metadata_section = impl.section(SectionType::Metadata);
    const SectionEntry* tokenizer_section = impl.section(SectionType::Tokenizer);
    const SectionEntry* table_section = impl.section(SectionType::TensorTable);
    const SectionEntry* data_section = impl.section(SectionType::TensorData);

    if (!metadata_section) fail("missing metadata section");
    impl.metadata = parse_metadata(base + metadata_section->offset,
                                   static_cast<std::size_t>(metadata_section->size));

    if (tokenizer_section) {
        impl.tokenizer.assign(base + tokenizer_section->offset,
                              base + tokenizer_section->offset + tokenizer_section->size);
    }

    if (table_section) {
        if (table_section->size % sizeof(TensorEntry) != 0) fail("tensor table size is invalid");
        const std::uint64_t count = table_section->size / sizeof(TensorEntry);
        if (count > kCls3MaxTensors) fail("too many tensors");
        if (count > 0 && !data_section) fail("tensor table exists without tensor data section");
        const std::uint64_t data_size = data_section ? data_section->size : 0;
        std::set<std::string> names;
        impl.tensors.reserve(static_cast<std::size_t>(count));
        for (std::uint64_t i = 0; i < count; ++i) {
            const auto* record = at<TensorEntry>(base, size, table_section->offset + i * sizeof(TensorEntry),
                                                 "tensor table");
            TensorInfo tensor;
            tensor.name = read_fixed_string(record->name, sizeof(record->name));
            if (tensor.name.empty()) fail("tensor with empty name");
            if (!names.insert(tensor.name).second) fail("duplicate tensor name: " + tensor.name);
            if (record->rank == 0 || record->rank > kCls3MaxTensorRank) fail("invalid tensor rank: " + tensor.name);
            if (record->dtype > static_cast<std::uint32_t>(DType::Q4_0)) fail("invalid tensor dtype");
            tensor.dtype = static_cast<DType>(record->dtype);
            tensor.shape.assign(record->dims, record->dims + record->rank);
            tensor.offset = record->offset;
            tensor.size = record->size;
            tensor.hash = record->hash;
            const std::uint64_t elements = tensor.element_count();
            const std::uint64_t expected = dtype_byte_size(tensor.dtype, elements);
            if (tensor.size < expected) fail("tensor data is too small: " + tensor.name);
            std::uint64_t end = 0;
            if (!checked_add(tensor.offset, tensor.size, end) || end > data_size) {
                fail("tensor data out of bounds: " + tensor.name);
            }
            if (tensor.offset % kCls3Alignment != 0) fail("misaligned tensor data: " + tensor.name);
            tensor.data = base + data_section->offset + tensor.offset;
            if (mode == VerifyMode::Full) {
                const std::uint64_t actual = fnv1a64(tensor.data, static_cast<std::size_t>(tensor.size));
                if (actual != tensor.hash) fail("tensor checksum mismatch: " + tensor.name);
            }
            impl.tensors.push_back(std::move(tensor));
        }
    }

    if (const SectionEntry* experts = impl.section(SectionType::ExpertTable)) {
        if (experts->size % sizeof(ExpertEntryRecord) != 0) fail("expert table size is invalid");
        const std::uint64_t count = experts->size / sizeof(ExpertEntryRecord);
        if (count > kCls3MaxExperts) fail("too many experts");
        impl.experts.reserve(static_cast<std::size_t>(count));
        std::set<std::string> expert_names;
        for (std::uint64_t i = 0; i < count; ++i) {
            const auto* record = at<ExpertEntryRecord>(base, size, experts->offset + i * sizeof(ExpertEntryRecord),
                                                       "expert table");
            ExpertInfo expert;
            expert.name = read_fixed_string(record->name, sizeof(record->name));
            expert.type = record->type;
            expert.rank = record->rank;
            expert.param_offset = record->param_offset;
            expert.param_count = record->param_count;
            expert.weight = record->weight;
            if (expert.name.empty()) fail("expert with empty name");
            if (!expert_names.insert(expert.name).second) fail("duplicate expert name: " + expert.name);
            if (expert.type > static_cast<std::uint32_t>(ExpertType::LoRA)) {
                fail("unsupported expert type: " + std::to_string(expert.type));
            }
            if (!std::isfinite(expert.weight)) fail("non-finite expert weight: " + expert.name);
            if (expert.type == static_cast<std::uint32_t>(ExpertType::Core) && expert.rank != 0) {
                fail("core expert rank must be zero: " + expert.name);
            }
            if (expert.type == static_cast<std::uint32_t>(ExpertType::LoRA) && expert.rank == 0) {
                fail("LoRA expert rank must be positive: " + expert.name);
            }
            if (expert.param_count > std::numeric_limits<std::uint64_t>::max() - expert.param_offset) {
                fail("expert parameter range overflows: " + expert.name);
            }
            impl.experts.push_back(std::move(expert));
        }
    }

    log_debug("Core:Loader", "opened {} ({} bytes, {} tensors, {} experts, verify={})", path_to_utf8(path),
              size, impl.tensors.size(), impl.experts.size(), verify_mode_name(mode));
    return model;
}

void ModelFile::verify_full() const {
    const std::uint8_t* base = impl_->mapping.data();
    const std::uint64_t size = impl_->mapping.size();
    const std::uint64_t directory_offset = impl_->header.header_size;
    const auto fail = [&](const std::string& message) {
        throw Error(path_to_utf8(impl_->path) + ": " + message);
    };

    std::uint64_t directory_size = 0;
    if (!checked_mul(static_cast<std::uint64_t>(impl_->header.section_count), sizeof(SectionEntry), directory_size)) {
        fail("section directory overflow");
    }
    std::uint64_t directory_end = 0;
    if (!checked_add(directory_offset, directory_size, directory_end)) fail("section directory overflow");

    for (const auto& entry : impl_->sections) {
        const std::uint64_t actual = fnv1a64(base + entry.offset, static_cast<std::size_t>(entry.size));
        if (actual != entry.hash) fail("section checksum mismatch");
    }
    const std::uint64_t actual = fnv1a64(base + directory_offset,
                                         static_cast<std::size_t>(directory_size) +
                                         (size - sizeof(FileFooter) - directory_end));
    if (actual != impl_->header.file_hash) fail("file checksum mismatch");
    for (const auto& tensor : impl_->tensors) {
        const std::uint64_t hash = fnv1a64(tensor.data, static_cast<std::size_t>(tensor.size));
        if (hash != tensor.hash) fail("tensor checksum mismatch: " + tensor.name);
    }
    log_info("Core:Verify", "full checksum verification passed ({} tensors)", impl_->tensors.size());
}

// ---------------------------------------------------------------------------
// Writer

void ModelWriter::set_metadata(std::map<std::string, std::string> metadata) {
    metadata_ = std::move(metadata);
}

void ModelWriter::set_metadata_value(std::string key, std::string value) {
    metadata_[std::move(key)] = std::move(value);
}

void ModelWriter::set_tokenizer(std::vector<std::uint8_t> data) {
    tokenizer_ = std::move(data);
}

void ModelWriter::add_tensor(std::string name, DType dtype, std::vector<std::uint64_t> shape,
                             const void* data, std::uint64_t size) {
    if (name.empty() || name.size() >= 64) throw Error("invalid tensor name: " + name);
    if (shape.empty() || shape.size() > kCls3MaxTensorRank) throw Error("invalid shape for tensor: " + name);
    std::uint64_t elements = 1;
    for (const auto dim : shape) {
        if (dim == 0) throw Error("zero-sized tensor dimension: " + name);
        if (!checked_mul(elements, dim, elements)) throw Error("tensor element count overflow: " + name);
    }
    const std::uint64_t expected = dtype_byte_size(dtype, elements);
    if (size != expected) {
        throw Error("tensor '" + name + "' has " + std::to_string(size) + " bytes, expected " +
                    std::to_string(expected));
    }
    PendingTensor tensor;
    tensor.name = std::move(name);
    tensor.dtype = dtype;
    tensor.shape = std::move(shape);
    tensor.bytes.resize(static_cast<std::size_t>(size));
    if (size) std::memcpy(tensor.bytes.data(), data, static_cast<std::size_t>(size));
    tensor.hash = fnv1a64(tensor.bytes.data(), tensor.bytes.size());
    tensors_.push_back(std::move(tensor));
}

void ModelWriter::add_expert(ExpertInfo expert) {
    if (expert.name.empty() || expert.name.size() >= 48) throw Error("invalid expert name");
    if (expert.type > static_cast<std::uint32_t>(ExpertType::LoRA)) {
        throw Error("unsupported expert type: " + std::to_string(expert.type));
    }
    if (!std::isfinite(expert.weight)) throw Error("expert weight must be finite");
    if (expert.type == static_cast<std::uint32_t>(ExpertType::Core) && expert.rank != 0) {
        throw Error("core expert rank must be zero");
    }
    if (expert.type == static_cast<std::uint32_t>(ExpertType::LoRA) && expert.rank == 0) {
        throw Error("LoRA expert rank must be positive");
    }
    if (expert.param_count > std::numeric_limits<std::uint64_t>::max() - expert.param_offset) {
        throw Error("expert parameter range overflows");
    }
    if (std::any_of(experts_.begin(), experts_.end(),
                    [&](const ExpertInfo& existing) { return existing.name == expert.name; })) {
        throw Error("duplicate expert name: " + expert.name);
    }
    experts_.push_back(std::move(expert));
}

void ModelWriter::save(const std::filesystem::path& path) const {
    if (tensors_.empty()) throw Error("model has no tensors");

    auto metadata_map = metadata_;
    metadata_map.insert_or_assign("format", "cls3");
    metadata_map.insert_or_assign("format.version", std::to_string(kCls3Version));

    const std::vector<std::uint8_t> metadata = serialize_metadata(metadata_map);

    std::vector<TensorEntry> tensor_table(tensors_.size());
    std::uint64_t tensor_data_size = 0;
    for (std::size_t i = 0; i < tensors_.size(); ++i) {
        const auto& source = tensors_[i];
        auto& entry = tensor_table[i];
        copy_fixed_string(entry.name, sizeof(entry.name), source.name);
        entry.dtype = static_cast<std::uint32_t>(source.dtype);
        entry.rank = static_cast<std::uint32_t>(source.shape.size());
        for (std::size_t d = 0; d < source.shape.size(); ++d) entry.dims[d] = source.shape[d];
        const std::uint64_t aligned = (tensor_data_size + kCls3Alignment - 1) / kCls3Alignment * kCls3Alignment;
        entry.offset = aligned;
        entry.size = source.bytes.size();
        entry.hash = source.hash;
        if (!checked_add(aligned, entry.size, tensor_data_size)) throw Error("tensor data size overflow");
    }

    std::vector<ExpertEntryRecord> expert_table(experts_.size());
    for (std::size_t i = 0; i < experts_.size(); ++i) {
        auto& entry = expert_table[i];
        copy_fixed_string(entry.name, sizeof(entry.name), experts_[i].name);
        entry.type = experts_[i].type;
        entry.rank = experts_[i].rank;
        entry.param_offset = experts_[i].param_offset;
        entry.param_count = experts_[i].param_count;
        entry.weight = experts_[i].weight;
    }

    const std::uint64_t directory_size = sizeof(SectionEntry) * 5;
    std::uint64_t offset = (sizeof(FileHeader) + directory_size + kCls3Alignment - 1) / kCls3Alignment *
                           kCls3Alignment;
    const std::uint64_t metadata_offset = offset;
    offset = (offset + metadata.size() + kCls3Alignment - 1) / kCls3Alignment * kCls3Alignment;
    const std::uint64_t tokenizer_offset = offset;
    offset = (offset + tokenizer_.size() + kCls3Alignment - 1) / kCls3Alignment * kCls3Alignment;
    const std::uint64_t table_offset = offset;
    offset = (offset + tensor_table.size() * sizeof(TensorEntry) + kCls3Alignment - 1) / kCls3Alignment *
             kCls3Alignment;
    const std::uint64_t data_offset = offset;
    offset = (offset + tensor_data_size + kCls3Alignment - 1) / kCls3Alignment * kCls3Alignment;
    const std::uint64_t expert_offset = offset;
    offset = (offset + expert_table.size() * sizeof(ExpertEntryRecord) + kCls3Alignment - 1) / kCls3Alignment *
             kCls3Alignment;

    std::uint64_t total_size = 0;
    if (!checked_add(offset, sizeof(FileFooter), total_size)) throw Error("model file size overflow");

    std::vector<std::uint8_t> file(static_cast<std::size_t>(total_size), 0);

    SectionEntry sections[5]{};
    auto fill = [&](int index, SectionType type, std::uint64_t section_offset, std::uint64_t section_size,
                    const void* data) {
        sections[index].type = static_cast<std::uint32_t>(type);
        sections[index].offset = section_offset;
        sections[index].size = section_size;
        sections[index].hash = fnv1a64(data, static_cast<std::size_t>(section_size));
        if (section_size) {
            std::memcpy(file.data() + section_offset, data, static_cast<std::size_t>(section_size));
        }
    };
    fill(0, SectionType::Metadata, metadata_offset, metadata.size(), metadata.data());
    fill(1, SectionType::Tokenizer, tokenizer_offset, tokenizer_.size(), tokenizer_.data());
    fill(2, SectionType::TensorTable, table_offset, tensor_table.size() * sizeof(TensorEntry), tensor_table.data());
    // Tensor data is assembled separately because it has per-tensor alignment.
    sections[3].type = static_cast<std::uint32_t>(SectionType::TensorData);
    sections[3].offset = data_offset;
    sections[3].size = tensor_data_size;
    for (std::size_t i = 0; i < tensors_.size(); ++i) {
        if (!tensors_[i].bytes.empty()) {
            std::memcpy(file.data() + data_offset + tensor_table[i].offset, tensors_[i].bytes.data(),
                        tensors_[i].bytes.size());
        }
    }
    sections[3].hash = fnv1a64(file.data() + data_offset, static_cast<std::size_t>(tensor_data_size));
    fill(4, SectionType::ExpertTable, expert_offset, expert_table.size() * sizeof(ExpertEntryRecord),
         expert_table.data());

    std::memcpy(file.data() + sizeof(FileHeader), sections, sizeof(sections));

    const std::uint64_t hash_begin = sizeof(FileHeader);
    const std::uint64_t hash_end = total_size - sizeof(FileFooter);
    const std::uint64_t file_hash = fnv1a64(file.data() + hash_begin, static_cast<std::size_t>(hash_end - hash_begin));

    FileHeader header{};
    std::memcpy(header.magic, kCls3Magic, 4);
    header.version = kCls3Version;
    header.header_size = sizeof(FileHeader);
    header.section_count = 5;
    header.file_size = total_size;
    header.file_hash = file_hash;
    std::memcpy(file.data(), &header, sizeof(header));

    FileFooter footer{};
    std::memcpy(footer.magic, kCls3FooterMagic, 4);
    footer.version = kCls3Version;
    footer.section_count = 5;
    footer.file_hash = file_hash;
    std::memcpy(file.data() + total_size - sizeof(FileFooter), &footer, sizeof(footer));

    write_file_atomic(path, file.data(), file.size());
    log_info("Core:Writer", "wrote {} ({} bytes, {} tensors, {} experts)", path_to_utf8(path), total_size,
             tensors_.size(), experts_.size());
}

std::vector<std::uint8_t> serialize_metadata(const std::map<std::string, std::string>& metadata) {
    std::string text;
    for (const auto& [key, value] : metadata) {
        if (key.find('\n') != std::string::npos || key.find('=') != std::string::npos) {
            throw Error("invalid metadata key: " + key);
        }
        if (value.find('\n') != std::string::npos) throw Error("invalid metadata value for: " + key);
        text += key;
        text += '=';
        text += value;
        text += '\n';
    }
    return std::vector<std::uint8_t>(text.begin(), text.end());
}

std::map<std::string, std::string> parse_metadata(const std::uint8_t* data, std::size_t size) {
    std::map<std::string, std::string> out;
    const std::string text(reinterpret_cast<const char*>(data), size);
    std::size_t start = 0;
    while (start < text.size()) {
        const std::size_t end = text.find('\n', start);
        const std::string_view line(text.data() + start,
                                    (end == std::string::npos ? text.size() : end) - start);
        start = end == std::string::npos ? text.size() : end + 1;
        if (line.empty() || line[0] == '#') continue;
        const std::size_t equals = line.find('=');
        if (equals == std::string_view::npos) continue;
        const std::string key = trim(line.substr(0, equals));
        const std::string value = trim(line.substr(equals + 1));
        if (!key.empty()) out[key] = value;
    }
    return out;
}

} // namespace cls
