#pragma once

#include "cls/format3.hpp"

#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace cls {

enum class VerifyMode {
    None,
    Header,
    Full,
};

const char* verify_mode_name(VerifyMode mode);

enum class ExpertType : std::uint32_t {
    Core = 0,
    LoRA = 1,
};

struct TensorInfo {
    std::string name;
    DType dtype = DType::F32;
    std::vector<std::uint64_t> shape;
    std::uint64_t offset = 0; // relative to tensor-data section
    std::uint64_t size = 0;
    std::uint64_t hash = 0;
    const std::uint8_t* data = nullptr;

    std::uint64_t element_count() const;
};

struct ExpertInfo {
    std::string name;
    std::uint32_t type = 0;
    std::uint32_t rank = 0;
    std::uint64_t param_offset = 0;
    std::uint64_t param_count = 0;
    float weight = 1.0f;
};

// Read-only mmap view of a CLS3 model. The class throws cls::Error on any
// malformed input or checksum mismatch; it never trusts sizes from the file.
class ModelFile {
public:
    ModelFile();
    ~ModelFile();
    ModelFile(ModelFile&&) noexcept;
    ModelFile& operator=(ModelFile&&) noexcept;
    ModelFile(const ModelFile&) = delete;
    ModelFile& operator=(const ModelFile&) = delete;

    static ModelFile open(const std::filesystem::path& path, VerifyMode mode);

    bool is_open() const;
    const std::filesystem::path& path() const;
    std::uint64_t file_size() const;
    std::uint32_t model_version() const;

    const std::map<std::string, std::string>& metadata() const;
    std::string metadata_value(std::string_view key, std::string default_value = {}) const;

    const std::vector<TensorInfo>& tensors() const;
    const TensorInfo* find_tensor(std::string_view name) const;
    const std::vector<ExpertInfo>& experts() const;
    const std::vector<std::uint8_t>& tokenizer_section() const;

    // Returns a pointer to tensor bytes if the requested type is F32.
    const float* f32_data(std::string_view name) const;
    std::vector<float> tensor_as_f32(std::string_view name) const;

    void verify_full() const; // re-hash all sections and tensors

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

class ModelWriter {
public:
    void set_metadata(std::map<std::string, std::string> metadata);
    void set_metadata_value(std::string key, std::string value);
    void set_tokenizer(std::vector<std::uint8_t> data);
    void add_tensor(std::string name, DType dtype, std::vector<std::uint64_t> shape,
                    const void* data, std::uint64_t size);
    void add_expert(ExpertInfo expert);
    void save(const std::filesystem::path& path) const;

private:
    std::map<std::string, std::string> metadata_;
    std::vector<std::uint8_t> tokenizer_;
    struct PendingTensor {
        std::string name;
        DType dtype = DType::F32;
        std::vector<std::uint64_t> shape;
        std::vector<std::uint8_t> bytes;
        std::uint64_t hash = 0;
    };
    std::vector<PendingTensor> tensors_;
    std::vector<ExpertInfo> experts_;
};

std::vector<std::uint8_t> serialize_metadata(const std::map<std::string, std::string>& metadata);
std::map<std::string, std::string> parse_metadata(const std::uint8_t* data, std::size_t size);

} // namespace cls
