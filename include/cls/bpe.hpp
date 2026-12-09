#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace cls {

// Byte-level BPE. Every possible byte is representable, so encoding never
// produces an unknown token for UTF-8 input. Four special tokens occupy ids
// 0..3, byte tokens occupy 4..259 and learned merges start at 260.
inline std::vector<int> to_int_ids(const std::vector<std::uint32_t>& ids) {
    std::vector<int> out;
    out.reserve(ids.size());
    for (const std::uint32_t id : ids) out.push_back(static_cast<int>(id));
    return out;
}

class BpeTokenizer {
public:
    static constexpr std::uint32_t kPadId = 0;
    static constexpr std::uint32_t kBosId = 1;
    static constexpr std::uint32_t kEosId = 2;
    static constexpr std::uint32_t kUnkId = 3;
    static constexpr std::uint32_t kByteBase = 4;
    static constexpr std::uint32_t kFirstMergeId = kByteBase + 256;

    struct Merge {
        std::uint32_t left = 0;
        std::uint32_t right = 0;
        std::uint32_t result = 0;
    };

    static BpeTokenizer train(std::string_view corpus, std::uint32_t vocab_size,
                              std::uint32_t min_frequency = 2);

    std::vector<std::uint32_t> encode(std::string_view text) const;
    std::string decode(const std::vector<std::uint32_t>& ids) const;

    std::vector<std::uint8_t> serialize() const;
    static BpeTokenizer deserialize(const std::uint8_t* data, std::size_t size);

    std::uint32_t vocab_size() const { return static_cast<std::uint32_t>(id_to_token_.size()); }
    std::uint32_t merges() const { return static_cast<std::uint32_t>(merges_.size()); }
    const std::string& token_text(std::uint32_t id) const;
    std::string token_display(std::uint32_t id) const;
    bool is_special(std::uint32_t id) const { return id < kByteBase; }

private:
    std::vector<std::string> id_to_token_;
    std::vector<Merge> merges_;
    std::unordered_map<std::uint64_t, std::uint32_t> merge_rank_;
};

} // namespace cls
