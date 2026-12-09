#include "cls/bpe.hpp"
#include "cls/util.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <queue>
#include <unordered_set>

namespace cls {
namespace {

std::uint64_t pair_key(std::uint32_t left, std::uint32_t right) {
    return (static_cast<std::uint64_t>(left) << 32) | right;
}

void append_u32(std::vector<std::uint8_t>& out, std::uint32_t value) {
    out.push_back(static_cast<std::uint8_t>(value & 0xFF));
    out.push_back(static_cast<std::uint8_t>((value >> 8) & 0xFF));
    out.push_back(static_cast<std::uint8_t>((value >> 16) & 0xFF));
    out.push_back(static_cast<std::uint8_t>((value >> 24) & 0xFF));
}

std::uint32_t read_u32(const std::uint8_t* data, std::size_t size, std::size_t offset) {
    if (offset > size || size - offset < 4) throw Error("truncated tokenizer section");
    return static_cast<std::uint32_t>(data[offset]) |
           (static_cast<std::uint32_t>(data[offset + 1]) << 8) |
           (static_cast<std::uint32_t>(data[offset + 2]) << 16) |
           (static_cast<std::uint32_t>(data[offset + 3]) << 24);
}

} // namespace

BpeTokenizer BpeTokenizer::train(std::string_view corpus, std::uint32_t vocab_size,
                                 std::uint32_t min_frequency) {
    BpeTokenizer tokenizer;
    tokenizer.id_to_token_ = {"<pad>", "<bos>", "<eos>", "<unk>"};
    for (std::uint32_t byte = 0; byte < 256; ++byte) {
        tokenizer.id_to_token_.emplace_back(1, static_cast<char>(byte));
    }

    if (vocab_size < kFirstMergeId) vocab_size = kFirstMergeId;
    if (min_frequency == 0) min_frequency = 1;
    if (corpus.empty() || vocab_size == kFirstMergeId) return tokenizer;

    struct Node {
        std::uint32_t symbol = 0;
        std::int32_t prev = -1;
        std::int32_t next = -1;
        bool alive = true;
    };
    std::vector<Node> nodes(corpus.size());
    for (std::size_t i = 0; i < corpus.size(); ++i) {
        nodes[i].symbol = kByteBase + static_cast<std::uint8_t>(corpus[i]);
        nodes[i].prev = i == 0 ? -1 : static_cast<std::int32_t>(i - 1);
        nodes[i].next = i + 1 == corpus.size() ? -1 : static_cast<std::int32_t>(i + 1);
    }

    std::unordered_map<std::uint64_t, std::uint32_t> counts;
    std::unordered_map<std::uint64_t, std::unordered_set<std::uint32_t>> positions;
    using QueueItem = std::pair<std::uint32_t, std::uint64_t>;
    std::priority_queue<QueueItem> queue;

    auto add_pair = [&](std::int32_t left) {
        if (left < 0 || !nodes[static_cast<std::size_t>(left)].alive) return;
        const std::int32_t right = nodes[static_cast<std::size_t>(left)].next;
        if (right < 0 || !nodes[static_cast<std::size_t>(right)].alive) return;
        const std::uint64_t key = pair_key(nodes[static_cast<std::size_t>(left)].symbol,
                                           nodes[static_cast<std::size_t>(right)].symbol);
        const std::uint32_t count = ++counts[key];
        positions[key].insert(static_cast<std::uint32_t>(left));
        queue.emplace(count, key);
    };
    auto remove_pair = [&](std::int32_t left) {
        if (left < 0 || !nodes[static_cast<std::size_t>(left)].alive) return;
        const std::int32_t right = nodes[static_cast<std::size_t>(left)].next;
        if (right < 0 || !nodes[static_cast<std::size_t>(right)].alive) return;
        const std::uint64_t key = pair_key(nodes[static_cast<std::size_t>(left)].symbol,
                                           nodes[static_cast<std::size_t>(right)].symbol);
        const auto it = counts.find(key);
        if (it == counts.end()) return;
        if (--it->second == 0) {
            counts.erase(it);
            positions.erase(key);
        } else {
            positions[key].erase(static_cast<std::uint32_t>(left));
        }
    };

    for (std::size_t i = 0; i + 1 < nodes.size(); ++i) add_pair(static_cast<std::int32_t>(i));

    while (tokenizer.id_to_token_.size() < vocab_size) {
        while (!queue.empty()) {
            const auto [count, key] = queue.top();
            const auto it = counts.find(key);
            if (it != counts.end() && it->second == count) break;
            queue.pop();
        }
        if (queue.empty()) break;
        const auto [count, key] = queue.top();
        queue.pop();
        if (count < min_frequency) break;

        const std::uint32_t left_symbol = static_cast<std::uint32_t>(key >> 32);
        const std::uint32_t right_symbol = static_cast<std::uint32_t>(key & 0xFFFFFFFFu);
        const auto occurrences_it = positions.find(key);
        if (occurrences_it == positions.end() || occurrences_it->second.empty()) continue;
        const std::vector<std::uint32_t> occurrences(occurrences_it->second.begin(),
                                                     occurrences_it->second.end());

        const std::uint32_t new_id = static_cast<std::uint32_t>(tokenizer.id_to_token_.size());
        const std::string merged = tokenizer.id_to_token_[left_symbol] + tokenizer.id_to_token_[right_symbol];
        tokenizer.id_to_token_.push_back(merged);
        tokenizer.merges_.push_back(Merge{left_symbol, right_symbol, new_id});

        for (const std::uint32_t index : occurrences) {
            Node& left = nodes[index];
            if (!left.alive || left.symbol != left_symbol) continue;
            const std::int32_t right_index = left.next;
            if (right_index < 0) continue;
            Node& right = nodes[static_cast<std::size_t>(right_index)];
            if (!right.alive || right.symbol != right_symbol) continue;

            const std::int32_t prev_index = left.prev;
            const std::int32_t next_index = right.next;

            // Remove all three affected pairs before mutating the list.
            remove_pair(prev_index);
            remove_pair(static_cast<std::int32_t>(index));
            remove_pair(right_index);

            left.symbol = new_id;
            right.alive = false;
            left.next = next_index;
            if (next_index >= 0) nodes[static_cast<std::size_t>(next_index)].prev = static_cast<std::int32_t>(index);

            add_pair(prev_index);
            add_pair(static_cast<std::int32_t>(index));
        }
    }

    tokenizer.merge_rank_.clear();
    for (const auto& merge : tokenizer.merges_) {
        tokenizer.merge_rank_[pair_key(merge.left, merge.right)] = merge.result;
    }
    return tokenizer;
}

std::vector<std::uint32_t> BpeTokenizer::encode(std::string_view text) const {
    std::vector<std::uint32_t> symbols;
    symbols.reserve(text.size());
    for (const char c : text) symbols.push_back(kByteBase + static_cast<std::uint8_t>(c));

    if (merge_rank_.empty()) return symbols;

    while (symbols.size() > 1) {
        std::uint32_t best_result = std::numeric_limits<std::uint32_t>::max();
        for (std::size_t i = 0; i + 1 < symbols.size(); ++i) {
            const auto it = merge_rank_.find(pair_key(symbols[i], symbols[i + 1]));
            if (it != merge_rank_.end() && it->second < best_result) best_result = it->second;
        }
        if (best_result == std::numeric_limits<std::uint32_t>::max()) break;

        std::vector<std::uint32_t> merged;
        merged.reserve(symbols.size());
        for (std::size_t i = 0; i < symbols.size();) {
            if (i + 1 < symbols.size()) {
                const auto it = merge_rank_.find(pair_key(symbols[i], symbols[i + 1]));
                if (it != merge_rank_.end() && it->second == best_result) {
                    merged.push_back(best_result);
                    i += 2;
                    continue;
                }
            }
            merged.push_back(symbols[i]);
            ++i;
        }
        symbols.swap(merged);
    }
    return symbols;
}

std::string BpeTokenizer::decode(const std::vector<std::uint32_t>& ids) const {
    std::string out;
    for (const std::uint32_t id : ids) {
        if (id >= id_to_token_.size()) continue;
        if (is_special(id)) continue;
        out += id_to_token_[id];
    }
    return out;
}

const std::string& BpeTokenizer::token_text(std::uint32_t id) const {
    static const std::string kEmpty;
    return id < id_to_token_.size() ? id_to_token_[id] : kEmpty;
}

std::string BpeTokenizer::token_display(std::uint32_t id) const {
    if (id >= id_to_token_.size()) return "<invalid>";
    if (is_special(id)) return id_to_token_[id];
    const std::string& text = id_to_token_[id];
    std::string out;
    for (const char c : text) {
        const auto byte = static_cast<unsigned char>(c);
        switch (c) {
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        case '\\': out += "\\\\"; break;
        default:
            if (byte >= 0x20 && byte < 0x7F) {
                out += c;
            } else {
                static constexpr char kHex[] = "0123456789abcdef";
                out += "\\x";
                out += kHex[byte >> 4];
                out += kHex[byte & 0x0F];
            }
        }
    }
    return out;
}

std::vector<std::uint8_t> BpeTokenizer::serialize() const {
    std::vector<std::uint8_t> out;
    out.reserve(16 + id_to_token_.size() * 8 + merges_.size() * 12);
    append_u32(out, 1); // tokenizer format version
    append_u32(out, vocab_size());
    append_u32(out, merges());
    append_u32(out, 0);
    for (const auto& token : id_to_token_) {
        if (token.size() > std::numeric_limits<std::uint32_t>::max()) throw Error("token is too large");
        append_u32(out, static_cast<std::uint32_t>(token.size()));
        out.insert(out.end(), token.begin(), token.end());
    }
    for (const auto& merge : merges_) {
        append_u32(out, merge.left);
        append_u32(out, merge.right);
        append_u32(out, merge.result);
    }
    return out;
}

BpeTokenizer BpeTokenizer::deserialize(const std::uint8_t* data, std::size_t size) {
    if (!data || size < 16) throw Error("tokenizer section is too small");
    const std::uint32_t version = read_u32(data, size, 0);
    if (version != 1) throw Error("unsupported tokenizer format version");
    const std::uint32_t vocab = read_u32(data, size, 4);
    const std::uint32_t merge_count = read_u32(data, size, 8);
    if (vocab < kFirstMergeId || vocab > 4'000'000) throw Error("invalid tokenizer vocabulary size");
    if (merge_count > vocab) throw Error("invalid tokenizer merge count");

    BpeTokenizer tokenizer;
    tokenizer.id_to_token_.reserve(vocab);
    std::size_t offset = 16;
    for (std::uint32_t i = 0; i < vocab; ++i) {
        const std::uint32_t length = read_u32(data, size, offset);
        offset += 4;
        if (length > size - offset) throw Error("truncated tokenizer token");
        tokenizer.id_to_token_.emplace_back(reinterpret_cast<const char*>(data + offset), length);
        offset += length;
    }
    tokenizer.merges_.reserve(merge_count);
    for (std::uint32_t i = 0; i < merge_count; ++i) {
        const std::uint32_t left = read_u32(data, size, offset);
        const std::uint32_t right = read_u32(data, size, offset + 4);
        const std::uint32_t result = read_u32(data, size, offset + 8);
        offset += 12;
        if (left >= vocab || right >= vocab || result >= vocab) throw Error("invalid tokenizer merge id");
        tokenizer.merges_.push_back(Merge{left, right, result});
        tokenizer.merge_rank_[pair_key(left, right)] = result;
    }
    if (offset != size) throw Error("trailing bytes in tokenizer section");
    return tokenizer;
}

} // namespace cls
