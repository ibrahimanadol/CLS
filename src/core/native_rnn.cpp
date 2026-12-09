#include "cls/native_rnn.hpp"

#include "cls/backend.hpp"
#include "cls/tokenizer.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <random>
#include <unordered_map>

namespace cls {
namespace {
struct RnnHeader { char magic[4]; std::uint32_t version, vocabulary, hidden, epochs; };
static_assert(sizeof(RnnHeader) == 20);
constexpr char kMagic1[4] = {'R','N','N','1'};
constexpr char kMagic2[4] = {'R','N','N','2'};
constexpr std::string_view kUnknown = "\xEF\xBF\xBD";
void set_error(std::string* out, const std::string& value) { if (out) *out = value; }

struct Network {
    std::uint32_t vocab = 0, hidden = 0;
    bool legacy_codepoint_tokens = false;
    std::vector<std::string> tokens;
    std::unordered_map<std::string, std::uint32_t> ids;
    std::vector<float> embedding, recurrent, output, hidden_bias, output_bias;
};

std::size_t weights_size(std::uint32_t v, std::uint32_t h) {
    return (static_cast<std::size_t>(v) * h + static_cast<std::size_t>(h) * h +
            static_cast<std::size_t>(v) * h + h + v) * sizeof(float);
}

bool is_space(std::uint32_t cp) {
    return cp == ' ' || cp == '\t' || cp == '\r' || cp == '\n' || cp == 0x00A0 ||
           (cp >= 0x2000 && cp <= 0x200A) || cp == 0x2028 || cp == 0x2029 || cp == 0x3000;
}

// Whitespace-prefixed word tokens keep spacing in the vocabulary and stream as
// complete UTF-8 pieces. Very long unbroken strings are split into bounded units.
std::vector<std::string> tokenize(const std::vector<std::uint32_t>& codepoints) {
    std::vector<std::string> result;
    std::string pending_space, word;
    std::size_t word_codepoints = 0;
    auto flush_word = [&] {
        if (word.empty()) return;
        result.push_back(std::move(pending_space) + word);
        pending_space.clear(); word.clear(); word_codepoints = 0;
    };
    for (std::uint32_t cp : codepoints) {
        const std::string piece = decode_utf8({cp});
        if (is_space(cp)) {
            flush_word();
            pending_space += piece;
        } else {
            word += piece;
            ++word_codepoints;
            if (word_codepoints >= 32) flush_word();
        }
    }
    flush_word();
    if (!pending_space.empty()) result.push_back(std::move(pending_space));
    return result;
}

void forward(const Network& n, std::uint32_t input, const std::vector<float>& previous,
             std::vector<float>* hidden, std::vector<float>* probabilities) {
    const auto h = n.hidden, v = n.vocab;
    hidden->resize(h);
    const std::size_t embed = static_cast<std::size_t>(input) * h;
    for (std::uint32_t i = 0; i < h; ++i) {
        const std::size_t row = static_cast<std::size_t>(i) * h;
        const float sum = n.hidden_bias[i] + n.embedding[embed + i] +
                          dot_f32_runtime(n.recurrent.data() + row, previous.data(), h);
        (*hidden)[i] = std::tanh(sum);
    }
    probabilities->resize(v);
    float max_logit = -INFINITY;
    for (std::uint32_t k = 0; k < v; ++k) {
        const std::size_t row = static_cast<std::size_t>(k) * h;
        const float logit = n.output_bias[k] + dot_f32_runtime(n.output.data() + row, hidden->data(), h);
        (*probabilities)[k] = logit;
        max_logit = std::max(max_logit, logit);
    }
    double total = 0.0;
    for (float& p : *probabilities) { p = std::exp(p - max_logit); total += p; }
    const float inv = total > 0.0 && std::isfinite(total)
        ? static_cast<float>(1.0 / total) : 1.0f / static_cast<float>(v);
    for (float& p : *probabilities) p *= inv;
}

Network parse_network(const std::byte* payload, std::size_t size, std::uint32_t* epochs, std::string* error) {
    Network n;
    if (!payload || size < sizeof(RnnHeader)) { set_error(error, "Neural weights are missing."); return n; }
    RnnHeader header{}; std::memcpy(&header, payload, sizeof(header));
    const bool legacy = std::equal(std::begin(kMagic1), std::end(kMagic1), header.magic) && header.version == 1;
    const bool current = std::equal(std::begin(kMagic2), std::end(kMagic2), header.magic) && header.version == 2;
    if ((!legacy && !current) || header.vocabulary < 2 || header.vocabulary > 1024 ||
        header.hidden < 4 || header.hidden > 256) {
        set_error(error, "Neural block header is invalid."); return n;
    }
    n.vocab = header.vocabulary; n.hidden = header.hidden; n.legacy_codepoint_tokens = legacy;
    if (epochs) *epochs = header.epochs;
    const std::byte* cursor = payload + sizeof(RnnHeader);
    const std::byte* end = payload + size;
    if (legacy) {
        const std::size_t bytes = static_cast<std::size_t>(n.vocab) * sizeof(std::uint32_t);
        if (bytes > static_cast<std::size_t>(end - cursor)) { set_error(error, "Legacy vocabulary table is truncated."); return {}; }
        std::vector<std::uint32_t> codepoints(n.vocab);
        std::memcpy(codepoints.data(), cursor, bytes); cursor += bytes;
        n.tokens.reserve(n.vocab);
        for (auto cp : codepoints) n.tokens.push_back(decode_utf8({cp}));
    } else {
        n.tokens.reserve(n.vocab);
        for (std::uint32_t i = 0; i < n.vocab; ++i) {
            if (static_cast<std::size_t>(end - cursor) < sizeof(std::uint32_t)) { set_error(error, "RNN2 vocabulary table is truncated."); return {}; }
            std::uint32_t length = 0; std::memcpy(&length, cursor, sizeof(length)); cursor += sizeof(length);
            if (length == 0 || length > 4096 || length > static_cast<std::uint32_t>(end - cursor)) {
                set_error(error, "RNN2 token length is invalid."); return {};
            }
            n.tokens.emplace_back(reinterpret_cast<const char*>(cursor), length);
            cursor += length;
        }
    }
    for (std::uint32_t i = 0; i < n.vocab; ++i) n.ids.emplace(n.tokens[i], i);
    const std::size_t params = weights_size(n.vocab, n.hidden);
    if (params != static_cast<std::size_t>(end - cursor)) { set_error(error, "Neural block size does not match its header."); return {}; }
    auto read_floats = [&](std::vector<float>& values, std::size_t count) {
        values.resize(count); const std::size_t bytes = count * sizeof(float);
        std::memcpy(values.data(), cursor, bytes); cursor += bytes;
    };
    read_floats(n.embedding, static_cast<std::size_t>(n.vocab) * n.hidden);
    read_floats(n.recurrent, static_cast<std::size_t>(n.hidden) * n.hidden);
    read_floats(n.output, static_cast<std::size_t>(n.vocab) * n.hidden);
    read_floats(n.hidden_bias, n.hidden); read_floats(n.output_bias, n.vocab);
    return n;
}
} // namespace

std::vector<std::byte> train_native_rnn(const std::vector<std::vector<std::uint32_t>>& documents,
                                        const NativeRnnOptions& options, double* average_loss) {
    const std::uint32_t epoch_count = std::clamp(options.epochs, 1u, 64u);
    const std::uint32_t hidden_size = std::clamp(options.hidden_size, 4u, 256u);
    const std::uint32_t vocabulary_limit = std::clamp(options.vocabulary_limit, 2u, 1024u);
    const std::uint32_t truncation = std::clamp(options.truncation, 1u, 32u);
    const float learning_rate = std::isfinite(options.learning_rate)
        ? std::clamp(options.learning_rate, 0.00001f, 0.05f) : 0.01f;
    if (average_loss) *average_loss = 0.0;

    std::unordered_map<std::string, std::uint64_t> frequencies;
    std::vector<std::vector<std::string>> token_documents;
    token_documents.reserve(documents.size());
    for (const auto& document : documents) {
        auto tokens = tokenize(document);
        for (const auto& token : tokens) ++frequencies[token];
        token_documents.push_back(std::move(tokens));
    }
    if (frequencies.empty()) return {};
    std::vector<std::pair<std::string, std::uint64_t>> ranked(frequencies.begin(), frequencies.end());
    std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) {
        return a.second != b.second ? a.second > b.second : a.first < b.first;
    });

    Network n; n.hidden = hidden_size; n.tokens.emplace_back(kUnknown);
    for (const auto& item : ranked) {
        if (n.tokens.size() >= vocabulary_limit) break;
        if (item.first != kUnknown) n.tokens.push_back(item.first);
    }
    n.vocab = static_cast<std::uint32_t>(n.tokens.size());
    for (std::uint32_t i = 0; i < n.vocab; ++i) n.ids.emplace(n.tokens[i], i);
    n.embedding.assign(static_cast<std::size_t>(n.vocab) * n.hidden, 0.0f);
    n.recurrent.assign(static_cast<std::size_t>(n.hidden) * n.hidden, 0.0f);
    n.output.assign(static_cast<std::size_t>(n.vocab) * n.hidden, 0.0f);
    n.hidden_bias.assign(n.hidden, 0.0f); n.output_bias.assign(n.vocab, 0.0f);
    std::mt19937 rng(options.seed);
    std::normal_distribution<float> init(0.0f, 0.08f);
    for (float& x : n.embedding) x = init(rng);
    for (float& x : n.recurrent) x = init(rng);
    for (float& x : n.output) x = init(rng);

    const std::uint32_t steps = truncation;
    double loss_sum = 0.0;
    std::uint64_t loss_count = 0;
    for (std::uint32_t epoch = 0; epoch < epoch_count; ++epoch) {
        for (const auto& tokens : token_documents) {
            if (tokens.size() < 2) continue;
            std::vector<std::uint32_t> sequence; sequence.reserve(tokens.size());
            for (const auto& token : tokens) {
                const auto found = n.ids.find(token);
                sequence.push_back(found == n.ids.end() ? 0u : found->second);
            }
            std::vector<float> state(n.hidden, 0.0f);
            for (std::size_t offset = 0; offset + 1 < sequence.size(); offset += steps) {
                const std::size_t length = std::min<std::size_t>(steps, sequence.size() - offset - 1);
                std::vector<std::vector<float>> hs(length), prevs(length), probs(length);
                for (std::size_t t = 0; t < length; ++t) {
                    prevs[t] = state;
                    forward(n, sequence[offset + t], state, &hs[t], &probs[t]);
                    const float p = probs[t][sequence[offset + t + 1]];
                    if (std::isfinite(p) && p > 0.0f) { loss_sum -= std::log(std::max<double>(p, 1.0e-12)); ++loss_count; }
                    state = hs[t];
                }
                std::vector<float> ge(n.embedding.size(), 0.0f), gr(n.recurrent.size(), 0.0f), go(n.output.size(), 0.0f);
                std::vector<float> ghb(n.hidden, 0.0f), gob(n.vocab, 0.0f), dh_future(n.hidden, 0.0f);
                for (std::size_t rev = length; rev > 0; --rev) {
                    const std::size_t t = rev - 1;
                    auto dlogit = probs[t];
                    dlogit[sequence[offset + t + 1]] -= 1.0f;
                    std::vector<float> dh = dh_future;
                    for (std::uint32_t k = 0; k < n.vocab; ++k) {
                        gob[k] += dlogit[k];
                        const std::size_t row = static_cast<std::size_t>(k) * n.hidden;
                        for (std::uint32_t j = 0; j < n.hidden; ++j) {
                            go[row + j] += dlogit[k] * hs[t][j];
                            dh[j] += n.output[row + j] * dlogit[k];
                        }
                    }
                    std::vector<float> dh_prev(n.hidden, 0.0f);
                    for (std::uint32_t i = 0; i < n.hidden; ++i) {
                        const float dz = dh[i] * (1.0f - hs[t][i] * hs[t][i]);
                        ghb[i] += dz;
                        ge[static_cast<std::size_t>(sequence[offset + t]) * n.hidden + i] += dz;
                        const std::size_t row = static_cast<std::size_t>(i) * n.hidden;
                        for (std::uint32_t j = 0; j < n.hidden; ++j) {
                            gr[row + j] += dz * prevs[t][j];
                            dh_prev[j] += n.recurrent[row + j] * dz;
                        }
                    }
                    dh_future.swap(dh_prev);
                }
                double norm_sq = 0.0;
                auto add_norm = [&](const std::vector<float>& gradient) {
                    const double inv = 1.0 / static_cast<double>(length);
                    for (float g : gradient) { const double averaged = static_cast<double>(g) * inv; norm_sq += averaged * averaged; }
                };
                add_norm(ge); add_norm(gr); add_norm(go); add_norm(ghb); add_norm(gob);
                const double norm = std::sqrt(norm_sq);
                if (!std::isfinite(norm)) { std::fill(state.begin(), state.end(), 0.0f); continue; }
                const float scale = norm > 1.0 ? static_cast<float>(1.0 / norm) : 1.0f;
                const float inv_length = 1.0f / static_cast<float>(length);
                auto apply = [&](std::vector<float>& weights, const std::vector<float>& gradient) {
                    for (std::size_t i = 0; i < weights.size(); ++i)
                        weights[i] -= learning_rate * gradient[i] * inv_length * scale;
                };
                apply(n.embedding, ge); apply(n.recurrent, gr); apply(n.output, go);
                apply(n.hidden_bias, ghb); apply(n.output_bias, gob);
            }
        }
    }
    if (average_loss && loss_count > 0) *average_loss = loss_sum / static_cast<double>(loss_count);

    RnnHeader header{{'R','N','N','2'}, 2, n.vocab, n.hidden, epoch_count};
    std::size_t token_table_size = 0;
    for (const auto& token : n.tokens) token_table_size += sizeof(std::uint32_t) + token.size();
    std::vector<std::byte> payload(sizeof(header) + token_table_size + weights_size(n.vocab, n.hidden));
    std::byte* cursor = payload.data(); std::memcpy(cursor, &header, sizeof(header)); cursor += sizeof(header);
    for (const auto& token : n.tokens) {
        const auto length = static_cast<std::uint32_t>(token.size());
        std::memcpy(cursor, &length, sizeof(length)); cursor += sizeof(length);
        std::memcpy(cursor, token.data(), token.size()); cursor += token.size();
    }
    auto write_floats = [&](const std::vector<float>& values) {
        const std::size_t bytes = values.size() * sizeof(float);
        std::memcpy(cursor, values.data(), bytes); cursor += bytes;
    };
    write_floats(n.embedding); write_floats(n.recurrent); write_floats(n.output);
    write_floats(n.hidden_bias); write_floats(n.output_bias);
    return payload;
}

std::string generate_native_rnn(const std::byte* payload, std::size_t payload_size,
                                const std::string& prompt, std::size_t max_bytes,
                                std::uint32_t seed, bool greedy, std::string* error,
                                float temperature, std::uint32_t top_k,
                                const std::function<bool(std::string_view)>& on_token) {
    Network n = parse_network(payload, payload_size, nullptr, error);
    if (n.vocab == 0) return {};
    std::vector<float> state(n.hidden, 0.0f), hidden, probabilities;
    std::uint32_t current = 0;
    const auto prompt_codepoints = encode_utf8(prompt);
    if (n.legacy_codepoint_tokens) {
        for (auto cp : prompt_codepoints) {
            const auto found = n.ids.find(decode_utf8({cp})); current = found == n.ids.end() ? 0u : found->second;
            forward(n, current, state, &hidden, &probabilities); state.swap(hidden);
        }
    } else {
        for (const auto& token : tokenize(prompt_codepoints)) {
            const auto found = n.ids.find(token); current = found == n.ids.end() ? 0u : found->second;
            forward(n, current, state, &hidden, &probabilities); state.swap(hidden);
        }
    }
    if (prompt.empty()) {
        const auto found = n.ids.find(" "); current = found == n.ids.end() ? 0u : found->second;
    }
    temperature = std::isfinite(temperature) ? std::clamp(temperature, 0.1f, 2.0f) : 0.8f;
    std::mt19937 rng(seed);
    std::string generated;
    for (std::size_t i = 0; i < max_bytes; ++i) {
        forward(n, current, state, &hidden, &probabilities); state.swap(hidden);
        if (!probabilities.empty()) probabilities[0] = 0.0f;
        const float inverse_temperature = 1.0f / temperature;
        for (float& probability : probabilities)
            probability = probability > 0.0f ? std::pow(probability, inverse_temperature) : 0.0f;
        if (top_k > 0 && top_k < probabilities.size()) {
            auto ranked = probabilities;
            std::nth_element(ranked.begin(), ranked.begin() + (top_k - 1), ranked.end(), std::greater<float>());
            const float threshold = ranked[top_k - 1];
            for (float& probability : probabilities) if (probability < threshold) probability = 0.0f;
        }
        const float total = std::accumulate(probabilities.begin(), probabilities.end(), 0.0f);
        if (total > 0.0f && std::isfinite(total)) for (float& probability : probabilities) probability /= total;
        std::uint32_t next = 0;
        if (greedy) {
            next = static_cast<std::uint32_t>(std::distance(probabilities.begin(),
                std::max_element(probabilities.begin(), probabilities.end())));
        } else {
            std::discrete_distribution<std::uint32_t> choose(probabilities.begin(), probabilities.end());
            next = choose(rng);
        }
        current = next;
        const std::string& piece = n.tokens[next];
        if (next == 0 || piece.empty() || generated.size() + piece.size() > max_bytes) break;
        generated += piece;
        if (on_token && !on_token(piece)) break;
    }
    return generated;
}

} // namespace cls
