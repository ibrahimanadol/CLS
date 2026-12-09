#include "cls/ngram.hpp"

#include "cls/backend.hpp"
#include "cls/kernels.hpp"
#include "cls/mmap.hpp"
#include "cls/native_rnn.hpp"
#include "cls/tokenizer.hpp"
#ifdef CLS_PLATFORM_WINDOWS
#include "cls/d3d12_backend.hpp"
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <map>
#include <random>
#include <sstream>
#ifdef _WIN32
#include <windows.h>
#endif

namespace cls {

namespace {

void set_error(std::string* error, const std::string& message) {
    if (error) *error = message;
}

std::vector<std::byte> read_file_bytes(const std::filesystem::path& path, std::string* error) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        set_error(error, "Dosya okunamadi: " + path.string());
        return {};
    }
    in.seekg(0, std::ios::end);
    std::streamoff size = in.tellg();
    if (size < 0) {
        set_error(error, "Dosya boyutu alinamadi: " + path.string());
        return {};
    }
    std::vector<std::byte> bytes(static_cast<size_t>(size));
    in.seekg(0, std::ios::beg);
    if (size > 0) in.read(reinterpret_cast<char*>(bytes.data()), size);
    if (!in && !in.eof()) {
        set_error(error, "Dosya okunurken hata: " + path.string());
        return {};
    }
    return bytes;
}

void append_bytes(std::vector<std::byte>& out, const void* data, std::size_t size) {
    const auto* p = static_cast<const std::byte*>(data);
    out.insert(out.end(), p, p + size);
}

void append_padding(std::vector<std::byte>& out, std::uint64_t alignment) {
    const std::uint64_t aligned = align_up_u64(static_cast<std::uint64_t>(out.size()), alignment);
    out.resize(static_cast<size_t>(aligned), std::byte{0});
}

void set_name(std::array<char, 64>& dst, const std::string& name) {
    dst.fill('\0');
    const std::size_t n = std::min<std::size_t>(name.size(), dst.size() - 1);
    std::memcpy(dst.data(), name.data(), n);
}

bool write_file_atomic(const std::filesystem::path& output, const std::vector<std::byte>& bytes, std::string* error) {
    std::error_code ec;
    const std::filesystem::path tmp = output.string() + ".tmp";
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        if (!out) {
            set_error(error, "Gecici dosya olusturulamadi: " + tmp.string());
            return false;
        }
        if (!bytes.empty()) out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        out.flush();
        if (!out) {
            set_error(error, "Gecici dosya yazilamadi: " + tmp.string());
            return false;
        }
    }
#ifdef _WIN32
    if (!MoveFileExW(tmp.c_str(), output.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        set_error(error, "Model dosyasi atomik olarak tasinamadi (Win32=" + std::to_string(GetLastError()) + ").");
        std::filesystem::remove(tmp, ec);
        return false;
    }
#else
    std::filesystem::rename(tmp, output, ec);
    if (ec) {
        set_error(error, "Model dosyasi atomik olarak tasinamadi: " + ec.message());
        std::filesystem::remove(tmp, ec);
        return false;
    }
#endif
    return true;
}

struct BlockBuild {
    BlockEntry entry;
    std::vector<std::byte> payload;
};

void add_block(std::vector<BlockBuild>& blocks, BlockKind kind, DType dtype, const std::string& name,
               std::vector<std::byte> payload) {
    BlockBuild b;
    b.entry.id = static_cast<std::uint64_t>(blocks.size() + 1);
    b.entry.kind = kind;
    b.entry.dtype = dtype;
    b.entry.size = static_cast<std::uint64_t>(payload.size());
    b.entry.content_hash = fnv1a64(payload.data(), payload.size());
    set_name(b.entry.name, name);
    b.payload = std::move(payload);
    blocks.push_back(std::move(b));
}

struct TableBuild {
    std::vector<std::uint32_t> counts; // kBigramCount
    std::uint64_t tokens = 0;
    std::uint64_t bytes = 0;
    std::vector<std::vector<std::uint32_t>> documents;
};

void train_on_bytes(TableBuild& t, const std::vector<std::byte>& bytes, std::uint32_t smoothing) {
    t.bytes += static_cast<std::uint64_t>(bytes.size());
    if (bytes.empty()) return;
    // Count transitions. For the first byte, use previous= '\n' as a simple start context.
    std::uint8_t prev = static_cast<std::uint8_t>('\n');
    for (std::byte b : bytes) {
        std::uint8_t next = static_cast<std::uint8_t>(b);
        t.counts[static_cast<size_t>(prev) * kByteVocab + static_cast<size_t>(next)] += 1;
        t.tokens += 1;
        prev = next;
    }
    // apply smoothing lazily by storing base smoothing in metadata; we add at read time.
    (void)smoothing;
}

std::vector<std::byte> serialize_counts(const std::vector<std::uint32_t>& counts) {
    std::vector<std::byte> out(counts.size() * sizeof(std::uint32_t));
    if (!out.empty()) std::memcpy(out.data(), counts.data(), out.size());
    return out;
}

const std::uint32_t* as_counts(const BlockEntry& b, const std::byte* base, std::string* error) {
    const std::size_t need = kBigramCount * sizeof(std::uint32_t);
    if (b.size != need) {
        set_error(error, "Ağırlık bloğu boyutu beklenmiyor.");
        return nullptr;
    }
    return reinterpret_cast<const std::uint32_t*>(base + static_cast<size_t>(b.offset));
}

std::uint8_t pick_next(const std::uint32_t* counts, std::uint8_t prev, std::uint32_t /*smoothing*/,
                       std::mt19937& rng, bool greedy) {
    const std::size_t row = static_cast<size_t>(prev) * kByteVocab;

    // Only sample from bytes observed in this context. This prevents random control-byte noise
    // on tiny datasets. If context unseen, fall back to global byte frequency.
    auto pick_from = [&](auto get_weight) -> std::uint8_t {
        std::uint8_t best = static_cast<std::uint8_t>('\n');
        std::uint64_t best_w = 0;
        std::uint64_t total = 0;
        for (std::size_t i = 0; i < kByteVocab; ++i) {
            const std::uint64_t w = get_weight(i);
            if (w == 0) continue;
            total += w;
            if (greedy) {
                const std::uint8_t c = static_cast<std::uint8_t>(i);
                const bool best_printable = (best == '\n' || best == '\r' || best == '\t' || (best >= 32 && best != 127));
                const bool c_printable = (c == '\n' || c == '\r' || c == '\t' || (c >= 32 && c != 127));
                if (w > best_w || (w == best_w && c_printable && !best_printable)) {
                    best_w = w;
                    best = c;
                }
            }
        }
        if (total == 0) return static_cast<std::uint8_t>('\n');
        if (greedy) return best;
        std::uniform_int_distribution<std::uint64_t> dist(0, total - 1);
        std::uint64_t r = dist(rng);
        for (std::size_t i = 0; i < kByteVocab; ++i) {
            const std::uint64_t w = get_weight(i);
            if (w == 0) continue;
            if (r < w) return static_cast<std::uint8_t>(i);
            r -= w;
        }
        return static_cast<std::uint8_t>('\n');
    };

    // Contextual distribution.
    std::uint8_t next = pick_from([&](std::size_t i) -> std::uint64_t { return counts[row + i]; });
    // Fallback: global distribution when unseen context.
    if (counts[row + next] == 0) {
        next = pick_from([&](std::size_t i) -> std::uint64_t {
            std::uint64_t sum = 0;
            const std::uint32_t* col = counts + i;
            // Sum column? expensive. Instead sum row totals by scanning blocks of 256.
            (void)col;
            for (std::size_t p = 0; p < kByteVocab; ++p) sum += counts[p * kByteVocab + i];
            return sum;
        });
    }
    return next;
}

} // namespace

TrainReport train_byte_bigram(const ScanResult& scan, const std::filesystem::path& output,
                              const NGramTrainOptions& options, std::string* error) {
    TrainReport report;
    NGramTrainOptions effective = options;
    effective.rnn_epochs = std::clamp(effective.rnn_epochs, 1u, 64u);
    effective.rnn_hidden_size = std::clamp(effective.rnn_hidden_size, 4u, 256u);
    effective.rnn_vocabulary_limit = std::clamp(effective.rnn_vocabulary_limit, 2u, 1024u);
    effective.rnn_truncation = std::clamp(effective.rnn_truncation, 1u, 32u);
    effective.rnn_learning_rate = std::isfinite(effective.rnn_learning_rate)
        ? std::clamp(effective.rnn_learning_rate, 0.00001f, 0.05f) : 0.01f;
    effective.smoothing = std::clamp(effective.smoothing, 1u, 1000u);
    report.output = output;
    std::vector<BlockBuild> blocks;

    // Per-category tables (Core also gets a table).
    std::map<std::string, TableBuild> tables;
    std::string dialogue_pairs;
    for (const auto& e : scan.entries) {
        auto& t = tables[e.category];
        if (t.counts.empty()) t.counts.assign(kBigramCount, 0u);
        std::string local_err;
        auto bytes = read_file_bytes(e.absolute_path, &local_err);
        if (!local_err.empty()) { set_error(error, local_err); return {}; }
        const std::string source_text = bytes.empty() ? std::string{} :
            std::string(reinterpret_cast<const char*>(bytes.data()), bytes.size());
        auto codepoints = encode_utf8(source_text);
        codepoints.push_back('\n');
        t.documents.push_back(std::move(codepoints));
        // Keep simple User:/Assistant: examples in the model for question/answer chat.
        // Lengths are stored as tab-separated fields; source lines are already line based.
        std::string pending_question;
        std::istringstream lines(bytes.empty() ? std::string{} :
            std::string(reinterpret_cast<const char*>(bytes.data()), bytes.size()));
        std::string line;
        while (std::getline(lines, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.rfind("User: ", 0) == 0) pending_question = line.substr(6);
            else if (line.rfind("Assistant: ", 0) == 0 && !pending_question.empty()) {
                const std::string answer = line.substr(11);
                dialogue_pairs += std::to_string(pending_question.size()) + "\t" + std::to_string(answer.size()) + "\n";
                dialogue_pairs += pending_question + answer;
                pending_question.clear();
            }
        }
        // Include a file separator so model learns boundaries a bit.
        std::vector<std::byte> prefixed;
        const std::string sep = "\n";
        prefixed.reserve(bytes.size() + 1);
        append_bytes(prefixed, sep.data(), sep.size());
        append_bytes(prefixed, bytes.data(), bytes.size());
        train_on_bytes(t, prefixed, effective.smoothing);
    }

    blocks.reserve(tables.size() * 2 + 2);

    // Manifest
    {
        std::string manifest;
        manifest += "cls_format=CLS2\n";
        manifest += "format_version=1\n";
        manifest += "model_type=cls_native_rnn_utf8_word_token_plus_byte_bigram_v2\n";
        manifest += "model_name=" + effective.model_name + "\n";
        manifest += "rnn_epochs=" + std::to_string(effective.rnn_epochs) + "\n";
        manifest += "rnn_hidden_size=" + std::to_string(effective.rnn_hidden_size) + "\n";
        manifest += "rnn_vocabulary_limit=" + std::to_string(effective.rnn_vocabulary_limit) + "\n";
        manifest += "rnn_truncation=" + std::to_string(effective.rnn_truncation) + "\n";
        manifest += "rnn_learning_rate=" + std::to_string(effective.rnn_learning_rate) + "\n";
        manifest += "rnn_seed=" + std::to_string(effective.rnn_seed) + "\n";
        manifest += "smoothing=" + std::to_string(effective.smoothing) + "\n";
        manifest += "source_root=" + scan.root.generic_string() + "\n";
        manifest += "entry_count=" + std::to_string(scan.entries.size()) + "\n";
        for (const auto& e : scan.entries) {
            manifest += "entry\t" + e.category + "\t" + e.relative_path + "\t" + std::to_string(e.size_bytes) + "\t" +
                        std::to_string(e.content_hash) + "\n";
        }
        std::vector<std::byte> payload(manifest.size());
        if (!manifest.empty()) std::memcpy(payload.data(), manifest.data(), manifest.size());
        add_block(blocks, BlockKind::Metadata, DType::FP32, "manifest", std::move(payload));
    }

    if (!dialogue_pairs.empty()) {
        std::vector<std::byte> payload(dialogue_pairs.size());
        std::memcpy(payload.data(), dialogue_pairs.data(), dialogue_pairs.size());
        add_block(blocks, BlockKind::Metadata, DType::FP32, "dialogue_pairs", std::move(payload));
    }

    double loss_total = 0.0;
    std::uint32_t neural_models_trained = 0;
    for (auto& [category, table] : tables) {
        NativeRnnOptions neural_options;
        neural_options.epochs = effective.rnn_epochs;
        neural_options.hidden_size = effective.rnn_hidden_size;
        neural_options.vocabulary_limit = effective.rnn_vocabulary_limit;
        neural_options.truncation = effective.rnn_truncation;
        neural_options.learning_rate = effective.rnn_learning_rate;
        neural_options.seed = effective.rnn_seed;
        double category_loss = 0.0;
        auto payload = train_native_rnn(table.documents, neural_options, &category_loss);
        if (!payload.empty()) { loss_total += category_loss; ++neural_models_trained; }
        if (!payload.empty()) add_block(blocks, BlockKind::Neural, DType::FP32, category, std::move(payload));
    }
    if (neural_models_trained > 0) report.average_neural_loss = loss_total / neural_models_trained;

    // Weight blocks
    for (auto& [category, t] : tables) {
        auto payload = serialize_counts(t.counts);
        add_block(blocks, BlockKind::Weights, DType::FP32, category, std::move(payload));
        report.bytes_scanned += t.bytes;
        report.tokens_observed += t.tokens;
        report.categories += 1;
        if (category != "Core") { /* category count tracked via categories */ }
    }

    // Layout
    FileHeader header;
    header.block_count = static_cast<std::uint32_t>(blocks.size());
    header.block_table_offset = sizeof(FileHeader);
    header.block_table_size = static_cast<std::uint64_t>(sizeof(BlockEntry) * blocks.size());
    std::vector<std::byte> image;
    image.resize(sizeof(FileHeader) + static_cast<size_t>(header.block_table_size));
    for (auto& b : blocks) {
        append_padding(image, kDefaultAlignment);
        b.entry.offset = static_cast<std::uint64_t>(image.size());
        append_bytes(image, b.payload.data(), b.payload.size());
    }
    FileFooter footer{0, 0};
    append_bytes(image, &footer, sizeof(footer));
    header.file_size = static_cast<std::uint64_t>(image.size());
    std::memcpy(image.data(), &header, sizeof(header));
    std::byte* table_ptr = image.data() + sizeof(FileHeader);
    for (std::size_t i = 0; i < blocks.size(); ++i) {
        std::memcpy(table_ptr + i * sizeof(BlockEntry), &blocks[i].entry, sizeof(BlockEntry));
    }
    const std::size_t footer_pos = image.size() - sizeof(FileFooter);
    std::uint64_t checksum = fnv1a64(image.data(), footer_pos);
    checksum ^= fnv1a64(&footer.reserved, sizeof(footer.reserved)) + 0x9e3779b97f4a7c15ull + (checksum << 6) + (checksum >> 2);
    footer.checksum = checksum;
    std::memcpy(image.data() + footer_pos, &footer, sizeof(footer));

    if (!write_file_atomic(output, image, error)) return {};
    report.block_count = header.block_count;
    report.file_size = header.file_size;
    return report;
}

UpdateReport update_byte_bigram_model(const std::filesystem::path& base_model,
                                      const ScanResult& scan,
                                      const std::filesystem::path& output,
                                      const NGramTrainOptions& options,
                                      std::string* error) {
    UpdateReport result;
    ModelInfo old_info;
    if (!read_model_info(base_model, &old_info, error)) return result;

    const auto candidate_path = std::filesystem::path(output.string() + ".candidate");
    std::string local_error;
    const TrainReport fresh = train_byte_bigram(scan, candidate_path, options, &local_error);
    if (!local_error.empty()) { set_error(error, local_error); return result; }
    ModelInfo fresh_info;
    if (!read_model_info(candidate_path, &fresh_info, &local_error)) {
        std::error_code ec; std::filesystem::remove(candidate_path, ec);
        set_error(error, local_error); return result;
    }
    auto old_image = read_file_bytes(base_model, &local_error);
    if (!local_error.empty()) { std::error_code ec; std::filesystem::remove(candidate_path, ec); set_error(error, local_error); return result; }
    auto fresh_image = read_file_bytes(candidate_path, &local_error);
    if (!local_error.empty()) { std::error_code ec; std::filesystem::remove(candidate_path, ec); set_error(error, local_error); return result; }

    auto key = [](const BlockEntry& e) { return std::to_string(static_cast<std::uint32_t>(e.kind)) + ":" + std::string(e.name.data()); };
    std::map<std::string, const BlockEntry*> old_blocks;
    for (const auto& b : old_info.blocks) old_blocks.emplace(key(b), &b);
    std::vector<BlockBuild> blocks;
    blocks.reserve(fresh_info.blocks.size());
    for (const auto& source : fresh_info.blocks) {
        BlockBuild block;
        block.entry = source;
        auto old = old_blocks.find(key(source));
        if (old != old_blocks.end() && old->second->content_hash == source.content_hash && old->second->size == source.size) {
            const auto* begin = old_image.data() + static_cast<size_t>(old->second->offset);
            block.payload.assign(begin, begin + static_cast<size_t>(old->second->size));
            ++result.reused_blocks;
        } else {
            const auto* begin = fresh_image.data() + static_cast<size_t>(source.offset);
            block.payload.assign(begin, begin + static_cast<size_t>(source.size));
            ++result.changed_blocks;
        }
        block.entry.size = block.payload.size();
        blocks.push_back(std::move(block));
    }
    for (const auto& [name, ignored] : old_blocks) {
        (void)ignored;
        const bool retained = std::any_of(blocks.begin(), blocks.end(), [&](const BlockBuild& b) { return key(b.entry) == name; });
        if (!retained) ++result.removed_blocks;
    }

    FileHeader header;
    header.block_count = static_cast<std::uint32_t>(blocks.size());
    header.block_table_offset = sizeof(FileHeader);
    header.block_table_size = static_cast<std::uint64_t>(sizeof(BlockEntry) * blocks.size());
    std::vector<std::byte> image(sizeof(FileHeader) + static_cast<size_t>(header.block_table_size));
    for (auto& block : blocks) {
        append_padding(image, kDefaultAlignment);
        block.entry.offset = image.size();
        append_bytes(image, block.payload.data(), block.payload.size());
    }
    FileFooter footer{0, 0};
    append_bytes(image, &footer, sizeof(footer));
    header.file_size = image.size();
    std::memcpy(image.data(), &header, sizeof(header));
    auto* table = image.data() + sizeof(FileHeader);
    for (size_t i = 0; i < blocks.size(); ++i) std::memcpy(table + i * sizeof(BlockEntry), &blocks[i].entry, sizeof(BlockEntry));
    const size_t footer_pos = image.size() - sizeof(FileFooter);
    footer.checksum = fnv1a64(image.data(), footer_pos);
    footer.checksum ^= fnv1a64(&footer.reserved, sizeof(footer.reserved)) + 0x9e3779b97f4a7c15ull + (footer.checksum << 6) + (footer.checksum >> 2);
    std::memcpy(image.data() + footer_pos, &footer, sizeof(footer));

    if (!write_file_atomic(output, image, error)) {
        std::error_code ec; std::filesystem::remove(candidate_path, ec); return result;
    }
    std::error_code ec; std::filesystem::remove(candidate_path, ec);
    result.model = fresh;
    result.model.output = output;
    result.model.block_count = header.block_count;
    result.model.file_size = header.file_size;
    return result;
}

std::string generate_byte_bigram(const std::filesystem::path& model_path, const std::string& prompt,
                                 const GenerateOptions& options, std::string* error,
                                 std::string* selected_block, bool include_context) {
    ReadOnlyMMap map;
    std::string local_err;
    if (!map.open(model_path.string(), &local_err)) { set_error(error, local_err); return {}; }
    if (map.size() < sizeof(FileHeader) + sizeof(FileFooter)) { set_error(error, "Model dosyasi gecersiz/kucuk."); return {}; }

    const std::byte* base = map.data();
    const std::size_t size = map.size();
    FileHeader header{};
    std::memcpy(&header, base, sizeof(header));
    if (header.magic != kMagic) { set_error(error, "Magic uyusmuyor (CLS2 bekleniyor)."); return {}; }
    if (header.block_table_offset + header.block_table_size > size) { set_error(error, "Blok tablosu gecersiz."); return {}; }

    const std::size_t count = static_cast<size_t>(header.block_count);
    std::vector<BlockEntry> blocks(count);
    if (count > 0) std::memcpy(blocks.data(), base + header.block_table_offset, count * sizeof(BlockEntry));

    // Simple router: pick weights block whose name appears in prompt (case-insensitive),
    // otherwise prefer Core, otherwise first weights block.
    auto lower_ascii = [](std::string s) {
        for (char& c : s) if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
        return s;
    };
    const std::string prompt_l = lower_ascii(prompt);
    auto has_any = [&](std::initializer_list<std::string_view> terms) {
        return std::any_of(terms.begin(), terms.end(), [&](std::string_view term) {
            return prompt_l.find(term) != std::string::npos;
        });
    };
    const BlockEntry* chosen = nullptr;
    const BlockEntry* core = nullptr;
    // An explicit analysis marker is an instruction, so it takes priority over
    // subject keywords (for example, a math question in thinking mode).
    if (has_any({"[analysis]", "[think]"})) {
        for (const auto& b : blocks) {
            if (b.kind == BlockKind::Weights && lower_ascii(std::string(b.name.data())) == "reasoning") {
                chosen = &b;
                break;
            }
        }
    }
    for (const auto& b : blocks) {
        if (chosen) break;
        if (b.kind != BlockKind::Weights) continue;
        const std::string name = std::string(b.name.data());
        const std::string name_l = lower_ascii(name);
        if (name == "Core") core = &b;
        if (!name_l.empty() && prompt_l.find(name_l) != std::string::npos) { chosen = &b; break; }
        // Domain routing lets a prompt reach an expert even when it never says
        // the expert's category name verbatim.
        if (name_l == "mathematics" && has_any({"math", "matematik", "fraction", "equation", "percent", "prime number", "calculate"})) { chosen = &b; break; }
        if (name_l == "computing" && has_any({"computer", "cpu", "ram", "program", "software", "internet", "bilgisayar", "code"})) { chosen = &b; break; }
        if (name_l == "natural_science" && has_any({"science", "physics", "biology", "chemistry", "atom", "energy", "bilim", "fotosentez"})) { chosen = &b; break; }
        if (name_l == "world_knowledge" && has_any({"geography", "capital", "country", "continent", "ocean", "history", "harita", "baskent"})) { chosen = &b; break; }
        if (name_l == "reasoning" && has_any({"[analysis]", "reasoning", "[final]", "think"})) { chosen = &b; break; }
        if (name_l == "conversation" && has_any({"hello", "merhaba", "greetings", "good morning", "good evening"}) &&
            !has_any({"math", "matematik", "fraction", "equation", "percent", "prime number", "calculate",
                      "computer", "cpu", "ram", "program", "software", "internet", "bilgisayar", "code",
                      "science", "physics", "biology", "chemistry", "atom", "energy", "bilim",
                      "geography", "capital", "country", "continent", "ocean", "history"})) { chosen = &b; break; }
        // lightweight keyword aliases
        if (name_l == "python" && (prompt_l.find("python") != std::string::npos || prompt_l.find("def ") != std::string::npos)) { chosen = &b; break; }
        if (name_l == "english_basics" && (prompt_l.find("english") != std::string::npos || prompt_l.find("alphabet") != std::string::npos ||
            prompt_l.find("vowel") != std::string::npos || prompt_l.find("grammar") != std::string::npos || prompt_l.find("noun") != std::string::npos)) { chosen = &b; break; }
        if ((name_l.find("cpp") != std::string::npos || name_l.find("c++") != std::string::npos) &&
            (prompt_l.find("c++") != std::string::npos || prompt_l.find("cpp") != std::string::npos || prompt_l.find("mmap") != std::string::npos || prompt_l.find("pointer") != std::string::npos)) { chosen = &b; break; }
    }
    if (!chosen) chosen = core;
    if (!chosen) {
        for (const auto& b : blocks) if (b.kind == BlockKind::Weights) { chosen = &b; break; }
    }
    if (!chosen) { set_error(error, "Modelde Weights blogu yok."); return {}; }
    const std::string chosen_name(chosen->name.data());
    for (const auto& block : blocks) {
        if (block.kind != BlockKind::Neural || std::string(block.name.data()) != chosen_name) continue;
        if (block.offset > size || block.size > size - block.offset) { set_error(error, "Neural blok model sinirlarinin disinda."); return {}; }
        if (selected_block) *selected_block = chosen_name + " (native-RNN)";
        std::string generated = generate_native_rnn(base + static_cast<size_t>(block.offset),
            static_cast<size_t>(block.size), prompt, options.max_bytes, options.seed, options.greedy, &local_err,
            options.temperature, options.top_k, options.on_token);
        if (!local_err.empty()) { set_error(error, local_err); return {}; }
        return include_context ? prompt + generated : generated;
    }
    const std::uint32_t* counts = as_counts(*chosen, base, &local_err);
    if (!counts) { set_error(error, local_err); return {}; }
    std::vector<std::uint32_t> fused;
    if (core && chosen != core) {
        const std::uint32_t* core_counts = as_counts(*core, base, &local_err);
        if (!core_counts) { set_error(error, local_err); return {}; }
        fused.assign(core_counts, core_counts + kBigramCount);
        BackendSelection cpu = select_backend(options.backend);
        DispatchEstimate estimate;
        estimate.ops = kBigramCount;
        estimate.bytes = kBigramCount * sizeof(std::uint32_t) * 3;
        cpu.selected = decide_device(estimate, cpu);
        if (cpu.selected == ComputeBackendKind::Direct3D12) {
#ifdef CLS_PLATFORM_WINDOWS
            std::string gpu_error;
            const auto cpu_base = fused;
            if (!d3d12_merge_u32(fused.data(), counts, kBigramCount, &gpu_error)) {
                fused = cpu_base;
                merge_u32_saturating_scalar(fused.data(), counts, kBigramCount);
            }
#else
            merge_u32_saturating_scalar(fused.data(), counts, kBigramCount);
#endif
        } else if (cpu.selected == ComputeBackendKind::CpuAvx512) {
#if defined(CLS_HAS_AVX512_KERNELS)
            merge_u32_saturating_avx512(fused.data(), counts, kBigramCount);
#else
            merge_u32_saturating_scalar(fused.data(), counts, kBigramCount);
#endif
        } else if (cpu.selected == ComputeBackendKind::CpuAvx2) {
#if defined(CLS_HAS_AVX2_KERNELS)
            merge_u32_saturating_avx2(fused.data(), counts, kBigramCount);
#else
            merge_u32_saturating_scalar(fused.data(), counts, kBigramCount);
#endif
        } else {
            merge_u32_saturating_scalar(fused.data(), counts, kBigramCount);
        }
        counts = fused.data();
        if (selected_block) *selected_block = std::string(chosen->name.data()) + "+Core";
    } else if (selected_block) {
        *selected_block = std::string(chosen->name.data());
    }

    std::string out;
    if (include_context) out = prompt;
    std::uint8_t prev = static_cast<std::uint8_t>('\n');
    if (!out.empty()) prev = static_cast<std::uint8_t>(static_cast<unsigned char>(out.back()));
    std::mt19937 rng(options.seed);
    const std::uint32_t smoothing = 0; // sample only observed transitions
    for (std::size_t i = 0; i < options.max_bytes; ++i) {
        std::uint8_t next = pick_next(counts, prev, smoothing, rng, options.greedy);
        // Keep output readable: skip non-printable control bytes except newline/tab.
        if (!(next == '\n' || next == '\t' || next == '\r' || next >= 32)) {
            next = static_cast<std::uint8_t>('\n');
        }
        out.push_back(static_cast<char>(next));
        prev = next;
    }
    if (options.on_token) {
        const std::size_t start = include_context ? std::min(prompt.size(), out.size()) : 0;
        const std::string safe_text = decode_utf8(encode_utf8(out.substr(start)));
        for (std::uint32_t cp : encode_utf8(safe_text)) {
            const std::string token = decode_utf8({cp});
            if (!options.on_token(token)) break;
        }
    }
    // Append selected block name as debug marker in a safe way? no - keep output clean.
    (void)chosen;
    return out;
}

} // namespace cls
