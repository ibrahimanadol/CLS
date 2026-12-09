#include "cls/model.hpp"

#include "cls/mmap.hpp"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <map>
#include <string_view>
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
        set_error(error, "Dosya okunamadı: " + path.string());
        return {};
    }
    in.seekg(0, std::ios::end);
    std::streamoff size = in.tellg();
    if (size < 0) {
        set_error(error, "Dosya boyutu alınamadı: " + path.string());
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
            set_error(error, "Geçici dosya oluşturulamadı: " + tmp.string());
            return false;
        }
        if (!bytes.empty()) out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        out.flush();
        if (!out) {
            set_error(error, "Geçici dosya yazılamadı: " + tmp.string());
            return false;
        }
    }
#ifdef _WIN32
    if (!MoveFileExW(tmp.c_str(), output.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        set_error(error, "Model atomik olarak değiştirilemedi (Win32=" + std::to_string(GetLastError()) + ").");
        std::filesystem::remove(tmp, ec);
        return false;
    }
#else
    std::filesystem::rename(tmp, output, ec);
    if (ec) {
        set_error(error, "Model atomik olarak değiştirilemedi: " + ec.message());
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

} // namespace

std::string block_kind_name(BlockKind kind) {
    switch (kind) {
        case BlockKind::Core: return "Core";
        case BlockKind::Expert: return "Expert";
        case BlockKind::Metadata: return "Metadata";
        case BlockKind::Weights: return "Weights";
        case BlockKind::Neural: return "Neural";
    }
    return "Unknown";
}

std::string dtype_name(DType dtype) {
    switch (dtype) {
        case DType::FP32: return "fp32";
        case DType::FP16: return "fp16";
        case DType::Q8: return "q8";
        case DType::Q4: return "q4";
    }
    return "unknown";
}

BuildReport build_model_from_scan(const ScanResult& scan, const std::filesystem::path& output,
                                  const BuildOptions& options, std::string* error) {
    BuildReport report;
    report.output = output;

    std::vector<BlockBuild> blocks;
    blocks.reserve(2 + 16);

    // Metadata block: simple manifest lines (UTF-8 text).
    {
        std::string manifest;
        manifest += "cls_format=CLS2\n";
        manifest += "format_version=1\n";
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

    // Core payload: concatenated bytes of Core files in deterministic order.
    {
        std::vector<std::byte> core_payload;
        bool has_core = false;
        for (const auto& e : scan.entries) {
            if (e.category != "Core") continue;
            has_core = true;
            std::string local_err;
            auto bytes = read_file_bytes(e.absolute_path, &local_err);
            if (!local_err.empty()) {
                set_error(error, local_err);
                return {};
            }
            // Separator to keep boundaries visible (not used by training yet).
            const std::string sep = "\n# FILE: " + e.relative_path + "\n";
            append_bytes(core_payload, sep.data(), sep.size());
            append_bytes(core_payload, bytes.data(), bytes.size());
            core_payload.push_back(static_cast<std::byte>('\n'));
        }
        if (has_core) {
            add_block(blocks, BlockKind::Core, options.core_dtype, "core", std::move(core_payload));
            report.categories.push_back("Core");
        }
    }

    // Expert payloads: one block per top-level All category.
    {
        std::map<std::string, std::vector<const ScanEntry*>> by_category;
        for (const auto& e : scan.entries) {
            if (e.category == "Core") continue;
            by_category[e.category].push_back(&e);
        }
        for (auto& [category, entries] : by_category) {
            std::vector<std::byte> payload;
            for (const ScanEntry* e : entries) {
                std::string local_err;
                auto bytes = read_file_bytes(e->absolute_path, &local_err);
                if (!local_err.empty()) {
                    set_error(error, local_err);
                    return {};
                }
                const std::string sep = "\n# FILE: " + e->relative_path + "\n";
                append_bytes(payload, sep.data(), sep.size());
                append_bytes(payload, bytes.data(), bytes.size());
                payload.push_back(static_cast<std::byte>('\n'));
            }
            add_block(blocks, BlockKind::Expert, options.core_dtype, category, std::move(payload));
            report.categories.push_back(category);
        }
    }

    // Layout: [Header][BlockTable][padding][payloads...][Footer]
    FileHeader header;
    header.block_count = static_cast<std::uint32_t>(blocks.size());
    header.block_table_offset = sizeof(FileHeader);
    header.block_table_size = static_cast<std::uint64_t>(sizeof(BlockEntry) * blocks.size());

    std::vector<std::byte> image;
    image.resize(sizeof(FileHeader) + static_cast<size_t>(header.block_table_size));

    // Reserve space for table, then append aligned payloads.
    for (auto& b : blocks) {
        append_padding(image, options.alignment);
        b.entry.offset = static_cast<std::uint64_t>(image.size());
        append_bytes(image, b.payload.data(), b.payload.size());
    }

    // Append footer placeholder, patch header/table, then compute checksum.
    FileFooter footer;
    footer.checksum = 0;
    footer.reserved = 0;
    append_bytes(image, &footer, sizeof(footer));

    header.file_size = static_cast<std::uint64_t>(image.size());
    std::memcpy(image.data(), &header, sizeof(header));
    std::byte* table_ptr = image.data() + sizeof(FileHeader);
    for (std::size_t i = 0; i < blocks.size(); ++i) {
        std::memcpy(table_ptr + i * sizeof(BlockEntry), &blocks[i].entry, sizeof(BlockEntry));
    }

    const std::size_t footer_pos = image.size() - sizeof(FileFooter);
    std::uint64_t checksum = fnv1a64(image.data(), footer_pos);
    // Fold reserved into checksum for stable layout (reserved is currently 0).
    checksum ^= fnv1a64(&footer.reserved, sizeof(footer.reserved)) + 0x9e3779b97f4a7c15ull + (checksum << 6) + (checksum >> 2);
    footer.checksum = checksum;
    std::memcpy(image.data() + footer_pos, &footer, sizeof(footer));

    if (!write_file_atomic(output, image, error)) return {};

    report.block_count = header.block_count;
    report.total_bytes = header.file_size;
    return report;
}

bool read_model_info(const std::filesystem::path& path, ModelInfo* out, std::string* error) {
    if (!out) {
        set_error(error, "ModelInfo çıktısı null.");
        return false;
    }
    ReadOnlyMMap map;
    std::string local_err;
    if (!map.open(path.string(), &local_err)) {
        set_error(error, local_err);
        return false;
    }
    if (map.size() < sizeof(FileHeader) + sizeof(FileFooter)) {
        set_error(error, "Dosya çok küçük: geçerli bir CLS dosyası değil.");
        return false;
    }

    const auto* bytes = map.data();
    const std::size_t size = map.size();
    std::memcpy(&out->header, bytes, sizeof(FileHeader));

    if (out->header.magic != kMagic) {
        set_error(error, "Magic uyuşmuyor (CLS2 bekleniyor).");
        return false;
    }
    if (out->header.version != kFormatVersion) {
        set_error(error, "Format sürümü desteklenmiyor: " + std::to_string(out->header.version));
        return false;
    }
    if (out->header.header_size != sizeof(FileHeader)) {
        set_error(error, "Header boyutu beklenenden farklı.");
        return false;
    }
    if (out->header.file_size != size) {
        // tolerate but warn by error? prefer strict
        set_error(error, "Header'daki dosya boyutu gerçek boyutla uyuşmuyor.");
        return false;
    }
    const std::uint64_t table_end = out->header.block_table_offset + out->header.block_table_size;
    if (table_end > size || out->header.block_table_offset < sizeof(FileHeader)) {
        set_error(error, "Blok tablosu sınırları geçersiz.");
        return false;
    }
    const std::size_t expected_table = static_cast<std::size_t>(out->header.block_count) * sizeof(BlockEntry);
    if (expected_table != out->header.block_table_size) {
        set_error(error, "Blok tablosu boyutu block_count ile uyuşmuyor.");
        return false;
    }

    out->blocks.clear();
    out->blocks.resize(out->header.block_count);
    if (expected_table > 0) {
        std::memcpy(out->blocks.data(), bytes + out->header.block_table_offset, expected_table);
    }

    for (const auto& b : out->blocks) {
        if (b.offset + b.size > size - sizeof(FileFooter)) {
            set_error(error, "Blok dosya sınırlarının dışında: " + std::string(b.name.data()));
            return false;
        }
    }

    // Footer
    const std::size_t footer_pos = size - sizeof(FileFooter);
    std::memcpy(&out->footer, bytes + footer_pos, sizeof(FileFooter));
    out->has_footer = true;

    std::uint64_t checksum = fnv1a64(bytes, footer_pos);
    checksum ^= fnv1a64(&out->footer.reserved, sizeof(out->footer.reserved)) + 0x9e3779b97f4a7c15ull + (checksum << 6) + (checksum >> 2);
    out->computed_checksum = checksum;
    out->checksum_ok = (checksum == out->footer.checksum);
    if (!out->checksum_ok) {
        set_error(error, "Checksum uyuşmuyor; dosya bozuk olabilir.");
        return false;
    }

    // Optional per-block hash verification (cheap enough at inspect time).
    for (const auto& b : out->blocks) {
        const std::uint64_t h = fnv1a64(bytes + static_cast<size_t>(b.offset), static_cast<size_t>(b.size));
        if (h != b.content_hash) {
            set_error(error, "Blok hash uyuşmuyor: " + std::string(b.name.data()));
            return false;
        }
    }

    out->model_name.clear();
    for (const auto& b : out->blocks) {
        if (b.kind != BlockKind::Metadata || std::string(b.name.data()) != "manifest") continue;
        const std::string_view manifest(reinterpret_cast<const char*>(bytes + static_cast<size_t>(b.offset)), static_cast<size_t>(b.size));
        constexpr std::string_view prefix = "model_name=";
        const auto pos = manifest.find(prefix);
        if (pos != std::string_view::npos) {
            const auto end = manifest.find('\n', pos);
            out->model_name.assign(manifest.substr(pos + prefix.size(), end == std::string_view::npos ? end : end - pos - prefix.size()));
        }
        break;
    }

    return true;
}

bool compare_models(const std::filesystem::path& left, const std::filesystem::path& right,
                    std::vector<std::string>* lines, std::string* error) {
    if (!lines) { set_error(error, "Diff çıktısı null."); return false; }
    ModelInfo a, b;
    if (!read_model_info(left, &a, error) || !read_model_info(right, &b, error)) return false;
    auto key = [](const BlockEntry& e) {
        return std::to_string(static_cast<std::uint32_t>(e.kind)) + ":" + std::string(e.name.data());
    };
    std::map<std::string, const BlockEntry*> left_blocks, right_blocks;
    for (const auto& e : a.blocks) left_blocks.emplace(key(e), &e);
    for (const auto& e : b.blocks) right_blocks.emplace(key(e), &e);
    lines->clear();
    for (const auto& [name, old_block] : left_blocks) {
        auto it = right_blocks.find(name);
        const std::string label = std::string(block_kind_name(old_block->kind)) + "/" + old_block->name.data();
        if (it == right_blocks.end()) lines->push_back("REMOVED " + label);
        else if (old_block->content_hash == it->second->content_hash) lines->push_back("SAME " + label);
        else lines->push_back("CHANGED " + label);
    }
    for (const auto& [name, new_block] : right_blocks) {
        if (!left_blocks.count(name)) lines->push_back("ADDED " + std::string(block_kind_name(new_block->kind)) + "/" + new_block->name.data());
    }
    return true;
}

} // namespace cls
