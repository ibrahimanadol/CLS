#include "cls/tokenizer.hpp"

namespace cls {
namespace {
constexpr std::uint32_t kReplacement = 0xFFFD;
bool continuation(unsigned char c) { return (c & 0xC0) == 0x80; }
void append_codepoint(std::string& out, std::uint32_t cp) {
    if (cp <= 0x7F) out.push_back(static_cast<char>(cp));
    else if (cp <= 0x7FF) {
        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp <= 0xFFFF && !(cp >= 0xD800 && cp <= 0xDFFF)) {
        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp <= 0x10FFFF) {
        out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        append_codepoint(out, kReplacement);
    }
}
} // namespace

std::vector<std::uint32_t> encode_utf8(std::string_view text) {
    std::vector<std::uint32_t> tokens;
    tokens.reserve(text.size());
    for (std::size_t i = 0; i < text.size();) {
        const auto c = static_cast<unsigned char>(text[i]);
        if (c <= 0x7F) { tokens.push_back(c); ++i; continue; }
        std::size_t length = 0; std::uint32_t cp = 0;
        if (c >= 0xC2 && c <= 0xDF) { length = 2; cp = c & 0x1F; }
        else if (c >= 0xE0 && c <= 0xEF) { length = 3; cp = c & 0x0F; }
        else if (c >= 0xF0 && c <= 0xF4) { length = 4; cp = c & 0x07; }
        else { tokens.push_back(kReplacement); ++i; continue; }
        if (i + length > text.size()) { tokens.push_back(kReplacement); ++i; continue; }
        bool valid = true;
        for (std::size_t j = 1; j < length; ++j) {
            const auto next = static_cast<unsigned char>(text[i + j]);
            if (!continuation(next)) { valid = false; break; }
            cp = (cp << 6) | (next & 0x3F);
        }
        if (valid && ((length == 3 && ((c == 0xE0 && static_cast<unsigned char>(text[i + 1]) < 0xA0) ||
                                      (c == 0xED && static_cast<unsigned char>(text[i + 1]) >= 0xA0))) ||
                      (length == 4 && ((c == 0xF0 && static_cast<unsigned char>(text[i + 1]) < 0x90) ||
                                      (c == 0xF4 && static_cast<unsigned char>(text[i + 1]) >= 0x90))))) valid = false;
        if (!valid) { tokens.push_back(kReplacement); ++i; continue; }
        tokens.push_back(cp); i += length;
    }
    return tokens;
}

std::string decode_utf8(const std::vector<std::uint32_t>& tokens) {
    std::string out;
    for (auto cp : tokens) append_codepoint(out, cp);
    return out;
}

} // namespace cls
