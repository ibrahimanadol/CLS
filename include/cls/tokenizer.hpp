#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace cls {

// UTF-8-safe scalar-value tokenizer (not a learned subword tokenizer).
std::vector<std::uint32_t> encode_utf8(std::string_view text);
std::string decode_utf8(const std::vector<std::uint32_t>& tokens);

} // namespace cls
