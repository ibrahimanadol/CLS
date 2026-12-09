#pragma once

#include <string>
#include <string_view>

namespace cls {

// Handles the local protocol: [service] translate-to-en: text
// and [service] translate-to-tr: text. Unsupported text is preserved.
std::string process_service_message(std::string_view message, std::string* error = nullptr);

} // namespace cls
