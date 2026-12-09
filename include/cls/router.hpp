#pragma once

#include <optional>
#include <string>
#include <string_view>

namespace cls {

// Deterministic first-pass domain router. An empty result means Core/Chat only.
std::optional<std::string> route_domain(std::string_view prompt);

} // namespace cls
