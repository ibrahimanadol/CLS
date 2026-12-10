#pragma once

#include <optional>
#include <string>
#include <string_view>

namespace cls {

struct RouteDecision {
    std::optional<std::string> domain;
    float confidence = 0.0f;
    std::string reason;
};

// Deterministic first-pass domain router. An empty domain means Core/Chat only.
RouteDecision route_prompt(std::string_view prompt);

// Backwards-compatible wrapper that returns only the selected domain.
std::optional<std::string> route_domain(std::string_view prompt);

} // namespace cls
