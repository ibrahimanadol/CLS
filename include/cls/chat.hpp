#pragma once

#include <filesystem>
#include <string>

namespace cls {

bool solve_arithmetic(const std::string& prompt, std::string* answer,
                      bool show_steps = false);

// Answers from dialogue pairs stored during training, with a small arithmetic solver.
// Returns empty when no confident answer is available.
std::string respond_chat(const std::filesystem::path& model, const std::string& prompt,
                         bool show_steps, std::string* error = nullptr);

// Small premise-based deductive engine; returns empty if it cannot prove or
// disprove the requested relation from the supplied facts and universal rules.
std::string reason_from_premises(const std::string& premises, const std::string& query,
                                bool show_steps = false);

} // namespace cls
