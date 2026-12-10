#include "cls/router.hpp"

#include "cls/util.hpp"

#include <algorithm>
#include <initializer_list>
#include <vector>

namespace cls {
namespace {

struct Rule {
    const char* domain;
    std::vector<std::string_view> terms;
};

int count_matches(const std::string& text, const std::vector<std::string_view>& terms) {
    int hits = 0;
    for (const std::string_view term : terms) {
        if (text.find(term) != std::string::npos) ++hits;
    }
    return hits;
}

} // namespace

RouteDecision route_prompt(std::string_view prompt) {
    const std::string text = to_lower(std::string(prompt));
    if (text.empty()) return RouteDecision{std::nullopt, 0.0f, "empty prompt"};

    const std::vector<std::string_view> greetings = {
        "hello", "hi", "good morning", "good afternoon", "good evening",
        "how are you", "who are you", "what is your name"};
    if (count_matches(text, greetings) > 0) {
        return RouteDecision{std::nullopt, 1.0f, "greeting or identity"};
    }

    // Safety is checked first so an emergency never loses to a generic topic
    // keyword such as "home" or "health".
    static const std::vector<Rule> kRules = {
        {"safety", {"fire", "emergency", "bleeding", "can't breathe", "cannot breathe",
                    "hurt", "danger", "accident", "call emergency"}},
        {"mathematics", {"math", "calculate", "plus", "minus", "times", "divide", "fraction",
                         "percent", "equation", "sum", "product", "square root", "what is 2 + 2"}},
        {"health", {"health", "body", "doctor", "symptom", "nutrition", "first aid",
                    "medicine", "fever", "headache", "illness"}},
        {"english", {"grammar", "spelling", "vocabulary", "alphabet", "pronounce",
                     "sentence", "noun", "verb", "english"}},
        {"world", {"family", "community", "country", "capital of", "geography", "planet",
                   "earth", "ocean", "nature", "science", "technology", "history"}},
        {"daily_life", {"home", "food", "cook", "money", "travel", "time", "restaurant",
                        "shopping", "bus", "train"}},
        {"social", {"emotion", "feeling", "friend", "relationship", "manners", "culture",
                    "polite", "apologize"}},
        {"thinking", {"logic", "reason", "classify", "study", "solve a problem",
                      "problem solving", "step by step"}},
    };

    const Rule* best = nullptr;
    int best_hits = 0;
    for (const Rule& rule : kRules) {
        const int hits = count_matches(text, rule.terms);
        if (hits > best_hits) {
            best = &rule;
            best_hits = hits;
        }
    }
    if (!best) return RouteDecision{std::nullopt, 0.0f, "no domain keyword matched"};

    // A single keyword is a weak signal; repeated evidence raises confidence.
    const float confidence = std::min(0.99f, 0.55f + 0.12f * static_cast<float>(best_hits - 1));
    return RouteDecision{std::string(best->domain), confidence, "keyword match"};
}

std::optional<std::string> route_domain(std::string_view prompt) {
    return route_prompt(prompt).domain;
}

} // namespace cls
