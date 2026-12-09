#include "cls/router.hpp"

#include "cls/util.hpp"

#include <algorithm>
#include <initializer_list>

namespace cls {
namespace {

bool contains_any(const std::string& text, std::initializer_list<std::string_view> terms) {
    return std::any_of(terms.begin(), terms.end(),
                       [&](std::string_view term) { return text.find(term) != std::string::npos; });
}

} // namespace

std::optional<std::string> route_domain(std::string_view prompt) {
    const std::string text = to_lower(std::string(prompt));
    if (contains_any(text, {"hello", "hi", "good morning", "good afternoon", "good evening",
                            "how are you", "who are you", "what is your name"})) {
        return std::nullopt;
    }
    if (contains_any(text, {"fire", "emergency", "bleeding", "can't breathe", "cannot breathe",
                            "hurt", "danger", "accident", "call emergency"})) {
        return "safety";
    }
    if (contains_any(text, {"math", "calculate", "plus", "minus", "times", "divide", "fraction",
                            "percent", "equation", "sum", "product", "square root", "what is 2 + 2"})) {
        return "mathematics";
    }
    if (contains_any(text, {"health", "body", "doctor", "symptom", "nutrition", "first aid",
                            "medicine", "fever", "headache", "illness"})) {
        return "health";
    }
    if (contains_any(text, {"grammar", "spelling", "vocabulary", "alphabet", "pronounce",
                            "sentence", "noun", "verb", "english"})) {
        return "english";
    }
    if (contains_any(text, {"family", "community", "country", "capital of", "geography", "planet",
                            "earth", "ocean", "nature", "science", "technology", "history"})) {
        return "world";
    }
    if (contains_any(text, {"home", "food", "cook", "money", "travel", "time", "restaurant",
                            "shopping", "bus", "train"})) {
        return "daily_life";
    }
    if (contains_any(text, {"emotion", "feeling", "friend", "relationship", "manners", "culture",
                            "polite", "apologize"})) {
        return "social";
    }
    if (contains_any(text, {"logic", "reason", "classify", "study", "solve a problem",
                            "problem solving", "step by step"})) {
        return "thinking";
    }
    return std::nullopt;
}

} // namespace cls
