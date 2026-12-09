#include "cls/service.hpp"

#include "cls/tokenizer.hpp"

#include <unordered_map>

namespace cls {
namespace {
void set_error(std::string* error, const std::string& value) { if (error) *error = value; }

std::string lower_utf8(std::string_view text) {
    auto cps = encode_utf8(text);
    for (auto& cp : cps) {
        if (cp >= 'A' && cp <= 'Z') cp += 'a' - 'A';
        else if ((cp >= 0x00C0 && cp <= 0x00D6) || (cp >= 0x00D8 && cp <= 0x00DE)) cp += 0x20;
        else if (cp == 0x0130) cp = 'i';
    }
    return decode_utf8(cps);
}

const std::unordered_map<std::string, std::string>& tr_en() {
    static const std::unordered_map<std::string, std::string> dict{
        {"merhaba", "hello"}, {"g\u00FCnayd\u0131n", "good morning"}, {"iyi g\u00FCnler", "have a nice day"},
        {"iyi ak\u015Famlar", "good evening"}, {"iyi geceler", "good night"},
        {"nas\u0131ls\u0131n", "how are you"}, {"te\u015Fekk\u00FCr ederim", "thank you"},
        {"l\u00FCtfen", "please"}, {"evet", "yes"}, {"hay\u0131r", "no"}, {"yard\u0131m", "help"},
        {"ad\u0131n ne", "what is your name"}, {"benim ad\u0131m", "my name is"},
        {"g\u00FCle g\u00FCle", "goodbye"}, {"kedi", "cat"}, {"k\u00F6pek", "dog"},
        {"kitap", "book"}, {"su", "water"}, {"bilgisayar", "computer"},
        {"matematik", "mathematics"}, {"bilim", "science"}, {"\u00FClke", "country"},
        {"ba\u015Fkent", "capital city"}, {"arkada\u015F", "friend"}, {"g\u00FCn", "day"}
    };
    return dict;
}

const std::unordered_map<std::string, std::string>& en_tr() {
    static const std::unordered_map<std::string, std::string> dict{
        {"hello", "merhaba"}, {"good morning", "g\u00FCnayd\u0131n"}, {"good day", "iyi g\u00FCnler"},
        {"good evening", "iyi ak\u015Famlar"}, {"good night", "iyi geceler"},
        {"how are you", "nas\u0131ls\u0131n"}, {"thank you", "te\u015Fekk\u00FCr ederim"},
        {"please", "l\u00FCtfen"}, {"yes", "evet"}, {"no", "hay\u0131r"}, {"help", "yard\u0131m"},
        {"what is your name", "ad\u0131n ne"}, {"my name is", "benim ad\u0131m"},
        {"goodbye", "g\u00FCle g\u00FCle"}, {"cat", "kedi"}, {"dog", "k\u00F6pek"},
        {"book", "kitap"}, {"water", "su"}, {"computer", "bilgisayar"},
        {"mathematics", "matematik"}, {"science", "bilim"}, {"country", "\u00FClke"},
        {"capital city", "ba\u015Fkent"}, {"friend", "arkada\u015F"}, {"day", "g\u00FCn"}
    };
    return dict;
}
} // namespace

std::string process_service_message(std::string_view message, std::string* error) {
    constexpr std::string_view prefix = "[service]";
    if (message.substr(0, prefix.size()) != prefix) {
        set_error(error, "Service message must begin with [service].");
        return {};
    }
    auto body = message.substr(prefix.size());
    while (!body.empty() && (body.front() == ' ' || body.front() == '\t')) body.remove_prefix(1);
    bool to_english = false;
    constexpr std::string_view en = "translate-to-en:";
    constexpr std::string_view tr = "translate-to-tr:";
    if (body.substr(0, en.size()) == en) { to_english = true; body.remove_prefix(en.size()); }
    else if (body.substr(0, tr.size()) == tr) body.remove_prefix(tr.size());
    else { set_error(error, "Use translate-to-en: or translate-to-tr: after [service]."); return {}; }
    while (!body.empty() && (body.front() == ' ' || body.front() == '\t')) body.remove_prefix(1);
    const std::string original(body);
    const auto& dictionary = to_english ? tr_en() : en_tr();
    std::string lookup = lower_utf8(body);
    std::string punctuation;
    while (!lookup.empty() && (lookup.back() == '.' || lookup.back() == '!' || lookup.back() == '?')) {
        punctuation.insert(punctuation.begin(), lookup.back());
        lookup.pop_back();
    }
    const auto found = dictionary.find(lookup);
    const std::string direction = to_english ? "en: " : "tr: ";
    if (found == dictionary.end())
        return std::string("[service] untranslated-to-") + direction + original;
    return std::string("[service] translated-to-") + direction + found->second + punctuation;
}

} // namespace cls
