#include "cls/chat.hpp"

#include "cls/format.hpp"
#include "cls/mmap.hpp"
#include "cls/tokenizer.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <sstream>
#include <unordered_set>
#include <unordered_map>
#include <vector>

namespace cls {
namespace {

void set_error(std::string* error, const std::string& message) { if (error) *error = message; }

std::vector<std::string> words(const std::string& s) {
    std::vector<std::string> out;
    std::vector<std::uint32_t> word;
    auto flush = [&] {
        if (!word.empty()) { out.push_back(decode_utf8(word)); word.clear(); }
    };
    for (std::uint32_t cp : encode_utf8(s)) {
        if (cp >= 'A' && cp <= 'Z') cp += 'a' - 'A';
        else if ((cp >= 0x00C0 && cp <= 0x00D6) || (cp >= 0x00D8 && cp <= 0x00DE)) cp += 0x20;
        else if (cp == 0x0130 || cp == 0x0131) cp = 'i';
        else if ((cp >= 0x0100 && cp <= 0x012F && (cp % 2 == 0)) ||
                 (cp >= 0x0132 && cp <= 0x0137 && (cp % 2 == 0)) ||
                 (cp >= 0x014A && cp <= 0x0177 && (cp % 2 == 0))) ++cp;
        const bool ascii_word = (cp < 128) && std::isalnum(static_cast<unsigned char>(cp));
        const bool unicode_space = cp == 0x00A0 || (cp >= 0x2000 && cp <= 0x206F) || cp == 0x3000;
        const bool unicode_punct = (cp >= 0x2000 && cp <= 0x206F) || (cp >= 0x3000 && cp <= 0x303F);
        if (ascii_word || (cp >= 128 && !unicode_space && !unicode_punct)) word.push_back(cp);
        else flush();
    }
    flush();
    return out;
}

class Expr {
public:
    explicit Expr(const std::string& s) : s_(s) {}
    bool parse(double& value) { pos_ = 0; value = sum(); skip(); return ok_ && pos_ == s_.size() && std::isfinite(value); }
private:
    const std::string& s_; size_t pos_ = 0; bool ok_ = true;
    void skip() { while (pos_ < s_.size() && std::isspace(static_cast<unsigned char>(s_[pos_]))) ++pos_; }
    double sum() { double x = product(); while (ok_) { skip(); if (pos_ >= s_.size() || (s_[pos_] != '+' && s_[pos_] != '-')) break; char op=s_[pos_++]; double y=product(); x=(op=='+')?x+y:x-y; } return x; }
    double product() { double x = atom(); while (ok_) { skip(); if (pos_ >= s_.size() || (s_[pos_] != '*' && s_[pos_] != '/')) break; char op=s_[pos_++]; double y=atom(); if (op=='/' && y==0) { ok_=false; return 0; } x=(op=='*')?x*y:x/y; } return x; }
    double atom() { skip(); if (pos_ < s_.size() && (s_[pos_]=='+' || s_[pos_]=='-')) { char op=s_[pos_++]; double x=atom(); return op=='-'?-x:x; }
        if (pos_ < s_.size() && s_[pos_]=='(') { ++pos_; double x=sum(); skip(); if (pos_>=s_.size() || s_[pos_++]!=')') ok_=false; return x; }
        const size_t start=pos_; bool digit=false; while (pos_<s_.size() && (std::isdigit(static_cast<unsigned char>(s_[pos_])) || s_[pos_]=='.')) { digit |= std::isdigit(static_cast<unsigned char>(s_[pos_])); ++pos_; }
        if (!digit) { ok_=false; return 0; } try { return std::stod(s_.substr(start,pos_-start)); } catch (...) { ok_=false; return 0; }
    }
};

bool calculate(const std::string& prompt, double& result, std::string& expression) {
    // Try operator-delimited spans; ignore surrounding natural-language words.
    for (size_t start=0; start<prompt.size(); ++start) {
        if (!(std::isdigit(static_cast<unsigned char>(prompt[start])) || prompt[start]=='(' || prompt[start]=='-' || prompt[start]=='+')) continue;
        for (size_t end=prompt.size(); end>start; --end) {
            std::string candidate=prompt.substr(start,end-start);
            if (candidate.find_first_of("+-*/") == std::string::npos) continue;
            double value=0; Expr parser(candidate);
            if (parser.parse(value)) { result=value; expression=candidate; return true; }
        }
    }
    return false;
}

std::string number(double value) { std::ostringstream out; out.precision(12); out << value; return out.str(); }

std::string singular(std::string value) {
    if (value.size() > 3 && value.back() == 's') value.pop_back();
    return value;
}

std::string capitalize(std::string value) {
    if (!value.empty() && value.front() >= 'a' && value.front() <= 'z') value.front() -= 'a' - 'A';
    return value;
}

} // namespace

bool solve_arithmetic(const std::string& prompt, std::string* answer, bool show_steps) {
    double value = 0.0;
    std::string expression;
    if (!calculate(prompt, value, expression)) return false;
    if (answer) {
        *answer = show_steps
            ? "Steps:\n1. Apply standard operator precedence to: " + expression + "\n2. Result: " + number(value)
            : number(value);
    }
    return true;
}

std::string reason_from_premises(const std::string& premises, const std::string& query,
                                bool show_steps) {
    std::unordered_map<std::string, std::string> membership;
    std::unordered_map<std::string, std::string> universal;
    std::istringstream input(premises);
    std::string sentence;
    while (std::getline(input, sentence, ';')) {
        std::istringstream lines(sentence);
        std::string fragment;
        while (std::getline(lines, fragment)) {
            const auto tokens = words(fragment);
            if (tokens.size() >= 4 && (tokens[0] == "all" || tokens[0] == "every") &&
                (tokens[2] == "are" || tokens[2] == "is")) {
                universal[singular(tokens[1])] = singular(tokens[3]);
            } else if (tokens.size() >= 3 && tokens[1] == "is") {
                std::size_t kind = 2;
                if (kind < tokens.size() && (tokens[kind] == "a" || tokens[kind] == "an")) ++kind;
                if (kind < tokens.size()) membership[tokens[0]] = singular(tokens[kind]);
            }
        }
    }

    auto tokens = words(query);
    if (!tokens.empty() && (tokens[0] == "is" || tokens[0] == "are")) tokens.erase(tokens.begin());
    if (tokens.size() >= 2 && (tokens[1] == "a" || tokens[1] == "an")) tokens.erase(tokens.begin() + 1);
    if (tokens.size() < 2) return {};
    const std::string entity = tokens.front();
    const std::string display_entity = capitalize(entity);
    const std::string target = singular(tokens.back());
    const auto fact = membership.find(entity);
    if (fact == membership.end()) return {};
    if (fact->second == target) {
        return show_steps ? "Conclusion: yes. Premise 1 states that " + display_entity + " is a " + target + "."
                          : "Yes. The premises state that " + display_entity + " is a " + target + ".";
    }
    const auto rule = universal.find(fact->second);
    if (rule == universal.end() || rule->second != target) return {};
    if (show_steps) {
        return "Conclusion: yes.\n1. Premise: " + display_entity + " is a " + fact->second + ".\n" +
               "2. Rule: every " + fact->second + " is a " + target + ".\n" +
               "3. Therefore, " + display_entity + " is a " + target + ".";
    }
    return "Yes. From the premises, " + display_entity + " is a " + target + ".";
}

std::string respond_chat(const std::filesystem::path& model, const std::string& prompt,
                         bool show_steps, std::string* error) {
    double value=0; std::string expression;
    if (calculate(prompt,value,expression)) {
        if (show_steps) return "Adımlar:\n1. İşlem önceliğine göre ifadeyi değerlendir: " + expression + "\n2. Sonuç: " + number(value);
        return number(value);
    }

    ReadOnlyMMap map; std::string local;
    if (!map.open(model.string(), &local)) { set_error(error,local); return {}; }
    if (map.size()<sizeof(FileHeader)+sizeof(FileFooter)) { set_error(error,"Model dosyası geçersiz veya eksik."); return {}; }
    FileHeader header{}; std::memcpy(&header,map.data(),sizeof(header));
    if (header.magic!=kMagic || header.block_count>100000 || header.block_table_offset>map.size() ||
        header.block_table_size>map.size()-header.block_table_offset || header.block_table_size<header.block_count*sizeof(BlockEntry)) {
        set_error(error,"Model başlığı veya blok tablosu geçersiz."); return {};
    }
    BlockEntry pairs{}; bool has_pairs=false;
    for (uint32_t i=0;i<header.block_count;++i) {
        BlockEntry b{}; std::memcpy(&b,map.data()+header.block_table_offset+i*sizeof(BlockEntry),sizeof(b));
        if (std::string(b.name.data())=="dialogue_pairs") { pairs=b; has_pairs=true; break; }
    }
    if (!has_pairs) return "Bu modelde konuşma örneği yok. Konuşma verileri ekleyip `train` komutunu yeniden çalıştır.";
    if (pairs.offset>map.size() || pairs.size>map.size()-pairs.offset) { set_error(error,"Konuşma bloğu model sınırlarının dışında."); return {}; }
    std::string data(reinterpret_cast<const char*>(map.data()+pairs.offset),static_cast<size_t>(pairs.size));

    auto query=words(prompt); std::unordered_set<std::string> qset(query.begin(),query.end());
    std::istringstream in(data); std::string header_line; double best=-1; std::string answer;
    while (std::getline(in,header_line)) {
        const auto tab=header_line.find('\t'); if(tab==std::string::npos) break;
        size_t qlen=0,alen=0; try { qlen=std::stoull(header_line.substr(0,tab)); alen=std::stoull(header_line.substr(tab+1)); } catch (...) { break; }
        const size_t pos=static_cast<size_t>(in.tellg());
        if(pos>data.size() || qlen+alen>data.size()-pos) break;
        std::string question=data.substr(pos,qlen), candidate_answer=data.substr(pos+qlen,alen);
        in.seekg(static_cast<std::streamoff>(pos+qlen+alen));
        auto qw=words(question); std::unordered_set<std::string> qwords(qw.begin(),qw.end());
        size_t common=0; for(const auto& w:qset) if(qwords.count(w)) ++common;
        double score=qset.empty()?0.0:static_cast<double>(common)/qset.size();
        if(score>best) { best=score; answer=std::move(candidate_answer); }
    }
    if(best<0.5 || answer.empty()) return "Bu konuda eğitim verimde uygun bir cevap bulamadım. Daha fazla örnekle yeniden eğitilebilir.";
    if(show_steps) return "Eğitim örneğindeki en yakın soruyu eşleştirdim.\n"+answer;
    return answer;
}

} // namespace cls
