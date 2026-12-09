#include "cls/log.hpp"

#include <cstdio>
#include <string>

namespace cls {
namespace {
std::string json_escape(std::string_view text) {
    std::string out;
    out.reserve(text.size() + 8);
    for (char c : text) {
        switch (c) {
        case '"': out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        default:
            if (static_cast<unsigned char>(c) < 0x20) {
                char buffer[8];
                std::snprintf(buffer, sizeof(buffer), "\\u%04x", static_cast<unsigned>(c));
                out += buffer;
            } else {
                out += c;
            }
        }
    }
    return out;
}
} // namespace

const char* log_level_name(LogLevel level) {
    switch (level) {
    case LogLevel::Error: return "error";
    case LogLevel::Warn: return "warn";
    case LogLevel::Info: return "info";
    case LogLevel::Debug: return "debug";
    case LogLevel::Trace: return "trace";
    }
    return "info";
}

bool parse_log_level(std::string_view text, LogLevel& out) {
    if (text == "error") { out = LogLevel::Error; return true; }
    if (text == "warn" || text == "warning") { out = LogLevel::Warn; return true; }
    if (text == "info") { out = LogLevel::Info; return true; }
    if (text == "debug") { out = LogLevel::Debug; return true; }
    if (text == "trace") { out = LogLevel::Trace; return true; }
    return false;
}

Log& Log::get() {
    static Log logger;
    return logger;
}

void Log::set_min_level(LogLevel level) {
    std::lock_guard<std::mutex> lock(mutex_);
    min_level_ = level;
}

LogLevel Log::min_level() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return min_level_;
}

bool Log::enabled(LogLevel level) const {
    return static_cast<int>(level) <= static_cast<int>(min_level());
}

void Log::set_json(bool enabled) {
    std::lock_guard<std::mutex> lock(mutex_);
    json_ = enabled;
}

bool Log::json() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return json_;
}

void Log::add_sink(LogSink sink) {
    if (!sink) return;
    std::lock_guard<std::mutex> lock(mutex_);
    sinks_.push_back(std::move(sink));
}

void Log::clear_sinks() {
    std::lock_guard<std::mutex> lock(mutex_);
    sinks_.clear();
}

void Log::write(LogLevel level, std::string_view service, std::string message) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (static_cast<int>(level) > static_cast<int>(min_level_)) return;

    if (json_) {
        std::string line = "{\"level\":\"";
        line += log_level_name(level);
        line += "\",\"service\":\"";
        line += json_escape(service);
        line += "\",\"message\":\"";
        line += json_escape(message);
        line += "\"}\n";
        std::fwrite(line.data(), 1, line.size(), stderr);
    } else {
        std::fprintf(stderr, "[%s] %s\n", std::string(service).c_str(), message.c_str());
    }
    std::fflush(stderr);

    const LogRecord record{level, std::string(service), std::move(message)};
    for (const auto& sink : sinks_) sink(record);
}

} // namespace cls
