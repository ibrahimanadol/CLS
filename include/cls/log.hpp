#pragma once

#include <format>
#include <functional>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

namespace cls {

enum class LogLevel : int {
    Error = 0,
    Warn = 1,
    Info = 2,
    Debug = 3,
    Trace = 4,
};

const char* log_level_name(LogLevel level);
bool parse_log_level(std::string_view text, LogLevel& out);

struct LogRecord {
    LogLevel level = LogLevel::Info;
    std::string service;
    std::string message;
};

using LogSink = std::function<void(const LogRecord&)>;

// Process-wide logger. Messages are written to stderr so that stdout remains a
// clean data channel for generated text, JSON output and pipes.
class Log {
public:
    static Log& get();

    void set_min_level(LogLevel level);
    LogLevel min_level() const;
    bool enabled(LogLevel level) const;

    void set_json(bool enabled);
    bool json() const;

    // An extra sink is useful for SDK users and for tests. Sinks are invoked
    // after the default stderr sink, with the logger lock held.
    void add_sink(LogSink sink);
    void clear_sinks();

    void write(LogLevel level, std::string_view service, std::string message);

    template <typename... Args>
    void error(std::string_view service, std::format_string<Args...> fmt, Args&&... args) {
        log(LogLevel::Error, service, fmt, std::forward<Args>(args)...);
    }
    template <typename... Args>
    void warn(std::string_view service, std::format_string<Args...> fmt, Args&&... args) {
        log(LogLevel::Warn, service, fmt, std::forward<Args>(args)...);
    }
    template <typename... Args>
    void info(std::string_view service, std::format_string<Args...> fmt, Args&&... args) {
        log(LogLevel::Info, service, fmt, std::forward<Args>(args)...);
    }
    template <typename... Args>
    void debug(std::string_view service, std::format_string<Args...> fmt, Args&&... args) {
        log(LogLevel::Debug, service, fmt, std::forward<Args>(args)...);
    }
    template <typename... Args>
    void trace(std::string_view service, std::format_string<Args...> fmt, Args&&... args) {
        log(LogLevel::Trace, service, fmt, std::forward<Args>(args)...);
    }

private:
    Log() = default;
    template <typename... Args>
    void log(LogLevel level, std::string_view service, std::format_string<Args...> fmt, Args&&... args) {
        if (!enabled(level)) return;
        write(level, service, std::format(fmt, std::forward<Args>(args)...));
    }

    mutable std::mutex mutex_;
    LogLevel min_level_ = LogLevel::Info;
    bool json_ = false;
    std::vector<LogSink> sinks_;
};

// Short helpers used throughout the engine.
template <typename... Args>
inline void log_error(std::string_view service, std::format_string<Args...> fmt, Args&&... args) {
    Log::get().error(service, fmt, std::forward<Args>(args)...);
}
template <typename... Args>
inline void log_warn(std::string_view service, std::format_string<Args...> fmt, Args&&... args) {
    Log::get().warn(service, fmt, std::forward<Args>(args)...);
}
template <typename... Args>
inline void log_info(std::string_view service, std::format_string<Args...> fmt, Args&&... args) {
    Log::get().info(service, fmt, std::forward<Args>(args)...);
}
template <typename... Args>
inline void log_debug(std::string_view service, std::format_string<Args...> fmt, Args&&... args) {
    Log::get().debug(service, fmt, std::forward<Args>(args)...);
}
template <typename... Args>
inline void log_trace(std::string_view service, std::format_string<Args...> fmt, Args&&... args) {
    Log::get().trace(service, fmt, std::forward<Args>(args)...);
}

} // namespace cls
