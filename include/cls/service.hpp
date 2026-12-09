#pragma once

#include <functional>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace cls {

// Generic message bus behind the [Service:Subservice] protocol. The engine
// publishes lifecycle and progress events here; SDK users can subscribe to
// built-in channels or register their own services.
class ServiceBus {
public:
    using Handler = std::function<void(std::string_view service, std::string_view payload)>;

    void subscribe(std::string name, Handler handler);
    bool unsubscribe(std::string_view name);
    // Returns true when at least one handler accepted the message.
    bool publish(std::string_view service, std::string_view payload) const;
    std::vector<std::string> channels() const;

private:
    mutable std::mutex mutex_;
    std::unordered_map<std::string, std::vector<Handler>> handlers_;
};

} // namespace cls
