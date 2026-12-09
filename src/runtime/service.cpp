#include "cls/service.hpp"

#include <algorithm>

namespace cls {

void ServiceBus::subscribe(std::string name, Handler handler) {
    if (name.empty() || !handler) return;
    std::lock_guard<std::mutex> lock(mutex_);
    handlers_[std::move(name)].push_back(std::move(handler));
}

bool ServiceBus::unsubscribe(std::string_view name) {
    std::lock_guard<std::mutex> lock(mutex_);
    return handlers_.erase(std::string(name)) > 0;
}

bool ServiceBus::publish(std::string_view service, std::string_view payload) const {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = handlers_.find(std::string(service));
    if (it == handlers_.end()) return false;
    // Copy so that handlers may subscribe/unsubscribe from inside a callback.
    const auto handlers = it->second;
    for (const auto& handler : handlers) handler(service, payload);
    return !handlers.empty();
}

std::vector<std::string> ServiceBus::channels() const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<std::string> names;
    names.reserve(handlers_.size());
    for (const auto& [name, handlers] : handlers_) {
        if (!handlers.empty()) names.push_back(name);
    }
    std::sort(names.begin(), names.end());
    return names;
}

} // namespace cls
