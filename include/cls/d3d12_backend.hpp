#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace cls {
struct D3D12DeviceInfo {
    bool available = false;
    std::string adapter;
    std::uint64_t local_budget = 0;
    std::uint64_t local_usage = 0;
    std::uint64_t available_bytes = 0;
};

bool d3d12_get_device_info(D3D12DeviceInfo* info, std::string* error = nullptr);
bool d3d12_merge_u32(std::uint32_t* destination, const std::uint32_t* source,
                     std::size_t count, std::string* error = nullptr);
}
