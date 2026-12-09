#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace cls {

struct Tensor {
    std::string name;
    std::vector<std::uint64_t> shape;
    std::vector<float> values;

    Tensor() = default;
    Tensor(std::string tensor_name, std::vector<std::uint64_t> tensor_shape)
        : name(std::move(tensor_name)), shape(std::move(tensor_shape)) {
        std::uint64_t count = 1;
        for (const auto dim : shape) count *= dim;
        values.assign(static_cast<std::size_t>(count), 0.0f);
    }

    std::uint64_t count() const { return static_cast<std::uint64_t>(values.size()); }
    float* data() { return values.data(); }
    const float* data() const { return values.data(); }
};

} // namespace cls
