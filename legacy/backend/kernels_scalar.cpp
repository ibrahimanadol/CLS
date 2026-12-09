#include "cls/kernels.hpp"
#include <limits>

namespace cls {
void merge_u32_saturating_scalar(std::uint32_t* dst, const std::uint32_t* src, std::size_t count) {
    for (std::size_t i = 0; i < count; ++i) {
        const std::uint64_t sum = static_cast<std::uint64_t>(dst[i]) + src[i];
        dst[i] = sum > std::numeric_limits<std::uint32_t>::max()
            ? std::numeric_limits<std::uint32_t>::max() : static_cast<std::uint32_t>(sum);
    }
}

float dot_f32_scalar(const float* a, const float* b, std::size_t count) {
    float result = 0.0f;
    for (std::size_t i = 0; i < count; ++i) result += a[i] * b[i];
    return result;
}
} // namespace cls
