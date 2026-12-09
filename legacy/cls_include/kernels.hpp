#pragma once

#include <cstddef>
#include <cstdint>

namespace cls {
void merge_u32_saturating_scalar(std::uint32_t* dst, const std::uint32_t* src, std::size_t count);
float dot_f32_scalar(const float* a, const float* b, std::size_t count);
#if defined(CLS_HAS_AVX2_KERNELS)
void merge_u32_saturating_avx2(std::uint32_t* dst, const std::uint32_t* src, std::size_t count);
float dot_f32_avx2(const float* a, const float* b, std::size_t count);
#endif
#if defined(CLS_HAS_AVX512_KERNELS)
void merge_u32_saturating_avx512(std::uint32_t* dst, const std::uint32_t* src, std::size_t count);
float dot_f32_avx512(const float* a, const float* b, std::size_t count);
#endif
}
