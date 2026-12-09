#include "cls/kernels.hpp"
#include <immintrin.h>

namespace cls {

void merge_u32_saturating_avx2(std::uint32_t* dst, const std::uint32_t* src, std::size_t count) {
    std::size_t i = 0;
    const __m256i sign = _mm256_set1_epi32(static_cast<int>(0x80000000u));
    const __m256i vmax = _mm256_set1_epi32(-1);
    for (; i + 8 <= count; i += 8) {
        const __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i));
        const __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
        const __m256i sum = _mm256_add_epi32(a, b);
        const __m256i ua = _mm256_xor_si256(a, sign);
        const __m256i us = _mm256_xor_si256(sum, sign);
        const __m256i overflow = _mm256_cmpgt_epi32(ua, us);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), _mm256_blendv_epi8(sum, vmax, overflow));
    }
    merge_u32_saturating_scalar(dst + i, src + i, count - i);
}

float dot_f32_avx2(const float* a, const float* b, std::size_t count) {
    std::size_t i = 0;
    __m256 sum = _mm256_setzero_ps();
    for (; i + 8 <= count; i += 8) {
        const __m256 x = _mm256_loadu_ps(a + i);
        const __m256 y = _mm256_loadu_ps(b + i);
        sum = _mm256_add_ps(sum, _mm256_mul_ps(x, y));
    }
    alignas(32) float lanes[8];
    _mm256_store_ps(lanes, sum);
    float result = 0.0f;
    for (float lane : lanes) result += lane;
    for (; i < count; ++i) result += a[i] * b[i];
    return result;
}

} // namespace cls
