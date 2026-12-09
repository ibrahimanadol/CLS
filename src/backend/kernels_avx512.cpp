#include "cls/kernels.hpp"
#include <immintrin.h>

namespace cls {

void merge_u32_saturating_avx512(std::uint32_t* dst, const std::uint32_t* src, std::size_t count) {
    std::size_t i = 0;
    const __m512i vmax = _mm512_set1_epi32(-1);
    for (; i + 16 <= count; i += 16) {
        const __m512i a = _mm512_loadu_si512(reinterpret_cast<const void*>(dst + i));
        const __m512i b = _mm512_loadu_si512(reinterpret_cast<const void*>(src + i));
        const __m512i sum = _mm512_add_epi32(a, b);
        const __mmask16 overflow = _mm512_cmp_epu32_mask(sum, a, _MM_CMPINT_LT);
        _mm512_storeu_si512(reinterpret_cast<void*>(dst + i), _mm512_mask_mov_epi32(sum, overflow, vmax));
    }
    merge_u32_saturating_scalar(dst + i, src + i, count - i);
}

float dot_f32_avx512(const float* a, const float* b, std::size_t count) {
    std::size_t i = 0;
    __m512 sum = _mm512_setzero_ps();
    for (; i + 16 <= count; i += 16) {
        const __m512 x = _mm512_loadu_ps(a + i);
        const __m512 y = _mm512_loadu_ps(b + i);
        sum = _mm512_add_ps(sum, _mm512_mul_ps(x, y));
    }
    float result = _mm512_reduce_add_ps(sum);
    for (; i < count; ++i) result += a[i] * b[i];
    return result;
}

} // namespace cls
