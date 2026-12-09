// AVX-512 kernels. Compiled as a separate object with -mavx512f and gated at
// runtime by CPUID + XCR0 checks in the runtime capability probe.
#include "cls/kernels.hpp"

#include <immintrin.h>

namespace cls::ops::avx512 {
namespace {

inline float horizontal_sum(__m512 value) {
    __m256 low = _mm512_castps512_ps256(value);
    __m256 high = _mm512_extractf32x8_ps(value, 1);
    __m256 sum = _mm256_add_ps(low, high);
    __m128 low128 = _mm256_castps256_ps128(sum);
    __m128 high128 = _mm256_extractf128_ps(sum, 1);
    __m128 total = _mm_add_ps(low128, high128);
    total = _mm_hadd_ps(total, total);
    total = _mm_hadd_ps(total, total);
    return _mm_cvtss_f32(total);
}

inline float dot_avx512(const float* x, const float* w, int count) {
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    int i = 0;
    for (; i + 32 <= count; i += 32) {
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(x + i), _mm512_loadu_ps(w + i), acc0);
        acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(x + i + 16), _mm512_loadu_ps(w + i + 16), acc1);
    }
    for (; i + 16 <= count; i += 16) {
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(x + i), _mm512_loadu_ps(w + i), acc0);
    }
    float sum = horizontal_sum(_mm512_add_ps(acc0, acc1));
    for (; i < count; ++i) sum += x[i] * w[i];
    return sum;
}

} // namespace

void matmul_acc(const float* x, const float* w, float* y, int rows, int in, int out) {
    for (int t = 0; t < rows; ++t) {
        const float* xr = x + static_cast<std::size_t>(t) * in;
        float* yr = y + static_cast<std::size_t>(t) * out;
        for (int o = 0; o < out; ++o) {
            yr[o] += dot_avx512(xr, w + static_cast<std::size_t>(o) * in, in);
        }
    }
}

void add_inplace(float* dst, const float* src, std::size_t count) {
    std::size_t i = 0;
    for (; i + 16 <= count; i += 16) {
        _mm512_storeu_ps(dst + i, _mm512_add_ps(_mm512_loadu_ps(dst + i), _mm512_loadu_ps(src + i)));
    }
    for (; i < count; ++i) dst[i] += src[i];
}

void scale_inplace(float* data, std::size_t count, float factor) {
    const __m512 factor_v = _mm512_set1_ps(factor);
    std::size_t i = 0;
    for (; i + 16 <= count; i += 16) {
        _mm512_storeu_ps(data + i, _mm512_mul_ps(_mm512_loadu_ps(data + i), factor_v));
    }
    for (; i < count; ++i) data[i] *= factor;
}

float dot(const float* a, const float* b, std::size_t count) {
    return dot_avx512(a, b, static_cast<int>(count));
}

} // namespace cls::ops::avx512
