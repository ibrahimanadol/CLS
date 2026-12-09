// AVX2/FMA kernels. This translation unit is compiled with -mavx2 -mfma (or
// /arch:AVX2) and is only ever called after a runtime CPUID check.
#include "cls/kernels.hpp"

#include <immintrin.h>

#include <cstring>

namespace cls::ops::avx2 {
namespace {

inline float horizontal_sum(__m256 value) {
    __m128 low = _mm256_castps256_ps128(value);
    __m128 high = _mm256_extractf128_ps(value, 1);
    __m128 sum = _mm_add_ps(low, high);
    sum = _mm_hadd_ps(sum, sum);
    sum = _mm_hadd_ps(sum, sum);
    return _mm_cvtss_f32(sum);
}

// Computes sum(x[i] * w[i]) using two independent accumulators so that the
// FMA latency is hidden on typical out-of-order cores.
inline float dot_avx2(const float* x, const float* w, int count) {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 16 <= count; i += 16) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(x + i), _mm256_loadu_ps(w + i), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(x + i + 8), _mm256_loadu_ps(w + i + 8), acc1);
    }
    for (; i + 8 <= count; i += 8) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(x + i), _mm256_loadu_ps(w + i), acc0);
    }
    float sum = horizontal_sum(_mm256_add_ps(acc0, acc1));
    for (; i < count; ++i) sum += x[i] * w[i];
    return sum;
}

} // namespace

void matmul_acc(const float* x, const float* w, float* y, int rows, int in, int out) {
    for (int t = 0; t < rows; ++t) {
        const float* xr = x + static_cast<std::size_t>(t) * in;
        float* yr = y + static_cast<std::size_t>(t) * out;
        int o = 0;
        for (; o + 4 <= out; o += 4) {
            yr[o] += dot_avx2(xr, w + static_cast<std::size_t>(o) * in, in);
            yr[o + 1] += dot_avx2(xr, w + static_cast<std::size_t>(o + 1) * in, in);
            yr[o + 2] += dot_avx2(xr, w + static_cast<std::size_t>(o + 2) * in, in);
            yr[o + 3] += dot_avx2(xr, w + static_cast<std::size_t>(o + 3) * in, in);
        }
        for (; o < out; ++o) yr[o] += dot_avx2(xr, w + static_cast<std::size_t>(o) * in, in);
    }
}

void matmul_backward_input(const float* dy, const float* w, float* dx, int rows, int in, int out) {
    std::memset(dx, 0, static_cast<std::size_t>(rows) * in * sizeof(float));
    for (int t = 0; t < rows; ++t) {
        const float* dyr = dy + static_cast<std::size_t>(t) * out;
        float* dxr = dx + static_cast<std::size_t>(t) * in;
        for (int o = 0; o < out; ++o) {
            const float g = dyr[o];
            if (g == 0.0f) continue;
            const __m256 gv = _mm256_set1_ps(g);
            const float* wr = w + static_cast<std::size_t>(o) * in;
            int i = 0;
            for (; i + 8 <= in; i += 8) {
                const __m256 current = _mm256_loadu_ps(dxr + i);
                _mm256_storeu_ps(dxr + i, _mm256_fmadd_ps(gv, _mm256_loadu_ps(wr + i), current));
            }
            for (; i < in; ++i) dxr[i] += g * wr[i];
        }
    }
}

void matmul_backward_weight(const float* dy, const float* x, float* dw, int rows, int in, int out) {
    for (int o = 0; o < out; ++o) {
        float* dwr = dw + static_cast<std::size_t>(o) * in;
        for (int t = 0; t < rows; ++t) {
            const float g = dy[static_cast<std::size_t>(t) * out + o];
            if (g == 0.0f) continue;
            const __m256 gv = _mm256_set1_ps(g);
            const float* xr = x + static_cast<std::size_t>(t) * in;
            int i = 0;
            for (; i + 8 <= in; i += 8) {
                const __m256 current = _mm256_loadu_ps(dwr + i);
                _mm256_storeu_ps(dwr + i, _mm256_fmadd_ps(gv, _mm256_loadu_ps(xr + i), current));
            }
            for (; i < in; ++i) dwr[i] += g * xr[i];
        }
    }
}

void add_inplace(float* dst, const float* src, std::size_t count) {
    std::size_t i = 0;
    for (; i + 8 <= count; i += 8) {
        _mm256_storeu_ps(dst + i, _mm256_add_ps(_mm256_loadu_ps(dst + i), _mm256_loadu_ps(src + i)));
    }
    for (; i < count; ++i) dst[i] += src[i];
}

void scale_inplace(float* data, std::size_t count, float factor) {
    const __m256 factor_v = _mm256_set1_ps(factor);
    std::size_t i = 0;
    for (; i + 8 <= count; i += 8) {
        _mm256_storeu_ps(data + i, _mm256_mul_ps(_mm256_loadu_ps(data + i), factor_v));
    }
    for (; i < count; ++i) data[i] *= factor;
}

float dot(const float* a, const float* b, std::size_t count) {
    return dot_avx2(a, b, static_cast<int>(count));
}

} // namespace cls::ops::avx2
