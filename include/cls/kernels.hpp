#pragma once

#include <cstddef>

// Hand-written, architecture-specific kernels. The generic implementations in
// ops.cpp dispatch here only when both the build and the running CPU support
// the required instruction set. Keep these declarations free of intrinsics so
// that ops.cpp can stay a portable translation unit.
namespace cls::ops::avx2 {

void matmul_acc(const float* x, const float* w, float* y, int rows, int in, int out);
void matmul_backward_input(const float* dy, const float* w, float* dx, int rows, int in, int out);
void matmul_backward_weight(const float* dy, const float* x, float* dw, int rows, int in, int out);
void add_inplace(float* dst, const float* src, std::size_t count);
void scale_inplace(float* data, std::size_t count, float factor);
float dot(const float* a, const float* b, std::size_t count);

} // namespace cls::ops::avx2

namespace cls::ops::avx512 {

void matmul_acc(const float* x, const float* w, float* y, int rows, int in, int out);
void add_inplace(float* dst, const float* src, std::size_t count);
void scale_inplace(float* data, std::size_t count, float factor);
float dot(const float* a, const float* b, std::size_t count);

} // namespace cls::ops::avx512
