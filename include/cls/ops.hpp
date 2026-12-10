#pragma once

#include <cstddef>

namespace cls::ops {

// Sets the worker count used by large matrix operations. 1 means serial.
// The setting is process-wide; calls are safe to repeat.
void set_threads(int threads);
int thread_count();

// y[t, o] = sum_i x[t, i] * w[o, i]
void matmul(const float* x, const float* w, float* y, int rows, int in, int out);
// y[t, o] += sum_i x[t, i] * w[o, i]
void matmul_acc(const float* x, const float* w, float* y, int rows, int in, int out);
// dx[t, i] = sum_o dy[t, o] * w[o, i]
void matmul_backward_input(const float* dy, const float* w, float* dx, int rows, int in, int out);
// dw[o, i] += sum_t dy[t, o] * x[t, i]
void matmul_backward_weight(const float* dy, const float* x, float* dw, int rows, int in, int out);

void add_inplace(float* dst, const float* src, std::size_t count);
void scale_inplace(float* data, std::size_t count, float factor);
float dot(const float* a, const float* b, std::size_t count);

void rmsnorm(const float* x, const float* weight, float* y, int rows, int dim, float eps);
void rmsnorm_backward(const float* dy, const float* x, const float* weight, float* dx,
                      int rows, int dim, float eps);
void rmsnorm_backward_weight(const float* dy, const float* x, float* dweight,
                             int rows, int dim, float eps);

void softmax_inplace(float* row, int count);
float softmax_cross_entropy(const float* logits, int rows, int cols, const int* targets, float* dlogits);

void gelu(const float* x, float* y, std::size_t count);
void gelu_backward(const float* x, const float* dy, float* dx, std::size_t count);

// Rotary position embedding. x is laid out as [tokens, heads, head_dim] and
// head_dim must be even. Rotation is applied in adjacent-half pairs.
void rope_forward(float* x, int tokens, int heads, int head_dim, int position_start, float base);
void rope_backward(float* dx, int tokens, int heads, int head_dim, int position_start, float base);

} // namespace cls::ops
