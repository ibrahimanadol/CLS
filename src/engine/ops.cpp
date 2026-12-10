#include "cls/ops.hpp"
#include "cls/kernels.hpp"
#include "cls/runtime.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <functional>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

namespace cls::ops {
namespace {

std::atomic<int> g_matmul_threads{1};

// Persistent worker pool for row-parallel matrix operations. Creating threads
// per matmul call dominates runtime on small models, so workers stay alive and
// receive row-range jobs through a generation counter.
class RowPool {
public:
    ~RowPool() { stop(); }

    void resize(int threads) {
        stop();
        std::lock_guard<std::mutex> lock(mutex_);
        stop_ = false;
        size_ = threads;
        workers_.reserve(static_cast<std::size_t>(size_));
        const std::size_t start_generation = generation_;
        for (int index = 0; index < size_; ++index) {
            workers_.emplace_back([this, index, start_generation] {
                loop(index, start_generation);
            });
        }
    }

    void stop() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stop_ = true;
            ++generation_;
        }
        wake_.notify_all();
        for (auto& worker : workers_) {
            if (worker.joinable()) worker.join();
        }
        workers_.clear();
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stop_ = false;
            size_ = 0;
        }
    }

    void run(int rows, int threads, const std::function<void(int)>& job) {
        const int workers = std::min(threads, rows);
        if (workers <= 1) {
            for (int row = 0; row < rows; ++row) job(row);
            return;
        }
        {
            std::lock_guard<std::mutex> lock(mutex_);
            job_ = job;
            rows_ = rows;
            job_workers_ = workers;
            pending_ = workers;
            ++generation_;
        }
        wake_.notify_all();
        std::unique_lock<std::mutex> lock(mutex_);
        done_.wait(lock, [this] { return pending_ == 0; });
    }

private:
    void loop(int index, std::size_t seen) {
        for (;;) {
            std::function<void(int)> job;
            int rows = 0;
            int workers = 0;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                wake_.wait(lock, [&] { return stop_ || generation_ != seen; });
                if (stop_) return;
                seen = generation_;
                job = job_;
                rows = rows_;
                workers = job_workers_;
            }
            const bool active = index < workers;
            if (active) {
                const int chunk = (rows + workers - 1) / workers;
                const int begin = index * chunk;
                const int end = std::min(rows, begin + chunk);
                for (int row = begin; row < end; ++row) job(row);
            }
            std::lock_guard<std::mutex> lock(mutex_);
            if (active && --pending_ == 0) done_.notify_one();
        }
    }

    std::mutex mutex_;
    std::condition_variable wake_;
    std::condition_variable done_;
    std::vector<std::thread> workers_;
    std::function<void(int)> job_;
    std::size_t generation_ = 0;
    int rows_ = 0;
    int job_workers_ = 0;
    int pending_ = 0;
    int size_ = 0;
    bool stop_ = false;
};

RowPool& pool() {
    static RowPool instance;
    return instance;
}

void parallel_rows(int rows, int min_rows, const std::function<void(int)>& work) {
    const int requested = g_matmul_threads.load(std::memory_order_relaxed);
    if (requested <= 1 || rows < min_rows) {
        for (int row = 0; row < rows; ++row) work(row);
        return;
    }
    pool().run(rows, requested, work);
}

void matmul_acc_serial(const float* x, const float* w, float* y, int rows, int in, int out) {
#if defined(CLS_HAS_AVX512_KERNELS)
    if (cpu_supports_avx512f()) {
        avx512::matmul_acc(x, w, y, rows, in, out);
        return;
    }
#endif
#if defined(CLS_HAS_AVX2_KERNELS)
    if (cpu_supports_avx2()) {
        avx2::matmul_acc(x, w, y, rows, in, out);
        return;
    }
#endif
    for (int t = 0; t < rows; ++t) {
        const float* xr = x + static_cast<std::size_t>(t) * in;
        float* yr = y + static_cast<std::size_t>(t) * out;
        for (int o = 0; o < out; ++o) {
            const float* wr = w + static_cast<std::size_t>(o) * in;
            float sum = yr[o];
            int i = 0;
            for (; i + 4 <= in; i += 4) {
                sum += xr[i] * wr[i] + xr[i + 1] * wr[i + 1] + xr[i + 2] * wr[i + 2] + xr[i + 3] * wr[i + 3];
            }
            for (; i < in; ++i) sum += xr[i] * wr[i];
            yr[o] = sum;
        }
    }
}

void matmul_backward_input_serial(const float* dy, const float* w, float* dx, int rows, int in, int out) {
#if defined(CLS_HAS_AVX2_KERNELS)
    if (cpu_supports_avx2()) {
        avx2::matmul_backward_input(dy, w, dx, rows, in, out);
        return;
    }
#endif
    std::memset(dx, 0, static_cast<std::size_t>(rows) * in * sizeof(float));
    for (int t = 0; t < rows; ++t) {
        const float* dyr = dy + static_cast<std::size_t>(t) * out;
        float* dxr = dx + static_cast<std::size_t>(t) * in;
        for (int o = 0; o < out; ++o) {
            const float g = dyr[o];
            if (g == 0.0f) continue;
            const float* wr = w + static_cast<std::size_t>(o) * in;
            for (int i = 0; i < in; ++i) dxr[i] += g * wr[i];
        }
    }
}

} // namespace

void set_threads(int threads) {
    const int value = std::max(1, threads);
    g_matmul_threads.store(value, std::memory_order_relaxed);
    static std::atomic<int> pool_size{0};
    if (pool_size.exchange(value) == value) return;
    if (value > 1) {
        pool().resize(value);
    } else {
        pool().stop();
    }
}

int thread_count() {
    return g_matmul_threads.load(std::memory_order_relaxed);
}

void matmul(const float* x, const float* w, float* y, int rows, int in, int out) {
    std::memset(y, 0, static_cast<std::size_t>(rows) * out * sizeof(float));
    matmul_acc(x, w, y, rows, in, out);
}

void matmul_acc(const float* x, const float* w, float* y, int rows, int in, int out) {
    if (g_matmul_threads.load(std::memory_order_relaxed) <= 1 || rows < 8) {
        matmul_acc_serial(x, w, y, rows, in, out);
        return;
    }
    parallel_rows(rows, 8, [&](int row) {
        matmul_acc_serial(x + static_cast<std::size_t>(row) * in, w,
                          y + static_cast<std::size_t>(row) * out, 1, in, out);
    });
}

void matmul_backward_input(const float* dy, const float* w, float* dx, int rows, int in, int out) {
    if (g_matmul_threads.load(std::memory_order_relaxed) <= 1 || rows < 8) {
        matmul_backward_input_serial(dy, w, dx, rows, in, out);
        return;
    }
    std::memset(dx, 0, static_cast<std::size_t>(rows) * in * sizeof(float));
    parallel_rows(rows, 8, [&](int row) {
        matmul_backward_input_serial(dy + static_cast<std::size_t>(row) * out, w,
                                     dx + static_cast<std::size_t>(row) * in, 1, in, out);
    });
}

void matmul_backward_weight(const float* dy, const float* x, float* dw, int rows, int in, int out) {
#if defined(CLS_HAS_AVX2_KERNELS)
    if (cpu_supports_avx2()) {
        avx2::matmul_backward_weight(dy, x, dw, rows, in, out);
        return;
    }
#endif
    for (int o = 0; o < out; ++o) {
        float* dwr = dw + static_cast<std::size_t>(o) * in;
        for (int t = 0; t < rows; ++t) {
            const float g = dy[static_cast<std::size_t>(t) * out + o];
            if (g == 0.0f) continue;
            const float* xr = x + static_cast<std::size_t>(t) * in;
            for (int i = 0; i < in; ++i) dwr[i] += g * xr[i];
        }
    }
}

void add_inplace(float* dst, const float* src, std::size_t count) {
#if defined(CLS_HAS_AVX512_KERNELS)
    if (cpu_supports_avx512f()) {
        avx512::add_inplace(dst, src, count);
        return;
    }
#endif
#if defined(CLS_HAS_AVX2_KERNELS)
    if (cpu_supports_avx2()) {
        avx2::add_inplace(dst, src, count);
        return;
    }
#endif
    for (std::size_t i = 0; i < count; ++i) dst[i] += src[i];
}

void scale_inplace(float* data, std::size_t count, float factor) {
#if defined(CLS_HAS_AVX512_KERNELS)
    if (cpu_supports_avx512f()) {
        avx512::scale_inplace(data, count, factor);
        return;
    }
#endif
#if defined(CLS_HAS_AVX2_KERNELS)
    if (cpu_supports_avx2()) {
        avx2::scale_inplace(data, count, factor);
        return;
    }
#endif
    for (std::size_t i = 0; i < count; ++i) data[i] *= factor;
}

float dot(const float* a, const float* b, std::size_t count) {
#if defined(CLS_HAS_AVX512_KERNELS)
    if (cpu_supports_avx512f()) return avx512::dot(a, b, count);
#endif
#if defined(CLS_HAS_AVX2_KERNELS)
    if (cpu_supports_avx2()) return avx2::dot(a, b, count);
#endif
    float sum = 0.0f;
    std::size_t i = 0;
    for (; i + 8 <= count; i += 8) {
        sum += a[i] * b[i] + a[i + 1] * b[i + 1] + a[i + 2] * b[i + 2] + a[i + 3] * b[i + 3] +
               a[i + 4] * b[i + 4] + a[i + 5] * b[i + 5] + a[i + 6] * b[i + 6] + a[i + 7] * b[i + 7];
    }
    for (; i < count; ++i) sum += a[i] * b[i];
    return sum;
}

void rmsnorm(const float* x, const float* weight, float* y, int rows, int dim, float eps) {
    for (int r = 0; r < rows; ++r) {
        const float* xr = x + static_cast<std::size_t>(r) * dim;
        float* yr = y + static_cast<std::size_t>(r) * dim;
        double sum = 0.0;
        for (int i = 0; i < dim; ++i) sum += static_cast<double>(xr[i]) * xr[i];
        const float inv = 1.0f / std::sqrt(static_cast<float>(sum / dim) + eps);
        for (int i = 0; i < dim; ++i) yr[i] = xr[i] * inv * weight[i];
    }
}

void rmsnorm_backward(const float* dy, const float* x, const float* weight, float* dx,
                      int rows, int dim, float eps) {
    for (int r = 0; r < rows; ++r) {
        const float* xr = x + static_cast<std::size_t>(r) * dim;
        const float* dyr = dy + static_cast<std::size_t>(r) * dim;
        float* dxr = dx + static_cast<std::size_t>(r) * dim;
        double sum_sq = 0.0;
        double grad_dot = 0.0;
        for (int i = 0; i < dim; ++i) {
            sum_sq += static_cast<double>(xr[i]) * xr[i];
            grad_dot += static_cast<double>(dyr[i]) * weight[i] * xr[i];
        }
        const float inv = 1.0f / std::sqrt(static_cast<float>(sum_sq / dim) + eps);
        const float inv3 = inv * inv * inv;
        const float correction = static_cast<float>(grad_dot) * inv3 / dim;
        for (int i = 0; i < dim; ++i) {
            dxr[i] = dyr[i] * weight[i] * inv - xr[i] * correction;
        }
    }
}

void rmsnorm_backward_weight(const float* dy, const float* x, float* dweight,
                             int rows, int dim, float eps) {
    for (int r = 0; r < rows; ++r) {
        const float* xr = x + static_cast<std::size_t>(r) * dim;
        const float* dyr = dy + static_cast<std::size_t>(r) * dim;
        double sum_sq = 0.0;
        for (int i = 0; i < dim; ++i) sum_sq += static_cast<double>(xr[i]) * xr[i];
        const float inv = 1.0f / std::sqrt(static_cast<float>(sum_sq / dim) + eps);
        for (int i = 0; i < dim; ++i) dweight[i] += dyr[i] * xr[i] * inv;
    }
}

void softmax_inplace(float* row, int count) {
    if (count <= 0) return;
    float max_value = row[0];
    for (int i = 1; i < count; ++i) max_value = std::max(max_value, row[i]);
    double sum = 0.0;
    for (int i = 0; i < count; ++i) {
        row[i] = std::exp(row[i] - max_value);
        sum += row[i];
    }
    const float inv = static_cast<float>(1.0 / sum);
    for (int i = 0; i < count; ++i) row[i] *= inv;
}

float softmax_cross_entropy(const float* logits, int rows, int cols, const int* targets, float* dlogits) {
    if (rows <= 0 || cols <= 0) return 0.0f;
    double total_loss = 0.0;
    const float inv_rows = 1.0f / static_cast<float>(rows);
    for (int r = 0; r < rows; ++r) {
        const float* logit_row = logits + static_cast<std::size_t>(r) * cols;
        float* grad_row = dlogits + static_cast<std::size_t>(r) * cols;
        float max_value = logit_row[0];
        for (int i = 1; i < cols; ++i) max_value = std::max(max_value, logit_row[i]);
        double sum = 0.0;
        for (int i = 0; i < cols; ++i) {
            grad_row[i] = std::exp(logit_row[i] - max_value);
            sum += grad_row[i];
        }
        const int target = targets[r];
        if (target < 0 || target >= cols) {
            throw std::runtime_error("cross-entropy target out of range");
        }
        total_loss -= std::log(static_cast<double>(grad_row[target]) / sum);
        const float inv = static_cast<float>(1.0 / sum);
        for (int i = 0; i < cols; ++i) grad_row[i] *= inv;
        grad_row[target] -= 1.0f;
        for (int i = 0; i < cols; ++i) grad_row[i] *= inv_rows;
    }
    return static_cast<float>(total_loss / rows);
}

void gelu(const float* x, float* y, std::size_t count) {
    constexpr float kAlpha = 0.7978845608028654f; // sqrt(2/pi)
    constexpr float kBeta = 0.044715f;
    for (std::size_t i = 0; i < count; ++i) {
        const float v = x[i];
        const float inner = kAlpha * (v + kBeta * v * v * v);
        y[i] = 0.5f * v * (1.0f + std::tanh(inner));
    }
}

void gelu_backward(const float* x, const float* dy, float* dx, std::size_t count) {
    constexpr float kAlpha = 0.7978845608028654f;
    constexpr float kBeta = 0.044715f;
    for (std::size_t i = 0; i < count; ++i) {
        const float v = x[i];
        const float inner = kAlpha * (v + kBeta * v * v * v);
        const float t = std::tanh(inner);
        const float derivative = 0.5f * (1.0f + t) +
                                 0.5f * v * (1.0f - t * t) * kAlpha * (1.0f + 3.0f * kBeta * v * v);
        dx[i] += dy[i] * derivative;
    }
}

void rope_forward(float* x, int tokens, int heads, int head_dim, int position_start, float base) {
    const int half = head_dim / 2;
    for (int t = 0; t < tokens; ++t) {
        const float position = static_cast<float>(position_start + t);
        for (int h = 0; h < heads; ++h) {
            float* head = x + (static_cast<std::size_t>(t) * heads + h) * head_dim;
            for (int i = 0; i < half; ++i) {
                const float frequency = std::pow(base, -2.0f * static_cast<float>(i) / static_cast<float>(head_dim));
                const float angle = position * frequency;
                const float c = std::cos(angle);
                const float s = std::sin(angle);
                const float a = head[i];
                const float b = head[i + half];
                head[i] = a * c - b * s;
                head[i + half] = a * s + b * c;
            }
        }
    }
}

void rope_backward(float* dx, int tokens, int heads, int head_dim, int position_start, float base) {
    const int half = head_dim / 2;
    for (int t = 0; t < tokens; ++t) {
        const float position = static_cast<float>(position_start + t);
        for (int h = 0; h < heads; ++h) {
            float* head = dx + (static_cast<std::size_t>(t) * heads + h) * head_dim;
            for (int i = 0; i < half; ++i) {
                const float frequency = std::pow(base, -2.0f * static_cast<float>(i) / static_cast<float>(head_dim));
                const float angle = position * frequency;
                const float c = std::cos(angle);
                const float s = std::sin(angle);
                const float a = head[i];
                const float b = head[i + half];
                head[i] = a * c + b * s;
                head[i + half] = -a * s + b * c;
            }
        }
    }
}

} // namespace cls::ops
