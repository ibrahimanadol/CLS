#pragma once

#include <memory>
#include <string>
#include <string_view>

namespace cls {

// Persistent D3D12 compute backend. Device, queue, allocator, command list,
// fence, root signature, pipeline state and scratch buffers are created once
// and reused for every operation. Operations are synchronous: the caller gets
// a stable result before control returns.
class GpuBackend {
public:
    GpuBackend();
    ~GpuBackend();
    GpuBackend(const GpuBackend&) = delete;
    GpuBackend& operator=(const GpuBackend&) = delete;

    bool initialize(std::string& error);
    bool initialized() const;
    const std::string& adapter_name() const;
    std::string backend_name() const;

    // C[m, n] = A[m, k] * B[n, k]^T, matching the CPU matmul layout.
    bool matmul(const float* a, const float* b, float* c, int m, int n, int k, std::string& error);

    // Runs a small reference matmul and compares the output against a CPU
    // computation. Used by `cls doctor --gpu-test`.
    bool self_test(std::string& error);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace cls
