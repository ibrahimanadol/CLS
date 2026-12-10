#pragma once

#include <cstdint>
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

    // Inference helpers. A weight matrix (rows x cols, row-major) is uploaded
    // once and reused by matmul_resident(), which avoids re-sending weights on
    // every token or layer.
    bool upload_matrix(const float* data, int rows, int cols, std::uint64_t& handle,
                       std::string& error);
    bool matmul_resident(std::uint64_t handle, const float* a, float* c, int m, int n, int k,
                         std::string& error);
    void release_matrix(std::uint64_t handle);
    void release_matrices();

    // Runs a small reference matmul and compares the output against a CPU
    // computation. Used by `cls doctor --gpu-test`.
    bool self_test(std::string& error);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace cls
