#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cls {

enum class ComputeBackendKind {
    CpuBaseline,
    CpuAvx2,
    CpuAvx512,
    Direct3D12,
};

struct CpuFeatures {
    bool sse2 = false;
    bool avx = false;
    bool avx2 = false;
    bool avx512f = false;
    bool avx512bw = false;
    bool avx512dq = false;
};

struct BackendSelection {
    ComputeBackendKind requested = ComputeBackendKind::CpuBaseline;
    ComputeBackendKind selected = ComputeBackendKind::CpuBaseline;
    std::string reason;
};

CpuFeatures detect_cpu_features();

const char* backend_name(ComputeBackendKind kind);
ComputeBackendKind parse_backend(std::string_view name, bool* ok = nullptr);

// Selects an available backend. D3D12 is probed on Windows; unavailable devices
// fall back to the best CPU implementation with an explicit reason.
BackendSelection select_backend(std::string_view requested);

struct DispatchEstimate {
    std::uint64_t bytes = 0;
    std::uint64_t ops = 0;
    bool data_on_cpu = true;
    bool data_on_gpu = false;
};

// Conservative policy: prefer CPU unless a real GPU backend exists and the
// estimated transfer+launch cost is justified. (GPU not implemented yet.)
ComputeBackendKind decide_device(const DispatchEstimate& est, const BackendSelection& selection);
float dot_f32_runtime(const float* a, const float* b, std::size_t count);

} // namespace cls
