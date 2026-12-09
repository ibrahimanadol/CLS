#include "cls/backend.hpp"
#include "cls/kernels.hpp"
#ifdef CLS_PLATFORM_WINDOWS
#include "cls/d3d12_backend.hpp"
#endif

#include <algorithm>
#include <cctype>

#if defined(_MSC_VER)
#include <intrin.h>
#endif

namespace cls {

namespace {
std::string lower(std::string_view s) {
    std::string out(s);
    std::transform(out.begin(), out.end(), out.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return out;
}

#if defined(_MSC_VER)
void cpuid(int regs[4], int leaf, int subleaf = 0) { __cpuidex(regs, leaf, subleaf); }
#elif defined(__GNUC__) || defined(__clang__)
#include <cpuid.h>
void cpuid(int regs[4], int leaf, int subleaf = 0) {
    unsigned int a, b, c, d;
    __cpuid_count(static_cast<unsigned int>(leaf), static_cast<unsigned int>(subleaf), a, b, c, d);
    regs[0] = static_cast<int>(a); regs[1] = static_cast<int>(b); regs[2] = static_cast<int>(c); regs[3] = static_cast<int>(d);
}
#else
void cpuid(int regs[4], int, int) { regs[0] = regs[1] = regs[2] = regs[3] = 0; }
#endif

bool os_avx_enabled() {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    // xgetbv: check XCR0 for XMM (bit 1) and YMM (bit 2)
    unsigned long long xcr0 = _xgetbv(0);
    return (xcr0 & 0x6) == 0x6;
#elif defined(__GNUC__) || defined(__clang__)
#if defined(__x86_64__) || defined(__i386__)
    unsigned int eax = 0, edx = 0;
    __asm__ volatile(".byte 0x0f, 0x01, 0xd0" : "=a"(eax), "=d"(edx) : "c"(0));
    const std::uint64_t xcr0 = (static_cast<std::uint64_t>(edx) << 32) | eax;
    return (xcr0 & 0x6) == 0x6;
#else
    return false;
#endif
#else
    return false;
#endif
}

bool os_avx512_enabled() {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    unsigned long long xcr0 = _xgetbv(0);
    // Need XMM,YMM and opmask/ZMM/HiZMM bits: 1,2,5,6,7
    return (xcr0 & 0xE6) == 0xE6;
#elif (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
    unsigned int eax = 0, edx = 0;
    __asm__ volatile(".byte 0x0f, 0x01, 0xd0" : "=a"(eax), "=d"(edx) : "c"(0));
    const std::uint64_t xcr0 = (static_cast<std::uint64_t>(edx) << 32) | eax;
    return (xcr0 & 0xE6) == 0xE6;
#else
    return false;
#endif
}

} // namespace

CpuFeatures detect_cpu_features() {
    CpuFeatures f;
    int regs[4] = {0, 0, 0, 0};
    cpuid(regs, 0);
    int max_leaf = regs[0];
    if (max_leaf < 1) return f;

    cpuid(regs, 1);
    bool sse2 = (regs[3] & (1 << 26)) != 0;
    bool avx = (regs[2] & (1 << 28)) != 0;
    bool osxsave = (regs[2] & (1 << 27)) != 0;
    f.sse2 = sse2;
    bool avx_os = avx && osxsave && os_avx_enabled();

    if (max_leaf >= 7) {
        cpuid(regs, 7, 0);
        bool avx2 = (regs[1] & (1 << 5)) != 0;
        bool avx512f = (regs[1] & (1 << 16)) != 0;
        bool avx512dq = (regs[1] & (1 << 17)) != 0;
        bool avx512bw = (regs[1] & (1 << 30)) != 0;
        f.avx = avx_os;
        f.avx2 = avx_os && avx2;
        bool avx512_os = avx_os && os_avx512_enabled();
        f.avx512f = avx512_os && avx512f;
        f.avx512dq = avx512_os && avx512dq;
        f.avx512bw = avx512_os && avx512bw;
    } else {
        f.avx = avx_os;
    }
    return f;
}

const char* backend_name(ComputeBackendKind kind) {
    switch (kind) {
        case ComputeBackendKind::CpuBaseline: return "cpu-baseline";
        case ComputeBackendKind::CpuAvx2: return "cpu-avx2";
        case ComputeBackendKind::CpuAvx512: return "cpu-avx512";
        case ComputeBackendKind::Direct3D12: return "d3d12";
    }
    return "unknown";
}

ComputeBackendKind parse_backend(std::string_view name, bool* ok) {
    if (ok) *ok = true;
    const std::string n = lower(name);
    if (n == "auto" || n == "cpu" || n == "cpu-baseline" || n == "baseline") return ComputeBackendKind::CpuBaseline;
    if (n == "avx2" || n == "cpu-avx2") return ComputeBackendKind::CpuAvx2;
    if (n == "avx512" || n == "cpu-avx512") return ComputeBackendKind::CpuAvx512;
    if (n == "gpu" || n == "d3d12" || n == "direct3d12") return ComputeBackendKind::Direct3D12;
    if (ok) *ok = false;
    return ComputeBackendKind::CpuBaseline;
}

BackendSelection select_backend(std::string_view requested_name) {
    BackendSelection sel;
    bool ok = false;
    sel.requested = parse_backend(requested_name, &ok);
    if (!ok) {
        sel.selected = ComputeBackendKind::CpuBaseline;
        sel.reason = "Bilinmeyen backend isteği; güvenli CPU baseline seçildi.";
        return sel;
    }

    const CpuFeatures f = detect_cpu_features();
    const bool has_avx2 =
#if defined(CLS_HAS_AVX2_KERNELS)
        true;
#else
        false;
#endif
    const bool has_avx512 =
#if defined(CLS_HAS_AVX512_KERNELS)
        true;
#else
        false;
#endif

    auto best_cpu = [&]() -> ComputeBackendKind {
        if (f.avx512f && f.avx512bw && f.avx512dq && has_avx512) return ComputeBackendKind::CpuAvx512;
        if (f.avx2 && has_avx2) return ComputeBackendKind::CpuAvx2;
        return ComputeBackendKind::CpuBaseline;
    };

    if (sel.requested == ComputeBackendKind::Direct3D12) {
#ifdef CLS_PLATFORM_WINDOWS
        D3D12DeviceInfo gpu;
        std::string gpu_error;
        if (d3d12_get_device_info(&gpu, &gpu_error)) {
            sel.selected = ComputeBackendKind::Direct3D12;
            sel.reason = "D3D12 compute hazir: " + gpu.adapter + "; VRAM musait=" + std::to_string(gpu.available_bytes / (1024 * 1024)) + " MiB.";
            return sel;
        }
#endif
        sel.selected = best_cpu();
        sel.reason = "D3D12 backend bu sürümde uygulanmadı; CPU fallback seçildi.";
        #ifdef CLS_PLATFORM_WINDOWS
        sel.reason = "D3D12 unavailable; CPU fallback: " + gpu_error;
        #else
        sel.reason = "D3D12 is not available in this platform build; CPU fallback.";
        #endif
        return sel;
    }

    if (requested_name == "auto" || requested_name == "cpu") {
        sel.selected = best_cpu();
        sel.reason = "Runtime CPU özellik algılamasına göre seçildi.";
        return sel;
    }

    if (sel.requested == ComputeBackendKind::CpuAvx512) {
        if (f.avx512f && f.avx512bw && f.avx512dq && has_avx512) {
            sel.selected = sel.requested;
            sel.reason = "AVX-512 desteklendi.";
        } else {
            sel.selected = best_cpu();
            sel.reason = "AVX-512 istenmişti ama CPU/OS/derleme desteği yok; güvenli fallback.";
        }
        return sel;
    }

    if (sel.requested == ComputeBackendKind::CpuAvx2) {
        if (f.avx2 && has_avx2) {
            sel.selected = sel.requested;
            sel.reason = "AVX2 desteklendi.";
        } else {
            sel.selected = ComputeBackendKind::CpuBaseline;
            sel.reason = "AVX2 istenmişti ama CPU/OS/derleme desteği yok; baseline fallback.";
        }
        return sel;
    }

    sel.selected = ComputeBackendKind::CpuBaseline;
    sel.reason = "Güvenli CPU baseline.";
    return sel;
}

ComputeBackendKind decide_device(const DispatchEstimate& est, const BackendSelection& selection) {
    if (selection.selected == ComputeBackendKind::Direct3D12) {
        constexpr double cpu_ops_per_second = 4.0e9;
        constexpr double gpu_ops_per_second = 1.0e11;
        constexpr double gpu_launch_us = 250.0;
        constexpr double transfer_bytes_per_second = 12.0e9;
        const double cpu_us = static_cast<double>(est.ops) * 1.0e6 / cpu_ops_per_second;
        const double moved = est.data_on_gpu ? 0.0 : static_cast<double>(est.bytes) * 2.0;
        const double gpu_us = gpu_launch_us + moved * 1.0e6 / transfer_bytes_per_second +
                              static_cast<double>(est.ops) * 1.0e6 / gpu_ops_per_second;
        if (gpu_us < cpu_us) return ComputeBackendKind::Direct3D12;
        return select_backend("auto").selected;
    }
    // Tiny jobs stay on baseline to avoid dispatch overhead. Vector kernels are
    // reserved for enough work to amortize setup and call overhead.
    if (est.ops < 16384 && (selection.selected == ComputeBackendKind::CpuAvx2 ||
                            selection.selected == ComputeBackendKind::CpuAvx512))
        return ComputeBackendKind::CpuBaseline;
    return selection.selected;
}

float dot_f32_runtime(const float* a, const float* b, std::size_t count) {
    if ((!a || !b) && count != 0) return 0.0f;
    if (count < 16) return dot_f32_scalar(a, b, count);
    static const ComputeBackendKind selected = select_backend("auto").selected;
    if (selected == ComputeBackendKind::CpuAvx512) {
#if defined(CLS_HAS_AVX512_KERNELS)
        return dot_f32_avx512(a, b, count);
#endif
    }
    if (selected == ComputeBackendKind::CpuAvx2) {
#if defined(CLS_HAS_AVX2_KERNELS)
        return dot_f32_avx2(a, b, count);
#endif
    }
    return dot_f32_scalar(a, b, count);
}

} // namespace cls
