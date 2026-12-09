#include "cls/runtime.hpp"
#include "cls/util.hpp"

#include <cstdlib>
#include <cstring>
#include <thread>

#if defined(_WIN32)
#include <windows.h>
#endif

#if defined(_MSC_VER)
#include <intrin.h>
#elif defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
#include <cpuid.h>
#endif

namespace cls {
namespace {

void cpuid(std::uint32_t leaf, std::uint32_t subleaf, std::uint32_t& a, std::uint32_t& b,
           std::uint32_t& c, std::uint32_t& d) {
#if defined(_MSC_VER)
    int regs[4]{};
    __cpuidex(regs, static_cast<int>(leaf), static_cast<int>(subleaf));
    a = static_cast<std::uint32_t>(regs[0]);
    b = static_cast<std::uint32_t>(regs[1]);
    c = static_cast<std::uint32_t>(regs[2]);
    d = static_cast<std::uint32_t>(regs[3]);
#elif defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
    __cpuid_count(leaf, subleaf, a, b, c, d);
#else
    (void)leaf; (void)subleaf;
    a = b = c = d = 0;
#endif
}

std::string cpu_brand() {
#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86)
    std::uint32_t a = 0, b = 0, c = 0, d = 0;
    cpuid(0x80000000u, 0, a, b, c, d);
    if (a < 0x80000004u) return "unknown x86 CPU";
    char brand[49]{};
    const std::uint32_t leaves[] = {0x80000002u, 0x80000003u, 0x80000004u};
    for (int i = 0; i < 3; ++i) {
        cpuid(leaves[i], 0, a, b, c, d);
        std::memcpy(brand + i * 16, &a, 4);
        std::memcpy(brand + i * 16 + 4, &b, 4);
        std::memcpy(brand + i * 16 + 8, &c, 4);
        std::memcpy(brand + i * 16 + 12, &d, 4);
    }
    std::string result = trim(brand);
    return result.empty() ? "unknown x86 CPU" : result;
#else
    return "unknown CPU";
#endif
}

void detect_cpu(CpuInfo& cpu) {
    cpu.brand = cpu_brand();
    const unsigned threads = std::thread::hardware_concurrency();
    cpu.logical_cores = threads == 0 ? 1 : static_cast<int>(threads);
#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86)
    std::uint32_t a = 0, b = 0, c = 0, d = 0;
    cpuid(1, 0, a, b, c, d);
    cpu.sse2 = (d & (1u << 26)) != 0;
    cpu.avx = (c & (1u << 28)) != 0;
    cpu.fma = (c & (1u << 12)) != 0;
    const bool osxsave = (c & (1u << 27)) != 0;
    std::uint64_t xcr0 = 0;
#if defined(_MSC_VER)
    if (osxsave) xcr0 = _xgetbv(0);
#elif defined(__GNUC__)
    if (osxsave) {
        std::uint32_t eax = 0, edx = 0;
        __asm__ volatile("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0));
        xcr0 = (static_cast<std::uint64_t>(edx) << 32) | eax;
    }
#endif
    const bool ymm = (xcr0 & 0x6) == 0x6;
    const bool zmm = (xcr0 & 0xE6) == 0xE6;
    cpuid(7, 0, a, b, c, d);
    cpu.avx2 = cpu.avx && ymm && (b & (1u << 5)) != 0;
    cpu.avx512f = cpu.avx && zmm && (b & (1u << 16)) != 0;
#endif
}

std::string platform_name() {
#if defined(_WIN32)
    return "windows";
#elif defined(__APPLE__)
    return "macos";
#elif defined(__linux__)
    return "linux";
#else
    return "unknown";
#endif
}

std::string compiler_name() {
#if defined(_MSC_VER)
    return "msvc";
#elif defined(__clang__)
    return "clang";
#elif defined(__GNUC__)
    return "gcc";
#else
    return "unknown";
#endif
}

const CpuInfo& cached_cpu() {
    static const CpuInfo info = [] {
        CpuInfo cpu;
        detect_cpu(cpu);
        return cpu;
    }();
    return info;
}

bool env_flag(const char* name) {
    const char* value = std::getenv(name);
    if (!value || !*value) return false;
    const std::string text = to_lower(value);
    return text == "1" || text == "true" || text == "yes" || text == "on";
}

} // namespace

bool cpu_supports_avx2() { return cached_cpu().avx2; }
bool cpu_supports_avx512f() { return cached_cpu().avx512f; }

const char* backend_name(BackendKind backend) {
    switch (backend) {
    case BackendKind::Auto: return "auto";
    case BackendKind::Cpu: return "cpu";
    case BackendKind::Gpu: return "gpu";
    }
    return "auto";
}

bool parse_backend(std::string_view text, BackendKind& out) {
    if (text == "auto") { out = BackendKind::Auto; return true; }
    if (text == "cpu") { out = BackendKind::Cpu; return true; }
    if (text == "gpu" || text == "d3d12") { out = BackendKind::Gpu; return true; }
    return false;
}

Runtime& Runtime::get() {
    static Runtime runtime;
    return runtime;
}

Runtime::Runtime() = default;

void Runtime::probe() {
    if (probed_) return;
    capabilities_.platform = platform_name();
    capabilities_.compiler = compiler_name();
    detect_cpu(capabilities_.cpu);
    capabilities_.gpu = probe_gpu();
    probed_ = true;
    log_debug("Core:Probe", "platform={} compiler={} cpu='{}' threads={} avx2={} avx512f={} gpu='{}'",
              capabilities_.platform, capabilities_.compiler, capabilities_.cpu.brand,
              capabilities_.cpu.logical_cores, capabilities_.cpu.avx2, capabilities_.cpu.avx512f,
              capabilities_.gpu.available ? capabilities_.gpu.name : std::string("none"));
}

Log& Runtime::log() { return Log::get(); }
ServiceBus& Runtime::services() { return services_; }

const Capabilities& Runtime::capabilities() {
    probe();
    return capabilities_;
}

void Runtime::configure_logging(LogLevel level, bool json) {
    Log::get().set_min_level(level);
    Log::get().set_json(json);
}

void Runtime::configure_from_environment() {
    if (const char* level = std::getenv("CLS_LOG_LEVEL")) {
        LogLevel parsed = LogLevel::Info;
        if (parse_log_level(to_lower(level), parsed)) Log::get().set_min_level(parsed);
    } else if (env_flag("CLS_TRACE")) {
        Log::get().set_min_level(LogLevel::Trace);
    } else if (env_flag("CLS_DEBUG")) {
        Log::get().set_min_level(LogLevel::Debug);
    }
    if (env_flag("CLS_LOG_JSON")) Log::get().set_json(true);
}

BackendKind Runtime::resolve_backend(std::string_view requested) {
    BackendKind backend = BackendKind::Auto;
    if (!parse_backend(requested, backend)) {
        throw Error("unknown backend '" + std::string(requested) + "' (expected auto, cpu or gpu)");
    }
    probe();
    if (backend == BackendKind::Gpu && !capabilities_.gpu.available) {
        throw Error("GPU backend requested but no supported D3D12 adapter was found");
    }
    if (backend == BackendKind::Auto) {
        // The graph engine is CPU-first. GPU acceleration is opt-in until a
        // complete layer offload path is available.
        log_debug("Core:Backend", "backend=auto resolved=cpu (gpu_available={})",
                  capabilities_.gpu.available);
        return BackendKind::Cpu;
    }
    log_debug("Core:Backend", "backend={} resolved={} gpu={}", std::string(requested),
              backend_name(backend), capabilities_.gpu.name);
    return backend;
}

} // namespace cls
