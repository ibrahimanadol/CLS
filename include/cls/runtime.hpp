#pragma once

#include "cls/log.hpp"
#include "cls/service.hpp"

#include <cstdint>
#include <string>
#include <string_view>

namespace cls {

struct CpuInfo {
    std::string brand;
    int logical_cores = 1;
    bool sse2 = false;
    bool avx = false;
    bool avx2 = false;
    bool fma = false;
    bool avx512f = false;
};

struct GpuInfo {
    bool available = false;
    std::string name;
    std::string backend;
    std::uint64_t vram_bytes = 0;
    int vendor_id = 0;
};

struct Capabilities {
    std::string platform;
    std::string compiler;
    CpuInfo cpu;
    GpuInfo gpu;
};

enum class BackendKind {
    Auto,
    Cpu,
    Gpu,
};

const char* backend_name(BackendKind backend);
bool parse_backend(std::string_view text, BackendKind& out);

// Process-wide runtime state: logger, service bus, capability probe and
// backend selection. Thread-safe for the operations exposed here.
class Runtime {
public:
    static Runtime& get();

    void configure_logging(LogLevel level, bool json);
    void configure_from_environment();

    Log& log();
    ServiceBus& services();
    const Capabilities& capabilities();
    BackendKind resolve_backend(std::string_view requested);

private:
    Runtime();
    void probe();

    Capabilities capabilities_;
    ServiceBus services_;
    bool probed_ = false;
};

// Standalone CPU feature probes. These avoid constructing the full capability
// report (which may touch the GPU) from hot math dispatch paths.
bool cpu_supports_avx2();
bool cpu_supports_avx512f();

// Implemented by the platform GPU backend.
GpuInfo probe_gpu();

} // namespace cls
