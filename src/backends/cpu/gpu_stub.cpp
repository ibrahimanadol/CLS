#include "cls/runtime.hpp"

namespace cls {

GpuInfo probe_gpu() {
    GpuInfo info;
    info.backend = "none";
    return info;
}

} // namespace cls
