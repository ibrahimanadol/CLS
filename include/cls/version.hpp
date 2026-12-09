#pragma once

#include <cstdint>

// Keep the product version in one place. The ABI version only changes when the
// binary interface of libcls is broken.
#define CLS_VERSION_MAJOR 1
#define CLS_VERSION_MINOR 0
#define CLS_VERSION_PATCH 0
#define CLS_VERSION_STRING "1.0.0"
#define CLS_ABI_VERSION 1u

namespace cls {
inline constexpr const char* kVersion = CLS_VERSION_STRING;
inline constexpr std::uint32_t kAbiVersion = CLS_ABI_VERSION;
} // namespace cls
