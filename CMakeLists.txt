cmake_minimum_required(VERSION 3.20)
project(cls VERSION 1.0.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

find_package(Threads REQUIRED)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(CLS_BUILD_TESTS "Build CLS tests" ON)
option(CLS_BUILD_EXAMPLES "Build the C SDK sample application" ON)
option(CLS_ENABLE_AVX2 "Compile AVX2/FMA kernels as a separate runtime-gated object" ON)
option(CLS_ENABLE_AVX512 "Compile AVX-512 kernels as a separate runtime-gated object" OFF)
option(CLS_ENABLE_D3D12 "Compile the D3D12 GPU backend on Windows" ON)

if(MSVC)
  add_compile_options(/W4 /permissive- /utf-8)
else()
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

set(CLS_CORE_SOURCES
  src/runtime/log.cpp
  src/runtime/service.cpp
  src/runtime/util.cpp
  src/runtime/runtime.cpp
  src/runtime/router.cpp
  src/model/cls3.cpp
  src/tokenizer/bpe.cpp
  src/engine/ops.cpp
  src/engine/sampler.cpp
  src/engine/transformer.cpp
)

set(CLS_CPU_ARCH_MATCH FALSE)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64|i[3-6]86)$")
  set(CLS_CPU_ARCH_MATCH TRUE)
endif()

add_library(cls_core STATIC ${CLS_CORE_SOURCES})
target_include_directories(cls_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(cls_core PUBLIC Threads::Threads)
if(WIN32)
  target_compile_definitions(cls_core PUBLIC CLS_PLATFORM_WINDOWS=1 NOMINMAX WIN32_LEAN_AND_MEAN)
endif()

if(WIN32 AND CLS_ENABLE_D3D12)
  target_sources(cls_core PRIVATE src/backends/d3d12/gpu_backend.cpp)
  target_link_libraries(cls_core PUBLIC d3d12 dxgi d3dcompiler)
  target_compile_definitions(cls_core PUBLIC CLS_HAS_D3D12=1)
else()
  target_sources(cls_core PRIVATE src/backends/cpu/gpu_stub.cpp)
endif()

if(CLS_ENABLE_AVX2 AND CLS_CPU_ARCH_MATCH)
  add_library(cls_kernels_avx2 OBJECT src/backends/cpu/kernels_avx2.cpp)
  target_include_directories(cls_kernels_avx2 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  if(MSVC)
    target_compile_options(cls_kernels_avx2 PRIVATE /arch:AVX2)
  else()
    target_compile_options(cls_kernels_avx2 PRIVATE -mavx2 -mfma)
  endif()
  target_sources(cls_core PRIVATE $<TARGET_OBJECTS:cls_kernels_avx2>)
  target_compile_definitions(cls_core PUBLIC CLS_HAS_AVX2_KERNELS=1)
endif()

if(CLS_ENABLE_AVX512 AND CLS_CPU_ARCH_MATCH)
  add_library(cls_kernels_avx512 OBJECT src/backends/cpu/kernels_avx512.cpp)
  target_include_directories(cls_kernels_avx512 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  if(MSVC)
    target_compile_options(cls_kernels_avx512 PRIVATE /arch:AVX512)
  else()
    target_compile_options(cls_kernels_avx512 PRIVATE -mavx512f -mavx512bw -mavx512dq -mfma)
  endif()
  target_sources(cls_core PRIVATE $<TARGET_OBJECTS:cls_kernels_avx512>)
  target_compile_definitions(cls_core PUBLIC CLS_HAS_AVX512_KERNELS=1)
endif()

add_executable(cls src/cli/main.cpp)
target_link_libraries(cls PRIVATE cls_core)
if(WIN32)
  target_link_libraries(cls PRIVATE psapi shell32)
endif()

add_library(cls_sdk SHARED src/api/c_api.cpp)
target_link_libraries(cls_sdk PRIVATE cls_core)
target_include_directories(cls_sdk PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_definitions(cls_sdk PRIVATE CLS_SDK_BUILD=1)
set_target_properties(cls_sdk PROPERTIES OUTPUT_NAME "cls")
if(WIN32)
  set_target_properties(cls_sdk PROPERTIES PREFIX "" WINDOWS_EXPORT_ALL_SYMBOLS ON)
endif()

add_library(cls_static STATIC src/api/c_api.cpp)
target_link_libraries(cls_static PUBLIC cls_core)
target_include_directories(cls_static PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_definitions(cls_static PUBLIC CLS_STATIC=1)
set_target_properties(cls_static PROPERTIES OUTPUT_NAME "cls")

if(CLS_BUILD_EXAMPLES)
  add_executable(cls_c_example examples/c/sdk_example.c)
  target_link_libraries(cls_c_example PRIVATE cls_sdk)
endif()

include(CTest)
if(CLS_BUILD_TESTS)
  enable_testing()
  add_executable(cls_tests tests/test_main.cpp)
  target_link_libraries(cls_tests PRIVATE cls_core)
  add_test(NAME cls_tests COMMAND cls_tests)

  add_executable(cls_api_tests tests/test_api.cpp)
  target_link_libraries(cls_api_tests PRIVATE cls_sdk cls_core)
  add_test(NAME cls_api_tests COMMAND cls_api_tests)
endif()

install(TARGETS cls cls_core cls_sdk cls_static
  RUNTIME DESTINATION bin
  LIBRARY DESTINATION lib
  ARCHIVE DESTINATION lib
)
install(DIRECTORY include/cls DESTINATION include)
