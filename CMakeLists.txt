cmake_minimum_required(VERSION 3.20)
project(cls VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

option(CLS_BUILD_TESTS "Build CLS tests" ON)
option(CLS_BUILD_EXAMPLES "Build the C SDK sample application" ON)
option(CLS_ENABLE_AVX2 "Compile AVX2 kernels as a separate target (runtime-gated)" OFF)
option(CLS_ENABLE_AVX512 "Compile AVX-512 kernels as a separate target (runtime-gated)" OFF)

string(TOLOWER "${CMAKE_SYSTEM_PROCESSOR}" CLS_TARGET_ARCH)
if((CLS_ENABLE_AVX2 OR CLS_ENABLE_AVX512) AND NOT CLS_TARGET_ARCH MATCHES "^(x86_64|amd64|i[3-6]86)$")
  message(FATAL_ERROR "AVX kernels require an x86 target; configure a baseline build for ${CMAKE_SYSTEM_PROCESSOR}.")
endif()

if(MSVC)
  add_compile_options(/W4 /permissive- /utf-8)
else()
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

add_library(cls_core STATIC
  src/backend/backend.cpp
  src/backend/kernels_scalar.cpp
  src/core/model.cpp
  src/core/chat.cpp
  src/core/tokenizer.cpp
  src/core/config.cpp
  src/core/service.cpp
  src/core/ngram.cpp
  src/core/native_rnn.cpp
  src/core/scanner.cpp
  src/io/mmap.cpp
)
target_include_directories(cls_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
if(WIN32)
  target_compile_definitions(cls_core PUBLIC CLS_PLATFORM_WINDOWS=1 NOMINMAX WIN32_LEAN_AND_MEAN)
  target_sources(cls_core PRIVATE src/backend/d3d12_backend.cpp)
  target_link_libraries(cls_core PUBLIC d3d12 dxgi d3dcompiler)
endif()

add_executable(cls src/cli/main.cpp)
target_link_libraries(cls PRIVATE cls_core)
if(WIN32)
  target_link_libraries(cls PRIVATE psapi shell32)
endif()
if(EMSCRIPTEN)
  target_link_options(cls PRIVATE -sALLOW_MEMORY_GROWTH=1 -sFILESYSTEM=1)
endif()

# Stable C ABI for applications. Desktop consumers get libcls.so / libcls.dll;
# WebAssembly links the same API statically into the final .wasm module.
if(EMSCRIPTEN)
  add_library(cls_sdk STATIC src/api/c_api.cpp)
else()
  add_library(cls_sdk SHARED src/api/c_api.cpp)
  set_target_properties(cls_sdk PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON)
  if(WIN32)
    set_target_properties(cls_sdk PROPERTIES PREFIX "" OUTPUT_NAME "libcls")
  else()
    set_target_properties(cls_sdk PROPERTIES OUTPUT_NAME "cls")
  endif()
endif()
target_link_libraries(cls_sdk PRIVATE cls_core)
target_include_directories(cls_sdk PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_definitions(cls_sdk PRIVATE CLS_SDK_BUILD=1)

if(CLS_BUILD_EXAMPLES)
  add_executable(cls_c_example examples/c/stream_chat.c)
  target_link_libraries(cls_c_example PRIVATE cls_sdk)
endif()

if(CLS_ENABLE_AVX2)
  # ISA-specific object is selected only after runtime CPU/OS feature checks.
  add_library(cls_kernels_avx2 OBJECT src/backend/kernels_avx2.cpp)
  target_include_directories(cls_kernels_avx2 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  if(MSVC)
    target_compile_options(cls_kernels_avx2 PRIVATE /arch:AVX2)
  else()
    target_compile_options(cls_kernels_avx2 PRIVATE -mavx2 -mfma)
  endif()
  target_link_libraries(cls_core PUBLIC cls_kernels_avx2)
  target_compile_definitions(cls_core PUBLIC CLS_HAS_AVX2_KERNELS=1)
endif()

if(CLS_ENABLE_AVX512)
  add_library(cls_kernels_avx512 OBJECT src/backend/kernels_avx512.cpp)
  target_include_directories(cls_kernels_avx512 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  if(MSVC)
    target_compile_options(cls_kernels_avx512 PRIVATE /arch:AVX512)
  else()
    target_compile_options(cls_kernels_avx512 PRIVATE -mavx512f -mavx512bw -mavx512dq)
  endif()
  target_link_libraries(cls_core PUBLIC cls_kernels_avx512)
  target_compile_definitions(cls_core PUBLIC CLS_HAS_AVX512_KERNELS=1)
endif()

include(CTest)
if(CLS_BUILD_TESTS AND NOT EMSCRIPTEN)
  enable_testing()
  add_executable(cls_tests tests/test_main.cpp)
  target_link_libraries(cls_tests PRIVATE cls_core)
  add_test(NAME cls_tests COMMAND cls_tests)
  add_executable(cls_api_tests tests/test_api.cpp)
  target_link_libraries(cls_api_tests PRIVATE cls_sdk)
  add_test(NAME cls_api_tests COMMAND cls_api_tests)
endif()

install(TARGETS cls cls_core cls_sdk
  RUNTIME DESTINATION bin
  LIBRARY DESTINATION lib
  ARCHIVE DESTINATION lib
)
install(DIRECTORY include/cls DESTINATION include)
