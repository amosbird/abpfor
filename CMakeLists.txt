cmake_minimum_required(VERSION 3.16)

find_program(CLANGXX clang++)
if(CLANGXX AND NOT CMAKE_CXX_COMPILER)
  set(CMAKE_CXX_COMPILER ${CLANGXX} CACHE STRING "C++ compiler" FORCE)
endif()

project(abpfor LANGUAGES CXX)

# Clang only. The codec relies on clang's codegen for its SIMD paths, and GCC's
# -O3 loop vectoriser miscompiles the interleaved unpack at several bit widths
# (see README.md). Fail loudly rather than silently building a broken library.
if(NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  message(FATAL_ERROR
    "abpfor requires clang (got ${CMAKE_CXX_COMPILER_ID}). "
    "GCC -O3 miscompiles the interleaved unpack path; see README.md.")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

# ---------------------------------------------------------------------------
# Target architecture (NEVER inspect the build host CPU!)
# All ISA backends supported by the target architecture are compiled into
# libabpfor, and the fastest supported backend is selected once at runtime.
# ---------------------------------------------------------------------------
string(TOLOWER "${CMAKE_SYSTEM_PROCESSOR}" ABPFOR_PROC_LOWER)
set(ABPFOR_IS_X86_64 OFF)
set(ABPFOR_IS_ARM64 OFF)
if(ABPFOR_PROC_LOWER MATCHES "^(x86_64|amd64)$")
  set(ABPFOR_IS_X86_64 ON)
elseif(ABPFOR_PROC_LOWER MATCHES "^(aarch64|arm64|arm64e)$")
  if(NOT CMAKE_CXX_BYTE_ORDER STREQUAL "BIG_ENDIAN")
    set(ABPFOR_IS_ARM64 ON)
  endif()
endif()

# ---------------------------------------------------------------------------
# Compile flags (respect CMAKE_BUILD_TYPE and sanitizer flags)
# ---------------------------------------------------------------------------
set(ABPFOR_COMMON_FLAGS
  -fstrict-aliasing
  -ffunction-sections
  -fdata-sections
  -ffp-contract=off
)

set(ABPFOR_OPT_FLAGS
  $<$<OR:$<CONFIG:Release>,$<CONFIG:RelWithDebInfo>>:-O3>
  $<$<OR:$<CONFIG:Release>,$<CONFIG:RelWithDebInfo>>:-DNDEBUG>
  $<$<OR:$<CONFIG:Release>,$<CONFIG:RelWithDebInfo>>:-falign-functions=64>
  $<$<OR:$<CONFIG:Release>,$<CONFIG:RelWithDebInfo>>:-ftree-vectorize>
  $<$<OR:$<CONFIG:Release>,$<CONFIG:RelWithDebInfo>>:-fvectorize>
  $<$<OR:$<CONFIG:Release>,$<CONFIG:RelWithDebInfo>>:-funroll-loops>
)

include(CheckCXXCompilerFlag)
if(ABPFOR_IS_X86_64)
  check_cxx_compiler_flag("-mbranches-within-32B-boundaries" HAS_BRANCH_BOUNDS)
  if(HAS_BRANCH_BOUNDS)
    list(APPEND ABPFOR_OPT_FLAGS $<$<OR:$<CONFIG:Release>,$<CONFIG:RelWithDebInfo>>:-mbranches-within-32B-boundaries>)
  endif()
endif()

# Warning set: follows ClickHouse's policy (-Weverything -Wpedantic minus noise).
set(ABPFOR_WARNINGS
  -Weverything -Wpedantic
  -Wno-c++98-compat
  -Wno-c++98-compat-pedantic
  -Wno-pre-c++14-compat
  -Wno-pre-c++17-compat
  -Wno-c++20-compat
  -Wno-unsafe-buffer-usage
  -Wno-unused-template
  -Wno-padded
  -Wno-global-constructors
  -Wno-used-but-marked-unused
  -Wno-sign-conversion
  -Wno-unknown-warning-option
  -Wno-lifetime-safety-intra-tu-suggestions
  -Wno-lifetime-safety-cross-tu-suggestions
  -Wno-lifetime-safety-permissive
)
option(ABPFOR_WERROR "Treat warnings as errors" OFF)
if(ABPFOR_WERROR)
  list(APPEND ABPFOR_WARNINGS -Werror)
endif()

# ---------------------------------------------------------------------------
# Library (split into small TUs + multi-ISA dynamic dispatch)
# ---------------------------------------------------------------------------
set(ABPFOR_SOURCES
  # Scalar bitpacking (split by direction and bit-width range)
  src/pack32_enc.cpp
  src/pack32_dec.cpp
  src/pack_delta32.cpp
  src/pack64_dispatch.cpp
  src/pack64_enc_1_16.cpp
  src/pack64_enc_17_32.cpp
  src/pack64_enc_33_48.cpp
  src/pack64_enc_49_64.cpp
  src/pack64_dec_1_32.cpp
  src/pack64_dec_33_48.cpp
  src/pack64_dec_49_64.cpp
  src/pack_delta64_1_32.cpp
  src/pack_delta64_33_64.cpp
  # Runtime dispatch + thin public API
  src/dispatch.cpp
  src/api_b128.cpp
  src/api_b256.cpp
  # Portable scalar interleaved backend (always compiled)
  src/isa/scalar_codec.cpp
)

if(ABPFOR_IS_X86_64)
  set(ABPFOR_SSE42_SOURCES
    src/isa/x86_sse42_i4_pack.cpp
    src/isa/x86_sse42_i4_fused_nopatch.cpp
    src/isa/x86_sse42_i4_fused_patch.cpp
    src/isa/x86_sse42_codec.cpp
  )
  set(ABPFOR_AVX2_SOURCES
    src/isa/x86_avx2_i4_pack.cpp
    src/isa/x86_avx2_i4_fused_nopatch.cpp
    src/isa/x86_avx2_i4_fused_patch.cpp
    src/isa/x86_avx2_i8_pack.cpp
    src/isa/x86_avx2_i8_fused_nopatch.cpp
    src/isa/x86_avx2_i8_fused_patch.cpp
    src/isa/x86_avx2_pack32_enc.cpp
    src/isa/x86_avx2_pack32_dec.cpp
    src/isa/x86_avx2_pack_delta32.cpp
    src/isa/x86_avx2_pack_delta64_1_32.cpp
    src/isa/x86_avx2_pack_delta64_33_64.cpp
    src/isa/x86_avx2_codec.cpp
  )
  set_source_files_properties(${ABPFOR_SSE42_SOURCES} PROPERTIES COMPILE_OPTIONS "-msse4.2;-mpopcnt")
  set_source_files_properties(${ABPFOR_AVX2_SOURCES} PROPERTIES COMPILE_OPTIONS "-mavx2;-mlzcnt;-mpopcnt")
  list(APPEND ABPFOR_SOURCES ${ABPFOR_SSE42_SOURCES} ${ABPFOR_AVX2_SOURCES})
elseif(ABPFOR_IS_ARM64)
  list(APPEND ABPFOR_SOURCES
    src/isa/arm_neon_i4_pack.cpp
    src/isa/arm_neon_i4_fused_nopatch.cpp
    src/isa/arm_neon_i4_fused_patch.cpp
    src/isa/arm_neon_i8_pack.cpp
    src/isa/arm_neon_i8_fused_nopatch.cpp
    src/isa/arm_neon_i8_fused_patch.cpp
    src/isa/arm_neon_codec.cpp
  )
endif()

add_library(abpfor STATIC ${ABPFOR_SOURCES})
target_include_directories(abpfor PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_compile_definitions(abpfor PUBLIC
  ABPFOR_ENABLE_X86_64_ISA=$<BOOL:${ABPFOR_IS_X86_64}>
  ABPFOR_ENABLE_ARM64_ISA=$<BOOL:${ABPFOR_IS_ARM64}>
)
target_compile_options(abpfor PRIVATE ${ABPFOR_COMMON_FLAGS} ${ABPFOR_OPT_FLAGS} ${ABPFOR_WARNINGS})

# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
option(ABPFOR_BUILD_TESTS "Build abpfor test suite" ON)
if(ABPFOR_BUILD_TESTS)
  enable_testing()

  function(abpfor_add_test name)
    add_executable(${name} tests/${name}.cpp)
    target_link_libraries(${name} PRIVATE abpfor)
    target_compile_options(${name} PRIVATE ${ABPFOR_COMMON_FLAGS} ${ABPFOR_OPT_FLAGS} ${ABPFOR_WARNINGS} ${ARGN})
    add_test(NAME ${name} COMMAND ${name})
  endfunction()

  abpfor_add_test(test_bits)
  abpfor_add_test(test_pack)
  abpfor_add_test(test_cost)
  abpfor_add_test(test_roundtrip)
  abpfor_add_test(test_api)
  abpfor_add_test(test_comprehensive)
  abpfor_add_test(test_cross_platform)
  abpfor_add_test(test_scalar_fallback)
  abpfor_add_test(test_interleaved64)
  abpfor_add_test(test_delta0)
  abpfor_add_test(test_dispatch)
  abpfor_add_test(test_bugs_regression)
  abpfor_add_test(test_production_integrity)
  find_package(Threads REQUIRED)
  target_link_libraries(test_production_integrity PRIVATE Threads::Threads)

  function(abpfor_add_isa_test name req_macro)
    add_executable(${name} tests/isa_test_main.cpp tests/${name}.cpp)
    target_link_libraries(${name} PRIVATE abpfor)
    target_compile_definitions(${name} PRIVATE ${req_macro}=1)
    target_compile_options(${name} PRIVATE ${ABPFOR_COMMON_FLAGS} ${ABPFOR_OPT_FLAGS} ${ABPFOR_WARNINGS})
    set_source_files_properties(tests/${name}.cpp PROPERTIES
      COMPILE_DEFINITIONS "main=abpfor_run_isa_test"
      COMPILE_OPTIONS "${ARGN};-Wno-missing-prototypes"
    )
    add_test(NAME ${name} COMMAND ${name})
  endfunction()

  if(ABPFOR_IS_X86_64)
    abpfor_add_isa_test(test_sse_pack ABPFOR_TEST_REQUIRE_SSE42 -msse4.2 -mpopcnt)
    abpfor_add_isa_test(test_sse_fused ABPFOR_TEST_REQUIRE_SSE42 -msse4.2 -mpopcnt)
    abpfor_add_isa_test(test_avx2_pack ABPFOR_TEST_REQUIRE_AVX2 -mavx2 -mlzcnt -mpopcnt)
    abpfor_add_isa_test(test_avx2_fused ABPFOR_TEST_REQUIRE_AVX2 -mavx2 -mlzcnt -mpopcnt)
    abpfor_add_isa_test(test_narrowing ABPFOR_TEST_REQUIRE_AVX2 -mavx2 -mlzcnt -mpopcnt)
  elseif(ABPFOR_IS_ARM64)
    abpfor_add_test(test_neon_pack)
    abpfor_add_test(test_neon_fused)
  endif()
endif()
