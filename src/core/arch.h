#pragma once

// abpfor::arch — compile-time target architecture & per-TU ISA detection.
//
// Runtime CPU feature dispatch lives in src/dispatch.cpp: every supported ISA
// backend for the target architecture is compiled into libabpfor regardless of
// the build host, and the fastest backend supported by the running CPU is
// selected automatically at startup:
//   - x86-64:  avx2 -> sse42 -> scalar
//   - AArch64: neon (plus scalar compiled for cross-ISA verification)
//   - Other:   scalar
//
// Per-TU ISA macros (always defined to 1 or 0 so `#if` never trips -Wundef):
//   ABPFOR_TARGET_X86_64  — compiling for x86-64
//   ABPFOR_TARGET_ARM64   — compiling for AArch64
//   ABPFOR_ARCH_X86       — current TU has AVX2 enabled (__AVX2__)
//   ABPFOR_ARCH_SSE42     — current TU has SSE4.2 + SSSE3 enabled (__SSE4_2__ && __SSSE3__)
//   ABPFOR_ARCH_ARM64     — current TU targets AArch64 NEON

#if defined(__x86_64__) || defined(_M_X64)
#define ABPFOR_TARGET_X86_64 1
#else
#define ABPFOR_TARGET_X86_64 0
#endif

#if defined(__aarch64__) || defined(_M_ARM64)
#define ABPFOR_TARGET_ARM64 1
#else
#define ABPFOR_TARGET_ARM64 0
#endif

// Compiled-in multi-ISA backend toggles.
// Set explicitly by CMake (ABPFOR_ENABLE_X86_64_ISA / ABPFOR_ENABLE_ARM64_ISA)
// to match the compiled ISA TUs; defaults to the target architecture (little-endian
// only for NEON) when headers are included outside CMake.
#ifndef ABPFOR_ENABLE_X86_64_ISA
#define ABPFOR_ENABLE_X86_64_ISA ABPFOR_TARGET_X86_64
#endif

#ifndef ABPFOR_ENABLE_ARM64_ISA
#if ABPFOR_TARGET_ARM64 && !defined(__AARCH64EB__) &&                                                                  \
    (!defined(__BYTE_ORDER__) || !defined(__ORDER_BIG_ENDIAN__) || __BYTE_ORDER__ != __ORDER_BIG_ENDIAN__)
#define ABPFOR_ENABLE_ARM64_ISA 1
#else
#define ABPFOR_ENABLE_ARM64_ISA 0
#endif
#endif

#if (defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)) && defined(__AVX2__)
#define ABPFOR_ARCH_X86 1
#else
#define ABPFOR_ARCH_X86 0
#endif

#if (defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)) && defined(__SSE4_2__) && defined(__SSSE3__)
#define ABPFOR_ARCH_SSE42 1
#else
#define ABPFOR_ARCH_SSE42 0
#endif

#if defined(__aarch64__) || defined(_M_ARM64)
#define ABPFOR_ARCH_ARM64 1
#else
#define ABPFOR_ARCH_ARM64 0
#endif
