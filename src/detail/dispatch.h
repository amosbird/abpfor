#pragma once

// Runtime ISA dispatch vtable for abpfor.
//
// All ISA backends supported by the target architecture are compiled into
// libabpfor regardless of the build host CPU. At startup (or first call if
// invoked from a static constructor before dispatch.cpp initializes),
// CPU features are probed once and g_active_vtable is atomically published.

#include "../core/arch.h"

#include <cstddef>
#include <cstdint>

namespace abpfor::detail
{

struct BackendVTable
{
    const char* name;

    // --- b128 single block ---
    size_t (*b128_encode_block_u32)(const uint32_t*, uint8_t*);
    size_t (*b128_encode_block_delta0_u32)(const uint32_t*, uint8_t*, uint32_t);
    size_t (*b128_encode_block_delta1_u32)(const uint32_t*, uint8_t*, uint32_t);
    size_t (*b128_decode_block_u32)(const uint8_t*, uint32_t*);
    size_t (*b128_decode_block_delta0_u32)(const uint8_t*, uint32_t*, uint32_t);
    size_t (*b128_decode_block_delta1_u32)(const uint8_t*, uint32_t*, uint32_t);

    size_t (*b128_encode_block_u64)(const uint64_t*, uint8_t*);
    size_t (*b128_encode_block_delta0_u64)(const uint64_t*, uint8_t*, uint64_t);
    size_t (*b128_encode_block_delta1_u64)(const uint64_t*, uint8_t*, uint64_t);
    size_t (*b128_decode_block_u64)(const uint8_t*, uint64_t*);
    size_t (*b128_decode_block_delta0_u64)(const uint8_t*, uint64_t*, uint64_t);
    size_t (*b128_decode_block_delta1_u64)(const uint8_t*, uint64_t*, uint64_t);

    // --- b128 stream ---
    size_t (*b128_encode_u32)(const uint32_t*, unsigned, uint8_t*);
    size_t (*b128_encode_delta0_u32)(const uint32_t*, unsigned, uint8_t*, uint32_t);
    size_t (*b128_encode_delta1_u32)(const uint32_t*, unsigned, uint8_t*, uint32_t);
    size_t (*b128_decode_u32)(const uint8_t*, unsigned, uint32_t*);
    size_t (*b128_decode_delta0_u32)(const uint8_t*, unsigned, uint32_t*, uint32_t);
    size_t (*b128_decode_delta1_u32)(const uint8_t*, unsigned, uint32_t*, uint32_t);

    size_t (*b128_encode_u64)(const uint64_t*, unsigned, uint8_t*);
    size_t (*b128_encode_delta0_u64)(const uint64_t*, unsigned, uint8_t*, uint64_t);
    size_t (*b128_encode_delta1_u64)(const uint64_t*, unsigned, uint8_t*, uint64_t);
    size_t (*b128_decode_u64)(const uint8_t*, unsigned, uint64_t*);
    size_t (*b128_decode_delta0_u64)(const uint8_t*, unsigned, uint64_t*, uint64_t);
    size_t (*b128_decode_delta1_u64)(const uint8_t*, unsigned, uint64_t*, uint64_t);

    // --- b256 single block ---
    size_t (*b256_encode_block_u32)(const uint32_t*, uint8_t*);
    size_t (*b256_encode_block_delta0_u32)(const uint32_t*, uint8_t*, uint32_t);
    size_t (*b256_encode_block_delta1_u32)(const uint32_t*, uint8_t*, uint32_t);
    size_t (*b256_decode_block_u32)(const uint8_t*, uint32_t*);
    size_t (*b256_decode_block_delta0_u32)(const uint8_t*, uint32_t*, uint32_t);
    size_t (*b256_decode_block_delta1_u32)(const uint8_t*, uint32_t*, uint32_t);

    size_t (*b256_encode_block_u64)(const uint64_t*, uint8_t*);
    size_t (*b256_encode_block_delta0_u64)(const uint64_t*, uint8_t*, uint64_t);
    size_t (*b256_encode_block_delta1_u64)(const uint64_t*, uint8_t*, uint64_t);
    size_t (*b256_decode_block_u64)(const uint8_t*, uint64_t*);
    size_t (*b256_decode_block_delta0_u64)(const uint8_t*, uint64_t*, uint64_t);
    size_t (*b256_decode_block_delta1_u64)(const uint8_t*, uint64_t*, uint64_t);

    // --- b256 stream ---
    size_t (*b256_encode_u32)(const uint32_t*, unsigned, uint8_t*);
    size_t (*b256_encode_delta0_u32)(const uint32_t*, unsigned, uint8_t*, uint32_t);
    size_t (*b256_encode_delta1_u32)(const uint32_t*, unsigned, uint8_t*, uint32_t);
    size_t (*b256_decode_u32)(const uint8_t*, unsigned, uint32_t*);
    size_t (*b256_decode_delta0_u32)(const uint8_t*, unsigned, uint32_t*, uint32_t);
    size_t (*b256_decode_delta1_u32)(const uint8_t*, unsigned, uint32_t*, uint32_t);

    size_t (*b256_encode_u64)(const uint64_t*, unsigned, uint8_t*);
    size_t (*b256_encode_delta0_u64)(const uint64_t*, unsigned, uint8_t*, uint64_t);
    size_t (*b256_encode_delta1_u64)(const uint64_t*, unsigned, uint8_t*, uint64_t);
    size_t (*b256_decode_u64)(const uint8_t*, unsigned, uint64_t*);
    size_t (*b256_decode_delta0_u64)(const uint8_t*, unsigned, uint64_t*, uint64_t);
    size_t (*b256_decode_delta1_u64)(const uint8_t*, unsigned, uint64_t*, uint64_t);

    // --- Tail codecs (ISA-tuned optimalWidth / lzcnt / popcnt per backend) ---
    size_t (*tail_encode_u32)(const uint32_t*, unsigned, uint8_t*);
    size_t (*tail_encode_delta0_u32)(const uint32_t*, unsigned, uint8_t*, uint32_t);
    size_t (*tail_encode_delta1_u32)(const uint32_t*, unsigned, uint8_t*, uint32_t);
    size_t (*tail_decode_u32)(const uint8_t*, unsigned, uint32_t*);
    size_t (*tail_decode_delta0_u32)(const uint8_t*, unsigned, uint32_t*, uint32_t);
    size_t (*tail_decode_delta1_u32)(const uint8_t*, unsigned, uint32_t*, uint32_t);

    size_t (*tail_encode_u64)(const uint64_t*, unsigned, uint8_t*);
    size_t (*tail_encode_delta0_u64)(const uint64_t*, unsigned, uint8_t*, uint64_t);
    size_t (*tail_encode_delta1_u64)(const uint64_t*, unsigned, uint8_t*, uint64_t);
    size_t (*tail_decode_u64)(const uint8_t*, unsigned, uint64_t*);
    size_t (*tail_decode_delta0_u64)(const uint8_t*, unsigned, uint64_t*, uint64_t);
    size_t (*tail_decode_delta1_u64)(const uint8_t*, unsigned, uint64_t*, uint64_t);
};

// Always-non-null pointer to the active vtable (accessed via __atomic_load_n /
// __atomic_store_n so zero std::atomic COMDAT symbols are emitted in ISA TUs).
// Statically initialized to an internal self-initializing thunk table, and
// eagerly resolved to the optimal hardware vtable at library startup.
extern const BackendVTable* g_active_vtable;

// Resolve (idempotent) and return the active hardware vtable.
const BackendVTable& resolveActiveVTable() noexcept;

// Fast-path inline accessor: single relaxed load (1 mov on x86-64 / AArch64).
static inline const BackendVTable& activeVTable() noexcept
{
    return *__atomic_load_n(&g_active_vtable, __ATOMIC_RELAXED);
}

// Per-ISA backend table accessors (for dispatch + cross-ISA tests).
const BackendVTable& scalarVTable() noexcept;
#if ABPFOR_ENABLE_X86_64_ISA
const BackendVTable& sse42VTable() noexcept;
const BackendVTable& avx2VTable() noexcept;
#endif
#if ABPFOR_ENABLE_ARM64_ISA
const BackendVTable& neonVTable() noexcept;
#endif

// Runtime CPU capability snapshot (exposed for deterministic dispatch unit tests).
struct CpuCaps
{
    bool sse42 = false;
    bool avx2 = false;
    bool neon = false;
};

// Pure x86-64 CPUID bit parser (exposed for exhaustive unit testing of all
// CPUID/XCR0/OSXSAVE/LZCNT combinations without needing physical legacy CPUs).
CpuCaps parseX86CpuCaps(uint32_t maxLeaf, uint32_t leaf1Ecx, uint64_t xcr0, uint32_t leaf7Ebx,
                        uint32_t extMaxLeaf, uint32_t ext1Ecx) noexcept;

// Pure backend-selection policy given detected or simulated CPU capabilities.
const BackendVTable& selectBackendForCaps(const CpuCaps& caps) noexcept;

// Runtime CPU capability queries (cached after first probe).
bool cpuSupportsSse42() noexcept;
bool cpuSupportsAvx2() noexcept;
bool cpuSupportsNeon() noexcept;

// Introspection helpers for cross-ISA testing.
size_t compiledBackendCount() noexcept;
const BackendVTable* compiledBackendAt(size_t idx) noexcept;
bool isBackendSupportedOnCpu(const char* name) noexcept;

} // namespace abpfor::detail
