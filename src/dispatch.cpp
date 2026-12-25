// Runtime CPU feature detection and ISA backend selection for abpfor.
//
// Compiled with baseline target flags only (no -msse4.2 / -mavx2), so this TU
// can always execute safely on every CPU of the target architecture.

#include "abpfor.h"
#include "core/arch.h"
#include "core/pack.h"
#include "detail/dispatch.h"
#include "isa/isa_kernels.h"

#include <cstring>

#if ABPFOR_TARGET_X86_64
#include <cpuid.h>
#endif

namespace abpfor::detail
{

namespace
{

#if ABPFOR_TARGET_X86_64
inline uint64_t readXcr0() noexcept
{
    uint32_t eax = 0, edx = 0;
    // Emit xgetbv by opcode bytes so this baseline TU needs no -mxsave flag.
    __asm__ __volatile__(".byte 0x0f, 0x01, 0xd0" : "=a"(eax), "=d"(edx) : "c"(0u));
    return (static_cast<uint64_t>(edx) << 32) | eax;
}
#endif

CpuCaps detectCpuCaps() noexcept
{
#if ABPFOR_TARGET_X86_64
    const uint32_t maxLeaf = __get_cpuid_max(0, nullptr);
    uint32_t leaf1Ecx = 0;
    uint64_t xcr0 = 0;
    uint32_t leaf7Ebx = 0;
    uint32_t extMaxLeaf = 0;
    uint32_t ext1Ecx = 0;

    if (maxLeaf >= 1u)
    {
        unsigned eax = 0, ebx = 0, ecx = 0, edx = 0;
        __cpuid(1, eax, ebx, ecx, edx);
        leaf1Ecx = ecx;

        // Only execute xgetbv when OSXSAVE (ECX bit 27) is set, otherwise xgetbv raises SIGILL.
        if ((leaf1Ecx & (1u << 27)) != 0u) xcr0 = readXcr0();

        if (maxLeaf >= 7u)
        {
            unsigned eax7 = 0, ebx7 = 0, ecx7 = 0, edx7 = 0;
            __cpuid_count(7, 0, eax7, ebx7, ecx7, edx7);
            leaf7Ebx = ebx7;
        }

        extMaxLeaf = __get_cpuid_max(0x80000000u, nullptr);
        if (extMaxLeaf >= 0x80000001u)
        {
            unsigned eaxE = 0, ebxE = 0, ecxE = 0, edxE = 0;
            __cpuid(0x80000001u, eaxE, ebxE, ecxE, edxE);
            ext1Ecx = ecxE;
        }
    }

    return parseX86CpuCaps(maxLeaf, leaf1Ecx, xcr0, leaf7Ebx, extMaxLeaf, ext1Ecx);
#elif ABPFOR_TARGET_ARM64
    // AdvSIMD (NEON) is mandatory in ARMv8-A / AArch64.
    CpuCaps caps{};
    caps.neon = true;
    return caps;
#else
    return CpuCaps{};
#endif
}

const CpuCaps& getCpuCaps() noexcept
{
    static const CpuCaps caps = detectCpuCaps();
    return caps;
}

const BackendVTable& selectBestBackend() noexcept
{
    return selectBackendForCaps(getCpuCaps());
}

// Self-initializing thunk table so calls made during pre-main static
// initialization (before our own constructor runs) still resolve safely.
#define ABPFOR_INIT_BLOCK_2(FIELD, IN_T, OUT_T)                                                                        \
    static size_t init_##FIELD(IN_T a, OUT_T b) { return resolveActiveVTable().FIELD(a, b); }
#define ABPFOR_INIT_BLOCK_3(FIELD, IN_T, OUT_T, S_T)                                                                   \
    static size_t init_##FIELD(IN_T a, OUT_T b, S_T c) { return resolveActiveVTable().FIELD(a, b, c); }
#define ABPFOR_INIT_STREAM_3(FIELD, IN_T, OUT_T)                                                                       \
    static size_t init_##FIELD(IN_T a, unsigned n, OUT_T b) { return resolveActiveVTable().FIELD(a, n, b); }
#define ABPFOR_INIT_STREAM_4(FIELD, IN_T, OUT_T, S_T)                                                                  \
    static size_t init_##FIELD(IN_T a, unsigned n, OUT_T b, S_T c) { return resolveActiveVTable().FIELD(a, n, b, c); }

ABPFOR_INIT_BLOCK_2(b128_encode_block_u32, const uint32_t*, uint8_t*)
ABPFOR_INIT_BLOCK_3(b128_encode_block_delta0_u32, const uint32_t*, uint8_t*, uint32_t)
ABPFOR_INIT_BLOCK_3(b128_encode_block_delta1_u32, const uint32_t*, uint8_t*, uint32_t)
ABPFOR_INIT_BLOCK_2(b128_decode_block_u32, const uint8_t*, uint32_t*)
ABPFOR_INIT_BLOCK_3(b128_decode_block_delta0_u32, const uint8_t*, uint32_t*, uint32_t)
ABPFOR_INIT_BLOCK_3(b128_decode_block_delta1_u32, const uint8_t*, uint32_t*, uint32_t)

ABPFOR_INIT_BLOCK_2(b128_encode_block_u64, const uint64_t*, uint8_t*)
ABPFOR_INIT_BLOCK_3(b128_encode_block_delta0_u64, const uint64_t*, uint8_t*, uint64_t)
ABPFOR_INIT_BLOCK_3(b128_encode_block_delta1_u64, const uint64_t*, uint8_t*, uint64_t)
ABPFOR_INIT_BLOCK_2(b128_decode_block_u64, const uint8_t*, uint64_t*)
ABPFOR_INIT_BLOCK_3(b128_decode_block_delta0_u64, const uint8_t*, uint64_t*, uint64_t)
ABPFOR_INIT_BLOCK_3(b128_decode_block_delta1_u64, const uint8_t*, uint64_t*, uint64_t)

ABPFOR_INIT_STREAM_3(b128_encode_u32, const uint32_t*, uint8_t*)
ABPFOR_INIT_STREAM_4(b128_encode_delta0_u32, const uint32_t*, uint8_t*, uint32_t)
ABPFOR_INIT_STREAM_4(b128_encode_delta1_u32, const uint32_t*, uint8_t*, uint32_t)
ABPFOR_INIT_STREAM_3(b128_decode_u32, const uint8_t*, uint32_t*)
ABPFOR_INIT_STREAM_4(b128_decode_delta0_u32, const uint8_t*, uint32_t*, uint32_t)
ABPFOR_INIT_STREAM_4(b128_decode_delta1_u32, const uint8_t*, uint32_t*, uint32_t)

ABPFOR_INIT_STREAM_3(b128_encode_u64, const uint64_t*, uint8_t*)
ABPFOR_INIT_STREAM_4(b128_encode_delta0_u64, const uint64_t*, uint8_t*, uint64_t)
ABPFOR_INIT_STREAM_4(b128_encode_delta1_u64, const uint64_t*, uint8_t*, uint64_t)
ABPFOR_INIT_STREAM_3(b128_decode_u64, const uint8_t*, uint64_t*)
ABPFOR_INIT_STREAM_4(b128_decode_delta0_u64, const uint8_t*, uint64_t*, uint64_t)
ABPFOR_INIT_STREAM_4(b128_decode_delta1_u64, const uint8_t*, uint64_t*, uint64_t)

ABPFOR_INIT_BLOCK_2(b256_encode_block_u32, const uint32_t*, uint8_t*)
ABPFOR_INIT_BLOCK_3(b256_encode_block_delta0_u32, const uint32_t*, uint8_t*, uint32_t)
ABPFOR_INIT_BLOCK_3(b256_encode_block_delta1_u32, const uint32_t*, uint8_t*, uint32_t)
ABPFOR_INIT_BLOCK_2(b256_decode_block_u32, const uint8_t*, uint32_t*)
ABPFOR_INIT_BLOCK_3(b256_decode_block_delta0_u32, const uint8_t*, uint32_t*, uint32_t)
ABPFOR_INIT_BLOCK_3(b256_decode_block_delta1_u32, const uint8_t*, uint32_t*, uint32_t)

ABPFOR_INIT_BLOCK_2(b256_encode_block_u64, const uint64_t*, uint8_t*)
ABPFOR_INIT_BLOCK_3(b256_encode_block_delta0_u64, const uint64_t*, uint8_t*, uint64_t)
ABPFOR_INIT_BLOCK_3(b256_encode_block_delta1_u64, const uint64_t*, uint8_t*, uint64_t)
ABPFOR_INIT_BLOCK_2(b256_decode_block_u64, const uint8_t*, uint64_t*)
ABPFOR_INIT_BLOCK_3(b256_decode_block_delta0_u64, const uint8_t*, uint64_t*, uint64_t)
ABPFOR_INIT_BLOCK_3(b256_decode_block_delta1_u64, const uint8_t*, uint64_t*, uint64_t)

ABPFOR_INIT_STREAM_3(b256_encode_u32, const uint32_t*, uint8_t*)
ABPFOR_INIT_STREAM_4(b256_encode_delta0_u32, const uint32_t*, uint8_t*, uint32_t)
ABPFOR_INIT_STREAM_4(b256_encode_delta1_u32, const uint32_t*, uint8_t*, uint32_t)
ABPFOR_INIT_STREAM_3(b256_decode_u32, const uint8_t*, uint32_t*)
ABPFOR_INIT_STREAM_4(b256_decode_delta0_u32, const uint8_t*, uint32_t*, uint32_t)
ABPFOR_INIT_STREAM_4(b256_decode_delta1_u32, const uint8_t*, uint32_t*, uint32_t)

ABPFOR_INIT_STREAM_3(b256_encode_u64, const uint64_t*, uint8_t*)
ABPFOR_INIT_STREAM_4(b256_encode_delta0_u64, const uint64_t*, uint8_t*, uint64_t)
ABPFOR_INIT_STREAM_4(b256_encode_delta1_u64, const uint64_t*, uint8_t*, uint64_t)
ABPFOR_INIT_STREAM_3(b256_decode_u64, const uint8_t*, uint64_t*)
ABPFOR_INIT_STREAM_4(b256_decode_delta0_u64, const uint8_t*, uint64_t*, uint64_t)
ABPFOR_INIT_STREAM_4(b256_decode_delta1_u64, const uint8_t*, uint64_t*, uint64_t)

ABPFOR_INIT_STREAM_3(tail_encode_u32, const uint32_t*, uint8_t*)
ABPFOR_INIT_STREAM_4(tail_encode_delta0_u32, const uint32_t*, uint8_t*, uint32_t)
ABPFOR_INIT_STREAM_4(tail_encode_delta1_u32, const uint32_t*, uint8_t*, uint32_t)
ABPFOR_INIT_STREAM_3(tail_decode_u32, const uint8_t*, uint32_t*)
ABPFOR_INIT_STREAM_4(tail_decode_delta0_u32, const uint8_t*, uint32_t*, uint32_t)
ABPFOR_INIT_STREAM_4(tail_decode_delta1_u32, const uint8_t*, uint32_t*, uint32_t)

ABPFOR_INIT_STREAM_3(tail_encode_u64, const uint64_t*, uint8_t*)
ABPFOR_INIT_STREAM_4(tail_encode_delta0_u64, const uint64_t*, uint8_t*, uint64_t)
ABPFOR_INIT_STREAM_4(tail_encode_delta1_u64, const uint64_t*, uint8_t*, uint64_t)
ABPFOR_INIT_STREAM_3(tail_decode_u64, const uint8_t*, uint64_t*)
ABPFOR_INIT_STREAM_4(tail_decode_delta0_u64, const uint8_t*, uint64_t*, uint64_t)
ABPFOR_INIT_STREAM_4(tail_decode_delta1_u64, const uint8_t*, uint64_t*, uint64_t)

#undef ABPFOR_INIT_BLOCK_2
#undef ABPFOR_INIT_BLOCK_3
#undef ABPFOR_INIT_STREAM_3
#undef ABPFOR_INIT_STREAM_4

constexpr BackendVTable kInitVTable = {
    nullptr,
    &init_b128_encode_block_u32,
    &init_b128_encode_block_delta0_u32,
    &init_b128_encode_block_delta1_u32,
    &init_b128_decode_block_u32,
    &init_b128_decode_block_delta0_u32,
    &init_b128_decode_block_delta1_u32,
    &init_b128_encode_block_u64,
    &init_b128_encode_block_delta0_u64,
    &init_b128_encode_block_delta1_u64,
    &init_b128_decode_block_u64,
    &init_b128_decode_block_delta0_u64,
    &init_b128_decode_block_delta1_u64,
    &init_b128_encode_u32,
    &init_b128_encode_delta0_u32,
    &init_b128_encode_delta1_u32,
    &init_b128_decode_u32,
    &init_b128_decode_delta0_u32,
    &init_b128_decode_delta1_u32,
    &init_b128_encode_u64,
    &init_b128_encode_delta0_u64,
    &init_b128_encode_delta1_u64,
    &init_b128_decode_u64,
    &init_b128_decode_delta0_u64,
    &init_b128_decode_delta1_u64,
    &init_b256_encode_block_u32,
    &init_b256_encode_block_delta0_u32,
    &init_b256_encode_block_delta1_u32,
    &init_b256_decode_block_u32,
    &init_b256_decode_block_delta0_u32,
    &init_b256_decode_block_delta1_u32,
    &init_b256_encode_block_u64,
    &init_b256_encode_block_delta0_u64,
    &init_b256_encode_block_delta1_u64,
    &init_b256_decode_block_u64,
    &init_b256_decode_block_delta0_u64,
    &init_b256_decode_block_delta1_u64,
    &init_b256_encode_u32,
    &init_b256_encode_delta0_u32,
    &init_b256_encode_delta1_u32,
    &init_b256_decode_u32,
    &init_b256_decode_delta0_u32,
    &init_b256_decode_delta1_u32,
    &init_b256_encode_u64,
    &init_b256_encode_delta0_u64,
    &init_b256_encode_delta1_u64,
    &init_b256_decode_u64,
    &init_b256_decode_delta0_u64,
    &init_b256_decode_delta1_u64,
    &init_tail_encode_u32,
    &init_tail_encode_delta0_u32,
    &init_tail_encode_delta1_u32,
    &init_tail_decode_u32,
    &init_tail_decode_delta0_u32,
    &init_tail_decode_delta1_u32,
    &init_tail_encode_u64,
    &init_tail_encode_delta0_u64,
    &init_tail_encode_delta1_u64,
    &init_tail_decode_u64,
    &init_tail_decode_delta0_u64,
    &init_tail_decode_delta1_u64,
};

// Eagerly resolve at startup so hot calls never touch kInitVTable.
__attribute__((constructor)) void eagerInitVTable() noexcept
{
    (void)resolveActiveVTable();
}

} // namespace

namespace bitops
{
const Pack32Fn* g_active_pack32_table = pack32_table_scalar;
const Unpack32Fn* g_active_unpack32_table = unpack32_table_scalar;
const UnpackDeltaFn* g_active_unpack32_delta_table = unpack32_delta_table_scalar;
const UnpackDelta64Fn* g_active_unpack_delta64_table = unpack_delta64_table_scalar;
} // namespace bitops

const BackendVTable* g_active_vtable = &kInitVTable;

CpuCaps parseX86CpuCaps(uint32_t maxLeaf, uint32_t leaf1Ecx, uint64_t xcr0, uint32_t leaf7Ebx,
                        uint32_t extMaxLeaf, uint32_t ext1Ecx) noexcept
{
    CpuCaps caps{};
    if (maxLeaf < 1u) return caps;

    constexpr uint32_t kBitSse3 = 1u << 0;
    constexpr uint32_t kBitSsse3 = 1u << 9;
    constexpr uint32_t kBitSse41 = 1u << 19;
    constexpr uint32_t kBitSse42 = 1u << 20;
    constexpr uint32_t kBitPopcnt = 1u << 23;
    constexpr uint32_t kBitOsxsave = 1u << 27;
    constexpr uint32_t kBitAvx = 1u << 28;
    constexpr uint32_t kSse42Required = kBitSse3 | kBitSsse3 | kBitSse41 | kBitSse42 | kBitPopcnt;

    caps.sse42 = (leaf1Ecx & kSse42Required) == kSse42Required;

    const bool hasOsxsave = (leaf1Ecx & kBitOsxsave) != 0u;
    const bool hasAvx = (leaf1Ecx & kBitAvx) != 0u;
    const bool osYmmEnabled = (xcr0 & 0x6u) == 0x6u; // XMM (bit 1) + YMM (bit 2)
    const bool hasAvx2 = (maxLeaf >= 7u) && ((leaf7Ebx & (1u << 5)) != 0u);
    // AVX2 backend TUs are compiled with -mavx2 -mlzcnt -mpopcnt, so require ABM/LZCNT too.
    const bool hasLzcnt = (extMaxLeaf >= 0x80000001u) && ((ext1Ecx & (1u << 5)) != 0u);

    caps.avx2 = caps.sse42 && hasOsxsave && hasAvx && osYmmEnabled && hasAvx2 && hasLzcnt;
    return caps;
}

const BackendVTable& selectBackendForCaps(const CpuCaps& caps) noexcept
{
#if ABPFOR_ENABLE_X86_64_ISA
    if (caps.avx2) return avx2VTable();
    if (caps.sse42) return sse42VTable();
#elif ABPFOR_ENABLE_ARM64_ISA
    if (caps.neon) return neonVTable();
#else
    (void)caps;
#endif
    return scalarVTable();
}

const BackendVTable& resolveActiveVTable() noexcept
{
    const BackendVTable& best = selectBestBackend();
#if ABPFOR_ENABLE_X86_64_ISA
    if (getCpuCaps().avx2)
    {
        __atomic_store_n(&bitops::g_active_pack32_table, isa::avx2::kPack32Table, __ATOMIC_RELAXED);
        __atomic_store_n(&bitops::g_active_unpack32_table, isa::avx2::kUnpack32Table, __ATOMIC_RELAXED);
        __atomic_store_n(&bitops::g_active_unpack32_delta_table, isa::avx2::kUnpack32DeltaTable, __ATOMIC_RELAXED);
        __atomic_store_n(&bitops::g_active_unpack_delta64_table, isa::avx2::kUnpackDelta64Table, __ATOMIC_RELAXED);
    }
#endif
    __atomic_store_n(&g_active_vtable, &best, __ATOMIC_RELAXED);
    return best;
}

bool cpuSupportsSse42() noexcept { return getCpuCaps().sse42; }
bool cpuSupportsAvx2() noexcept { return getCpuCaps().avx2; }
bool cpuSupportsNeon() noexcept { return getCpuCaps().neon; }

size_t compiledBackendCount() noexcept
{
#if ABPFOR_ENABLE_X86_64_ISA
    return 3;
#elif ABPFOR_ENABLE_ARM64_ISA
    return 2;
#else
    return 1;
#endif
}

const BackendVTable* compiledBackendAt(size_t idx) noexcept
{
#if ABPFOR_ENABLE_X86_64_ISA
    switch (idx)
    {
        case 0: return &scalarVTable();
        case 1: return &sse42VTable();
        case 2: return &avx2VTable();
        default: return nullptr;
    }
#elif ABPFOR_ENABLE_ARM64_ISA
    switch (idx)
    {
        case 0: return &scalarVTable();
        case 1: return &neonVTable();
        default: return nullptr;
    }
#else
    return idx == 0 ? &scalarVTable() : nullptr;
#endif
}

bool isBackendSupportedOnCpu(const char* name) noexcept
{
    if (!name) return false;
    if (std::strcmp(name, "scalar") == 0) return true;
    if (std::strcmp(name, "sse42") == 0) return cpuSupportsSse42();
    if (std::strcmp(name, "avx2") == 0) return cpuSupportsAvx2();
    if (std::strcmp(name, "neon") == 0) return cpuSupportsNeon();
    return false;
}

} // namespace abpfor::detail

namespace abpfor
{

const char* activeBackendName() noexcept
{
    const detail::BackendVTable& vt = detail::activeVTable();
    return vt.name ? vt.name : detail::resolveActiveVTable().name;
}

} // namespace abpfor
