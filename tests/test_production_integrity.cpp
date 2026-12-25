// Production data-integrity test suite for abpfor.
//
// Designed to rule out silent data corruption in long-lived storage engines:
//   1. Independent bit-by-bit wire-format reference decoder (tests/wire_ref.h)
//      breaking any "shared encode+decode bug" blind spot.
//   2. Exhaustive Walking-1, Walking-0 (missing-mask / high-bit-bleed detector),
//      and SIMD-lane checkerboard patterns across all bit widths and positions.
//   3. All 6 x 6 = 36 pairwise block-type transitions in multi-block streams
//      (kAllZero, kSpecial, kBitpackOnly, kSparseOutlier, kBitmapOutlier, kRaw)
//      across plain, delta0, and delta1 with unsigned carry wrap-around.
//   4. Encoding determinism & zero-garbage-bit proof (0x00 vs 0xFF pre-filled
//      output buffers produce bit-for-bit identical compressed bytes).
//   5. Input immutability (PROT_READ mmap input) & misalignment matrix (0..31).
//   6. ClickHouse-like real workloads: Zipfian postings, duplicate-heavy jittered
//      timestamps, granule sizes (8191/8192/8193/65536), and back-to-back
//      concatenated multi-stream cursor-stepping arenas (0-byte inter-stream gap).
//   7. Multi-threaded concurrency stress (for TSan).
//   8. Targeted coverage closure for cost.h, endian.h, pack.h (b=0), and block.h.
//
// Kept free of libstdc++ compiled-library calls so it runs cleanly under MSan
// as well as ASan+UBSan, TSan, RelWithDebInfo, Debug, and llvm-cov.

#include "abpfor.h"
#include "core/bits.h"
#include "core/cost.h"
#include "core/endian.h"
#include "core/pack.h"
#include "detail/dispatch.h"
#include "wire_ref.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <pthread.h>
#include <sys/mman.h>
#include <unistd.h>

namespace
{

int g_failures = 0;

void check(bool cond, const char* msg) noexcept
{
    if (!cond)
    {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_failures;
    }
}

struct SplitMix64
{
    uint64_t state;
    explicit SplitMix64(uint64_t s) noexcept : state(s) {}
    uint64_t next() noexcept
    {
        uint64_t z = (state += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
};

uint64_t fnv1a64(const uint8_t* p, size_t n) noexcept
{
    uint64_t h = 14695981039346656037ull;
    for (size_t i = 0; i < n; ++i)
    {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}

struct BackendList
{
    const abpfor::detail::BackendVTable* items[4];
    unsigned count = 0;
};

BackendList getBackends() noexcept
{
    BackendList list{};
    list.items[list.count++] = &abpfor::detail::scalarVTable();
#if ABPFOR_ENABLE_X86_64_ISA
    if (abpfor::detail::cpuSupportsSse42()) list.items[list.count++] = &abpfor::detail::sse42VTable();
    if (abpfor::detail::cpuSupportsAvx2()) list.items[list.count++] = &abpfor::detail::avx2VTable();
#endif
#if ABPFOR_ENABLE_ARM64_ISA
    if (abpfor::detail::cpuSupportsNeon()) list.items[list.count++] = &abpfor::detail::neonVTable();
#endif
    return list;
}

template <typename T, unsigned BS>
size_t vtEncode(const abpfor::detail::BackendVTable* vt, unsigned apiKind, unsigned mode,
                const T* in, unsigned n, uint8_t* out, T start) noexcept
{
    if constexpr (BS == 128 && sizeof(T) == 4)
    {
        if (apiKind == 0u)
            return mode == 0u ? vt->b128_encode_block_u32(in, out)
                 : mode == 1u ? vt->b128_encode_block_delta0_u32(in, out, start)
                              : vt->b128_encode_block_delta1_u32(in, out, start);
        if (apiKind == 1u)
            return mode == 0u ? vt->b128_encode_u32(in, n, out)
                 : mode == 1u ? vt->b128_encode_delta0_u32(in, n, out, start)
                              : vt->b128_encode_delta1_u32(in, n, out, start);
        return mode == 0u ? vt->tail_encode_u32(in, n, out)
             : mode == 1u ? vt->tail_encode_delta0_u32(in, n, out, start)
                          : vt->tail_encode_delta1_u32(in, n, out, start);
    }
    else if constexpr (BS == 128 && sizeof(T) == 8)
    {
        if (apiKind == 0u)
            return mode == 0u ? vt->b128_encode_block_u64(in, out)
                 : mode == 1u ? vt->b128_encode_block_delta0_u64(in, out, start)
                              : vt->b128_encode_block_delta1_u64(in, out, start);
        if (apiKind == 1u)
            return mode == 0u ? vt->b128_encode_u64(in, n, out)
                 : mode == 1u ? vt->b128_encode_delta0_u64(in, n, out, start)
                              : vt->b128_encode_delta1_u64(in, n, out, start);
        return mode == 0u ? vt->tail_encode_u64(in, n, out)
             : mode == 1u ? vt->tail_encode_delta0_u64(in, n, out, start)
                          : vt->tail_encode_delta1_u64(in, n, out, start);
    }
    else if constexpr (BS == 256 && sizeof(T) == 4)
    {
        if (apiKind == 0u)
            return mode == 0u ? vt->b256_encode_block_u32(in, out)
                 : mode == 1u ? vt->b256_encode_block_delta0_u32(in, out, start)
                              : vt->b256_encode_block_delta1_u32(in, out, start);
        if (apiKind == 1u)
            return mode == 0u ? vt->b256_encode_u32(in, n, out)
                 : mode == 1u ? vt->b256_encode_delta0_u32(in, n, out, start)
                              : vt->b256_encode_delta1_u32(in, n, out, start);
        return mode == 0u ? vt->tail_encode_u32(in, n, out)
             : mode == 1u ? vt->tail_encode_delta0_u32(in, n, out, start)
                          : vt->tail_encode_delta1_u32(in, n, out, start);
    }
    else
    {
        if (apiKind == 0u)
            return mode == 0u ? vt->b256_encode_block_u64(in, out)
                 : mode == 1u ? vt->b256_encode_block_delta0_u64(in, out, start)
                              : vt->b256_encode_block_delta1_u64(in, out, start);
        if (apiKind == 1u)
            return mode == 0u ? vt->b256_encode_u64(in, n, out)
                 : mode == 1u ? vt->b256_encode_delta0_u64(in, n, out, start)
                              : vt->b256_encode_delta1_u64(in, n, out, start);
        return mode == 0u ? vt->tail_encode_u64(in, n, out)
             : mode == 1u ? vt->tail_encode_delta0_u64(in, n, out, start)
                          : vt->tail_encode_delta1_u64(in, n, out, start);
    }
}

template <typename T, unsigned BS>
size_t vtDecode(const abpfor::detail::BackendVTable* vt, unsigned apiKind, unsigned mode,
                const uint8_t* in, unsigned n, T* out, T start) noexcept
{
    if constexpr (BS == 128 && sizeof(T) == 4)
    {
        if (apiKind == 0u)
            return mode == 0u ? vt->b128_decode_block_u32(in, out)
                 : mode == 1u ? vt->b128_decode_block_delta0_u32(in, out, start)
                              : vt->b128_decode_block_delta1_u32(in, out, start);
        if (apiKind == 1u)
            return mode == 0u ? vt->b128_decode_u32(in, n, out)
                 : mode == 1u ? vt->b128_decode_delta0_u32(in, n, out, start)
                              : vt->b128_decode_delta1_u32(in, n, out, start);
        return mode == 0u ? vt->tail_decode_u32(in, n, out)
             : mode == 1u ? vt->tail_decode_delta0_u32(in, n, out, start)
                          : vt->tail_decode_delta1_u32(in, n, out, start);
    }
    else if constexpr (BS == 128 && sizeof(T) == 8)
    {
        if (apiKind == 0u)
            return mode == 0u ? vt->b128_decode_block_u64(in, out)
                 : mode == 1u ? vt->b128_decode_block_delta0_u64(in, out, start)
                              : vt->b128_decode_block_delta1_u64(in, out, start);
        if (apiKind == 1u)
            return mode == 0u ? vt->b128_decode_u64(in, n, out)
                 : mode == 1u ? vt->b128_decode_delta0_u64(in, n, out, start)
                              : vt->b128_decode_delta1_u64(in, n, out, start);
        return mode == 0u ? vt->tail_decode_u64(in, n, out)
             : mode == 1u ? vt->tail_decode_delta0_u64(in, n, out, start)
                          : vt->tail_decode_delta1_u64(in, n, out, start);
    }
    else if constexpr (BS == 256 && sizeof(T) == 4)
    {
        if (apiKind == 0u)
            return mode == 0u ? vt->b256_decode_block_u32(in, out)
                 : mode == 1u ? vt->b256_decode_block_delta0_u32(in, out, start)
                              : vt->b256_decode_block_delta1_u32(in, out, start);
        if (apiKind == 1u)
            return mode == 0u ? vt->b256_decode_u32(in, n, out)
                 : mode == 1u ? vt->b256_decode_delta0_u32(in, n, out, start)
                              : vt->b256_decode_delta1_u32(in, n, out, start);
        return mode == 0u ? vt->tail_decode_u32(in, n, out)
             : mode == 1u ? vt->tail_decode_delta0_u32(in, n, out, start)
                          : vt->tail_decode_delta1_u32(in, n, out, start);
    }
    else
    {
        if (apiKind == 0u)
            return mode == 0u ? vt->b256_decode_block_u64(in, out)
                 : mode == 1u ? vt->b256_decode_block_delta0_u64(in, out, start)
                              : vt->b256_decode_block_delta1_u64(in, out, start);
        if (apiKind == 1u)
            return mode == 0u ? vt->b256_decode_u64(in, n, out)
                 : mode == 1u ? vt->b256_decode_delta0_u64(in, n, out, start)
                              : vt->b256_decode_delta1_u64(in, n, out, start);
        return mode == 0u ? vt->tail_decode_u64(in, n, out)
             : mode == 1u ? vt->tail_decode_delta0_u64(in, n, out, start)
                          : vt->tail_decode_delta1_u64(in, n, out, start);
    }
}

template <typename T>
void applyDelta(T* vals, unsigned n, unsigned mode, T start) noexcept
{
    if (mode == 0u) return;
    T acc = start;
    for (unsigned i = 0; i < n; ++i)
    {
        acc = static_cast<T>(acc + vals[i] + (mode == 2u ? T(1) : T(0)));
        vals[i] = acc;
    }
}

// Verify all backends produce identical wire bytes, pass independent wire_ref decode,
// and roundtrip across every backend.
template <typename T, unsigned BS>
size_t verifyAllWithWireRef(const BackendList& backends, unsigned apiKind, unsigned mode,
                            const T* input, unsigned n, T start, const char* tag) noexcept
{
    const size_t cap = (BS == 128) ? abpfor::b128::maxCompressedSize<T>(n)
                                   : abpfor::b256::maxCompressedSize<T>(n);
    auto* enc0 = static_cast<uint8_t*>(std::malloc(cap));
    auto* enc1 = static_cast<uint8_t*>(std::malloc(cap));
    auto* out = static_cast<T*>(std::malloc((n > 0u ? n : 1u) * sizeof(T)));
    if (enc0 == nullptr || enc1 == nullptr || out == nullptr) std::abort();

    // Pre-fill with 0x00 and 0xFF to prove encoding determinism & zero garbage bits
    std::memset(enc0, 0x00, cap);
    const size_t sz0 = vtEncode<T, BS>(backends.items[0], apiKind, mode, input, n, enc0, start);
    check(sz0 <= cap, tag);

    std::memset(enc1, 0xFF, cap);
    const size_t sz1 = vtEncode<T, BS>(backends.items[0], apiKind, mode, input, n, enc1, start);
    check(sz1 == sz0 && (sz0 == 0u || std::memcmp(enc0, enc1, sz0) == 0), "0x00 vs 0xFF encode determinism");

    // Cross-ISA wire equivalence
    for (unsigned bi = 1u; bi < backends.count; ++bi)
    {
        std::memset(enc1, 0xFF, cap);
        const size_t szi = vtEncode<T, BS>(backends.items[bi], apiKind, mode, input, n, enc1, start);
        check(szi == sz0 && (sz0 == 0u || std::memcmp(enc0, enc1, sz0) == 0), "cross-ISA wire equivalence");
    }

    // Independent bit-by-bit wire reference oracle
    std::memset(out, 0xAA, n * sizeof(T));
    check(abpfor::wire_ref::verifyWireMatchesInput<T, BS>(enc0, sz0, apiKind, mode, input, n, start, out),
          "independent wire_ref decode");

    // Cross-ISA decode verification
    for (unsigned di = 0u; di < backends.count; ++di)
    {
        std::memset(out, 0x55, n * sizeof(T));
        const size_t dec = vtDecode<T, BS>(backends.items[di], apiKind, mode, enc0, n, out, start);
        check(dec == sz0 && (n == 0u || std::memcmp(out, input, n * sizeof(T)) == 0), tag);
    }

    std::free(enc0);
    std::free(enc1);
    std::free(out);
    return sz0;
}

// ---------------------------------------------------------------------------
// 1. Exhaustive Walking-1, Walking-0 (high-bit bleed / missing mask detector),
//    and SIMD-lane checkerboard across all widths and positions
// ---------------------------------------------------------------------------
template <typename T, unsigned BS>
void runWalkingMatrixFor(const BackendList& backends) noexcept
{
    constexpr unsigned W = sizeof(T) * 8u;
    T buf[BS];

    // Walking-0 & Walking-1 across EVERY bit width b=1..W and representative + boundary positions
    for (unsigned b = 1u; b <= W; ++b)
    {
        const T m = abpfor::mask<T>(b);

        // Walking-0: all elements = mask(b), ONE element at pos clears a single bit (detects unmasked bleed!)
        // Sweep all 8 SIMD lane indices + block boundaries
        const unsigned walkPositions[] = {0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u, 31u, 32u, 63u, 64u, BS - 2u, BS - 1u};
        for (unsigned pos : walkPositions)
        {
            for (unsigned i = 0; i < BS; ++i) buf[i] = m;
            const unsigned bit = (pos + b) % b;
            buf[pos] = static_cast<T>(m ^ (T(1) << bit));
            verifyAllWithWireRef<T, BS>(backends, 0u, 0u, buf, BS, T(0), "walking-0 plain");

            // Walking-1 with one neighbor at mask(b) and the rest 0 (detects wrong shift/word boundary)
            for (unsigned i = 0; i < BS; ++i) buf[i] = T(0);
            buf[pos] = static_cast<T>(T(1) << (b - 1u));
            buf[(pos + 1u) % BS] = static_cast<T>(T(1) << bit);
            verifyAllWithWireRef<T, BS>(backends, 0u, 0u, buf, BS, T(0), "walking-1 plain");
        }

        // Checkerboard alternating 0x5555... / 0xAAAA... across elements & lanes (plain + delta0 + delta1)
        for (unsigned mode = 0u; mode < 3u; ++mode)
        {
            const T pA = static_cast<T>(0x5555555555555555ull) & m;
            const T pB = static_cast<T>(0xAAAAAAAAAAAAAAAAull) & m;
            for (unsigned i = 0; i < BS; ++i) buf[i] = (i & 1u) ? pB : pA;
            const T start = static_cast<T>(~T(0) - T(7));
            applyDelta<T>(buf, BS, mode, start);
            verifyAllWithWireRef<T, BS>(backends, 0u, mode, buf, BS, start, "checkerboard");
        }
    }

    // Full position sweep (EVERY pos = 0..BS-1) for sparse & bitmap outlier patching accuracy
    {
        const T baseMask = abpfor::mask<T>(4u);
        const T hiVal = (T(1) << (W - 2u)) | T(0x7u);
        for (unsigned pos = 0u; pos < BS; ++pos)
        {
            // Single sparse outlier at exact `pos`
            for (unsigned i = 0; i < BS; ++i) buf[i] = static_cast<T>(i) & baseMask;
            buf[pos] = hiVal;
            verifyAllWithWireRef<T, BS>(backends, 0u, 0u, buf, BS, T(0), "every-pos sparse outlier");
        }
    }
}

void testWalking1AndWalking0(const BackendList& backends)
{
    std::printf("=== 1. Walking-1 / Walking-0 / Checkerboard / Every-Position Outlier ===\n");
    runWalkingMatrixFor<uint32_t, 128>(backends);
    runWalkingMatrixFor<uint32_t, 256>(backends);
    runWalkingMatrixFor<uint64_t, 128>(backends);
    runWalkingMatrixFor<uint64_t, 256>(backends);
}

// ---------------------------------------------------------------------------
// 2. All 6 x 6 = 36 Pairwise Block-Type Transitions in Multi-Block Streams
// ---------------------------------------------------------------------------
enum BlockKind : unsigned
{
    kKindAllZero = 0,
    kKindConst = 1,
    kKindBitpack = 2,
    kKindSparse = 3,
    kKindBitmap = 4,
    kKindRaw = 5,
};

template <typename T>
void makeTypedBlockDeltas(T* dst, unsigned n, unsigned kind, uint64_t seed) noexcept
{
    if (n == 0u) return;
    constexpr unsigned W = sizeof(T) * 8u;
    SplitMix64 rng(seed);
    switch (kind)
    {
        case kKindAllZero:
            for (unsigned i = 0; i < n; ++i) dst[i] = T(0);
            break;
        case kKindConst:
        {
            // Non-zero constant of moderate width (not triggering kRaw)
            const T c = static_cast<T>(0x12345u) & abpfor::mask<T>(20u);
            for (unsigned i = 0; i < n; ++i) dst[i] = c;
            break;
        }
        case kKindBitpack:
        {
            // All values uniform 11-bit (no outliers)
            const T m = abpfor::mask<T>(11u);
            for (unsigned i = 0; i < n; ++i) dst[i] = static_cast<T>(rng.next()) & m;
            dst[0] |= (T(1) << 10u);
            break;
        }
        case kKindSparse:
        {
            // 4-bit base + 2 large outliers -> guaranteed kSparseOutlier
            for (unsigned i = 0; i < n; ++i) dst[i] = static_cast<T>(rng.next()) & T(0xFu);
            dst[3u % n] = static_cast<T>(T(1) << (W - 3u)) | T(0x5u);
            if (n > 5u) dst[n - 2u] = static_cast<T>(T(1) << (W - 2u)) | T(0xAu);
            break;
        }
        case kKindBitmap:
        {
            // 3-bit base + ~20% large outliers -> guaranteed kBitmapOutlier
            for (unsigned i = 0; i < n; ++i)
            {
                if ((i % 5u) == 0u)
                    dst[i] = (static_cast<T>(rng.next()) & abpfor::mask<T>(W - 2u)) | (T(1) << (W - 3u));
                else
                    dst[i] = static_cast<T>(rng.next()) & T(0x7u);
            }
            break;
        }
        default: // kKindRaw
            for (unsigned i = 0; i < n; ++i) dst[i] = static_cast<T>(rng.next());
            dst[0] |= (T(1) << (W - 1u));
            if (n > 1u) dst[1] &= ~(T(1) << (W - 1u)); // non-constant full-width -> kRaw
            break;
    }
}

template <typename T, unsigned BS>
void runAll36TransitionsFor(const BackendList& backends) noexcept
{
    // First confirm each generator actually emits the intended wire header type!
    {
        T blk[BS];
        uint8_t enc[BS * sizeof(T) + 32u];
        const uint8_t expectedTypes[6] = {
            abpfor::wire_ref::kSpecial,
            abpfor::wire_ref::kSpecial,
            abpfor::wire_ref::kBitpackOnly,
            abpfor::wire_ref::kSparseOutlier,
            abpfor::wire_ref::kBitmapOutlier,
            abpfor::wire_ref::kSpecial,
        };
        for (unsigned k = 0; k < 6u; ++k)
        {
            makeTypedBlockDeltas<T>(blk, BS, k, 1000u + k);
            (void)vtEncode<T, BS>(backends.items[0], 0u, 0u, blk, BS, enc, T(0));
            const uint8_t hdr = enc[0];
            check((hdr & abpfor::wire_ref::kTypeMask) == expectedTypes[k], "block kind header type check");
            if (k == kKindAllZero) check((hdr & abpfor::wire_ref::kBitsMask) == abpfor::wire_ref::kAllZero, "kAllZero hdr");
            if (k == kKindRaw) check((hdr & abpfor::wire_ref::kBitsMask) == abpfor::wire_ref::kRaw, "kRaw hdr");
            if (k == kKindConst)
            {
                const unsigned b = hdr & abpfor::wire_ref::kBitsMask;
                check(b > 0u && b < abpfor::wire_ref::kRaw, "kSpecial const hdr");
            }
        }
    }

    // Now test ALL 6 x 6 = 36 ordered transitions: Block A -> Block B -> Tail (varying tail kind)
    // across plain, delta0, and delta1 with unsigned carry wrap-around near ~T(0)!
    constexpr unsigned TailN = 37u;
    constexpr unsigned TotalN = 2u * BS + TailN;
    T stream[TotalN];

    for (unsigned mode = 0u; mode < 3u; ++mode)
    {
        for (unsigned a = 0u; a < 6u; ++a)
        {
            for (unsigned b = 0u; b < 6u; ++b)
            {
                const unsigned tailKind = (a + b) % 6u;
                makeTypedBlockDeltas<T>(stream, BS, a, 2000u + a * 17u + b);
                makeTypedBlockDeltas<T>(stream + BS, BS, b, 3000u + b * 31u + a);
                makeTypedBlockDeltas<T>(stream + 2u * BS, TailN, tailKind, 4000u + a * 7u + b);

                const T start = static_cast<T>(~T(0) - T(a * 13u + b));
                applyDelta<T>(stream, TotalN, mode, start);
                verifyAllWithWireRef<T, BS>(backends, 1u, mode, stream, TotalN, start, "36-transition stream");
            }
        }
    }
}

void testAll36BlockTypeTransitions(const BackendList& backends)
{
    std::printf("=== 2. All 36 (6x6) Block-Type Transitions + Carry Wrap-Around ===\n");
    runAll36TransitionsFor<uint32_t, 128>(backends);
    runAll36TransitionsFor<uint32_t, 256>(backends);
    runAll36TransitionsFor<uint64_t, 128>(backends);
    runAll36TransitionsFor<uint64_t, 256>(backends);
}

// ---------------------------------------------------------------------------
// 3. Raw Bitpack Determinism & Zero-Trailing-Bits (0x00 vs 0xFF output prefill)
// ---------------------------------------------------------------------------
void testRawPackDeterminism()
{
    std::printf("=== 3. Raw Bitpack Determinism & Zero-Garbage Trailing Bits ===\n");
    SplitMix64 rng(0xD37E123456789ABCull);

    uint32_t in32[128];
    uint32_t ref32[128];
    uint8_t b0[128 * 8u + 16u];
    uint8_t b1[128 * 8u + 16u];

    for (unsigned b = 1u; b <= 32u; ++b)
    {
        const uint32_t m = abpfor::mask<uint32_t>(b);
        for (unsigned i = 0; i < 128u; ++i) in32[i] = static_cast<uint32_t>(rng.next()) & m;
        for (unsigned n = 1u; n <= 128u; ++n)
        {
            const size_t sz = abpfor::packedBytes(n, b);
            std::memset(b0, 0x00, sz + 8u);
            std::memset(b1, 0xFF, sz + 8u);
            (void)abpfor::pack(in32, n, b0, b);
            (void)abpfor::pack(in32, n, b1, b);
            check(std::memcmp(b0, b1, sz) == 0, "pack32 0x00 vs 0xFF determinism");
            size_t consumed = 0;
            check(abpfor::wire_ref::decodeSequentialBits<uint32_t>(b0, sz, n, b, ref32, consumed) &&
                  consumed == sz && std::memcmp(ref32, in32, n * sizeof(uint32_t)) == 0,
                  "pack32 independent wire_ref + zero unused bits");
        }
    }

    uint64_t in64[128];
    uint64_t ref64[128];
    for (unsigned b = 1u; b <= 64u; ++b)
    {
        const uint64_t m = abpfor::mask<uint64_t>(b);
        for (unsigned i = 0; i < 128u; ++i) in64[i] = rng.next() & m;
        for (unsigned n = 1u; n <= 128u; ++n)
        {
            const size_t sz = abpfor::packedBytes(n, b);
            std::memset(b0, 0x00, sz + 8u);
            std::memset(b1, 0xFF, sz + 8u);
            (void)abpfor::pack(in64, n, b0, b);
            (void)abpfor::pack(in64, n, b1, b);
            check(std::memcmp(b0, b1, sz) == 0, "pack64 0x00 vs 0xFF determinism");
            size_t consumed = 0;
            check(abpfor::wire_ref::decodeSequentialBits<uint64_t>(b0, sz, n, b, ref64, consumed) &&
                  consumed == sz && std::memcmp(ref64, in64, n * sizeof(uint64_t)) == 0,
                  "pack64 independent wire_ref + zero unused bits");
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Input Immutability (PROT_READ mmap) & Misalignment Matrix (0..31)
// ---------------------------------------------------------------------------
void testInputImmutabilityAndMisalignment(const BackendList& backends)
{
    std::printf("=== 4. Input Immutability (PROT_READ mmap) & Misalignment (0..31) ===\n");
    const long ps = ::sysconf(_SC_PAGESIZE);
    const size_t pageSize = ps > 0 ? static_cast<size_t>(ps) : 4096u;
    const size_t mapBytes = pageSize * 4u;
    void* mem = ::mmap(nullptr, mapBytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    check(mem != MAP_FAILED, "mmap for PROT_READ input");
    if (mem == MAP_FAILED) return;

    auto* base = static_cast<uint8_t*>(mem);
    SplitMix64 rng(0x5152535455565758ull);

    // Fill read-only test inputs at every byte offset 0..31? Wait: uint32_t*/uint64_t* pointers
    // must be naturally aligned in C++ (4B / 8B) to avoid UB; test compressed byte-stream
    // offsets 0..31 and element offsets 0..7 * sizeof(T)!
    auto* in32 = reinterpret_cast<uint32_t*>(base);
    auto* in64 = reinterpret_cast<uint64_t*>(base + pageSize * 2u);
    for (unsigned i = 0; i < 600u; ++i)
    {
        in32[i] = (i % 13u == 0u) ? static_cast<uint32_t>(rng.next() & 0x00FFFFFFu) : static_cast<uint32_t>(i & 0x1Fu);
        in64[i] = (i % 11u == 0u) ? (rng.next() & 0x0003FFFFFFFFFFFFull) : static_cast<uint64_t>(i & 0x3Fu);
    }

    // Lock input pages STRICTLY READ-ONLY — any accidental write to `in` triggers SIGSEGV!
    check(::mprotect(mem, mapBytes, PROT_READ) == 0, "mprotect PROT_READ");

    uint8_t encBuf[8192];
    uint32_t out32[600];
    uint64_t out64[600];

    for (unsigned off = 0u; off < 32u; ++off)
    {
        const unsigned elemShift = off & 7u;
        const unsigned n = 256u + 73u;
        for (unsigned bi = 0u; bi < backends.count; ++bi)
        {
            const size_t s32 =
                vtEncode<uint32_t, 256>(backends.items[bi], 1u, 0u, in32 + elemShift, n, encBuf + off, 0u);
            const size_t d32 =
                vtDecode<uint32_t, 256>(backends.items[bi], 1u, 0u, encBuf + off, n, out32, 0u);
            check(d32 == s32 && std::memcmp(out32, in32 + elemShift, n * sizeof(uint32_t)) == 0,
                  "PROT_READ + misaligned u32 b256");

            const size_t s64 =
                vtEncode<uint64_t, 128>(backends.items[bi], 1u, 0u, in64 + elemShift, n, encBuf + off, 0ull);
            const size_t d64 =
                vtDecode<uint64_t, 128>(backends.items[bi], 1u, 0u, encBuf + off, n, out64, 0ull);
            check(d64 == s64 && std::memcmp(out64, in64 + elemShift, n * sizeof(uint64_t)) == 0,
                  "PROT_READ + misaligned u64 b128");
        }
    }

    ::munmap(mem, mapBytes);
}

// ---------------------------------------------------------------------------
// 5. Real-World ClickHouse Workloads + Concatenated Multi-Stream Cursor Arena
// ---------------------------------------------------------------------------
void testClickHouseWorkloads(const BackendList& backends)
{
    std::printf("=== 5. ClickHouse Workloads (Granules 8191..65536 + Back-to-Back Arena) ===\n");
    SplitMix64 rng(0xC1C4005E26800001ull);

    // 5a. Large ClickHouse granule sizes: Zipfian postings (delta1) & jittered timestamps (delta0)
    const unsigned granuleSizes[] = {8191u, 8192u, 8193u, 65536u};
    for (unsigned n : granuleSizes)
    {
        auto* post32 = static_cast<uint32_t*>(std::malloc(n * sizeof(uint32_t)));
        auto* ts64 = static_cast<uint64_t*>(std::malloc(n * sizeof(uint64_t)));
        auto* dec32 = static_cast<uint32_t*>(std::malloc(n * sizeof(uint32_t)));
        auto* dec64 = static_cast<uint64_t*>(std::malloc(n * sizeof(uint64_t)));
        const size_t cap32 = abpfor::b128::maxCompressedSize<uint32_t>(n);
        const size_t cap64 = abpfor::b128::maxCompressedSize<uint64_t>(n);
        auto* enc32 = static_cast<uint8_t*>(std::malloc(cap32));
        auto* enc64 = static_cast<uint8_t*>(std::malloc(cap64));
        if (!post32 || !ts64 || !dec32 || !dec64 || !enc32 || !enc64) std::abort();

        // Zipfian posting list (bursts of consecutive row IDs + rare large gaps)
        uint32_t rowId = 1000u;
        uint64_t ts = 1700000000000ull;
        for (unsigned i = 0; i < n; ++i)
        {
            const uint64_t r = rng.next() % 1000u;
            uint32_t gap = (r < 700u) ? 0u : (r < 950u) ? static_cast<uint32_t>(rng.next() & 0x3Fu)
                                                        : static_cast<uint32_t>(rng.next() & 0xFFFFFu);
            rowId += gap + 1u;
            post32[i] = rowId;

            const uint64_t r2 = rng.next() % 1000u;
            uint64_t dt = (r2 < 800u) ? 0ull : (r2 < 985u) ? (rng.next() & 0xFFull) : (rng.next() & 0xFFFFFFFFull);
            ts += dt;
            ts64[i] = ts;
        }

        // Verify b256 & b128 streams across all backends + wire_ref on the 8193 granule
        const size_t w32 = abpfor::b256::encodeDelta1(post32, n, enc32, 1000u);
        check(w32 <= cap32, "granule u32 b256 maxCompressedSize");
        for (unsigned di = 0u; di < backends.count; ++di)
        {
            const size_t c = vtDecode<uint32_t, 256>(backends.items[di], 1u, 2u, enc32, n, dec32, 1000u);
            check(c == w32 && std::memcmp(dec32, post32, n * sizeof(uint32_t)) == 0, "granule u32 b256 delta1");
        }
        if (n <= 8193u)
        {
            check(abpfor::wire_ref::verifyWireMatchesInput<uint32_t, 256>(enc32, w32, 1u, 2u, post32, n, 1000u, dec32),
                  "granule u32 wire_ref");
        }

        const size_t w64 = abpfor::b128::encodeDelta0(ts64, n, enc64, 1700000000000ull);
        check(w64 <= cap64, "granule u64 b128 maxCompressedSize");
        for (unsigned di = 0u; di < backends.count; ++di)
        {
            const size_t c = vtDecode<uint64_t, 128>(backends.items[di], 1u, 1u, enc64, n, dec64, 1700000000000ull);
            check(c == w64 && std::memcmp(dec64, ts64, n * sizeof(uint64_t)) == 0, "granule u64 b128 delta0");
        }
        if (n <= 8193u)
        {
            check(abpfor::wire_ref::verifyWireMatchesInput<uint64_t, 128>(enc64, w64, 1u, 1u, ts64, n, 1700000000000ull,
                                                                          dec64),
                  "granule u64 wire_ref");
        }

        std::free(post32);
        std::free(ts64);
        std::free(dec32);
        std::free(dec64);
        std::free(enc32);
        std::free(enc64);
    }

    // 5b. Back-to-back concatenated multi-stream cursor-stepping arena (zero gap between streams!)
    //     Mirrors ClickHouse Map key_blocks storing many key posting lists tightly in one buffer.
    constexpr unsigned kNumStreams = 64u;
    unsigned lens[kNumStreams];
    unsigned modes[kNumStreams];
    uint32_t starts[kNumStreams];
    uint32_t* originals[kNumStreams];

    constexpr size_t kArenaCap = 1u << 20;
    auto* arena = static_cast<uint8_t*>(std::malloc(kArenaCap));
    if (!arena) std::abort();
    size_t writePos = 0;

    for (unsigned s = 0; s < kNumStreams; ++s)
    {
        const unsigned n = (s % 7u == 0u) ? 0u : (1u + static_cast<unsigned>(rng.next() % 700u));
        const unsigned mode = s % 3u;
        const uint32_t start = static_cast<uint32_t>(rng.next());
        lens[s] = n;
        modes[s] = mode;
        starts[s] = start;
        originals[s] = static_cast<uint32_t*>(std::malloc((n > 0u ? n : 1u) * sizeof(uint32_t)));
        if (!originals[s]) std::abort();

        makeTypedBlockDeltas<uint32_t>(originals[s], n, s % 6u, 9000u + s);
        applyDelta<uint32_t>(originals[s], n, mode, start);

        const size_t w = (mode == 0u) ? abpfor::b256::encode(originals[s], n, arena + writePos)
                       : (mode == 1u) ? abpfor::b256::encodeDelta0(originals[s], n, arena + writePos, start)
                                      : abpfor::b256::encodeDelta1(originals[s], n, arena + writePos, start);
        writePos += w;
        check(writePos < kArenaCap, "arena capacity");
    }

    // Copy tightly into an exact-sized malloc buffer (0 trailing bytes!) and decode cursor-by-cursor
    auto* tightArena = static_cast<uint8_t*>(std::malloc(writePos > 0u ? writePos : 1u));
    if (!tightArena) std::abort();
    std::memcpy(tightArena, arena, writePos);

    for (unsigned di = 0u; di < backends.count; ++di)
    {
        size_t readPos = 0;
        uint32_t out[705];
        for (unsigned s = 0; s < kNumStreams; ++s)
        {
            const size_t c =
                vtDecode<uint32_t, 256>(backends.items[di], 1u, modes[s], tightArena + readPos, lens[s], out, starts[s]);
            readPos += c;
            check(lens[s] == 0u || std::memcmp(out, originals[s], lens[s] * sizeof(uint32_t)) == 0,
                  "concatenated arena stream mismatch");
        }
        check(readPos == writePos, "concatenated arena exact end cursor");
    }

    for (unsigned s = 0; s < kNumStreams; ++s) std::free(originals[s]);
    std::free(tightArena);
    std::free(arena);
}

// ---------------------------------------------------------------------------
// 6. Golden Wire-Format Stability Digest (catches accidental on-disk format changes)
// ---------------------------------------------------------------------------
void testGoldenWireStability(const BackendList& backends)
{
    std::printf("=== 6. Golden Wire-Format Stability & Cross-ISA Digest ===\n");
    uint64_t digestPerBackend[4] = {};

    for (unsigned bi = 0u; bi < backends.count; ++bi)
    {
        uint64_t h = 14695981039346656037ull;
        auto mix = [&](const uint8_t* p, size_t n) {
            const uint64_t sub = fnv1a64(p, n);
            h ^= sub + 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2);
        };

        uint32_t u32[256];
        uint64_t u64[256];
        uint8_t enc[256 * 8u + 32u];

        for (unsigned k = 0; k < 6u; ++k)
        {
            for (unsigned mode = 0; mode < 3u; ++mode)
            {
                makeTypedBlockDeltas<uint32_t>(u32, 256u, k, 500u + k * 10u + mode);
                applyDelta<uint32_t>(u32, 256u, mode, 12345u);
                size_t sz = vtEncode<uint32_t, 128>(backends.items[bi], 0u, mode, u32, 128u, enc, 12345u);
                mix(enc, sz);
                sz = vtEncode<uint32_t, 256>(backends.items[bi], 0u, mode, u32, 256u, enc, 12345u);
                mix(enc, sz);
                sz = vtEncode<uint32_t, 256>(backends.items[bi], 2u, mode, u32, 37u, enc, 12345u);
                mix(enc, sz);

                makeTypedBlockDeltas<uint64_t>(u64, 256u, k, 600u + k * 10u + mode);
                applyDelta<uint64_t>(u64, 256u, mode, 9876543210ull);
                sz = vtEncode<uint64_t, 128>(backends.items[bi], 0u, mode, u64, 128u, enc, 9876543210ull);
                mix(enc, sz);
                sz = vtEncode<uint64_t, 256>(backends.items[bi], 0u, mode, u64, 256u, enc, 9876543210ull);
                mix(enc, sz);
                sz = vtEncode<uint64_t, 256>(backends.items[bi], 2u, mode, u64, 37u, enc, 9876543210ull);
                mix(enc, sz);
            }
        }
        digestPerBackend[bi] = h;
    }

    for (unsigned bi = 1u; bi < backends.count; ++bi)
    {
        check(digestPerBackend[bi] == digestPerBackend[0], "golden wire digest identical across all ISA backends");
    }
    // Pinned canonical wire digest for the 108-fixture matrix above (format v1 stability lock)
    constexpr uint64_t kExpectedGoldenDigest = 0xb20f19f47b259f62ull;
    std::printf("  canonical wire digest = 0x%016llx\n", static_cast<unsigned long long>(digestPerBackend[0]));
    check(digestPerBackend[0] == kExpectedGoldenDigest, "golden wire digest matches pinned format v1 snapshot");
}

// ---------------------------------------------------------------------------
// 7. Multi-Threaded Concurrency Stress (TSan verification of dispatch + codecs)
// ---------------------------------------------------------------------------
struct ConcArg
{
    unsigned tid;
    const uint8_t* sharedEnc32;
    size_t sharedEnc32Len;
    const uint32_t* sharedOrig32;
    unsigned sharedN;
    std::atomic<int>* errors;
};

void* concurrencyWorker(void* p)
{
    const auto* a = static_cast<const ConcArg*>(p);
    SplitMix64 rng(0x75A4000000000001ull + a->tid * 997ull);

    uint32_t in32[300], out32[300];
    uint64_t in64[300], out64[300];
    uint8_t enc[300 * 8u + 32u];

    for (unsigned iter = 0; iter < 400u; ++iter)
    {
        // Repeatedly probe runtime dispatch accessors concurrently
        const char* name = abpfor::activeBackendName();
        if (name == nullptr || name[0] == '\0') a->errors->fetch_add(1);
        (void)abpfor::detail::resolveActiveVTable();

        // Concurrent decode of shared read-only buffer
        const size_t sc = abpfor::b256::decodeDelta1(a->sharedEnc32, a->sharedN, out32, 77u);
        if (sc != a->sharedEnc32Len || std::memcmp(out32, a->sharedOrig32, a->sharedN * sizeof(uint32_t)) != 0)
            a->errors->fetch_add(1);

        // Private encode + decode across b128/b256 u32/u64 + raw bitops
        const unsigned n = 1u + static_cast<unsigned>(rng.next() % 299u);
        makeTypedBlockDeltas<uint32_t>(in32, n, iter % 6u, rng.next());
        const size_t w32 = abpfor::b128::encode(in32, n, enc);
        const size_t d32 = abpfor::b128::decode(enc, n, out32);
        if (d32 != w32 || std::memcmp(out32, in32, n * sizeof(uint32_t)) != 0) a->errors->fetch_add(1);

        makeTypedBlockDeltas<uint64_t>(in64, n, (iter + 2u) % 6u, rng.next());
        applyDelta<uint64_t>(in64, n, 2u, 42ull);
        const size_t w64 = abpfor::b256::encodeDelta1(in64, n, enc, 42ull);
        const size_t d64 = abpfor::b256::decodeDelta1(enc, n, out64, 42ull);
        if (d64 != w64 || std::memcmp(out64, in64, n * sizeof(uint64_t)) != 0) a->errors->fetch_add(1);
    }
    return nullptr;
}

void testMultiThreadConcurrency()
{
    std::printf("=== 7. Multi-Threaded Concurrency / TSan Stress (16 threads) ===\n");
    constexpr unsigned N = 293u;
    uint32_t sharedOrig[N];
    makeTypedBlockDeltas<uint32_t>(sharedOrig, N, kKindBitmap, 0x7777ull);
    applyDelta<uint32_t>(sharedOrig, N, 2u, 77u);
    uint8_t sharedEnc[N * 4u + 32u];
    const size_t sharedLen = abpfor::b256::encodeDelta1(sharedOrig, N, sharedEnc, 77u);

    std::atomic<int> errors{0};
    constexpr unsigned kThreads = 16u;
    pthread_t tids[kThreads];
    ConcArg args[kThreads];

    for (unsigned t = 0; t < kThreads; ++t)
    {
        args[t] = ConcArg{t, sharedEnc, sharedLen, sharedOrig, N, &errors};
        check(::pthread_create(&tids[t], nullptr, concurrencyWorker, &args[t]) == 0, "pthread_create");
    }
    for (unsigned t = 0; t < kThreads; ++t) ::pthread_join(tids[t], nullptr);
    check(errors.load() == 0, "multi-threaded concurrency zero errors");
}

// ---------------------------------------------------------------------------
// 8. Targeted Coverage Closure Edges (cost.h, endian.h, pack.h b=0, block.h)
// ---------------------------------------------------------------------------
void testCoverageClosureEdges(const BackendList& backends)
{
    std::printf("=== 8. Targeted Coverage Closure (cost.h, endian.h, pack b=0, block edges) ===\n");

    // 8a. cost.h: cnt[maxBits] == n (all elements distinct yet identical bitwidth) + non-8-multiple n
    {
        uint32_t v32[256];
        uint64_t v64[256];
        for (unsigned i = 0; i < 256u; ++i)
        {
            v32[i] = (1u << 15u) | i;            // every element has exact bitwidth 16, non-constant
            v64[i] = (uint64_t(1) << 44u) | i;   // every element has exact bitwidth 45, non-constant
        }
        verifyAllWithWireRef<uint32_t, 128>(backends, 0u, 0u, v32, 128u, 0u, "cost cnt[maxBits]==n u32 b128");
        verifyAllWithWireRef<uint32_t, 256>(backends, 0u, 0u, v32, 256u, 0u, "cost cnt[maxBits]==n u32 b256");
        verifyAllWithWireRef<uint64_t, 128>(backends, 0u, 0u, v64, 128u, 0ull, "cost cnt[maxBits]==n u64 b128");
        verifyAllWithWireRef<uint64_t, 256>(backends, 0u, 0u, v64, 256u, 0ull, "cost cnt[maxBits]==n u64 b256");

        // 3-arg optimalWidth with non-multiple-of-8 lengths (covers tail loop line 129 in cost.h)
        // Note: n==1 is a constant block (pbx == W+2); n>=2 distinct values with identical bitwidth hit cnt[maxBits]==n.
        const unsigned oddNs[] = {3u, 7u, 13u, 37u, 127u};
        for (unsigned n : oddNs)
        {
            unsigned pbx32 = 99u;
            const unsigned b32 = abpfor::optimalWidth(v32, n, &pbx32);
            check(b32 == 16u && pbx32 == 0u, "optimalWidth3 u32 odd n cnt[maxBits]==n");

            unsigned pbx64 = 99u;
            const unsigned b64 = abpfor::optimalWidth(v64, n, &pbx64);
            check(b64 == 45u && pbx64 == 0u, "optimalWidth3 u64 odd n cnt[maxBits]==n");
        }
        {
            unsigned pbx32 = 0u, pbx64 = 0u;
            check(abpfor::optimalWidth(v32, 1u, &pbx32) == 16u && pbx32 == 34u, "optimalWidth3 u32 n=1 constant");
            check(abpfor::optimalWidth(v64, 1u, &pbx64) == 45u && pbx64 == 66u, "optimalWidth3 u64 n=1 constant");
        }
    }

    // 8b. endian.h: bswap16 / bswap32 / bswap64
    {
        check(abpfor::detail::bswap16(0x1234u) == 0x3412u, "bswap16");
        check(abpfor::detail::bswap32(0x12345678u) == 0x78563412u, "bswap32");
        check(abpfor::detail::bswap64(0x0123456789ABCDEFull) == 0xEFCDAB8967452301ull, "bswap64");
    }

    // 8c. pack.h: explicit b == 0 for pack / unpack / unpack_delta on both u32 & u64
    {
        uint32_t z32[17] = {};
        uint32_t o32[17];
        uint8_t dummy[8] = {};
        check(abpfor::pack(z32, 17u, dummy, 0u) == dummy, "pack u32 b=0");
        std::memset(o32, 0xFF, sizeof(o32));
        check(abpfor::unpack(dummy, 17u, o32, 0u) == dummy, "unpack u32 b=0");
        for (unsigned i = 0; i < 17u; ++i) check(o32[i] == 0u, "unpack u32 b=0 zeroed");
        check(abpfor::unpack_delta(dummy, 17u, o32, 0u, 100u) == dummy, "unpack_delta u32 b=0");
        for (unsigned i = 0; i < 17u; ++i) check(o32[i] == 100u + i + 1u, "unpack_delta u32 b=0 ramp");

        uint64_t z64[17] = {};
        uint64_t o64[17];
        check(abpfor::pack(z64, 17u, dummy, 0u) == dummy, "pack u64 b=0");
        std::memset(o64, 0xFF, sizeof(o64));
        check(abpfor::unpack(dummy, 17u, o64, 0u) == dummy, "unpack u64 b=0");
        for (unsigned i = 0; i < 17u; ++i) check(o64[i] == 0ull, "unpack u64 b=0 zeroed");
        check(abpfor::unpack_delta(dummy, 17u, o64, 0u, 500ull) == dummy, "unpack_delta u64 b=0");
        for (unsigned i = 0; i < 17u; ++i) check(o64[i] == 500ull + i + 1ull, "unpack_delta u64 b=0 ramp");
    }

    // 8e. bits.h: 64-bit packedBytes large-n overflow regression (must not wrap 32-bit unsigned!)
    {
        check(abpfor::packedBytes(100000000ull, 64u) == 800000000ull, "packedBytes 100M x 64 no 32-bit overflow");
        check(abpfor::packedBytes(70000000ull, 63u) == 551250000ull, "packedBytes 70M x 63 no 32-bit overflow");
        check(abpfor::packedBytes(static_cast<size_t>(0xFFFFFFFFu), 64u) == static_cast<size_t>(0xFFFFFFFFu) * 8ull,
              "packedBytes UINT32_MAX x 64 exact");
        check(abpfor::b128::maxCompressedSize<uint64_t>(100000000ull) > 800000000ull,
              "b128::maxCompressedSize 100M u64");
        check(abpfor::b256::maxCompressedSize<uint64_t>(100000000ull) > 800000000ull,
              "b256::maxCompressedSize 100M u64");
    }

    // 8d. block.h: u64 constant tail with b=63 and b=64 (hits b >= hdr::kRaw)
    //     + u32 sparse tail with b=0 (baseBytes=0 < 7) & u32 sparse with b=0, pb=32 (hits pb >= 32)
    {
        uint64_t c63[37], c64[37];
        for (unsigned i = 0; i < 37u; ++i)
        {
            c63[i] = (uint64_t(1) << 62u) | 0x123456789ull; // bitwidth == 63 == kRaw
            c64[i] = (uint64_t(1) << 63u) | 0xFEDCBA987ull; // bitwidth == 64 > kRaw
        }
        verifyAllWithWireRef<uint64_t, 256>(backends, 2u, 0u, c63, 37u, 0ull, "u64 tail const b=63 -> kRaw");
        verifyAllWithWireRef<uint64_t, 256>(backends, 2u, 0u, c64, 37u, 0ull, "u64 tail const b=64 -> kRaw");

        // u32 sparse tail with base b=1 (baseBytes = ceil(60/8) = 8 >= 7) vs b=0 (baseBytes = 0 < 7)
        // and u32 sparse with pb=32 via b=0 + 1 outlier with bit 31 set
        uint32_t sp32[64];
        std::memset(sp32, 0, sizeof(sp32));
        sp32[10] = 0x80000001u;
        verifyAllWithWireRef<uint32_t, 256>(backends, 2u, 0u, sp32, 64u, 0u, "u32 sparse b=0 pb=32 tail");

        // u32 sparse tail with baseBytes >= 7 and pb=31 (fast fused 64-bit load path)
        for (unsigned i = 0; i < 64u; ++i) sp32[i] = i & 1u;
        sp32[17] = 0xFFFFFFFFu; // b=1, pb=31, baseBytes=8 >= 7
        verifyAllWithWireRef<uint32_t, 256>(backends, 2u, 0u, sp32, 64u, 0u, "u32 sparse b=1 pb=31 fast-path");
    }
}

void exportOrVerifyCrossArchWire(const char* path, bool isExport) noexcept
{
    FILE* f = std::fopen(path, isExport ? "wb" : "rb");
    check(f != nullptr, isExport ? "open cross-arch wire export file" : "open cross-arch wire verify file");
    if (f == nullptr) return;

    uint32_t u32[256], dec32[256];
    uint64_t u64[256], dec64[256];
    uint8_t enc[256 * 8u + 32u];
    const BackendList backends = getBackends();

    auto handleCase = [&](auto encodeFn, auto decodeFn, const auto* orig, auto* dec, unsigned n, const char* tag) {
        if (isExport)
        {
            const size_t sz = encodeFn(enc);
            const uint32_t sz32 = static_cast<uint32_t>(sz);
            check(std::fwrite(&sz32, 4u, 1u, f) == 1u, "write fixture len");
            check(sz == 0u || std::fwrite(enc, 1u, sz, f) == sz, "write fixture bytes");
        }
        else
        {
            uint32_t sz32 = 0u;
            check(std::fread(&sz32, 4u, 1u, f) == 1u, "read fixture len");
            check(sz32 <= sizeof(enc), "fixture len in bounds");
            check(sz32 == 0u || std::fread(enc, 1u, sz32, f) == sz32, "read fixture bytes");
            for (unsigned di = 0u; di < backends.count; ++di)
            {
                std::memset(dec, 0xCC, n * sizeof(orig[0]));
                const size_t c = decodeFn(backends.items[di], enc, dec);
                check(c == sz32 && std::memcmp(dec, orig, n * sizeof(orig[0])) == 0, tag);
            }
        }
    };

    for (unsigned k = 0; k < 6u; ++k)
    {
        for (unsigned mode = 0; mode < 3u; ++mode)
        {
            makeTypedBlockDeltas<uint32_t>(u32, 256u, k, 500u + k * 10u + mode);
            applyDelta<uint32_t>(u32, 256u, mode, 12345u);
            handleCase(
                [&](uint8_t* dst) {
                    return mode == 0u ? abpfor::b128::encodeBlock(u32, dst)
                         : mode == 1u ? abpfor::b128::encodeBlockDelta0(u32, dst, 12345u)
                                      : abpfor::b128::encodeBlockDelta1(u32, dst, 12345u);
                },
                [&](const abpfor::detail::BackendVTable* vt, const uint8_t* src, uint32_t* dst) {
                    return vtDecode<uint32_t, 128>(vt, 0u, mode, src, 128u, dst, 12345u);
                },
                u32, dec32, 128u, "cross-arch b128 u32");
            handleCase(
                [&](uint8_t* dst) {
                    return mode == 0u ? abpfor::b256::encodeBlock(u32, dst)
                         : mode == 1u ? abpfor::b256::encodeBlockDelta0(u32, dst, 12345u)
                                      : abpfor::b256::encodeBlockDelta1(u32, dst, 12345u);
                },
                [&](const abpfor::detail::BackendVTable* vt, const uint8_t* src, uint32_t* dst) {
                    return vtDecode<uint32_t, 256>(vt, 0u, mode, src, 256u, dst, 12345u);
                },
                u32, dec32, 256u, "cross-arch b256 u32");
            handleCase(
                [&](uint8_t* dst) {
                    return mode == 0u ? abpfor::b256::encodeTail(u32, 37u, dst)
                         : mode == 1u ? abpfor::b256::encodeTailDelta0(u32, 37u, dst, 12345u)
                                      : abpfor::b256::encodeTailDelta1(u32, 37u, dst, 12345u);
                },
                [&](const abpfor::detail::BackendVTable* vt, const uint8_t* src, uint32_t* dst) {
                    return vtDecode<uint32_t, 256>(vt, 2u, mode, src, 37u, dst, 12345u);
                },
                u32, dec32, 37u, "cross-arch tail u32");

            makeTypedBlockDeltas<uint64_t>(u64, 256u, k, 600u + k * 10u + mode);
            applyDelta<uint64_t>(u64, 256u, mode, 9876543210ull);
            handleCase(
                [&](uint8_t* dst) {
                    return mode == 0u ? abpfor::b128::encodeBlock(u64, dst)
                         : mode == 1u ? abpfor::b128::encodeBlockDelta0(u64, dst, 9876543210ull)
                                      : abpfor::b128::encodeBlockDelta1(u64, dst, 9876543210ull);
                },
                [&](const abpfor::detail::BackendVTable* vt, const uint8_t* src, uint64_t* dst) {
                    return vtDecode<uint64_t, 128>(vt, 0u, mode, src, 128u, dst, 9876543210ull);
                },
                u64, dec64, 128u, "cross-arch b128 u64");
            handleCase(
                [&](uint8_t* dst) {
                    return mode == 0u ? abpfor::b256::encodeBlock(u64, dst)
                         : mode == 1u ? abpfor::b256::encodeBlockDelta0(u64, dst, 9876543210ull)
                                      : abpfor::b256::encodeBlockDelta1(u64, dst, 9876543210ull);
                },
                [&](const abpfor::detail::BackendVTable* vt, const uint8_t* src, uint64_t* dst) {
                    return vtDecode<uint64_t, 256>(vt, 0u, mode, src, 256u, dst, 9876543210ull);
                },
                u64, dec64, 256u, "cross-arch b256 u64");
            handleCase(
                [&](uint8_t* dst) {
                    return mode == 0u ? abpfor::b256::encodeTail(u64, 37u, dst)
                         : mode == 1u ? abpfor::b256::encodeTailDelta0(u64, 37u, dst, 9876543210ull)
                                      : abpfor::b256::encodeTailDelta1(u64, 37u, dst, 9876543210ull);
                },
                [&](const abpfor::detail::BackendVTable* vt, const uint8_t* src, uint64_t* dst) {
                    return vtDecode<uint64_t, 256>(vt, 2u, mode, src, 37u, dst, 9876543210ull);
                },
                u64, dec64, 37u, "cross-arch tail u64");
        }
    }

    std::fclose(f);
    std::printf("cross-arch wire %s (%s): %s\n", isExport ? "EXPORT" : "VERIFY", abpfor::activeBackendName(), path);
}

} // namespace

int main(int argc, char** argv)
{
    if (argc == 3 && std::strcmp(argv[1], "--export-wire") == 0)
    {
        exportOrVerifyCrossArchWire(argv[2], true);
        return g_failures ? 1 : 0;
    }
    if (argc == 3 && std::strcmp(argv[1], "--verify-wire") == 0)
    {
        exportOrVerifyCrossArchWire(argv[2], false);
        return g_failures ? 1 : 0;
    }

    const BackendList backends = getBackends();
    std::printf("test_production_integrity: active=%s, backends=%u\n", abpfor::activeBackendName(), backends.count);

    testWalking1AndWalking0(backends);
    testAll36BlockTypeTransitions(backends);
    testRawPackDeterminism();
    testInputImmutabilityAndMisalignment(backends);
    testClickHouseWorkloads(backends);
    testGoldenWireStability(backends);
    testMultiThreadConcurrency();
    testCoverageClosureEdges(backends);

    if (g_failures > 0)
    {
        std::fprintf(stderr, "FAILED: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("ALL PRODUCTION INTEGRITY TESTS PASSED!\n");
    return 0;
}
