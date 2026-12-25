#pragma once

// Shared fuzzing / soaking oracle and adversarial distribution generators for abpfor.
//
// Deliberately avoids libstdc++ compiled-library calls (no <iostream>, <vector>,
// <random>) so this header runs cleanly under MemorySanitizer (MSan) without
// needing an MSan-instrumented C++ standard library, as well as ASan+UBSan,
// Release -O3 + hardware PROT_NONE guard pages, and llvm-cov replay.

#include "abpfor.h"
#include "core/bits.h"
#include "core/pack.h"
#include "detail/dispatch.h"
#include "isa/isa_kernels.h"
#include "../tests/wire_ref.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sys/mman.h>
#include <unistd.h>

namespace abpfor::fuzz
{

inline constexpr unsigned kMaxStreamN = 16384u;
inline constexpr unsigned kMaxAlignOff = 31u;
inline constexpr size_t kMaxEncodedBytes =
    abpfor::b128::maxCompressedSize<uint64_t>(kMaxStreamN) + 64u;

// Fast deterministic PRNG (SplitMix64) — header-only, MSan-clean.
struct Rng
{
    uint64_t state;

    explicit Rng(uint64_t seed) noexcept : state(seed) {}

    uint64_t nextU64() noexcept
    {
        uint64_t z = (state += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }

    uint32_t nextU32() noexcept { return static_cast<uint32_t>(nextU64()); }

    uint64_t range(uint64_t lo, uint64_t hi) noexcept
    {
        if (hi <= lo) return lo;
        const uint64_t span = hi - lo;
        if (span == ~uint64_t(0)) return nextU64();
        return lo + (nextU64() % (span + 1u));
    }
};

// Lightweight byte cursor over a libFuzzer buffer (falls back to SplitMix64 once bytes run out).
struct ByteCursor
{
    const uint8_t* data;
    size_t size;
    size_t pos = 0;
    Rng fallback;

    ByteCursor(const uint8_t* p, size_t sz) noexcept : data(p), size(sz), fallback(hashInit(p, sz)) {}

    static uint64_t hashInit(const uint8_t* p, size_t sz) noexcept
    {
        uint64_t h = 0x243F6A8885A308D3ull ^ static_cast<uint64_t>(sz);
        const size_t lim = sz < 32u ? sz : 32u;
        for (size_t i = 0; i < lim; ++i)
        {
            h ^= static_cast<uint64_t>(p[i]) + 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2);
        }
        return h;
    }

    uint8_t nextU8() noexcept
    {
        if (pos < size) return data[pos++];
        return static_cast<uint8_t>(fallback.nextU64());
    }

    uint32_t nextU32() noexcept
    {
        if (pos + 4u <= size)
        {
            uint32_t v;
            std::memcpy(&v, data + pos, 4u);
            pos += 4u;
            return v;
        }
        return fallback.nextU32();
    }

    uint64_t nextU64() noexcept
    {
        if (pos + 8u <= size)
        {
            uint64_t v;
            std::memcpy(&v, data + pos, 8u);
            pos += 8u;
            return v;
        }
        return fallback.nextU64();
    }

    unsigned range(unsigned lo, unsigned hi) noexcept
    {
        if (hi <= lo) return lo;
        const unsigned span = hi - lo + 1u;
        if (span <= 256u) return lo + (static_cast<unsigned>(nextU8()) % span);
        return lo + (nextU32() % span);
    }

    size_t remaining() const noexcept { return pos < size ? (size - pos) : 0u; }
};

// Reusable double-ended hardware PROT_NONE guard-page pool (zero mmap syscalls per test case).
//   [PROT_NONE leading page][RW usable pages ...][PROT_NONE trailing page]
// Supports:
//   - endAligned(sz):  buffer ends at the exact byte before the trailing PROT_NONE page (0-byte over-read/write slack)
//   - startAligned():  buffer starts at the exact byte after the leading PROT_NONE page (0-byte under-read/write slack)
struct GuardPool
{
    uint8_t* mapping = nullptr;
    size_t mapBytes = 0;
    size_t pageSize = 0;
    size_t rwBytes = 0;

    explicit GuardPool(size_t minRwBytes = 16384u) noexcept
    {
        const long ps = ::sysconf(_SC_PAGESIZE);
        pageSize = ps > 0 ? static_cast<size_t>(ps) : 4096u;
        const size_t rwPages = (minRwBytes + pageSize - 1u) / pageSize;
        rwBytes = rwPages * pageSize;
        mapBytes = (rwPages + 2u) * pageSize;

        void* p = ::mmap(nullptr, mapBytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED)
        {
            std::fprintf(stderr, "abpfor fuzz: mmap(%zu) failed\n", mapBytes);
            std::abort();
        }
        mapping = static_cast<uint8_t*>(p);
        if (::mprotect(mapping, pageSize, PROT_NONE) != 0 ||
            ::mprotect(mapping + pageSize + rwBytes, pageSize, PROT_NONE) != 0)
        {
            std::fprintf(stderr, "abpfor fuzz: mprotect(PROT_NONE) failed\n");
            std::abort();
        }
    }

    ~GuardPool() noexcept
    {
        if (mapping != nullptr) ::munmap(mapping, mapBytes);
    }

    GuardPool(const GuardPool&) = delete;
    GuardPool& operator=(const GuardPool&) = delete;

    uint8_t* startAligned() const noexcept { return mapping + pageSize; }

    uint8_t* endAligned(size_t sz) const noexcept
    {
        if (sz > rwBytes)
        {
            std::fprintf(stderr, "abpfor fuzz: requested %zu > GuardPool rwBytes %zu\n", sz, rwBytes);
            std::abort();
        }
        return mapping + pageSize + rwBytes - sz;
    }
};

struct BackendList
{
    const abpfor::detail::BackendVTable* items[4];
    unsigned count = 0;
};

inline BackendList availableBackends() noexcept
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

[[noreturn]] inline void failOracle(const char* msg, const char* backendA, const char* backendB,
                                    unsigned typeBits, unsigned bs, unsigned apiKind, unsigned mode,
                                    unsigned n, uint64_t extraA = 0, uint64_t extraB = 0) noexcept
{
    std::fprintf(stderr,
                 "\n[ABPFOR FUZZ FAILURE] %s\n"
                 "  backends: %s vs %s\n"
                 "  type=u%u bs=%u api=%u mode=%u n=%u extra=(%llu, %llu)\n",
                 msg, backendA ? backendA : "-", backendB ? backendB : "-",
                 typeBits, bs, apiKind, mode, n,
                 static_cast<unsigned long long>(extraA),
                 static_cast<unsigned long long>(extraB));
    std::abort();
}

// Fill `n` raw delta/plain values of type T using one of 11 adversarial distributions.
template <typename T>
inline void fillBlockPattern(T* dst, unsigned n, unsigned dist, unsigned b, unsigned pb,
                             unsigned outlierPct, unsigned clusterMode, ByteCursor& cur) noexcept
{
    if (n == 0u) return;
    constexpr unsigned W = sizeof(T) * 8u;
    if (b > W) b = W;
    if (b + pb > W) pb = W - b;
    const T baseMask = abpfor::mask<T>(b);
    const T fullMask = abpfor::mask<T>(b + pb);

    switch (dist % 14u)
    {
        case 0: // Uniform exact width b
            for (unsigned i = 0; i < n; ++i) dst[i] = static_cast<T>(cur.fallback.nextU64()) & baseMask;
            if (n > 0u && b > 0u) dst[cur.range(0u, n - 1u)] |= (T(1) << (b - 1u));
            break;

        case 1: // Boundary bit patterns for width b
        {
            const T pats[8] = {
                T(0),
                T(1) & baseMask,
                baseMask,
                b > 0u ? static_cast<T>(T(1) << (b - 1u)) : T(0),
                b > 1u ? static_cast<T>((T(1) << (b - 1u)) - T(1)) : T(0),
                static_cast<T>(0x5555555555555555ull) & baseMask,
                static_cast<T>(0xAAAAAAAAAAAAAAAAull) & baseMask,
                static_cast<T>(cur.nextU64()) & baseMask,
            };
            for (unsigned i = 0; i < n; ++i)
            {
                dst[i] = pats[cur.fallback.nextU64() & 7u];
            }
            break;
        }

        case 2: // Sparse outliers (1..min(n, 32)) with controlled placement + full pb range (incl. u64 pb>=58, b=0)
        {
            for (unsigned i = 0; i < n; ++i) dst[i] = static_cast<T>(cur.fallback.nextU64()) & baseMask;
            const unsigned maxOc = n < 32u ? n : 32u;
            const unsigned oc = cur.range(1u, maxOc);
            const unsigned effPb = (pb == 0u && b < W) ? cur.range(1u, W - b) : pb;
            const T outMask = abpfor::mask<T>(b + effPb);
            const T hiBit = (b + effPb > 0u) ? (T(1) << (b + effPb - 1u)) : T(0);

            for (unsigned k = 0; k < oc; ++k)
            {
                unsigned pos = 0u;
                if (clusterMode == 0u) pos = k % n;                         // leading cluster
                else if (clusterMode == 1u) pos = n - 1u - (k % n);         // trailing cluster
                else if (clusterMode == 2u) pos = ((k * 31u) + 31u) % n;    // straddling 32/64 lane boundaries
                else pos = static_cast<unsigned>(cur.fallback.nextU64() % n);
                dst[pos] = (static_cast<T>(cur.fallback.nextU64()) & outMask) | hiBit;
            }
            break;
        }

        case 3: // Bitmap / cost-crossover outlier density (5%..95%)
        {
            const unsigned pct = outlierPct < 5u ? 5u : (outlierPct > 95u ? 95u : outlierPct);
            const unsigned effPb = (pb == 0u && b < W) ? cur.range(1u, W - b) : pb;
            const T outMask = abpfor::mask<T>(b + effPb);
            const T hiBit = (b + effPb > 0u) ? (T(1) << (b + effPb - 1u)) : T(0);
            for (unsigned i = 0; i < n; ++i)
            {
                if ((cur.fallback.nextU64() % 100u) < pct)
                    dst[i] = (static_cast<T>(cur.fallback.nextU64()) & outMask) | hiBit;
                else
                    dst[i] = static_cast<T>(cur.fallback.nextU64()) & baseMask;
            }
            break;
        }

        case 4: // Constant (kSpecial / kAllZero) covering every byte width 0..sizeof(T)
        {
            T val = T(0);
            if (b > 0u)
            {
                val = static_cast<T>(cur.nextU64()) & baseMask;
                if (clusterMode & 1u) val |= (T(1) << (b - 1u));
            }
            for (unsigned i = 0; i < n; ++i) dst[i] = val;
            break;
        }

        case 5: // Raw / near-raw full-width values
        {
            const unsigned w = (clusterMode & 1u) ? W : (W - 1u);
            const T m = abpfor::mask<T>(w);
            for (unsigned i = 0; i < n; ++i) dst[i] = static_cast<T>(cur.fallback.nextU64()) & m;
            if (n > 0u) dst[0] |= (T(1) << (w - 1u));
            break;
        }

        case 6: // Zero runs + sudden large spikes (great for delta0/delta1 & sparse residuals)
        {
            const T spikeMask = fullMask ? fullMask : ~T(0);
            for (unsigned i = 0; i < n; ++i)
            {
                const uint64_t r = cur.fallback.nextU64() % 16u;
                dst[i] = (r == 0u) ? (static_cast<T>(cur.fallback.nextU64()) & spikeMask) : T(0);
            }
            break;
        }

        case 7: // Walking single bit across positions & widths
        {
            for (unsigned i = 0; i < n; ++i) dst[i] = T(0);
            if (n > 0u && b > 0u)
            {
                const unsigned pos = cur.range(0u, n - 1u);
                const unsigned bit = cur.range(0u, b - 1u);
                dst[pos] = T(1) << bit;
                if (n > 1u) dst[(pos + 1u) % n] = baseMask;
            }
            break;
        }

        case 8: // Alternating high/low across interleaved SIMD lanes (4-way / 8-way)
        {
            const unsigned effPb = (pb == 0u && b < W) ? cur.range(1u, W - b) : pb;
            const T outMask = abpfor::mask<T>(b + effPb);
            const unsigned laneMask = (clusterMode & 1u) ? 7u : 3u;
            const unsigned hotLane = cur.range(0u, laneMask);
            for (unsigned i = 0; i < n; ++i)
            {
                if ((i & laneMask) == hotLane)
                    dst[i] = static_cast<T>(cur.fallback.nextU64()) & outMask;
                else
                    dst[i] = static_cast<T>(cur.fallback.nextU64()) & baseMask;
            }
            break;
        }

        case 9: // Extreme wrap/sign values (~T(0), ~T(0)-1, 1<<(W-1), 0, 1)
        {
            const T ext[6] = {T(0), T(1), static_cast<T>(T(1) << (W - 1u)),
                              static_cast<T>((T(1) << (W - 1u)) - T(1)), static_cast<T>(~T(0) - T(1)), ~T(0)};
            for (unsigned i = 0; i < n; ++i) dst[i] = ext[cur.fallback.nextU64() % 6u];
            break;
        }

        case 10: // SameExactBitWidth: all distinct values in [2^(b-1), 2^b - 1] (hits cost.h cnt[maxBits]==n)
        {
            const T hi = (b > 0u) ? static_cast<T>(T(1) << (b - 1u)) : T(0);
            for (unsigned i = 0; i < n; ++i)
                dst[i] = static_cast<T>((static_cast<T>(cur.fallback.nextU64()) & baseMask) | hi);
            if (n > 1u && b > 1u) dst[0] ^= T(1); // ensure non-constant
            break;
        }

        case 11: // Walking-0: all elements = baseMask, clear single bits to detect missing mask / cross-lane bleed
        {
            for (unsigned i = 0; i < n; ++i) dst[i] = baseMask;
            if (b > 0u)
            {
                const unsigned flips = cur.range(1u, n < 4u ? n : 4u);
                for (unsigned f = 0; f < flips; ++f)
                {
                    const unsigned pos = cur.range(0u, n - 1u);
                    const unsigned bit = cur.range(0u, b - 1u);
                    dst[pos] &= static_cast<T>(~(T(1) << bit));
                }
            }
            break;
        }

        case 12: // ClickHouse Zipfian posting / timestamp bursts (75% zero, 20% small base, 5% large spikes)
        {
            const T spikeMask = fullMask ? fullMask : ~T(0);
            for (unsigned i = 0; i < n; ++i)
            {
                const uint64_t r = cur.fallback.nextU64() % 100u;
                if (r < 75u) dst[i] = T(0);
                else if (r < 95u) dst[i] = static_cast<T>(cur.fallback.nextU64()) & baseMask;
                else dst[i] = static_cast<T>(cur.fallback.nextU64()) & spikeMask;
            }
            break;
        }

        default: // Direct fuzzer bytes masked to width b (lets libFuzzer mutate element values directly)
        {
            for (unsigned i = 0; i < n; ++i)
            {
                T v = T(0);
                if constexpr (sizeof(T) == 4) v = cur.nextU32();
                else v = cur.nextU64();
                dst[i] = v & baseMask;
            }
            break;
        }
    }
}

// Apply up to 16 surgical single-element mutations driven directly by remaining raw fuzzer bytes.
// Allows coverage-guided libFuzzer to fine-tune individual elements/lanes/outlier positions
// without scrambling the base PRNG distribution.
template <typename T>
inline void applySurgicalFuzzOverlays(T* dst, unsigned n, ByteCursor& cur) noexcept
{
    if (n == 0u || cur.remaining() < 3u) return;
    constexpr unsigned W = sizeof(T) * 8u;
    unsigned edits = 0u;
    while (cur.remaining() >= 3u && edits < 16u)
    {
        const unsigned op = cur.nextU8();
        const unsigned idx = (static_cast<unsigned>(cur.nextU8()) + ((op & 0xC0u) << 2)) % n;
        const unsigned arg = cur.nextU8();
        switch (op & 7u)
        {
            case 0u: // Flip a single bit at any bit position 0..W-1
                dst[idx] ^= static_cast<T>(T(1) << (arg % W));
                break;
            case 1u: // Set to 0
                dst[idx] = T(0);
                break;
            case 2u: // Set to ~0 or ~0 - 1
                dst[idx] = (arg & 1u) ? ~T(0) : static_cast<T>(~T(0) - T(1));
                break;
            case 3u: // Set to exact width boundary mask
                dst[idx] = abpfor::mask<T>(arg % (W + 1u));
                break;
            case 4u: // Copy neighbor (localized constant run)
                dst[idx] = dst[(idx + n - 1u) % n];
                break;
            case 5u: // Single walking-1 bit
                dst[idx] = static_cast<T>(T(1) << (arg % W));
                break;
            case 6u: // XOR with direct fuzzer word
                if constexpr (sizeof(T) == 4) dst[idx] ^= cur.nextU32();
                else dst[idx] ^= cur.nextU64();
                break;
            default: // Replace with direct fuzzer word masked to width arg % (W + 1)
            {
                T v = T(0);
                if constexpr (sizeof(T) == 4) v = cur.nextU32();
                else v = cur.nextU64();
                dst[idx] = v & abpfor::mask<T>(arg % (W + 1u));
                break;
            }
        }
        ++edits;
    }
}

// Convert generated delta array into monotonic / wrapping input values according to `mode`:
//   mode 0 = plain (unchanged)
//   mode 1 = delta0 (out[i] = acc + d[i], acc = out[i])
//   mode 2 = delta1 (out[i] = acc + d[i] + 1, acc = out[i])
template <typename T>
inline void applyDeltaMode(T* data, unsigned n, unsigned mode, T start) noexcept
{
    if (mode == 0u) return;
    T acc = start;
    if (mode == 1u)
    {
        for (unsigned i = 0; i < n; ++i)
        {
            acc = static_cast<T>(acc + data[i]);
            data[i] = acc;
        }
    }
    else
    {
        for (unsigned i = 0; i < n; ++i)
        {
            acc = static_cast<T>(acc + data[i] + T(1));
            data[i] = acc;
        }
    }
}

// Dispatch helpers for BackendVTable
template <typename T, unsigned BS>
inline size_t callVTableEncode(const abpfor::detail::BackendVTable* vt, unsigned apiKind, unsigned mode,
                               const T* in, unsigned n, uint8_t* out, T start) noexcept
{
    // apiKind: 0 = Block (n == BS), 1 = Stream (any n), 2 = Tail (1 <= n < BS)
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
inline size_t callVTableDecode(const abpfor::detail::BackendVTable* vt, unsigned apiKind, unsigned mode,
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

template <typename T, unsigned BS>
inline size_t callPublicEncode(unsigned apiKind, unsigned mode, const T* in, unsigned n, uint8_t* out, T start) noexcept
{
    if constexpr (BS == 128)
    {
        if (apiKind == 0u)
            return mode == 0u ? abpfor::b128::encodeBlock(in, out)
                 : mode == 1u ? abpfor::b128::encodeBlockDelta0(in, out, start)
                              : abpfor::b128::encodeBlockDelta1(in, out, start);
        if (apiKind == 1u)
            return mode == 0u ? abpfor::b128::encode(in, n, out)
                 : mode == 1u ? abpfor::b128::encodeDelta0(in, n, out, start)
                              : abpfor::b128::encodeDelta1(in, n, out, start);
        return mode == 0u ? abpfor::b128::encodeTail(in, n, out)
             : mode == 1u ? abpfor::b128::encodeTailDelta0(in, n, out, start)
                          : abpfor::b128::encodeTailDelta1(in, n, out, start);
    }
    else
    {
        if (apiKind == 0u)
            return mode == 0u ? abpfor::b256::encodeBlock(in, out)
                 : mode == 1u ? abpfor::b256::encodeBlockDelta0(in, out, start)
                              : abpfor::b256::encodeBlockDelta1(in, out, start);
        if (apiKind == 1u)
            return mode == 0u ? abpfor::b256::encode(in, n, out)
                 : mode == 1u ? abpfor::b256::encodeDelta0(in, n, out, start)
                              : abpfor::b256::encodeDelta1(in, n, out, start);
        return mode == 0u ? abpfor::b256::encodeTail(in, n, out)
             : mode == 1u ? abpfor::b256::encodeTailDelta0(in, n, out, start)
                          : abpfor::b256::encodeTailDelta1(in, n, out, start);
    }
}

template <typename T, unsigned BS>
inline size_t callPublicDecode(unsigned apiKind, unsigned mode, const uint8_t* in, unsigned n, T* out, T start) noexcept
{
    if constexpr (BS == 128)
    {
        if (apiKind == 0u)
            return mode == 0u ? abpfor::b128::decodeBlock(in, out)
                 : mode == 1u ? abpfor::b128::decodeBlockDelta0(in, out, start)
                              : abpfor::b128::decodeBlockDelta1(in, out, start);
        if (apiKind == 1u)
            return mode == 0u ? abpfor::b128::decode(in, n, out)
                 : mode == 1u ? abpfor::b128::decodeDelta0(in, n, out, start)
                              : abpfor::b128::decodeDelta1(in, n, out, start);
        return mode == 0u ? abpfor::b128::decodeTail(in, n, out)
             : mode == 1u ? abpfor::b128::decodeTailDelta0(in, n, out, start)
                          : abpfor::b128::decodeTailDelta1(in, n, out, start);
    }
    else
    {
        if (apiKind == 0u)
            return mode == 0u ? abpfor::b256::decodeBlock(in, out)
                 : mode == 1u ? abpfor::b256::decodeBlockDelta0(in, out, start)
                              : abpfor::b256::decodeBlockDelta1(in, out, start);
        if (apiKind == 1u)
            return mode == 0u ? abpfor::b256::decode(in, n, out)
                 : mode == 1u ? abpfor::b256::decodeDelta0(in, n, out, start)
                              : abpfor::b256::decodeDelta1(in, n, out, start);
        return mode == 0u ? abpfor::b256::decodeTail(in, n, out)
             : mode == 1u ? abpfor::b256::decodeTailDelta0(in, n, out, start)
                          : abpfor::b256::decodeTailDelta1(in, n, out, start);
    }
}

// Thread-local scratch workspace (avoids per-iteration mmap/munmap churn while placing
// ALL THREE buffers — input, compressed stream, and decoded output — against double-ended
// hardware PROT_NONE guard pages, plus exact-sized malloc for ASan/MSan).
struct Scratch
{
    GuardPool guard{kMaxEncodedBytes + 4096u};
    GuardPool inGuard{kMaxStreamN * sizeof(uint64_t) + 4096u};
    GuardPool outGuard{kMaxStreamN * sizeof(uint64_t) + 4096u};
    uint8_t encRef[kMaxEncodedBytes + 64u];
    uint8_t encAlt[kMaxEncodedBytes + 64u];
    uint64_t outBuf[kMaxStreamN + 16u];
    uint64_t inBuf[kMaxStreamN + 16u];
};

// Verify one high-level block/stream/tail testcase across ALL ISA backends + public API,
// with:
//   1. maxCompressedSize upper bound
//   2. bit-for-bit wire equivalence across all ISA backends (scalar == sse42 == avx2 / neon)
//   3. 0x00 vs 0xFF output prefill determinism
//   4. independent bit-by-bit wire_ref verification (zero trailing garbage bits + spec compliance)
//   5. TRIPLE-BUFFER 0-slack hardware PROT_NONE guard pages (trailing AND leading on in, enc, AND out!)
//      Note: when n == 0, tailIn/tailGuarded/tailOut point directly into PROT_NONE, proving zero deref.
//   6. exact-sized heap allocations on in, enc, and out (ASan byte redzones + MSan uninit-output check)
template <typename T, unsigned BS>
inline void verifyCodecCase(Scratch& sc, const BackendList& backends, unsigned apiKind, unsigned mode,
                            const T* input, unsigned n, T start, unsigned alignOff) noexcept
{
    constexpr unsigned W = sizeof(T) * 8u;
    const size_t maxCap = (BS == 128) ? abpfor::b128::maxCompressedSize<T>(n)
                                      : abpfor::b256::maxCompressedSize<T>(n);
    const unsigned off = alignOff & kMaxAlignOff;
    const size_t inBytes = static_cast<size_t>(n) * sizeof(T);

    // Prepare trailing-guarded input copy (exact natural alignment for T)
    T* tailIn = reinterpret_cast<T*>(sc.inGuard.endAligned(inBytes));
    if (inBytes > 0u) std::memcpy(tailIn, input, inBytes);

    // Reference encode on backend 0 (scalar) from trailing-guarded input into misaligned 0x00-prefilled buffer
    uint8_t* refOut = sc.encRef + off;
    std::memset(refOut, 0x00, maxCap);
    const size_t refSz = callVTableEncode<T, BS>(backends.items[0], apiKind, mode, tailIn, n, refOut, start);
    if (refSz > maxCap)
    {
        failOracle("encode size exceeded maxCompressedSize", backends.items[0]->name, nullptr,
                   W, BS, apiKind, mode, n, refSz, maxCap);
    }
    if (inBytes > 0u && std::memcmp(tailIn, input, inBytes) != 0)
    {
        failOracle("encode mutated input buffer", backends.items[0]->name, nullptr, W, BS, apiKind, mode, n);
    }

    // Encode with every other backend (from trailing-guarded input) and assert bit-for-bit wire equivalence
    for (unsigned bi = 1u; bi < backends.count; ++bi)
    {
        uint8_t* altOut = sc.encAlt + ((off + bi * 3u) & kMaxAlignOff);
        const size_t altSz = callVTableEncode<T, BS>(backends.items[bi], apiKind, mode, tailIn, n, altOut, start);
        if (altSz != refSz)
        {
            failOracle("cross-ISA wire size mismatch", backends.items[0]->name, backends.items[bi]->name,
                       W, BS, apiKind, mode, n, refSz, altSz);
        }
        if (refSz > 0u && std::memcmp(refOut, altOut, refSz) != 0)
        {
            failOracle("cross-ISA wire bytes mismatch", backends.items[0]->name, backends.items[bi]->name,
                       W, BS, apiKind, mode, n, refSz, altSz);
        }
        if (inBytes > 0u && std::memcmp(tailIn, input, inBytes) != 0)
        {
            failOracle("encode mutated input buffer", backends.items[bi]->name, nullptr, W, BS, apiKind, mode, n);
        }
    }

    // Public API encode equivalence + 0x00 vs 0xFF determinism check (from trailing-guarded input)
    {
        uint8_t* pubOut = sc.encAlt + ((off + 7u) & kMaxAlignOff);
        std::memset(pubOut, 0xFF, maxCap);
        const size_t pubSz = callPublicEncode<T, BS>(apiKind, mode, tailIn, n, pubOut, start);
        if (pubSz != refSz || (refSz > 0u && std::memcmp(refOut, pubOut, refSz) != 0))
        {
            failOracle("public API encode wire mismatch vs scalar (or 0xFF non-determinism)",
                       backends.items[0]->name, abpfor::activeBackendName(), W, BS, apiKind, mode, n, refSz, pubSz);
        }
    }

    // Canary-guarded scratch output buffer (for wire_ref + belt-and-suspenders check)
    constexpr T kCanary = static_cast<T>(0xA55AA55A5AA55AA5ull);
    T* rawOut = reinterpret_cast<T*>(sc.outBuf);
    rawOut[0] = kCanary;
    T* canaryOut = rawOut + 1;
    canaryOut[n] = kCanary;

    // Independent bit-by-bit wire reference oracle (always runs for n <= 256, 1/4 sampled for 257..1024,
    // and 1/16 sampled for multi-thousand ClickHouse granules to keep throughput high).
    if (n <= 256u || (n <= 1024u && (alignOff & 3u) == 0u) || (alignOff & 15u) == 0u)
    {
        if (!abpfor::wire_ref::verifyWireMatchesInput<T, BS>(refOut, refSz, apiKind, mode, input, n, start, canaryOut))
        {
            failOracle("independent wire_ref decode failed (spec violation or trailing garbage bits)",
                       backends.items[0]->name, "wire_ref", W, BS, apiKind, mode, n, refSz, 0u);
        }
    }

    // 1. Hardware 0-slack TRAILING guard pages on ALL THREE buffers (tailIn -> tailGuarded -> tailOut)
    uint8_t* tailGuarded = sc.guard.endAligned(refSz);
    T* tailOut = reinterpret_cast<T*>(sc.outGuard.endAligned(inBytes));
    for (unsigned bi = 0u; bi < backends.count; ++bi)
    {
        const size_t gEncSz =
            callVTableEncode<T, BS>(backends.items[bi], apiKind, mode, tailIn, n, tailGuarded, start);
        if (gEncSz != refSz || (refSz > 0u && std::memcmp(tailGuarded, refOut, refSz) != 0))
        {
            failOracle("zero-slack trailing-guard re-encode mismatch", backends.items[bi]->name, backends.items[0]->name,
                       W, BS, apiKind, mode, n, gEncSz, refSz);
        }

        // Decode with every backend from tailGuarded into tailOut (0-byte read AND write slack!)
        for (unsigned di = 0u; di < backends.count; ++di)
        {
            if (inBytes > 0u) std::memset(tailOut, 0xCC, inBytes);
            const size_t decSz =
                callVTableDecode<T, BS>(backends.items[di], apiKind, mode, tailGuarded, n, tailOut, start);
            if (decSz != refSz)
            {
                failOracle("zero-slack trailing-guard decode consumed != encoded",
                           backends.items[bi]->name, backends.items[di]->name, W, BS, apiKind, mode, n, decSz, refSz);
            }
            if (inBytes > 0u && std::memcmp(tailOut, input, inBytes) != 0)
            {
                failOracle("cross-ISA roundtrip value mismatch",
                           backends.items[bi]->name, backends.items[di]->name, W, BS, apiKind, mode, n);
            }
        }
    }

    // 2. Hardware 0-slack LEADING guard pages on ALL THREE buffers (headIn -> headGuarded -> headOut)
    //    Proves zero negative-offset under-read or under-write on input, compressed, and output buffers!
    T* headIn = reinterpret_cast<T*>(sc.inGuard.startAligned());
    if (inBytes > 0u) std::memcpy(headIn, input, inBytes);
    uint8_t* headGuarded = sc.guard.startAligned();
    T* headOut = reinterpret_cast<T*>(sc.outGuard.startAligned());
    for (unsigned bi = 0u; bi < backends.count; ++bi)
    {
        const size_t hEncSz =
            callVTableEncode<T, BS>(backends.items[bi], apiKind, mode, headIn, n, headGuarded, start);
        if (hEncSz != refSz || (refSz > 0u && std::memcmp(headGuarded, refOut, refSz) != 0))
        {
            failOracle("leading-guard encode failure", backends.items[bi]->name, nullptr,
                       W, BS, apiKind, mode, n, hEncSz, refSz);
        }
    }
    for (unsigned di = 0u; di < backends.count; ++di)
    {
        if (inBytes > 0u) std::memset(headOut, 0x5A, inBytes);
        const size_t decSz =
            callVTableDecode<T, BS>(backends.items[di], apiKind, mode, headGuarded, n, headOut, start);
        if (decSz != refSz || (inBytes > 0u && std::memcmp(headOut, input, inBytes) != 0))
        {
            failOracle("leading-guard decode failure", backends.items[di]->name, nullptr,
                       W, BS, apiKind, mode, n, decSz, refSz);
        }
    }

    // 3. Exact-sized heap allocations via malloc on ALL THREE buffers (ASan exact byte redzones + MSan uninit check!)
    {
        T* heapIn = (inBytes > 0u) ? static_cast<T*>(std::malloc(inBytes)) : tailIn;
        uint8_t* heapEnc = (refSz > 0u) ? static_cast<uint8_t*>(std::malloc(refSz)) : tailGuarded;
        T* heapOut = (inBytes > 0u) ? static_cast<T*>(std::malloc(inBytes)) : tailOut;
        if (heapIn == nullptr || heapEnc == nullptr || heapOut == nullptr) std::abort();
        if (inBytes > 0u) std::memcpy(heapIn, input, inBytes);

        // Deliberately leave heapEnc & heapOut UNINITIALIZED before calling encode/decode
        // so MSan immediately catches any read of uninitialized output/scratch memory!
        const size_t hEncSz = callPublicEncode<T, BS>(apiKind, mode, heapIn, n, heapEnc, start);
        if (hEncSz != refSz || (refSz > 0u && std::memcmp(heapEnc, refOut, refSz) != 0))
        {
            failOracle("exact-heap public encode mismatch", abpfor::activeBackendName(), nullptr,
                       W, BS, apiKind, mode, n, hEncSz, refSz);
        }
        const size_t hDecSz = callPublicDecode<T, BS>(apiKind, mode, heapEnc, n, heapOut, start);
        if (hDecSz != refSz || (inBytes > 0u && std::memcmp(heapOut, input, inBytes) != 0))
        {
            failOracle("exact-heap public decode mismatch", abpfor::activeBackendName(), nullptr,
                       W, BS, apiKind, mode, n, hDecSz, refSz);
        }
        if (inBytes > 0u) std::free(heapIn);
        if (refSz > 0u) std::free(heapEnc);
        if (inBytes > 0u) std::free(heapOut);
    }
}

// Verify raw bitops (pack / unpack / unpack_delta for u32 & u64) across active, scalar, and AVX2 tables
// with triple-buffer leading & trailing 0-slack PROT_NONE guard pages, 0x00 vs 0xFF determinism,
// independent wire_ref::decodeSequentialBits (incl. zero trailing garbage bits), and exact-heap MSan/ASan buffers.
template <typename T>
inline void verifyRawBitopsCase(Scratch& sc, unsigned b, unsigned n, const T* values, T start) noexcept
{
    constexpr unsigned W = sizeof(T) * 8u;
    if (b > W) b = W;
    if (n > kMaxStreamN) n = kMaxStreamN;

    const size_t exactSz = abpfor::packedBytes(n, b);
    const size_t inBytes = static_cast<size_t>(n) * sizeof(T);

    // Phase 1: TRAILING guard pages on all three buffers (tailIn -> tailP -> tailOut)
    T* tailIn = reinterpret_cast<T*>(sc.inGuard.endAligned(inBytes));
    if (inBytes > 0u) std::memcpy(tailIn, values, inBytes);

    uint8_t* tailP = sc.guard.endAligned(exactSz);
    T* tailOut = reinterpret_cast<T*>(sc.outGuard.endAligned(inBytes));

    if (exactSz > 0u) std::memset(tailP, 0x00, exactSz);
    uint8_t* endP = abpfor::pack(tailIn, n, tailP, b);
    if (static_cast<size_t>(endP - tailP) != exactSz)
    {
        failOracle("raw pack active size mismatch", abpfor::activeBackendName(), nullptr,
                   W, 0u, 3u, b, n, static_cast<size_t>(endP - tailP), exactSz);
    }
    if (inBytes > 0u && std::memcmp(tailIn, values, inBytes) != 0)
    {
        failOracle("raw pack mutated input buffer", abpfor::activeBackendName(), nullptr, W, 0u, 3u, b, n);
    }
    if (exactSz > 0u) std::memcpy(sc.encRef, tailP, exactSz);

    // Independent wire_ref check (verifies bit layout AND zero unused trailing high bits!)
    {
        size_t refConsumed = 0;
        if (inBytes > 0u) std::memset(tailOut, 0xAA, inBytes);
        if (!abpfor::wire_ref::decodeSequentialBits<T>(tailP, exactSz, n, b, tailOut, refConsumed) ||
            refConsumed != exactSz || (inBytes > 0u && std::memcmp(tailOut, values, inBytes) != 0))
        {
            failOracle("raw pack independent wire_ref / zero-trailing-bits failure", abpfor::activeBackendName(),
                       "wire_ref", W, 0u, 3u, b, n, refConsumed, exactSz);
        }
    }

    // Active trailing-guard unpack & unpack_delta
    {
        if (inBytes > 0u) std::memset(tailOut, 0xCC, inBytes);
        const uint8_t* r = abpfor::unpack(tailP, n, tailOut, b);
        if (static_cast<size_t>(r - tailP) != exactSz ||
            (inBytes > 0u && std::memcmp(tailOut, values, inBytes) != 0))
        {
            failOracle("raw unpack active trailing zero-slack failure", abpfor::activeBackendName(), nullptr,
                       W, 0u, 3u, b, n, static_cast<size_t>(r - tailP), exactSz);
        }

        if (inBytes > 0u) std::memset(tailOut, 0x55, inBytes);
        const uint8_t* rd = abpfor::unpack_delta(tailP, n, tailOut, b, start);
        if (static_cast<size_t>(rd - tailP) != exactSz)
        {
            failOracle("raw unpack_delta active trailing zero-slack consumed failure", abpfor::activeBackendName(), nullptr,
                       W, 0u, 4u, b, n, static_cast<size_t>(rd - tailP), exactSz);
        }
        T acc = start;
        for (unsigned i = 0; i < n; ++i)
        {
            acc = static_cast<T>(acc + values[i] + T(1));
            if (tailOut[i] != acc)
            {
                failOracle("raw unpack_delta active value mismatch", abpfor::activeBackendName(), nullptr,
                           W, 0u, 4u, b, n, i, acc);
            }
        }
    }

    // Direct baseline scalar table vs active/AVX2 wire & value equivalence (with triple trailing 0-slack guard!)
    if (b > 0u)
    {
        if constexpr (sizeof(T) == 4)
        {
            if (exactSz > 0u) std::memset(sc.encAlt, 0xFF, exactSz);
            uint8_t* sEnd = abpfor::detail::bitops::pack32_table_scalar[b](tailIn, n, sc.encAlt);
            if (static_cast<size_t>(sEnd - sc.encAlt) != exactSz ||
                (exactSz > 0u && std::memcmp(sc.encAlt, sc.encRef, exactSz) != 0))
            {
                failOracle("raw pack32 scalar vs active wire mismatch", "scalar", abpfor::activeBackendName(),
                           W, 0u, 3u, b, n);
            }

            if (inBytes > 0u) std::memset(tailOut, 0xEE, inBytes);
            const uint8_t* su = abpfor::detail::bitops::unpack32_table_scalar[b](tailP, n, tailOut);
            if (static_cast<size_t>(su - tailP) != exactSz || (inBytes > 0u && std::memcmp(tailOut, values, inBytes) != 0))
            {
                failOracle("raw unpack32 scalar zero-slack failure", "scalar", nullptr, W, 0u, 3u, b, n);
            }

            if (inBytes > 0u) std::memset(tailOut, 0xEE, inBytes);
            const uint8_t* sdu = abpfor::detail::bitops::unpack32_delta_table_scalar[b](tailP, n, tailOut, start);
            if (static_cast<size_t>(sdu - tailP) != exactSz)
            {
                failOracle("raw unpack32_delta scalar consumed failure", "scalar", nullptr, W, 0u, 4u, b, n);
            }
            T acc = start;
            for (unsigned i = 0; i < n; ++i)
            {
                acc = static_cast<T>(acc + values[i] + T(1));
                if (tailOut[i] != acc)
                    failOracle("raw unpack32_delta scalar value mismatch", "scalar", nullptr, W, 0u, 4u, b, n, i, acc);
            }
        }
        else
        {
            if (inBytes > 0u) std::memset(tailOut, 0xEE, inBytes);
            const uint8_t* sdu = abpfor::detail::bitops::unpack_delta64_table_scalar[b](tailP, n, tailOut, start);
            if (static_cast<size_t>(sdu - tailP) != exactSz)
            {
                failOracle("raw unpack_delta64 scalar consumed failure", "scalar", nullptr, W, 0u, 4u, b, n);
            }
            T acc = start;
            for (unsigned i = 0; i < n; ++i)
            {
                acc = static_cast<T>(acc + values[i] + T(1));
                if (tailOut[i] != acc)
                    failOracle("raw unpack_delta64 scalar value mismatch", "scalar", nullptr, W, 0u, 4u, b, n, i, acc);
            }
        }
    }

    // Phase 2: LEADING guard pages on all three buffers (headIn -> headP -> headOut) + 0xFF determinism
    {
        T* headIn = reinterpret_cast<T*>(sc.inGuard.startAligned());
        if (inBytes > 0u) std::memcpy(headIn, values, inBytes);
        uint8_t* headP = sc.guard.startAligned();
        T* headOut = reinterpret_cast<T*>(sc.outGuard.startAligned());

        if (exactSz > 0u) std::memset(headP, 0xFF, exactSz);
        uint8_t* headEndP = abpfor::pack(headIn, n, headP, b);
        if (static_cast<size_t>(headEndP - headP) != exactSz ||
            (exactSz > 0u && std::memcmp(headP, sc.encRef, exactSz) != 0))
        {
            failOracle("raw pack leading-guard or 0x00/0xFF determinism failure", abpfor::activeBackendName(), nullptr,
                       W, 0u, 3u, b, n, static_cast<size_t>(headEndP - headP), exactSz);
        }

        if (inBytes > 0u) std::memset(headOut, 0xCC, inBytes);
        const uint8_t* r = abpfor::unpack(headP, n, headOut, b);
        if (static_cast<size_t>(r - headP) != exactSz ||
            (inBytes > 0u && std::memcmp(headOut, values, inBytes) != 0))
        {
            failOracle("raw unpack active leading zero-slack failure", abpfor::activeBackendName(), nullptr,
                       W, 0u, 3u, b, n, static_cast<size_t>(r - headP), exactSz);
        }

        if (inBytes > 0u) std::memset(headOut, 0x55, inBytes);
        const uint8_t* rd = abpfor::unpack_delta(headP, n, headOut, b, start);
        if (static_cast<size_t>(rd - headP) != exactSz)
        {
            failOracle("raw unpack_delta active leading zero-slack consumed failure", abpfor::activeBackendName(), nullptr,
                       W, 0u, 4u, b, n, static_cast<size_t>(rd - headP), exactSz);
        }
        T acc = start;
        for (unsigned i = 0; i < n; ++i)
        {
            acc = static_cast<T>(acc + values[i] + T(1));
            if (headOut[i] != acc)
                failOracle("raw unpack_delta leading value mismatch", abpfor::activeBackendName(), nullptr,
                           W, 0u, 4u, b, n, i, acc);
        }
    }

    // 4. Exact-sized malloc on ALL THREE buffers (uninitialized output for MSan + exact byte redzones for ASan)
    {
        T* hIn = (inBytes > 0u) ? static_cast<T*>(std::malloc(inBytes)) : tailIn;
        uint8_t* hEnc = (exactSz > 0u) ? static_cast<uint8_t*>(std::malloc(exactSz)) : tailP;
        T* hOut = (inBytes > 0u) ? static_cast<T*>(std::malloc(inBytes)) : tailOut;
        if (hIn == nullptr || hEnc == nullptr || hOut == nullptr) std::abort();
        if (inBytes > 0u) std::memcpy(hIn, values, inBytes);

        uint8_t* he = abpfor::pack(hIn, n, hEnc, b);
        if (static_cast<size_t>(he - hEnc) != exactSz)
            failOracle("exact-heap raw pack size mismatch", abpfor::activeBackendName(), nullptr, W, 0u, 3u, b, n);
        const uint8_t* hu = abpfor::unpack(hEnc, n, hOut, b);
        if (static_cast<size_t>(hu - hEnc) != exactSz || (inBytes > 0u && std::memcmp(hOut, values, inBytes) != 0))
            failOracle("exact-heap raw unpack mismatch", abpfor::activeBackendName(), nullptr, W, 0u, 3u, b, n);
        if (inBytes > 0u) std::free(hIn);
        if (exactSz > 0u) std::free(hEnc);
        if (inBytes > 0u) std::free(hOut);
    }
}

// Verify back-to-back concatenated multi-stream cursor stepping (0-byte inter-stream gap),
// mirroring ClickHouse Map key_blocks storing multiple key posting lists tightly in one arena.
template <typename T, unsigned BS>
inline void verifyConcatenatedArenaCase(Scratch& sc, const BackendList& backends, ByteCursor& cur) noexcept
{
    constexpr unsigned W = sizeof(T) * 8u;
    constexpr unsigned kMaxStreams = 10u;
    const unsigned numStreams = cur.range(2u, kMaxStreams);

    unsigned lens[kMaxStreams];
    unsigned modes[kMaxStreams];
    unsigned offsets[kMaxStreams];
    T starts[kMaxStreams];

    auto* allIn = reinterpret_cast<T*>(sc.inBuf);
    unsigned totalElems = 0u;

    for (unsigned s = 0u; s < numStreams; ++s)
    {
        const unsigned remain = kMaxStreamN - totalElems;
        if (remain == 0u)
        {
            lens[s] = 0u;
            modes[s] = 0u;
            offsets[s] = totalElems;
            starts[s] = T(0);
            continue;
        }
        const unsigned capN = remain < (2u * BS + 64u) ? remain : (2u * BS + 64u);
        const uint8_t nb = cur.nextU8() % 6u;
        unsigned sn = 0u;
        if (nb == 0u) sn = 0u;
        else if (nb == 1u) sn = 1u;
        else if (nb == 2u) sn = cur.range(1u, capN < (BS - 1u) ? capN : (BS - 1u));
        else if (nb == 3u) sn = capN >= BS ? BS : capN;
        else sn = cur.range(1u, capN);

        const unsigned smode = cur.nextU8() % 3u;
        const unsigned sdist = cur.nextU8();
        const unsigned sb = cur.range(0u, W);
        const unsigned spb = cur.range(0u, W - sb);
        const T sstart = (cur.nextU8() & 1u) ? static_cast<T>(~T(0) - T(s * 7u)) : static_cast<T>(cur.nextU64());

        offsets[s] = totalElems;
        lens[s] = sn;
        modes[s] = smode;
        starts[s] = sstart;

        fillBlockPattern<T>(allIn + totalElems, sn, sdist, sb, spb, cur.range(1u, 95u), cur.nextU8() & 3u, cur);
        applySurgicalFuzzOverlays<T>(allIn + totalElems, sn, cur);
        applyDeltaMode<T>(allIn + totalElems, sn, smode, sstart);
        totalElems += sn;
    }

    // Encode all streams back-to-back with backend 0 (scalar)
    size_t refTotalBytes = 0u;
    for (unsigned s = 0u; s < numStreams; ++s)
    {
        refTotalBytes += callVTableEncode<T, BS>(backends.items[0], 1u, modes[s],
                                                 allIn + offsets[s], lens[s],
                                                 sc.encRef + refTotalBytes, starts[s]);
    }
    if (refTotalBytes > kMaxEncodedBytes)
    {
        failOracle("concatenated arena exceeded kMaxEncodedBytes", backends.items[0]->name, nullptr,
                   W, BS, 5u, 0u, totalElems, refTotalBytes, kMaxEncodedBytes);
    }

    // Every other ISA backend must produce the exact same concatenated arena bytes
    for (unsigned bi = 1u; bi < backends.count; ++bi)
    {
        size_t altTotalBytes = 0u;
        for (unsigned s = 0u; s < numStreams; ++s)
        {
            altTotalBytes += callVTableEncode<T, BS>(backends.items[bi], 1u, modes[s],
                                                     allIn + offsets[s], lens[s],
                                                     sc.encAlt + altTotalBytes, starts[s]);
        }
        if (altTotalBytes != refTotalBytes ||
            (refTotalBytes > 0u && std::memcmp(sc.encRef, sc.encAlt, refTotalBytes) != 0))
        {
            failOracle("concatenated arena cross-ISA wire mismatch", backends.items[0]->name, backends.items[bi]->name,
                       W, BS, 5u, 0u, totalElems, refTotalBytes, altTotalBytes);
        }
    }

    // Copy tightly into BOTH trailing-guarded AND leading-guarded PROT_NONE arenas (0-byte slack!)
    // and cursor-step decode every stream across ALL ISA backends.
    uint8_t* tailArena = sc.guard.endAligned(refTotalBytes);
    if (refTotalBytes > 0u) std::memcpy(tailArena, sc.encRef, refTotalBytes);
    for (unsigned di = 0u; di < backends.count; ++di)
    {
        size_t rpos = 0u;
        for (unsigned s = 0u; s < numStreams; ++s)
        {
            const size_t sBytes = static_cast<size_t>(lens[s]) * sizeof(T);
            T* outSlice = reinterpret_cast<T*>(sc.outGuard.endAligned(sBytes));
            if (sBytes > 0u) std::memset(outSlice, 0xCC, sBytes);
            rpos += callVTableDecode<T, BS>(backends.items[di], 1u, modes[s],
                                            tailArena + rpos, lens[s], outSlice, starts[s]);
            if (sBytes > 0u && std::memcmp(outSlice, allIn + offsets[s], sBytes) != 0)
            {
                failOracle("concatenated arena trailing-guard decode mismatch", backends.items[di]->name, nullptr,
                           W, BS, 5u, modes[s], lens[s], s, rpos);
            }
        }
        if (rpos != refTotalBytes)
        {
            failOracle("concatenated arena trailing-guard end cursor mismatch", backends.items[di]->name, nullptr,
                       W, BS, 5u, 0u, totalElems, rpos, refTotalBytes);
        }
    }

    uint8_t* headArena = sc.guard.startAligned();
    if (refTotalBytes > 0u) std::memcpy(headArena, sc.encRef, refTotalBytes);
    for (unsigned di = 0u; di < backends.count; ++di)
    {
        size_t rpos = 0u;
        for (unsigned s = 0u; s < numStreams; ++s)
        {
            const size_t sBytes = static_cast<size_t>(lens[s]) * sizeof(T);
            T* outSlice = reinterpret_cast<T*>(sc.outGuard.startAligned());
            if (sBytes > 0u) std::memset(outSlice, 0x5A, sBytes);
            rpos += callVTableDecode<T, BS>(backends.items[di], 1u, modes[s],
                                            headArena + rpos, lens[s], outSlice, starts[s]);
            if (sBytes > 0u && std::memcmp(outSlice, allIn + offsets[s], sBytes) != 0)
            {
                failOracle("concatenated arena leading-guard decode mismatch", backends.items[di]->name, nullptr,
                           W, BS, 5u, modes[s], lens[s], s, rpos);
            }
        }
        if (rpos != refTotalBytes)
        {
            failOracle("concatenated arena leading-guard end cursor mismatch", backends.items[di]->name, nullptr,
                       W, BS, 5u, 0u, totalElems, rpos, refTotalBytes);
        }
    }
}

// Drive one complete structured fuzz testcase from raw bytes (used by BOTH libFuzzer and soak driver!).
// Optional wireFile mode:
//   wireMode == 0: normal full oracle verification (fuzz/soak)
//   wireMode == 1: export active-backend wire bytes for cross-architecture verification
//   wireMode == 2: read foreign-architecture wire bytes, decode on ALL local backends, and assert byte-identity!
inline void runOneStructuredCase(Scratch& sc, const BackendList& backends, const uint8_t* data, size_t size,
                                 int wireMode = 0, FILE* wireFile = nullptr) noexcept
{
    ByteCursor cur(data, size);

    const uint8_t tag = cur.nextU8();
    const bool isU64 = (tag & 1u) != 0u;
    const bool isB256 = (tag & 2u) != 0u;
    const unsigned kind = (tag >> 2) & 3u; // 0=Block, 1=Stream, 2=Tail, 3=RawBitops
    const unsigned mode = ((tag >> 4) & 3u) % 3u; // 0=plain, 1=delta0, 2=delta1
    const bool heterogeneous = (tag & 0x40u) != 0u;
    const bool concatArena = (wireMode == 0) && (kind == 1u) && ((tag & 0x80u) != 0u) && ((cur.fallback.nextU64() & 3u) == 0u);

    if (concatArena)
    {
        if (!isU64)
        {
            if (isB256) verifyConcatenatedArenaCase<uint32_t, 256>(sc, backends, cur);
            else verifyConcatenatedArenaCase<uint32_t, 128>(sc, backends, cur);
        }
        else
        {
            if (isB256) verifyConcatenatedArenaCase<uint64_t, 256>(sc, backends, cur);
            else verifyConcatenatedArenaCase<uint64_t, 128>(sc, backends, cur);
        }
        return;
    }

    const unsigned bs = isB256 ? 256u : 128u;
    const unsigned W = isU64 ? 64u : 32u;

    const unsigned dist = cur.nextU8();
    const unsigned b = cur.range(0u, W);
    const unsigned pb = cur.range(0u, W - b);
    const unsigned outlierPct = cur.range(1u, 99u);
    const unsigned clusterMode = cur.nextU8() & 3u;
    const unsigned alignOff = cur.nextU8() & kMaxAlignOff;

    unsigned n = bs;
    if (kind == 0u)
    {
        n = bs;
    }
    else if (kind == 2u)
    {
        // Tail requires 1 <= n < bs
        n = cur.range(1u, bs - 1u);
    }
    else if (kind == 1u)
    {
        // Stream: bias toward small/boundary sizes + occasional ClickHouse granule sizes (4095..16384)
        const uint8_t bucket = cur.nextU8() % 32u;
        if (bucket < 4u) n = 0u;
        else if (bucket < 8u) n = 1u;
        else if (bucket < 12u) n = cur.range(2u, bs - 1u);
        else if (bucket < 16u) n = bs;
        else if (bucket < 20u) n = bs + cur.range(1u, 15u);
        else if (bucket < 24u) n = 2u * bs + cur.range(0u, bs - 1u);
        else if (bucket < 31u) n = cur.range(1u, 1024u);
        else
        {
            // Real ClickHouse granule sizes (keep rare ~3% of streams so throughput stays high)
            const unsigned granules[6] = {4095u, 4096u, 8191u, 8192u, 8193u, kMaxStreamN};
            n = granules[cur.nextU8() % 6u];
        }
    }
    else
    {
        // Raw bitops: 0..256 (focus on 1..128 + 129..256)
        const uint8_t bucket = cur.nextU8() % 4u;
        if (bucket == 0u) n = cur.range(0u, 33u);
        else if (bucket == 1u) n = cur.range(34u, 128u);
        else n = cur.range(129u, 256u);
    }

    // Choose interesting start carry (0, near-max wrap-around, or random)
    const uint8_t startSel = cur.nextU8() & 3u;
    uint64_t start64 = 0ull;
    if (startSel == 0u) start64 = 0ull;
    else if (startSel == 1u) start64 = isU64 ? (~uint64_t(0) - cur.range(0u, 16u)) : (uint64_t(~uint32_t(0) - cur.range(0u, 16u)));
    else if (startSel == 2u) start64 = isU64 ? (uint64_t(1) << 63) : (uint64_t(1) << 31);
    else start64 = cur.nextU64();

    auto handleWireExchange = [&](auto encodeFn, auto decodeAllFn, size_t maxSz) {
        if (wireMode == 1)
        {
            const size_t sz = encodeFn(sc.encRef);
            const uint32_t sz32 = static_cast<uint32_t>(sz);
            if (std::fwrite(&sz32, 4u, 1u, wireFile) != 1u ||
                (sz > 0u && std::fwrite(sc.encRef, 1u, sz, wireFile) != sz))
                failOracle("wire export fwrite failed", abpfor::activeBackendName(), nullptr, W, bs, kind, mode, n);
        }
        else
        {
            uint32_t foreignSz = 0u;
            if (std::fread(&foreignSz, 4u, 1u, wireFile) != 1u || foreignSz > maxSz ||
                (foreignSz > 0u && std::fread(sc.encRef, 1u, foreignSz, wireFile) != foreignSz))
                failOracle("wire verify fread failed", abpfor::activeBackendName(), nullptr, W, bs, kind, mode, n);
            // 1. Re-encode locally and assert byte-for-byte wire identity with foreign architecture!
            const size_t localSz = encodeFn(sc.encAlt);
            if (localSz != foreignSz || (foreignSz > 0u && std::memcmp(sc.encRef, sc.encAlt, foreignSz) != 0))
                failOracle("CROSS-ARCH RANDOM CORPUS WIRE MISMATCH", abpfor::activeBackendName(), "foreign_arch",
                           W, bs, kind, mode, n, localSz, foreignSz);
            // 2. Decode foreign architecture's compressed bytes on EVERY local ISA backend!
            decodeAllFn(sc.encRef, foreignSz);
        }
    };

    if (!isU64)
    {
        auto* in = reinterpret_cast<uint32_t*>(sc.inBuf);
        const uint32_t start32 = static_cast<uint32_t>(start64);

        if (kind == 3u)
        {
            fillBlockPattern<uint32_t>(in, n, dist, b, 0u, outlierPct, clusterMode, cur);
            applySurgicalFuzzOverlays<uint32_t>(in, n, cur);
            const uint32_t m = abpfor::mask<uint32_t>(b);
            for (unsigned i = 0; i < n; ++i) in[i] &= m;
            if (wireMode == 0)
            {
                verifyRawBitopsCase<uint32_t>(sc, b, n, in, start32);
            }
            else
            {
                handleWireExchange(
                    [&](uint8_t* dst) { return static_cast<size_t>(abpfor::pack(in, n, dst, b) - dst); },
                    [&](const uint8_t* src, size_t sz) {
                        auto* out = reinterpret_cast<uint32_t*>(sc.outBuf);
                        const uint8_t* e = abpfor::unpack(src, n, out, b);
                        if (static_cast<size_t>(e - src) != sz ||
                            (n > 0u && std::memcmp(out, in, n * sizeof(uint32_t)) != 0))
                            failOracle("cross-arch raw pack32 decode mismatch", abpfor::activeBackendName(), "foreign",
                                       32u, 0u, 3u, b, n);
                    },
                    kMaxEncodedBytes);
            }
            return;
        }

        if (heterogeneous && n > bs)
        {
            for (unsigned pos = 0u; pos < n;)
            {
                const unsigned chunk = (n - pos >= bs) ? bs : (n - pos);
                const unsigned subDist = cur.nextU8();
                const unsigned subB = cur.range(0u, 32u);
                const unsigned subPb = cur.range(0u, 32u - subB);
                fillBlockPattern<uint32_t>(in + pos, chunk, subDist, subB, subPb,
                                           cur.range(1u, 95u), cur.nextU8() & 3u, cur);
                pos += chunk;
            }
        }
        else
        {
            fillBlockPattern<uint32_t>(in, n, dist, b, pb, outlierPct, clusterMode, cur);
        }
        applySurgicalFuzzOverlays<uint32_t>(in, n, cur);
        applyDeltaMode<uint32_t>(in, n, mode, start32);

        if (wireMode == 0)
        {
            if (isB256)
                verifyCodecCase<uint32_t, 256>(sc, backends, kind, mode, in, n, start32, alignOff);
            else
                verifyCodecCase<uint32_t, 128>(sc, backends, kind, mode, in, n, start32, alignOff);
        }
        else if (isB256)
        {
            handleWireExchange(
                [&](uint8_t* dst) { return callPublicEncode<uint32_t, 256>(kind, mode, in, n, dst, start32); },
                [&](const uint8_t* src, size_t sz) {
                    auto* out = reinterpret_cast<uint32_t*>(sc.outBuf);
                    for (unsigned di = 0u; di < backends.count; ++di)
                    {
                        const size_t c = callVTableDecode<uint32_t, 256>(backends.items[di], kind, mode, src, n, out, start32);
                        if (c != sz || (n > 0u && std::memcmp(out, in, n * sizeof(uint32_t)) != 0))
                            failOracle("cross-arch b256 u32 decode mismatch", backends.items[di]->name, "foreign",
                                       32u, 256u, kind, mode, n, c, sz);
                    }
                },
                kMaxEncodedBytes);
        }
        else
        {
            handleWireExchange(
                [&](uint8_t* dst) { return callPublicEncode<uint32_t, 128>(kind, mode, in, n, dst, start32); },
                [&](const uint8_t* src, size_t sz) {
                    auto* out = reinterpret_cast<uint32_t*>(sc.outBuf);
                    for (unsigned di = 0u; di < backends.count; ++di)
                    {
                        const size_t c = callVTableDecode<uint32_t, 128>(backends.items[di], kind, mode, src, n, out, start32);
                        if (c != sz || (n > 0u && std::memcmp(out, in, n * sizeof(uint32_t)) != 0))
                            failOracle("cross-arch b128 u32 decode mismatch", backends.items[di]->name, "foreign",
                                       32u, 128u, kind, mode, n, c, sz);
                    }
                },
                kMaxEncodedBytes);
        }
    }
    else
    {
        auto* in = sc.inBuf;

        if (kind == 3u)
        {
            fillBlockPattern<uint64_t>(in, n, dist, b, 0u, outlierPct, clusterMode, cur);
            applySurgicalFuzzOverlays<uint64_t>(in, n, cur);
            const uint64_t m = abpfor::mask<uint64_t>(b);
            for (unsigned i = 0; i < n; ++i) in[i] &= m;
            if (wireMode == 0)
            {
                verifyRawBitopsCase<uint64_t>(sc, b, n, in, start64);
            }
            else
            {
                handleWireExchange(
                    [&](uint8_t* dst) { return static_cast<size_t>(abpfor::pack(in, n, dst, b) - dst); },
                    [&](const uint8_t* src, size_t sz) {
                        auto* out = sc.outBuf;
                        const uint8_t* e = abpfor::unpack(src, n, out, b);
                        if (static_cast<size_t>(e - src) != sz ||
                            (n > 0u && std::memcmp(out, in, n * sizeof(uint64_t)) != 0))
                            failOracle("cross-arch raw pack64 decode mismatch", abpfor::activeBackendName(), "foreign",
                                       64u, 0u, 3u, b, n);
                    },
                    kMaxEncodedBytes);
            }
            return;
        }

        if (heterogeneous && n > bs)
        {
            for (unsigned pos = 0u; pos < n;)
            {
                const unsigned chunk = (n - pos >= bs) ? bs : (n - pos);
                const unsigned subDist = cur.nextU8();
                const unsigned subB = cur.range(0u, 64u);
                const unsigned subPb = cur.range(0u, 64u - subB);
                fillBlockPattern<uint64_t>(in + pos, chunk, subDist, subB, subPb,
                                           cur.range(1u, 95u), cur.nextU8() & 3u, cur);
                pos += chunk;
            }
        }
        else
        {
            fillBlockPattern<uint64_t>(in, n, dist, b, pb, outlierPct, clusterMode, cur);
        }
        applySurgicalFuzzOverlays<uint64_t>(in, n, cur);
        applyDeltaMode<uint64_t>(in, n, mode, start64);

        if (wireMode == 0)
        {
            if (isB256)
                verifyCodecCase<uint64_t, 256>(sc, backends, kind, mode, in, n, start64, alignOff);
            else
                verifyCodecCase<uint64_t, 128>(sc, backends, kind, mode, in, n, start64, alignOff);
        }
        else if (isB256)
        {
            handleWireExchange(
                [&](uint8_t* dst) { return callPublicEncode<uint64_t, 256>(kind, mode, in, n, dst, start64); },
                [&](const uint8_t* src, size_t sz) {
                    auto* out = sc.outBuf;
                    for (unsigned di = 0u; di < backends.count; ++di)
                    {
                        const size_t c = callVTableDecode<uint64_t, 256>(backends.items[di], kind, mode, src, n, out, start64);
                        if (c != sz || (n > 0u && std::memcmp(out, in, n * sizeof(uint64_t)) != 0))
                            failOracle("cross-arch b256 u64 decode mismatch", backends.items[di]->name, "foreign",
                                       64u, 256u, kind, mode, n, c, sz);
                    }
                },
                kMaxEncodedBytes);
        }
        else
        {
            handleWireExchange(
                [&](uint8_t* dst) { return callPublicEncode<uint64_t, 128>(kind, mode, in, n, dst, start64); },
                [&](const uint8_t* src, size_t sz) {
                    auto* out = sc.outBuf;
                    for (unsigned di = 0u; di < backends.count; ++di)
                    {
                        const size_t c = callVTableDecode<uint64_t, 128>(backends.items[di], kind, mode, src, n, out, start64);
                        if (c != sz || (n > 0u && std::memcmp(out, in, n * sizeof(uint64_t)) != 0))
                            failOracle("cross-arch b128 u64 decode mismatch", backends.items[di]->name, "foreign",
                                       64u, 128u, kind, mode, n, c, sz);
                    }
                },
                kMaxEncodedBytes);
        }
    }
}

// Fast deterministic exhaustive sweep covering corners random fuzzing can take hours to reach:
//   - Every bit width b=0..32 (u32) & b=0..64 (u64) on b128 & b256 across all modes (plain/delta0/delta1)
//   - Walking-1 single-bit outlier at key positions (0, 1, 31, 32, 63, 64, 127, 128, 255)
//   - All sparse/bitmap outlier counts oc in {1, 2, 3, 7, 8, 15, 16, 24, 31, 32, 48, 64, 128, 255}
//   - All constant byte widths (0..sizeof(T)) and kRaw
//   - All raw bitops widths b=0..W x representative lengths
inline uint64_t runExhaustiveSweep(Scratch& sc, const BackendList& backends) noexcept
{
    uint64_t cases = 0;

    // 1. Exhaustive u32 width sweep + walking outliers on b128 & b256 x all 3 delta modes
    {
        uint32_t data[256];
        Rng rng(0x123456789ABCDEF0ull);
        for (unsigned b = 0u; b <= 32u; ++b)
        {
            const uint32_t m = abpfor::mask<uint32_t>(b);
            for (unsigned mode = 0u; mode < 3u; ++mode)
            {
                const uint32_t start = (mode == 0u) ? 0u : (0xFFFFFFF0u + b);
                for (unsigned i = 0; i < 256u; ++i) data[i] = rng.nextU32() & m;
                if (b > 0u) data[b & 127u] |= (1u << (b - 1u));
                applyDeltaMode<uint32_t>(data, 256u, mode, start);
                verifyCodecCase<uint32_t, 128>(sc, backends, 0u, mode, data, 128u, start, b);
                verifyCodecCase<uint32_t, 256>(sc, backends, 0u, mode, data, 256u, start, b + 1u);
                cases += 2u;

                // Constant block at exact width b
                const uint32_t cv = b == 0u ? 0u : ((rng.nextU32() & m) | (1u << (b - 1u)));
                for (unsigned i = 0; i < 256u; ++i) data[i] = cv;
                applyDeltaMode<uint32_t>(data, 256u, mode, start);
                verifyCodecCase<uint32_t, 128>(sc, backends, 0u, mode, data, 128u, start, b);
                verifyCodecCase<uint32_t, 256>(sc, backends, 0u, mode, data, 256u, start, b);
                cases += 2u;
            }
        }

        // Outlier crossover sweep (base b in {0, 1, 4, 8, 12, 16, 20, 24}, pb sweeping up to 32-b)
        const unsigned baseWidths[] = {0u, 1u, 4u, 8u, 12u, 16u, 20u, 24u};
        const unsigned ocs[] = {1u, 2u, 3u, 7u, 15u, 16u, 24u, 32u, 48u, 64u, 127u, 255u};
        for (unsigned bw : baseWidths)
        {
            const uint32_t bm = abpfor::mask<uint32_t>(bw);
            for (unsigned oc : ocs)
            {
                const unsigned pb = (32u - bw > 0u) ? ((oc % (32u - bw)) + 1u) : 0u;
                const uint32_t om = abpfor::mask<uint32_t>(bw + pb);
                for (unsigned mode = 0u; mode < 3u; ++mode)
                {
                    for (unsigned i = 0; i < 256u; ++i) data[i] = rng.nextU32() & bm;
                    for (unsigned k = 0; k < oc; ++k)
                        data[(k * 7u) & 255u] = (rng.nextU32() & om) | (1u << (bw + pb - 1u));
                    applyDeltaMode<uint32_t>(data, 256u, mode, 100u);
                    if (oc < 128u)
                    {
                        verifyCodecCase<uint32_t, 128>(sc, backends, 0u, mode, data, 128u, 100u, oc);
                        ++cases;
                    }
                    verifyCodecCase<uint32_t, 256>(sc, backends, 0u, mode, data, 256u, 100u, oc);
                    ++cases;
                }
            }
        }
    }

    // 2. Exhaustive u64 width sweep (b=0..64) + sparse pb=57..64 on b128, b256, and tail
    {
        uint64_t data[256];
        Rng rng(0xFEDCBA9876543210ull);
        for (unsigned b = 0u; b <= 64u; ++b)
        {
            const uint64_t m = abpfor::mask<uint64_t>(b);
            for (unsigned mode = 0u; mode < 3u; ++mode)
            {
                const uint64_t start = (mode == 0u) ? 0ull : (0xFFFFFFFFFFFFFFF0ull + b);
                for (unsigned i = 0; i < 256u; ++i) data[i] = rng.nextU64() & m;
                if (b > 0u) data[b & 127u] |= (uint64_t(1) << (b - 1u));
                applyDeltaMode<uint64_t>(data, 256u, mode, start);
                verifyCodecCase<uint64_t, 128>(sc, backends, 0u, mode, data, 128u, start, b);
                verifyCodecCase<uint64_t, 256>(sc, backends, 0u, mode, data, 256u, start, b);
                cases += 2u;
            }
        }

        // Sparse u64 pb=56..64 across small baseWidths b=0..6 (tests sparse fast-path boundary!)
        for (unsigned bw = 0u; bw <= 6u; ++bw)
        {
            const uint64_t bm = abpfor::mask<uint64_t>(bw);
            const unsigned sparseNs[] = {1u, 7u, 37u, 100u, 128u, 256u};
            for (unsigned pb = 56u; pb <= 64u - bw; ++pb)
            {
                for (unsigned n : sparseNs)
                {
                    for (unsigned i = 0; i < n; ++i) data[i] = rng.nextU64() & bm;
                    data[0] |= (uint64_t(1) << (bw + pb - 1u));
                    if (n > 1u) data[n - 1u] |= (uint64_t(1) << (bw + pb - 1u));
                    const unsigned kind = (n == 256u) ? 0u : (n == 128u ? 0u : 2u);
                    if (n == 128u)
                        verifyCodecCase<uint64_t, 128>(sc, backends, kind, 0u, data, n, 0ull, pb);
                    else
                        verifyCodecCase<uint64_t, 256>(sc, backends, kind, 0u, data, n, 0ull, pb);
                    ++cases;
                }
            }
        }
    }

    // 3. Exhaustive raw bitops sweep (all b=0..32 u32, b=0..64 u64 x boundary lengths)
    {
        const unsigned lens[] = {0u, 1u, 2u, 3u, 4u, 7u, 8u, 15u, 16u, 19u, 31u, 32u, 33u, 63u, 64u, 65u, 96u, 127u, 128u};
        uint32_t v32[128];
        uint64_t v64[128];
        Rng rng(0xCAFEBABE1337C0DEull);

        for (unsigned b = 0u; b <= 32u; ++b)
        {
            const uint32_t m = abpfor::mask<uint32_t>(b);
            for (unsigned i = 0; i < 128u; ++i) v32[i] = rng.nextU32() & m;
            for (unsigned n : lens)
            {
                verifyRawBitopsCase<uint32_t>(sc, b, n, v32, 0xFFFFFFFCu);
                ++cases;
            }
        }
        for (unsigned b = 0u; b <= 64u; ++b)
        {
            const uint64_t m = abpfor::mask<uint64_t>(b);
            for (unsigned i = 0; i < 128u; ++i) v64[i] = rng.nextU64() & m;
            for (unsigned n : lens)
            {
                verifyRawBitopsCase<uint64_t>(sc, b, n, v64, 0xFFFFFFFFFFFFFFFCull);
                ++cases;
            }
        }
    }

    return cases;
}

} // namespace abpfor::fuzz
