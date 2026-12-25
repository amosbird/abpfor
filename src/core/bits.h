#pragma once

// abpfor::bits — low-level bit manipulation, unaligned memory access, constants.
// All functions are branchless or single-instruction on x86-64.

#include <cstdint>
#include <cstring>
#include <type_traits>

#include "endian.h"

namespace abpfor
{

// ---------------------------------------------------------------------------
// Compiler hint macros
// ---------------------------------------------------------------------------

#if defined(__GNUC__) || defined(__clang__)
#define ABPFOR_INLINE      __attribute__((always_inline)) inline
#define ABPFOR_NOINLINE    __attribute__((noinline))
#define ABPFOR_LIKELY(x)   __builtin_expect(!!(x), 1)
#define ABPFOR_UNLIKELY(x) __builtin_expect(!!(x), 0)
#else
#define ABPFOR_INLINE inline
#define ABPFOR_NOINLINE
#define ABPFOR_LIKELY(x)   (x)
#define ABPFOR_UNLIKELY(x) (x)
#endif

// ---------------------------------------------------------------------------
// bitwidth — minimum bits needed to represent a value (0 → 0, 1 → 1, 255 → 8)
// ---------------------------------------------------------------------------
// Uses __builtin_clz/clzll, which compilers lower to the best available
// instruction for the target:
//   - bsr + xor  on SSE4.2-only CPUs (Nehalem–Ivy Bridge)
//   - lzcnt      when -mlzcnt is in effect (Haswell+)
// The compiler also inserts xor-break to avoid the lzcnt false-dependency
// on Haswell–Coffee Lake. No inline asm needed.

static ABPFOR_INLINE unsigned bitwidth(uint32_t v)
{
    return 32u - (v ? static_cast<unsigned>(__builtin_clz(v)) : 32u);
}

static ABPFOR_INLINE unsigned bitwidth(uint64_t v)
{
    return 64u - (v ? static_cast<unsigned>(__builtin_clzll(v)) : 64u);
}

// ---------------------------------------------------------------------------
// mask — bitmask with the lowest `b` bits set
// ---------------------------------------------------------------------------
// mask<uint32_t>(0) = 0, mask<uint32_t>(32) = 0xFFFFFFFF.
// Branchless: uses the trick that (1<<b)-1 is UB for b=32/64, so we
// special-case via a conditional that compilers eliminate into cmov.

template <typename T> static ABPFOR_INLINE constexpr T mask(unsigned b)
{
    static_assert(std::is_unsigned_v<T>);
    constexpr unsigned W = sizeof(T) * 8;
    if (b == 0) return T(0);
    if (b >= W) return ~T(0);
    return (T(1) << b) - T(1);
}

// ---------------------------------------------------------------------------
// Unaligned load/store — little-endian, safe on any alignment
// ---------------------------------------------------------------------------
// Uses memcpy (optimised to single mov by any modern compiler on x86).
// Explicit little-endian: no-op on x86, byte-swap on big-endian.

template <typename T> static ABPFOR_INLINE T loadu(const uint8_t* p)
{
    static_assert(std::is_unsigned_v<T>);
    T v;
    std::memcpy(&v, p, sizeof(T));
    return detail::leToNative(v);
}

template <typename T> static ABPFOR_INLINE void storeu(uint8_t* p, T v)
{
    static_assert(std::is_unsigned_v<T>);
    v = detail::nativeToLe(v);
    std::memcpy(p, &v, sizeof(T));
}

// Exact-width little-endian load/store of `nbytes` (1 <= nbytes <= sizeof(T)).
// Never reads or writes past `p + nbytes`, eliminating slack/over-write hazards
// on variable-width constant blocks (kSpecial), with zero runtime memcpy calls.
template <typename T> static ABPFOR_INLINE T loadLeBytes(const uint8_t* p, unsigned nbytes)
{
    static_assert(std::is_unsigned_v<T>);
    if constexpr (sizeof(T) == 4)
    {
        switch (nbytes)
        {
            case 1: return static_cast<T>(p[0]);
            case 2: return static_cast<T>(loadu<uint16_t>(p));
            case 3: return static_cast<T>(loadu<uint16_t>(p)) | (static_cast<T>(p[2]) << 16);
            default: return loadu<uint32_t>(p);
        }
    }
    else
    {
        switch (nbytes)
        {
            case 1: return static_cast<T>(p[0]);
            case 2: return static_cast<T>(loadu<uint16_t>(p));
            case 3: return static_cast<T>(loadu<uint16_t>(p)) | (static_cast<T>(p[2]) << 16);
            case 4: return static_cast<T>(loadu<uint32_t>(p));
            case 5: return static_cast<T>(loadu<uint32_t>(p)) | (static_cast<T>(p[4]) << 32);
            case 6: return static_cast<T>(loadu<uint32_t>(p)) | (static_cast<T>(loadu<uint16_t>(p + 4)) << 32);
            case 7:
                return static_cast<T>(loadu<uint32_t>(p)) | (static_cast<T>(loadu<uint16_t>(p + 4)) << 32)
                       | (static_cast<T>(p[6]) << 48);
            default: return loadu<uint64_t>(p);
        }
    }
}

template <typename T> static ABPFOR_INLINE void storeLeBytes(uint8_t* p, T v, unsigned nbytes)
{
    static_assert(std::is_unsigned_v<T>);
    if constexpr (sizeof(T) == 4)
    {
        switch (nbytes)
        {
            case 1:
                p[0] = static_cast<uint8_t>(v);
                return;
            case 2:
                storeu<uint16_t>(p, static_cast<uint16_t>(v));
                return;
            case 3:
                storeu<uint16_t>(p, static_cast<uint16_t>(v));
                p[2] = static_cast<uint8_t>(v >> 16);
                return;
            default:
                storeu<uint32_t>(p, static_cast<uint32_t>(v));
                return;
        }
    }
    else
    {
        switch (nbytes)
        {
            case 1:
                p[0] = static_cast<uint8_t>(v);
                return;
            case 2:
                storeu<uint16_t>(p, static_cast<uint16_t>(v));
                return;
            case 3:
                storeu<uint16_t>(p, static_cast<uint16_t>(v));
                p[2] = static_cast<uint8_t>(v >> 16);
                return;
            case 4:
                storeu<uint32_t>(p, static_cast<uint32_t>(v));
                return;
            case 5:
                storeu<uint32_t>(p, static_cast<uint32_t>(v));
                p[4] = static_cast<uint8_t>(v >> 32);
                return;
            case 6:
                storeu<uint32_t>(p, static_cast<uint32_t>(v));
                storeu<uint16_t>(p + 4, static_cast<uint16_t>(v >> 32));
                return;
            case 7:
                storeu<uint32_t>(p, static_cast<uint32_t>(v));
                storeu<uint16_t>(p + 4, static_cast<uint16_t>(v >> 32));
                p[6] = static_cast<uint8_t>(v >> 48);
                return;
            default:
                storeu<uint64_t>(p, static_cast<uint64_t>(v));
                return;
        }
    }
}

// ---------------------------------------------------------------------------
// divCeil — ceiling division
// ---------------------------------------------------------------------------

static constexpr unsigned divCeil(unsigned num, unsigned den)
{
    return (num + den - 1u) / den;
}

// Bytes needed to store `count` values of `bits` width each (64-bit arithmetic
// avoids 32-bit unsigned overflow for large counts such as n >= 2^26, bits == 64).
static constexpr size_t packedBytes(size_t count, unsigned bits)
{
    return (count * static_cast<size_t>(bits) + 7u) / 8u;
}

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

template <typename T> constexpr unsigned kMaxBits = sizeof(T) * 8;

} // namespace abpfor
