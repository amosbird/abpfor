#pragma once

// abpfor bitpacking engine — internal dispatch declarations.
//
// Implementations live in dedicated split translation units:
//   Baseline (all targets):
//     pack32_enc.cpp / pack32_dec.cpp / pack_delta32.cpp
//     pack64_dispatch.cpp / pack64_enc_{1_16,17_32,33_48,49_64}.cpp
//     pack64_dec_{1_32,33_48,49_64}.cpp / pack_delta64_{1_32,33_64}.cpp
//   x86-64 AVX2 (runtime-selected when CPU supports AVX2):
//     isa/x86_avx2_pack32_{enc,dec}.cpp / isa/x86_avx2_pack_delta32.cpp
//
// Declaring only the extern dispatch pointers/tables here keeps zero template
// instantiations out of codec/API translation units while compiling every call
// down to a single table-indexed call with zero extra wrapper frame.

#include "bits.h"

#include <cstdint>
#include <type_traits>

namespace abpfor::detail::bitops
{

using Pack32Fn = unsigned char* (*)(const uint32_t*, unsigned, unsigned char*);
using Unpack32Fn = const unsigned char* (*)(const unsigned char*, unsigned, uint32_t*);
using UnpackDeltaFn = const unsigned char* (*)(const unsigned char*, unsigned, uint32_t*, uint32_t);
using Pack64Fn = unsigned char* (*)(const uint64_t*, unsigned, unsigned char*);
using Unpack64Fn = const unsigned char* (*)(const unsigned char*, unsigned, uint64_t*);
using UnpackDelta64Fn = const unsigned char* (*)(const unsigned char*, unsigned, uint64_t*, uint64_t);

// Baseline scalar bitpack tables (always safe on every CPU of the target arch).
extern const Pack32Fn pack32_table_scalar[33];
extern const Unpack32Fn unpack32_table_scalar[33];
extern const UnpackDeltaFn unpack32_delta_table_scalar[33];
extern const UnpackDelta64Fn unpack_delta64_table_scalar[65];

// Runtime-selected tables (accessed via __atomic_load_n / __atomic_store_n
// so ISA TUs never instantiate std::atomic COMDAT weak symbols).
extern const Pack32Fn* g_active_pack32_table;
extern const Unpack32Fn* g_active_unpack32_table;
extern const UnpackDeltaFn* g_active_unpack32_delta_table;
extern const UnpackDelta64Fn* g_active_unpack_delta64_table;

// 64-bit plain pack/unpack tables.
extern const Pack64Fn pack64_table[65];
extern const Unpack64Fn unpack64_table[65];

static inline unsigned char* pack32(const uint32_t* in, unsigned n, unsigned char* out, unsigned b)
{
    if (b == 0u) [[unlikely]]
        return out;
    return __atomic_load_n(&g_active_pack32_table, __ATOMIC_RELAXED)[b](in, n, out);
}

static inline const unsigned char* unpack32(const unsigned char* in, unsigned n, uint32_t* out, unsigned b)
{
    if (b == 0u) [[unlikely]]
    {
        for (unsigned i = 0; i < n; ++i) out[i] = 0u;
        return in;
    }
    return __atomic_load_n(&g_active_unpack32_table, __ATOMIC_RELAXED)[b](in, n, out);
}

static inline const unsigned char* unpack32_delta(const unsigned char* in, unsigned n, uint32_t* out, unsigned b,
                                                  uint32_t start)
{
    if (b == 0u) [[unlikely]]
    {
        for (unsigned i = 0; i < n; ++i) out[i] = start + i + 1u;
        return in;
    }
    return __atomic_load_n(&g_active_unpack32_delta_table, __ATOMIC_RELAXED)[b](in, n, out, start);
}

static inline unsigned char* pack64(const uint64_t* in, unsigned n, unsigned char* out, unsigned b)
{
    if (b == 0u) [[unlikely]]
        return out;
    return pack64_table[b](in, n, out);
}

static inline const unsigned char* unpack64(const unsigned char* in, unsigned n, uint64_t* out, unsigned b)
{
    if (b == 0u) [[unlikely]]
    {
        for (unsigned i = 0; i < n; ++i) out[i] = uint64_t(0);
        return in;
    }
    return unpack64_table[b](in, n, out);
}

static inline const unsigned char* unpack_delta64(const unsigned char* in, unsigned n, uint64_t* out, unsigned b,
                                                  uint64_t start)
{
    if (b == 0u) [[unlikely]]
    {
        for (unsigned i = 0; i < n; ++i) out[i] = start + i + 1u;
        return in;
    }
    return __atomic_load_n(&g_active_unpack_delta64_table, __ATOMIC_RELAXED)[b](in, n, out, start);
}

} // namespace abpfor::detail::bitops

namespace abpfor
{

template <typename T>
static inline uint8_t* pack(const T* __restrict in, unsigned n, uint8_t* __restrict out, unsigned bits)
{
    static_assert(std::is_same_v<T, uint32_t> || std::is_same_v<T, uint64_t>);
    if constexpr (std::is_same_v<T, uint32_t>)
        return reinterpret_cast<uint8_t*>(detail::bitops::pack32(in, n, reinterpret_cast<unsigned char*>(out), bits));
    else
        return reinterpret_cast<uint8_t*>(detail::bitops::pack64(in, n, reinterpret_cast<unsigned char*>(out), bits));
}

template <typename T>
static inline const uint8_t* unpack(const uint8_t* __restrict in, unsigned n, T* __restrict out, unsigned bits)
{
    static_assert(std::is_same_v<T, uint32_t> || std::is_same_v<T, uint64_t>);
    if constexpr (std::is_same_v<T, uint32_t>)
        return reinterpret_cast<const uint8_t*>(
            detail::bitops::unpack32(reinterpret_cast<const unsigned char*>(in), n, out, bits));
    else
        return reinterpret_cast<const uint8_t*>(
            detail::bitops::unpack64(reinterpret_cast<const unsigned char*>(in), n, out, bits));
}

static inline const uint8_t* unpack_delta(const uint8_t* __restrict in, unsigned n, uint32_t* __restrict out,
                                          unsigned bits, uint32_t start)
{
    return reinterpret_cast<const uint8_t*>(
        detail::bitops::unpack32_delta(reinterpret_cast<const unsigned char*>(in), n, out, bits, start));
}

static inline const uint8_t* unpack_delta(const uint8_t* __restrict in, unsigned n, uint64_t* __restrict out,
                                          unsigned bits, uint64_t start)
{
    return reinterpret_cast<const uint8_t*>(
        detail::bitops::unpack_delta64(reinterpret_cast<const unsigned char*>(in), n, out, bits, start));
}

} // namespace abpfor
