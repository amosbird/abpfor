#pragma once

// 32-bit optimized bitpack/unpack with dispatch tables.

#include "arch.h"
#include "pack.h"
#include "pack_internal.h"

namespace abpfor::detail::bitops
{

// --- Bitpack implementation ---

template <unsigned B, unsigned Base, size_t I>
static ABPFOR_INLINE void pack_one(const uint32_t* __restrict in, uint64_t* __restrict w)
{
    constexpr unsigned idx = Base + static_cast<unsigned>(I);
    constexpr unsigned bitpos = static_cast<unsigned>(I) * B;
    constexpr unsigned wi = bitpos / 64u;
    constexpr unsigned sh = bitpos % 64u;
    w[wi] |= static_cast<uint64_t>(in[idx]) << sh;
    if constexpr (sh + B > 64u) w[wi + 1u] |= static_cast<uint64_t>(in[idx]) >> (64u - sh);
}

template <unsigned B, unsigned Base, size_t... I>
static ABPFOR_INLINE void pack_all(const uint32_t* __restrict in, uint64_t* __restrict w, std::index_sequence<I...>)
{
    (pack_one<B, Base, I>(in, w), ...);
}

template <unsigned B, unsigned K, unsigned Base>
static ABPFOR_INLINE unsigned char* pack_block(const uint32_t* __restrict in, unsigned char* __restrict out)
{
    constexpr unsigned total_bits = K * B;
    constexpr unsigned total_bytes = (total_bits + 7u) / 8u;
    constexpr unsigned word_count = (total_bits + 63u) / 64u;
    constexpr unsigned last_bytes = total_bytes - (word_count - 1u) * 8u;

    uint64_t w[word_count] = {};
    pack_all<B, Base>(in, w, std::make_index_sequence<K>{});

    unsigned char* op = out;
    for (unsigned i = 0; i + 1u < word_count; ++i)
    {
        storeU64Fast(op, w[i]);
        op += 8u;
    }
    if constexpr (last_bytes == 8u)
    {
        storeU64Fast(op, w[word_count - 1u]);
        op += 8u;
    }
    else
    {
        store_partial<last_bytes>(op, w[word_count - 1u]);
    }
    return op;
}

template <unsigned B, unsigned N, unsigned Base>
static ABPFOR_INLINE unsigned char* pack_blocks(const uint32_t* __restrict in, unsigned char* __restrict out)
{
    if constexpr (N == 0u)
    {
        return out;
    }
    else
    {
        constexpr unsigned block = choose_block_size(B, N);
        unsigned char* op = pack_block<B, block, Base>(in, out);
        if constexpr (N == block)
            return op;
        else
            return pack_blocks<B, N - block, Base + block>(in, op);
    }
}

template <unsigned B, unsigned N>
static ABPFOR_INLINE unsigned char* pack_n_b(const uint32_t* __restrict in, unsigned char* __restrict out)
{
    static_assert(B >= 1 && B <= 32);
    static_assert(N >= 1 && N <= 32);

    // shortcut: B=32 handled by pack32() top-level memcpy; not reachable here
    if constexpr (B == 16)
    {
        unsigned char* op = out;
        for (unsigned i = 0; i < N; ++i)
        {
            storeU16Fast(op, static_cast<uint16_t>(in[i]));
            op += 2u;
        }
        return op;
    }
    else if constexpr (B == 8)
    {
        unsigned char* op = out;
        for (unsigned i = 0; i < N; ++i) *op++ = static_cast<unsigned char>(in[i]);
        return op;
    }
    else
    {
        return pack_blocks<B, N, 0u>(in, out);
    }
}

template <unsigned B>
static ABPFOR_INLINE unsigned char* pack_dispatch_n(const uint32_t* in, unsigned n, unsigned char* out)
{
    switch (n)
    {
    case 1u:
        return pack_n_b<B, 1>(in, out);
    case 2u:
        return pack_n_b<B, 2>(in, out);
    case 3u:
        return pack_n_b<B, 3>(in, out);
    case 4u:
        return pack_n_b<B, 4>(in, out);
    case 5u:
        return pack_n_b<B, 5>(in, out);
    case 6u:
        return pack_n_b<B, 6>(in, out);
    case 7u:
        return pack_n_b<B, 7>(in, out);
    case 8u:
        return pack_n_b<B, 8>(in, out);
    case 9u:
        return pack_n_b<B, 9>(in, out);
    case 10u:
        return pack_n_b<B, 10>(in, out);
    case 11u:
        return pack_n_b<B, 11>(in, out);
    case 12u:
        return pack_n_b<B, 12>(in, out);
    case 13u:
        return pack_n_b<B, 13>(in, out);
    case 14u:
        return pack_n_b<B, 14>(in, out);
    case 15u:
        return pack_n_b<B, 15>(in, out);
    case 16u:
        return pack_n_b<B, 16>(in, out);
    case 17u:
        return pack_n_b<B, 17>(in, out);
    case 18u:
        return pack_n_b<B, 18>(in, out);
    case 19u:
        return pack_n_b<B, 19>(in, out);
    case 20u:
        return pack_n_b<B, 20>(in, out);
    case 21u:
        return pack_n_b<B, 21>(in, out);
    case 22u:
        return pack_n_b<B, 22>(in, out);
    case 23u:
        return pack_n_b<B, 23>(in, out);
    case 24u:
        return pack_n_b<B, 24>(in, out);
    case 25u:
        return pack_n_b<B, 25>(in, out);
    case 26u:
        return pack_n_b<B, 26>(in, out);
    case 27u:
        return pack_n_b<B, 27>(in, out);
    case 28u:
        return pack_n_b<B, 28>(in, out);
    case 29u:
        return pack_n_b<B, 29>(in, out);
    case 30u:
        return pack_n_b<B, 30>(in, out);
    case 31u:
        return pack_n_b<B, 31>(in, out);
    default:
        __builtin_unreachable();
    }
}

// --- Byte-loop pack/unpack for specific widths ---
// All byte-loop functions are noinline: they are only called from pack_b<B> /
// unpack_b<B> which are function-pointer targets (pack_table[], unpack_table[]).
// Inlining them into pack_b<B> increases the combined function body enough to
// degrade clang's register allocation (measured: B=3 pack -5% when inlined).
// Since the call boundary is the only caller anyway, noinline costs one
// call/ret (~1ns) but buys cleaner regalloc across all widths.

__attribute__((noinline)) static unsigned char* pack_b2_loop(const uint32_t* __restrict in, unsigned n, unsigned char* __restrict out)
{
    const uint32_t* end = in + (n & ~63u);
    while (in < end)
    {
        for (unsigned b = 0; b < 16; ++b)
        {
            out[b] = static_cast<unsigned char>((in[b * 4 + 0] & 3) | ((in[b * 4 + 1] & 3) << 2) |
                                                ((in[b * 4 + 2] & 3) << 4) | ((in[b * 4 + 3] & 3) << 6));
        }
        in += 64;
        out += 16;
    }
    if (n & 32u)
    {
        for (unsigned b = 0; b < 8; ++b)
        {
            out[b] = static_cast<unsigned char>((in[b * 4 + 0] & 3) | ((in[b * 4 + 1] & 3) << 2) |
                                                ((in[b * 4 + 2] & 3) << 4) | ((in[b * 4 + 3] & 3) << 6));
        }
        in += 32;
        out += 8;
    }
    n &= 31u;
    if (n == 0u) return out;
    return pack_dispatch_n<2>(in, n, out);
}

__attribute__((noinline)) static unsigned char* pack_b4_loop(const uint32_t* __restrict in, unsigned n, unsigned char* __restrict out)
{
    const uint32_t* end = in + (n & ~63u);
    while (in < end)
    {
        for (unsigned b = 0; b < 32; ++b)
        {
            out[b] = static_cast<unsigned char>((in[b * 2] & 0xF) | ((in[b * 2 + 1] & 0xF) << 4));
        }
        in += 64;
        out += 32;
    }
    if (n & 32u)
    {
        for (unsigned b = 0; b < 16; ++b)
        {
            out[b] = static_cast<unsigned char>((in[b * 2] & 0xF) | ((in[b * 2 + 1] & 0xF) << 4));
        }
        in += 32;
        out += 16;
    }
    n &= 31u;
    if (n == 0u) return out;
    return pack_dispatch_n<4>(in, n, out);
}

__attribute__((noinline)) static unsigned char* pack_b12_loop(const uint32_t* __restrict in, unsigned n, unsigned char* __restrict out)
{
    const uint32_t* end = in + (n & ~63u);
    while (in < end)
    {
        for (unsigned g = 0; g < 31; ++g)
        {
            uint32_t w = (in[g * 2] & 4095u) | ((in[g * 2 + 1] & 4095u) << 12);
            storeU32Fast(out + g * 3, w);
        }
        {
            uint32_t w = (in[62] & 4095u) | ((in[63] & 4095u) << 12);
            storeU16Fast(out + 93, static_cast<uint16_t>(w));
            out[95] = static_cast<unsigned char>(w >> 16);
        }
        in += 64;
        out += 96;
    }
    if (n & 32u)
    {
        for (unsigned g = 0; g < 15; ++g)
        {
            uint32_t w = (in[g * 2] & 4095u) | ((in[g * 2 + 1] & 4095u) << 12);
            storeU32Fast(out + g * 3, w);
        }
        {
            uint32_t w = (in[30] & 4095u) | ((in[31] & 4095u) << 12);
            storeU16Fast(out + 45, static_cast<uint16_t>(w));
            out[47] = static_cast<unsigned char>(w >> 16);
        }
        in += 32;
        out += 48;
    }
    n &= 31u;
    if (n == 0u) return out;
    return pack_dispatch_n<12>(in, n, out);
}

__attribute__((noinline)) static unsigned char* pack_b3_loop(const uint32_t* __restrict in, unsigned n,
                                                             unsigned char* __restrict out)
{
    const uint32_t* end = in + (n & ~7u);
    while (in < end)
    {
        uint32_t v = (in[0] & 7) | ((in[1] & 7) << 3) | ((in[2] & 7) << 6) | ((in[3] & 7) << 9) | ((in[4] & 7) << 12) |
                     ((in[5] & 7) << 15) | ((in[6] & 7) << 18) | ((in[7] & 7) << 21);
        // 8 values x 3 bits = 24 significant bits, so v < 2^24 and the three byte
        // stores below cover it exactly: bits 24..31 are always zero, and the
        // uint32_t -> unsigned char narrowing discards nothing.
        out[0] = static_cast<unsigned char>(v);
        out[1] = static_cast<unsigned char>(v >> 8);
        out[2] = static_cast<unsigned char>(v >> 16);
        out += 3;
        in += 8;
    }
    n &= 7u;
    if (n == 0u) return out;
    return pack_dispatch_n<3>(in, n, out);
}

template <unsigned B> static ABPFOR_INLINE unsigned char* pack_b(const uint32_t* in, unsigned n, unsigned char* out)
{
    if constexpr (B == 32)
    {
        detail::copyU32ArrayToLe(out, in, n);
        return out + static_cast<size_t>(n) * 4u;
    }
    else if constexpr (B == 2)
    {
        return pack_b2_loop(in, n, out);
    }
    else if constexpr (B == 3)
    {
        return pack_b3_loop(in, n, out);
    }
    else if constexpr (B == 4)
    {
        return pack_b4_loop(in, n, out);
    }

#if !ABPFOR_BIG_ENDIAN
    else if constexpr (B == 12)
    {
        // shortcut: pack_b12_loop uses raw U32A stores; BE falls through to generic template path
        return pack_b12_loop(in, n, out);
    }
#endif
    else
    {
        const uint32_t* end = in + (n & ~31u);
        while (in < end)
        {
            out = pack_n_b<B, 32>(in, out);
            in += 32;
        }
        n &= 31u;
        if (n == 0u) return out;
        return pack_dispatch_n<B>(in, n, out);
    }
}

using PackFn = unsigned char* (*)(const uint32_t*, unsigned, unsigned char*);

// --- Bitunpack implementation ---

template <unsigned B, unsigned Base, size_t I>
static ABPFOR_INLINE void unpack_emit_one(const uint64_t* __restrict w, uint32_t* __restrict out)
{
    constexpr unsigned idx = Base + static_cast<unsigned>(I);
    constexpr unsigned bitpos = static_cast<unsigned>(I) * B;
    constexpr unsigned wi = bitpos / 64u;
    constexpr unsigned sh = bitpos % 64u;
    constexpr uint32_t mask = static_cast<uint32_t>((uint64_t{1} << B) - 1u);

    uint64_t v = w[wi] >> sh;
    if constexpr (sh + B > 64u) v |= w[wi + 1u] << (64u - sh);

    // shortcut: volatile store for B==17 prevents SLP vectorizer from merging stores (verified -8.5% without)
    uint32_t val = static_cast<uint32_t>(v) & mask;
    if constexpr (B == 17)
    {
        volatile uint32_t* vout = out;
        vout[idx] = val;
    }
    else
    {
        out[idx] = val;
    }
}
template <unsigned B, unsigned Base, size_t... I>
static ABPFOR_INLINE void unpack_emit(const uint64_t* __restrict w, uint32_t* __restrict out, std::index_sequence<I...>)
{
    (unpack_emit_one<B, Base, I>(w, out), ...);
}

template <unsigned B, unsigned K, unsigned Base>
static ABPFOR_INLINE const unsigned char* unpack_block(const unsigned char* __restrict in, uint32_t* __restrict out)
{
    constexpr unsigned total_bits = K * B;
    constexpr unsigned total_bytes = (total_bits + 7u) / 8u;
    constexpr unsigned word_count = (total_bits + 63u) / 64u;
    constexpr unsigned last_bytes = total_bytes - (word_count - 1u) * 8u;

    uint64_t w[word_count];
    const unsigned char* ip = in;
    for (unsigned i = 0; i + 1u < word_count; ++i)
    {
        w[i] = loadU64Fast(ip);
        ip += 8u;
    }
    if constexpr (last_bytes == 8u)
    {
        w[word_count - 1u] = loadU64Fast(ip);
        ip += 8u;
    }
    else
    {
        w[word_count - 1u] = load_partial<last_bytes>(ip);
    }

    unpack_emit<B, Base>(w, out, std::make_index_sequence<K>{});
    return ip;
}

template <unsigned B, unsigned N, unsigned Base>
static ABPFOR_INLINE const unsigned char* unpack_blocks(const unsigned char* __restrict in, uint32_t* __restrict out)
{
    if constexpr (N == 0u)
    {
        return in;
    }
    else
    {
        constexpr unsigned block = choose_block_size(B, N);
        const unsigned char* ip = unpack_block<B, block, Base>(in, out);
        if constexpr (N == block)
            return ip;
        else
            return unpack_blocks<B, N - block, Base + block>(ip, out);
    }
}

template <unsigned B, unsigned N>
static ABPFOR_INLINE const unsigned char* unpack_n_b(const unsigned char* __restrict in, uint32_t* __restrict out)
{
    static_assert(B >= 1 && B <= 32);
    static_assert(N >= 1 && N <= 32);

    // shortcut: B=32 handled by unpack_b<32>/unpack_table[32] which uses top-level path
    if constexpr (B == 16)
    {
        const unsigned char* ip = in;
        for (unsigned i = 0; i < N; ++i)
        {
            out[i] = loadU16Fast(ip);
            ip += 2u;
        }
        return ip;
    }
    else if constexpr (B == 8)
    {
        const unsigned char* ip = in;
        for (unsigned i = 0; i < N; ++i)
        {
            out[i] = *ip++;
        }
        return ip;
    }
    else
    {
        return unpack_blocks<B, N, 0u>(in, out);
    }
}

template <unsigned B>
static ABPFOR_INLINE const unsigned char* unpack(const unsigned char* in, unsigned n, uint32_t* out)
{
    switch (n)
    {
    case 1u:
        return unpack_n_b<B, 1>(in, out);
    case 2u:
        return unpack_n_b<B, 2>(in, out);
    case 3u:
        return unpack_n_b<B, 3>(in, out);
    case 4u:
        return unpack_n_b<B, 4>(in, out);
    case 5u:
        return unpack_n_b<B, 5>(in, out);
    case 6u:
        return unpack_n_b<B, 6>(in, out);
    case 7u:
        return unpack_n_b<B, 7>(in, out);
    case 8u:
        return unpack_n_b<B, 8>(in, out);
    case 9u:
        return unpack_n_b<B, 9>(in, out);
    case 10u:
        return unpack_n_b<B, 10>(in, out);
    case 11u:
        return unpack_n_b<B, 11>(in, out);
    case 12u:
        return unpack_n_b<B, 12>(in, out);
    case 13u:
        return unpack_n_b<B, 13>(in, out);
    case 14u:
        return unpack_n_b<B, 14>(in, out);
    case 15u:
        return unpack_n_b<B, 15>(in, out);
    case 16u:
        return unpack_n_b<B, 16>(in, out);
    case 17u:
        return unpack_n_b<B, 17>(in, out);
    case 18u:
        return unpack_n_b<B, 18>(in, out);
    case 19u:
        return unpack_n_b<B, 19>(in, out);
    case 20u:
        return unpack_n_b<B, 20>(in, out);
    case 21u:
        return unpack_n_b<B, 21>(in, out);
    case 22u:
        return unpack_n_b<B, 22>(in, out);
    case 23u:
        return unpack_n_b<B, 23>(in, out);
    case 24u:
        return unpack_n_b<B, 24>(in, out);
    case 25u:
        return unpack_n_b<B, 25>(in, out);
    case 26u:
        return unpack_n_b<B, 26>(in, out);
    case 27u:
        return unpack_n_b<B, 27>(in, out);
    case 28u:
        return unpack_n_b<B, 28>(in, out);
    case 29u:
        return unpack_n_b<B, 29>(in, out);
    case 30u:
        return unpack_n_b<B, 30>(in, out);
    case 31u:
        return unpack_n_b<B, 31>(in, out);
    default:
        __builtin_unreachable();
    }
}

__attribute__((noinline)) static const unsigned char* unpack_b1_loop(const unsigned char* __restrict in, unsigned n,
                                                                     uint32_t* __restrict out)
{
    uint32_t* end = out + (n & ~63u);
    while (out < end)
    {
        for (unsigned b = 0; b < 8; ++b)
        {
            uint8_t byte = in[b];
            out[b * 8 + 0] = (byte >> 0) & 1;
            out[b * 8 + 1] = (byte >> 1) & 1;
            out[b * 8 + 2] = (byte >> 2) & 1;
            out[b * 8 + 3] = (byte >> 3) & 1;
            out[b * 8 + 4] = (byte >> 4) & 1;
            out[b * 8 + 5] = (byte >> 5) & 1;
            out[b * 8 + 6] = (byte >> 6) & 1;
            out[b * 8 + 7] = (byte >> 7) & 1;
        }
        in += 8;
        out += 64;
    }
    if (n & 32u)
    {
        for (unsigned b = 0; b < 4; ++b)
        {
            uint8_t byte = in[b];
            out[b * 8 + 0] = (byte >> 0) & 1;
            out[b * 8 + 1] = (byte >> 1) & 1;
            out[b * 8 + 2] = (byte >> 2) & 1;
            out[b * 8 + 3] = (byte >> 3) & 1;
            out[b * 8 + 4] = (byte >> 4) & 1;
            out[b * 8 + 5] = (byte >> 5) & 1;
            out[b * 8 + 6] = (byte >> 6) & 1;
            out[b * 8 + 7] = (byte >> 7) & 1;
        }
        in += 4;
        out += 32;
    }
    n &= 31u;
    if (n == 0u) return in;
    return unpack<1>(in, n, out);
}

__attribute__((noinline)) static const unsigned char* unpack_b2_loop(const unsigned char* __restrict in, unsigned n,
                                                                     uint32_t* __restrict out)
{
    uint32_t* end = out + (n & ~63u);
    while (out < end)
    {
        for (unsigned b = 0; b < 16; ++b)
        {
            uint8_t byte = in[b];
            out[b * 4 + 0] = (byte >> 0) & 3;
            out[b * 4 + 1] = (byte >> 2) & 3;
            out[b * 4 + 2] = (byte >> 4) & 3;
            out[b * 4 + 3] = (byte >> 6) & 3;
        }
        in += 16;
        out += 64;
    }
    if (n & 32u)
    {
        for (unsigned b = 0; b < 8; ++b)
        {
            uint8_t byte = in[b];
            out[b * 4 + 0] = (byte >> 0) & 3;
            out[b * 4 + 1] = (byte >> 2) & 3;
            out[b * 4 + 2] = (byte >> 4) & 3;
            out[b * 4 + 3] = (byte >> 6) & 3;
        }
        in += 8;
        out += 32;
    }
    n &= 31u;
    if (n == 0u) return in;
    return unpack<2>(in, n, out);
}

__attribute__((noinline)) static const unsigned char* unpack_b4_loop(const unsigned char* __restrict in, unsigned n,
                                                                     uint32_t* __restrict out)
{
    uint32_t* end = out + (n & ~63u);
    while (out < end)
    {
        for (unsigned b = 0; b < 32; ++b)
        {
            uint8_t byte = in[b];
            out[b * 2 + 0] = byte & 0xF;
            out[b * 2 + 1] = byte >> 4;
        }
        in += 32;
        out += 64;
    }
    if (n & 32u)
    {
        for (unsigned b = 0; b < 16; ++b)
        {
            uint8_t byte = in[b];
            out[b * 2 + 0] = byte & 0xF;
            out[b * 2 + 1] = byte >> 4;
        }
        in += 16;
        out += 32;
    }
    n &= 31u;
    if (n == 0u) return in;
    return unpack<4>(in, n, out);
}

__attribute__((noinline)) static const unsigned char* unpack_b12_loop(const unsigned char* __restrict in, unsigned n,
                                                                      uint32_t* __restrict out)
{
    uint32_t* end = out + (n & ~63u);
    // Every 64-element block strictly before the last element has at least 1 element
    // (>= 2 bytes) following it, so in[96] is strictly in bounds and Clang keeps full
    // 8-wide AVX2 vectorization across all 32 pairs.
    uint32_t* fast_end = (n > 64u) ? (out + ((n - 1u) & ~63u)) : out;
    while (out < fast_end)
    {
        for (unsigned g = 0; g < 32; ++g)
        {
            uint32_t w = loadU32Fast(in + g * 3);
            out[g * 2 + 0] = (w >> 0) & 4095;
            out[g * 2 + 1] = (w >> 12) & 4095;
        }
        in += 96;
        out += 64;
    }
    if (out < end)
    {
        // Keep FullUnroll from pre-unrolling before LoopVectorize (which otherwise
        // falls back to slower GPR->XMM SLP domain crossings).
#pragma clang loop unroll(disable)
        for (unsigned g = 0; g < 24; ++g)
        {
            uint32_t w = loadU32Fast(in + g * 3);
            out[g * 2 + 0] = (w >> 0) & 4095;
            out[g * 2 + 1] = (w >> 12) & 4095;
        }
#pragma clang loop unroll(disable)
        for (unsigned g = 24; g < 28; ++g)
        {
            uint32_t w = loadU32Fast(in + g * 3);
            out[g * 2 + 0] = (w >> 0) & 4095;
            out[g * 2 + 1] = (w >> 12) & 4095;
        }
        for (unsigned g = 28; g < 31; ++g)
        {
            uint32_t w = loadU32Fast(in + g * 3);
            out[g * 2 + 0] = (w >> 0) & 4095;
            out[g * 2 + 1] = (w >> 12) & 4095;
        }
        {
            // End-anchored 32-bit load on bytes [92..95]: zero over-read past byte 95.
            uint32_t w = loadU32Fast(in + 92) >> 8;
            out[62] = (w >> 0) & 4095;
            out[63] = (w >> 12) & 4095;
        }
        in += 96;
        out += 64;
    }
    if (n & 32u)
    {
#pragma clang loop unroll(disable)
        for (unsigned g = 0; g < 8; ++g)
        {
            uint32_t w = loadU32Fast(in + g * 3);
            out[g * 2 + 0] = (w >> 0) & 4095;
            out[g * 2 + 1] = (w >> 12) & 4095;
        }
#pragma clang loop unroll(disable)
        for (unsigned g = 8; g < 12; ++g)
        {
            uint32_t w = loadU32Fast(in + g * 3);
            out[g * 2 + 0] = (w >> 0) & 4095;
            out[g * 2 + 1] = (w >> 12) & 4095;
        }
        for (unsigned g = 12; g < 15; ++g)
        {
            uint32_t w = loadU32Fast(in + g * 3);
            out[g * 2 + 0] = (w >> 0) & 4095;
            out[g * 2 + 1] = (w >> 12) & 4095;
        }
        {
            uint32_t w = loadU32Fast(in + 44) >> 8;
            out[30] = (w >> 0) & 4095;
            out[31] = (w >> 12) & 4095;
        }
        in += 48;
        out += 32;
    }
    n &= 31u;
    if (n == 0u) return in;
    return unpack<12>(in, n, out);
}

__attribute__((noinline)) static const unsigned char* unpack_b24_loop(const unsigned char* __restrict in, unsigned n,
                                                                      uint32_t* __restrict out)
{
    uint32_t* end = out + (n & ~63u);
    uint32_t* fast_end = (n > 64u) ? (out + ((n - 1u) & ~63u)) : out;
    while (out < fast_end)
    {
        for (unsigned i = 0; i < 64; ++i)
        {
            out[i] = loadU32Fast(in + i * 3) & 0xFFFFFF;
        }
        in += 192;
        out += 64;
    }
    if (out < end)
    {
        for (unsigned i = 0; i < 56; ++i) // 7 full 8-wide vector groups
        {
            out[i] = loadU32Fast(in + i * 3) & 0xFFFFFF;
        }
        for (unsigned i = 56; i < 63; ++i)
        {
            out[i] = loadU32Fast(in + i * 3) & 0xFFFFFF;
        }
        // End-anchored 32-bit load on bytes [188..191]: zero over-read, no mask needed.
        out[63] = loadU32Fast(in + 188) >> 8;
        in += 192;
        out += 64;
    }
    if (n & 32u)
    {
        for (unsigned i = 0; i < 24; ++i) // 3 full 8-wide vector groups
        {
            out[i] = loadU32Fast(in + i * 3) & 0xFFFFFF;
        }
        for (unsigned i = 24; i < 31; ++i)
        {
            out[i] = loadU32Fast(in + i * 3) & 0xFFFFFF;
        }
        out[31] = loadU32Fast(in + 92) >> 8;
        in += 96;
        out += 32;
    }
    n &= 31u;
    if (n == 0u) return in;
    return unpack<24>(in, n, out);
}

__attribute__((noinline)) static const unsigned char* unpack_b3_loop(const unsigned char* __restrict in, unsigned n,
                                                                     uint32_t* __restrict out)
{
    const uint32_t* end = out + (n & ~7u);
    while (out < end)
    {
        uint32_t v = in[0] | (uint32_t(in[1]) << 8) | (uint32_t(in[2]) << 16);
        out[0] = v & 7;
        out[1] = (v >> 3) & 7;
        out[2] = (v >> 6) & 7;
        out[3] = (v >> 9) & 7;
        out[4] = (v >> 12) & 7;
        out[5] = (v >> 15) & 7;
        out[6] = (v >> 18) & 7;
        out[7] = (v >> 21) & 7;
        in += 3;
        out += 8;
    }
    n &= 7u;
    if (n == 0u) return in;
    return unpack<3>(in, n, out);
}

__attribute__((noinline)) static const unsigned char* unpack_b5_loop(const unsigned char* __restrict in, unsigned n,
                                                                     uint32_t* __restrict out)
{
    const uint32_t* end = out + (n & ~7u);
    while (out < end)
    {
        uint64_t v = uint64_t(in[0]) | (uint64_t(in[1]) << 8) | (uint64_t(in[2]) << 16) | (uint64_t(in[3]) << 24) |
                     (uint64_t(in[4]) << 32);
        out[0] = v & 0x1f;
        out[1] = (v >> 5) & 0x1f;
        out[2] = (v >> 10) & 0x1f;
        out[3] = (v >> 15) & 0x1f;
        out[4] = (v >> 20) & 0x1f;
        out[5] = (v >> 25) & 0x1f;
        out[6] = (v >> 30) & 0x1f;
        out[7] = (v >> 35) & 0x1f;
        in += 5;
        out += 8;
    }
    n &= 7u;
    if (n == 0u) return in;
    return unpack<5>(in, n, out);
}

// Bit widths whose plain unpack reduces to whole-byte loads, so it runs
// 3-6x faster than generic bit extraction:
//
//   B = 8/16/32  one widening load per element, no bit manipulation at all
//   B = 1/4      a whole number of elements per byte, via unpack_b1/b4_loop
//   B = 12/24    a whole number of elements per 3 bytes, via unpack_b12/b24_loop
//
// Every other width straddles byte boundaries and needs the generic shift/mask
// path, which is no faster than what the fused delta loop already does.
//
// B = 2/3/5 have hand-written loops too, but they are not in this set: measured
// at 38-42ns per 128 elements they are no faster than generic extraction, so
// splitting the pass would cost more than it saves. Having a dedicated kernel
// and being fast are different things.
template <unsigned B> consteval bool plainUnpackIsByteAligned()
{
    if constexpr (B == 8 || B == 16 || B == 32) return true;
    else if constexpr (B == 1 || B == 4) return true;
#if !ABPFOR_BIG_ENDIAN
    else if constexpr (B == 12 || B == 24) return true;
#endif
    else return false;
}

// Two values in one unaligned load, for widths that are a multiple of 4.
//
// When B % 4 == 0, a pair of values occupies exactly B/4 bytes, so one u64
// load holds both with the second at a fixed shift -- no cross-word merge.
// That merge is the main cost of the generic unpack_blocks path, which is why
// this is worth a special case for the widths that have no other fast path.
//
// Measured per 128 values (generic / pair), clang 22, CPUs 0/2/4:
//   B=20: 38.7 / 30.6    B=28: 43.7 / 30.8
// B=12 and B=24 already have dedicated loops that beat this (18.7 and 20.6),
// so they are not routed here.
//
// Read bound: strictly zero trailing slack. The main loop stops while an 8-byte
// load stays within the exact packed byte range; when one final pair remains
// and at least one prior pair ran (STEP >= 8 - STEP for B >= 16), an end-anchored
// 8-byte load decodes that final pair in bounds without touching unpack<B>.
template <unsigned B>
static inline const unsigned char* unpack_pair_loop(const unsigned char* __restrict in,
                                                    unsigned n, uint32_t* __restrict out)
{
    static_assert(B % 4u == 0u && B >= 20u && B < 32u);
    constexpr unsigned STEP = B / 4u;
    constexpr unsigned BACK = 8u - STEP;
    static_assert(STEP >= BACK);
    // Proof that all `pairs = (n >= 3) ? (n - 1) / 2 : 0` 8-byte loads stay strictly in bounds:
    //   even n = 2k >= 4: last looped pair k-2 reads up to (k-2)*STEP + 8 <= k*STEP (2*STEP >= 8);
    //                     final pair k-1 reads [k*STEP - 8, k*STEP) (k*STEP >= 2*STEP >= 8).
    //   odd  n = 2k+1 >= 3: last looped pair k-1 reads up to (k-1)*STEP + 8 <= k*STEP + ceil(B/8).
    static_assert(2u * STEP >= 8u && STEP + (B + 7u) / 8u >= 8u);
    constexpr uint32_t M = static_cast<uint32_t>((uint64_t{1} << B) - 1u);

    const unsigned pairs = (n >= 3u) ? ((n - 1u) / 2u) : 0u;

    for (unsigned p = 0; p < pairs; ++p)
    {
        const uint64_t w = loadU64Fast(in);
        out[0] = static_cast<uint32_t>(w) & M;
        out[1] = static_cast<uint32_t>(w >> B) & M;
        in += STEP;
        out += 2;
    }
    unsigned done = pairs * 2u;
    if (pairs > 0u && done + 2u <= n)
    {
        const uint64_t w = loadU64Fast(in - BACK) >> (BACK * 8u);
        out[0] = static_cast<uint32_t>(w) & M;
        out[1] = static_cast<uint32_t>(w >> B) & M;
        in += STEP;
        out += 2;
        done += 2u;
    }
    if (done == n) return in;
    return unpack<B>(in, n - done, out);
}

template <unsigned B>
static ABPFOR_INLINE const unsigned char* unpack_b(const unsigned char* in, unsigned n, uint32_t* out)
{
    if constexpr (B == 32)
    {
        detail::copyU32ArrayFromLe(out, in, n);
        return in + static_cast<size_t>(n) * 4u;
    }
    else if constexpr (B == 1)
    {
        return unpack_b1_loop(in, n, out);
    }
    else if constexpr (B == 2)
    {
        return unpack_b2_loop(in, n, out);
    }
    else if constexpr (B == 3)
    {
        return unpack_b3_loop(in, n, out);
    }
    else if constexpr (B == 4)
    {
        return unpack_b4_loop(in, n, out);
    }
    else if constexpr (B == 5)
    {
        return unpack_b5_loop(in, n, out);
    }
#if !ABPFOR_BIG_ENDIAN
    // shortcut: unpack_b12/b24_loop use raw U32A loads; BE falls through to generic template path
    else if constexpr (B == 12)
    {
        return unpack_b12_loop(in, n, out);
    }
    else if constexpr (B == 24)
    {
        return unpack_b24_loop(in, n, out);
    }
#endif
    else if constexpr (B == 20 || B == 28)
    {
        return unpack_pair_loop<B>(in, n, out);
    }
    else
    {
        uint32_t* end = out + (n & ~31u);
        while (out < end)
        {
            in = unpack_n_b<B, 32>(in, out);
            out += 32;
        }
        n &= 31u;
        if (n == 0u) return in;
        return unpack<B>(in, n, out);
    }
}

using UnpackFn = const unsigned char* (*)(const unsigned char*, unsigned, uint32_t*);

// --- Fused delta unpack: template-expanded 1-pass decode + prefix-sum ---

// --- Specialized B=8 delta unpack: simple byte reads, no bit extraction ---
template <bool MinusOne = false, size_t... I>
static ABPFOR_INLINE void unpack_delta_b8_emit(const unsigned char* __restrict in, uint32_t* __restrict out,
                                               uint32_t& acc, std::index_sequence<I...>)
{
    // A lambda per element rather than a comma-operator fold: identical codegen
    // (verified by comparing generated assembly), but the sequencing is explicit
    // instead of leaning on the comma operator, which reads as a typo to both
    // humans and -Wcomma.
    const auto step = [&](unsigned i)
    {
        acc += static_cast<uint32_t>(in[i]);
        out[i] = acc + (MinusOne ? (i + 1u) : 0u);
    };
    (step(static_cast<unsigned>(I)), ...);
}

template <bool MinusOne = false>
static ABPFOR_INLINE const unsigned char* unpack_delta_b8_block(const unsigned char* in, uint32_t* out, uint32_t& acc)
{
    unpack_delta_b8_emit<MinusOne>(in, out, acc, std::make_index_sequence<32>{});
    return in + 32u;
}

// --- Specialized B=16 delta unpack: 16-bit reads, no bit extraction ---
template <bool MinusOne = false, size_t... I>
static ABPFOR_INLINE void unpack_delta_b16_emit(const unsigned char* __restrict in, uint32_t* __restrict out,
                                                uint32_t& acc, std::index_sequence<I...>)
{
    const auto step = [&](unsigned i)
    {
        acc += static_cast<uint32_t>(loadU16Fast(in + 2u * i));
        out[i] = acc + (MinusOne ? (i + 1u) : 0u);
    };
    (step(static_cast<unsigned>(I)), ...);
}

template <bool MinusOne = false>
static ABPFOR_INLINE const unsigned char* unpack_delta_b16_block(const unsigned char* in, uint32_t* out, uint32_t& acc)
{
    unpack_delta_b16_emit<MinusOne>(in, out, acc, std::make_index_sequence<32>{});
    return in + 64u;
}

template <unsigned B, unsigned Base, size_t I, bool MinusOne = false>
static ABPFOR_INLINE void unpack_delta_emit_one(const uint64_t* __restrict w, uint32_t* __restrict out, uint32_t& acc)
{
    constexpr unsigned idx = Base + static_cast<unsigned>(I);
    constexpr unsigned bitpos = static_cast<unsigned>(I) * B;
    constexpr unsigned wi = bitpos / 64u;
    constexpr unsigned sh = bitpos % 64u;
    constexpr uint32_t mask = static_cast<uint32_t>((uint64_t{1} << B) - 1u);

    uint64_t v = w[wi] >> sh;
    if constexpr (sh + B > 64u) v |= w[wi + 1u] << (64u - sh);

    acc += static_cast<uint32_t>(v) & mask;
    out[idx] = acc + (MinusOne ? (idx + 1u) : 0u);
}

template <unsigned B, unsigned Base, bool MinusOne = false, size_t... I>
static ABPFOR_INLINE void unpack_delta_emit(const uint64_t* __restrict w, uint32_t* __restrict out, uint32_t& acc,
                                            std::index_sequence<I...>)
{
    (unpack_delta_emit_one<B, Base, I, MinusOne>(w, out, acc), ...);
}

template <unsigned B, unsigned K, unsigned Base, bool MinusOne = false>
static ABPFOR_INLINE const unsigned char* unpack_delta_block(const unsigned char* __restrict in,
                                                             uint32_t* __restrict out, uint32_t& acc)
{
    constexpr unsigned total_bits = K * B;
    constexpr unsigned total_bytes = (total_bits + 7u) / 8u;
    constexpr unsigned word_count = (total_bits + 63u) / 64u;
    constexpr unsigned last_bytes = total_bytes - (word_count - 1u) * 8u;

    uint64_t w[word_count];
    const unsigned char* ip = in;
    for (unsigned i = 0; i + 1u < word_count; ++i)
    {
        w[i] = loadU64Fast(ip);
        ip += 8u;
    }
    if constexpr (last_bytes == 8u)
        w[word_count - 1u] = loadU64Fast(ip);
    else
        w[word_count - 1u] = load_partial<last_bytes>(ip);

    unpack_delta_emit<B, Base, MinusOne>(w, out, acc, std::make_index_sequence<K>{});
    return in + total_bytes;
}

template <unsigned B, bool MinusOne = false>
static const unsigned char* unpack_delta_b(const unsigned char* in, unsigned n, uint32_t* out, uint32_t start)
{
    uint32_t acc = start;
    uint32_t* end = out + (n & ~31u);
    while (out < end)
    {
        if constexpr (B == 16)
            in = unpack_delta_b16_block<MinusOne>(in, out, acc);
        else if constexpr (B == 8)
            in = unpack_delta_b8_block<MinusOne>(in, out, acc);
        else
            in = unpack_delta_block<B, 32, 0, MinusOne>(in, out, acc);
        acc += MinusOne ? 32 : 0; // shortcut: acc + 32 == out[31] after emit (delta1); delta0 needs no offset
        out += 32;
    }
    n &= 31u;
    if (n == 0u) return in;
    // Tail: inline small unpack<B> directly (zero indirect call + zero extra frame), then prefix-sum.
    const unsigned char* tail_end = unpack<B>(in, n, out);
    for (unsigned i = 0; i < n; ++i)
    {
        acc += out[i] + (MinusOne ? 1u : 0u);
        out[i] = acc;
    }
    return tail_end;
}

} // namespace abpfor::detail::bitops
