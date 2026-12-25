#pragma once

// Independent bit-by-bit reference wire-format decoder for abpfor.
//
// Implemented strictly from the documented wire specification (README.md) with
// ZERO calls into abpfor's own decoders. Comparing abpfor::encode output decoded
// by this independent oracle against the original input breaks any "shared bug"
// blind spot where encode and decode could otherwise cancel out, and enforces
// strict long-term on-disk wire compatibility across architectures and releases.

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace abpfor::wire_ref
{

inline constexpr uint8_t kTypeMask = 0xC0u;
inline constexpr uint8_t kBitsMask = 0x3Fu;
inline constexpr uint8_t kBitpackOnly = 0x00u;
inline constexpr uint8_t kBitmapOutlier = 0x40u;
inline constexpr uint8_t kSparseOutlier = 0x80u;
inline constexpr uint8_t kSpecial = 0xC0u;
inline constexpr unsigned kAllZero = 0u;
inline constexpr unsigned kRaw = 63u;

inline constexpr size_t refPackedBytes(unsigned n, unsigned b) noexcept
{
    return (static_cast<size_t>(n) * static_cast<size_t>(b) + 7u) / 8u;
}

inline uint64_t readBitsLe(const uint8_t* buf, size_t bufLen, size_t bitOff, unsigned width, bool& ok) noexcept
{
    uint64_t v = 0;
    for (unsigned k = 0; k < width; ++k)
    {
        const size_t bp = bitOff + k;
        const size_t byteIdx = bp >> 3;
        if (byteIdx >= bufLen)
        {
            ok = false;
            return 0;
        }
        const uint64_t bit = (static_cast<uint64_t>(buf[byteIdx]) >> (bp & 7u)) & 1ull;
        v |= (bit << k);
    }
    return v;
}

template <typename T>
inline bool decodeSequentialBits(const uint8_t* buf, size_t avail, unsigned n, unsigned b, T* out,
                                 size_t& consumed) noexcept
{
    const size_t need = refPackedBytes(n, b);
    if (need > avail) return false;
    if (b == 0u)
    {
        for (unsigned i = 0; i < n; ++i) out[i] = T(0);
        consumed = 0u;
        return true;
    }
    bool ok = true;
    for (unsigned i = 0; i < n; ++i)
    {
        out[i] = static_cast<T>(readBitsLe(buf, need, static_cast<size_t>(i) * b, b, ok));
        if (!ok) return false;
    }
    // Determinism invariant: any unused trailing high bits in the final partial byte must be 0.
    const size_t totalBits = static_cast<size_t>(n) * b;
    const unsigned remBits = static_cast<unsigned>(totalBits & 7u);
    if (remBits != 0u)
    {
        const uint8_t lastByte = buf[need - 1u];
        if ((lastByte >> remBits) != 0u) return false;
    }
    consumed = need;
    return true;
}

template <unsigned Lanes, typename T>
inline bool decodeInterleavedBits(const uint8_t* buf, size_t avail, unsigned b, T* out, size_t& consumed) noexcept
{
    constexpr unsigned BS = 32u * Lanes;
    const size_t need = refPackedBytes(BS, b);
    if (need > avail) return false;
    if (b == 0u)
    {
        for (unsigned i = 0; i < BS; ++i) out[i] = T(0);
        consumed = 0u;
        return true;
    }
    if constexpr (sizeof(T) == 8)
    {
        if (b > 32u) return decodeSequentialBits<T>(buf, avail, BS, b, out, consumed);
    }

    // 32 groups x Lanes 32-bit LE words per stripe; group g in lane L sits at bit g*b in lane L's word stream.
    for (unsigned g = 0; g < 32u; ++g)
    {
        const unsigned laneBitStart = g * b;
        for (unsigned lane = 0; lane < Lanes; ++lane)
        {
            uint32_t v = 0;
            for (unsigned k = 0; k < b; ++k)
            {
                const unsigned lb = laneBitStart + k;
                const unsigned stripe = lb >> 5;
                const unsigned bitInWord = lb & 31u;
                const size_t wordByte = (static_cast<size_t>(stripe) * Lanes + lane) * 4u;
                const size_t byteIdx = wordByte + (bitInWord >> 3);
                if (byteIdx >= need) return false;
                const uint32_t bit = (static_cast<uint32_t>(buf[byteIdx]) >> (bitInWord & 7u)) & 1u;
                v |= (bit << k);
            }
            out[g * Lanes + lane] = static_cast<T>(v);
        }
    }
    consumed = need;
    return true;
}

template <typename T>
inline void applyReferenceUndelta(T* out, unsigned n, unsigned mode, T& carry) noexcept
{
    if (mode == 0u) return;
    if (mode == 1u)
    {
        for (unsigned i = 0; i < n; ++i)
        {
            carry = static_cast<T>(carry + out[i]);
            out[i] = carry;
        }
    }
    else
    {
        for (unsigned i = 0; i < n; ++i)
        {
            carry = static_cast<T>(carry + out[i] + T(1));
            out[i] = carry;
        }
    }
}

// Decode a single block (either interleaved BS=128/256 or scalar tail when isInterleaved==false).
template <typename T, unsigned BS, bool IsInterleaved>
inline bool decodeBlockRef(const uint8_t* buf, size_t avail, unsigned n, unsigned mode, T* out, T& carry,
                           size_t& consumed) noexcept
{
    constexpr unsigned W = sizeof(T) * 8u;
    constexpr unsigned Lanes = BS / 32u;
    if (avail < 1u) return false;

    const uint8_t h = buf[0];
    const uint8_t type = h & kTypeMask;
    const unsigned b = h & kBitsMask;
    size_t pos = 1u;

    if (type == kSpecial)
    {
        if (b == kAllZero)
        {
            for (unsigned i = 0; i < n; ++i) out[i] = T(0);
        }
        else if (b == kRaw)
        {
            const size_t rawBytes = static_cast<size_t>(n) * sizeof(T);
            if (pos + rawBytes > avail) return false;
            for (unsigned i = 0; i < n; ++i)
            {
                T val = T(0);
                for (unsigned byte = 0; byte < sizeof(T); ++byte)
                    val |= static_cast<T>(buf[pos + i * sizeof(T) + byte]) << (byte * 8u);
                out[i] = val;
            }
            pos += rawBytes;
        }
        else
        {
            const unsigned vb = (b + 7u) >> 3;
            if (vb == 0u || vb > sizeof(T) || pos + vb > avail) return false;
            T val = T(0);
            for (unsigned byte = 0; byte < vb; ++byte)
                val |= static_cast<T>(buf[pos + byte]) << (byte * 8u);
            pos += vb;
            for (unsigned i = 0; i < n; ++i) out[i] = val;
        }
        applyReferenceUndelta<T>(out, n, mode, carry);
        consumed = pos;
        return true;
    }

    if (type == kBitpackOnly)
    {
        if (b >= W) return false;
        size_t baseConsumed = 0;
        bool ok = false;
        if constexpr (IsInterleaved)
            ok = decodeInterleavedBits<Lanes, T>(buf + pos, avail - pos, b, out, baseConsumed);
        else
            ok = decodeSequentialBits<T>(buf + pos, avail - pos, n, b, out, baseConsumed);
        if (!ok) return false;
        pos += baseConsumed;
        applyReferenceUndelta<T>(out, n, mode, carry);
        consumed = pos;
        return true;
    }

    if (type == kBitmapOutlier)
    {
        if (pos + 1u > avail) return false;
        const unsigned pb = buf[pos++];
        if (b + pb > W || pb == 0u) return false;
        const unsigned bitmapBytes = (n + 7u) / 8u;
        if (pos + bitmapBytes > avail) return false;
        const uint8_t* bitmap = buf + pos;
        pos += bitmapBytes;

        unsigned oc = 0;
        for (unsigned i = 0; i < n; ++i)
        {
            if ((bitmap[i >> 3] >> (i & 7u)) & 1u) ++oc;
        }
        // Check unused trailing bits in final bitmap byte are 0
        if ((n & 7u) != 0u && (bitmap[bitmapBytes - 1u] >> (n & 7u)) != 0u) return false;

        T residuals[256];
        size_t resConsumed = 0;
        if (!decodeSequentialBits<T>(buf + pos, avail - pos, oc, pb, residuals, resConsumed)) return false;
        pos += resConsumed;

        size_t baseConsumed = 0;
        bool ok = false;
        if constexpr (IsInterleaved)
            ok = decodeInterleavedBits<Lanes, T>(buf + pos, avail - pos, b, out, baseConsumed);
        else
            ok = decodeSequentialBits<T>(buf + pos, avail - pos, n, b, out, baseConsumed);
        if (!ok) return false;
        pos += baseConsumed;

        unsigned ri = 0;
        for (unsigned i = 0; i < n; ++i)
        {
            if ((bitmap[i >> 3] >> (i & 7u)) & 1u)
            {
                out[i] |= static_cast<T>(residuals[ri++] << b);
            }
        }
        applyReferenceUndelta<T>(out, n, mode, carry);
        consumed = pos;
        return true;
    }

    if (type == kSparseOutlier)
    {
        if (pos + 2u > avail) return false;
        const unsigned pb = buf[pos++];
        const unsigned oc = buf[pos++];
        if (b + pb > W || pb == 0u || oc == 0u || oc > n) return false;
        if (pos + oc > avail) return false;
        const uint8_t* positions = buf + pos;
        pos += oc;

        T residuals[256];
        size_t resConsumed = 0;
        if (!decodeSequentialBits<T>(buf + pos, avail - pos, oc, pb, residuals, resConsumed)) return false;
        pos += resConsumed;

        size_t baseConsumed = 0;
        bool ok = false;
        if constexpr (IsInterleaved)
            ok = decodeInterleavedBits<Lanes, T>(buf + pos, avail - pos, b, out, baseConsumed);
        else
            ok = decodeSequentialBits<T>(buf + pos, avail - pos, n, b, out, baseConsumed);
        if (!ok) return false;
        pos += baseConsumed;

        for (unsigned i = 0; i < oc; ++i)
        {
            const unsigned idx = positions[i];
            if (idx >= n) return false;
            out[idx] |= static_cast<T>(residuals[i] << b);
        }
        applyReferenceUndelta<T>(out, n, mode, carry);
        consumed = pos;
        return true;
    }

    return false;
}

// Verify an entire encoded stream/block/tail buffer against `expected[0..n-1]`:
//   apiKind: 0 = Block (n == BS), 1 = Stream (any n), 2 = Tail (1 <= n < BS)
template <typename T, unsigned BS>
inline bool verifyWireMatchesInput(const uint8_t* encoded, size_t encLen, unsigned apiKind, unsigned mode,
                                   const T* expected, unsigned n, T start, T* scratchOut) noexcept
{
    T carry = start;
    size_t pos = 0;
    if (apiKind == 0u)
    {
        if (n != BS) return false;
        size_t c = 0;
        if (!decodeBlockRef<T, BS, true>(encoded, encLen, BS, mode, scratchOut, carry, c)) return false;
        pos = c;
    }
    else if (apiKind == 2u)
    {
        if (n == 0u || n >= BS) return false;
        size_t c = 0;
        if (!decodeBlockRef<T, BS, false>(encoded, encLen, n, mode, scratchOut, carry, c)) return false;
        pos = c;
    }
    else
    {
        unsigned elem = 0;
        while (n - elem >= BS)
        {
            size_t c = 0;
            if (!decodeBlockRef<T, BS, true>(encoded + pos, encLen - pos, BS, mode, scratchOut + elem, carry, c))
                return false;
            pos += c;
            elem += BS;
        }
        if (elem < n)
        {
            size_t c = 0;
            if (!decodeBlockRef<T, BS, false>(encoded + pos, encLen - pos, n - elem, mode, scratchOut + elem, carry, c))
                return false;
            pos += c;
        }
    }

    if (pos != encLen) return false;
    if (n > 0u && std::memcmp(scratchOut, expected, static_cast<size_t>(n) * sizeof(T)) != 0) return false;
    return true;
}

} // namespace abpfor::wire_ref
