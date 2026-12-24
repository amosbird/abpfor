#pragma once

// Parameterized interleaved block codec (I4 = 128 elements, I8 = 256 elements).
//
// Instantiated once per ISA backend in src/isa/{scalar,x86_sse42,x86_avx2,arm_neon}_codec.cpp.
// Stream loops live inside each backend TU so a stream encode/decode pays only ONE
// indirect vtable call at entry, then runs straight-line ISA-tuned code across all blocks.

#include "core/bits.h"
#include "core/block.h"
#include "core/cost.h"
#include "core/delta.h"
#include "core/pack.h"
#include "detail/dispatch.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace abpfor::detail
{

// Traits contract for CodecBackend<Traits>:
//   static uint8_t* packI4(const uint32_t* in, uint8_t* out, unsigned b);
//   static const uint8_t* unpackI4(const uint8_t* in, uint32_t* out, unsigned b);
//   template <bool Delta, bool Patch, bool MinusOne>
//   static void fusedDecodeI4(const uint8_t* in, uint32_t* out, unsigned b, uint32_t& carry,
//                             const uint64_t* bitmap, const uint32_t* residuals);
//
//   static uint8_t* packI8(const uint32_t* in, uint8_t* out, unsigned b);
//   static const uint8_t* unpackI8(const uint8_t* in, uint32_t* out, unsigned b);
//   template <bool Delta, bool Patch, bool MinusOne>
//   static void fusedDecodeI8(const uint8_t* in, uint32_t* out, unsigned b, uint32_t& carry,
//                             const uint64_t* bitmap, const uint32_t* residuals);
//
//   template <typename T>
//   static unsigned collectOutliers(const T* in, unsigned n, unsigned b, T baseMask,
//                                   uint8_t* positions, T* residuals, T& orOutliers);
//   template <typename T>
//   static void fillRamp(T* out, unsigned n, T start);
//
//   static constexpr bool kHasFusedI8BitmapEncode;
//   static size_t encodeBitmapI8Full32(const uint32_t* in, uint8_t* out, unsigned b); // if kHasFusedI8BitmapEncode

// Shared default scalar helpers parameterized on DerivedTraits so they inherit
// internal linkage from each backend's anonymous-namespace Traits struct (zero
// cross-ISA COMDAT weak symbols across -mavx2 / -msse4.2 / baseline TUs).
template <typename DerivedTag> struct DefaultCodecHelpersT
{
    static constexpr bool kHasFusedI8BitmapEncode = false;

    static size_t encodeBitmapI8Full32(const uint32_t*, uint8_t*, unsigned) { return 0; }

    template <typename T>
    static ABPFOR_INLINE unsigned collectOutliers(const T* in, unsigned n, unsigned b, T baseMask, uint8_t* positions,
                                                  T* residuals, T& orOutliers)
    {
        unsigned oc = 0;
        T orAcc = 0;
        for (unsigned i = 0; i < n; ++i)
        {
            T v = in[i];
            if (v > baseMask)
            {
                positions[oc] = static_cast<uint8_t>(i);
                residuals[oc] = v >> b;
                orAcc |= v;
                ++oc;
            }
        }
        orOutliers = orAcc;
        return oc;
    }

    template <typename T>
    static ABPFOR_INLINE void fillRamp(T* out, unsigned n, T start)
    {
        for (unsigned i = 0; i < n; ++i) out[i] = start + T(i + 1);
    }
};

template <typename Traits> struct CodecBackend
{
    // Narrow uint64_t -> uint32_t for b <= 32, fall back to scalar pack<uint64_t> for b > 32.
    template <typename T, unsigned BS>
    static uint8_t* packInterleaved(const T* in, uint8_t* out, unsigned b)
    {
        if constexpr (std::is_same_v<T, uint32_t>)
        {
            if constexpr (BS == 128) return Traits::packI4(in, out, b);
            else return Traits::packI8(in, out, b);
        }
        else
        {
            if (b <= 32)
            {
                alignas(32) uint32_t tmp[BS];
                for (unsigned i = 0; i < BS; ++i) tmp[i] = static_cast<uint32_t>(in[i]);
                if constexpr (BS == 128) return Traits::packI4(tmp, out, b);
                else return Traits::packI8(tmp, out, b);
            }
            return pack(in, BS, out, b);
        }
    }

    // Widen uint32_t -> uint64_t for b <= 32, fall back to scalar unpack<uint64_t> for b > 32.
    template <typename T, unsigned BS>
    static const uint8_t* unpackInterleaved(const uint8_t* in, T* out, unsigned b)
    {
        if constexpr (std::is_same_v<T, uint32_t>)
        {
            if constexpr (BS == 128) return Traits::unpackI4(in, out, b);
            else return Traits::unpackI8(in, out, b);
        }
        else
        {
            if (b <= 32)
            {
                alignas(32) uint32_t tmp[BS];
                const uint8_t* ret;
                if constexpr (BS == 128) ret = Traits::unpackI4(in, tmp, b);
                else ret = Traits::unpackI8(in, tmp, b);
                for (unsigned i = 0; i < BS; ++i) out[i] = tmp[i];
                return ret;
            }
            return unpack(in, BS, out, b);
        }
    }

    template <typename T>
    static void applyBitmapPatch(T* out, const uint8_t* bitmapPtr, unsigned bitmapBytes, const T* residuals, unsigned b)
    {
        unsigned ri = 0;
        for (unsigned wi = 0; wi < bitmapBytes / 8; ++wi)
        {
            uint64_t word = loadu<uint64_t>(bitmapPtr + wi * 8);
            while (word)
            {
                unsigned bit = static_cast<unsigned>(__builtin_ctzll(word));
                unsigned pos = wi * 64 + bit;
                out[pos] |= residuals[ri++] << b;
                word &= word - 1;
            }
        }
    }

    template <typename T>
    static void applySparsePatch(T* out, const uint8_t* posPtr, unsigned oc, const T* residuals, unsigned b)
    {
        for (unsigned i = 0; i < oc; ++i) out[posPtr[i]] |= residuals[i] << b;
    }

    // --- Out-of-line outlier decode helpers (keeps ~1 KiB scratch off fast-path stack frame) ---

    template <unsigned BS, bool UseDelta, bool MinusOne>
    static ABPFOR_NOINLINE const uint8_t* decodeBitmapOutliersU32(const uint8_t* ip, unsigned n, uint32_t* out,
                                                                  uint32_t& carry, unsigned b)
    {
        constexpr unsigned Words = BS / 64;
        unsigned pb = *ip++;
        unsigned bitmapBytes = n / 8;
        const uint8_t* bitmapPtr = ip;
        ip += bitmapBytes;

        alignas(32) uint64_t bmp64[Words];
        unsigned oc = 0;
        for (unsigned w = 0; w < bitmapBytes / 8; ++w)
        {
            uint64_t word = loadu<uint64_t>(bitmapPtr + w * 8);
            bmp64[w] = word;
            oc += static_cast<unsigned>(__builtin_popcountll(word));
        }

        alignas(32) uint32_t residuals[BS];
        ip = unpack(ip, oc, residuals, pb);

        if constexpr (UseDelta)
        {
            uint32_t c = carry;
            if constexpr (BS == 128) Traits::template fusedDecodeI4<true, true, MinusOne>(ip, out, b, c, bmp64, residuals);
            else Traits::template fusedDecodeI8<true, true, MinusOne>(ip, out, b, c, bmp64, residuals);
            carry = c;
        }
        else
        {
            uint32_t d = 0;
            if constexpr (BS == 128) Traits::template fusedDecodeI4<false, true, false>(ip, out, b, d, bmp64, residuals);
            else Traits::template fusedDecodeI8<false, true, false>(ip, out, b, d, bmp64, residuals);
        }
        return ip + packedBytes(n, b);
    }

    template <bool UseDelta, bool MinusOne>
    static ABPFOR_NOINLINE const uint8_t* decodeBitmapOutliersI4Full(const uint8_t* ip, uint32_t* out, uint32_t& carry,
                                                                     unsigned b)
    {
        unsigned pb = *ip++;
        alignas(32) uint64_t bmp64[2];
        bmp64[0] = loadu<uint64_t>(ip);
        bmp64[1] = loadu<uint64_t>(ip + 8);
        ip += 16;
        unsigned oc = static_cast<unsigned>(__builtin_popcountll(bmp64[0]) + __builtin_popcountll(bmp64[1]));

        alignas(32) uint32_t residuals[128];
        ip = unpack(ip, oc, residuals, pb);

        uint32_t c = carry;
        constexpr bool effMinusOne = UseDelta ? MinusOne : false;
        Traits::template fusedDecodeI4<UseDelta, true, effMinusOne>(ip, out, b, c, bmp64, residuals);
        if constexpr (UseDelta) carry = c;
        return ip + packedBytes(128, b);
    }

    template <unsigned BS, bool UseDelta, bool MinusOne>
    static ABPFOR_NOINLINE const uint8_t* decodeSparseOutliersU32(const uint8_t* ip, unsigned n, uint32_t* out,
                                                                  uint32_t& carry, unsigned b)
    {
        constexpr unsigned Words = BS / 64;
        unsigned pb = *ip++;
        unsigned oc = *ip++;
        const uint8_t* posPtr = ip;
        ip += oc;

        alignas(32) uint32_t residuals[BS];
        ip = unpack(ip, oc, residuals, pb);

        if constexpr (UseDelta)
        {
            alignas(32) uint64_t bmp64[Words] = {};
            for (unsigned i = 0; i < oc; ++i) bmp64[posPtr[i] / 64] |= uint64_t(1) << (posPtr[i] % 64);
            uint32_t c = carry;
            if constexpr (BS == 128) Traits::template fusedDecodeI4<true, true, MinusOne>(ip, out, b, c, bmp64, residuals);
            else Traits::template fusedDecodeI8<true, true, MinusOne>(ip, out, b, c, bmp64, residuals);
            carry = c;
        }
        else
        {
            // Without delta, patch commutes with unpack: use plain unpackI4/unpackI8
            // directly (eliminating the redundant fusedDecode<false, false, *> table).
            if constexpr (BS == 128) Traits::unpackI4(ip, out, b);
            else Traits::unpackI8(ip, out, b);
            applySparsePatch(out, posPtr, oc, residuals, b);
        }
        return ip + packedBytes(n, b);
    }

    // --- Interleaved block encode (BS = 128 -> I4, BS = 256 -> I8) ---

    template <unsigned BS, typename T>
    static size_t encodeBlockI(const T* in, unsigned n, uint8_t* out)
    {
        static_assert(BS == 128 || BS == 256);
        static_assert(std::is_same_v<T, uint32_t> || std::is_same_v<T, uint64_t>);
        constexpr unsigned W = kMaxBits<T>;

        unsigned pbx;
        unsigned b = optimalWidth(in, n, &pbx);
        uint8_t* op = out;

        if (b == 0 && pbx == 0)
        {
            *op++ = hdr::kSpecial | hdr::kAllZero;
            return static_cast<size_t>(op - out);
        }

        if (pbx == W + 2)
        {
            if (b >= hdr::kRaw)
            {
                *op++ = hdr::kSpecial | hdr::kRaw;
                std::memcpy(op, in, n * sizeof(T));
                op += n * sizeof(T);
            }
            else
            {
                *op++ = hdr::kSpecial | static_cast<uint8_t>(b);
                unsigned vb = (b + 7u) >> 3;
                storeLeBytes<T>(op, in[0], vb);
                op += vb;
            }
            return static_cast<size_t>(op - out);
        }

        if (pbx == 0)
        {
            if (b >= W)
            {
                *op++ = hdr::kSpecial | hdr::kRaw;
                std::memcpy(op, in, n * sizeof(T));
                op += n * sizeof(T);
                return static_cast<size_t>(op - out);
            }
            *op++ = hdr::kBitpackOnly | static_cast<uint8_t>(b);
            op = packInterleaved<T, BS>(in, op, b);
            return static_cast<size_t>(op - out);
        }

        if constexpr (BS == 256 && std::is_same_v<T, uint32_t> && Traits::kHasFusedI8BitmapEncode)
        {
            if (n == 256 && pbx == W + 1)
                return Traits::encodeBitmapI8Full32(in, out, b);
        }

        T baseMask = mask<T>(b);
        uint8_t positions[BS];
        T residuals[BS];
        T orOutliers;
        unsigned oc = Traits::collectOutliers(in, n, b, baseMask, positions, residuals, orOutliers);
        unsigned maxBits = bitwidth(orOutliers);
        unsigned pb = (pbx == W + 1) ? (maxBits - b) : pbx;

        alignas(32) T masked[BS];
        for (unsigned i = 0; i < n; ++i) masked[i] = in[i] & baseMask;

        if (pbx == W + 1) // Bitmap
        {
            *op++ = hdr::kBitmapOutlier | static_cast<uint8_t>(b);
            *op++ = static_cast<uint8_t>(pb);
            unsigned bitmapBytes = n / 8;
            std::memset(op, 0, bitmapBytes);
            for (unsigned i = 0; i < oc; ++i) op[positions[i] >> 3] |= uint8_t(1) << (positions[i] & 7);
            op += bitmapBytes;
            op = pack(residuals, oc, op, pb);
            op = packInterleaved<T, BS>(masked, op, b);
        }
        else // Sparse
        {
            *op++ = hdr::kSparseOutlier | static_cast<uint8_t>(b);
            *op++ = static_cast<uint8_t>(pb);
            *op++ = static_cast<uint8_t>(oc);
            std::memcpy(op, positions, oc);
            op += oc;
            op = pack(residuals, oc, op, pb);
            op = packInterleaved<T, BS>(masked, op, b);
        }

        return static_cast<size_t>(op - out);
    }

    // --- Interleaved block decode (BS = 128 -> I4, BS = 256 -> I8) ---

    template <unsigned BS, typename T, bool UseDelta, bool MinusOne>
    static size_t decodeBlockI(const uint8_t* in, unsigned n, T* out, T& carry)
    {
        static_assert(BS == 128 || BS == 256);
        static_assert(std::is_same_v<T, uint32_t> || std::is_same_v<T, uint64_t>);

        const uint8_t* ip = in;
        uint8_t h = *ip++;
        uint8_t type = h & hdr::kTypeMask;
        unsigned b = h & hdr::kBitsMask;

        if (type == hdr::kSpecial)
        {
            if (b == hdr::kAllZero)
            {
                if constexpr (UseDelta)
                {
                    if constexpr (MinusOne)
                    {
                        Traits::fillRamp(out, n, carry);
                        carry += T(n);
                    }
                    else
                    {
                        for (unsigned i = 0; i < n; ++i) out[i] = carry;
                    }
                }
                else
                    std::memset(out, 0, n * sizeof(T));
                return static_cast<size_t>(ip - in);
            }
            if (b != hdr::kRaw)
            {
                unsigned valBytes = (b + 7u) >> 3;
                T val = loadLeBytes<T>(ip, valBytes) & mask<T>(b);
                ip += valBytes;
                if constexpr (UseDelta)
                {
                    T inc = MinusOne ? (val + 1) : val;
                    for (unsigned i = 0; i < n; ++i) out[i] = carry + inc * T(i + 1);
                    carry += inc * T(n);
                }
                else
                    for (unsigned i = 0; i < n; ++i) out[i] = val;
                return static_cast<size_t>(ip - in);
            }
            // hdr::kRaw
            std::memcpy(out, ip, n * sizeof(T));
            ip += n * sizeof(T);
            if constexpr (UseDelta)
            {
                if constexpr (MinusOne) { undelta(out, n, carry); carry = out[n - 1]; }
                else undelta0(out, n, carry);
            }
            return static_cast<size_t>(ip - in);
        }

        if constexpr (std::is_same_v<T, uint32_t>)
        {
            if (type == hdr::kBitpackOnly)
            {
                if constexpr (UseDelta)
                {
                    uint32_t c = carry;
                    if constexpr (BS == 128)
                        Traits::template fusedDecodeI4<true, false, MinusOne>(ip, out, b, c, nullptr, nullptr);
                    else
                        Traits::template fusedDecodeI8<true, false, MinusOne>(ip, out, b, c, nullptr, nullptr);
                    carry = c;
                }
                else
                {
                    if constexpr (BS == 128) Traits::unpackI4(ip, out, b);
                    else Traits::unpackI8(ip, out, b);
                }
                ip += packedBytes(n, b);
                return static_cast<size_t>(ip - in);
            }

            if (type == hdr::kBitmapOutlier)
            {
                if constexpr (BS == 128)
                {
                    if (n == 128)
                        ip = decodeBitmapOutliersI4Full<UseDelta, MinusOne>(ip, out, carry, b);
                    else
                        ip = decodeBitmapOutliersU32<128, UseDelta, MinusOne>(ip, n, out, carry, b);
                }
                else
                {
                    ip = decodeBitmapOutliersU32<256, UseDelta, MinusOne>(ip, n, out, carry, b);
                }
                return static_cast<size_t>(ip - in);
            }

            if (type == hdr::kSparseOutlier)
            {
                ip = decodeSparseOutliersU32<BS, UseDelta, MinusOne>(ip, n, out, carry, b);
                return static_cast<size_t>(ip - in);
            }
        }
        else // uint64_t
        {
            if (type == hdr::kBitpackOnly)
            {
                unpackInterleaved<T, BS>(ip, out, b);
                ip += packedBytes(n, b);
                if constexpr (UseDelta)
                {
                    if constexpr (MinusOne) { undelta(out, n, carry); carry = out[n - 1]; }
                    else undelta0(out, n, carry);
                }
                return static_cast<size_t>(ip - in);
            }

            if (type == hdr::kBitmapOutlier)
            {
                unsigned pb = *ip++;
                unsigned bitmapBytes = n / 8;
                const uint8_t* bitmapPtr = ip;
                ip += bitmapBytes;
                unsigned oc = 0;
                for (unsigned w = 0; w < bitmapBytes / 8; ++w)
                    oc += static_cast<unsigned>(__builtin_popcountll(loadu<uint64_t>(bitmapPtr + w * 8)));

                alignas(32) T residuals[BS];
                ip = unpack(ip, oc, residuals, pb);

                unpackInterleaved<T, BS>(ip, out, b);
                ip += packedBytes(n, b);

                applyBitmapPatch(out, bitmapPtr, bitmapBytes, residuals, b);
                if constexpr (UseDelta)
                {
                    if constexpr (MinusOne) { undelta(out, n, carry); carry = out[n - 1]; }
                    else undelta0(out, n, carry);
                }
                return static_cast<size_t>(ip - in);
            }

            if (type == hdr::kSparseOutlier)
            {
                unsigned pb = *ip++;
                unsigned oc = *ip++;
                const uint8_t* posPtr = ip;
                ip += oc;

                alignas(32) T residuals[BS];
                ip = unpack(ip, oc, residuals, pb);

                unpackInterleaved<T, BS>(ip, out, b);
                ip += packedBytes(n, b);

                applySparsePatch(out, posPtr, oc, residuals, b);
                if constexpr (UseDelta)
                {
                    if constexpr (MinusOne) { undelta(out, n, carry); carry = out[n - 1]; }
                    else undelta0(out, n, carry);
                }
                return static_cast<size_t>(ip - in);
            }
        }

        return 0;
    }

    // --- Single-block API entrypoints ---

    template <unsigned BS, typename T>
    static size_t apiEncodeBlock(const T* in, uint8_t* out)
    {
        return encodeBlockI<BS>(in, BS, out);
    }

    template <unsigned BS, typename T>
    static size_t apiEncodeBlockDelta0(const T* in, uint8_t* out, T start)
    {
        T tmp[BS];
        delta0(in, BS, tmp, start);
        return encodeBlockI<BS>(tmp, BS, out);
    }

    template <unsigned BS, typename T>
    static size_t apiEncodeBlockDelta1(const T* in, uint8_t* out, T start)
    {
        T tmp[BS];
        delta(in, BS, tmp, start);
        return encodeBlockI<BS>(tmp, BS, out);
    }

    template <unsigned BS, typename T>
    static size_t apiDecodeBlock(const uint8_t* in, T* out)
    {
        T unused{};
        return decodeBlockI<BS, T, false, false>(in, BS, out, unused);
    }

    template <unsigned BS, typename T>
    static size_t apiDecodeBlockDelta0(const uint8_t* in, T* out, T start)
    {
        T carry = start;
        return decodeBlockI<BS, T, true, false>(in, BS, out, carry);
    }

    template <unsigned BS, typename T>
    static size_t apiDecodeBlockDelta1(const uint8_t* in, T* out, T start)
    {
        T carry = start;
        return decodeBlockI<BS, T, true, true>(in, BS, out, carry);
    }

    // --- Tail API entrypoints (compiled per ISA backend so optimalWidth uses lzcnt/AVX2) ---

    template <typename T> static size_t apiEncodeTail(const T* in, unsigned n, uint8_t* out)
    {
        return abpfor::encodeBlock(in, n, out);
    }
    template <typename T> static size_t apiEncodeTailDelta0(const T* in, unsigned n, uint8_t* out, T start)
    {
        return abpfor::encodeBlockDelta0(in, n, out, start);
    }
    template <typename T> static size_t apiEncodeTailDelta1(const T* in, unsigned n, uint8_t* out, T start)
    {
        return abpfor::encodeBlockDelta1(in, n, out, start);
    }
    template <typename T> static size_t apiDecodeTail(const uint8_t* in, unsigned n, T* out)
    {
        return abpfor::decodeBlock(in, n, out);
    }
    template <typename T> static size_t apiDecodeTailDelta0(const uint8_t* in, unsigned n, T* out, T carry)
    {
        return abpfor::decodeBlockDelta0(in, n, out, carry);
    }
    template <typename T> static size_t apiDecodeTailDelta1(const uint8_t* in, unsigned n, T* out, T carry)
    {
        return abpfor::decodeBlockDelta1(in, n, out, carry);
    }

    // --- Stream API entrypoints (while (n - pos >= BS) avoids unsigned pos + BS overflow) ---

    template <unsigned BS, typename T>
    static size_t apiEncode(const T* in, unsigned n, uint8_t* out)
    {
        uint8_t* op = out;
        unsigned pos = 0;
        while (n - pos >= BS) { op += encodeBlockI<BS>(in + pos, BS, op); pos += BS; }
        if (pos < n) op += abpfor::encodeBlock(in + pos, n - pos, op);
        return static_cast<size_t>(op - out);
    }

    template <unsigned BS, typename T>
    static size_t apiEncodeDelta0(const T* in, unsigned n, uint8_t* out, T start)
    {
        uint8_t* op = out;
        unsigned pos = 0;
        T s = start;
        T tmp[BS];
        while (n - pos >= BS)
        {
            delta0(in + pos, BS, tmp, s);
            s = in[pos + BS - 1];
            op += encodeBlockI<BS>(tmp, BS, op);
            pos += BS;
        }
        if (pos < n) op += abpfor::encodeBlockDelta0(in + pos, n - pos, op, s);
        return static_cast<size_t>(op - out);
    }

    template <unsigned BS, typename T>
    static size_t apiEncodeDelta1(const T* in, unsigned n, uint8_t* out, T start)
    {
        uint8_t* op = out;
        unsigned pos = 0;
        T s = start;
        T tmp[BS];
        while (n - pos >= BS)
        {
            delta(in + pos, BS, tmp, s);
            s = in[pos + BS - 1];
            op += encodeBlockI<BS>(tmp, BS, op);
            pos += BS;
        }
        if (pos < n) op += abpfor::encodeBlockDelta1(in + pos, n - pos, op, s);
        return static_cast<size_t>(op - out);
    }

    template <unsigned BS, typename T>
    static size_t apiDecode(const uint8_t* in, unsigned n, T* out)
    {
        const uint8_t* ip = in;
        unsigned pos = 0;
        T unused{};
        while (n - pos >= BS) { ip += decodeBlockI<BS, T, false, false>(ip, BS, out + pos, unused); pos += BS; }
        if (pos < n) ip += abpfor::decodeBlock(ip, n - pos, out + pos);
        return static_cast<size_t>(ip - in);
    }

    template <unsigned BS, typename T>
    static size_t apiDecodeDelta0(const uint8_t* in, unsigned n, T* out, T start)
    {
        const uint8_t* ip = in;
        unsigned pos = 0;
        T carry = start;
        while (n - pos >= BS) { ip += decodeBlockI<BS, T, true, false>(ip, BS, out + pos, carry); pos += BS; }
        if (pos < n) ip += abpfor::decodeBlockDelta0(ip, n - pos, out + pos, carry);
        return static_cast<size_t>(ip - in);
    }

    template <unsigned BS, typename T>
    static size_t apiDecodeDelta1(const uint8_t* in, unsigned n, T* out, T start)
    {
        const uint8_t* ip = in;
        unsigned pos = 0;
        T carry = start;
        while (n - pos >= BS) { ip += decodeBlockI<BS, T, true, true>(ip, BS, out + pos, carry); pos += BS; }
        if (pos < n) ip += abpfor::decodeBlockDelta1(ip, n - pos, out + pos, carry);
        return static_cast<size_t>(ip - in);
    }

    static constexpr BackendVTable makeVTable(const char* name)
    {
        return BackendVTable{
            name,
            // b128 single block u32
            &apiEncodeBlock<128, uint32_t>,
            &apiEncodeBlockDelta0<128, uint32_t>,
            &apiEncodeBlockDelta1<128, uint32_t>,
            &apiDecodeBlock<128, uint32_t>,
            &apiDecodeBlockDelta0<128, uint32_t>,
            &apiDecodeBlockDelta1<128, uint32_t>,
            // b128 single block u64
            &apiEncodeBlock<128, uint64_t>,
            &apiEncodeBlockDelta0<128, uint64_t>,
            &apiEncodeBlockDelta1<128, uint64_t>,
            &apiDecodeBlock<128, uint64_t>,
            &apiDecodeBlockDelta0<128, uint64_t>,
            &apiDecodeBlockDelta1<128, uint64_t>,
            // b128 stream u32
            &apiEncode<128, uint32_t>,
            &apiEncodeDelta0<128, uint32_t>,
            &apiEncodeDelta1<128, uint32_t>,
            &apiDecode<128, uint32_t>,
            &apiDecodeDelta0<128, uint32_t>,
            &apiDecodeDelta1<128, uint32_t>,
            // b128 stream u64
            &apiEncode<128, uint64_t>,
            &apiEncodeDelta0<128, uint64_t>,
            &apiEncodeDelta1<128, uint64_t>,
            &apiDecode<128, uint64_t>,
            &apiDecodeDelta0<128, uint64_t>,
            &apiDecodeDelta1<128, uint64_t>,
            // b256 single block u32
            &apiEncodeBlock<256, uint32_t>,
            &apiEncodeBlockDelta0<256, uint32_t>,
            &apiEncodeBlockDelta1<256, uint32_t>,
            &apiDecodeBlock<256, uint32_t>,
            &apiDecodeBlockDelta0<256, uint32_t>,
            &apiDecodeBlockDelta1<256, uint32_t>,
            // b256 single block u64
            &apiEncodeBlock<256, uint64_t>,
            &apiEncodeBlockDelta0<256, uint64_t>,
            &apiEncodeBlockDelta1<256, uint64_t>,
            &apiDecodeBlock<256, uint64_t>,
            &apiDecodeBlockDelta0<256, uint64_t>,
            &apiDecodeBlockDelta1<256, uint64_t>,
            // b256 stream u32
            &apiEncode<256, uint32_t>,
            &apiEncodeDelta0<256, uint32_t>,
            &apiEncodeDelta1<256, uint32_t>,
            &apiDecode<256, uint32_t>,
            &apiDecodeDelta0<256, uint32_t>,
            &apiDecodeDelta1<256, uint32_t>,
            // b256 stream u64
            &apiEncode<256, uint64_t>,
            &apiEncodeDelta0<256, uint64_t>,
            &apiEncodeDelta1<256, uint64_t>,
            &apiDecode<256, uint64_t>,
            &apiDecodeDelta0<256, uint64_t>,
            &apiDecodeDelta1<256, uint64_t>,
            // tail u32
            &apiEncodeTail<uint32_t>,
            &apiEncodeTailDelta0<uint32_t>,
            &apiEncodeTailDelta1<uint32_t>,
            &apiDecodeTail<uint32_t>,
            &apiDecodeTailDelta0<uint32_t>,
            &apiDecodeTailDelta1<uint32_t>,
            // tail u64
            &apiEncodeTail<uint64_t>,
            &apiEncodeTailDelta0<uint64_t>,
            &apiEncodeTailDelta1<uint64_t>,
            &apiDecodeTail<uint64_t>,
            &apiDecodeTailDelta0<uint64_t>,
            &apiDecodeTailDelta1<uint64_t>,
        };
    }
};

} // namespace abpfor::detail
