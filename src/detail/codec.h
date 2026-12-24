#pragma once

// Internal compatibility header for tests and benchmarks that use the legacy
// template API (encode<Layout, Delta>, decode<Layout, Delta>, encodeBlockI4/I8,
// decodeBlockI4/I8).
//
// Full-block interleaved calls forward to the dynamically-dispatched public
// abpfor::b128 / abpfor::b256 library entrypoints — no host ISA flags required
// on test translation units.

#include "abpfor.h"
#include "core/block.h"
#include "core/delta.h"
#include "detail/codec_backend.h"
#include "isa/isa_kernels.h"

#define ABPFOR_SIMD_NS abpfor::detail::compat_scalar
#include "simd/scalar_interleaved.h"
#undef ABPFOR_SIMD_NS

#include <cstddef>
#include <cstdint>
#include <span>

namespace abpfor::detail
{

struct CompatScalarTraits : DefaultCodecHelpersT<CompatScalarTraits>
{
    static uint8_t* packI4(const uint32_t* in, uint8_t* out, unsigned b) { return compat_scalar::packI4(in, out, b); }
    static const uint8_t* unpackI4(const uint8_t* in, uint32_t* out, unsigned b) { return compat_scalar::unpackI4(in, out, b); }
    template <bool Delta, bool Patch, bool MinusOne>
    static void fusedDecodeI4(const uint8_t* in, uint32_t* out, unsigned b, uint32_t& carry, const uint64_t* bitmap,
                              const uint32_t* residuals)
    {
        compat_scalar::fusedDecodeI4<Delta, Patch, MinusOne>(in, out, b, carry, bitmap, residuals);
    }

    static uint8_t* packI8(const uint32_t* in, uint8_t* out, unsigned b) { return compat_scalar::packI8(in, out, b); }
    static const uint8_t* unpackI8(const uint8_t* in, uint32_t* out, unsigned b) { return compat_scalar::unpackI8(in, out, b); }
    template <bool Delta, bool Patch, bool MinusOne>
    static void fusedDecodeI8(const uint8_t* in, uint32_t* out, unsigned b, uint32_t& carry, const uint64_t* bitmap,
                              const uint32_t* residuals)
    {
        compat_scalar::fusedDecodeI8<Delta, Patch, MinusOne>(in, out, b, carry, bitmap, residuals);
    }
};

template <typename T>
static inline unsigned collectOutliers(const T* in, unsigned n, unsigned b, T baseMask, uint8_t* positions,
                                       T* residuals, T& orOutliers)
{
    return DefaultCodecHelpersT<CompatScalarTraits>::collectOutliers(in, n, b, baseMask, positions, residuals,
                                                                     orOutliers);
}

template <typename T, unsigned BlockSize>
inline uint8_t* packInterleaved(const T* in, uint8_t* out, unsigned b,
                                uint8_t* (*packI)(const uint32_t*, uint8_t*, unsigned))
{
    if constexpr (std::is_same_v<T, uint32_t>)
        return packI(in, out, b);
    else if (b <= 32)
    {
        alignas(32) uint32_t tmp[BlockSize];
        for (unsigned i = 0; i < BlockSize; ++i) tmp[i] = static_cast<uint32_t>(in[i]);
        return packI(tmp, out, b);
    }
    else
        return pack(in, BlockSize, out, b);
}

template <typename T> inline size_t encodeBlockI4(const T* in, unsigned n, uint8_t* out)
{
    if (n == 128) return abpfor::b128::encodeBlock(in, out);
    return CodecBackend<CompatScalarTraits>::encodeBlockI<128>(in, n, out);
}

template <typename T> inline size_t encodeBlockI8(const T* in, unsigned n, uint8_t* out)
{
    if (n == 256) return abpfor::b256::encodeBlock(in, out);
    return CodecBackend<CompatScalarTraits>::encodeBlockI<256>(in, n, out);
}

template <typename T, bool MinusOne = false>
inline size_t decodeBlockI4(const uint8_t* in, unsigned n, T* out, T& carry)
{
    if (n == 128)
    {
        size_t sz = MinusOne ? abpfor::b128::decodeBlockDelta1(in, out, carry)
                             : abpfor::b128::decodeBlockDelta0(in, out, carry);
        carry = out[127];
        return sz;
    }
    return CodecBackend<CompatScalarTraits>::decodeBlockI<128, T, true, MinusOne>(in, n, out, carry);
}

template <typename T> inline size_t decodeBlockI4(const uint8_t* in, unsigned n, T* out)
{
    if (n == 128) return abpfor::b128::decodeBlock(in, out);
    T unused{};
    return CodecBackend<CompatScalarTraits>::decodeBlockI<128, T, false, false>(in, n, out, unused);
}

template <typename T, bool MinusOne = false>
inline size_t decodeBlockI8(const uint8_t* in, unsigned n, T* out, T& carry)
{
    if (n == 256)
    {
        size_t sz = MinusOne ? abpfor::b256::decodeBlockDelta1(in, out, carry)
                             : abpfor::b256::decodeBlockDelta0(in, out, carry);
        carry = out[255];
        return sz;
    }
    return CodecBackend<CompatScalarTraits>::decodeBlockI<256, T, true, MinusOne>(in, n, out, carry);
}

template <typename T> inline size_t decodeBlockI8(const uint8_t* in, unsigned n, T* out)
{
    if (n == 256) return abpfor::b256::decodeBlock(in, out);
    T unused{};
    return CodecBackend<CompatScalarTraits>::decodeBlockI<256, T, false, false>(in, n, out, unused);
}

} // namespace abpfor::detail

namespace abpfor
{

inline uint8_t* packI4(const uint32_t* in, uint8_t* out, unsigned b)
{
#if ABPFOR_ENABLE_X86_64_ISA
    if (detail::cpuSupportsAvx2()) return isa::avx2::kPackI4Table[b](in, out);
    if (detail::cpuSupportsSse42()) return isa::sse42::kPackI4Table[b](in, out);
#elif ABPFOR_ENABLE_ARM64_ISA
    if (detail::cpuSupportsNeon()) return isa::neon::kPackI4Table[b](in, out);
#endif
    return detail::compat_scalar::packI4(in, out, b);
}

inline const uint8_t* unpackI4(const uint8_t* in, uint32_t* out, unsigned b)
{
#if ABPFOR_ENABLE_X86_64_ISA
    if (detail::cpuSupportsAvx2()) return isa::avx2::kUnpackI4Table[b](in, out);
    if (detail::cpuSupportsSse42()) return isa::sse42::kUnpackI4Table[b](in, out);
#elif ABPFOR_ENABLE_ARM64_ISA
    if (detail::cpuSupportsNeon()) return isa::neon::kUnpackI4Table[b](in, out);
#endif
    return detail::compat_scalar::unpackI4(in, out, b);
}

inline uint8_t* packI8(const uint32_t* in, uint8_t* out, unsigned b)
{
#if ABPFOR_ENABLE_X86_64_ISA
    if (detail::cpuSupportsAvx2()) return isa::avx2::kPackI8Table[b](in, out);
#elif ABPFOR_ENABLE_ARM64_ISA
    if (detail::cpuSupportsNeon()) return isa::neon::kPackI8Table[b](in, out);
#endif
    return detail::compat_scalar::packI8(in, out, b);
}

inline const uint8_t* unpackI8(const uint8_t* in, uint32_t* out, unsigned b)
{
#if ABPFOR_ENABLE_X86_64_ISA
    if (detail::cpuSupportsAvx2()) return isa::avx2::kUnpackI8Table[b](in, out);
#elif ABPFOR_ENABLE_ARM64_ISA
    if (detail::cpuSupportsNeon()) return isa::neon::kUnpackI8Table[b](in, out);
#endif
    return detail::compat_scalar::unpackI8(in, out, b);
}

template <typename T> constexpr size_t maxCompressedSize(size_t n)
{
    return n * sizeof(T) + (n / 128 + 2) * 4;
}

enum class Layout : uint8_t { Scalar, Interleave4, Interleave8 };
enum class Delta : uint8_t { None, Delta0, Delta1 };

template <Layout L, Delta D, typename T>
inline size_t encode(std::span<const T> in, uint8_t* out, T start, unsigned blockSize = 0)
{
    const unsigned n = static_cast<unsigned>(in.size());
    const T* ptr = in.data();

    if constexpr (L == Layout::Interleave4)
    {
        if constexpr (D == Delta::Delta1) return b128::encodeDelta1(ptr, n, out, start);
        else if constexpr (D == Delta::Delta0) return b128::encodeDelta0(ptr, n, out, start);
        else return b128::encode(ptr, n, out);
    }
    else if constexpr (L == Layout::Interleave8)
    {
        if constexpr (D == Delta::Delta1) return b256::encodeDelta1(ptr, n, out, start);
        else if constexpr (D == Delta::Delta0) return b256::encodeDelta0(ptr, n, out, start);
        else return b256::encode(ptr, n, out);
    }
    else
    {
        const unsigned BS = blockSize > 0 ? blockSize : 128;
        uint8_t* op = out;
        unsigned pos = 0;
        T s = start;
        while (n - pos >= BS)
        {
            if constexpr (D == Delta::Delta1)
            {
                op += encodeBlockDelta1(ptr + pos, BS, op, s);
                s = ptr[pos + BS - 1];
            }
            else if constexpr (D == Delta::Delta0)
            {
                op += encodeBlockDelta0(ptr + pos, BS, op, s);
                s = ptr[pos + BS - 1];
            }
            else
            {
                op += encodeBlock(ptr + pos, BS, op);
            }
            pos += BS;
        }
        if (unsigned tail = n - pos; tail > 0)
        {
            if constexpr (D == Delta::Delta1) op += encodeBlockDelta1(ptr + pos, tail, op, s);
            else if constexpr (D == Delta::Delta0) op += encodeBlockDelta0(ptr + pos, tail, op, s);
            else op += encodeBlock(ptr + pos, tail, op);
        }
        return static_cast<size_t>(op - out);
    }
}

template <Layout L, Delta D, typename T>
inline size_t decode(const uint8_t* in, std::span<T> out, T start, unsigned blockSize = 0)
{
    const unsigned n = static_cast<unsigned>(out.size());
    T* ptr = out.data();

    if constexpr (L == Layout::Interleave4)
    {
        if constexpr (D == Delta::Delta1) return b128::decodeDelta1(in, n, ptr, start);
        else if constexpr (D == Delta::Delta0) return b128::decodeDelta0(in, n, ptr, start);
        else return b128::decode(in, n, ptr);
    }
    else if constexpr (L == Layout::Interleave8)
    {
        if constexpr (D == Delta::Delta1) return b256::decodeDelta1(in, n, ptr, start);
        else if constexpr (D == Delta::Delta0) return b256::decodeDelta0(in, n, ptr, start);
        else return b256::decode(in, n, ptr);
    }
    else
    {
        const unsigned BS = blockSize > 0 ? blockSize : 128;
        const uint8_t* ip = in;
        unsigned pos = 0;
        T carry = start;
        while (n - pos >= BS)
        {
            if constexpr (D == Delta::Delta1)
            {
                ip += decodeBlockDelta1(ip, BS, ptr + pos, carry);
                carry = ptr[pos + BS - 1];
            }
            else if constexpr (D == Delta::Delta0)
            {
                ip += decodeBlockDelta0(ip, BS, ptr + pos, carry);
                carry = ptr[pos + BS - 1];
            }
            else
            {
                ip += decodeBlock(ip, BS, ptr + pos);
            }
            pos += BS;
        }
        if (unsigned tail = n - pos; tail > 0)
        {
            if constexpr (D == Delta::Delta1) ip += decodeBlockDelta1(ip, tail, ptr + pos, carry);
            else if constexpr (D == Delta::Delta0) ip += decodeBlockDelta0(ip, tail, ptr + pos, carry);
            else ip += decodeBlock(ip, tail, ptr + pos);
        }
        return static_cast<size_t>(ip - in);
    }
}

template <Layout L, typename T>
inline size_t encode(std::span<const T> in, uint8_t* out, unsigned blockSize = 0)
{
    return encode<L, Delta::None>(in, out, T(0), blockSize);
}

template <Layout L, typename T>
inline size_t decode(const uint8_t* in, std::span<T> out, unsigned blockSize = 0)
{
    return decode<L, Delta::None>(in, out, T(0), blockSize);
}

} // namespace abpfor
