// Split ISA TU: x86-64 AVX2 32-bit delta1 + unpack (B = 1..32, -mavx2 -mlzcnt -mpopcnt).
#include "core/pack32.h"
#include "isa/isa_kernels.h"

#include <immintrin.h>

namespace abpfor::isa::avx2
{

namespace
{

ABPFOR_INLINE __m256i inlanePrefixSum(__m256i v)
{
    v = _mm256_add_epi32(v, _mm256_slli_si256(v, 4));
    v = _mm256_add_epi32(v, _mm256_slli_si256(v, 8));
    __m256i lo = _mm256_permute2x128_si256(v, v, 0x08);
    return _mm256_add_epi32(v, _mm256_shuffle_epi32(lo, 0xFF));
}

ABPFOR_INLINE void prefixSumDelta1InPlace(uint32_t* out, unsigned n, uint32_t start)
{
    const __m256i bc7 = _mm256_set1_epi32(7);
    const __m256i eight = _mm256_set1_epi32(8);
    __m256i carry = _mm256_set1_epi32(static_cast<int>(start));
    __m256i ramp = _mm256_setr_epi32(1, 2, 3, 4, 5, 6, 7, 8);
    const __m256i ramp32 = _mm256_set1_epi32(32);

    unsigned i = 0;
    for (; i + 32u <= n; i += 32u)
    {
        __m256i a = inlanePrefixSum(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(out + i)));
        __m256i b = inlanePrefixSum(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(out + i + 8)));
        __m256i c = inlanePrefixSum(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(out + i + 16)));
        __m256i d = inlanePrefixSum(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(out + i + 24)));

        __m256i cb = _mm256_add_epi32(carry, _mm256_permutevar8x32_epi32(a, bc7));
        __m256i cc = _mm256_add_epi32(cb, _mm256_permutevar8x32_epi32(b, bc7));
        __m256i cd = _mm256_add_epi32(cc, _mm256_permutevar8x32_epi32(c, bc7));

        __m256i r1 = _mm256_add_epi32(ramp, eight);
        __m256i r2 = _mm256_add_epi32(r1, eight);
        __m256i r3 = _mm256_add_epi32(r2, eight);

        a = _mm256_add_epi32(a, carry);
        b = _mm256_add_epi32(b, cb);
        c = _mm256_add_epi32(c, cc);
        d = _mm256_add_epi32(d, cd);

        carry = _mm256_permutevar8x32_epi32(d, bc7);

        a = _mm256_add_epi32(a, ramp);
        b = _mm256_add_epi32(b, r1);
        c = _mm256_add_epi32(c, r2);
        d = _mm256_add_epi32(d, r3);
        ramp = _mm256_add_epi32(ramp, ramp32);

        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i), a);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i + 8), b);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i + 16), c);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i + 24), d);
    }
    for (; i + 8u <= n; i += 8u)
    {
        __m256i v = inlanePrefixSum(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(out + i)));
        v = _mm256_add_epi32(v, carry);
        __m256i o = _mm256_add_epi32(v, ramp);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i), o);
        carry = _mm256_permutevar8x32_epi32(v, bc7);
        ramp = _mm256_add_epi32(ramp, eight);
    }
    uint32_t acc = static_cast<uint32_t>(_mm256_extract_epi32(carry, 0));
    for (; i < n; ++i)
    {
        acc += out[i];
        out[i] = acc + i + 1u;
    }
}

using namespace abpfor::detail::bitops;

template <unsigned B>
const unsigned char* unpack_delta_avx2_b(const unsigned char* in, unsigned n, uint32_t* out, uint32_t start)
{
    if constexpr (plainUnpackIsByteAligned<B>())
    {
        const unsigned char* ip;
        if constexpr (B == 8 || B == 16 || B == 32)
            ip = unpack_b<B>(in, n, out);
        else
            ip = kUnpack32Table[B](in, n, out);
        prefixSumDelta1InPlace(out, n, start);
        return ip;
    }
    else
    {
        return unpack_delta_b<B, true>(in, n, out, start);
    }
}

} // namespace

const ::abpfor::detail::bitops::UnpackDeltaFn kUnpack32DeltaTable[33] = {
    nullptr,
    &unpack_delta_avx2_b<1>,  &unpack_delta_avx2_b<2>,  &unpack_delta_avx2_b<3>,  &unpack_delta_avx2_b<4>,
    &unpack_delta_avx2_b<5>,  &unpack_delta_avx2_b<6>,  &unpack_delta_avx2_b<7>,  &unpack_delta_avx2_b<8>,
    &unpack_delta_avx2_b<9>,  &unpack_delta_avx2_b<10>, &unpack_delta_avx2_b<11>, &unpack_delta_avx2_b<12>,
    &unpack_delta_avx2_b<13>, &unpack_delta_avx2_b<14>, &unpack_delta_avx2_b<15>, &unpack_delta_avx2_b<16>,
    &unpack_delta_avx2_b<17>, &unpack_delta_avx2_b<18>, &unpack_delta_avx2_b<19>, &unpack_delta_avx2_b<20>,
    &unpack_delta_avx2_b<21>, &unpack_delta_avx2_b<22>, &unpack_delta_avx2_b<23>, &unpack_delta_avx2_b<24>,
    &unpack_delta_avx2_b<25>, &unpack_delta_avx2_b<26>, &unpack_delta_avx2_b<27>, &unpack_delta_avx2_b<28>,
    &unpack_delta_avx2_b<29>, &unpack_delta_avx2_b<30>, &unpack_delta_avx2_b<31>, &unpack_delta_avx2_b<32>,
};

} // namespace abpfor::isa::avx2
