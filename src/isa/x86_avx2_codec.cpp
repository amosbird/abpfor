// x86-64 AVX2 backend codec (compiled with -mavx2 -mlzcnt -mpopcnt).
// Provides AVX2-accelerated I4 (VEX-128), I8 (256-bit), outlier collection,
// fused I8 bitmap encode, ramp fill, and 2-level prefix sum for scalar delta1.
#include "detail/codec_backend.h"
#include "isa/isa_kernels.h"

#include <immintrin.h>

namespace abpfor::detail
{

namespace
{

struct Avx2Traits
{
    static constexpr bool kHasFusedI8BitmapEncode = true;

    static ABPFOR_INLINE uint8_t* packI4(const uint32_t* in, uint8_t* out, unsigned b)
    {
        return isa::avx2::kPackI4Table[b](in, out);
    }
    static ABPFOR_INLINE const uint8_t* unpackI4(const uint8_t* in, uint32_t* out, unsigned b)
    {
        return isa::avx2::kUnpackI4Table[b](in, out);
    }
    template <bool Delta, bool Patch, bool MinusOne>
    static ABPFOR_INLINE void fusedDecodeI4(const uint8_t* in, uint32_t* out, unsigned b, uint32_t& carry,
                                            const uint64_t* bitmap, const uint32_t* residuals)
    {
        if constexpr (Delta && !Patch && !MinusOne)
            isa::avx2::kFusedI4_d1_p0_m0[b](in, out, carry, bitmap, residuals);
        else if constexpr (Delta && !Patch && MinusOne)
            isa::avx2::kFusedI4_d1_p0_m1[b](in, out, carry, bitmap, residuals);
        else if constexpr (!Delta && Patch)
            isa::avx2::kFusedI4_d0_p1_m0[b](in, out, carry, bitmap, residuals);
        else if constexpr (Delta && Patch && !MinusOne)
            isa::avx2::kFusedI4_d1_p1_m0[b](in, out, carry, bitmap, residuals);
        else
            isa::avx2::kFusedI4_d1_p1_m1[b](in, out, carry, bitmap, residuals);
    }

    static ABPFOR_INLINE uint8_t* packI8(const uint32_t* in, uint8_t* out, unsigned b)
    {
        return isa::avx2::kPackI8Table[b](in, out);
    }
    static ABPFOR_INLINE const uint8_t* unpackI8(const uint8_t* in, uint32_t* out, unsigned b)
    {
        return isa::avx2::kUnpackI8Table[b](in, out);
    }
    template <bool Delta, bool Patch, bool MinusOne>
    static ABPFOR_INLINE void fusedDecodeI8(const uint8_t* in, uint32_t* out, unsigned b, uint32_t& carry,
                                            const uint64_t* bitmap, const uint32_t* residuals)
    {
        if constexpr (Delta && !Patch && !MinusOne)
            isa::avx2::kFusedI8_d1_p0_m0[b](in, out, carry, bitmap, residuals);
        else if constexpr (Delta && !Patch && MinusOne)
            isa::avx2::kFusedI8_d1_p0_m1[b](in, out, carry, bitmap, residuals);
        else if constexpr (!Delta && Patch)
            isa::avx2::kFusedI8_d0_p1_m0[b](in, out, carry, bitmap, residuals);
        else if constexpr (Delta && Patch && !MinusOne)
            isa::avx2::kFusedI8_d1_p1_m0[b](in, out, carry, bitmap, residuals);
        else
            isa::avx2::kFusedI8_d1_p1_m1[b](in, out, carry, bitmap, residuals);
    }

    template <typename T>
    static ABPFOR_INLINE unsigned collectOutliers(const T* in, unsigned n, unsigned b, T baseMask, uint8_t* positions,
                                                  T* residuals, T& orOutliers)
    {
        if constexpr (std::is_same_v<T, uint32_t>)
        {
            if (n % 32 == 0 && n <= 256)
            {
                const __m256i sign = _mm256_set1_epi32(static_cast<int>(0x80000000u));
                const __m256i lim = _mm256_set1_epi32(static_cast<int>(baseMask ^ 0x80000000u));
                const unsigned nw = n / 32;

                uint32_t maskWords[8];
                __m256i acc = _mm256_setzero_si256();
                for (unsigned w = 0; w < nw; ++w)
                {
                    uint32_t m = 0;
                    for (unsigned j = 0; j < 4; ++j)
                    {
                        __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in + w * 32 + j * 8));
                        __m256i gt = _mm256_cmpgt_epi32(_mm256_xor_si256(v, sign), lim);
                        acc = _mm256_or_si256(acc, _mm256_and_si256(v, gt));
                        m |= static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(gt))) << (j * 8);
                    }
                    maskWords[w] = m;
                }

                alignas(32) uint32_t lanes[8];
                _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), acc);
                uint32_t orAcc = 0;
                for (unsigned k = 0; k < 8; ++k) orAcc |= lanes[k];

                unsigned oc = 0;
                for (unsigned w = 0; w < nw; ++w)
                {
                    uint32_t m = maskWords[w];
                    while (m)
                    {
                        unsigned idx = w * 32 + static_cast<unsigned>(__builtin_ctz(m));
                        positions[oc] = static_cast<uint8_t>(idx);
                        residuals[oc] = in[idx] >> b;
                        ++oc;
                        m &= m - 1;
                    }
                }
                orOutliers = orAcc;
                return oc;
            }
        }
        return DefaultCodecHelpersT<Avx2Traits>::collectOutliers(in, n, b, baseMask, positions, residuals, orOutliers);
    }

    template <typename T>
    static ABPFOR_INLINE void fillRamp(T* out, unsigned n, T start)
    {
        if constexpr (std::is_same_v<T, uint32_t>)
        {
            if (n % 8 == 0)
            {
                __m256i v = _mm256_add_epi32(_mm256_set1_epi32(static_cast<int>(start)),
                                             _mm256_setr_epi32(1, 2, 3, 4, 5, 6, 7, 8));
                const __m256i step = _mm256_set1_epi32(8);
                for (unsigned i = 0; i < n; i += 8)
                {
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i), v);
                    v = _mm256_add_epi32(v, step);
                }
                return;
            }
        }
        DefaultCodecHelpersT<Avx2Traits>::fillRamp(out, n, start);
    }

    static ABPFOR_NOINLINE size_t encodeBitmapI8Full32(const uint32_t* in, uint8_t* out, unsigned b)
    {
        constexpr unsigned N = 256;
        const uint32_t baseMask = mask<uint32_t>(b);
        alignas(32) uint32_t base[N], residuals[N], orLanes[8];
        uint8_t bitmap[N / 8];
        const __m256i maskVector = _mm256_set1_epi32(static_cast<int>(baseMask));
        __m256i orVector = _mm256_setzero_si256();
        unsigned count = 0;

        for (unsigned i = 0; i < N; i += 8)
        {
            const __m256i values = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in + i));
            _mm256_store_si256(reinterpret_cast<__m256i*>(base + i), _mm256_and_si256(values, maskVector));
            const __m256i high = _mm256_andnot_si256(maskVector, values);
            orVector = _mm256_or_si256(orVector, high);
            unsigned bits = static_cast<unsigned>(~_mm256_movemask_ps(_mm256_castsi256_ps(
                                _mm256_cmpeq_epi32(high, _mm256_setzero_si256()))))
                            & 0xffu;
            bitmap[i / 8] = static_cast<uint8_t>(bits);
            while (bits)
            {
                const unsigned lane = static_cast<unsigned>(__builtin_ctz(bits));
                residuals[count++] = in[i + lane] >> b;
                bits &= bits - 1;
            }
        }

        _mm256_store_si256(reinterpret_cast<__m256i*>(orLanes), orVector);
        uint32_t outlierOr = 0;
        for (uint32_t lane : orLanes) outlierOr |= lane;
        const unsigned maxBits = bitwidth(outlierOr);
        const unsigned pb = maxBits - b;

        uint8_t* op = out;
        *op++ = hdr::kBitmapOutlier | static_cast<uint8_t>(b);
        *op++ = static_cast<uint8_t>(pb);
        std::memcpy(op, bitmap, sizeof(bitmap));
        op += sizeof(bitmap);
        op = pack(residuals, count, op, pb);
        op = packI8(base, op, b);
        return static_cast<size_t>(op - out);
    }
};

constexpr BackendVTable kAvx2VTable = CodecBackend<Avx2Traits>::makeVTable("avx2");

} // namespace

const BackendVTable& avx2VTable() noexcept
{
    return kAvx2VTable;
}

} // namespace abpfor::detail
