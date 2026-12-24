// x86-64 SSE4.2 backend codec (compiled with -msse4.2 -mpopcnt).
// Uses native SSE4.2 4-lane SIMD for b128 (I4) and SSE4.2-compiled scalar
// interleaved kernels for b256 (I8) on pre-AVX2 x86-64 CPUs.
#include "detail/codec_backend.h"
#include "isa/isa_kernels.h"

#define ABPFOR_SIMD_NS abpfor::isa::sse42_i8
#include "simd/scalar_interleaved.h"
#undef ABPFOR_SIMD_NS

namespace abpfor::detail
{

namespace
{

struct Sse42Traits : DefaultCodecHelpersT<Sse42Traits>
{
    static ABPFOR_INLINE uint8_t* packI4(const uint32_t* in, uint8_t* out, unsigned b)
    {
        return isa::sse42::kPackI4Table[b](in, out);
    }
    static ABPFOR_INLINE const uint8_t* unpackI4(const uint8_t* in, uint32_t* out, unsigned b)
    {
        return isa::sse42::kUnpackI4Table[b](in, out);
    }
    template <bool Delta, bool Patch, bool MinusOne>
    static ABPFOR_INLINE void fusedDecodeI4(const uint8_t* in, uint32_t* out, unsigned b, uint32_t& carry,
                                            const uint64_t* bitmap, const uint32_t* residuals)
    {
        if constexpr (Delta && !Patch && !MinusOne)
            isa::sse42::kFusedI4_d1_p0_m0[b](in, out, carry, bitmap, residuals);
        else if constexpr (Delta && !Patch && MinusOne)
            isa::sse42::kFusedI4_d1_p0_m1[b](in, out, carry, bitmap, residuals);
        else if constexpr (!Delta && Patch)
            isa::sse42::kFusedI4_d0_p1_m0[b](in, out, carry, bitmap, residuals);
        else if constexpr (Delta && Patch && !MinusOne)
            isa::sse42::kFusedI4_d1_p1_m0[b](in, out, carry, bitmap, residuals);
        else
            isa::sse42::kFusedI4_d1_p1_m1[b](in, out, carry, bitmap, residuals);
    }

    static ABPFOR_INLINE uint8_t* packI8(const uint32_t* in, uint8_t* out, unsigned b)
    {
        return isa::sse42_i8::packI8(in, out, b);
    }
    static ABPFOR_INLINE const uint8_t* unpackI8(const uint8_t* in, uint32_t* out, unsigned b)
    {
        return isa::sse42_i8::unpackI8(in, out, b);
    }
    template <bool Delta, bool Patch, bool MinusOne>
    static ABPFOR_INLINE void fusedDecodeI8(const uint8_t* in, uint32_t* out, unsigned b, uint32_t& carry,
                                            const uint64_t* bitmap, const uint32_t* residuals)
    {
        isa::sse42_i8::fusedDecodeI8<Delta, Patch, MinusOne>(in, out, b, carry, bitmap, residuals);
    }
};

constexpr BackendVTable kSse42VTable = CodecBackend<Sse42Traits>::makeVTable("sse42");

} // namespace

const BackendVTable& sse42VTable() noexcept
{
    return kSse42VTable;
}

} // namespace abpfor::detail
