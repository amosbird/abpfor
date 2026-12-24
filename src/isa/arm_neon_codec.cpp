// AArch64 NEON backend codec.
#include "detail/codec_backend.h"
#include "isa/isa_kernels.h"

namespace abpfor::detail
{

namespace
{

struct NeonTraits : DefaultCodecHelpersT<NeonTraits>
{
    static ABPFOR_INLINE uint8_t* packI4(const uint32_t* in, uint8_t* out, unsigned b)
    {
        return isa::neon::kPackI4Table[b](in, out);
    }
    static ABPFOR_INLINE const uint8_t* unpackI4(const uint8_t* in, uint32_t* out, unsigned b)
    {
        return isa::neon::kUnpackI4Table[b](in, out);
    }
    template <bool Delta, bool Patch, bool MinusOne>
    static ABPFOR_INLINE void fusedDecodeI4(const uint8_t* in, uint32_t* out, unsigned b, uint32_t& carry,
                                            const uint64_t* bitmap, const uint32_t* residuals)
    {
        if constexpr (Delta && !Patch && !MinusOne)
            isa::neon::kFusedI4_d1_p0_m0[b](in, out, carry, bitmap, residuals);
        else if constexpr (Delta && !Patch && MinusOne)
            isa::neon::kFusedI4_d1_p0_m1[b](in, out, carry, bitmap, residuals);
        else if constexpr (!Delta && Patch)
            isa::neon::kFusedI4_d0_p1_m0[b](in, out, carry, bitmap, residuals);
        else if constexpr (Delta && Patch && !MinusOne)
            isa::neon::kFusedI4_d1_p1_m0[b](in, out, carry, bitmap, residuals);
        else
            isa::neon::kFusedI4_d1_p1_m1[b](in, out, carry, bitmap, residuals);
    }

    static ABPFOR_INLINE uint8_t* packI8(const uint32_t* in, uint8_t* out, unsigned b)
    {
        return isa::neon::kPackI8Table[b](in, out);
    }
    static ABPFOR_INLINE const uint8_t* unpackI8(const uint8_t* in, uint32_t* out, unsigned b)
    {
        return isa::neon::kUnpackI8Table[b](in, out);
    }
    template <bool Delta, bool Patch, bool MinusOne>
    static ABPFOR_INLINE void fusedDecodeI8(const uint8_t* in, uint32_t* out, unsigned b, uint32_t& carry,
                                            const uint64_t* bitmap, const uint32_t* residuals)
    {
        if constexpr (Delta && !Patch && !MinusOne)
            isa::neon::kFusedI8_d1_p0_m0[b](in, out, carry, bitmap, residuals);
        else if constexpr (Delta && !Patch && MinusOne)
            isa::neon::kFusedI8_d1_p0_m1[b](in, out, carry, bitmap, residuals);
        else if constexpr (!Delta && Patch)
            isa::neon::kFusedI8_d0_p1_m0[b](in, out, carry, bitmap, residuals);
        else if constexpr (Delta && Patch && !MinusOne)
            isa::neon::kFusedI8_d1_p1_m0[b](in, out, carry, bitmap, residuals);
        else
            isa::neon::kFusedI8_d1_p1_m1[b](in, out, carry, bitmap, residuals);
    }
};

constexpr BackendVTable kNeonVTable = CodecBackend<NeonTraits>::makeVTable("neon");

} // namespace

const BackendVTable& neonVTable() noexcept
{
    return kNeonVTable;
}

} // namespace abpfor::detail
