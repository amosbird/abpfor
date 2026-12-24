// Portable scalar backend (compiled with baseline flags on every architecture).
#include "detail/codec_backend.h"

#define ABPFOR_SIMD_NS abpfor::isa::scalar
#include "simd/scalar_interleaved.h"
#undef ABPFOR_SIMD_NS

namespace abpfor::detail
{

namespace
{

struct ScalarTraits : DefaultCodecHelpersT<ScalarTraits>
{
    static uint8_t* packI4(const uint32_t* in, uint8_t* out, unsigned b)
    {
        return isa::scalar::packI4(in, out, b);
    }
    static const uint8_t* unpackI4(const uint8_t* in, uint32_t* out, unsigned b)
    {
        return isa::scalar::unpackI4(in, out, b);
    }
    template <bool Delta, bool Patch, bool MinusOne>
    static void fusedDecodeI4(const uint8_t* in, uint32_t* out, unsigned b, uint32_t& carry, const uint64_t* bitmap,
                              const uint32_t* residuals)
    {
        isa::scalar::fusedDecodeI4<Delta, Patch, MinusOne>(in, out, b, carry, bitmap, residuals);
    }

    static uint8_t* packI8(const uint32_t* in, uint8_t* out, unsigned b)
    {
        return isa::scalar::packI8(in, out, b);
    }
    static const uint8_t* unpackI8(const uint8_t* in, uint32_t* out, unsigned b)
    {
        return isa::scalar::unpackI8(in, out, b);
    }
    template <bool Delta, bool Patch, bool MinusOne>
    static void fusedDecodeI8(const uint8_t* in, uint32_t* out, unsigned b, uint32_t& carry, const uint64_t* bitmap,
                              const uint32_t* residuals)
    {
        isa::scalar::fusedDecodeI8<Delta, Patch, MinusOne>(in, out, b, carry, bitmap, residuals);
    }
};

constexpr BackendVTable kScalarVTable = CodecBackend<ScalarTraits>::makeVTable("scalar");

} // namespace

const BackendVTable& scalarVTable() noexcept
{
    return kScalarVTable;
}

} // namespace abpfor::detail
