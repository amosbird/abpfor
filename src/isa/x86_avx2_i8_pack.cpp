// Split ISA TU: x86-64 AVX2 I8 pack/unpack (-mavx2 -mlzcnt -mpopcnt).
#define ABPFOR_SIMD_NS abpfor::isa::avx2
#define ABPFOR_NO_INLINE_TABLES 1
#include "simd/avx2_pack.h"
#undef ABPFOR_NO_INLINE_TABLES
#undef ABPFOR_SIMD_NS

#include "isa/isa_kernels.h"
#include "isa/table_macros.h"

namespace abpfor::isa::avx2
{

const UnpackIFn kUnpackI8Table[33] = ABPFOR_TABLE_33(unpackI8_impl);
const PackIFn kPackI8Table[33] = ABPFOR_TABLE_33(packI8_impl);

} // namespace abpfor::isa::avx2
