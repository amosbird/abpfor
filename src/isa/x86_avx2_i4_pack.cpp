// Split ISA TU: x86-64 AVX2 (VEX-128) I4 pack/unpack (-mavx2 -mlzcnt -mpopcnt).
#define ABPFOR_SIMD_NS abpfor::isa::avx2
#define ABPFOR_NO_INLINE_TABLES 1
#include "simd/sse_pack.h"
#undef ABPFOR_NO_INLINE_TABLES
#undef ABPFOR_SIMD_NS

#include "isa/isa_kernels.h"
#include "isa/table_macros.h"

namespace abpfor::isa::avx2
{

const UnpackIFn kUnpackI4Table[33] = ABPFOR_TABLE_33(unpackI4_impl);
const PackIFn kPackI4Table[33] = ABPFOR_TABLE_33(packI4_impl);

} // namespace abpfor::isa::avx2
