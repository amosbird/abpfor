// Split ISA TU: x86-64 SSE4.2 I4 pack/unpack (compiled with -msse4.2 -mpopcnt).
#define ABPFOR_SIMD_NS abpfor::isa::sse42
#define ABPFOR_NO_INLINE_TABLES 1
#include "simd/sse_pack.h"
#undef ABPFOR_NO_INLINE_TABLES
#undef ABPFOR_SIMD_NS

#include "isa/isa_kernels.h"
#include "isa/table_macros.h"

namespace abpfor::isa::sse42
{

const UnpackIFn kUnpackI4Table[33] = ABPFOR_TABLE_33(unpackI4_impl);
const PackIFn kPackI4Table[33] = ABPFOR_TABLE_33(packI4_impl);

} // namespace abpfor::isa::sse42
