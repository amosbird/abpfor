// Split ISA TU: AArch64 NEON I4 pack/unpack.
#define ABPFOR_SIMD_NS abpfor::isa::neon
#define ABPFOR_NO_INLINE_TABLES 1
#include "simd/neon_pack.h"
#undef ABPFOR_NO_INLINE_TABLES
#undef ABPFOR_SIMD_NS

#include "isa/isa_kernels.h"
#include "isa/table_macros.h"

namespace abpfor::isa::neon
{

const UnpackIFn kUnpackI4Table[33] = ABPFOR_TABLE_33(unpackI4_impl);
const PackIFn kPackI4Table[33] = ABPFOR_TABLE_33(packI4_impl);

} // namespace abpfor::isa::neon
