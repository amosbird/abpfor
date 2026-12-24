// Split ISA TU: x86-64 SSE4.2 I4 fused decode with bitmap patching (-msse4.2 -mpopcnt).
#define ABPFOR_SIMD_NS abpfor::isa::sse42
#define ABPFOR_NO_INLINE_TABLES 1
#include "simd/sse_fused.h"
#undef ABPFOR_NO_INLINE_TABLES
#undef ABPFOR_SIMD_NS

#include "isa/isa_kernels.h"
#include "isa/table_macros.h"

namespace abpfor::isa::sse42
{

const FusedIFn kFusedI4_d0_p1_m0[33] = ABPFOR_FUSED_TABLE_33(fusedDecodeI4_impl, false, true, false);
const FusedIFn kFusedI4_d1_p1_m0[33] = ABPFOR_FUSED_TABLE_33(fusedDecodeI4_impl, true, true, false);
const FusedIFn kFusedI4_d1_p1_m1[33] = ABPFOR_FUSED_TABLE_33(fusedDecodeI4_impl, true, true, true);

} // namespace abpfor::isa::sse42
