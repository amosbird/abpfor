// Split ISA TU: x86-64 AVX2 (VEX-128) I4 fused decode without patching (-mavx2 -mlzcnt -mpopcnt).
#define ABPFOR_SIMD_NS abpfor::isa::avx2
#define ABPFOR_NO_INLINE_TABLES 1
#include "simd/sse_fused.h"
#undef ABPFOR_NO_INLINE_TABLES
#undef ABPFOR_SIMD_NS

#include "isa/isa_kernels.h"
#include "isa/table_macros.h"

namespace abpfor::isa::avx2
{

const FusedIFn kFusedI4_d1_p0_m0[33] = ABPFOR_FUSED_TABLE_33(fusedDecodeI4_impl, true, false, false);
const FusedIFn kFusedI4_d1_p0_m1[33] = ABPFOR_FUSED_TABLE_33(fusedDecodeI4_impl, true, false, true);

} // namespace abpfor::isa::avx2
