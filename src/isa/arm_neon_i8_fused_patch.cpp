// Split ISA TU: AArch64 NEON I8 fused decode with bitmap patching.
#define ABPFOR_SIMD_NS abpfor::isa::neon
#define ABPFOR_NO_INLINE_TABLES 1
#include "simd/neon_fused.h"
#undef ABPFOR_NO_INLINE_TABLES
#undef ABPFOR_SIMD_NS

#include "isa/isa_kernels.h"
#include "isa/table_macros.h"

namespace abpfor::isa::neon
{

const FusedIFn kFusedI8_d0_p1_m0[33] = ABPFOR_FUSED_TABLE_33(fusedDecodeI8_impl, false, true, false);
const FusedIFn kFusedI8_d1_p1_m0[33] = ABPFOR_FUSED_TABLE_33(fusedDecodeI8_impl, true, true, false);
const FusedIFn kFusedI8_d1_p1_m1[33] = ABPFOR_FUSED_TABLE_33(fusedDecodeI8_impl, true, true, true);

} // namespace abpfor::isa::neon
