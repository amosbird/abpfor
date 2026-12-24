#pragma once

// Extern function-pointer table declarations for split ISA kernel TUs.
// Each ISA backend codec TU includes this header (instead of the heavy SIMD
// template headers) so every .o stays small while every kernel call remains a
// single table-indexed indirect call with zero extra wrapper overhead.

#include "../core/arch.h"
#include "../core/pack.h"

#include <cstdint>

namespace abpfor::isa
{

using UnpackIFn = const uint8_t* (*)(const uint8_t*, uint32_t*);
using PackIFn = uint8_t* (*)(const uint32_t*, uint8_t*);
using FusedIFn = void (*)(const uint8_t*, uint32_t*, uint32_t&, const uint64_t*, const uint32_t*);

#if ABPFOR_ENABLE_X86_64_ISA

namespace sse42
{
extern const UnpackIFn kUnpackI4Table[33];
extern const PackIFn kPackI4Table[33];
extern const FusedIFn kFusedI4_d1_p0_m0[33];
extern const FusedIFn kFusedI4_d1_p0_m1[33];
extern const FusedIFn kFusedI4_d0_p1_m0[33];
extern const FusedIFn kFusedI4_d1_p1_m0[33];
extern const FusedIFn kFusedI4_d1_p1_m1[33];
} // namespace sse42

namespace avx2
{
extern const UnpackIFn kUnpackI4Table[33];
extern const PackIFn kPackI4Table[33];
extern const FusedIFn kFusedI4_d1_p0_m0[33];
extern const FusedIFn kFusedI4_d1_p0_m1[33];
extern const FusedIFn kFusedI4_d0_p1_m0[33];
extern const FusedIFn kFusedI4_d1_p1_m0[33];
extern const FusedIFn kFusedI4_d1_p1_m1[33];

extern const UnpackIFn kUnpackI8Table[33];
extern const PackIFn kPackI8Table[33];
extern const FusedIFn kFusedI8_d1_p0_m0[33];
extern const FusedIFn kFusedI8_d1_p0_m1[33];
extern const FusedIFn kFusedI8_d0_p1_m0[33];
extern const FusedIFn kFusedI8_d1_p1_m0[33];
extern const FusedIFn kFusedI8_d1_p1_m1[33];

extern const ::abpfor::detail::bitops::Pack32Fn kPack32Table[33];
extern const ::abpfor::detail::bitops::Unpack32Fn kUnpack32Table[33];
extern const ::abpfor::detail::bitops::UnpackDeltaFn kUnpack32DeltaTable[33];
extern const ::abpfor::detail::bitops::UnpackDelta64Fn kUnpackDelta64Table[65];
} // namespace avx2

#endif // ABPFOR_ENABLE_X86_64_ISA

#if ABPFOR_ENABLE_ARM64_ISA

namespace neon
{
extern const UnpackIFn kUnpackI4Table[33];
extern const PackIFn kPackI4Table[33];
extern const FusedIFn kFusedI4_d1_p0_m0[33];
extern const FusedIFn kFusedI4_d1_p0_m1[33];
extern const FusedIFn kFusedI4_d0_p1_m0[33];
extern const FusedIFn kFusedI4_d1_p1_m0[33];
extern const FusedIFn kFusedI4_d1_p1_m1[33];

extern const UnpackIFn kUnpackI8Table[33];
extern const PackIFn kPackI8Table[33];
extern const FusedIFn kFusedI8_d1_p0_m0[33];
extern const FusedIFn kFusedI8_d1_p0_m1[33];
extern const FusedIFn kFusedI8_d0_p1_m0[33];
extern const FusedIFn kFusedI8_d1_p1_m0[33];
extern const FusedIFn kFusedI8_d1_p1_m1[33];
} // namespace neon

#endif // ABPFOR_ENABLE_ARM64_ISA

} // namespace abpfor::isa
