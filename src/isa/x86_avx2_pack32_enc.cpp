// Split ISA TU: x86-64 AVX2 SLP-vectorized 32-bit bitpack (B = 1..32, -mavx2 -mlzcnt -mpopcnt).
#include "core/pack32.h"
#include "isa/isa_kernels.h"

namespace abpfor::isa::avx2
{

using namespace abpfor::detail::bitops;

const Pack32Fn kPack32Table[33] = {
    nullptr,     &pack_b<1>,  &pack_b<2>,  &pack_b<3>,  &pack_b<4>,  &pack_b<5>,  &pack_b<6>,  &pack_b<7>,  &pack_b<8>,
    &pack_b<9>,  &pack_b<10>, &pack_b<11>, &pack_b<12>, &pack_b<13>, &pack_b<14>, &pack_b<15>, &pack_b<16>, &pack_b<17>,
    &pack_b<18>, &pack_b<19>, &pack_b<20>, &pack_b<21>, &pack_b<22>, &pack_b<23>, &pack_b<24>, &pack_b<25>, &pack_b<26>,
    &pack_b<27>, &pack_b<28>, &pack_b<29>, &pack_b<30>, &pack_b<31>, &pack_b<32>,
};

} // namespace abpfor::isa::avx2
