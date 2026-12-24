// Split ISA TU: x86-64 AVX2 SLP-vectorized 32-bit bitunpack (B = 1..32, -mavx2 -mlzcnt -mpopcnt).
#include "core/pack32.h"
#include "isa/isa_kernels.h"

namespace abpfor::isa::avx2
{

using namespace abpfor::detail::bitops;

const Unpack32Fn kUnpack32Table[33] = {
    nullptr,       &unpack_b<1>,  &unpack_b<2>,  &unpack_b<3>,  &unpack_b<4>,  &unpack_b<5>,  &unpack_b<6>,
    &unpack_b<7>,  &unpack_b<8>,  &unpack_b<9>,  &unpack_b<10>, &unpack_b<11>, &unpack_b<12>, &unpack_b<13>,
    &unpack_b<14>, &unpack_b<15>, &unpack_b<16>, &unpack_b<17>, &unpack_b<18>, &unpack_b<19>, &unpack_b<20>,
    &unpack_b<21>, &unpack_b<22>, &unpack_b<23>, &unpack_b<24>, &unpack_b<25>, &unpack_b<26>, &unpack_b<27>,
    &unpack_b<28>, &unpack_b<29>, &unpack_b<30>, &unpack_b<31>, &unpack_b<32>,
};

} // namespace abpfor::isa::avx2
