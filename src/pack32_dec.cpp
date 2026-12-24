// Split TU: 32-bit baseline scalar bitunpack (B = 1..32).
#include "core/pack32.h"

namespace abpfor::detail::bitops
{

const Unpack32Fn unpack32_table_scalar[33] = {
    nullptr,       &unpack_b<1>,  &unpack_b<2>,  &unpack_b<3>,  &unpack_b<4>,  &unpack_b<5>,  &unpack_b<6>,
    &unpack_b<7>,  &unpack_b<8>,  &unpack_b<9>,  &unpack_b<10>, &unpack_b<11>, &unpack_b<12>, &unpack_b<13>,
    &unpack_b<14>, &unpack_b<15>, &unpack_b<16>, &unpack_b<17>, &unpack_b<18>, &unpack_b<19>, &unpack_b<20>,
    &unpack_b<21>, &unpack_b<22>, &unpack_b<23>, &unpack_b<24>, &unpack_b<25>, &unpack_b<26>, &unpack_b<27>,
    &unpack_b<28>, &unpack_b<29>, &unpack_b<30>, &unpack_b<31>, &unpack_b<32>,
};

} // namespace abpfor::detail::bitops
