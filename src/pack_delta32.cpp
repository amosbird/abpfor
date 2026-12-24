// Split TU: 32-bit baseline fused delta1 + unpack (B = 1..32).
#include "core/pack32.h"

namespace abpfor::detail::bitops
{

const UnpackDeltaFn unpack32_delta_table_scalar[33] = {
    nullptr,
    &unpack_delta_b<1, true>,  &unpack_delta_b<2, true>,  &unpack_delta_b<3, true>,  &unpack_delta_b<4, true>,
    &unpack_delta_b<5, true>,  &unpack_delta_b<6, true>,  &unpack_delta_b<7, true>,  &unpack_delta_b<8, true>,
    &unpack_delta_b<9, true>,  &unpack_delta_b<10, true>, &unpack_delta_b<11, true>, &unpack_delta_b<12, true>,
    &unpack_delta_b<13, true>, &unpack_delta_b<14, true>, &unpack_delta_b<15, true>, &unpack_delta_b<16, true>,
    &unpack_delta_b<17, true>, &unpack_delta_b<18, true>, &unpack_delta_b<19, true>, &unpack_delta_b<20, true>,
    &unpack_delta_b<21, true>, &unpack_delta_b<22, true>, &unpack_delta_b<23, true>, &unpack_delta_b<24, true>,
    &unpack_delta_b<25, true>, &unpack_delta_b<26, true>, &unpack_delta_b<27, true>, &unpack_delta_b<28, true>,
    &unpack_delta_b<29, true>, &unpack_delta_b<30, true>, &unpack_delta_b<31, true>, &unpack_delta_b<32, true>,
};

} // namespace abpfor::detail::bitops
