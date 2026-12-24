// Split TU: 64-bit fused delta1 + unpack (B = 33..64).
#include "core/pack64.h"

namespace abpfor::detail::bitops
{

#define ABPFOR_INST(B)                                                                                                 \
    template const unsigned char* unpack_delta64_b<B>(const unsigned char*, unsigned, uint64_t*, uint64_t);
ABPFOR_INST(33) ABPFOR_INST(34) ABPFOR_INST(35) ABPFOR_INST(36)
ABPFOR_INST(37) ABPFOR_INST(38) ABPFOR_INST(39) ABPFOR_INST(40)
ABPFOR_INST(41) ABPFOR_INST(42) ABPFOR_INST(43) ABPFOR_INST(44)
ABPFOR_INST(45) ABPFOR_INST(46) ABPFOR_INST(47) ABPFOR_INST(48)
ABPFOR_INST(49) ABPFOR_INST(50) ABPFOR_INST(51) ABPFOR_INST(52)
ABPFOR_INST(53) ABPFOR_INST(54) ABPFOR_INST(55) ABPFOR_INST(56)
ABPFOR_INST(57) ABPFOR_INST(58) ABPFOR_INST(59) ABPFOR_INST(60)
ABPFOR_INST(61) ABPFOR_INST(62) ABPFOR_INST(63) ABPFOR_INST(64)
#undef ABPFOR_INST

} // namespace abpfor::detail::bitops
