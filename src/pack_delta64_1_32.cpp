// Split TU: 64-bit fused delta1 + unpack (B = 1..32).
#include "core/pack64.h"

namespace abpfor::detail::bitops
{

#define ABPFOR_INST(B)                                                                                                 \
    template const unsigned char* unpack_delta64_b<B>(const unsigned char*, unsigned, uint64_t*, uint64_t);
ABPFOR_INST(1)  ABPFOR_INST(2)  ABPFOR_INST(3)  ABPFOR_INST(4)
ABPFOR_INST(5)  ABPFOR_INST(6)  ABPFOR_INST(7)  ABPFOR_INST(8)
ABPFOR_INST(9)  ABPFOR_INST(10) ABPFOR_INST(11) ABPFOR_INST(12)
ABPFOR_INST(13) ABPFOR_INST(14) ABPFOR_INST(15) ABPFOR_INST(16)
ABPFOR_INST(17) ABPFOR_INST(18) ABPFOR_INST(19) ABPFOR_INST(20)
ABPFOR_INST(21) ABPFOR_INST(22) ABPFOR_INST(23) ABPFOR_INST(24)
ABPFOR_INST(25) ABPFOR_INST(26) ABPFOR_INST(27) ABPFOR_INST(28)
ABPFOR_INST(29) ABPFOR_INST(30) ABPFOR_INST(31) ABPFOR_INST(32)
#undef ABPFOR_INST

} // namespace abpfor::detail::bitops
