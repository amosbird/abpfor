// Split TU: 64-bit scalar bitpack (B = 1..16).
#include "core/pack64.h"

namespace abpfor::detail::bitops
{

#define ABPFOR_INST(B) template unsigned char* pack64_b<B>(const uint64_t*, unsigned, unsigned char*);
ABPFOR_INST(1)  ABPFOR_INST(2)  ABPFOR_INST(3)  ABPFOR_INST(4)
ABPFOR_INST(5)  ABPFOR_INST(6)  ABPFOR_INST(7)  ABPFOR_INST(8)
ABPFOR_INST(9)  ABPFOR_INST(10) ABPFOR_INST(11) ABPFOR_INST(12)
ABPFOR_INST(13) ABPFOR_INST(14) ABPFOR_INST(15) ABPFOR_INST(16)
#undef ABPFOR_INST

} // namespace abpfor::detail::bitops
