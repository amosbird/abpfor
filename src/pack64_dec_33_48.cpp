// Split TU: 64-bit scalar bitunpack (B = 33..48).
#include "core/pack64.h"

namespace abpfor::detail::bitops
{

#define ABPFOR_INST(B) template const unsigned char* unpack64_b<B>(const unsigned char*, unsigned, uint64_t*);
ABPFOR_INST(33) ABPFOR_INST(34) ABPFOR_INST(35) ABPFOR_INST(36)
ABPFOR_INST(37) ABPFOR_INST(38) ABPFOR_INST(39) ABPFOR_INST(40)
ABPFOR_INST(41) ABPFOR_INST(42) ABPFOR_INST(43) ABPFOR_INST(44)
ABPFOR_INST(45) ABPFOR_INST(46) ABPFOR_INST(47) ABPFOR_INST(48)
#undef ABPFOR_INST

} // namespace abpfor::detail::bitops
