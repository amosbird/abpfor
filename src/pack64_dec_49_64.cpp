// Split TU: 64-bit scalar bitunpack (B = 49..64).
#include "core/pack64.h"

namespace abpfor::detail::bitops
{

#define ABPFOR_INST(B) template const unsigned char* unpack64_b<B>(const unsigned char*, unsigned, uint64_t*);
ABPFOR_INST(49) ABPFOR_INST(50) ABPFOR_INST(51) ABPFOR_INST(52)
ABPFOR_INST(53) ABPFOR_INST(54) ABPFOR_INST(55) ABPFOR_INST(56)
ABPFOR_INST(57) ABPFOR_INST(58) ABPFOR_INST(59) ABPFOR_INST(60)
ABPFOR_INST(61) ABPFOR_INST(62) ABPFOR_INST(63) ABPFOR_INST(64)
#undef ABPFOR_INST

} // namespace abpfor::detail::bitops
