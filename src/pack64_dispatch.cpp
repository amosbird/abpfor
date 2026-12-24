// Flat dispatch tables for 64-bit scalar pack/unpack/unpack_delta.
// Does NOT include pack64.h — the actual template instantiations are split
// across pack64_enc_*.cpp, pack64_dec_*.cpp, and pack_delta64_*.cpp so every
// .o stays small even with full -g debug info.
#include "core/pack.h"

namespace abpfor::detail::bitops
{

template <unsigned B> unsigned char* pack64_b(const uint64_t* in, unsigned n, unsigned char* out);
template <unsigned B> const unsigned char* unpack64_b(const unsigned char* in, unsigned n, uint64_t* out);
template <unsigned B>
const unsigned char* unpack_delta64_b(const unsigned char* in, unsigned n, uint64_t* out, uint64_t start);

#define ABPFOR_DECL_64(B)                                                                                              \
    extern template unsigned char* pack64_b<B>(const uint64_t*, unsigned, unsigned char*);                             \
    extern template const unsigned char* unpack64_b<B>(const unsigned char*, unsigned, uint64_t*);                     \
    extern template const unsigned char* unpack_delta64_b<B>(const unsigned char*, unsigned, uint64_t*, uint64_t);

ABPFOR_DECL_64(1)  ABPFOR_DECL_64(2)  ABPFOR_DECL_64(3)  ABPFOR_DECL_64(4)
ABPFOR_DECL_64(5)  ABPFOR_DECL_64(6)  ABPFOR_DECL_64(7)  ABPFOR_DECL_64(8)
ABPFOR_DECL_64(9)  ABPFOR_DECL_64(10) ABPFOR_DECL_64(11) ABPFOR_DECL_64(12)
ABPFOR_DECL_64(13) ABPFOR_DECL_64(14) ABPFOR_DECL_64(15) ABPFOR_DECL_64(16)
ABPFOR_DECL_64(17) ABPFOR_DECL_64(18) ABPFOR_DECL_64(19) ABPFOR_DECL_64(20)
ABPFOR_DECL_64(21) ABPFOR_DECL_64(22) ABPFOR_DECL_64(23) ABPFOR_DECL_64(24)
ABPFOR_DECL_64(25) ABPFOR_DECL_64(26) ABPFOR_DECL_64(27) ABPFOR_DECL_64(28)
ABPFOR_DECL_64(29) ABPFOR_DECL_64(30) ABPFOR_DECL_64(31) ABPFOR_DECL_64(32)
ABPFOR_DECL_64(33) ABPFOR_DECL_64(34) ABPFOR_DECL_64(35) ABPFOR_DECL_64(36)
ABPFOR_DECL_64(37) ABPFOR_DECL_64(38) ABPFOR_DECL_64(39) ABPFOR_DECL_64(40)
ABPFOR_DECL_64(41) ABPFOR_DECL_64(42) ABPFOR_DECL_64(43) ABPFOR_DECL_64(44)
ABPFOR_DECL_64(45) ABPFOR_DECL_64(46) ABPFOR_DECL_64(47) ABPFOR_DECL_64(48)
ABPFOR_DECL_64(49) ABPFOR_DECL_64(50) ABPFOR_DECL_64(51) ABPFOR_DECL_64(52)
ABPFOR_DECL_64(53) ABPFOR_DECL_64(54) ABPFOR_DECL_64(55) ABPFOR_DECL_64(56)
ABPFOR_DECL_64(57) ABPFOR_DECL_64(58) ABPFOR_DECL_64(59) ABPFOR_DECL_64(60)
ABPFOR_DECL_64(61) ABPFOR_DECL_64(62) ABPFOR_DECL_64(63) ABPFOR_DECL_64(64)
#undef ABPFOR_DECL_64

using UnpackDelta64Fn = const unsigned char* (*)(const unsigned char*, unsigned, uint64_t*, uint64_t);

const Pack64Fn pack64_table[65] = {
    nullptr,        &pack64_b<1>,  &pack64_b<2>,  &pack64_b<3>,  &pack64_b<4>,  &pack64_b<5>,  &pack64_b<6>,
    &pack64_b<7>,   &pack64_b<8>,  &pack64_b<9>,  &pack64_b<10>, &pack64_b<11>, &pack64_b<12>, &pack64_b<13>,
    &pack64_b<14>,  &pack64_b<15>, &pack64_b<16>, &pack64_b<17>, &pack64_b<18>, &pack64_b<19>, &pack64_b<20>,
    &pack64_b<21>,  &pack64_b<22>, &pack64_b<23>, &pack64_b<24>, &pack64_b<25>, &pack64_b<26>, &pack64_b<27>,
    &pack64_b<28>,  &pack64_b<29>, &pack64_b<30>, &pack64_b<31>, &pack64_b<32>, &pack64_b<33>, &pack64_b<34>,
    &pack64_b<35>,  &pack64_b<36>, &pack64_b<37>, &pack64_b<38>, &pack64_b<39>, &pack64_b<40>, &pack64_b<41>,
    &pack64_b<42>,  &pack64_b<43>, &pack64_b<44>, &pack64_b<45>, &pack64_b<46>, &pack64_b<47>, &pack64_b<48>,
    &pack64_b<49>,  &pack64_b<50>, &pack64_b<51>, &pack64_b<52>, &pack64_b<53>, &pack64_b<54>, &pack64_b<55>,
    &pack64_b<56>,  &pack64_b<57>, &pack64_b<58>, &pack64_b<59>, &pack64_b<60>, &pack64_b<61>, &pack64_b<62>,
    &pack64_b<63>,  &pack64_b<64>,
};

const Unpack64Fn unpack64_table[65] = {
    nullptr,         &unpack64_b<1>,  &unpack64_b<2>,  &unpack64_b<3>,  &unpack64_b<4>,  &unpack64_b<5>,
    &unpack64_b<6>,  &unpack64_b<7>,  &unpack64_b<8>,  &unpack64_b<9>,  &unpack64_b<10>, &unpack64_b<11>,
    &unpack64_b<12>, &unpack64_b<13>, &unpack64_b<14>, &unpack64_b<15>, &unpack64_b<16>, &unpack64_b<17>,
    &unpack64_b<18>, &unpack64_b<19>, &unpack64_b<20>, &unpack64_b<21>, &unpack64_b<22>, &unpack64_b<23>,
    &unpack64_b<24>, &unpack64_b<25>, &unpack64_b<26>, &unpack64_b<27>, &unpack64_b<28>, &unpack64_b<29>,
    &unpack64_b<30>, &unpack64_b<31>, &unpack64_b<32>, &unpack64_b<33>, &unpack64_b<34>, &unpack64_b<35>,
    &unpack64_b<36>, &unpack64_b<37>, &unpack64_b<38>, &unpack64_b<39>, &unpack64_b<40>, &unpack64_b<41>,
    &unpack64_b<42>, &unpack64_b<43>, &unpack64_b<44>, &unpack64_b<45>, &unpack64_b<46>, &unpack64_b<47>,
    &unpack64_b<48>, &unpack64_b<49>, &unpack64_b<50>, &unpack64_b<51>, &unpack64_b<52>, &unpack64_b<53>,
    &unpack64_b<54>, &unpack64_b<55>, &unpack64_b<56>, &unpack64_b<57>, &unpack64_b<58>, &unpack64_b<59>,
    &unpack64_b<60>, &unpack64_b<61>, &unpack64_b<62>, &unpack64_b<63>, &unpack64_b<64>,
};

static const UnpackDelta64Fn unpack_delta64_table[65] = {
    nullptr,
    &unpack_delta64_b<1>,  &unpack_delta64_b<2>,  &unpack_delta64_b<3>,  &unpack_delta64_b<4>,
    &unpack_delta64_b<5>,  &unpack_delta64_b<6>,  &unpack_delta64_b<7>,  &unpack_delta64_b<8>,
    &unpack_delta64_b<9>,  &unpack_delta64_b<10>, &unpack_delta64_b<11>, &unpack_delta64_b<12>,
    &unpack_delta64_b<13>, &unpack_delta64_b<14>, &unpack_delta64_b<15>, &unpack_delta64_b<16>,
    &unpack_delta64_b<17>, &unpack_delta64_b<18>, &unpack_delta64_b<19>, &unpack_delta64_b<20>,
    &unpack_delta64_b<21>, &unpack_delta64_b<22>, &unpack_delta64_b<23>, &unpack_delta64_b<24>,
    &unpack_delta64_b<25>, &unpack_delta64_b<26>, &unpack_delta64_b<27>, &unpack_delta64_b<28>,
    &unpack_delta64_b<29>, &unpack_delta64_b<30>, &unpack_delta64_b<31>, &unpack_delta64_b<32>,
    &unpack_delta64_b<33>, &unpack_delta64_b<34>, &unpack_delta64_b<35>, &unpack_delta64_b<36>,
    &unpack_delta64_b<37>, &unpack_delta64_b<38>, &unpack_delta64_b<39>, &unpack_delta64_b<40>,
    &unpack_delta64_b<41>, &unpack_delta64_b<42>, &unpack_delta64_b<43>, &unpack_delta64_b<44>,
    &unpack_delta64_b<45>, &unpack_delta64_b<46>, &unpack_delta64_b<47>, &unpack_delta64_b<48>,
    &unpack_delta64_b<49>, &unpack_delta64_b<50>, &unpack_delta64_b<51>, &unpack_delta64_b<52>,
    &unpack_delta64_b<53>, &unpack_delta64_b<54>, &unpack_delta64_b<55>, &unpack_delta64_b<56>,
    &unpack_delta64_b<57>, &unpack_delta64_b<58>, &unpack_delta64_b<59>, &unpack_delta64_b<60>,
    &unpack_delta64_b<61>, &unpack_delta64_b<62>, &unpack_delta64_b<63>, &unpack_delta64_b<64>,
};

const unsigned char* unpack_delta64(const unsigned char* in, unsigned n, uint64_t* out, unsigned b, uint64_t start)
{
    if (b == 0u) [[unlikely]]
    {
        for (unsigned i = 0; i < n; ++i) out[i] = start + i + 1u;
        return in;
    }
    return unpack_delta64_table[b](in, n, out, start);
}

} // namespace abpfor::detail::bitops
