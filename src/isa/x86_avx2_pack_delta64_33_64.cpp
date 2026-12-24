// Split ISA TU: x86-64 AVX2 SLP-vectorized 64-bit fused delta1 + unpack (B = 33..64, -mavx2 -mlzcnt -mpopcnt).
#include "core/pack64.h"
#include "isa/isa_kernels.h"

namespace abpfor::isa::avx2
{

template <unsigned B>
const unsigned char* unpack_delta64_avx2_b(const unsigned char* in, unsigned n, uint64_t* out, uint64_t start)
{
    return ::abpfor::detail::bitops::unpack_delta64_b_impl<B>(in, n, out, start);
}

#define ABPFOR_DECL_LO(B)                                                                                              \
    extern template const unsigned char* unpack_delta64_avx2_b<B>(const unsigned char*, unsigned, uint64_t*, uint64_t);
ABPFOR_DECL_LO(1)  ABPFOR_DECL_LO(2)  ABPFOR_DECL_LO(3)  ABPFOR_DECL_LO(4)
ABPFOR_DECL_LO(5)  ABPFOR_DECL_LO(6)  ABPFOR_DECL_LO(7)  ABPFOR_DECL_LO(8)
ABPFOR_DECL_LO(9)  ABPFOR_DECL_LO(10) ABPFOR_DECL_LO(11) ABPFOR_DECL_LO(12)
ABPFOR_DECL_LO(13) ABPFOR_DECL_LO(14) ABPFOR_DECL_LO(15) ABPFOR_DECL_LO(16)
ABPFOR_DECL_LO(17) ABPFOR_DECL_LO(18) ABPFOR_DECL_LO(19) ABPFOR_DECL_LO(20)
ABPFOR_DECL_LO(21) ABPFOR_DECL_LO(22) ABPFOR_DECL_LO(23) ABPFOR_DECL_LO(24)
ABPFOR_DECL_LO(25) ABPFOR_DECL_LO(26) ABPFOR_DECL_LO(27) ABPFOR_DECL_LO(28)
ABPFOR_DECL_LO(29) ABPFOR_DECL_LO(30) ABPFOR_DECL_LO(31) ABPFOR_DECL_LO(32)
#undef ABPFOR_DECL_LO

const ::abpfor::detail::bitops::UnpackDelta64Fn kUnpackDelta64Table[65] = {
    nullptr,
    &unpack_delta64_avx2_b<1>,  &unpack_delta64_avx2_b<2>,  &unpack_delta64_avx2_b<3>,  &unpack_delta64_avx2_b<4>,
    &unpack_delta64_avx2_b<5>,  &unpack_delta64_avx2_b<6>,  &unpack_delta64_avx2_b<7>,  &unpack_delta64_avx2_b<8>,
    &unpack_delta64_avx2_b<9>,  &unpack_delta64_avx2_b<10>, &unpack_delta64_avx2_b<11>, &unpack_delta64_avx2_b<12>,
    &unpack_delta64_avx2_b<13>, &unpack_delta64_avx2_b<14>, &unpack_delta64_avx2_b<15>, &unpack_delta64_avx2_b<16>,
    &unpack_delta64_avx2_b<17>, &unpack_delta64_avx2_b<18>, &unpack_delta64_avx2_b<19>, &unpack_delta64_avx2_b<20>,
    &unpack_delta64_avx2_b<21>, &unpack_delta64_avx2_b<22>, &unpack_delta64_avx2_b<23>, &unpack_delta64_avx2_b<24>,
    &unpack_delta64_avx2_b<25>, &unpack_delta64_avx2_b<26>, &unpack_delta64_avx2_b<27>, &unpack_delta64_avx2_b<28>,
    &unpack_delta64_avx2_b<29>, &unpack_delta64_avx2_b<30>, &unpack_delta64_avx2_b<31>, &unpack_delta64_avx2_b<32>,
    &unpack_delta64_avx2_b<33>, &unpack_delta64_avx2_b<34>, &unpack_delta64_avx2_b<35>, &unpack_delta64_avx2_b<36>,
    &unpack_delta64_avx2_b<37>, &unpack_delta64_avx2_b<38>, &unpack_delta64_avx2_b<39>, &unpack_delta64_avx2_b<40>,
    &unpack_delta64_avx2_b<41>, &unpack_delta64_avx2_b<42>, &unpack_delta64_avx2_b<43>, &unpack_delta64_avx2_b<44>,
    &unpack_delta64_avx2_b<45>, &unpack_delta64_avx2_b<46>, &unpack_delta64_avx2_b<47>, &unpack_delta64_avx2_b<48>,
    &unpack_delta64_avx2_b<49>, &unpack_delta64_avx2_b<50>, &unpack_delta64_avx2_b<51>, &unpack_delta64_avx2_b<52>,
    &unpack_delta64_avx2_b<53>, &unpack_delta64_avx2_b<54>, &unpack_delta64_avx2_b<55>, &unpack_delta64_avx2_b<56>,
    &unpack_delta64_avx2_b<57>, &unpack_delta64_avx2_b<58>, &unpack_delta64_avx2_b<59>, &unpack_delta64_avx2_b<60>,
    &unpack_delta64_avx2_b<61>, &unpack_delta64_avx2_b<62>, &unpack_delta64_avx2_b<63>, &unpack_delta64_avx2_b<64>,
};

} // namespace abpfor::isa::avx2
