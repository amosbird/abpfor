#pragma once

// Helper macros to populate 33-entry bit-width dispatch tables (B = 0..32)
// inside split ISA kernel translation units.

#define ABPFOR_TABLE_33(FN)                                                                                            \
    {                                                                                                                  \
        FN<0>,  FN<1>,  FN<2>,  FN<3>,  FN<4>,  FN<5>,  FN<6>,  FN<7>,  FN<8>,  FN<9>,  FN<10>,                        \
        FN<11>, FN<12>, FN<13>, FN<14>, FN<15>, FN<16>, FN<17>, FN<18>, FN<19>, FN<20>, FN<21>,                        \
        FN<22>, FN<23>, FN<24>, FN<25>, FN<26>, FN<27>, FN<28>, FN<29>, FN<30>, FN<31>, FN<32>,                        \
    }

#define ABPFOR_FUSED_TABLE_33(FN, D, P, M)                                                                             \
    {                                                                                                                  \
        FN<0, D, P, M>,  FN<1, D, P, M>,  FN<2, D, P, M>,  FN<3, D, P, M>,  FN<4, D, P, M>,  FN<5, D, P, M>,          \
        FN<6, D, P, M>,  FN<7, D, P, M>,  FN<8, D, P, M>,  FN<9, D, P, M>,  FN<10, D, P, M>, FN<11, D, P, M>,         \
        FN<12, D, P, M>, FN<13, D, P, M>, FN<14, D, P, M>, FN<15, D, P, M>, FN<16, D, P, M>, FN<17, D, P, M>,         \
        FN<18, D, P, M>, FN<19, D, P, M>, FN<20, D, P, M>, FN<21, D, P, M>, FN<22, D, P, M>, FN<23, D, P, M>,         \
        FN<24, D, P, M>, FN<25, D, P, M>, FN<26, D, P, M>, FN<27, D, P, M>, FN<28, D, P, M>, FN<29, D, P, M>,         \
        FN<30, D, P, M>, FN<31, D, P, M>, FN<32, D, P, M>,                                                             \
    }
