// Baseline-compiled test entrypoint wrapper for ISA-specific unit tests.
// Compiled with baseline target flags (NO -msse4.2 / -mavx2), so ctest can
// safely probe CPU features before entering an SSE4.2 or AVX2 test TU.

#include "detail/dispatch.h"

#include <cstdio>

extern int abpfor_run_isa_test();

int main()
{
#if defined(ABPFOR_TEST_REQUIRE_AVX2)
    if (!abpfor::detail::cpuSupportsAvx2())
    {
        std::printf("SKIP: CPU does not support AVX2 + LZCNT + POPCNT\n");
        return 0;
    }
#elif defined(ABPFOR_TEST_REQUIRE_SSE42)
    if (!abpfor::detail::cpuSupportsSse42())
    {
        std::printf("SKIP: CPU does not support SSE4.2 + POPCNT\n");
        return 0;
    }
#endif
    return abpfor_run_isa_test();
}
