// Coverage-guided libFuzzer target for abpfor.
//
// Exercises b128/b256 Block, Stream, Tail, and raw bitops across u32/u64 and
// plain/delta0/delta1 with cross-ISA differential checking (scalar == sse42 == avx2 / neon),
// double-ended hardware PROT_NONE 0-slack guard pages, output canaries, and
// exact-sized heap allocations (for ASan redzones & MSan uninit checks).

#include "fuzz_common.h"

#include <cstddef>
#include <cstdint>

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size)
{
    static abpfor::fuzz::Scratch scratch;
    static const abpfor::fuzz::BackendList backends = abpfor::fuzz::availableBackends();

    if (size == 0u) return 0;
    abpfor::fuzz::runOneStructuredCase(scratch, backends, data, size);
    return 0;
}
