// Dedicated AArch64 NEON interleaved pack/unpack kernel tests (I4 = 128 elems, I8 = 256 elems).
//
// Directly exercises every entry b = 0..32 of abpfor::isa::neon::kPackI4Table,
// kUnpackI4Table, kPackI8Table, and kUnpackI8Table inside libabpfor.a, verifying:
//   - exact byte counts (packedBytes(BS, b))
//   - roundtrip correctness on random, Walking-1, Walking-0, and checkerboard patterns
//   - bit-for-bit wire equivalence against independent wire_ref::decodeInterleavedBits
//   - 0-byte trailing PROT_NONE guard pages (zero read/write slack)

#include "core/bits.h"
#include "isa/isa_kernels.h"
#include "wire_ref.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sys/mman.h>
#include <unistd.h>

namespace
{

int g_failures = 0;

void check(bool cond, const char* msg, unsigned b) noexcept
{
    if (!cond)
    {
        std::fprintf(stderr, "FAIL (b=%u): %s\n", b, msg);
        ++g_failures;
    }
}

struct Rng
{
    uint64_t s;
    explicit Rng(uint64_t seed) noexcept : s(seed) {}
    uint32_t next() noexcept
    {
        uint64_t z = (s += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return static_cast<uint32_t>(z ^ (z >> 31));
    }
};

struct GuardBuf
{
    uint8_t* base = nullptr;
    size_t pageSize = 4096u;
    size_t mapLen = 0;

    GuardBuf() noexcept
    {
        const long ps = ::sysconf(_SC_PAGESIZE);
        pageSize = ps > 0 ? static_cast<size_t>(ps) : 4096u;
        mapLen = pageSize * 3u;
        void* p = ::mmap(nullptr, mapLen, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) std::abort();
        base = static_cast<uint8_t*>(p);
        if (::mprotect(base, pageSize, PROT_NONE) != 0 ||
            ::mprotect(base + pageSize * 2u, pageSize, PROT_NONE) != 0)
            std::abort();
    }

    ~GuardBuf() noexcept
    {
        if (base != nullptr) ::munmap(base, mapLen);
    }

    GuardBuf(const GuardBuf&) = delete;
    GuardBuf& operator=(const GuardBuf&) = delete;

    uint8_t* endAligned(size_t sz) const noexcept { return base + pageSize * 2u - sz; }
    uint8_t* startAligned() const noexcept { return base + pageSize; }
};

template <unsigned Lanes>
void testNeonInterleavedPack(const abpfor::isa::PackIFn* packTbl, const abpfor::isa::UnpackIFn* unpackTbl,
                             const char* label) noexcept
{
    constexpr unsigned BS = 32u * Lanes;
    GuardBuf guard;
    Rng rng(0x4E454F4E00000000ull ^ BS);

    uint32_t in[BS];
    uint32_t out[BS];
    uint32_t ref[BS];

    for (unsigned b = 0u; b <= 32u; ++b)
    {
        const uint32_t m = abpfor::mask<uint32_t>(b);
        const size_t exactSz = abpfor::packedBytes(BS, b);

        // 4 patterns: random, Walking-0 (all-1s minus single bit), Walking-1, checkerboard
        for (unsigned pat = 0u; pat < 4u; ++pat)
        {
            if (pat == 0u)
            {
                for (unsigned i = 0; i < BS; ++i) in[i] = rng.next() & m;
            }
            else if (pat == 1u)
            {
                for (unsigned i = 0; i < BS; ++i) in[i] = m;
                if (b > 0u) in[(b * 7u) % BS] ^= (1u << (b - 1u));
            }
            else if (pat == 2u)
            {
                std::memset(in, 0, sizeof(in));
                if (b > 0u) in[(b * 11u) % BS] = 1u << ((b - 1u) / 2u);
            }
            else
            {
                for (unsigned i = 0; i < BS; ++i) in[i] = ((i & 1u) ? 0xAAAAAAAAu : 0x55555555u) & m;
            }

            // Pack into trailing-guarded 0-slack page
            uint8_t* tailP = guard.endAligned(exactSz);
            uint8_t* endP = packTbl[b](in, tailP);
            check(static_cast<size_t>(endP - tailP) == exactSz, label, b);

            // Independent bit-by-bit wire reference check
            size_t refConsumed = 0;
            check(abpfor::wire_ref::decodeInterleavedBits<Lanes, uint32_t>(tailP, exactSz, b, ref, refConsumed) &&
                      refConsumed == exactSz && std::memcmp(ref, in, sizeof(in)) == 0,
                  "wire_ref interleaved match", b);

            // Unpack from trailing-guarded 0-slack page
            std::memset(out, 0xCC, sizeof(out));
            const uint8_t* uEnd = unpackTbl[b](tailP, out);
            check(static_cast<size_t>(uEnd - tailP) == exactSz && std::memcmp(out, in, sizeof(in)) == 0,
                  "trailing-guard unpack roundtrip", b);

            // Unpack from leading-guarded 0-slack page
            uint8_t* headP = guard.startAligned();
            if (exactSz > 0u) std::memcpy(headP, tailP, exactSz);
            std::memset(out, 0x55, sizeof(out));
            const uint8_t* uHead = unpackTbl[b](headP, out);
            check(static_cast<size_t>(uHead - headP) == exactSz && std::memcmp(out, in, sizeof(in)) == 0,
                  "leading-guard unpack roundtrip", b);
        }
    }
}

} // namespace

int main()
{
    std::printf("test_neon_pack: testing I4 (128) & I8 (256) b=0..32 with 0-slack guard pages & wire_ref...\n");
    testNeonInterleavedPack<4>(abpfor::isa::neon::kPackI4Table, abpfor::isa::neon::kUnpackI4Table, "neon I4 pack");
    testNeonInterleavedPack<8>(abpfor::isa::neon::kPackI8Table, abpfor::isa::neon::kUnpackI8Table, "neon I8 pack");

    if (g_failures > 0)
    {
        std::fprintf(stderr, "test_neon_pack FAILED (%d failures)\n", g_failures);
        return 1;
    }
    std::printf("test_neon_pack PASSED!\n");
    return 0;
}
