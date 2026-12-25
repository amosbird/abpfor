// Dedicated AArch64 NEON fused decode kernel tests (I4 = 128 elems, I8 = 256 elems).
//
// Directly exercises ALL 5 fused dispatch tables x ALL widths b = 0..32 for both
// I4 and I8 inside libabpfor.a:
//   - kFusedI{4,8}_d1_p0_m0 (delta0, no patch)
//   - kFusedI{4,8}_d1_p0_m1 (delta1, no patch)
//   - kFusedI{4,8}_d0_p1_m0 (plain,  bitmap patch)
//   - kFusedI{4,8}_d1_p1_m0 (delta0, bitmap patch)
//   - kFusedI{4,8}_d1_p1_m1 (delta1, bitmap patch)

#include "core/bits.h"
#include "isa/isa_kernels.h"

#include <cstdint>
#include <cstdio>
#include <cstring>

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

template <unsigned BS>
void testNeonFusedFor(const abpfor::isa::PackIFn* packTbl,
                      const abpfor::isa::FusedIFn* d1_p0_m0,
                      const abpfor::isa::FusedIFn* d1_p0_m1,
                      const abpfor::isa::FusedIFn* d0_p1_m0,
                      const abpfor::isa::FusedIFn* d1_p1_m0,
                      const abpfor::isa::FusedIFn* d1_p1_m1,
                      const char* label) noexcept
{
    constexpr unsigned Words = BS / 64u;
    Rng rng(0xF05ED00000000000ull ^ BS);

    alignas(16) uint32_t base[BS];
    alignas(16) uint32_t full[BS];
    alignas(16) uint32_t residuals[BS];
    alignas(16) uint32_t out[BS];
    alignas(16) uint32_t expected[BS];
    alignas(16) uint64_t bitmap[Words];
    alignas(16) uint8_t packed[BS * 4u + 16u];

    for (unsigned b = 0u; b <= 32u; ++b)
    {
        const uint32_t m = abpfor::mask<uint32_t>(b);
        std::memset(bitmap, 0, sizeof(bitmap));
        unsigned oc = 0;

        for (unsigned i = 0; i < BS; ++i)
        {
            const uint32_t v = rng.next();
            base[i] = v & m;
            // Mark ~20% elements as bitmap outliers when b < 32
            if (b < 32u && (i % 5u == 0u || i == 0u || i == BS - 1u))
            {
                const uint32_t res = (v >> b) | 1u;
                full[i] = base[i] | (res << b);
                bitmap[i >> 6] |= (uint64_t(1) << (i & 63u));
                residuals[oc++] = res;
            }
            else
            {
                full[i] = base[i];
            }
        }

        (void)packTbl[b](base, packed);

        // Include unsigned carry wrap-around start value (~0u - 17)
        const uint32_t startCarry = 0xFFFFFFEFu;

        // 1. d1_p0_m0 (delta0, no patch)
        {
            uint32_t carry = startCarry;
            std::memset(out, 0xCC, sizeof(out));
            d1_p0_m0[b](packed, out, carry, nullptr, nullptr);
            uint32_t refCarry = startCarry;
            for (unsigned i = 0; i < BS; ++i)
            {
                refCarry += base[i];
                expected[i] = refCarry;
            }
            check(carry == refCarry && std::memcmp(out, expected, sizeof(out)) == 0, label, b);
        }

        // 2. d1_p0_m1 (delta1, no patch)
        {
            uint32_t carry = startCarry;
            std::memset(out, 0xCC, sizeof(out));
            d1_p0_m1[b](packed, out, carry, nullptr, nullptr);
            uint32_t refCarry = startCarry;
            for (unsigned i = 0; i < BS; ++i)
            {
                refCarry += base[i] + 1u;
                expected[i] = refCarry;
            }
            check(carry == refCarry && std::memcmp(out, expected, sizeof(out)) == 0, label, b);
        }

        // 3. d0_p1_m0 (plain, bitmap patch)
        {
            uint32_t carry = 0u;
            std::memset(out, 0xCC, sizeof(out));
            d0_p1_m0[b](packed, out, carry, bitmap, residuals);
            check(std::memcmp(out, full, sizeof(out)) == 0, label, b);
        }

        // 4. d1_p1_m0 (delta0, bitmap patch)
        {
            uint32_t carry = startCarry;
            std::memset(out, 0xCC, sizeof(out));
            d1_p1_m0[b](packed, out, carry, bitmap, residuals);
            uint32_t refCarry = startCarry;
            for (unsigned i = 0; i < BS; ++i)
            {
                refCarry += full[i];
                expected[i] = refCarry;
            }
            check(carry == refCarry && std::memcmp(out, expected, sizeof(out)) == 0, label, b);
        }

        // 5. d1_p1_m1 (delta1, bitmap patch)
        {
            uint32_t carry = startCarry;
            std::memset(out, 0xCC, sizeof(out));
            d1_p1_m1[b](packed, out, carry, bitmap, residuals);
            uint32_t refCarry = startCarry;
            for (unsigned i = 0; i < BS; ++i)
            {
                refCarry += full[i] + 1u;
                expected[i] = refCarry;
            }
            check(carry == refCarry && std::memcmp(out, expected, sizeof(out)) == 0, label, b);
        }
    }
}

} // namespace

int main()
{
    std::printf("test_neon_fused: testing all 10 NEON fused tables (I4 & I8, b=0..32)...\n");
    testNeonFusedFor<128>(abpfor::isa::neon::kPackI4Table,
                          abpfor::isa::neon::kFusedI4_d1_p0_m0,
                          abpfor::isa::neon::kFusedI4_d1_p0_m1,
                          abpfor::isa::neon::kFusedI4_d0_p1_m0,
                          abpfor::isa::neon::kFusedI4_d1_p1_m0,
                          abpfor::isa::neon::kFusedI4_d1_p1_m1,
                          "neon I4 fused");
    testNeonFusedFor<256>(abpfor::isa::neon::kPackI8Table,
                          abpfor::isa::neon::kFusedI8_d1_p0_m0,
                          abpfor::isa::neon::kFusedI8_d1_p0_m1,
                          abpfor::isa::neon::kFusedI8_d0_p1_m0,
                          abpfor::isa::neon::kFusedI8_d1_p1_m0,
                          abpfor::isa::neon::kFusedI8_d1_p1_m1,
                          "neon I8 fused");

    if (g_failures > 0)
    {
        std::fprintf(stderr, "test_neon_fused FAILED (%d failures)\n", g_failures);
        return 1;
    }
    std::printf("test_neon_fused PASSED!\n");
    return 0;
}
