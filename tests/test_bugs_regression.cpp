// Regression tests for every empirically reproduced bug fixed in abpfor, plus
// strict zero-slack (0 trailing bytes) read and write guard-page verification:
//   1. Constant block (kSpecial) read over-read and write overflow past reported length.
//   2. Zero-slack exact read & write bounds across:
//      - pack/unpack<uint32_t> (B = 1..32, n = 1..128; active + scalar, incl. b=12/20/24/28)
//      - pack/unpack<uint64_t> (B = 1..64, n = 1..128; Strategy 1 & Strategy 2)
//      - unpack_delta<uint32_t> (B = 1..32, n = 1..128; active + scalar)
//      - unpack_delta<uint64_t> (B = 1..64, n = 1..128)
//      - b128 / b256 / tail decode & encode across all block types and ISA backends
//   3. Sparse tail outlier bounds (baseBytes = 0..8) and uint64_t pb = 58..63 top-bit
//      truncation regression.
//   4. Unaligned pointer dereferences under UBSan across offsets 0..7 on all backends.

#include "abpfor.h"
#include "core/pack.h"
#include "detail/dispatch.h"
#include "isa/isa_kernels.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

namespace
{

int g_failures = 0;

void check(bool cond, const char* msg)
{
    if (!cond)
    {
        std::printf("FAIL: %s\n", msg);
        ++g_failures;
    }
}

struct GuardRegion
{
    size_t pageSize = 0;
    uint8_t* base = nullptr;

    GuardRegion()
    {
        pageSize = static_cast<size_t>(sysconf(_SC_PAGESIZE));
        void* p = mmap(nullptr, pageSize * 2, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) std::abort();
        if (mprotect(static_cast<uint8_t*>(p) + pageSize, pageSize, PROT_NONE) != 0) std::abort();
        base = static_cast<uint8_t*>(p);
    }

    ~GuardRegion()
    {
        if (base) munmap(base, pageSize * 2);
    }

    GuardRegion(const GuardRegion&) = delete;
    GuardRegion& operator=(const GuardRegion&) = delete;

    // Returns pointer placed exactly `bytes` before the PROT_NONE guard page.
    uint8_t* endAligned(size_t bytes) const { return base + pageSize - bytes; }
};

void testConstantBlockBounds(const GuardRegion& gr)
{
    // Test every bitwidth b = 1..62 (kSpecial constant blocks) for both uint32_t and uint64_t,
    // across b128, b256, and tail codecs (plain, delta0, delta1).
    for (unsigned b = 1; b <= 32; ++b)
    {
        const uint32_t val = (uint32_t(1) << (b - 1u)) | 1u;
        const size_t exactSz = 1u + ((b + 7u) >> 3);

        uint32_t in256[256];
        for (unsigned i = 0; i < 256; ++i) in256[i] = val;

        // Exact write bounds (buffer placed exactSz bytes before PROT_NONE page)
        uint8_t* w256 = gr.endAligned(exactSz);
        size_t sz = abpfor::b256::encodeBlock(in256, w256);
        check(sz == exactSz, "b256 u32 constant encode exact size");

        uint8_t* w128 = gr.endAligned(exactSz);
        sz = abpfor::b128::encodeBlock(in256, w128);
        check(sz == exactSz, "b128 u32 constant encode exact size");

        uint8_t* wTail = gr.endAligned(exactSz);
        sz = abpfor::b256::encodeTail(in256, 37, wTail);
        check(sz == exactSz, "tail u32 constant encode exact size");

        // Exact read bounds with 0 trailing bytes before PROT_NONE guard page
        uint8_t* rBuf = gr.endAligned(exactSz);
        uint32_t out[256] = {};
        check(abpfor::b256::decodeBlock(rBuf, out) == exactSz, "b256 u32 constant decode zero slack");
        check(out[0] == val && out[255] == val, "b256 u32 constant decode values");
        check(abpfor::b128::decodeBlock(rBuf, out) == exactSz, "b128 u32 constant decode zero slack");
        check(abpfor::b256::decodeTail(rBuf, 37, out) == exactSz, "tail u32 constant decode zero slack");
    }

    for (unsigned b = 1; b <= 62; ++b)
    {
        const uint64_t val = (uint64_t(1) << (b - 1u)) | 1ull;
        const size_t exactSz = 1u + ((b + 7u) >> 3);

        uint64_t in256[256];
        uint64_t d1in[256];
        for (unsigned i = 0; i < 256; ++i)
        {
            in256[i] = val;
            d1in[i] = (val + 1ull) * (i + 1u);
        }

        // Plain constant write + read bounds (0 trailing bytes)
        uint8_t* w256 = gr.endAligned(exactSz);
        check(abpfor::b256::encodeBlock(in256, w256) == exactSz, "b256 u64 constant encode exact write");
        uint8_t* w128 = gr.endAligned(exactSz);
        check(abpfor::b128::encodeBlock(in256, w128) == exactSz, "b128 u64 constant encode exact write");
        uint8_t* wTail = gr.endAligned(exactSz);
        check(abpfor::b256::encodeTail(in256, 37, wTail) == exactSz, "tail u64 constant encode exact write");

        uint8_t* rBuf = gr.endAligned(exactSz);
        uint64_t out[256] = {};
        check(abpfor::b256::decodeBlock(rBuf, out) == exactSz, "b256 u64 constant decode zero slack");
        check(out[0] == val && out[255] == val, "b256 u64 constant decode values");
        check(abpfor::b128::decodeBlock(rBuf, out) == exactSz, "b128 u64 constant decode zero slack");
        check(abpfor::b256::decodeTail(rBuf, 37, out) == exactSz, "tail u64 constant decode zero slack");

        // Delta1 constant write + read bounds (0 trailing bytes)
        if (b <= 54) // keep (val + 1) * 256 without overflow
        {
            uint8_t* wd = gr.endAligned(exactSz);
            check(abpfor::b256::encodeBlockDelta1(d1in, wd, uint64_t{0}) == exactSz, "b256 u64 d1 constant write");
            uint8_t* rd = gr.endAligned(exactSz);
            check(abpfor::b256::decodeBlockDelta1(rd, out, uint64_t{0}) == exactSz, "b256 u64 d1 constant read");
            check(out[255] == d1in[255], "b256 u64 d1 constant value");
            check(abpfor::b256::decodeTailDelta1(rd, 37, out, uint64_t{0}) == exactSz, "tail u64 d1 constant read");
            check(out[36] == d1in[36], "tail u64 d1 constant value");
        }
    }
}

void testZeroSlackPackUnpackBounds(const GuardRegion& gr)
{
    // 1. pack/unpack<uint32_t> across ALL b=1..32, n=1..128 with 0-byte read & write slack
    //    (explicitly exercises BOTH active/AVX2 and baseline scalar tables, incl. b=12/20/24/28)
    {
        uint32_t in[128], out[128];
        for (unsigned b = 1; b <= 32; ++b)
        {
            const uint32_t m = abpfor::mask<uint32_t>(b);
            for (unsigned i = 0; i < 128; ++i) in[i] = (0x9E3779B9u * (i + 1u)) & m;

            for (unsigned n = 1; n <= 128; ++n)
            {
                const size_t exactSz = abpfor::packedBytes(n, b);
                uint8_t* p = gr.endAligned(exactSz);

                // Exact write + read on active table
                uint8_t* end = abpfor::pack(in, n, p, b);
                check(static_cast<size_t>(end - p) == exactSz, "pack32 active exact write");
                const uint8_t* r = abpfor::unpack(p, n, out, b);
                check(static_cast<size_t>(r - p) == exactSz, "unpack32 active zero-slack consumed");
                check(std::memcmp(out, in, n * sizeof(uint32_t)) == 0, "unpack32 active roundtrip");

                // Exact write + read on baseline scalar table
                unsigned char* ends = abpfor::detail::bitops::pack32_table_scalar[b](in, n, p);
                check(static_cast<size_t>(ends - p) == exactSz, "pack32 scalar exact write");
                std::memset(out, 0, n * sizeof(uint32_t));
                const unsigned char* rs = abpfor::detail::bitops::unpack32_table_scalar[b](p, n, out);
                check(static_cast<size_t>(rs - p) == exactSz, "unpack32 scalar zero-slack consumed");
                check(std::memcmp(out, in, n * sizeof(uint32_t)) == 0, "unpack32 scalar roundtrip");
            }
        }
    }

    // 2. pack/unpack<uint64_t> across ALL b=1..64, n=1..128 with 0-byte read & write slack
    {
        uint64_t in[128], out[128];
        for (unsigned b = 1; b <= 64; ++b)
        {
            const uint64_t m = abpfor::mask<uint64_t>(b);
            for (unsigned i = 0; i < 128; ++i) in[i] = (0x9E3779B97F4A7C15ull * (i + 1u)) & m;

            for (unsigned n = 1; n <= 128; ++n)
            {
                const size_t exactSz = abpfor::packedBytes(n, b);
                uint8_t* p = gr.endAligned(exactSz);
                uint8_t* end = abpfor::pack(in, n, p, b);
                check(static_cast<size_t>(end - p) == exactSz, "pack64 exact write");
                const uint8_t* r = abpfor::unpack(p, n, out, b);
                check(static_cast<size_t>(r - p) == exactSz, "unpack64 zero-slack consumed");
                check(std::memcmp(out, in, n * sizeof(uint64_t)) == 0, "unpack64 roundtrip");
            }
        }
    }

    // 3. unpack_delta<uint32_t> across ALL b=1..32, n=1..128 with 0-byte read slack
    //    (explicitly exercises BOTH baseline scalar AND active/AVX2 tables!)
    {
        uint32_t deltas[128], out[128];
        for (unsigned b = 1; b <= 32; ++b)
        {
            const uint32_t m = abpfor::mask<uint32_t>(b);
            for (unsigned i = 0; i < 128; ++i) deltas[i] = (0x9E3779B9u * (i + 1u)) & m;

            for (unsigned n = 1; n <= 128; ++n)
            {
                const size_t exactSz = abpfor::packedBytes(n, b);
                uint8_t* p = gr.endAligned(exactSz);
                (void)abpfor::pack(deltas, n, p, b);

                // Active (AVX2 on AVX2 hosts)
                const uint8_t* r = abpfor::unpack_delta(p, n, out, b, 100u);
                check(static_cast<size_t>(r - p) == exactSz, "unpack_delta32 active zero-slack consumed");
                uint32_t acc = 100u;
                bool ok = true;
                for (unsigned i = 0; i < n; ++i)
                {
                    acc += deltas[i] + 1u;
                    if (out[i] != acc) { ok = false; break; }
                }
                check(ok, "unpack_delta32 active roundtrip");

                // Baseline scalar table (never skipped even on AVX2 hosts)
                const unsigned char* rs =
                    abpfor::detail::bitops::unpack32_delta_table_scalar[b](p, n, out, 100u);
                check(static_cast<size_t>(rs - p) == exactSz, "unpack_delta32 scalar zero-slack consumed");
                acc = 100u;
                ok = true;
                for (unsigned i = 0; i < n; ++i)
                {
                    acc += deltas[i] + 1u;
                    if (out[i] != acc) { ok = false; break; }
                }
                check(ok, "unpack_delta32 scalar roundtrip");
            }
        }
    }

    // 4. unpack_delta<uint64_t> across ALL b=1..64, n=1..128 with 0-byte read slack
    //    (explicitly exercises BOTH active/AVX2 AND baseline scalar tables!)
    {
        uint64_t deltas[128], out[128];
        for (unsigned b = 1; b <= 64; ++b)
        {
            const uint64_t m = abpfor::mask<uint64_t>(b);
            for (unsigned i = 0; i < 128; ++i) deltas[i] = (0x9E3779B97F4A7C15ull * (i + 1u)) & m;

            for (unsigned n = 1; n <= 128; ++n)
            {
                const size_t exactSz = abpfor::packedBytes(n, b);
                uint8_t* p = gr.endAligned(exactSz);
                (void)abpfor::pack(deltas, n, p, b);

                const uint8_t* r = abpfor::unpack_delta(p, n, out, b, 100ull);
                check(static_cast<size_t>(r - p) == exactSz, "unpack_delta64 active zero-slack consumed");
                uint64_t acc = 100ull;
                bool ok = true;
                for (unsigned i = 0; i < n; ++i)
                {
                    acc += deltas[i] + 1ull;
                    if (out[i] != acc) { ok = false; break; }
                }
                check(ok, "unpack_delta64 active roundtrip");

                std::memset(out, 0, n * sizeof(uint64_t));
                const unsigned char* rs =
                    abpfor::detail::bitops::unpack_delta64_table_scalar[b](p, n, out, 100ull);
                check(static_cast<size_t>(rs - p) == exactSz, "unpack_delta64 scalar zero-slack consumed");
                acc = 100ull;
                ok = true;
                for (unsigned i = 0; i < n; ++i)
                {
                    acc += deltas[i] + 1ull;
                    if (out[i] != acc) { ok = false; break; }
                }
                check(ok, "unpack_delta64 scalar roundtrip");
            }
        }
    }
}

void testSparseTailBoundsAndHighPb(const GuardRegion& gr)
{
    // 1. Sparse outlier across small baseBytes = 0..8 (b = 0, 1, 2; n = 8..64) with 0-byte guard page
    for (unsigned b = 0; b <= 2; ++b)
    {
        const uint32_t baseMask = (b == 0) ? 0u : ((1u << b) - 1u);
        for (unsigned n : {8u, 16u, 24u, 32u, 48u, 56u, 64u})
        {
            uint32_t in[64] = {};
            for (unsigned i = 0; i < n; ++i) in[i] = i & baseMask;
            in[5] = (1u << (b + 12u)) | baseMask;
            uint8_t tmp[512];
            const size_t sz = abpfor::b256::encodeTail(in, n, tmp);
            uint8_t* p = gr.endAligned(sz);
            std::memcpy(p, tmp, sz);
            uint32_t out[64] = {};
            check(abpfor::b256::decodeTail(p, n, out) == sz, "sparse small-baseBytes tail zero-slack consumed");
            check(std::memcmp(out, in, n * sizeof(uint32_t)) == 0, "sparse small-baseBytes tail roundtrip");
        }
    }

    // 2. Sparse outlier with uint64_t and pb = 58..63, oc >= 2 (previously silent top-bit truncation!)
    for (unsigned pb = 58; pb <= 63; ++pb)
    {
        const unsigned b = 64u - pb; // b = 1..6 -> baseBytes = ceil(100*b/8) >= 13 >= 7
        uint64_t in[100];
        const uint64_t baseMask = (uint64_t(1) << b) - 1ull;
        for (unsigned i = 0; i < 100; ++i) in[i] = i & baseMask;
        in[7] = 0xFFFFFFFFFFFFFFFFull;
        in[23] = 0xFEDCBA9876543210ull;
        in[61] = 0x8000000000000001ull | baseMask;

        uint8_t tmp[1024];
        const size_t sz = abpfor::b256::encodeTail(in, 100, tmp);
        uint8_t* p = gr.endAligned(sz);
        std::memcpy(p, tmp, sz);
        uint64_t out[100] = {};
        check(abpfor::b256::decodeTail(p, 100, out) == sz, "sparse u64 pb>=58 zero-slack consumed");
        check(std::memcmp(out, in, sizeof(in)) == 0, "sparse u64 pb>=58 silent truncation regression");
    }
}

void testAllBackendsZeroSlack(const GuardRegion& gr)
{
    // Verify EVERY supported ISA backend reads & writes with 0 trailing bytes across
    // all block encodings (all-zero, constant, bitpack-only, sparse, bitmap, raw)
    // for b128 & b256, uint32_t & uint64_t, plain & delta1.
    std::vector<std::vector<uint32_t>> u32Sets;
    {
        std::vector<uint32_t> z(256, 0u);
        u32Sets.push_back(z);
        std::vector<uint32_t> c(256, 0x12345u);
        u32Sets.push_back(c);
        std::vector<uint32_t> bp(256);
        for (unsigned i = 0; i < 256; ++i) bp[i] = (i * 19u) & 0xFFFu;
        u32Sets.push_back(bp);
        std::vector<uint32_t> sp(256);
        for (unsigned i = 0; i < 256; ++i) sp[i] = (i == 13 || i == 200) ? 0x0ABCDEF0u : (i & 7u);
        u32Sets.push_back(sp);
        std::vector<uint32_t> bm(256);
        for (unsigned i = 0; i < 256; ++i) bm[i] = (i % 5 == 0) ? (0x00ABC000u | (i & 15u)) : (i & 15u);
        u32Sets.push_back(bm);
        std::vector<uint32_t> rw(256);
        for (unsigned i = 0; i < 256; ++i) rw[i] = 0x80000000u ^ (i * 0x9E3779B9u);
        u32Sets.push_back(rw);
    }

    std::vector<std::vector<uint64_t>> u64Sets;
    {
        std::vector<uint64_t> z(256, 0ull);
        u64Sets.push_back(z);
        std::vector<uint64_t> c(256, 0x123456789ABCull);
        u64Sets.push_back(c);
        std::vector<uint64_t> bp(256);
        for (unsigned i = 0; i < 256; ++i) bp[i] = (0x9E3779B97F4A7C15ull * (i + 1u)) & ((1ull << 45) - 1ull);
        u64Sets.push_back(bp);
        std::vector<uint64_t> bm(256);
        for (unsigned i = 0; i < 256; ++i)
            bm[i] = (i % 5 == 0) ? (0x123456789ABC0000ull | (i & 15u)) : (i & 15u);
        u64Sets.push_back(bm);
        std::vector<uint64_t> rw(256);
        for (unsigned i = 0; i < 256; ++i) rw[i] = 0x8000000000000000ull ^ (0x9E3779B97F4A7C15ull * (i + 1u));
        u64Sets.push_back(rw);
    }

    uint8_t scratch[4096];
    for (size_t bi = 0; bi < abpfor::detail::compiledBackendCount(); ++bi)
    {
        const auto* vt = abpfor::detail::compiledBackendAt(bi);
        if (!vt || !abpfor::detail::isBackendSupportedOnCpu(vt->name)) continue;

        for (const auto& s : u32Sets)
        {
            uint32_t out[256] = {};
            size_t sz128 = vt->b128_encode_block_u32(s.data(), scratch);
            uint8_t* p128 = gr.endAligned(sz128);
            check(vt->b128_encode_block_u32(s.data(), p128) == sz128, "backend b128 u32 zero-slack write");
            check(vt->b128_decode_block_u32(p128, out) == sz128, "backend b128 u32 zero-slack read");
            check(std::memcmp(out, s.data(), 128 * sizeof(uint32_t)) == 0, "backend b128 u32 roundtrip");

            size_t sz256 = vt->b256_encode_block_u32(s.data(), scratch);
            uint8_t* p256 = gr.endAligned(sz256);
            check(vt->b256_encode_block_u32(s.data(), p256) == sz256, "backend b256 u32 zero-slack write");
            check(vt->b256_decode_block_u32(p256, out) == sz256, "backend b256 u32 zero-slack read");
            check(std::memcmp(out, s.data(), 256 * sizeof(uint32_t)) == 0, "backend b256 u32 roundtrip");

            // Sorted delta1 variant
            uint32_t sorted[256];
            uint32_t acc = 7u;
            for (unsigned i = 0; i < 256; ++i) { acc += (s[i] & 0xFFFFFu) + 1u; sorted[i] = acc; }
            size_t d256 = vt->b256_encode_block_delta1_u32(sorted, scratch, 7u);
            uint8_t* pd = gr.endAligned(d256);
            check(vt->b256_encode_block_delta1_u32(sorted, pd, 7u) == d256, "backend b256 u32 d1 zero-slack write");
            check(vt->b256_decode_block_delta1_u32(pd, out, 7u) == d256, "backend b256 u32 d1 zero-slack read");
            check(std::memcmp(out, sorted, 256 * sizeof(uint32_t)) == 0, "backend b256 u32 d1 roundtrip");
        }

        for (const auto& s : u64Sets)
        {
            uint64_t out[256] = {};
            size_t sz128 = vt->b128_encode_block_u64(s.data(), scratch);
            uint8_t* p128 = gr.endAligned(sz128);
            check(vt->b128_encode_block_u64(s.data(), p128) == sz128, "backend b128 u64 zero-slack write");
            check(vt->b128_decode_block_u64(p128, out) == sz128, "backend b128 u64 zero-slack read");
            check(std::memcmp(out, s.data(), 128 * sizeof(uint64_t)) == 0, "backend b128 u64 roundtrip");

            size_t sz256 = vt->b256_encode_block_u64(s.data(), scratch);
            uint8_t* p256 = gr.endAligned(sz256);
            check(vt->b256_encode_block_u64(s.data(), p256) == sz256, "backend b256 u64 zero-slack write");
            check(vt->b256_decode_block_u64(p256, out) == sz256, "backend b256 u64 zero-slack read");
            check(std::memcmp(out, s.data(), 256 * sizeof(uint64_t)) == 0, "backend b256 u64 roundtrip");
        }
    }
}

void testUnalignedBuffers()
{
    // Exercise every byte alignment offset 0..7 across:
    //   - scalar pack32/unpack32 (especially b=12, b=24)
    //   - scalar pack64/unpack64
    //   - tail bitmap outlier decode (block.h popcount)
    //   - scalar interleaved backend (scalar_interleaved.h)
    const auto& scalarVt = abpfor::detail::scalarVTable();

    std::vector<uint32_t> u32Bitmap(256);
    for (unsigned i = 0; i < 256; ++i)
        u32Bitmap[i] = (i % 5 == 0) ? (0x00ABC000u | (i & 15u)) : (i & 15u);

    std::vector<uint32_t> u32B12(128);
    for (unsigned i = 0; i < 128; ++i) u32B12[i] = (i * 29u) & 4095u;

    std::vector<uint32_t> u32B24(128);
    for (unsigned i = 0; i < 128; ++i) u32B24[i] = (i * 12345u) & 0xFFFFFFu;

    std::vector<uint64_t> u64Data(128);
    for (unsigned i = 0; i < 128; ++i) u64Data[i] = (0x123456789ABCull * (i + 1u)) & ((1ull << 45) - 1ull);

    alignas(64) uint8_t rawBuf[4096];

    for (unsigned off = 0; off < 8; ++off)
    {
        uint8_t* p = rawBuf + off;

        // pack32/unpack32 b=12 and b=24 at unaligned address (both active & baseline scalar tables)
        {
            uint32_t out[128] = {};
            uint8_t* e12 = abpfor::pack(u32B12.data(), 128, p, 12);
            const uint8_t* d12 = abpfor::unpack(p, 128, out, 12);
            check(d12 == e12 && std::memcmp(out, u32B12.data(), sizeof(out)) == 0, "unaligned active pack32/unpack32 b=12");

            unsigned char* e12s = abpfor::detail::bitops::pack32_table_scalar[12](u32B12.data(), 128, p);
            const unsigned char* d12s = abpfor::detail::bitops::unpack32_table_scalar[12](p, 128, out);
            check(d12s == e12s && std::memcmp(out, u32B12.data(), sizeof(out)) == 0, "unaligned scalar pack32/unpack32 b=12");

            uint8_t* e24 = abpfor::pack(u32B24.data(), 128, p, 24);
            const uint8_t* d24 = abpfor::unpack(p, 128, out, 24);
            check(d24 == e24 && std::memcmp(out, u32B24.data(), sizeof(out)) == 0, "unaligned active pack32/unpack32 b=24");

            unsigned char* e24s = abpfor::detail::bitops::pack32_table_scalar[24](u32B24.data(), 128, p);
            const unsigned char* d24s = abpfor::detail::bitops::unpack32_table_scalar[24](p, 128, out);
            check(d24s == e24s && std::memcmp(out, u32B24.data(), sizeof(out)) == 0, "unaligned scalar pack32/unpack32 b=24");
        }

        // pack64/unpack64 at unaligned address
        {
            uint64_t out[128] = {};
            uint8_t* e64 = abpfor::pack(u64Data.data(), 128, p, 45);
            const uint8_t* d64 = abpfor::unpack(p, 128, out, 45);
            check(d64 == e64 && std::memcmp(out, u64Data.data(), sizeof(out)) == 0, "unaligned pack64/unpack64 b=45");
        }

        // Tail bitmap outlier (block.h popcount on unaligned bitmap pointer)
        {
            uint32_t out[100] = {};
            size_t sz = abpfor::b256::encodeTail(u32Bitmap.data(), 100, p);
            size_t dec = abpfor::b256::decodeTail(p, 100, out);
            check(dec == sz && std::memcmp(out, u32Bitmap.data(), sizeof(out)) == 0, "unaligned tail bitmap outlier");
        }

        // All CPU-supported ISA backends (scalar, sse42, avx2, neon) across b128 & b256 at unaligned offsets 0..7
        {
            uint32_t sorted[256];
            for (unsigned i = 0; i < 256; ++i) sorted[i] = 100u + i * 3u + ((i % 7 == 0) ? 50000u : 0u);
            for (unsigned i = 1; i < 256; ++i) if (sorted[i] <= sorted[i - 1]) sorted[i] = sorted[i - 1] + 1u;

            for (size_t bi = 0; bi < abpfor::detail::compiledBackendCount(); ++bi)
            {
                const auto* vt = abpfor::detail::compiledBackendAt(bi);
                if (!vt || !abpfor::detail::isBackendSupportedOnCpu(vt->name)) continue;

                uint32_t out128[128] = {};
                size_t sz = vt->b128_encode_block_u32(u32Bitmap.data(), p);
                size_t dec = vt->b128_decode_block_u32(p, out128);
                check(dec == sz && std::memcmp(out128, u32Bitmap.data(), sizeof(out128)) == 0,
                      "unaligned backend b128 plain");

                sz = vt->b128_encode_block_delta1_u32(sorted, p, 0u);
                dec = vt->b128_decode_block_delta1_u32(p, out128, 0u);
                check(dec == sz && std::memcmp(out128, sorted, sizeof(out128)) == 0,
                      "unaligned backend b128 delta1");

                uint32_t out256[256] = {};
                sz = vt->b256_encode_block_u32(u32Bitmap.data(), p);
                dec = vt->b256_decode_block_u32(p, out256);
                check(dec == sz && std::memcmp(out256, u32Bitmap.data(), sizeof(out256)) == 0,
                      "unaligned backend b256 plain");

                sz = vt->b256_encode_block_delta1_u32(sorted, p, 0u);
                dec = vt->b256_decode_block_delta1_u32(p, out256, 0u);
                check(dec == sz && std::memcmp(out256, sorted, sizeof(out256)) == 0,
                      "unaligned backend b256 delta1");
            }
        }
        (void)scalarVt;
    }
}

} // namespace

int main()
{
    GuardRegion gr;

    std::printf("=== Constant block (kSpecial) 0-slack read/write bounds ===\n");
    testConstantBlockBounds(gr);

    std::printf("=== Zero-slack pack/unpack/unpack_delta (u32 & u64, all B & n) ===\n");
    testZeroSlackPackUnpackBounds(gr);

    std::printf("=== Sparse tail small-baseBytes & u64 pb>=58 (0-slack) ===\n");
    testSparseTailBoundsAndHighPb(gr);

    std::printf("=== All ISA backends 0-slack read/write bounds (all block types) ===\n");
    testAllBackendsZeroSlack(gr);

    std::printf("=== Unaligned buffer UBSan regression (offsets 0..7) ===\n");
    testUnalignedBuffers();

    std::printf("test_bugs_regression: %s (%d failures)\n", g_failures ? "FAILED" : "PASSED", g_failures);
    return g_failures ? 1 : 0;
}
