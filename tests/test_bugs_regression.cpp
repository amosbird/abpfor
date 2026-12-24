// Regression tests for every empirically reproduced bug fixed in abpfor:
//   1. Constant block (kSpecial) read over-read > kUnpackSlack=3 and write overflow
//      past reported length (codec_backend.h / block.h).
//   2. Unpack read over-reads > kUnpackSlack=3:
//      - unpack<uint64_t> (B = 33..63, especially B = 58..63)
//      - unpack_delta<uint32_t> (B = 1..32, K = 32 last word)
//      - unpack_delta<uint64_t> (B = 1..64, K = 32 last word and Strategy 2)
//      - decodeTail sparse outlier when b == 0 / baseBytes < 5
//   3. pack<uint32_t> B = 12 write overflow past packedBytes(n, 12) (pack_b12_loop).
//   4. decodeTail uint64_t sparse outlier top-bit truncation for pb = 58..63, oc >= 2.
//   5. Unaligned pointer dereferences under UBSan across block.h bitmap popcount,
//      pack_internal.h, pack32.h (b=12/b=24), and scalar_interleaved.h (offsets 0..7).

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

        // Exact read bounds with kUnpackSlack = 3
        uint8_t* rBuf = gr.endAligned(exactSz + abpfor::kUnpackSlack);
        std::memmove(rBuf, w256, exactSz);
        uint32_t out[256] = {};
        check(abpfor::b256::decodeBlock(rBuf, out) == exactSz, "b256 u32 constant decode exact slack");
        check(out[0] == val && out[255] == val, "b256 u32 constant decode values");
        check(abpfor::b128::decodeBlock(rBuf, out) == exactSz, "b128 u32 constant decode exact slack");
        check(abpfor::b256::decodeTail(rBuf, 37, out) == exactSz, "tail u32 constant decode exact slack");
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

        // Plain constant write + read bounds
        uint8_t* w256 = gr.endAligned(exactSz);
        check(abpfor::b256::encodeBlock(in256, w256) == exactSz, "b256 u64 constant encode exact write");
        uint8_t* w128 = gr.endAligned(exactSz);
        check(abpfor::b128::encodeBlock(in256, w128) == exactSz, "b128 u64 constant encode exact write");
        uint8_t* wTail = gr.endAligned(exactSz);
        check(abpfor::b256::encodeTail(in256, 37, wTail) == exactSz, "tail u64 constant encode exact write");

        uint8_t* rBuf = gr.endAligned(exactSz + abpfor::kUnpackSlack);
        std::memmove(rBuf, w256, exactSz);
        uint64_t out[256] = {};
        check(abpfor::b256::decodeBlock(rBuf, out) == exactSz, "b256 u64 constant decode exact slack");
        check(out[0] == val && out[255] == val, "b256 u64 constant decode values");
        check(abpfor::b128::decodeBlock(rBuf, out) == exactSz, "b128 u64 constant decode exact slack");
        check(abpfor::b256::decodeTail(rBuf, 37, out) == exactSz, "tail u64 constant decode exact slack");

        // Delta1 constant write + read bounds
        if (b <= 54) // keep (val + 1) * 256 without overflow
        {
            uint8_t* wd = gr.endAligned(exactSz);
            check(abpfor::b256::encodeBlockDelta1(d1in, wd, uint64_t{0}) == exactSz, "b256 u64 d1 constant write");
            uint8_t* rd = gr.endAligned(exactSz + abpfor::kUnpackSlack);
            std::memmove(rd, wd, exactSz);
            check(abpfor::b256::decodeBlockDelta1(rd, out, uint64_t{0}) == exactSz, "b256 u64 d1 constant read");
            check(out[255] == d1in[255], "b256 u64 d1 constant value");
            check(abpfor::b256::decodeTailDelta1(rd, 37, out, uint64_t{0}) == exactSz, "tail u64 d1 constant read");
            check(out[36] == d1in[36], "tail u64 d1 constant value");
        }
    }
}

void testUnpackSlackBounds(const GuardRegion& gr)
{
    // 1. unpack<uint64_t> across all b=1..64, n=1..128 with exact kUnpackSlack=3
    {
        uint64_t in[128], out[128];
        uint8_t tmp[128 * 8 + 16];
        for (unsigned b = 1; b <= 64; ++b)
        {
            const uint64_t m = abpfor::mask<uint64_t>(b);
            for (unsigned i = 0; i < 128; ++i) in[i] = (0x9E3779B97F4A7C15ull * (i + 1u)) & m;

            for (unsigned n = 1; n <= 128; ++n)
            {
                uint8_t* end = abpfor::pack(in, n, tmp, b);
                const size_t sz = static_cast<size_t>(end - tmp);
                uint8_t* p = gr.endAligned(sz + abpfor::kUnpackSlack);
                std::memcpy(p, tmp, sz);
                const uint8_t* r = abpfor::unpack(p, n, out, b);
                check(static_cast<size_t>(r - p) == sz, "unpack64 consumed != packed");
                check(std::memcmp(out, in, n * sizeof(uint64_t)) == 0, "unpack64 roundtrip");
            }
        }
    }

    // 2. unpack_delta<uint32_t> across all b=1..32, n=1..128 with exact kUnpackSlack=3
    //    (explicitly exercises BOTH baseline scalar AND active/AVX2 tables!)
    {
        uint32_t deltas[128], out[128];
        uint8_t tmp[128 * 4 + 16];
        for (unsigned b = 1; b <= 32; ++b)
        {
            const uint32_t m = abpfor::mask<uint32_t>(b);
            for (unsigned i = 0; i < 128; ++i) deltas[i] = (0x9E3779B9u * (i + 1u)) & m;

            for (unsigned n = 1; n <= 128; ++n)
            {
                uint8_t* end = abpfor::pack(deltas, n, tmp, b);
                const size_t sz = static_cast<size_t>(end - tmp);
                uint8_t* p = gr.endAligned(sz + abpfor::kUnpackSlack);
                std::memcpy(p, tmp, sz);

                // Active (AVX2 on AVX2 hosts)
                const uint8_t* r = abpfor::unpack_delta(p, n, out, b, 100u);
                check(static_cast<size_t>(r - p) == sz, "unpack_delta32 active consumed != packed");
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
                check(static_cast<size_t>(rs - p) == sz, "unpack_delta32 scalar consumed != packed");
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

    // 3. unpack_delta<uint64_t> across all b=1..64, n=1..128 with exact kUnpackSlack=3
    {
        uint64_t deltas[128], out[128];
        uint8_t tmp[128 * 8 + 16];
        for (unsigned b = 1; b <= 64; ++b)
        {
            const uint64_t m = abpfor::mask<uint64_t>(b);
            for (unsigned i = 0; i < 128; ++i) deltas[i] = (0x9E3779B97F4A7C15ull * (i + 1u)) & m;

            for (unsigned n = 1; n <= 128; ++n)
            {
                uint8_t* end = abpfor::pack(deltas, n, tmp, b);
                const size_t sz = static_cast<size_t>(end - tmp);
                uint8_t* p = gr.endAligned(sz + abpfor::kUnpackSlack);
                std::memcpy(p, tmp, sz);
                const uint8_t* r = abpfor::unpack_delta(p, n, out, b, 100ull);
                check(static_cast<size_t>(r - p) == sz, "unpack_delta64 consumed != packed");
                uint64_t acc = 100ull;
                bool ok = true;
                for (unsigned i = 0; i < n; ++i)
                {
                    acc += deltas[i] + 1ull;
                    if (out[i] != acc) { ok = false; break; }
                }
                check(ok, "unpack_delta64 roundtrip");
            }
        }
    }

    // 4. pack32 b=12 exact write bounds (BOTH baseline scalar & active/AVX2 tables)
    {
        uint32_t in[128], out[128];
        for (unsigned i = 0; i < 128; ++i) in[i] = (i * 37u + 13u) & 4095u;
        const unsigned ns[] = {32, 64, 96, 128};
        for (unsigned n : ns)
        {
            const size_t exactSz = abpfor::packedBytes(n, 12);
            uint8_t* w = gr.endAligned(exactSz);
            uint8_t* end = abpfor::pack(in, n, w, 12);
            check(static_cast<size_t>(end - w) == exactSz, "pack32 active b=12 exact write bounds");

            unsigned char* ends = abpfor::detail::bitops::pack32_table_scalar[12](in, n, w);
            check(static_cast<size_t>(ends - w) == exactSz, "pack32 scalar b=12 exact write bounds");

            uint8_t* r = gr.endAligned(exactSz + abpfor::kUnpackSlack);
            std::memmove(r, w, exactSz);
            abpfor::unpack(r, n, out, 12);
            check(std::memcmp(out, in, n * sizeof(uint32_t)) == 0, "pack32 active b=12 roundtrip");
            std::memset(out, 0, sizeof(out));
            abpfor::detail::bitops::unpack32_table_scalar[12](r, n, out);
            check(std::memcmp(out, in, n * sizeof(uint32_t)) == 0, "pack32 scalar b=12 roundtrip");
        }
    }
}

void testSparseTailBoundsAndHighPb(const GuardRegion& gr)
{
    // 1. Sparse outlier with b=0 (baseBytes == 0 < 5) + exact kUnpackSlack=3 guard page
    {
        uint32_t in[64] = {};
        in[5] = 1u; // b=0, oc=1, pb=1 -> sparse outlier with 0 trailing base bytes!
        uint8_t tmp[512];
        const size_t sz = abpfor::b256::encodeTail(in, 64, tmp);
        uint8_t* p = gr.endAligned(sz + abpfor::kUnpackSlack);
        std::memcpy(p, tmp, sz);
        uint32_t out[64] = {};
        check(abpfor::b256::decodeTail(p, 64, out) == sz, "sparse b=0 tail decode consumed");
        check(std::memcmp(out, in, sizeof(in)) == 0, "sparse b=0 tail decode roundtrip");
    }

    // 2. Sparse outlier with uint64_t and pb = 58..63, oc >= 2 (previously silent top-bit truncation!)
    for (unsigned pb = 58; pb <= 63; ++pb)
    {
        const unsigned b = 64u - pb; // b = 1..6 -> baseBytes = ceil(100*b/8) >= 13 >= 5
        uint64_t in[100];
        const uint64_t baseMask = (uint64_t(1) << b) - 1ull;
        for (unsigned i = 0; i < 100; ++i) in[i] = i & baseMask;
        in[7] = 0xFFFFFFFFFFFFFFFFull;
        in[23] = 0xFEDCBA9876543210ull;
        in[61] = 0x8000000000000001ull | baseMask;

        uint8_t tmp[1024];
        const size_t sz = abpfor::b256::encodeTail(in, 100, tmp);
        uint8_t* p = gr.endAligned(sz + abpfor::kUnpackSlack);
        std::memcpy(p, tmp, sz);
        uint64_t out[100] = {};
        check(abpfor::b256::decodeTail(p, 100, out) == sz, "sparse u64 pb>=58 consumed");
        check(std::memcmp(out, in, sizeof(in)) == 0, "sparse u64 pb>=58 silent truncation regression");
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

    std::printf("=== Constant block (kSpecial) read/write bounds ===\n");
    testConstantBlockBounds(gr);

    std::printf("=== Unpack kUnpackSlack=3 & pack b=12 bounds ===\n");
    testUnpackSlackBounds(gr);

    std::printf("=== Sparse tail b=0 & u64 pb>=58 regression ===\n");
    testSparseTailBoundsAndHighPb(gr);

    std::printf("=== Unaligned buffer UBSan regression (offsets 0..7) ===\n");
    testUnalignedBuffers();

    std::printf("test_bugs_regression: %s (%d failures)\n", g_failures ? "FAILED" : "PASSED", g_failures);
    return g_failures ? 1 : 0;
}
