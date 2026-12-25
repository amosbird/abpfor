// Test: runtime dynamic ISA dispatch and cross-ISA wire compatibility.
//
// Verifies:
//   1. activeBackendName() matches the best CPU-supported backend on this host.
//   2. Every compiled backend supported on the host CPU (e.g., scalar, sse42,
//      avx2 on x86-64; scalar, neon on AArch64) round-trips all block types
//      (all-zero, constant, bitpack-only, sparse outliers, bitmap outliers, raw)
//      across b128 & b256, uint32_t & uint64_t, plain / delta0 / delta1,
//      single-block & multi-block streams with tails.
//   3. Cross-ISA compatibility: every supported backend encodes byte-for-byte
//      identical wire output AND decodes every other backend's output identically.

#include "abpfor.h"
#include "core/pack.h"
#include "detail/dispatch.h"
#include "isa/isa_kernels.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace
{

int g_failures = 0;

// Exercises the pre-main kInitVTable self-initializing thunk path BEFORE
// eagerInitVTable() runs (priority 101 runs before default constructors).
static bool g_pre_main_checked = false;
static bool g_pre_main_ok = false;

__attribute__((constructor(101))) static void testPreMainInitThunk()
{
    uint32_t in[256], out[256] = {};
    for (unsigned i = 0; i < 256; ++i) in[i] = 1000u + i * 3u;
    uint8_t buf[2048] = {};
    const size_t enc = abpfor::b256::encodeBlockDelta1(in, buf, 0u);
    const size_t dec = abpfor::b256::decodeBlockDelta1(buf, out, 0u);
    const char* name = abpfor::activeBackendName();
    g_pre_main_checked = true;
    g_pre_main_ok = (enc == dec) && (std::memcmp(in, out, sizeof(in)) == 0) && (name != nullptr) && (name[0] != '\0');
}

void check(bool cond, const char* msg)
{
    if (!cond)
    {
        std::printf("FAIL: %s\n", msg);
        ++g_failures;
    }
}

template <typename T>
std::vector<std::vector<T>> makeTestDatasets(unsigned n, bool sorted)
{
    std::vector<std::vector<T>> sets;
    constexpr unsigned W = sizeof(T) * 8;

    // 1. All-zero (plain) or stride-1 (sorted)
    {
        std::vector<T> v(n);
        for (unsigned i = 0; i < n; ++i) v[i] = sorted ? T(100 + i) : T(0);
        sets.push_back(std::move(v));
    }

    // 2. Constant (plain) or constant-stride > 1 (sorted)
    {
        std::vector<T> v(n);
        for (unsigned i = 0; i < n; ++i) v[i] = sorted ? T(50 + T(i) * 17) : T(0x12345u);
        sets.push_back(std::move(v));
    }

    // 3. Bitpack-only (moderate width)
    {
        std::mt19937_64 rng(1001 + n + W);
        std::vector<T> v(n);
        T acc = 10;
        for (unsigned i = 0; i < n; ++i)
        {
            T d = static_cast<T>(rng() & 0x3FFu);
            if (sorted) { acc += d + 1; v[i] = acc; }
            else v[i] = d;
        }
        sets.push_back(std::move(v));
    }

    // 4. Sparse outliers (~2% large values)
    {
        std::mt19937_64 rng(2002 + n + W);
        std::vector<T> v(n);
        T acc = 7;
        for (unsigned i = 0; i < n; ++i)
        {
            T d = (rng() % 50 == 0) ? static_cast<T>(rng() & ((W == 32) ? 0x0FFFFFFFull : 0x0000FFFFFFFFFFFFull))
                                    : static_cast<T>(rng() & 0x1Fu);
            if (sorted) { acc += d + 1; v[i] = acc; }
            else v[i] = d;
        }
        sets.push_back(std::move(v));
    }

    // 5. Bitmap outliers (~18% large values)
    {
        std::mt19937_64 rng(3003 + n + W);
        std::vector<T> v(n);
        T acc = 3;
        for (unsigned i = 0; i < n; ++i)
        {
            T d = (rng() % 6 == 0) ? static_cast<T>(rng() & ((W == 32) ? 0x00FFFFFFull : 0x00000FFFFFFFFFFFull))
                                   : static_cast<T>(rng() & 0x0Fu);
            if (sorted) { acc += d + 1; v[i] = acc; }
            else v[i] = d;
        }
        sets.push_back(std::move(v));
    }

    // 6. Full-width / raw-triggering values (plain) or wide 64-bit deltas
    if (!sorted)
    {
        std::mt19937_64 rng(4004 + n + W);
        std::vector<T> v(n);
        for (unsigned i = 0; i < n; ++i) v[i] = static_cast<T>(rng());
        sets.push_back(std::move(v));
    }
    else
    {
        // Delta0 with duplicates (non-decreasing)
        std::mt19937_64 rng(5005 + n + W);
        std::vector<T> v(n);
        T acc = 1000;
        for (unsigned i = 0; i < n; ++i)
        {
            acc += (rng() % 3 == 0) ? T(0) : static_cast<T>(rng() & 0x7Fu);
            v[i] = acc;
        }
        sets.push_back(std::move(v));
    }

    return sets;
}

template <typename T, unsigned BS>
void testCrossIsaFor(const std::vector<const abpfor::detail::BackendVTable*>& backends)
{
    const unsigned streamSizes[] = {BS, BS * 3 + 73};
    for (unsigned n : streamSizes)
    {
        // Plain datasets
        for (const auto& data : makeTestDatasets<T>(n, false))
        {
            const size_t cap = (BS == 128) ? abpfor::b128::maxCompressedSize<T>(n)
                                           : abpfor::b256::maxCompressedSize<T>(n);

            std::vector<std::vector<uint8_t>> encoded(backends.size());
            std::vector<size_t> encSizes(backends.size());

            for (size_t bi = 0; bi < backends.size(); ++bi)
            {
                const auto* vt = backends[bi];
                encoded[bi].assign(cap, 0xA5);
                if constexpr (BS == 128 && sizeof(T) == 4)
                    encSizes[bi] = (n == BS) ? vt->b128_encode_block_u32(data.data(), encoded[bi].data())
                                             : vt->b128_encode_u32(data.data(), n, encoded[bi].data());
                else if constexpr (BS == 128 && sizeof(T) == 8)
                    encSizes[bi] = (n == BS) ? vt->b128_encode_block_u64(data.data(), encoded[bi].data())
                                             : vt->b128_encode_u64(data.data(), n, encoded[bi].data());
                else if constexpr (BS == 256 && sizeof(T) == 4)
                    encSizes[bi] = (n == BS) ? vt->b256_encode_block_u32(data.data(), encoded[bi].data())
                                             : vt->b256_encode_u32(data.data(), n, encoded[bi].data());
                else
                    encSizes[bi] = (n == BS) ? vt->b256_encode_block_u64(data.data(), encoded[bi].data())
                                             : vt->b256_encode_u64(data.data(), n, encoded[bi].data());

                if (bi > 0)
                {
                    check(encSizes[bi] == encSizes[0], "plain wire size mismatch across ISA backends");
                    if (encSizes[bi] == encSizes[0])
                        check(std::memcmp(encoded[bi].data(), encoded[0].data(), encSizes[0]) == 0,
                              "plain wire bytes mismatch across ISA backends");
                }
            }

            // Cross-decode every encoder's output with every decoder
            for (size_t ei = 0; ei < backends.size(); ++ei)
            {
                for (size_t di = 0; di < backends.size(); ++di)
                {
                    const auto* dvt = backends[di];
                    std::vector<T> out(n, T(0));
                    size_t dec = 0;
                    if constexpr (BS == 128 && sizeof(T) == 4)
                        dec = (n == BS) ? dvt->b128_decode_block_u32(encoded[ei].data(), out.data())
                                        : dvt->b128_decode_u32(encoded[ei].data(), n, out.data());
                    else if constexpr (BS == 128 && sizeof(T) == 8)
                        dec = (n == BS) ? dvt->b128_decode_block_u64(encoded[ei].data(), out.data())
                                        : dvt->b128_decode_u64(encoded[ei].data(), n, out.data());
                    else if constexpr (BS == 256 && sizeof(T) == 4)
                        dec = (n == BS) ? dvt->b256_decode_block_u32(encoded[ei].data(), out.data())
                                        : dvt->b256_decode_u32(encoded[ei].data(), n, out.data());
                    else
                        dec = (n == BS) ? dvt->b256_decode_block_u64(encoded[ei].data(), out.data())
                                        : dvt->b256_decode_u64(encoded[ei].data(), n, out.data());

                    check(dec == encSizes[ei], "plain cross-ISA consumed != written");
                    check(out == data, "plain cross-ISA roundtrip mismatch");
                }
            }
        }

        // Sorted datasets (Delta0 and Delta1)
        for (const auto& data : makeTestDatasets<T>(n, true))
        {
            const T start = data[0] > 0 ? data[0] - 1 : T(0);
            bool strictlyIncreasing = (data[0] > start);
            for (unsigned i = 1; i < n && strictlyIncreasing; ++i)
                if (data[i] <= data[i - 1]) strictlyIncreasing = false;

            const size_t cap = (BS == 128) ? abpfor::b128::maxCompressedSize<T>(n)
                                           : abpfor::b256::maxCompressedSize<T>(n);

            for (int mode = 0; mode < 2; ++mode)
            {
                if (mode == 1 && !strictlyIncreasing) continue;

                std::vector<std::vector<uint8_t>> encoded(backends.size());
                std::vector<size_t> encSizes(backends.size());

                for (size_t bi = 0; bi < backends.size(); ++bi)
                {
                    const auto* vt = backends[bi];
                    encoded[bi].assign(cap, 0x5A);
                    if (mode == 0)
                    {
                        if constexpr (BS == 128 && sizeof(T) == 4)
                            encSizes[bi] = (n == BS) ? vt->b128_encode_block_delta0_u32(data.data(), encoded[bi].data(), start)
                                                     : vt->b128_encode_delta0_u32(data.data(), n, encoded[bi].data(), start);
                        else if constexpr (BS == 128 && sizeof(T) == 8)
                            encSizes[bi] = (n == BS) ? vt->b128_encode_block_delta0_u64(data.data(), encoded[bi].data(), start)
                                                     : vt->b128_encode_delta0_u64(data.data(), n, encoded[bi].data(), start);
                        else if constexpr (BS == 256 && sizeof(T) == 4)
                            encSizes[bi] = (n == BS) ? vt->b256_encode_block_delta0_u32(data.data(), encoded[bi].data(), start)
                                                     : vt->b256_encode_delta0_u32(data.data(), n, encoded[bi].data(), start);
                        else
                            encSizes[bi] = (n == BS) ? vt->b256_encode_block_delta0_u64(data.data(), encoded[bi].data(), start)
                                                     : vt->b256_encode_delta0_u64(data.data(), n, encoded[bi].data(), start);
                    }
                    else
                    {
                        if constexpr (BS == 128 && sizeof(T) == 4)
                            encSizes[bi] = (n == BS) ? vt->b128_encode_block_delta1_u32(data.data(), encoded[bi].data(), start)
                                                     : vt->b128_encode_delta1_u32(data.data(), n, encoded[bi].data(), start);
                        else if constexpr (BS == 128 && sizeof(T) == 8)
                            encSizes[bi] = (n == BS) ? vt->b128_encode_block_delta1_u64(data.data(), encoded[bi].data(), start)
                                                     : vt->b128_encode_delta1_u64(data.data(), n, encoded[bi].data(), start);
                        else if constexpr (BS == 256 && sizeof(T) == 4)
                            encSizes[bi] = (n == BS) ? vt->b256_encode_block_delta1_u32(data.data(), encoded[bi].data(), start)
                                                     : vt->b256_encode_delta1_u32(data.data(), n, encoded[bi].data(), start);
                        else
                            encSizes[bi] = (n == BS) ? vt->b256_encode_block_delta1_u64(data.data(), encoded[bi].data(), start)
                                                     : vt->b256_encode_delta1_u64(data.data(), n, encoded[bi].data(), start);
                    }

                    if (bi > 0)
                    {
                        check(encSizes[bi] == encSizes[0], "delta wire size mismatch across ISA backends");
                        if (encSizes[bi] == encSizes[0])
                            check(std::memcmp(encoded[bi].data(), encoded[0].data(), encSizes[0]) == 0,
                                  "delta wire bytes mismatch across ISA backends");
                    }
                }

                for (size_t ei = 0; ei < backends.size(); ++ei)
                {
                    for (size_t di = 0; di < backends.size(); ++di)
                    {
                        const auto* dvt = backends[di];
                        std::vector<T> out(n, T(0));
                        size_t dec = 0;
                        if (mode == 0)
                        {
                            if constexpr (BS == 128 && sizeof(T) == 4)
                                dec = (n == BS) ? dvt->b128_decode_block_delta0_u32(encoded[ei].data(), out.data(), start)
                                                : dvt->b128_decode_delta0_u32(encoded[ei].data(), n, out.data(), start);
                            else if constexpr (BS == 128 && sizeof(T) == 8)
                                dec = (n == BS) ? dvt->b128_decode_block_delta0_u64(encoded[ei].data(), out.data(), start)
                                                : dvt->b128_decode_delta0_u64(encoded[ei].data(), n, out.data(), start);
                            else if constexpr (BS == 256 && sizeof(T) == 4)
                                dec = (n == BS) ? dvt->b256_decode_block_delta0_u32(encoded[ei].data(), out.data(), start)
                                                : dvt->b256_decode_delta0_u32(encoded[ei].data(), n, out.data(), start);
                            else
                                dec = (n == BS) ? dvt->b256_decode_block_delta0_u64(encoded[ei].data(), out.data(), start)
                                                : dvt->b256_decode_delta0_u64(encoded[ei].data(), n, out.data(), start);
                        }
                        else
                        {
                            if constexpr (BS == 128 && sizeof(T) == 4)
                                dec = (n == BS) ? dvt->b128_decode_block_delta1_u32(encoded[ei].data(), out.data(), start)
                                                : dvt->b128_decode_delta1_u32(encoded[ei].data(), n, out.data(), start);
                            else if constexpr (BS == 128 && sizeof(T) == 8)
                                dec = (n == BS) ? dvt->b128_decode_block_delta1_u64(encoded[ei].data(), out.data(), start)
                                                : dvt->b128_decode_delta1_u64(encoded[ei].data(), n, out.data(), start);
                            else if constexpr (BS == 256 && sizeof(T) == 4)
                                dec = (n == BS) ? dvt->b256_decode_block_delta1_u32(encoded[ei].data(), out.data(), start)
                                                : dvt->b256_decode_delta1_u32(encoded[ei].data(), n, out.data(), start);
                            else
                                dec = (n == BS) ? dvt->b256_decode_block_delta1_u64(encoded[ei].data(), out.data(), start)
                                                : dvt->b256_decode_delta1_u64(encoded[ei].data(), n, out.data(), start);
                        }

                        check(dec == encSizes[ei], "delta cross-ISA consumed != written");
                        check(out == data, "delta cross-ISA roundtrip mismatch");
                    }
                }
            }
        }
    }
}

template <typename T>
void testCrossIsaTails(const std::vector<const abpfor::detail::BackendVTable*>& backends)
{
    const unsigned tailSizes[] = {1, 17, 73, 127};
    for (unsigned n : tailSizes)
    {
        for (const auto& data : makeTestDatasets<T>(n, false))
        {
            const size_t cap = abpfor::b256::maxCompressedSize<T>(n);
            std::vector<std::vector<uint8_t>> encoded(backends.size());
            std::vector<size_t> encSizes(backends.size());
            for (size_t bi = 0; bi < backends.size(); ++bi)
            {
                encoded[bi].assign(cap, 0xCC);
                if constexpr (sizeof(T) == 4)
                    encSizes[bi] = backends[bi]->tail_encode_u32(data.data(), n, encoded[bi].data());
                else
                    encSizes[bi] = backends[bi]->tail_encode_u64(data.data(), n, encoded[bi].data());
                if (bi > 0)
                {
                    check(encSizes[bi] == encSizes[0], "tail plain size mismatch across ISA");
                    if (encSizes[bi] == encSizes[0])
                        check(std::memcmp(encoded[bi].data(), encoded[0].data(), encSizes[0]) == 0,
                              "tail plain bytes mismatch across ISA");
                }
            }
            for (size_t ei = 0; ei < backends.size(); ++ei)
            {
                for (size_t di = 0; di < backends.size(); ++di)
                {
                    std::vector<T> out(n, T(0));
                    size_t dec = 0;
                    if constexpr (sizeof(T) == 4)
                        dec = backends[di]->tail_decode_u32(encoded[ei].data(), n, out.data());
                    else
                        dec = backends[di]->tail_decode_u64(encoded[ei].data(), n, out.data());
                    check(dec == encSizes[ei] && out == data, "tail plain cross-ISA roundtrip");
                }
            }
        }

        for (const auto& data : makeTestDatasets<T>(n, true))
        {
            const T start = data[0] > 0 ? data[0] - 1 : T(0);
            bool strictlyIncreasing = (data[0] > start);
            for (unsigned i = 1; i < n && strictlyIncreasing; ++i)
                if (data[i] <= data[i - 1]) strictlyIncreasing = false;
            const size_t cap = abpfor::b256::maxCompressedSize<T>(n);

            for (int mode = 0; mode < 2; ++mode)
            {
                if (mode == 1 && !strictlyIncreasing) continue;
                std::vector<std::vector<uint8_t>> encoded(backends.size());
                std::vector<size_t> encSizes(backends.size());
                for (size_t bi = 0; bi < backends.size(); ++bi)
                {
                    encoded[bi].assign(cap, 0x33);
                    if (mode == 0)
                    {
                        if constexpr (sizeof(T) == 4)
                            encSizes[bi] = backends[bi]->tail_encode_delta0_u32(data.data(), n, encoded[bi].data(), start);
                        else
                            encSizes[bi] = backends[bi]->tail_encode_delta0_u64(data.data(), n, encoded[bi].data(), start);
                    }
                    else
                    {
                        if constexpr (sizeof(T) == 4)
                            encSizes[bi] = backends[bi]->tail_encode_delta1_u32(data.data(), n, encoded[bi].data(), start);
                        else
                            encSizes[bi] = backends[bi]->tail_encode_delta1_u64(data.data(), n, encoded[bi].data(), start);
                    }
                    if (bi > 0)
                    {
                        check(encSizes[bi] == encSizes[0], "tail delta size mismatch across ISA");
                        if (encSizes[bi] == encSizes[0])
                            check(std::memcmp(encoded[bi].data(), encoded[0].data(), encSizes[0]) == 0,
                                  "tail delta bytes mismatch across ISA");
                    }
                }
                for (size_t ei = 0; ei < backends.size(); ++ei)
                {
                    for (size_t di = 0; di < backends.size(); ++di)
                    {
                        std::vector<T> out(n, T(0));
                        size_t dec = 0;
                        if (mode == 0)
                        {
                            if constexpr (sizeof(T) == 4)
                                dec = backends[di]->tail_decode_delta0_u32(encoded[ei].data(), n, out.data(), start);
                            else
                                dec = backends[di]->tail_decode_delta0_u64(encoded[ei].data(), n, out.data(), start);
                        }
                        else
                        {
                            if constexpr (sizeof(T) == 4)
                                dec = backends[di]->tail_decode_delta1_u32(encoded[ei].data(), n, out.data(), start);
                            else
                                dec = backends[di]->tail_decode_delta1_u64(encoded[ei].data(), n, out.data(), start);
                        }
                        check(dec == encSizes[ei] && out == data, "tail delta cross-ISA roundtrip");
                    }
                }
            }
        }
    }
}

void testScalarVsAvx2Bitops()
{
    // Directly exercise baseline scalar pack32/unpack32/unpack32_delta tables
    // (which are otherwise bypassed on AVX2 hosts once g_active_* upgrades to AVX2)
    // and verify byte-for-byte wire equivalence with the AVX2 tables.
    std::mt19937 rng(7777);
    const unsigned ns[] = {1, 7, 19, 31, 32, 33, 64, 73, 128};
    for (unsigned b = 1; b <= 32; ++b)
    {
        const uint32_t m = abpfor::mask<uint32_t>(b);
        for (unsigned n : ns)
        {
            std::vector<uint32_t> in(n);
            for (unsigned i = 0; i < n; ++i) in[i] = rng() & m;

            std::vector<unsigned char> bufScalar(n * 4u + 16u, 0xAA);
            unsigned char* endScalar = abpfor::detail::bitops::pack32_table_scalar[b](in.data(), n, bufScalar.data());
            const size_t szScalar = static_cast<size_t>(endScalar - bufScalar.data());

            std::vector<uint32_t> outScalar(n, 0u);
            const unsigned char* dScalar =
                abpfor::detail::bitops::unpack32_table_scalar[b](bufScalar.data(), n, outScalar.data());
            check(static_cast<size_t>(dScalar - bufScalar.data()) == szScalar && outScalar == in,
                  "scalar pack32/unpack32 roundtrip");

            std::vector<uint32_t> outDeltaScalar(n, 0u);
            const unsigned char* ddScalar =
                abpfor::detail::bitops::unpack32_delta_table_scalar[b](bufScalar.data(), n, outDeltaScalar.data(), 42u);
            check(static_cast<size_t>(ddScalar - bufScalar.data()) == szScalar, "scalar unpack32_delta consumed");
            uint32_t acc = 42u;
            for (unsigned i = 0; i < n; ++i)
            {
                acc += in[i] + 1u;
                check(outDeltaScalar[i] == acc, "scalar unpack32_delta values");
            }

#if ABPFOR_ENABLE_X86_64_ISA
            if (abpfor::detail::cpuSupportsAvx2())
            {
                std::vector<unsigned char> bufAvx2(n * 4u + 16u, 0xAA);
                unsigned char* endAvx2 = abpfor::isa::avx2::kPack32Table[b](in.data(), n, bufAvx2.data());
                const size_t szAvx2 = static_cast<size_t>(endAvx2 - bufAvx2.data());
                check(szAvx2 == szScalar && std::memcmp(bufAvx2.data(), bufScalar.data(), szScalar) == 0,
                      "scalar vs avx2 pack32 wire equivalence");

                std::vector<uint32_t> outAvx2(n, 0u);
                const unsigned char* dAvx2 = abpfor::isa::avx2::kUnpack32Table[b](bufScalar.data(), n, outAvx2.data());
                check(static_cast<size_t>(dAvx2 - bufScalar.data()) == szScalar && outAvx2 == in,
                      "avx2 unpack32 of scalar wire");

                std::vector<uint32_t> outDeltaAvx2(n, 0u);
                const unsigned char* ddAvx2 =
                    abpfor::isa::avx2::kUnpack32DeltaTable[b](bufScalar.data(), n, outDeltaAvx2.data(), 42u);
                check(static_cast<size_t>(ddAvx2 - bufScalar.data()) == szScalar && outDeltaAvx2 == outDeltaScalar,
                      "avx2 vs scalar unpack32_delta equivalence");
            }
#endif
        }
    }

    // Directly exercise baseline scalar vs AVX2 unpack_delta64 tables across b=1..64.
    std::mt19937_64 rng64(8888);
    for (unsigned b = 1; b <= 64; ++b)
    {
        const uint64_t m = abpfor::mask<uint64_t>(b);
        for (unsigned n : ns)
        {
            std::vector<uint64_t> in(n);
            for (unsigned i = 0; i < n; ++i) in[i] = rng64() & m;

            std::vector<unsigned char> buf(n * 8u + 16u, 0xBB);
            unsigned char* endP = abpfor::pack(in.data(), n, buf.data(), b);
            const size_t sz = static_cast<size_t>(endP - buf.data());

            std::vector<uint64_t> outScalar(n, 0ull);
            const unsigned char* ds =
                abpfor::detail::bitops::unpack_delta64_table_scalar[b](buf.data(), n, outScalar.data(), 42ull);
            check(static_cast<size_t>(ds - buf.data()) == sz, "scalar unpack_delta64 consumed");
            uint64_t acc = 42ull;
            for (unsigned i = 0; i < n; ++i)
            {
                acc += in[i] + 1ull;
                check(outScalar[i] == acc, "scalar unpack_delta64 values");
            }

#if ABPFOR_ENABLE_X86_64_ISA
            if (abpfor::detail::cpuSupportsAvx2())
            {
                std::vector<uint64_t> outAvx2(n, 0ull);
                const unsigned char* da =
                    abpfor::isa::avx2::kUnpackDelta64Table[b](buf.data(), n, outAvx2.data(), 42ull);
                check(static_cast<size_t>(da - buf.data()) == sz && outAvx2 == outScalar,
                      "avx2 vs scalar unpack_delta64 equivalence");
            }
#endif
        }
    }
}

} // namespace

int main()
{
    check(g_pre_main_checked && g_pre_main_ok, "pre-main kInitVTable self-initializing thunk");

    const char* active = abpfor::activeBackendName();
    std::printf("Active backend: %s\n", active ? active : "(null)");
    check(active != nullptr && std::strlen(active) > 0, "activeBackendName() must be non-empty");

    // Exhaustively test parseX86CpuCaps across all partial-ISA / OSXSAVE / XCR0 / LZCNT edge cases
    {
        constexpr uint32_t kSse3 = 1u << 0;
        constexpr uint32_t kSsse3 = 1u << 9;
        constexpr uint32_t kSse41 = 1u << 19;
        constexpr uint32_t kSse42 = 1u << 20;
        constexpr uint32_t kPopcnt = 1u << 23;
        constexpr uint32_t kOsxsave = 1u << 27;
        constexpr uint32_t kAvx = 1u << 28;
        constexpr uint32_t kAllSse42 = kSse3 | kSsse3 | kSse41 | kSse42 | kPopcnt;
        constexpr uint32_t kFullLeaf1 = kAllSse42 | kOsxsave | kAvx;
        constexpr uint32_t kAvx2Bit = 1u << 5;
        constexpr uint32_t kLzcntBit = 1u << 5;

        // 1. maxLeaf == 0 -> neither SSE4.2 nor AVX2
        auto c = abpfor::detail::parseX86CpuCaps(0u, kFullLeaf1, 0x6u, kAvx2Bit, 0x80000001u, kLzcntBit);
        check(!c.sse42 && !c.avx2 && !c.neon, "parseX86CpuCaps maxLeaf==0");

        // 2. Missing any single required SSE4.2/POPCNT bit -> sse42==false, avx2==false
        for (uint32_t bit : {kSse3, kSsse3, kSse41, kSse42, kPopcnt})
        {
            c = abpfor::detail::parseX86CpuCaps(7u, kFullLeaf1 & ~bit, 0x6u, kAvx2Bit, 0x80000001u, kLzcntBit);
            check(!c.sse42 && !c.avx2, "parseX86CpuCaps missing SSE4.2/POPCNT bit disables SSE4.2 & AVX2");
        }

        // 3. Full SSE4.2 + POPCNT, missing OSXSAVE -> sse42 only
        c = abpfor::detail::parseX86CpuCaps(7u, kAllSse42 | kAvx, 0x6u, kAvx2Bit, 0x80000001u, kLzcntBit);
        check(c.sse42 && !c.avx2, "parseX86CpuCaps missing OSXSAVE falls back to sse42");

        // 4. Missing AVX bit -> sse42 only
        c = abpfor::detail::parseX86CpuCaps(7u, kAllSse42 | kOsxsave, 0x6u, kAvx2Bit, 0x80000001u, kLzcntBit);
        check(c.sse42 && !c.avx2, "parseX86CpuCaps missing AVX falls back to sse42");

        // 5. OSXSAVE+AVX set, but OS did NOT enable YMM in XCR0 (XCR0 == 0x2 or 0x4) -> sse42 only
        c = abpfor::detail::parseX86CpuCaps(7u, kFullLeaf1, 0x2u, kAvx2Bit, 0x80000001u, kLzcntBit);
        check(c.sse42 && !c.avx2, "parseX86CpuCaps XCR0 without YMM falls back to sse42");
        c = abpfor::detail::parseX86CpuCaps(7u, kFullLeaf1, 0x4u, kAvx2Bit, 0x80000001u, kLzcntBit);
        check(c.sse42 && !c.avx2, "parseX86CpuCaps XCR0 without XMM falls back to sse42");

        // 6. maxLeaf < 7 -> sse42 only
        c = abpfor::detail::parseX86CpuCaps(6u, kFullLeaf1, 0x6u, kAvx2Bit, 0x80000001u, kLzcntBit);
        check(c.sse42 && !c.avx2, "parseX86CpuCaps maxLeaf<7 falls back to sse42");

        // 7. Leaf 7 lacks AVX2 bit -> sse42 only
        c = abpfor::detail::parseX86CpuCaps(7u, kFullLeaf1, 0x6u, 0u, 0x80000001u, kLzcntBit);
        check(c.sse42 && !c.avx2, "parseX86CpuCaps leaf7 without AVX2 falls back to sse42");

        // 8. extMaxLeaf < 0x80000001 or lacks ABM/LZCNT bit -> sse42 only (AVX2 TUs emit lzcnt!)
        c = abpfor::detail::parseX86CpuCaps(7u, kFullLeaf1, 0x6u, kAvx2Bit, 0x80000000u, kLzcntBit);
        check(c.sse42 && !c.avx2, "parseX86CpuCaps extMaxLeaf<0x80000001 falls back to sse42");
        c = abpfor::detail::parseX86CpuCaps(7u, kFullLeaf1, 0x6u, kAvx2Bit, 0x80000001u, 0u);
        check(c.sse42 && !c.avx2, "parseX86CpuCaps missing ABM/LZCNT falls back to sse42");

        // 9. All bits present -> both sse42 and avx2 enabled
        c = abpfor::detail::parseX86CpuCaps(7u, kFullLeaf1, 0xE6u, kAvx2Bit, 0x80000008u, kLzcntBit);
        check(c.sse42 && c.avx2 && !c.neon, "parseX86CpuCaps full AVX2+LZCNT enables avx2");
    }

#if ABPFOR_ENABLE_X86_64_ISA
    check(abpfor::detail::compiledBackendCount() == 3, "x86-64 must compile all 3 backends (scalar, sse42, avx2)");
    check(abpfor::detail::compiledBackendAt(3) == nullptr, "compiledBackendAt out-of-range returns nullptr");
    check(!abpfor::detail::isBackendSupportedOnCpu(nullptr), "isBackendSupportedOnCpu(nullptr) == false");
    check(!abpfor::detail::isBackendSupportedOnCpu("unknown"), "isBackendSupportedOnCpu(unknown) == false");
    check(abpfor::detail::isBackendSupportedOnCpu("neon") == abpfor::detail::cpuSupportsNeon(), "neon cap consistency");
    {
        // Exhaustively verify pure backend selection policy across all simulated CpuCaps combinations
        const abpfor::detail::CpuCaps capsAvx2{true, true, false};
        const abpfor::detail::CpuCaps capsSse42{true, false, false};
        const abpfor::detail::CpuCaps capsNone{false, false, false};
        check(std::strcmp(abpfor::detail::selectBackendForCaps(capsAvx2).name, "avx2") == 0, "selectBackendForCaps(avx2)");
        check(std::strcmp(abpfor::detail::selectBackendForCaps(capsSse42).name, "sse42") == 0, "selectBackendForCaps(sse42)");
        check(std::strcmp(abpfor::detail::selectBackendForCaps(capsNone).name, "scalar") == 0, "selectBackendForCaps(scalar)");
    }
    if (abpfor::detail::cpuSupportsAvx2())
        check(std::strcmp(active, "avx2") == 0, "AVX2 CPU must select avx2 backend");
    else if (abpfor::detail::cpuSupportsSse42())
        check(std::strcmp(active, "sse42") == 0, "SSE4.2-only CPU must select sse42 backend");
    else
        check(std::strcmp(active, "scalar") == 0, "Pre-SSE4.2 CPU must select scalar backend");
#elif ABPFOR_ENABLE_ARM64_ISA
    check(abpfor::detail::compiledBackendCount() == 2, "AArch64 must compile 2 backends (scalar, neon)");
    check(abpfor::detail::compiledBackendAt(2) == nullptr, "compiledBackendAt out-of-range returns nullptr");
    {
        const abpfor::detail::CpuCaps capsNeon{false, false, true};
        const abpfor::detail::CpuCaps capsNone{false, false, false};
        check(std::strcmp(abpfor::detail::selectBackendForCaps(capsNeon).name, "neon") == 0, "selectBackendForCaps(neon)");
        check(std::strcmp(abpfor::detail::selectBackendForCaps(capsNone).name, "scalar") == 0, "selectBackendForCaps(scalar)");
    }
    check(std::strcmp(active, "neon") == 0, "AArch64 must select neon backend");
#else
    check(abpfor::detail::compiledBackendCount() == 1, "Non-x86/ARM64 must compile scalar backend");
    check(std::strcmp(active, "scalar") == 0, "Non-x86/ARM64 must select scalar backend");
#endif

    std::vector<const abpfor::detail::BackendVTable*> supported;
    for (size_t i = 0; i < abpfor::detail::compiledBackendCount(); ++i)
    {
        const auto* vt = abpfor::detail::compiledBackendAt(i);
        check(vt != nullptr && vt->name != nullptr, "compiled backend entry non-null");
        if (vt && abpfor::detail::isBackendSupportedOnCpu(vt->name))
        {
            std::printf("  Testing supported backend: %s\n", vt->name);
            supported.push_back(vt);
        }
    }
    check(!supported.empty(), "at least scalar backend must be supported");

    testCrossIsaFor<uint32_t, 128>(supported);
    testCrossIsaFor<uint64_t, 128>(supported);
    testCrossIsaFor<uint32_t, 256>(supported);
    testCrossIsaFor<uint64_t, 256>(supported);
    testCrossIsaTails<uint32_t>(supported);
    testCrossIsaTails<uint64_t>(supported);
    testScalarVsAvx2Bitops();

    std::printf("test_dispatch: %s (%d failures)\n", g_failures ? "FAILED" : "PASSED", g_failures);
    return g_failures ? 1 : 0;
}
