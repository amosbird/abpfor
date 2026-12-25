// Multi-threaded high-throughput soak driver, deterministic exhaustive sweeper,
// and corpus replay / coverage runner for abpfor.
//
// Modes:
//   --exhaustive                  Run deterministic corner-case sweep and exit
//   --soak --threads N --seconds S [--seed SEED] [--crash-dir DIR]
//                                 Run N threads continuously for S seconds (0 = forever)
//   --replay-file PATH            Replay a single binary fuzz/crash input file
//   --replay-dir DIR              Replay every file in a libFuzzer corpus directory
//                                 (ideal for llvm-cov coverage measurement)

#include "fuzz_common.h"

#include <atomic>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <dirent.h>
#include <pthread.h>
#include <sys/stat.h>

namespace
{

struct ThreadState
{
    unsigned tid = 0;
    uint64_t seed = 0;
    uint64_t seconds = 0;
    const char* crashDir = nullptr;
    const abpfor::fuzz::BackendList* backends = nullptr;
    std::atomic<uint64_t>* totalCases = nullptr;
    std::atomic<bool>* stopFlag = nullptr;
};

// Per-thread last input buffer so a SIGSEGV/SIGBUS/SIGABRT handler can dump
// an exact replayable crash artifact before terminating.
thread_local uint8_t tl_lastInput[160];
thread_local size_t tl_lastInputLen = 0;
thread_local uint64_t tl_seed = 0;
thread_local uint64_t tl_iter = 0;
thread_local const char* tl_crashDir = nullptr;

void crashSignalHandler(int sig)
{
    std::fprintf(stderr,
                 "\n[ABPFOR SOAK CRASH] signal=%d seed=0x%016llx iter=%llu len=%zu\n",
                 sig, static_cast<unsigned long long>(tl_seed),
                 static_cast<unsigned long long>(tl_iter), tl_lastInputLen);
    if (tl_crashDir != nullptr && tl_lastInputLen > 0u)
    {
        char path[512];
        std::snprintf(path, sizeof(path), "%s/crash_sig%d_%016llx_%llu.bin",
                      tl_crashDir, sig, static_cast<unsigned long long>(tl_seed),
                      static_cast<unsigned long long>(tl_iter));
        FILE* f = std::fopen(path, "wb");
        if (f != nullptr)
        {
            std::fwrite(tl_lastInput, 1u, tl_lastInputLen, f);
            std::fclose(f);
            std::fprintf(stderr, "  saved reproducer: %s\n", path);
        }
    }
    std::signal(sig, SIG_DFL);
    std::raise(sig);
}

uint64_t monotonicMillis() noexcept
{
    struct timespec ts{};
    ::clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<uint64_t>(ts.tv_sec) * 1000ull + static_cast<uint64_t>(ts.tv_nsec) / 1000000ull;
}

void* soakWorker(void* arg)
{
    auto* st = static_cast<ThreadState*>(arg);
    auto* scratch = new abpfor::fuzz::Scratch();
    abpfor::fuzz::Rng rng(st->seed);

    tl_seed = st->seed;
    tl_crashDir = st->crashDir;

    const uint64_t startMs = monotonicMillis();
    const uint64_t deadlineMs = (st->seconds > 0u) ? (startMs + st->seconds * 1000ull) : ~uint64_t(0);

    uint64_t localCases = 0;
    while (!st->stopFlag->load(std::memory_order_relaxed))
    {
        // Generate a 32..160 byte structured seed blob (supports surgical element overlays)
        const size_t len = 32u + static_cast<size_t>(rng.nextU64() & 127u);
        for (size_t off = 0; off < len; off += 8u)
        {
            const uint64_t w = rng.nextU64();
            const size_t rem = len - off;
            std::memcpy(tl_lastInput + off, &w, rem < 8u ? rem : 8u);
        }
        tl_lastInputLen = len;
        tl_iter = localCases;

        abpfor::fuzz::runOneStructuredCase(*scratch, *st->backends, tl_lastInput, len);
        ++localCases;

        if ((localCases & 255u) == 0u)
        {
            st->totalCases->fetch_add(256u, std::memory_order_relaxed);
            if (monotonicMillis() >= deadlineMs) break;
        }
    }
    st->totalCases->fetch_add(localCases & 255u, std::memory_order_relaxed);
    delete scratch;
    return nullptr;
}

bool replaySingleFile(abpfor::fuzz::Scratch& sc, const abpfor::fuzz::BackendList& backends, const char* path,
                      int wireMode = 0, FILE* wireFile = nullptr)
{
    FILE* f = std::fopen(path, "rb");
    if (f == nullptr)
    {
        std::fprintf(stderr, "cannot open %s\n", path);
        return false;
    }
    std::fseek(f, 0, SEEK_END);
    const long szLong = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    if (szLong <= 0)
    {
        std::fclose(f);
        return true;
    }
    const size_t sz = static_cast<size_t>(szLong);
    auto* buf = static_cast<uint8_t*>(std::malloc(sz));
    if (buf == nullptr) std::abort();
    const size_t got = std::fread(buf, 1u, sz, f);
    std::fclose(f);

    abpfor::fuzz::runOneStructuredCase(sc, backends, buf, got, wireMode, wireFile);
    std::free(buf);
    return true;
}

bool processCorpusWireExchange(const abpfor::fuzz::BackendList& backends, const char* corpusDir,
                               const char* wirePath, bool isExport)
{
    struct dirent** namelist = nullptr;
    const int nEntries = ::scandir(corpusDir, &namelist, nullptr, ::alphasort);
    if (nEntries < 0)
    {
        std::fprintf(stderr, "scandir failed on %s\n", corpusDir);
        return false;
    }
    FILE* wf = std::fopen(wirePath, isExport ? "wb" : "rb");
    if (wf == nullptr)
    {
        std::fprintf(stderr, "cannot open wire file %s\n", wirePath);
        for (int i = 0; i < nEntries; ++i) std::free(namelist[i]);
        std::free(namelist);
        return false;
    }

    auto* sc = new abpfor::fuzz::Scratch();
    uint64_t count = 0;
    bool ok = true;
    for (int i = 0; i < nEntries; ++i)
    {
        if (ok && namelist[i]->d_name[0] != '.')
        {
            char full[1024];
            std::snprintf(full, sizeof(full), "%s/%s", corpusDir, namelist[i]->d_name);
            struct stat st{};
            if (::stat(full, &st) == 0 && S_ISREG(st.st_mode) && st.st_size > 0)
            {
                if (!replaySingleFile(*sc, backends, full, isExport ? 1 : 2, wf))
                    ok = false;
                else
                    ++count;
            }
        }
        std::free(namelist[i]);
    }
    std::free(namelist);
    std::fclose(wf);
    delete sc;

    if (ok)
    {
        std::printf("corpus-wire %s PASS (%s): %llu files <-> %s\n",
                    isExport ? "EXPORT" : "VERIFY", abpfor::activeBackendName(),
                    static_cast<unsigned long long>(count), wirePath);
        std::fflush(stdout);
    }
    return ok;
}

} // namespace

int main(int argc, char** argv)
{
    bool doExhaustive = false;
    bool doSoak = false;
    unsigned threads = 4u;
    uint64_t seconds = 15u;
    uint64_t baseSeed = 0xAB0F0123456789ABull;
    const char* crashDir = nullptr;
    const char* replayFile = nullptr;
    const char* replayDirs[16];
    unsigned replayDirCount = 0u;
    const char* exportWireDir = nullptr;
    const char* exportWireOut = nullptr;
    const char* verifyWireDir = nullptr;
    const char* verifyWireIn = nullptr;

    for (int i = 1; i < argc; ++i)
    {
        if (std::strcmp(argv[i], "--exhaustive") == 0) doExhaustive = true;
        else if (std::strcmp(argv[i], "--soak") == 0) doSoak = true;
        else if (std::strcmp(argv[i], "--threads") == 0 && i + 1 < argc)
            threads = static_cast<unsigned>(std::strtoul(argv[++i], nullptr, 10));
        else if (std::strcmp(argv[i], "--seconds") == 0 && i + 1 < argc)
            seconds = std::strtoull(argv[++i], nullptr, 10);
        else if (std::strcmp(argv[i], "--seed") == 0 && i + 1 < argc)
            baseSeed = std::strtoull(argv[++i], nullptr, 0);
        else if (std::strcmp(argv[i], "--crash-dir") == 0 && i + 1 < argc)
            crashDir = argv[++i];
        else if (std::strcmp(argv[i], "--replay-file") == 0 && i + 1 < argc)
            replayFile = argv[++i];
        else if (std::strcmp(argv[i], "--replay-dir") == 0 && i + 1 < argc)
        {
            if (replayDirCount < 16u) replayDirs[replayDirCount++] = argv[++i];
            else ++i;
        }
        else if (std::strcmp(argv[i], "--export-corpus-wire") == 0 && i + 2 < argc)
        {
            exportWireDir = argv[++i];
            exportWireOut = argv[++i];
        }
        else if (std::strcmp(argv[i], "--verify-corpus-wire") == 0 && i + 2 < argc)
        {
            verifyWireDir = argv[++i];
            verifyWireIn = argv[++i];
        }
        else
        {
            std::fprintf(stderr,
                         "Usage: %s [--exhaustive] [--soak --threads N --seconds S --seed SEED --crash-dir DIR] "
                         "[--replay-file F] [--replay-dir D] [--export-corpus-wire DIR OUT] [--verify-corpus-wire DIR IN]\n",
                         argv[0]);
            return 2;
        }
    }

    if (threads == 0u) threads = 1u;
    if (threads > 128u) threads = 128u;

    const abpfor::fuzz::BackendList backends = abpfor::fuzz::availableBackends();
    std::printf("abpfor soak: active=%s, cross-ISA backends (%u):", abpfor::activeBackendName(), backends.count);
    for (unsigned i = 0; i < backends.count; ++i) std::printf(" %s", backends.items[i]->name);
    std::printf("\n");
    std::fflush(stdout);

    if (crashDir != nullptr) ::mkdir(crashDir, 0755);
    std::signal(SIGSEGV, crashSignalHandler);
    std::signal(SIGBUS, crashSignalHandler);
    std::signal(SIGABRT, crashSignalHandler);

    if (doExhaustive)
    {
        auto* sc = new abpfor::fuzz::Scratch();
        const uint64_t t0 = monotonicMillis();
        const uint64_t cases = abpfor::fuzz::runExhaustiveSweep(*sc, backends);
        const uint64_t dt = monotonicMillis() - t0;
        std::printf("exhaustive sweep PASS: %llu cases in %.2f s\n",
                    static_cast<unsigned long long>(cases), static_cast<double>(dt) / 1000.0);
        std::fflush(stdout);
        delete sc;
    }

    if (replayFile != nullptr)
    {
        auto* sc = new abpfor::fuzz::Scratch();
        if (!replaySingleFile(*sc, backends, replayFile)) return 1;
        std::printf("replay-file PASS: %s\n", replayFile);
        delete sc;
    }

    for (unsigned rdi = 0u; rdi < replayDirCount; ++rdi)
    {
        const char* replayDir = replayDirs[rdi];
        auto* sc = new abpfor::fuzz::Scratch();
        DIR* dir = ::opendir(replayDir);
        if (dir == nullptr)
        {
            std::fprintf(stderr, "cannot open dir %s\n", replayDir);
            delete sc;
            return 1;
        }
        uint64_t count = 0;
        struct dirent* ent = nullptr;
        while ((ent = ::readdir(dir)) != nullptr)
        {
            if (ent->d_name[0] == '.') continue;
            char full[1024];
            std::snprintf(full, sizeof(full), "%s/%s", replayDir, ent->d_name);
            struct stat st{};
            if (::stat(full, &st) != 0 || !S_ISREG(st.st_mode)) continue;
            if (!replaySingleFile(*sc, backends, full))
            {
                ::closedir(dir);
                delete sc;
                return 1;
            }
            ++count;
        }
        ::closedir(dir);
        std::printf("replay-dir PASS: %llu corpus files from %s\n",
                    static_cast<unsigned long long>(count), replayDir);
        std::fflush(stdout);
        delete sc;
    }

    if (exportWireDir != nullptr && exportWireOut != nullptr)
    {
        if (!processCorpusWireExchange(backends, exportWireDir, exportWireOut, true)) return 1;
    }

    if (verifyWireDir != nullptr && verifyWireIn != nullptr)
    {
        if (!processCorpusWireExchange(backends, verifyWireDir, verifyWireIn, false)) return 1;
    }

    if (doSoak)
    {
        std::atomic<uint64_t> totalCases{0};
        std::atomic<bool> stopFlag{false};
        pthread_t tids[128];
        ThreadState states[128];

        const uint64_t t0 = monotonicMillis();
        for (unsigned i = 0; i < threads; ++i)
        {
            states[i].tid = i;
            states[i].seed = baseSeed ^ (0x9E3779B97F4A7C15ull * static_cast<uint64_t>(i + 1u));
            states[i].seconds = seconds;
            states[i].crashDir = crashDir;
            states[i].backends = &backends;
            states[i].totalCases = &totalCases;
            states[i].stopFlag = &stopFlag;
            if (::pthread_create(&tids[i], nullptr, soakWorker, &states[i]) != 0)
            {
                std::fprintf(stderr, "pthread_create failed\n");
                return 1;
            }
        }

        // Periodic heartbeat while workers run
        if (seconds > 0u)
        {
            const uint64_t interval = seconds >= 60u ? 10u : 5u;
            uint64_t elapsed = 0;
            while (elapsed < seconds)
            {
                const uint64_t step = (seconds - elapsed) < interval ? (seconds - elapsed) : interval;
                ::sleep(static_cast<unsigned>(step));
                elapsed = (monotonicMillis() - t0) / 1000u;
                const uint64_t done = totalCases.load(std::memory_order_relaxed);
                const double secs = static_cast<double>(monotonicMillis() - t0) / 1000.0;
                std::printf("  [soak %5.1fs] cases=%llu (%.0f cases/s)\n",
                            secs, static_cast<unsigned long long>(done),
                            secs > 0.0 ? static_cast<double>(done) / secs : 0.0);
                std::fflush(stdout);
            }
        }

        for (unsigned i = 0; i < threads; ++i) ::pthread_join(tids[i], nullptr);

        const double totalSecs = static_cast<double>(monotonicMillis() - t0) / 1000.0;
        const uint64_t done = totalCases.load(std::memory_order_relaxed);
        std::printf("soak PASS: %llu structured cross-ISA+0-slack cases in %.2f s (%.0f cases/s, %u threads)\n",
                    static_cast<unsigned long long>(done), totalSecs,
                    totalSecs > 0.0 ? static_cast<double>(done) / totalSecs : 0.0, threads);
        std::fflush(stdout);
    }

    return 0;
}
