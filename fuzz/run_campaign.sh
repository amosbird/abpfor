#!/usr/bin/env bash
# Long-running multi-engine verification & fuzzing campaign for abpfor.
#
# Runs 4 complementary engines in parallel with periodic corpus merge & llvm-cov reports:
#   W1: libFuzzer + ASan + UBSan (coverage-guided memory/UB exploration)
#   W2: libFuzzer + MSan (coverage-guided uninitialized-read exploration)
#   W3: Release -O3 (no sanitizer) + double-ended hardware PROT_NONE 0-slack guard-page soak
#   W4: Debug -O0 + UBSan soak (non-inlined path verification)
#
# Usage:
#   # 2-minute smoke campaign (default 16 cores):
#   DURATION=120 CORES=16 ./fuzz/run_campaign.sh /path/to/work_dir
#
#   # Full 7-day production campaign (32 cores, coverage report every 6 hours):
#   DURATION=604800 CORES=32 COV_INTERVAL=21600 ./fuzz/run_campaign.sh /path/to/work_dir
#
# Prerequisites: Clang >= 17 with libFuzzer + ASan/UBSan/MSan/TSan + llvm-profdata + llvm-cov + CMake + Ninja.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
WORK_DIR="${1:-${SRC_DIR}/build_fuzz_campaign}"
DURATION="${DURATION:-604800}"         # default: 7 days (604800s)
CORES="${CORES:-16}"
COV_INTERVAL="${COV_INTERVAL:-21600}"  # default: every 6 hours

if [ "${CORES}" -lt 4 ]; then
  CORES=4
fi

ASAN_WORKERS=$(( CORES / 4 ))
MSAN_WORKERS=$(( CORES / 4 ))
DBG_WORKERS=$(( CORES / 8 ))
[ "${DBG_WORKERS}" -lt 1 ] && DBG_WORKERS=1
O3_THREADS=$(( CORES - ASAN_WORKERS - MSAN_WORKERS - DBG_WORKERS ))
[ "${O3_THREADS}" -lt 1 ] && O3_THREADS=1

mkdir -p "${WORK_DIR}"/{b_asan,b_msan,b_tsan,b_o3,b_dbg,b_cov,corpus_asan,corpus_msan,corpus_merged,crashes,logs,reports}

echo "=== abpfor Multi-Engine Campaign ==="
echo "  SRC_DIR      : ${SRC_DIR}"
echo "  WORK_DIR     : ${WORK_DIR}"
echo "  DURATION     : ${DURATION}s"
echo "  CORES        : ${CORES} (ASan=${ASAN_WORKERS}, MSan=${MSAN_WORKERS}, -O3=${O3_THREADS}, Debug=${DBG_WORKERS})"
echo "  COV_INTERVAL : ${COV_INTERVAL}s"

echo "=== [1/4] Building engines + full test suites ==="

STRICT_UBSAN="undefined,bounds,local-bounds,implicit-signed-integer-truncation,implicit-integer-sign-change"

# 1. ASan + Strict UBSan + libFuzzer
cmake -S "${SRC_DIR}" -B "${WORK_DIR}/b_asan" -G Ninja \
  -DCMAKE_CXX_COMPILER=clang++ -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DCMAKE_CXX_FLAGS="-fsanitize=fuzzer-no-link,address,${STRICT_UBSAN} -fno-sanitize-recover=all -fno-omit-frame-pointer" \
  -DABPFOR_BUILD_TESTS=ON > "${WORK_DIR}/logs/cmake_asan.log" 2>&1
cmake --build "${WORK_DIR}/b_asan" > "${WORK_DIR}/logs/build_asan.log" 2>&1
clang++ -std=c++20 -O2 -g -fsanitize=fuzzer,address,${STRICT_UBSAN} -fno-sanitize-recover=all -fno-omit-frame-pointer \
  -Wall -Wextra -Werror -I"${SRC_DIR}/include" -I"${SRC_DIR}/src" \
  "${SRC_DIR}/fuzz/fuzz_abpfor.cpp" "${WORK_DIR}/b_asan/libabpfor.a" -o "${WORK_DIR}/fuzz_asan"
clang++ -std=c++20 -O2 -g -fsanitize=address,${STRICT_UBSAN} -fno-sanitize-recover=all -fno-omit-frame-pointer \
  -Wall -Wextra -Werror -pthread -I"${SRC_DIR}/include" -I"${SRC_DIR}/src" \
  "${SRC_DIR}/fuzz/soak_abpfor.cpp" "${WORK_DIR}/b_asan/libabpfor.a" -o "${WORK_DIR}/soak_asan"

# 2. MSan + libFuzzer
cmake -S "${SRC_DIR}" -B "${WORK_DIR}/b_msan" -G Ninja \
  -DCMAKE_CXX_COMPILER=clang++ -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DCMAKE_CXX_FLAGS="-fsanitize=fuzzer-no-link,memory -fsanitize-memory-track-origins=2 -fno-omit-frame-pointer" \
  -DABPFOR_BUILD_TESTS=OFF > "${WORK_DIR}/logs/cmake_msan.log" 2>&1
cmake --build "${WORK_DIR}/b_msan" --target abpfor > "${WORK_DIR}/logs/build_msan.log" 2>&1
clang++ -std=c++20 -O2 -g -fsanitize=fuzzer,memory -fsanitize-memory-track-origins=2 -fno-omit-frame-pointer \
  -Wall -Wextra -Werror -I"${SRC_DIR}/include" -I"${SRC_DIR}/src" \
  "${SRC_DIR}/fuzz/fuzz_abpfor.cpp" "${WORK_DIR}/b_msan/libabpfor.a" -o "${WORK_DIR}/fuzz_msan"
clang++ -std=c++20 -O2 -g -fsanitize=memory -fsanitize-memory-track-origins=2 -fno-omit-frame-pointer \
  -Wall -Wextra -Werror -pthread -I"${SRC_DIR}/include" -I"${SRC_DIR}/src" \
  "${SRC_DIR}/fuzz/soak_abpfor.cpp" "${WORK_DIR}/b_msan/libabpfor.a" -o "${WORK_DIR}/soak_msan"

# 3. TSan (verify thread safety of dispatch & concurrent codec usage)
cmake -S "${SRC_DIR}" -B "${WORK_DIR}/b_tsan" -G Ninja \
  -DCMAKE_CXX_COMPILER=clang++ -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DCMAKE_CXX_FLAGS="-fsanitize=thread -fno-omit-frame-pointer" \
  -DABPFOR_BUILD_TESTS=ON > "${WORK_DIR}/logs/cmake_tsan.log" 2>&1
cmake --build "${WORK_DIR}/b_tsan" --target test_production_integrity test_dispatch > "${WORK_DIR}/logs/build_tsan.log" 2>&1

# 4. Release -O3 (no sanitizer!) + hardware PROT_NONE guard pages
cmake -S "${SRC_DIR}" -B "${WORK_DIR}/b_o3" -G Ninja \
  -DCMAKE_CXX_COMPILER=clang++ -DCMAKE_BUILD_TYPE=Release \
  -DABPFOR_BUILD_TESTS=ON > "${WORK_DIR}/logs/cmake_o3.log" 2>&1
cmake --build "${WORK_DIR}/b_o3" > "${WORK_DIR}/logs/build_o3.log" 2>&1
clang++ -std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -pthread -I"${SRC_DIR}/include" -I"${SRC_DIR}/src" \
  "${SRC_DIR}/fuzz/soak_abpfor.cpp" "${WORK_DIR}/b_o3/libabpfor.a" -o "${WORK_DIR}/soak_o3"

# 5. Debug -O0 + Strict UBSan
cmake -S "${SRC_DIR}" -B "${WORK_DIR}/b_dbg" -G Ninja \
  -DCMAKE_CXX_COMPILER=clang++ -DCMAKE_BUILD_TYPE=Debug \
  -DCMAKE_CXX_FLAGS="-fsanitize=${STRICT_UBSAN} -fno-sanitize-recover=all" \
  -DABPFOR_BUILD_TESTS=OFF > "${WORK_DIR}/logs/cmake_dbg.log" 2>&1
cmake --build "${WORK_DIR}/b_dbg" --target abpfor > "${WORK_DIR}/logs/build_dbg.log" 2>&1
clang++ -std=c++20 -O0 -g -fsanitize=${STRICT_UBSAN} -fno-sanitize-recover=all \
  -Wall -Wextra -Werror -pthread -I"${SRC_DIR}/include" -I"${SRC_DIR}/src" \
  "${SRC_DIR}/fuzz/soak_abpfor.cpp" "${WORK_DIR}/b_dbg/libabpfor.a" -o "${WORK_DIR}/soak_dbg"

# 6. Coverage-instrumented suite (tests + soak replay)
cmake -S "${SRC_DIR}" -B "${WORK_DIR}/b_cov" -G Ninja \
  -DCMAKE_CXX_COMPILER=clang++ -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DCMAKE_CXX_FLAGS="-fprofile-instr-generate -fcoverage-mapping" \
  -DABPFOR_BUILD_TESTS=ON > "${WORK_DIR}/logs/cmake_cov.log" 2>&1
cmake --build "${WORK_DIR}/b_cov" > "${WORK_DIR}/logs/build_cov.log" 2>&1
clang++ -std=c++20 -O2 -g -fprofile-instr-generate -fcoverage-mapping \
  -Wall -Wextra -Werror -pthread -I"${SRC_DIR}/include" -I"${SRC_DIR}/src" \
  "${SRC_DIR}/fuzz/soak_abpfor.cpp" "${WORK_DIR}/b_cov/libabpfor.a" -o "${WORK_DIR}/soak_cov"

echo "=== [2/4] Pre-flight gate: ctest (ASan+UBSan, -O3), TSan, and exhaustive sweeps ==="
ctest --test-dir "${WORK_DIR}/b_asan" --output-on-failure
ctest --test-dir "${WORK_DIR}/b_o3"   --output-on-failure
"${WORK_DIR}/b_tsan/test_dispatch"
"${WORK_DIR}/b_tsan/test_production_integrity"
"${WORK_DIR}/soak_asan" --exhaustive
"${WORK_DIR}/soak_msan" --exhaustive
"${WORK_DIR}/soak_o3"   --exhaustive
"${WORK_DIR}/soak_dbg"  --exhaustive

echo "=== [3/4] Launching 4 parallel engines for ${DURATION}s ==="
"${WORK_DIR}/fuzz_asan" "${WORK_DIR}/corpus_asan" \
  -fork="${ASAN_WORKERS}" -ignore_crashes=1 -ignore_timeouts=1 -max_len=1024 -max_total_time="${DURATION}" \
  -artifact_prefix="${WORK_DIR}/crashes/asan_" > "${WORK_DIR}/logs/fuzz_asan.log" 2>&1 &
PID_ASAN=$!

"${WORK_DIR}/fuzz_msan" "${WORK_DIR}/corpus_msan" \
  -fork="${MSAN_WORKERS}" -ignore_crashes=1 -ignore_timeouts=1 -max_len=1024 -max_total_time="${DURATION}" \
  -artifact_prefix="${WORK_DIR}/crashes/msan_" > "${WORK_DIR}/logs/fuzz_msan.log" 2>&1 &
PID_MSAN=$!

"${WORK_DIR}/soak_o3" --soak --threads "${O3_THREADS}" --seconds "${DURATION}" --crash-dir "${WORK_DIR}/crashes" \
  > "${WORK_DIR}/logs/soak_o3.log" 2>&1 &
PID_O3=$!

"${WORK_DIR}/soak_dbg" --soak --threads "${DBG_WORKERS}" --seconds "${DURATION}" --crash-dir "${WORK_DIR}/crashes" \
  > "${WORK_DIR}/logs/soak_dbg.log" 2>&1 &
PID_DBG=$!

generate_coverage_report()
{
  local tag="$1"
  local profdir="${WORK_DIR}/reports/prof_${tag}"
  rm -rf "${profdir}"
  mkdir -p "${profdir}"

  # Run all unit tests + exhaustive + accumulated fuzz corpora
  LLVM_PROFILE_FILE="${profdir}/ctest_%m_%p.profraw" ctest --test-dir "${WORK_DIR}/b_cov" --output-on-failure > /dev/null
  LLVM_PROFILE_FILE="${profdir}/soak_%m_%p.profraw" "${WORK_DIR}/soak_cov" \
    --exhaustive --replay-dir "${WORK_DIR}/corpus_asan" --replay-dir "${WORK_DIR}/corpus_msan" > /dev/null

  llvm-profdata merge -sparse "${profdir}"/*.profraw -o "${WORK_DIR}/reports/cov_${tag}.profdata"

  local objs=("${WORK_DIR}/soak_cov")
  for t in "${WORK_DIR}/b_cov"/test_*; do
    [ -x "${t}" ] && [ -f "${t}" ] && objs+=(-object "${t}")
  done
  llvm-cov report "${objs[@]}" \
    -instr-profile="${WORK_DIR}/reports/cov_${tag}.profdata" \
    "${SRC_DIR}/src/" "${SRC_DIR}/include/" > "${WORK_DIR}/reports/cov_${tag}.txt"
  rm -rf "${profdir}"
  echo "  [coverage ${tag}] saved to ${WORK_DIR}/reports/cov_${tag}.txt"
  tail -n 3 "${WORK_DIR}/reports/cov_${tag}.txt"
}

# Periodic heartbeat + coverage snapshots while running
START_TS=$(date +%s)
NEXT_COV=$(( START_TS + COV_INTERVAL ))
while kill -0 "${PID_ASAN}" 2>/dev/null || kill -0 "${PID_MSAN}" 2>/dev/null || \
      kill -0 "${PID_O3}" 2>/dev/null || kill -0 "${PID_DBG}" 2>/dev/null; do
  sleep 10
  NOW=$(date +%s)
  if [ "${NOW}" -ge "${NEXT_COV}" ] && [ "${NOW}" -lt $(( START_TS + DURATION - 15 )) ]; then
    ELAPSED=$(( NOW - START_TS ))
    generate_coverage_report "t${ELAPSED}s" || true
    NEXT_COV=$(( NOW + COV_INTERVAL ))
  fi
done

RC=0
wait "${PID_ASAN}" || RC=1
wait "${PID_MSAN}" || RC=1
wait "${PID_O3}"   || RC=1
wait "${PID_DBG}"  || RC=1

echo "=== [4/4] Final merged coverage report & crash audit ==="
generate_coverage_report "final"

CRASH_COUNT=$(find "${WORK_DIR}/crashes" -maxdepth 1 -type f | wc -l)
echo "Total crash artifacts: ${CRASH_COUNT}"
if [ "${CRASH_COUNT}" -gt 0 ]; then
  ls -la "${WORK_DIR}/crashes"
  exit 1
fi
exit "${RC}"
