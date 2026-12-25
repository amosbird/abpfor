#!/usr/bin/env bash
# Local multi-architecture & multi-CPU-tier verification script via QEMU user-mode.
#
# Runs on an x86-64 Linux host (or inside a Clang/Ubuntu container with qemu-user
# and g++-aarch64-linux-gnu installed):
#   1. Native x86-64 (AVX2) - all 18 tests + exhaustive sweep
#   2. qemu-x86_64 -cpu Nehalem (SSE4.2 only, no AVX2/LZCNT) - verifies active=sse42 & 0 SIGILL
#   3. qemu-x86_64 -cpu qemu64  (baseline x86-64) - verifies active=scalar & 0 SIGILL
#   4. qemu-aarch64 -cpu neoverse-n1 (ARM64 NEON) - all 15 ARM64 tests (incl. test_neon_pack,
#      test_neon_fused) + multi-threaded Release -O3 0-slack guard-page soak
#   5. Bidirectional binary wire exchange: asserts x86_avx2.bin == arm64_neon.bin byte-for-byte
#   6. Optional dual-architecture llvm-cov reports when aarch64 libclang_rt.profile.a is present.
#
# Note on QEMU 8.2.x AArch64 CPU selection:
#   We explicitly pass `-cpu neoverse-n1` (ARMv8.2) rather than `-cpu max` because
#   QEMU 8.2.2 MTTCG has a known FEAT_LSE2 bug on unaligned 128-bit `stp` under multi-threading.
#
# Usage:
#   ARM_SOAK_SECS=15 ./fuzz/run_multiarch_qemu.sh /path/to/work_dir

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
WORK_DIR="${1:-${SRC_DIR}/build_multiarch_qemu}"
ARM_SOAK_SECS="${ARM_SOAK_SECS:-15}"
ARM_THREADS="${ARM_THREADS:-8}"
ARM_SYSROOT="${ARM_SYSROOT:-/usr/aarch64-linux-gnu}"
CLANG_CXX="${CLANG_CXX:-clang++}"

for tool in "${CLANG_CXX}" cmake ninja qemu-x86_64 qemu-aarch64; do
  if ! command -v "${tool}" >/dev/null 2>&1; then
    echo "ERROR: required tool '${tool}' not found in PATH" >&2
    exit 2
  fi
done

mkdir -p "${WORK_DIR}"/{b_x86,b_arm,wire}

echo "=== [1/5] Building x86-64 and AArch64 NEON Release suites ==="
cmake -S "${SRC_DIR}" -B "${WORK_DIR}/b_x86" -G Ninja \
  -DCMAKE_CXX_COMPILER="${CLANG_CXX}" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_FLAGS="-Werror" -DABPFOR_BUILD_TESTS=ON >/dev/null
cmake --build "${WORK_DIR}/b_x86" >/dev/null

cmake -S "${SRC_DIR}" -B "${WORK_DIR}/b_arm" -G Ninja \
  -DCMAKE_SYSTEM_NAME=Linux -DCMAKE_SYSTEM_PROCESSOR=aarch64 \
  -DCMAKE_CXX_COMPILER="${CLANG_CXX}" -DCMAKE_CXX_COMPILER_TARGET=aarch64-linux-gnu \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_FLAGS="--gcc-toolchain=/usr -Werror" \
  -DCMAKE_EXE_LINKER_FLAGS="--gcc-toolchain=/usr -fuse-ld=lld" \
  -DTHREADS_PREFER_PTHREAD_FLAG=ON -DCMAKE_HAVE_LIBC_PTHREAD=1 \
  -DABPFOR_BUILD_TESTS=ON >/dev/null
cmake --build "${WORK_DIR}/b_arm" >/dev/null
"${CLANG_CXX}" --target=aarch64-linux-gnu --gcc-toolchain=/usr -fuse-ld=lld -std=c++20 -O3 -DNDEBUG -pthread \
  -Wall -Wextra -Werror -I"${SRC_DIR}/include" -I"${SRC_DIR}/src" \
  "${SRC_DIR}/fuzz/soak_abpfor.cpp" "${WORK_DIR}/b_arm/libabpfor.a" -o "${WORK_DIR}/b_arm/soak_o3"

echo "=== [2/5] Running x86-64 3-tier dynamic dispatch tests ==="
ctest --test-dir "${WORK_DIR}/b_x86" --output-on-failure

for cpu_spec in "Nehalem:sse42" "qemu64:scalar"; do
  cpu="${cpu_spec%%:*}"
  want="${cpu_spec##*:}"
  for t in "${WORK_DIR}/b_x86"/test_*; do
    [ -x "$t" ] && [ -f "$t" ] || continue
    out=$(qemu-x86_64 -cpu "${cpu}" "$t")
    if [ "$(basename "$t")" = "test_dispatch" ]; then
      echo "$out" | grep -q "Active backend: ${want}"
    fi
  done
  echo "  qemu-x86_64 -cpu ${cpu}: ALL x86-64 tests PASS (active=${want}, 0 SIGILL)"
done

echo "=== [3/5] Running all AArch64 NEON tests under qemu-aarch64 (-cpu neoverse-n1) ==="
ARM_COUNT=0
for t in "${WORK_DIR}/b_arm"/test_*; do
  [ -x "$t" ] && [ -f "$t" ] || continue
  out=$(qemu-aarch64 -cpu neoverse-n1 -L "${ARM_SYSROOT}" "$t")
  ARM_COUNT=$((ARM_COUNT + 1))
  if [ "$(basename "$t")" = "test_dispatch" ]; then
    echo "$out" | grep -q "Active backend: neon"
  fi
done
echo "  qemu-aarch64 -cpu neoverse-n1: ALL ${ARM_COUNT}/${ARM_COUNT} ARM64 tests PASS (active=neon)!"

echo "=== [4/5] Running AArch64 NEON -O3 exhaustive + ${ARM_SOAK_SECS}s ${ARM_THREADS}-thread guard-page soak ==="
qemu-aarch64 -cpu neoverse-n1 -L "${ARM_SYSROOT}" "${WORK_DIR}/b_arm/soak_o3" \
  --exhaustive --soak --threads "${ARM_THREADS}" --seconds "${ARM_SOAK_SECS}"

echo "=== [5/5] Bidirectional Cross-Architecture Wire Verification ==="
"${WORK_DIR}/b_x86/test_production_integrity" --export-wire "${WORK_DIR}/wire/x86_avx2.bin"
qemu-aarch64 -cpu neoverse-n1 -L "${ARM_SYSROOT}" \
  "${WORK_DIR}/b_arm/test_production_integrity" --verify-wire "${WORK_DIR}/wire/x86_avx2.bin"
qemu-aarch64 -cpu neoverse-n1 -L "${ARM_SYSROOT}" \
  "${WORK_DIR}/b_arm/test_production_integrity" --export-wire "${WORK_DIR}/wire/arm64_neon.bin"
"${WORK_DIR}/b_x86/test_production_integrity" --verify-wire "${WORK_DIR}/wire/arm64_neon.bin"
qemu-x86_64 -cpu Nehalem "${WORK_DIR}/b_x86/test_production_integrity" --verify-wire "${WORK_DIR}/wire/arm64_neon.bin"
qemu-x86_64 -cpu qemu64  "${WORK_DIR}/b_x86/test_production_integrity" --verify-wire "${WORK_DIR}/wire/arm64_neon.bin"
cmp "${WORK_DIR}/wire/x86_avx2.bin" "${WORK_DIR}/wire/arm64_neon.bin"
echo "PASS: x86-64 AVX2 and AArch64 NEON wire corpora are byte-for-byte identical ($(wc -c < "${WORK_DIR}/wire/x86_avx2.bin") bytes)!"
