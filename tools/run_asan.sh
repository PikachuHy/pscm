#!/usr/bin/env bash
#
# Run the regression corpus under AddressSanitizer and fail on any report.
#
# The interpreter stores raw pointers in GC-managed structs, copies the C
# stack for continuations, and walks the heap conservatively. Mistakes in that
# machinery (a freed environment still referenced by a continuation, an
# aliased pointer freed then read) are invisible in ordinary runs and show up
# only as the occasional wrong value or crash much later. This runs the lit
# corpus under ASan so such bugs fail the build instead of lingering.
#
# Usage: tools/run_asan.sh [build-dir]
#   build-dir defaults to out/build/pscm-asan, created on demand.

set -uo pipefail
cd "$(dirname "$0")/.."

# The default is repo-relative (that is where out/ lives), but an explicit argument is
# taken as the caller typed it, the same rule bench.sh follows for its FILE.
BUILD_DIR="${1:-out/build/pscm-asan}"
case "${1:-}" in
  ""|/*) : ;;
  *) BUILD_DIR="$(cd "$OLDPWD" 2>/dev/null && pwd)/$1" ;;
esac
JOBS="${JOBS:-8}"

# Which tree this is testing. An ASan-clean result means nothing without it: the
# corpus passes on a tree with an uncommitted edit and on the tree without it, and
# "clean" has been quoted in this work for both.
if [ -n "$(git status --porcelain 2>/dev/null)" ]; then
  echo "NOTE: the working tree is modified; this tests the modified tree." >&2
  git status --porcelain 2>/dev/null | sed 's/^/      /' >&2
fi

if [ ! -f "$BUILD_DIR/build.ninja" ]; then
  echo "== configuring ASan build in $BUILD_DIR =="
  cmake -B "$BUILD_DIR" -G Ninja \
    -DCMAKE_BUILD_TYPE=Debug \
    -DCMAKE_CXX_FLAGS="-fsanitize=address -fno-omit-frame-pointer" \
    -DCMAKE_EXE_LINKER_FLAGS="-fsanitize=address" \
    >/dev/null || exit 1
fi

echo "== building pscm_cc with ASan =="
cmake --build "$BUILD_DIR" --target pscm_cc -j "$JOBS" >/dev/null || exit 1
PSCM="$BUILD_DIR/pscm_cc"
[ -x "$PSCM" ] || { echo "FAILED: $PSCM not built"; exit 1; }

# Leaks are reported by the collector's own accounting and would drown the
# output; the question here is invalid accesses, not retained memory.
export ASAN_OPTIONS=detect_leaks=0

fail=0
checked=0
for dir in base cont core gc macro sicp; do
  for src in "test/$dir"/*.scm; do
    [ -f "$src" ] || continue
    checked=$((checked + 1))
    # Run from the case's own directory: several of them load fixtures by
    # relative path.
    out=$(cd "$(dirname "$src")" && "$PSCM" --test "$(basename "$src")" 2>&1)
    if printf '%s' "$out" | grep -q "ERROR: AddressSanitizer"; then
      echo "FAILED: $src"
      printf '%s\n' "$out" | grep -A6 "ERROR: AddressSanitizer" | head -8
      fail=$((fail + 1))
    fi
  done
done

if [ "$fail" -eq 0 ]; then
  echo "  ok: $checked cases clean under AddressSanitizer"
else
  echo "FAILED: $fail of $checked cases reported AddressSanitizer errors"
fi
exit $(( fail > 0 ))
