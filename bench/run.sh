#!/usr/bin/env bash
#
# Run every benchmark in bench/ against Guile, on both pscm paths.
#
# pscm has two interpreters: the bytecode VM (default) and the AST interpreter
# (PSCM_NO_BYTECODE=1). They are timed separately because they respond differently to changes --
# the work that made the AST interpreter 26% faster between rounds 8 and 10 left the VM where it
# was, and the VM is currently the slower of the two.
#
# Everything goes through tools/bench.sh, which verifies that both implementations print the
# same answer before it reports a number, and reports a median rather than a single run.
#
# Usage:
#   bench/run.sh                 # all benchmarks, both paths, 5 runs each
#   bench/run.sh fib loop        # named benchmarks only
#   RUNS=9 bench/run.sh          # more runs per measurement
#
# Requires: a built build/pscm_cc, Guile on PATH (or GUILE_BIN), tools/bench.sh.

set -uo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd "$here/.." && pwd)"
runs="${RUNS:-5}"

cd "$root"

if [ ! -x "${PSCM_BIN:-build/pscm_cc}" ]; then
  echo "no pscm binary at ${PSCM_BIN:-build/pscm_cc}; build it first:" >&2
  echo "  cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j8" >&2
  exit 1
fi

if [ "$#" -gt 0 ]; then
  names=("$@")
else
  names=()
  for f in bench/*.scm; do names+=("$(basename "$f" .scm)"); done
fi

printf '%-10s %-8s %s\n' benchmark path result
for name in "${names[@]}"; do
  file="bench/$name.scm"
  if [ ! -f "$file" ]; then
    echo "no such benchmark: $file" >&2
    continue
  fi

  # VM path: the default build.
  vm=$(tools/bench.sh "$file" --runs "$runs" 2>/dev/null | grep -E "^$name\.scm|^bench" | tail -1)
  printf '%-10s %-8s %s\n' "$name" VM "${vm:-FAILED (see tools/bench.sh $file)}"

  # AST interpreter path: PSCM_NO_BYTECODE=1, which bench.sh honours because it is exported.
  interp=$(PSCM_NO_BYTECODE=1 tools/bench.sh "$file" --runs "$runs" 2>/dev/null | grep -E "^$name\.scm|^bench" | tail -1)
  printf '%-10s %-8s %s\n' "$name" INTERP "${interp:-FAILED (see tools/bench.sh $file)}"
done

echo
echo "Each line is <benchmark> <path> pscm <seconds>  guile <seconds>  <ratio>."
echo "The ratio is pscm/guile: below 1.00x means pscm took less time (faster)."
