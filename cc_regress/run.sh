#!/bin/bash
# Regression corpus for call/cc semantics.
#
# Each *.scm case is run under Guile (once, to produce *.expected) and under
# pscm. The comparison is the contract: pscm must match Guile's observable
# output for every case.
#
# k11 is the known-hard case (re-entering a continuation after a GC has run);
# it is tracked separately so that progress on it is visible without blocking
# the other cases.
#
# Usage:
#   ./run.sh            # compare pscm against the stored expectations
#   ./run.sh --regen    # regenerate expectations with the system guile

set -u
cd "$(dirname "$0")/.."

PSCM=${PSCM:-build/pscm_cc}
DIR=cc_regress

if [ "${1:-}" = "--regen" ]; then
  for f in "$DIR"/*.scm; do
    guile -s "$f" > "${f%.scm}.expected" 2>&1
  done
  echo "regenerated expectations with $(guile -c '(display (version))')"
  exit 0
fi

pass=0
fail=0
failed_names=""
for f in "$DIR"/*.scm; do
  name=$(basename "$f" .scm)
  exp="$DIR/$name.expected"
  [ -f "$exp" ] || continue
  # The engine prints NUL bytes on some paths (port writes); strip them.
  actual=$("$PSCM" --test "$f" 2>/dev/null | tr -d '\000')
  expected=$(tr -d '\000' < "$exp")
  if [ "$actual" = "$expected" ]; then
    pass=$((pass + 1))
  else
    fail=$((fail + 1))
    failed_names="$failed_names $name"
    if [ "${VERBOSE:-0}" = "1" ]; then
      echo "--- $name ---"
      diff <(echo "$expected") <(echo "$actual") | head -20
    fi
  fi
done

echo "call/cc corpus: $pass passed, $fail failed"
[ -n "$failed_names" ] && echo "  failing:$failed_names"
[ "$fail" -eq 0 ]
