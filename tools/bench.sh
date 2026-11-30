#!/usr/bin/env bash
#
# Time a pscm binary against Guile on a workload, reliably.
#
# Three traps made earlier measurements worthless:
#
#   * Binaries built in a brand-new build directory are killed by the OS on this
#     host (exit 137, no output). The run must come from a directory that is
#     known to work.
#   * Timings on this host are bimodal: the same binary that takes 0.15s in nine
#     runs will occasionally take 0.04s or 0.00s. A single run proves nothing.
#   * A script with the wrong number of arguments exits immediately with an
#     error, which a timing loop records as a very fast run.
#
# So: verify the output first, refuse to report a time if it is wrong, and
# report the median of N runs rather than any single one.
#
# Usage: tools/bench.sh FILE [--runs N] [--expected OUTPUT]
#
#   FILE             Scheme file to run
#   --runs N         number of runs on each implementation (default 9)
#   --expected TEXT  required stdout of the last line; inferred from a first
#                    pscm run when omitted
#
# Both implementations must print the expected value, otherwise the script
# exits 1 and reports nothing.

set -uo pipefail
# Remember where the caller was: the script changes to the repo root to find the
# binary, and a relative FILE would then be looked up in the wrong place -- every
# run failed with "failed to parse file: base2.scm".
CALLER_DIR="$PWD"
cd "$(dirname "$0")/.."

FILE="${1:?usage: bench.sh FILE [--runs N] [--expected OUTPUT]}"
shift || true
RUNS=9
EXPECTED=""

while [ $# -gt 0 ]; do
  case "$1" in
    --runs) RUNS="$2"; shift 2 ;;
    --expected) EXPECTED="$2"; shift 2 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done

PSCM="${PSCM_BIN:-build/pscm_cc}"
GUILE="${GUILE_BIN:-guile}"
[ -x "$PSCM" ] || { echo "FAILED: $PSCM not built (build it, then re-run)" >&2; exit 1; }

# Resolve FILE against the caller's directory, so both a bare name in the current
# directory and a path work.
case "$FILE" in
  /*) : ;;
  *) FILE="$CALLER_DIR/$FILE" ;;
esac
if [ ! -f "$FILE" ]; then
  echo "FAILED: no such file: $FILE" >&2
  exit 1
fi

# --- clean-tree gate --------------------------------------------------------
# Four times in this work a conclusion was drawn from a binary built over a
# modified tree and then stated as a property of the design: round 64 measured a
# change that had been reverted, rounds 105 and 112 read a defect into a
# temporary global, and round 118 reported "compiling this form overflows" from a
# tree where compiling had just been enabled. Each was found later, expensively.
#
# The check is advisory rather than fatal, because measuring a change *is* the
# normal way to evaluate it -- but the measurement has to say which tree it came
# from, or the result gets filed against the wrong thing.
if [ -n "$(git status --porcelain 2>/dev/null)" ]; then
  echo "NOTE: the working tree is modified; this measures the modified build." >&2
  git status --porcelain 2>/dev/null | sed 's/^/      /' >&2
  echo "      Compare against a clean build before concluding anything about the design." >&2
fi

# --- correctness gate -------------------------------------------------------
# Compare against Guile when it can run the file, because that is the reference;
# fall back to the caller-supplied value.
# Compare the *last* line, not the whole output: pscm's --test mode also prints
# the value of each top-level expression, which Guile's script mode does not.
# A benchmark that is a bare call therefore prints its result twice under pscm,
# and comparing full output reports a spurious difference.
pscm_out=$("$PSCM" --test "$FILE" 2>&1 | tr -d '\000' | grep -v '^$' | tail -1)
guile_out=$(timeout 120 "$GUILE" -s "$FILE" 2>&1 | grep -v '^$' | tail -1)

if [ -z "$pscm_out" ]; then
  echo "FAILED: pscm produced no output for $FILE (crash or wrong arity?)" >&2
  exit 1
fi
if [ -n "$EXPECTED" ] && [ "$pscm_out" != "$EXPECTED" ]; then
  echo "FAILED: pscm printed '$pscm_out', expected '$EXPECTED'" >&2
  exit 1
fi
if [ -n "$guile_out" ] && [ "$pscm_out" != "$guile_out" ]; then
  echo "FAILED: pscm '$pscm_out' != guile '$guile_out'" >&2
  exit 1
fi

# --- timing -----------------------------------------------------------------
median() {
  sort -n | awk '{ a[NR] = $1 } END { print a[int((NR + 1) / 2)] }'
}

time_one() {
  local bin="$1" arg="$2"
  /usr/bin/time -p "$bin" $arg "$FILE" 2>&1 >/dev/null | awk '/^user/ { print $2 }'
}

pscm_times=""
guile_times=""
for _ in $(seq 1 "$RUNS"); do
  pscm_times="$pscm_times$(time_one "$PSCM" --test)"$'\n'
  guile_times="$guile_times$(time_one "$GUILE" -s)"$'\n'
done

p=$(printf '%s' "$pscm_times" | grep -v '^$' | median)
g=$(printf '%s' "$guile_times" | grep -v '^$' | median)

# A zero median means every run died before doing work; the correctness gate
# above cannot catch it if the crash happens after printing.
if [ -z "$p" ] || [ "$p" = "0.00" ]; then
  echo "FAILED: pscm ran in '$p' every time -- it is not doing the work" >&2
  exit 1
fi

printf '%-28s pscm %-7s guile %-7s %s\n' "$(basename "$FILE")" "$p" "$g" \
  "$(awk -v p="$p" -v g="$g" 'BEGIN { if (p > 0) printf "%.2fx", g / p; else print "-" }')"
