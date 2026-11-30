#!/usr/bin/env bash
#
# Enforce the C++ subset that the runtime can actually support.
#
# pscm replays continuations by copying raw C stack bytes and longjmp'ing into
# them. That is fundamentally incompatible with three C++ features, so they are
# banned in the files that run during evaluation:
#
#   * C++ exceptions -- Scheme's catch/throw is built on setjmp/longjmp;
#     unwinding a C++ exception across that boundary is undefined behaviour
#     and typically calls std::terminate.
#   * Destructor-bearing locals (std::string, std::vector, smart pointers) --
#     a longjmp into a saved stack image cannot run destructors for frames it
#     overwrites, so their invariants silently break.
#   * virtual / RTTI -- the collector is conservative and scans heap memory
#     word by word; vtable pointers are misidentified as object references.
#
# Violations in hot-path files are hard errors. The same constructs are fine in
# tooling, the parser, and printing, so this script deliberately scopes to the
# evaluation core rather than banning them project-wide.
#
# Usage: tools/check_cpp_subset.sh [--all]
#   --all   also report (but do not fail on) occurrences elsewhere

set -uo pipefail
cd "$(dirname "$0")/.."

SRC_DIR=src/c

# Files that execute inside the evaluation loop, i.e. between a continuation
# capture point and any longjmp that may land on it.
HOT_PATH=(
  eval.cc
  apply.cc
  procedure.cc
  continuation.cc
  let.cc
  define.cc
  macro.cc
  quasiquote.cc
  do.cc
  cond.cc
  case.cc
)

fail=0
report() {
  local file="$1" line="$2" what="$3"
  printf '  %s:%s  %s\n' "$file" "$line" "$what"
}

# Patterns are deliberately narrow: word-boundary matches on the constructs we
# mean, not a general grep for "std::" (std::size_t and friends are harmless).
PATTERNS=(
  'std::string[^>]'
  'std::vector'
  'std::unique_ptr'
  'std::shared_ptr'
  'std::function'
  'std::map'
  'std::unordered'
  '[^_a-zA-Z]throw [^;]'
  '[[:space:]]try[[:space:]]*\{'
  'catch[[:space:]]*\('
  'dynamic_cast'
  'typeid[[:space:]]*\('
  '[[:space:]]virtual[[:space:]]'
)

echo "== C++ subset check: evaluation hot path =="
for f in "${HOT_PATH[@]}"; do
  path="$SRC_DIR/$f"
  [ -f "$path" ] || continue
  for pat in "${PATTERNS[@]}"; do
    # Skip comment-only lines so documentation can still discuss the ban.
    hits=$(grep -nE "$pat" "$path" | grep -vE ':[[:space:]]*//' | grep -vE ':[[:space:]]*\*' || true)
    if [ -n "$hits" ]; then
      while IFS= read -r hit; do
        report "$path" "$(echo "$hit" | cut -d: -f1)" "$(echo "$hit" | cut -d: -f2- | sed 's/^[[:space:]]*//')"
      done <<< "$hits"
      fail=1
    fi
  done
done

# eval_with_env must have exactly one exit path.
#
# It pushes a frame onto the error-reporting stack and swaps
# g_current_eval_context on entry; RETURN_WITH_CONTEXT restores both. A bare
# `return` bypasses that and corrupts error reporting for every frame above it.
# The function is large, so this cannot be left to review.
echo ""
echo "== eval_with_env: single exit path =="
awk '
  /^SCM \*eval_with_env\(/ { in_fn = 1 }
  in_fn && /^}/ { in_fn = 0 }
  in_fn && /^[[:space:]]*return[[:space:]]/ && !/RETURN_WITH_CONTEXT/ && !/\\[[:space:]]*$/ {
    print "  src/c/eval.cc:" NR ": bare return inside eval_with_env"
    bad = 1
  }
  END { exit bad ? 1 : 0 }
' "$SRC_DIR/eval.cc"
if [ $? -ne 0 ]; then
  fail=1
  echo "  use RETURN_WITH_CONTEXT instead so the eval context is restored"
else
  echo "  ok: all returns go through RETURN_WITH_CONTEXT"
fi

if [ "$fail" -eq 0 ]; then
  echo "  ok: no banned constructs in ${#HOT_PATH[@]} hot-path files"
else
  echo ""
  echo "FAILED: banned C++ constructs in evaluation hot-path files."
  echo "These are not style rules -- see the header of this script."
fi

if [ "${1:-}" = "--all" ]; then
  echo ""
  echo "== (informational) occurrences outside the hot path =="
  for pat in "${PATTERNS[@]}"; do
    n=$(grep -rE "$pat" "$SRC_DIR" --include='*.cc' --include='*.h' 2>/dev/null \
        | grep -vE ':[[:space:]]*//' | wc -l | tr -d ' ')
    [ "$n" != "0" ] && printf '  %-28s %s\n' "$pat" "$n"
  done
fi

exit "$fail"
