# Test Measurement Audit (2026-11-24)

This document records why the project's reported milestones did not match
reality, what was fixed in the test infrastructure, and what the honest
baseline is now. Read this before trusting any pass rate quoted elsewhere in
`docs/`.

## Summary

The C++ interpreter core was in good shape. The **test infrastructure was
reporting success regardless of behaviour**, which made the project's progress
numbers meaningless.

Before this audit, every command below reported success:

| Claim | Reality |
|---|---|
| `ALL-LOADED` milestone (all 442/703 TeXmacs files loaded) | 0 of 703 files loaded; every one raised a load error |
| `KERNEL-LOADED` milestone | 0 of 43 kernel files loaded |
| `ctest` green (45/45) | Partly vacuous: `--test` always exited 0, so script errors were invisible |
| lit suites 100% passing | True, but **not executed by ctest or CI at all** |

## Root causes

### 1. `--test` always exited 0 (`src/main.cc`)

`do_eval()` evaluated each expression, discarded the result, and returned 0.
An uncaught Scheme error surfaces from `pscm_eval()` as a null result, which
was never inspected:

```
$ echo '(undefined-var-xyz)' > bad.scm && pscm_cc --test bad.scm
[symtbl] find undefined-var-xyz, not found
$ echo $?
0                      # error swallowed, exit status claims success
```

**Fix:** `my_eval()` now returns a success flag; `do_eval()` returns 1 on the
first failed expression and prints the captured message.

### 2. Self-passing load harnesses

`test/module/texmacs/load_{kernel,utils,all,texmacs_init}.scm` wrapped every
`load` in `catch`, printed the error, and then unconditionally printed a
success banner (`KERNEL-LOADED`, `ALL-LOADED`, ...). `test/CMakeLists.txt`
matched that banner with `PASS_REGULAR_EXPRESSION`, so the test passed no
matter how many files failed.

**Fix:** `try-load` now counts successes and failures; the drivers print
`ok=N failed=M`, exit non-zero when `M > 0`, and the always-matching
`PASS_REGULAR_EXPRESSION` was removed.

### 3. Hardcoded absolute paths

The TeXmacs harnesses hardcoded `/Users/pikachu/pr/texmacs/...`, so they could
only ever run on one machine and failed everywhere else.

**Fix:** they read `TEXMACS_PATH` (the directory containing `progs/` and
`fonts/`). When it is unset they print `SKIP: TEXMACS_PATH is not set` and exit
0 — an explicit skip, not a false pass. `PSCM_TEXMACS_TEST_DIR` locates the
shared `load_kernel.scm`. A `getenv` built-in was added (`src/c/getenv.cc`)
because pscm had no way to read the environment from Scheme.

### 4. lit suites unreachable from ctest and CI

`test/{base,cont,core,gc,macro,sicp}/CMakeLists.txt` registered lit suites as
`add_custom_target(check-*)` only. `ctest -N` listed none of them, so the CI
job running `ctest` executed roughly 40 script tests and **none** of the 104
real regression tests (which use `FileCheck` and genuinely compare output).

**Fix:** `pscm_add_lit_testsuite()` also registers a `check-*` ctest test that
invokes lit on the suite, with `PYTHONPATH` pointing at the vendored
`pscm.lit` helper. `ctest` now reports 51 tests instead of 45, and the 104 lit
tests run in CI. `-DPSCM_EXTERNAL_LIT=` selects a system lit driver.

### 5. `test.scm` divided by zero when no tests ran

`test-end` computed `(/ *tests-passed* *tests-run*)`. When a suite ran zero
tests this aborted with "division by zero", which looked like a pscm bug
rather than a harness problem.

**Fix:** guarded, and it now reports `ERROR: no tests were run` and exits 1.

## Honest baseline after the fixes

```
ctest: 51 tests, 46 passed, 5 failed
lit:   104/104 passing (base 73, cont 17, gc 7, macro 5, core 1, sicp 1)
```

The 5 failures are real product bugs, not test defects:

| Test | Error | Nature |
|---|---|---|
| `module_use_binding` | `symbol 'resolve-interface' not found` | Missing Guile built-in |
| `re_export_conflict` | `module-ref: symbol 'shared-name' not found in module` | Re-export between modules broken |
| `cross_module_loading` | `module-ref: symbol 'value-a' not found in module` | `#:use-module` deps not visible |
| `module_private_macro` | `string-append: all arguments must be strings` | See below |
| `module_r5rs_test.scm` | `ERROR: no tests were run` | See below |

### `unquote` does not evaluate at macro-expansion time

```
(define (f) 42)
(define-macro (m) `(list ,f))
(m)      ; => (#<procedure f ()>)   ; should be (42)
```

In R5RS, `,f` inside a quasiquote in a transformer body is evaluated during
expansion. pscm substitutes the raw procedure object instead of calling it.
This is a core macro-semantics bug, not module-specific.

### Module-scope variable writes lost through macro-expanded `set!`

In `r5rs_test.scm`, `(test ...)` increments `*tests-run*` via a macro from the
`(test)` module. The consumer sees the updated value (`*tests-run*` = 177),
but `test-end` — defined inside `(test)` — still reads 0. Reproduced minimal
form:

```
(use-modules (test))
(test 1 1)
(display *tests-run*)                              ; 1
(display (module-ref (resolve-module '(test)) '*tests-run*))  ; 0
```

So the write lands in the consumer's binding rather than the defining module's
obarray. Straightforward `set!` on an imported variable does propagate
correctly, and exported procedures do too; the failure is specific to `set!`
emitted by a macro expansion.

## Memory-safety findings (ASan)

Running the lit corpus under `-fsanitize=address` originally showed 10
failures. Both classes are now fixed and the corpus is clean:

- **GC stack-buffer-overflow** (`scan_conservative_roots`, all 7 `gc` tests) —
  **fixed.** See "Continuation replay after GC" below.
- **heap-use-after-free in `copy_source_location`** (`mix_tests2`,
  `rest_args_*`), reached from `expand_macro_call` — **fixed.**
  `copy_source_location()` freed `dest`'s filename and then `strdup`'d
  `src`'s, assuming they differ. Macro expansion passes the same node as
  both arguments often enough that `dest == src` occurs in practice, so the
  free was followed by a read of the memory just released. It now returns
  early on self-copy and takes the copy before releasing the old buffer;
  `set_source_location()` uses the same ordering.

`tools/run_asan.sh` runs the whole corpus under ASan and is wired into CI, so
this class of bug fails the build rather than waiting to be noticed.

## Continuation replay after GC

Re-entering a continuation after `(gc)` used to print an empty list and then
crash. The continuation machinery was not at fault; two GC defects were.

**1. A captured environment was invisible to the collector.**
`scm_make_continuation()` snapshots the C stack, and that image refers to the
live `SCM_Environment*` by raw pointer — but `trace_cont()` skipped
`stack_data` on the grounds that it was "internal C data". Any object
reachable only from the environment was collected:

```scheme
(let ((v (list 1 2 3)))
  (call/cc (lambda (c) (set! k c)))
  (display v))      ; works ... until (gc), then replays against freed memory
```

`SCM_Continuation` now records `saved_env` and the GC traces it as a root.
Guile 1.8.8 does the equivalent in `continuation_mark()` via
`scm_mark_locations()`.

**2. The stack scan depended on a marker hosts had to supply.**
`gc_set_stack_top()` was only ever called by the bundled `pscm_cc` driver. An
embedding host got no stack scan at all, so objects referenced only from the C
stack were collected — the same `(let ... (lambda () v))` pattern returned `()`
under the C API. The ceiling is now derived from the thread's real stack base
(`pthread_get_stackaddr_np` / `pthread_attr_getstack`), with the old marker as
a fallback.

Also fixed: `scm_gc()` returned nil, so the driver printed a stray `()` for
every `(gc)` call. It now returns the unspecified value, matching Guile.

Verification: `cc_regress/` compares pscm against Guile's observable output
for ten continuation cases and is registered with ctest as `callcc_*`.
10/10 pass (previously 9/10, with the GC-then-replay case crashing). ASan over
the lit corpus went from 10 failing binaries to 3.

## Recommendations

1. Treat `--test` exit status as the only trustworthy signal; never re-add
   `PASS_REGULAR_EXPRESSION` banners.
2. Keep the ASan job in CI. The corpus is clean as of this writing, and the
   job exists to keep it that way — this bug class is invisible without it.
3. Re-establish the TeXmacs milestone numbers by running the drivers with
   `TEXMACS_PATH` set; the previous figures were never measured.
4. When changing continuation or GC behaviour, verify against `cc_regress/`
   and the Guile reference rather than against pscm's own previous output.
