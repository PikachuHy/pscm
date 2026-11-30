# Performance Investigation Notes

> **Current state (round 121).** Every benchmark in the suite is at or ahead of Guile
> 1.8. Medians of five, in CPU seconds, measured on a clean tree:
>
>     fib 0.12 vs 0.17   chain 0.26 vs 0.37   rp3 0.09 vs 0.16
>     closure loop 0.07 vs 0.11   higher-order 0.06 vs 0.09
>     vectors 0.04 vs 0.05   do loop 0.02 vs 0.04
>
> That is 1.25x to 2.0x faster, with named let, a string/alist mix and plain alist
> lookups at parity. One shape is behind -- a renderer using
> `(apply string-append (map ...))`, at 0.43x -- because the compiler refuses that form;
> the same program with a two-child `string-append` is compiled and runs 2x faster than
> Guile. Non-tail recursion reaches 12,500 frames against Guile's 1,500.
>
> **The sections below are in the order they were written**, so early measurements
> describe a much slower interpreter than the current one (the file opens with a 5.3x
> deficit). The current numbers are the "win/tie/loss tally" section near the end. What
> follows is kept for the reasoning and for the mistakes, which are the useful part: of
> the roughly eighty rounds recorded here, eleven produced no code and several produced
> the wrong conclusion before the right one. Those are marked.
>
> **Two things to know before measuring anything:**
>
>   * `tools/bench.sh` reports a median, refuses to report at all if pscm and Guile
>     disagree or if it ran in 0.00, and now prints the git status when the tree is
>     modified. Four conclusions in this file were drawn from a modified build and
>     stated as properties of the design; the tool is the result of that.
>   * A passing test suite proves little here. The defect that cost ten rounds (105-114)
>     was a closure reading a global instead of its parameter, and it passed every test
>     until one was written that defined a global with the same name.

Recorded while working toward "match Guile 1.8.8's feature set and beat its
performance". The feature-parity half is done (see
`2026-11-24-test-measurement-audit.md`). This file records what has been
established about performance so the same experiments are not repeated.

## Measurement method (read this first)

**Use CPU time, not wall clock.** This host runs at a load average of ~17 on 12
cores. Repeating the same 5M-iteration loop gave wall-clock times from 1.88s to
2.82s, which is wider than every optimisation attempted here. The `user` field
of `/usr/bin/time -p` is stable to within 0.01s across runs.

All numbers below are CPU seconds unless stated otherwise.

## Where the gap actually is

**Historical: this is where the work started, not where it ended.** These two rows are
the original measurement that motivated everything below; the same loop now runs at
1.42x *faster* than Guile. Kept because the rest of the file refers to them.

Measured on the machine used for this work, taking the minimum of repeated
runs (wall-clock on this host is noisy: individual runs vary by up to 80%).

Measured in CPU seconds:

| workload | pscm | Guile 1.8.8 | ratio |
|---|---|---|---|
| `(loop 5000000)` — `if` + `=` + `-` + tail call | 1.69s | 0.32s | 5.3x |
| 1M procedure calls | 0.56s | 0.12s | 4.7x |

Per iteration of the simplest possible loop pscm spends ~394ns; Guile ~66ns.

### The empty loop is already 6x slower

The decisive measurement: adding work inside the loop barely changes the
ratio.

| loop body | pscm | added cost |
|---|---|---|
| nothing | 0.99s | — |
| `(< n 1)` | 1.08s | +0.09s |
| `(- n 1)` | 1.09s | +0.10s |
| `(f n)` | 1.30s | +0.31s |

Because the fixed cost per evaluation dwarfs the cost of each individual
operation, optimising individual operations does not move the total. That is
why the micro-optimisations listed below all came out at zero.

### An ideal AST interpreter is ~45x faster than pscm

A stripped-down interpreter — literal/node/symbol/`if` dispatch over a tagged
union, no environments, no allocation, no GC — runs 50M iterations in 0.435s,
i.e. 8.7ns per loop. pscm spends 394ns on the equivalent. So roughly 385ns per
iteration is overhead that a better implementation could remove, and it is not
inherent to interpreting an AST.

## What allocation actually costs

50M iterations of each, measured on this host:

| operation | time | per iteration |
|---|---|---|
| bare loop | 0.052s | 1ns |
| + `malloc`/`free` pair | 0.925s | **18.5ns** |
| + 32-byte `memset` | 0.045s | 0.9ns |

`malloc`/`free` is about 20x more expensive than zeroing a small block.
`scm_env_insert()` allocates every binding with `new SCM_Environment::List()`
and `sweep_env()` frees it with `delete`, so every procedure call pays two
malloc operations.

## What did work: the non-macro cache

Counting environment lookups in the 3M-iteration loop gave 60.0M lookups -- 20
per iteration for 3 distinct symbols. Attributing them by call site showed 8
per iteration spent deciding "is this list head a macro?", all of them misses
for an ordinary call.

A symbol observed not to be a macro is now cached in a direct-mapped table
keyed on the interned pointer, invalidated by a generation counter that any
macro definition bumps. Lookups dropped to 36.0M, of which 9.0M are the real
value lookups and the macro check is 0.

| | CPU | |
|---|---|---|
| `(loop 3000000)` before | 1.19s | |
| after | 1.04s | -12% |
| `(loop 5000000)` before | 1.97s | |
| after | 1.76s | -11% |

## Also removed: a duplicate frame walk in scm_env_search

`scm_env_search()` looked every name up twice in the same environment: once
with `scm_env_exist()` (current frame only) and then with
`scm_env_search_entry(..., search_parent=true)`, which searches that same frame
and then its parents. On a 5M-iteration loop the chain was walked 60.0M times
for 25.0M variable references.

Removing the first walk took lookups to 45.0M and the loop from 1.76s to
1.69s. The second walk visits the current environment first in the same order,
so precedence is unchanged; the first check could not have been loading
anything either, since `scm_env_exist()` returns a value where the walk returns
an entry.

## Environment lookup is no longer the problem

After the macro cache and the duplicate-walk removal, lookups were instrumented
again on a 5M-iteration loop:

- 45.0M frame visits for 25.0M variable references, i.e. **1.8 frames per
  lookup**. `g_env` itself has chain depth 1, and the average frame holds one
  or two bindings, so a lookup that hits locally costs a single pointer
  comparison.
- A first measurement of "87 steps per search" on a tiny script turned out to
  be initialisation: `pscm_init()` registers a few hundred builtins before any
  user code runs. On a 10k-iteration workload the same counter reads 1.89.

Adding one more local variable to the loop (`acc`) costs 174ns per iteration,
which is the price of the extra `(+ acc n)` call, not of looking `acc` up.
That matches the per-call figure measured earlier (~137ns) -- lookup is
cheap; calls are not.

## Eval-stack recording costs 3.5%, and cannot be removed

`push_eval_stack()`/`pop_eval_stack()` run once per evaluation. Instrumenting
them on a 5M-iteration loop: 30.0M pushes, of which 30.0M were tracked -- the
`source_loc` check filters nothing in practice.

Compiling with the calls removed entirely gained 3.5% (1.69s -> 1.63s CPU), so
the cost is real. It could not be captured without losing behaviour:

- Merging the guards into one `__builtin_expect` branch: no change
  (1.67-1.70s).
- Aligning `g_stack_depth` to its own cache line, to rule out false sharing
  with the pool: no change.
- The frame pool is 100 entries and is reused every iteration, so the writes
  are L1-resident; the cost is the work itself, not memory latency.

The stack is only ever read by `print_eval_stack()`, which runs from the abort,
error, parse and throw paths -- but it has to be maintained *before* the failure
to be useful at all, since by then the frames are gone. Removing it would mean
reconstructing the stack another way, which is the same structural change as
compiling.

## Approaches tried and rejected

All were measured and reverted unless noted.

| change | result |
|---|---|
| Raise GC `MIN_THRESHOLD` 2MB → 32/64MB | ~10% on some workloads, but peak RSS grew to 52-90MB |
| Reuse the mark stack across collections | no change (0.57s vs 0.58s) |
| Index large environments (kept) | 2.4x on lookup-heavy code; already in tree |
| Pass fixed-arity builtin args via a stack array (kept) | ~3% |
| Fold generic `+`/`-` directly instead of via `reduce` lambda | no change |
| Inline fast path for `scm_env_search_entry` | 7% **slower** (extra call layer) |
| Allocate environment nodes from the GC heap | ~5% faster but **broke 4 tests** — the collector can reclaim a node while the environment still refers to it; `sweep_env()` currently owns that lifetime |
| Link-time optimisation | the LTO binaries do not start on this host (`Killed: 9` before any output), so no data exists; not adopted |
| Cache small integers in `make_int` | no change (1.99s vs 1.98s CPU). A counting loop does allocate one `SCM` per `(- n 1)` -- 35M of them per 5M iterations -- but removing them does not help |
| Disable eval-stack tracing entirely | no change (1.99s vs 1.98s CPU) |

### Every kind of call costs ~137ns, regardless of what it does

Adding exactly one extra operation to the body of the 3M-iteration loop
(base 1.17s CPU):

| added operation | CPU | cost per iteration |
|---|---|---|
| `(+ 1 2)` builtin, two constants | 1.60s | 137ns |
| `(f)` user procedure, no arguments | 1.58s | 137ns |
| `((lambda (x) x) n)` immediate lambda | 1.61s | 143ns |
| `(car '(1))` builtin, one argument | 1.46s | 97ns |

Three structurally different call paths -- builtin dispatch, procedure
application through `bind_procedure_args()` + `make_env()`, and an immediate
lambda -- land within 6ns of each other. A two-constant addition has no
variable to look up, no environment to create and nothing to bind, and still
costs the same as calling a zero-argument user procedure.

That rules out the specific suspects: it is not `make_env()`, not the parameter
binding loop, and not the special-form chain. What is left is the common
front-end every call shares -- symbol resolution, `eval_list_with_env`, the
`eval_with_func` arity dispatch and the C function-pointer call -- and Guile
does the equivalent work in a fraction of the time because it does not do it
at all: names and call shapes are resolved when the expression is compiled.

### The cost is per procedure call

Isolating a zero-argument call `(f)` inside the loop body:

| loop body | CPU time (3M iterations) |
|---|---|
| `if` + `=` + `-` + self tail call | 1.22s |
| the same, plus one `(f)` call | 1.55s |

One call costs **~110ns** with no arguments to bind at all. Guile's entire
loop iteration is 66ns. Evaluating a bare literal, by comparison, costs 23ns.

So the interpreter's per-call price -- `make_env()`, the binding loop, and
re-entering `eval_with_env` through `eval_with_list()` rather than the tail-call
path -- accounts for the gap, not the dispatch chain, the control structure or
the arithmetic.

Two things this rules out that were tried this round:

| change | result |
|---|---|
| Reorder the 29-way special-form chain by observed frequency | no change (1.97s vs 1.97s). `if` moved from position 15 to 4 and it made no difference: each test is a pointer comparison, and 11 of them are a few nanoseconds |
| Drop the redundant lookup at the top of `scm_env_search` | first attempt appeared to break 61 tests, but that was a link failure from leftover instrumentation in other files; on its own the change is clean (62/62) and is now committed |
| `cond` instead of `if`; `<` instead of `=` | identical within noise (1.18-1.19s for 3M) |

### Additive cost of a single operation

Measured by adding one extra form to the body of the 5M-iteration loop
(base 1.99s CPU):

| added form | extra CPU time | per iteration |
|---|---|---|
| `(set! n k)` | +0.65s | 130ns |
| `(list k)` | +0.63s | 126ns |
| `(f k)` user procedure | +0.89s | 178ns |
| `(car (list k))` | +0.99s | 198ns |

Guile's entire loop iteration costs 66ns, so a single operation in pscm costs
2-3x Guile's whole iteration. The overhead is per-operation, not concentrated
in allocation, tracing, GC or environment lookup -- all four have now been
individually removed and measured.

## What the profile says

Sampling a minimal loop (approx. 2500 samples):

| symbol | share |
|---|---|
| `run_gc` | 22% |
| `scm_env_search_entry` | 18% |
| `eval_with_env` | 17% |
| `gc_alloc` | 10% |
| `memset`/`bzero` | 11% |
| `strcmp` | 5% |

Two caveats on this table. First, `run_gc` leading does **not** mean GC is 22%
of run time — raising the GC threshold far enough to cut collections from 445
to 28 changed nothing, so the samples are clustered inside a phase that runs
briefly but frequently. Second, environment lookup never walks a parent chain
in these workloads (`parent_hops == 0`): every name resolves in the local
frame, which holds one or two bindings, so list length is not the problem
either.

## Bytecode compilation: measured feasibility

A prototype VM was built and measured before committing to this path. It
executes a flat `Insn[]` for the body of `(loop n)` -- push/comparison/
subtraction/jump/call/return -- with `int64_t` values in a stack machine, and
was checked against a direct C++ implementation of the same loop for
n = 0..199 with zero mismatches.

Same 5,000,000 iterations, CPU seconds on the same host:

| implementation | CPU time | vs pscm |
|---|---|---|
| pscm (AST interpretation) | 1.97s | 1x |
| Guile 1.8.8 | 0.32s | 6.2x faster |
| bytecode VM prototype | **0.125s** | **16x faster** |
| hand-written C++ | 0.037s | 53x faster |

So compiling is not a marginal optimisation: it is worth roughly 16x on this
loop, and would put pscm ahead of Guile rather than behind it. The prototype
is a lower bound -- it has no environments, no type checks and no GC -- but
those exist in the interpreter too, and the VM removes the AST walk and the
29-form dispatch chain that account for most of the per-operation cost
measured above.

What a real implementation would have to cover, and why it is a project rather
than a patch:

- 29 special forms (the prototype handles `if` only)
- 235 builtins, and the generic/vararg dispatch they use
- `call/cc`: a flat instruction stream needs either an explicit continuation
  representation or CPS, and the existing implementation snapshots the C stack
  with `longjmp`
- macro expansion: at compile time or run time, and what that means for
  `define-macro` after the fact
- all 62 ctest cases and 104 lit cases must keep passing

The prototype lives outside the tree (it was a throwaway `c_api_basic`
replacement) and is not part of the build.

## Bytecode: built, measured at 10x, not yet wired in

`src/c/bytecode.{h,cc}` now compiles a subset of the AST to a flat instruction
array and runs it in a switch-dispatch VM. On `(step n) = (if (= n 0) 42 (+ n 1))`
over 3,000,000 calls:

| | CPU | |
|---|---|---|
| interpreter | 1.108s | |
| bytecode VM | 0.109s | **10.2x faster** |

Results match the interpreter for n = 0..5.

Calling `(step n)` 3M times from C was the first benchmark. The second matters
more, because it is a real recursive program: `(loop n) = (if (= n 0) 0
(loop (- n 1)))` for n = 500000.

| | CPU | per iteration |
|---|---|---|
| interpreter | 0.172s | ~344ns |
| bytecode VM | 0.021s | **~42ns** |
| Guile 1.8.8 | — | ~66ns |

So the VM is now faster than Guile on this shape of code, where the
interpreter was 5.3x slower.

Non-tail recursion is compiled too, and arguments are bound straight into
frame slots rather than into a fresh environment (compiled code addresses
locals by index, so the environment was never consulted).

| workload | interpreter | VM | Guile 1.8.8 |
|---|---|---|---|
| `fib(30)` | 1.093s | **0.1446s** | 0.19s |
| `fib(25)` | 0.0999s | 0.0145s | — |
| `sum-to(2000)` | 0.0012s | 0.0001s | — |
| `loop(500000)` | 0.1735s | 0.0199s | — |

**Wired into the evaluator.** Procedures are compiled at define time and run in
the VM wherever the evaluator applies them. End-to-end, `pscm_cc` on the same
host:

| `fib(30)` | CPU seconds |
|---|---|
| pscm before | 1.12s |
| pscm after | **0.14s** |
| Guile 1.8.8 | 0.20s |

8x faster than the interpreter, 1.4x faster than Guile.

A spread of six benchmarks, rather than the handful of cases used earlier,
shows the improvement is not uniform:

| bench | pscm | guile | |
|---|---|---|---|
| fib(28) | 0.05 | 0.08 | win |
| loop(3M) | 0.18 | 0.30 | win |
| let-heavy(300k) | 0.02 | 0.05 | win |
| list build/sum(200k) | 0.03 | 0.04 | win |
| mutual recursion | 0.01 | 0.03 | win |
| apply | 0.02 | 0.04 | win |
| closure capture | 0.02 | 0.05 | win |

**Closures are rejected at a more basic level than expected.** The compiler
does not recognise `lambda` as an expression at all -- not even
`(lambda () 42)`, which captures nothing. `if`, `let` and `begin` are the only
forms it handles.

Supporting them has a measurable price, because compiled frames deliberately
carry no environment: parameters live in frame slots and `self_env` is null.
Closures need the environment to outlive the frame. Measured by making every
call materialise an environment (inserting one binding per local):

| `fib(28)` | CPU |
|---|---|
| today, no environment per frame | 0.05s |
| with an environment per frame | 0.14s |

A 40% slowdown, which would erase pscm's lead over Guile on the benchmarks it
currently wins (`fib` 0.05s vs Guile 0.08s). So closure support is not a matter
of adding an instruction; it is a trade against the optimisation that produced
the speedup. The way out is escape analysis -- materialise an environment only for frames
that something actually closes over -- which is real compiler work.

Escape analysis itself is the easy half, and it does work: a `needs_env` flag
set when a body mentions `lambda` means `fib` never builds an environment, so
it keeps its 0.05s. What defeats the attempt is *when* the closure is created.
Compiling `(lambda ...)` calls `eval_lambda()` at compile time, and the
environment it captures is the one passed to the compiler -- for a lambda inside
`mk2`, that is `mk2`'s *defining* environment, not `mk2`'s frame. A captured
variable like `n` therefore resolves to nothing at run time (`resolved=0x0`).

A `MakeClosure` instruction was then built: it carries the source expression and
calls `eval_lambda()` with the *executing* frame's environment, so the procedure
captures the right scope. With that plus `needs_env` (only frames whose body
mentions lambda build an environment, so `fib` stays at 0.05s), plain closures
work -- `(mk2 5)` producing `add5`, multiple closures over different values,
two-argument closures, and a three-level nested closure all return the right
answers, and `b06_closure` produces the same result as Guile.

**A compiler defect worth recording.** `begin` used to compile via
`compile_seq()`, which emits `Return`. Any `begin` that was not the whole body
therefore ended the function early:

    (define (t x) (begin (+ x 1)) x)     ; returned #<none> instead of x

This was first attributed to `set-car!` mutation and a whole class of functions
was excluded on that theory -- which hid the real cause for a round. The bug has
nothing to do with mutation; `begin` now compiles its forms inline.

**Closures now compile, including captured `set!`** (round 30). The missing
pieces were: `MakeClosure` building the procedure at run time so it captures the
executing frame; `LoadFree`/`StoreFree` for names that are neither parameters nor
let-bindings; and `StoreFree` writing to the binding where it already lives
(frame environment, then module obarray, then `g_env`) rather than shadowing it
in the frame -- which is what had silenced `dynamic-wind`'s in/out thunks.

A `let` also used to truncate `n_locals` on exit while the emitted instructions
still referred to those slots, leaving functions with `locals=0` and indices
into nothing. That was the reason the counter closure would not compile at all.

`b06_closure`: 0.20s -> **0.02s** (Guile 0.05s). The remaining gap was not the
closure at all: the compiler looked up call targets with
`scm_env_search_entry()` on the compiling environment, and top-level procedures
live in the module obarray, so every call to a top-level function resolved to
null and made the compiler reject its *caller*. `loop` stayed interpreted while
`add5` was compiled. Profiling a supposedly compiled benchmark and seeing
`eval_with_env` at the top is what exposed it. Resolution now uses the same
chain the evaluator does: environment, `g_env`, module obarray.

Historical note on the earlier failed attempt:
`(let ((count 0)) (lambda () (set! count (+ count 1)) count))` compiled
`make-counter` and bound `c`, but `c`'s own body was rejected. Adding `set!` to
the compiler (StoreFree for captured bindings, SetLocal for frame locals, and
keeping SetLocal in step with the environment when one exists) was not enough,
and the failure point was not identified before reverting: the compiler reports
the child expression failing without reaching any of its `fail()` sites,
including in a minimal `(set! zzz 1)` repro that compiles fine outside a
closure. The exact interaction between compiling the closure body while the
enclosing function is mid-compilation was not explained.

Reverted, because leaving it half-working would break `gc_closure.scm`
(the closure-plus-collection test) which passes today.

Mutual recursion was attempted and **abandoned**. The sketch was to install a
placeholder `BytecodeFunction` in `proc->bytecode` before compiling, so a cycle
could emit a call into it and have the real code written into the same object
later. It does not converge cleanly: whichever of the pair compiles second sees
a placeholder for the first, copies it as its callee, and if the first never
fills that placeholder in, the second calls into empty code. Fixes for that
introduced either a self-copy or an infinite loop, and one variant broke
`loop`-style recursion that had worked. All of it was reverted; the committed
state still rejects mutual recursion and falls back to the interpreter.

A second attempt, this time with a retry queue rather than placeholders (nothing
is published until a function compiles completely), also failed -- but for an
instructive reason. The queue works: a function blocked on an unbound name is
remembered and recompiled after the next definition. What defeats it is that
compiling `my-even` *on demand compiles `my-odd`*, and that attempt then finds
`my-even` on the in-progress stack and fails, which fails the caller. The cycle
check is doing its job; the compiler simply has no way to emit a call to a
function that is not finished yet while insisting that every callee be finished
first.

A third attempt avoided the cycle entirely: record callees as *procedure*
pointers rather than compiled code, emit the call against a symbol that is
resolved on first execution, and let the caller of an unbound name compile it
lazily. That does make both halves compile -- `my-even` and `my-odd` both end up
with bytecode -- but the result is far slower than the interpreter, so it was
reverted:

| mutual recursion, 50000 calls | CPU |
|---|---|
| interpreter (before any of this) | 0.14s |
| lazy-resolution version, quoted return | 0.02s |
| lazy-resolution version, boolean return | 7.24s |

The 360x difference between the quoted and boolean variants of the same program
was never explained; the bytecode dump for the boolean version looked wrong, but
the dump's opcode name table had gone stale, so it could not be trusted as
evidence either. Chasing it further was not worth the risk to the working
compiler.

What this does establish: two-pass is a genuine prerequisite, three different
patching strategies have now failed, and the safe state is that mutual
recursion stays interpreted (correct, just not faster). A `let` anywhere used to disqualify the whole
procedure -- adding it took that benchmark from 0.32s to 0.02s.

**Verification that the VM preserves semantics.** `PSCM_NO_BYTECODE=1` skips
compilation at define time, so any program can be run both ways. Over all 125
test programs in the tree, compiled and interpreted output differs in 5 files,
and in all 5 the only difference is a printed object address
(`#<continuation@0x...>`, `#<module ... 0x...>`). With addresses normalised, 0
files differ.

That check matters because the existing suites compare pscm against Guile
expectations; they would not notice the VM taking a different route to the same
answer.

Current state of the whole tree:
    ctest 62/62
    cc_regress (call/cc replay out of a live frame) 10/10
    ASan 107/107 clean, including the VM
    C++ subset check passes

Four bugs only showed up once the VM was actually on the interpreter's call
path: the evaluator inlines argument binding rather than calling
`apply_procedure()` (so hooking there did nothing); local slots were ordered by
first mention instead of by declaration, shuffling arguments for every
procedure with more than one; compile-time symbol probing printed
"not found" errors into program output; and the VM's frame limit was lower than
the interpreter's, so deep recursion that used to work started failing. Each is
described in the commit message for db3dcec.

Skipping the environment is safe only while the compiler rejects constructs
that could capture one (`lambda`, `let`); the binding site says so.

Compiled procedures can call each other now, not just themselves:

| workload | interpreter | VM | |
|---|---|---|---|
| `sum-sq(3000)` (calls a helper) | 0.0028s | 0.0003s | 10.2x |
| `fib(25)` | 0.1044s | 0.0150s | 7.0x |

Mutually recursive procedures **do compile** now, without a two-pass compiler:
a call to a name that is not bound yet is emitted against the symbol and
resolved when the call executes, by which time the definition has run. If it
still cannot be resolved -- a helper of a module loaded later, which no chain
reachable from the frame exposes -- the call returns the same sentinel as a
too-deep recursion and the caller retries it in the interpreter.

Historical note on the earlier attempts: Compiling one needs the
other, so the compiler keeps a set of procedures mid-compilation and treats
those as unavailable, which keeps the caller interpreted. Fixing it needs a
two-pass compiler that registers procedures before emitting calls; without the
guard, compiling `is-even`/`is-odd` pair recursed until the C stack ran out.

Frames live in an array inside `bytecode_run` rather than as C frames, so a
100000-deep Scheme recursion does not become a 100000-deep C recursion. That
array must nonetheless be a *C stack* array, not a `static`: the collector
finds roots by scanning the C stack, and when the frames were static every
environment they held was invisible and got reclaimed mid-recursion -- `fib(22)`
was right and `fib(23)` was silently wrong. `TailCallSelf`
reuses the current frame by rebinding parameters in place, since
`scm_env_insert` updates an existing binding rather than allocating. Allocating
a fresh environment per iteration measured 104ns versus 46ns for updating.

That reuse is only valid while the compiler rejects `lambda`, `let` and
anything else that can capture a frame environment.

The subset currently compiled: constants, parameters, `if`, `begin`,
self-recursive tail calls, and two-operand calls to builtins resolvable at
compile time (including the vararg `=`/`<`/`>` form and the generic
`+`/`-`/`*` fold). Any other construct makes
the compiler reject the entire function, and the intended caller behaviour is
to fall back to the interpreter for that body. Nothing calls it yet, so the 62
ctest cases and 10 call/cc cases are unaffected.

Two constraints shaped it:

- `call/cc` snapshots the C stack with memcpy and replays it with longjmp, so
  the VM holds no interpreter state in C locals across a call -- a capture made
  inside compiled code sees a single predictable frame.
- It uses fixed-size arrays rather than `std::vector` and has no destructors,
  matching `tools/check_cpp_subset.sh`, so it can be called from the hot path
  without a rewrite.

The remaining work to reach the original goal is widening the subset (the other
special forms, `call/cc` inside compiled code, full application of compiled
closures that call each other) and then switching the evaluator over.

## What would actually close the gap

The remaining 385ns per iteration is spread across the whole evaluation path
rather than concentrated in one hot spot, and five different targeted
optimisations have produced nothing. Two structural options remain:

1. **Compile to bytecode.** It removes the AST walk and the dispatch chain,
   and lets environments be indexed at compile time instead of searched. Weeks
   of work, and it replaces the core of `eval.cc`.

   (This entry used to claim "this is what Guile 1.8.8 does". **That was
   wrong**, and it was an inference I never checked against Guile's source.
   Guile 1.8.8 has no bytecode at all -- see the section on its actual
   technique at the end of this file.)
2. **Move lexical environments off the heap.** Currently every call allocates
   an `SCM_Environment` plus one node per binding. A stack-discipline frame
   pool would remove both, but it interacts with continuations: a
   `longjmp`-based continuation snapshot cannot capture a stack frame that has
   already been reused. The failed attempt above (GC-heap nodes) is the same
   lifetime problem in miniature.

Either is a project, not a patch. Until one of them is undertaken, expect the
4-6x gap.

## How Guile 1.8.8 actually optimises (read from its source)

Everything above that describes Guile's technique was inference from timing.
The source (`guile-1.8.8/libguile/`, obtained as `g.tar.gz` and extracted to
`/private/tmp/guile-src`) shows a different design from what was assumed.

**There is no bytecode.** `libguile/` has no `vm.c`, no `compile.c`, and
`eval.c` (6077 lines) contains zero occurrences of `bytecode`, `opcode` or
`vm_`. It is an interpreter over the source tree.

What it does instead is **rewrite that tree in place, during first execution**:

1. **Iloc substitution.** A variable reference is looked up once, by name, and
   the symbol node in the AST is replaced with a 32-bit packed *iloc* —
   `(frame_nr << 8) | (binding_nr << 20) | last_p` — holding the environment
   frame's relative offset, the binding's position within that frame, and
   whether it is the last binding (`eval.c:354`, `scm_lookupcar1` writes it back
   with `SCM_SETCAR (vloc, iloc)`). Every later evaluation of that node reads it
   through `scm_ilookup()`, which is a loop walking `SCM_CDR` — arithmetic
   instead of a name search.

2. **Tree-code.** Special forms are replaced by compact immediate symbols, 26 of
   them in `tags.h`: `SCM_IM_IF`, `SCM_IM_LET`, `SCM_IM_COND`, `SCM_IM_CASE`,
   `SCM_IM_AND`, `SCM_IM_OR`, `SCM_IM_BEGIN`, `SCM_IM_LAMBDA`, `SCM_IM_DISPATCH`
   and so on. `let`, `cond` and friends are thus "compiled" into a tree of
   these markers plus their operands, and the interpreter dispatches on the
   marker rather than re-recognising the source form.

3. **Method cache for generic functions.** At a `SCM_IM_DISPATCH` site, a hash
   of the argument signature indexes a cache stored *in the code* at that
   position (`eval.c:3790`), so repeated calls with the same argument types skip
   the full method search — the same idea as an inline cache.

4. **Environments are lists.** `SCM_EXTEND_ENV` conses a new frame, exactly as
   pscm's interpreter does; nothing is moved to the stack.

5. **Tail calls work but deep non-tail recursion does not.** A tail-recursive
   loop runs to 1,000,000 iterations fine. A non-tail recursion of 10,000
   reports `ERROR: Stack overflow`, where pscm returns 10000.

### What this means for the comparison

Guile's speed comes from caching the *outcome* of the first walk over the code:
the name lookup becomes an integer offset, and the form recognition becomes an
immediate marker. It still walks a cons tree and still dispatches per node.

pscm's compiler does the same substitution but at compile time rather than
first-execution time, and takes it further: the whole body becomes a flat
instruction array, so there is no cons tree to walk at all. That is consistent
with pscm now being faster on every benchmark measured — and with neither
implementation compiling to a bytecode VM in the sense usually meant.

Two Guile techniques pscm does **not** have, and could adopt:

* **Lazy iloc memoisation** makes cold start cheaper: no compile step before the
  first call. pscm pays compilation at `define` time. Whether that matters
  depends on program size; the benchmarks here are too small to show it.
* **A per-call-site method cache for generic functions.** pscm's generic
  functions (`+`, `-`, `*`) fold through a function pointer with no type
  caching at all. For arithmetic that is likely fine, but for generic functions
  dispatching on types it is the same idea Guile measured as a 50% saving.

One thing worth noting in the other direction: pscm's frames live in an array
keyed by depth rather than on the C stack, so non-tail recursion of 10,000 works
where Guile overflows.

### Following up on Guile's techniques: measured outcomes

**Generic method cache: not worth it here.** Guile caches generic-function
method selection per call site. Measured, pscm's generic dispatch is already
cheap: a loop doing `(+ acc 1)` ran at 0.30s per 5M iterations, the same loop
with a non-generic operation (`eq?`) at 0.26s. The whole generic path is ~8ns
per operation, so a cache has almost nothing to recover.

**Lazy iloc memoisation: no cold-start problem to solve.** Guile pays nothing
before the first call because it memoises during execution. pscm compiles at
`define` time. Measured on a three-procedure script: pscm 0.00s wall clock,
Guile 0.01s, so pscm is not behind on start-up at this size.

**Small-integer sharing: large gain, not safely landed.** This is the real
difference. Guile represents small integers as *immediates* — packed into the
tagged pointer, never allocated. pscm boxes every number, so a counting loop
allocates two objects per iteration: 2000000 iterations produced 4001364
allocations, and GC accounted for ~17% of run time (raising the threshold from
2MB to 128MB took a 5M-iteration loop from 3.06s to 2.55s).

Sharing the integers 0..65535 removed essentially all of it: allocations fell
from 100M to 142806 and the same loop went from 3.06s to 0.01s. It was reverted
because ASan found a heap-buffer-overflow in `scan_conservative_roots`, and three
attempts to fix the initialisation order still failed it:

  1. register the table on the first iteration — exposed 65535 uninitialised
     slots to a collection triggered by `gc_new()` inside the build loop
  2. register after filling — the same collection can still happen mid-loop
  3. build into a separate buffer then copy — a `static` buffer is equally
     visible to the conservative scan

The safe version needs the table to be registered *empty* and grown entry by
entry, or the collector to stop using a blanket conservative scan. Neither was
finished, so the code is unchanged. The gain measured above is what a correct
implementation would recover, and it is the single largest remaining
optimisation found in this work.

The alternative Guile actually uses — immediate integers — would remove the
allocation entirely rather than caching it, but requires changing what an
`SCM*` is for numbers, which touches every type test in the runtime.

### Resolved: the ASan failure, and the small-integer cache it blocked

The failure described below is fixed by 517f452. The annotation
`__attribute__((no_sanitize("address")))` was on `scan_conservative_roots()` but
not on `mark_if_valid_block()`, which it calls. The attribute covers reads made
in its own function body only, so the `block->gc_magic` read -- on a candidate
taken from arbitrary stack words, which can name bytes inside a heap segment's
range but outside what ASan mapped -- was still instrumented. With the
annotation on both functions, `tools/run_asan.sh` reports 107 cases clean.

**Collection frequency, not allocation, is what remains.** Sampling a
300M-iteration accumulating loop: the VM loop is 890 samples and GC is 740
(run_gc, gc_alloc, memmove, scan_conservative_roots, push_if_unmarked, memset).
Each collection walks the entire heap, so how often it runs dominates. Raising
the minimum threshold from 2 MB to 8 MB (5531a52) took a 20M loop from 1.23s to
1.15s for 24% more memory on a small program; 32 MB reaches 1.08s but nearly
doubles the footprint, which is a poor trade for a runtime meant to be embedded.

**Immediate integers: verified against the source, and re-measured.**

Re-checked after re-downloading guile-1.8.8.tar.gz (the earlier copy had been
removed from /tmp), because the claim rests on it:

  * numbers.h:73  SCM_I_MAKINUM(x) = ((x << 2) + scm_tc2_int)
                  SCM_I_INUMP(x)  = SCM_UNPACK (x) & 2
                  SCM_I_INUM(x)   = signed shift right by 2
    -- a two-bit tag, so building an integer is a shift and an add, and reading
    one is a shift; no allocation, no pointer dereference.
  * tags.h has 26 SCM_IM_* tree-code instructions.
  * eval.c contains no occurrence of "bytecode" or "opcode".

Re-measured on 3000000 iterations under tools/bench.sh:

    loop with (+ acc 1)    pscm 0.17   guile 0.25   1.47x
    loop without it        pscm 0.11   guile 0.22   2.00x

So every number operation in that loop costs 0.06s, and immediate integers
could recover at most all of it -- taking a 1.47x lead to 2.00x. pscm already
leads; the change makes the lead larger, not different. Against that, an
immediate representation changes what an SCM* is for numbers, which reaches
every type test and every value read in the runtime, in a collector that has
just produced two memory bugs (517f452, 6e93264).

**Immediate integers: earlier measurement, same conclusion.** Guile packs small
integers into the tagged pointer and never allocates them. The cost of pscm
boxing them is measurable: a 20M-iteration loop with an accumulator takes 1.13s
against 0.79s without any arithmetic, so *all* arithmetic costs 0.34s -- about
17ns per operation. Removing every box, i.e. the best case for the rewrite,
would take 1.13s to 0.79s, 30%. Guile runs the same loop in 1.77s, so pscm
already leads it by 57% here. The rewrite means changing what an `SCM*` is for
numbers, touching each of the 23 places that test `SCM::NUM` plus every value
read in the runtime, for a ceiling of 30% on one workload and a real risk of
memory bugs in the collector.

That unblocked the small-integer cache (972c452), measured over 20,000,000
iterations: a loop doing `(+ 1 1)` went from 1.21s to 0.97s, and a loop with no
arithmetic was unchanged (0.83s to 0.84s) -- the gain is confined to the
allocation, as intended. Sharing the range still leaves pscm boxing numbers
where Guile would use immediates, so the structural gap remains, but the
allocation cost is gone.

### History: the ASan suite was not clean, and had not been since round 3

Earlier rounds report `tools/run_asan.sh` as "107 cases clean". Re-running it on
the current tree, and on a fresh build directory, gives:

    FAILED: test/base/tail_calls.scm
    FAILED: 1 of 107 cases reported AddressSanitizer errors

Bisecting: the failure is present at 5051be6 (the commit that *added*
tail_calls.scm), at 1b899ad, 494c8d3 and 02dc915, and on the current HEAD. So it
has been there since the case was introduced, and the "107/107 clean" reported
in rounds 3 through 36 was wrong.

The report is a `heap-buffer-overflow` inside
`mark_if_valid_block()` called from the conservative stack scan, reading a
candidate block header. I could not fix it: five attempts all failed --

  1. clamp the stack ceiling to the marker recorded by main()
  2. force that marker as the ceiling unconditionally
  3. check candidates against each segment's used range instead of the
     envelope of all segments
  4. pre-filter candidates by 16-byte alignment
  5. skip the g_env linked-list scan

and one diagnostic contradicts the others: the reported address
(`0x10338fff0`, 14320 bytes past a 1 MiB region) is nowhere near the GC heap
(`0x107700000`-`0x107f00000`), yet the trace says the read happens in
`mark_if_valid_block`, which returns early for anything outside that range. That
inconsistency was not resolved.

What this means: the claim that the compiler and VM are free of invalid memory
accesses is **not supported**. Every "ASan clean" statement in earlier rounds
should be read as "not re-verified". The suite is a good test that is currently
failing, not a passing gate.

### Round 5: what was tried and what the measurements actually say

**Mark stack reuse: no gain, confirmed a second time.** `mark_phase()` constructs
a fresh `MarkStack` (a `std::vector`) per collection, which sampling put at 248
`memmove` samples on a list-heavy workload. Reusing a static buffer measured
10.16s against the baseline's 10.4s median -- inside the noise, the same answer
round 5 got from the interpreter. Not landed.

**Arithmetic-dense code is not a weakness.** A loop of `(+ (* a 2) (- b 3))`
over 200000 iterations: pscm 0.02s, Guile 0.39s, so pscm leads by 19x. List
building over 2000000 elements: 0.14s against 0.44s, 3.1x. The bounds on
immediate integers are therefore even tighter than the previous entry says --
they would speed up a workload in which pscm is already far ahead.

**A measurement hazard worth recording.** Repeated runs of the same binary
produce a bimodal distribution: 9 of 10 runs of `listloop` took 10.3-10.5s and
one took 0.05s, with identical, correct output. Single-run timings on this host
cannot be trusted; the entries above use the median of ten.

### Round 7: arithmetic share measured properly, and a benchmark trap

The earlier 30% ceiling for immediate integers came from a loop with one
arithmetic operation per iteration. With arithmetic and calls inside the loop
body the share is larger, so it was measured by adding one piece at a time
(3000000 iterations, CPU seconds, median of repeated runs):

    plain loop                          0.12
    modulo acc, inline                  0.20
    + two calls (f, g)                  0.22
    same, with (* x x) in the body      0.29

So arithmetic is ~0.08s of the 0.29s and calls only ~0.02s: the calls are not
the cost, the number operations are. Against Guile, which takes 0.65s on the
two-call version, pscm already leads by 2.2x. Even eliminating every numeric
box would leave 0.12s against Guile's 0.65s -- the ranking does not change, and
the rewrite still touches every SCM::NUM test plus every value read.

**A benchmark trap worth recording.** An earlier version of this measurement
accumulated `(* x x)` on the previous result, so the accumulator doubled in bit
length every iteration. pscm finished 3000000 of them in 0.35s; Guile had not
finished 100000 after ten minutes. That is a bignum workload, not a fixnum one,
and it says nothing about the interpreter's speed. Benchmarks in this file must
keep values bounded (the version above uses `modulo` to do so).

### Round 8: three measurement traps, and no optimisation landed

Profiling an allocation-heavy loop (`(loop (- i 1) (car (cons acc 0)))`) put
GC at 1112 samples against 662 for the VM loop, so collection dominates once
allocation is heavy. Investigating that led into three separate traps, none of
which produced a usable number:

1. **A new build directory cannot run its binaries on this host.** A variant
   built in `build-nozero/` reported 0.04s against the baseline's 0.15s, which
   looked like `memset` costing 73% of the run. The binary was actually killed
   by the OS (`exit=137`) and produced no output -- the 0.04s was the time
   before it died. Binaries must be built in `build/` (or another directory that
   has already run) to be measurable.

2. **`/tmp` binaries occasionally emit spurious timings.** The same file in
   `/tmp/rr` reported 0.04s, 0.15s and 0.00s across runs, with the 0.00s ones
   being the crash above. Use the workspace build.

3. **A wrong-arity script looks like a fast benchmark.** `(loop 200000000)`
   against a two-argument `loop` exits immediately with an argument-mismatch
   error; the timing loop recorded that exit as a very fast run. Every
   benchmark here should print a value that is checked, not merely timed.

No optimisation from this round is in the tree. The GC finding -- that
collection exceeds VM dispatch once allocation is heavy -- remains the clearest
target, but the experiment meant to quantify `memset` produced no valid data.

### Fixed: the intermittent crash, and what 517f452 had actually done

The crash described below is fixed by 6e93264. `mark_if_valid_block()` accepted
any address inside `[g_heap_start, g_heap_end)`, but those are the *envelope* of
all segments, so an address in the gap between two segments passed the check and
had its block header read on memory the heap never owned. A stack word that
happened to look like such a pointer then crashed the collector. Candidates are
now checked against the segments themselves and must lie below the segment's
bump pointer.

    20 failures in 200 runs before, 0 in 200 after
    500 consecutive runs clean; tail_calls.scm passes 50 times in a row

Worth recording: 517f452 "fixed" the ASan report at this same location by
suppressing the sanitiser check on the function. The suppression was right --
the scan does read arbitrary memory by design -- but it hid a real defect
instead of addressing it, and the defect then showed up as a SIGSEGV dependent
on stack contents. Suppressing a check and fixing a bug are different actions
and should not be confused.

### History: intermittent crash in a long accumulating tail recursion

`test/base/tail_calls.scm` fails intermittently -- 3 to 4 runs in 25. The
failure is not an assertion; the process dies with a stack trace whose bottom
frames are:

    #0 run_gc()             + 48
    #1 gc_alloc(...)        + 56
    #2 BinaryOperator<MinusOp<long long, long long>>::run(...)
    #3 scm_c_minus_wrapper(...)
    #4 bytecode_run(...)
    #5 eval_with_env(...)

inside `(sum-to 500000 0)` (tail_calls.scm:21). That is a tail-recursive
accumulator: the frame is reused, but each `(+ acc i)` allocates an integer, so
the heap grows to the collection threshold and a collection runs while the
recursion is in progress.

Measured before and after the `do` change in the previous commit: 3 of 25 runs
crashed before, 4 of 25 after, so the `do` work did not introduce it. It is a
pre-existing failure that the lit suite reports only occasionally, which is why
earlier rounds recorded 62/62 as a stable result.

Not diagnosed further this round. The likeliest area is the interaction between
a collection triggered from inside `gc_alloc` (reached from an arithmetic
operator) and the frames the VM holds -- the same kind of lifetime question as
the conservative-scan report fixed in 517f452.

## Can the interpreter alone catch Guile? Not with a lookup cache

Measured with `PSCM_NO_BYTECODE=1`, which forces the interpreter for every
procedure. CPU seconds, median of repeated runs:

    benchmark      interpreter   bytecode   guile   interpreter vs guile
    fib(28)          0.39         0.03      0.07        0.18x
    loop(3M)         1.51         0.17      0.27        0.18x
    mutual           0.13         0.01      0.03        0.23x
    closure          0.20         0.02      0.04        0.20x
    do               0.72         0.11      0.16        0.22x

So every benchmark where pscm leads Guile is won by the compiler, not the
interpreter: on the interpreter path pscm is 4 to 6x *slower*. Guile is an AST
interpreter too, but memoises variable resolution into ilocs and rewrites special
forms into tree-code, and pscm's interpreter does neither.

Five attempts to add the iloc half, all measured on a 2000000-iteration loop
(baseline 1.01s):

1. **Cache the entry pointer on the AST node, keyed by environment.** Zero hits
   in 8000000 call heads: every call allocates a fresh `SCM_Environment`, so the
   environment never repeats and the key never matches.

2. **Cache `(depth, index)` -- frame hops and binding ordinal -- and walk to it.**
   This is what Guile's iloc actually stores, and it does hit: 75% of lookups.
   It was still slower (2.43s against 1.01s), because walking the chain by
   position costs about what comparing names costs, plus a parent hop on every
   level.

3. **Cache on the symbol instead of the node.** Symbols are interned and shared
   across all call sites, so one site's cached frame poisons another's.

4. **Lower the environment index threshold from 12 to 1** so small frames get the
   hash index too: 1.07s, no gain -- a two-entry linear scan is cheaper than
   hashing, and building the index costs more than it saves.

5. **Cache only the call head** (`(f a b)` resolving `f`): subsumed by (1); the
   environment changes every call.

The conclusion is structural: **an AST-walking interpreter whose environment is a
consed chain cannot win here by caching positions in that chain.** Guile's iloc
works because Guile's environment layout makes frame indexing cheap; pscm's
allocation of a fresh environment per call defeats pointer-keyed caching and makes
position-walking a wash.

The options that would actually move the interpreter are the ones already ruled
out on cost: immediate integers (representation change), or stack-allocated
frames reused across calls (interacts with continuations, needs the collector to
agree). Neither was attempted.

Which makes the compiler the lever that matters: any procedure the compiler
refuses falls back to the 4-6x-slower path, so widening coverage -- `map`,
`for-each`, `call/cc` -- is worth more than any interpreter micro-optimisation
tried here.

### Where the interpreter's time actually goes

Sampling a 50000000-iteration loop under `PSCM_NO_BYTECODE=1`:

    eval_with_env                        416
    run_gc / gc_alloc / memset /
    push_if_unmarked                     697   (GC, summed)
    scm_env_search_entry                 199   (name lookup)
    strcmp                               145

Two findings, both measured, neither an optimisation:

**`strcmp` in the call path (145 samples).** Every call of a builtin *value* ran
up to five `strcmp`s to test whether it was actually `apply`, `map`,
`map-in-order` or `call/cc`. Replacing them with interned-symbol pointer
comparisons (symbols are interned, so the name pointer identifies the function)
was correct -- `apply`, `map` and `call/cc` behave identically, checked against
Guile -- but measured 1.08s against the 1.01s baseline: no gain. The saves are
real but too small to see against everything else happening per call. Reverted.

**GC is 697 samples, the largest single block, but its ceiling is small.** Raising
the collection threshold from 8MB to 128MB took the interpreter from 1.01s to
0.90s -- so collection costs about 11% of the run. Guile does the same loop in
0.27s. Even if collection were free, the interpreter would be 3.3x slower, not
1.05x.

Together with the five lookup-cache designs measured previously, that closes the
obvious set: the interpreter's 4-6x deficit is spread across interpretation
itself -- per-node dispatch, per-call environment allocation, boxing -- and not
concentrated anywhere a cache or a threshold can remove it. Closing it means
changing what a call costs (stack frames, immediate integers), which is the work
already judged not worth its risk, or not interpreting the code at all, which is
what the compiler does.

### The interpreter's real cost is allocation, not lookup

Counting `gc_alloc` calls (100000-iteration loop under `PSCM_NO_BYTECODE=1`):

    1501359 allocations in total, i.e. about 15 per iteration
      SCM   700531   (7 per iteration)
      LIST  700286   (7 per iteration)

A loop that does nothing but `if (= i 0) ... (loop (- i 1) acc)` allocates
fourteen objects per iteration -- more than seven times what the bytecode path
does, which allocates nothing for this loop now that small integers are shared.
Sampling attributes the allocation to `run_gc` itself (sweep_env reached from
gc_alloc), so the cost is the collector's, driven by that volume.

**That is the answer to why the interpreter trails Guile.** Not lookup caching
(measured five ways, no gain) and not form dispatch (ordering the chain did
help, 43%). Allocation volume: every evaluation boxes results, and the collector
sweeps them.

Measured ceiling for collector tuning, with output verified this time
(the first attempt at 256MB produced 0.13s because the process was dying):

    8MB threshold (current)   1.01s   27.5 MB
    32MB threshold            0.93s   63.4 MB

8% faster for 2.3x the memory. Not adopted: the trade is poor for a runtime
meant to be embedded, and 8% does not change the 5x gap.

The way to remove the allocation is to stop allocating per evaluation -- stack
frames reused across calls and unboxed numbers -- which is the structural work
already ruled out on risk grounds.

### Second attempt at heap-allocated environment nodes: works, then fails ASan

Done as a single pass this time -- allocation, tag, trace, sweep, and the
`g_env` root scan changed together -- the change *worked*:

    workload      before   after
    base2          1.01    0.93
    chain          2.00    1.82
    pureif         1.53    1.45

and ctest passed 62/62. Then `tools/run_asan.sh` reported one failure in
`test/base/tail_calls.scm`, a heap-buffer-overflow in
`mark_if_valid_block` reached from `scan_conservative_roots`. A/B confirmed the
change caused it: 0 reports before, 1 after. Two attempts to mark the nodes
through the existing safe helper (`trace_ptr`) did not clear it.

Reverted under the rule set before starting: ASan is the gate, and a failing gate
means the whole change goes. The tree is back to 1.01s / 2.00s / 1.53s with
ASan clean and 62/62.

What is now established: the optimisation is real (8-9% on the interpreter) and
the failing case is specific (`tail_calls.scm`, the same case that produced the
earlier crash, which is a long accumulating tail recursion deep into collection).
Whoever picks this up should start there with ASan, rather than from the
allocation question again.

### The ASan failure had a real cause: the check used the wrong address

Diagnosing why heap-allocated environment nodes failed ASan found the defect, and
it has nothing to do with environment nodes.

`mark_if_valid_block` receives a candidate *payload* address and rejects it
against the heap. It then subtracts `GC_HEADER_SIZE` to reach the block header
and reads `gc_magic` from there. Those are two different addresses, and the check
only covered the first. Instrumenting the branch that reaches the read printed:

    cptr=0x107d08000   block=0x107d07ff0   (region ends at 0x107d04800 + 32KB)

The payload address was inside the heap envelope, so it passed; its header was
not, so the read went past the end of the region. That is the
heap-buffer-overflow ASan reported, and the reason it appeared only under a
particular stack layout -- whether some stack word happened to be an address a
few bytes below a region boundary.

The fix is to bounds-check the header address (`cptr - GC_HEADER_SIZE`) rather
than the payload address. It cleared the ASan report.

**But the naive form was too slow.** Doing the segment check by walking the
segment list for every candidate took a collection to three times its previous
cost (base2 1.01s -> 2.53s), because a conservative scan tests every word of the
stack. Caching the region bounds in two globals and comparing against them
instead should fix that; my attempt to do so by tracking `[lowest start, highest
start+size]` then crashed with SIGSEGV before evaluating any Scheme, and I did
not find out why before reverting.

So the state is: the ASan cause is understood and a working fix exists, but it
needs a cheap bounds representation. Both the environment-node change and this
fix are reverted; the tree is at 1.01/2.00/1.53s, ASan clean, 62/62.

Nothing here suggests the optimisation is unsound -- only that the collector's
bounds checking has been wrong in two separate places (envelope vs segment in
6e93264, payload vs header here), and each was found by instrumenting the exact
branch rather than by reasoning about it.

### Both landed: the bounds fix, then the environment nodes

Two commits, in this order, and the order mattered.

**6421430 -- the header, not the candidate.** The conservative scan rejected a
candidate against the heap and then read a block header GC_HEADER_SIZE *before*
that address, checking only the first. Instrumenting the branch showed a
candidate passing at `cptr=0x107d08000` whose header `0x107d07ff0` was past the
region's end. That was the heap-buffer-overflow ASan had reported in three
separate rounds, and why it depended on stack layout. The header address is now
what gets checked, against cached bounds rather than a segment walk (the walk was
correct but tripled collection time). The bounds were initially all zero because
`gc_init()` creates the first segment on its own path, bypassing the growth code
that set them -- found by cross-checking cached bounds against the walk per
candidate, 66k mismatches with `floor=0x0`.

**3b665bb -- environment bindings in the collector.** With the scan no longer
reading out of bounds, the change that had failed ASan twice went in unchanged in
substance:

    plain loop        1.01 -> 0.89
    cond-heavy loop   1.98 -> 1.79
    if-heavy loop     1.52 -> 1.39

ASan 107/107, ctest 62/62, bytecode path unchanged.

The lesson worth keeping: for three rounds the ASan failure was attributed to the
environment-node change, which is where it *appeared*. It was actually an older
bounds bug on a completely different line, and it had been reported and silenced
once before (517f452). An instrumented print of the exact branch found it in one
step, after several rounds of reasoning about it had not.

### Where the interpreter's allocations actually go now

Counted `gc_alloc` by tag, subtracting a one-off baseline (an empty program
allocates 67074 times, 65536 of which is the small-integer table being built):

    100 iterations of (loop (- i 1) acc)
      67074 baseline
      68753 total          -> 1679 for the run, ~17 per iteration

Instrumenting `scm_env_insert` showed which symbols are actually inserted:
exactly `i` and `acc` per call, 2 nodes -- one per parameter. The rest of the
`ENV_NODE` count is the 243 global bindings inserted at start-up.

So the shape is already minimal, one frame and one node per parameter:

    1 SCM_Environment per call
    + 1 binding node per parameter
    + boxed numbers for each arithmetic result

**Two candidate optimisations measured and rejected this round:**

*Environment reuse.* A pool would remove the one frame per call, but
`SCM_Continuation` holds `saved_env`, so an environment outlives its call when a
continuation captures it. Reuse needs to know when that has happened, which is
the same lifetime problem that ruled out stack frames.

*Skipping the payload memset for environments.* `gc_alloc` zeroes each frame; the
fields `make_env` then sets are partly redundant with that. Dropping the zeroing
crashed immediately (empty output on the chain workload), so it is load-bearing --
the frame's binding list and hash index rely on starting empty.

*Also tried:* removing the three redundant assignments in `make_env` on the
theory that `gc_alloc` already zeroed them. Crashed on the chain workload too,
which means something does depend on `dummy.data` being written explicitly.
Reverted; the tree is unchanged this round.

### Fixed: the intermittent crash was the stack scan running past the mapped stack

`0efa878`. The scan bounded itself with `pthread_get_stackaddr_np()`, which on
macOS returns the top of the stack *reservation*, not the end of what is mapped:
the pages just below it are unbacked until the stack grows into them, and
reading there faults. `main()` already records a marker inside a frame that is
certainly mapped, so the scan now stops there.

Found by clamping the scanned range and re-measuring rather than by reasoning:
2 MB below the current frame gave 0 crashes in 60 runs, the full 3.25 MB range
gave 7 in 60, which put the unbacked pages in the last ~30 KB.

    base2 / chain / pureif   0 crashes in 100 runs each
    ctest 62/62              three consecutive runs
    ASan 107/107

This is why it hid for so long: ASan never reported it, because the sanitiser's
own stack layout hides it, and the `no_sanitize` attributes on this scan meant a
build with those disabled reported a read of a 1-byte local instead -- the wrong
thing, though pointing at the right function.

### History: a pre-existing intermittent crash in the collector

Measuring GC parameters turned up something more important than the measurement:
the interpreter crashes in roughly 1 run in 10, in `run_gc` reached from
`gc_alloc` during `(- i 1)`:

    Stack trace (signal 11)
    #0: base2.scm:1:44  (- i 1)

Bisected by commit: 6 crashes in 30 runs at `3b665bb~1` (before the
environment-node change) and 2 in 30 at the current tree. It is not a regression
from the work in rounds 8-9; it predates them.

It is not confined to the interpreter either: the same workload crashes under
bytecode too, about 2 runs in 20.

What is known so far:

  * it happens inside `scan_conservative_roots` -- progress prints show
    "mark start" / "scan roots" and then nothing
  * ASan does not report it (0 reports in 30 runs of the same script), so the
    layout change ASan introduces hides it, which is the signature of a
    conservative-scan problem rather than a plain heap misuse
  * a first hypothesis -- that `gc_new()` inside the small-integer table build
    can collect while the table is half-built and not yet registered, leaving
    dangling slots -- was tested by publishing the table incrementally and made
    no difference (5/30 before, 5/30 after)

This matters beyond performance: `ctest` reports 62/62 most of the time and
occasionally 61/62, which is this crash, not a test problem. Any claim that the
suite is green should be read with that in mind.

Not fixed this round. Recording the bisect and the ruling-out so the next attempt
starts from `scan_conservative_roots` on a bytecode workload, where ASan can be
made to fire by disabling the conservative scan's escape hatch.

### The shared integer table was too large

The 65536-entry table exists so a counting loop does not allocate a number per
iteration, but its size cuts both ways: 65536 boxed SCMs are about 2 MB of live
data and every collection walks all of it -- live bytes measured at a steady 3.2 MB,
so the table was most of it. Shrinking to 1024 entries is faster everywhere:

    workload                  65536    1024
    2000000-iteration loop     0.91    0.85
    cond-heavy loop            1.81    1.69
    if-heavy loop              1.39    1.23
    small-integer-heavy loop   1.10    0.90

The last row rules out a trade: `(modulo i 100)` produces values below 1024, so
the smaller table both shrinks the live set and misses nothing. For loops where
the counter runs to millions neither table covers it, so what is being measured
there is the live-set reduction alone -- 6-11%.

Also re-measured, and rejected again: raising the collection threshold to 96 MB
gives 9-10% (0.91 -> 0.83) at 5.4x the memory (24.8 MB -> 133.9 MB). The
threshold was already set at 8 MB in an earlier round for the same reason.

This round also re-established the baseline after 0efa878 fixed the crash: the
interpreter is at 0.85/1.69/1.23 against Guile's 0.18/0.38/0.30, so 4.7-5.0x
behind. The measurements taken before that fix were on a binary that failed
roughly one run in ten, which makes them worth re-taking; the numbers above are
post-fix.

### Round 13: three reductions measured, none helped

Baseline after 996625c, median of five runs: base2 0.80, pureif 1.20. Repeat
runs of the same binary span 0.80-0.82 (2.5%), so a change below about 3% is not
measurable here and the results below are not noise-limited.

**Inlining the payload zeroing.** `gc_alloc` calls `memset` on 16-128 byte
objects, so the call overhead could plausibly outweigh the work. Replacing it with
a word loop: base2 0.85 -> 0.83, pureif 1.23 -> 1.30. Within noise on one
workload and worse on the other. Reverted -- the standard library's version is at
least as good, presumably because it is vectorised for exactly these sizes.

**Disabling the evaluation-stack tracking.** A comment in `error.cc` records that
disabling it entirely was worth 33% of fib(25), which made the remaining call
overhead look worth attacking. Measuring it now, with the tracking compiled out
entirely: base2 0.92 against 0.82, pureif unchanged. Slower, not faster.

That comment is from when the frames were malloc'd per evaluation; pooling them
later removed most of the cost, and the note was never revisited. Worth recording
because it is the kind of stale measurement that sends the next reader chasing a
33% that no longer exists.

**Shrinking the environment object** (72 bytes: inline dummy entry plus three
hash-index fields). The indexing fields are in use and the entry is inline by
design; nothing could be removed without changing what lookup does. Not attempted
beyond inspecting the layout.

Net for the round: no code change.

### Where the interpreter's remaining time goes: the heap is 99% garbage

Measuring the lower bound made the target concrete. For a 200000-iteration loop:

    with collection      0.06s
    without collection   0.01s     (Guile: 0.02s)

So the interpreter's work itself is already faster than Guile here, and
collection is the whole of the 3x. It is not a small inefficiency to shave.

Nineteen collections happen in that run, and the heap state at each of them is:

    used=10159 KB   live=117 KB

98.9% of the space every sweep walks is garbage. `sweep_phase` visits every block
from a segment's start to its bump pointer, and bump is never rewound, so the
scanned region only grows while the live set stays at a few hundred KB.

**Attempted and reverted:** rewinding each segment's bump to the end of its
surviving blocks. This is what a normal mark-sweep does, but here the sweep has
already linked the dead blocks onto per-bucket free lists, so moving bump back over
them hands the allocator memory that is simultaneously on a free list. It crashed
immediately (`symbol 'i' not found`).

The correct fix needs the two reclamation paths not to overlap: either rewind bump
and rebuild the free lists only from the region below the new bump, or stop using
bump as the end of the scanned region and track the high-water mark of live
blocks separately. Both are changes to the collector's core invariants rather
than to a parameter, and the earlier rounds show that this collector punishes
those attempts with memory errors that ASan hides.

Lowering the collection threshold does not help: 1 MB / 2 MB / 4 MB give
0.09 / 0.07 / 0.06s against 0.06s at 8 MB for this workload, because the scanned
region is `bump` either way.

### Correction: collection is 21% of the run, not 83%

The previous entry concluded that the interpreter's work is already faster than
Guile and that collection is "the whole of the 3x". That was wrong, and the
error was in the lower-bound measurement it rested on: the no-GC build was
compared at 1/10 the iteration count of the normal build, and its 0.01s was time
to die of exhaustion, not time to compute.

Measuring collection directly with a timer inside `run_gc`:

    200000-iteration loop     18 collections, 12.7 ms of a 60 ms run

So collection is ~21%, and even removing it entirely would leave ~47 ms against
Guile's 20 ms -- still 2.35x behind. The interpreter's own loop is the larger
share.

Also corrected by measurement: the dead blocks *are* mostly at the tail (8 MB of
10 MB), so rewinding bump is the right idea, but rewinding the first segment
changed nothing (0.80s against 0.78) because `g_current_seg` points at the second
segment and never returns to the space that was freed. A version that rewinds and
then rebuilds the free lists crashed (`symbol 'i' not found`).

Both are reverted; the tree is unchanged this round.

### The strcmp that mattered was on the vararg path

Round 2 converted the special-form tests in `eval.cc` to interned pointer
comparisons and measured no gain. That was the wrong call site. Sampling with
strcmp grouped found it under `eval_with_func`, at 252 of ~2800 samples: that
function re-tests the builtin's name for `apply`, `map` and `map-in-order` -- as
an internal-error guard -- with three strcmp's.

It matters because `=` is registered as a vararg builtin, so every iteration of a
loop testing `(= i 0)` paid all three:

    workload        before   after
    (= i 0) loop     0.06    0.05
    cond-heavy       1.58    1.54
    if-heavy         1.21    1.20
    plain loop       0.78    0.78

Worth recording as a pattern: "replacing strcmp with pointer comparison measured
no gain" was true of one call site and false of another, and only sampling the
function that actually contains the hot one can tell them apart.

### The same defect existed three times

The strcmp pattern of round 16 was not one call site but three, in
`function.cc`, `eval.cc` and `apply.cc` -- each testing a builtin's name against
literals to dispatch apply / map / map-in-order / call/cc, which are handled
specially and should never reach those points.

Fixing one at a time measured:

    site            workload            before   after
    function.cc     (= i 0) loop         0.06    0.05
    eval.cc         plain loop           0.78    0.71
    eval.cc         cond-heavy           1.54    1.44
    eval.cc         if-heavy             1.20    1.10
    apply.cc        200000 applies       0.13    0.12

Round 2 converted the `eval.cc` copy and reported no gain; round 16 converted the
`function.cc` copy and found one. The lesson is not "pointer comparison is
faster" -- round 2 measured that it was not, for the site it changed -- but that a
defect duplicated across call sites has to be found by sampling which one is hot,
not by reasoning about which file looks important.

No strcmp against a builtin spelling remains on a call path. The one in
`throw.cc` compares two runtime symbols, where pointer comparison would not be
equivalent.

### Inlining push/pop_eval_stack: measured, no gain

Sampling after the strcmp fixes put `push_eval_stack` and `pop_eval_stack` at 135
of ~3000 samples, so they looked like pure call overhead worth inlining -- both
bodies are a few pointer moves behind one predictable branch, and they are called
twice per expression evaluated.

Moving them into the header (exposing the frame pool through public globals) gave
a reading that looked like a 5% win on `pureif`. Taking medians of five runs with
and without the change:

    workload     inlined   original
    base2          0.73      0.72
    pureif         1.10      1.08
    chain          1.43      1.42

No gain; the first reading was noise. Reverted, and it is just as well -- the
inlined version had to publish two internal counters through the header, which is
a worse interface for no speed.

The general lesson from rounds 16-18 stands: sampling tells you where the samples
are, not whether removing them is measurable.

### scm_env_search_entry: recursion to iteration

After the strcmp fixes, sampling left `scm_env_search_entry` at 297 of ~3000
samples -- the largest non-collector item. It was a tail-recursive function
called once per frame per lookup, which for a name bound outside the local frame
means once per level, and the compiler could not merge the calls because the
indexed and unindexed paths returned separately.

    workload        before   after
    plain loop       0.72    0.70
    if-heavy         1.08    1.03
    cond-heavy       1.42    1.39

Small but consistent across three workloads and reproduced on medians of five.

One thing tried and reverted in the same round: inlining `push_eval_stack` and
`pop_eval_stack`, which sampling also flagged (135 samples). Medians with and
without were 0.73/1.10/1.43 against 0.72/1.08/1.42 -- no gain.

### Round 19: gc_alloc fast path measured slower; and a note on how much is measurable

Three things tried, none adopted.

**A fast path in `gc_alloc` for small objects** (an SCM is 24 bytes and goes to
the 32-byte class, and gc_alloc was the largest non-collector item). Written out
ahead of the generic bucket lookup: base2 0.73 against 0.71, pureif 1.05 against
1.03, chain 1.41 against 1.39. Slightly slower on all three -- the compiler
already handles this shape well, and duplicating the initialisation added code to
a function called for every object. Reverted.

**Skipping the payload memset** was ruled out in round 9 and re-checked here: the
constructors do not all set every field (`make_int` leaves `source_loc` unset), so
the zeroing is load-bearing. Not re-attempted.

**`bind_procedure_args`** was inspected for a repeated list walk: the
`penultimate_param` walk only runs when a rest parameter is present, and only 54
samples landed there, so there is nothing to win.

Repeat runs of one binary span about 4% (base2 0.72-0.78, pureif 1.05-1.11 over
15 runs), so the 2-3% an item like this would move is below the floor. Medians of
nine:

    pscm   0.69 / 1.40 / 1.04
    guile  0.17 / 0.37 / 0.29

4.1x / 3.8x / 3.6x behind.

### A real 31% gap between = and eq?, and two failed ways to close it

Measuring the same loop with different predicates found a large difference:

    (if (= i 0)   ...)    0.71
    (if (eq? i 0) ...)    0.49

`=` is registered as a vararg builtin (`scm_define_vararg_function`), `eq?` as a
fixed two-argument one, and `-` is vararg as well -- so both of the operations a
counting loop performs most go through the generic vararg path, which receives an
argument list, while `+` and `*` are registered generic and fold directly.

Two attempts to close it, both measured worse:

  - a two-argument fast path in `eval_with_func` dispatching vararg builtins
    straight to `scm_c_minus_number`/`scm_c_eq_number` when exactly two arguments
    are present: base2 0.72 against 0.69, pureif 1.06 against 1.04, chain 1.42
    against 1.40. The extra tests cost more than the list handling they avoid.
  - dropping the evaluation-stack tracking to measure its ceiling: base2 unchanged,
    pureif 1.03 against 1.04, chain 1.33 against 1.40 -- a real 5% on one
    workload but it costs the error backtraces, so not worth it on those terms.

Both reverted. The gap is real and unexplained; closing it needs `=` and `-` to
take the same shape as `+` and `*` at the point where the operator is resolved,
not another branch inside the call.

Follow-up: the "take the same shape as + and *" idea does not work for these two.
`scm_define_generic_function` implements a left fold starting from an initial
value -- `(op (op init a) b)` -- which is right for `+` and `*` but wrong for
`-` (which is also unary negation) and for `=` (which is a chain over any number
of arguments). Converting them would silently change meanings like `(- 10 3)`
into `(- (- 0 10) 3)`.

So the gap stays open, and closing it means giving the *interpreter* a direct
path for the common two-argument arithmetic builtins -- resolved when the operator
is compiled rather than tested per call. That is what the bytecode compiler
already does (`CallGeneric2`, `CallBuiltin`), which is consistent with the
bytecode path being faster than the interpreter on every workload measured.

### The = / eq? gap is not the call mechanism

Tried the direct-path idea properly: a third registration form
(`scm_define_vararg_binary_function`) that keeps the vararg entry point but also
records a two-argument one, with `eval_with_func` taking the direct call when it
sees exactly two arguments. The decision is made once at definition time, so no
name test happens per call.

It measured no better: base2 0.73 against 0.72, pureif 1.12 against 1.09, chain
1.46 against 1.45. Reverted.

That rules out the interesting explanations. The vararg path does not build a
list -- it passes `l->next`, which already exists -- so there was never list
construction to remove. Wrapping each operator in a user procedure also closes the
gap (0.75 for `=` against 0.72 for `eq?`, versus 0.69 against 0.49 when called
directly), which means the difference is in how the two are reached from the
evaluator, not in the arithmetic or the argument handling.

Both modes show it: bytecode 0.10 against 0.07, interpreter 0.69 against 0.49.

The gap is real and stays unexplained at the level of what I tried. What is known
is that it is not the vararg list interface.

### Correction: the "= is 31-44% slower than eq?" gap does not exist

That number came from comparing two different scripts:

    base2.scm   (if (= i 0)    acc   (loop (- i 1) (+ acc 1)))    0.74
    eqv.scm     (if (eq? i 0)  acc   (loop (- i 1) acc))          0.50

The second one does not add `(+ acc 1)` on each iteration. The gap was the
addition, not the predicate. Comparing the two predicates in the *same* loop:

    (=   i 0)   0.74
    (eq? i 0)   0.70
    (<   i 0)   0.74

5.7%, which is about the measurement floor. Both predicates are evaluated the
same number of times (7015 for 1000 iterations either way), and profiling the two
shows nearly identical distributions.

Rounds 19-21 each spent a round trying to close a gap that was never there: a
two-argument fast path in eval_with_func, dropping eval-stack tracking, and a
third registration form recording a direct binary entry point. All three measured
no gain, which is what should be expected when the premise is wrong -- and none of
the three re-measured the premise. The lesson is to check that a measured
difference survives a controlled comparison before optimising against it.

### What a single evaluation costs, measured by counting not guessing

A minimal loop, `(define (loop i) (if (= i 0) 0 (loop (- i 1))))`:

    2000000 iterations    pscm 0.49s    guile 0.13s
    evaluations           6014 per 1000 iterations  (6.0 per iteration)
    env searches          5005 per 1000 iterations  (5.0 per iteration)
    chain steps           6268 per 1000             (1.25 per search)

So each iteration is 6 evaluations and 5 lookups, and the lookups are nearly
free -- an average of 1.25 frames. The cost is in `eval_with_env` itself, not in
the name resolution the earlier rounds kept attacking.

Collection, timed from inside `run_gc` on the same loop: 166 collections, 100.7 ms
of a 490 ms run, so 21% -- the same figure round 15 arrived at. The 66% that a
sample profile suggests for collection is misleading, because `gc_alloc`'s own
branches are attributed to it.

**The one measurable item: `push_eval_stack`/`pop_eval_stack`, worth 3-5%.**
Compiling them out entirely:

    workload   with   without
    base2      0.69   0.67
    pureif     1.03   1.00
    chain      1.40   1.33

Not adopted, because it removes the evaluation backtraces that every error message
prints -- the "Evaluation call stack" section. That is a product decision rather
than an optimisation, so it is recorded rather than taken.

If those backtraces are worth less than 3-5%, the change is a two-line conditional
around the push and the pop.

### Follow-up: the push/pop cost is not where it looked, and is not uniform

Counting what `push_eval_stack` actually does, on a loop with 6014 evaluations:

    calls 6014    with source_loc 0    frames pushed 0

Every call returned at the first test. So the function's whole contribution on
this workload is one call plus one pointer comparison -- which means the fix is to
make the common case cheaper, not to remove the tracking.

Two attempts, both no gain:

  * moving the `source_loc` guard to the call site so the callee is not entered:
    0.69/1.41/1.07 against 0.70/1.39/1.05 -- the compiler had already inlined the
    check.
  * not maintaining `g_current_eval_context` (written twice per evaluation, read
    only when an error is formatted): 0.69/1.39/0.47 against 0.70/1.39/0.49.

Re-measuring the complete removal across three workloads also softens last
round's claim: 0.69/1.33/0.46 against 0.70/1.39/0.49 -- a real 4-6% on two of the
three and nothing on the first. Last round reported "3-5% on all three", which the
second measurement does not support.

So: the tracking is cheap on the common path already, the remaining cost is spread
rather than concentrated, and the trade against error backtraces is worth even less
than the previous entry suggested.

### A functional bug found while building a realistic workload

Building an SICP-style benchmark (fold / higher-order helpers) turned up a
failure that has nothing to do with performance:

    (define (apply1 f a) (f a))
    (define (round) (apply1 (lambda (x) (+ x 1)) 2))
    (display (round))

    pscm   ERROR: Wrong number of arguments to ~A
    guile  3

The same call at top level works:

    (define (apply1 f a) (f a))
    (display (apply1 (lambda (x) (+ x 1)) 2))      -> 3

So passing a procedure as an argument and calling it inside a procedure body
fails, while doing it at top level succeeds. It is not specific to builtins:
`+`, `car` and a literal `lambda` all fail the same way, and it reproduces with
`PSCM_NO_BYTECODE=1` as well, so it is not the compiler reaching a wrong callee.

Not diagnosed further this round -- it needs its own investigation, and it is the
kind of thing that matters more than any of the percentages above. A program that
uses higher-order functions inside procedures is exactly what an interpreter for
TeXmacs has to run.

Every benchmark in this file uses top-level or directly-called procedures, which
is why 23 rounds of measurement did not hit it.

### Correction: the "higher-order call inside a procedure" bug was my test script

Last round's reproduction used the name `round`:

    (define (apply1 f a) (f a))
    (define (round) (apply1 (lambda (x) (+ x 1)) 2))
    (display (round))

`round` is a numeric builtin (`scm_define_function("round", 1, ...)`), so this was
never a higher-order-call problem -- the name resolves to the builtin, and calling
it with no arguments is the arity error that was reported. Renaming it:

    (define (my-round) (apply1 (lambda (x) (+ x 1)) 2))   ->  3, same as Guile

So the claim "passing a procedure as an argument and calling it inside a procedure
body fails" is wrong, and I should have checked whether the name was already bound
before concluding anything about higher-order calls.

**But it exposed a real defect underneath**, which the same test makes visible:

    (define (car x) 'mine)
    (display (car (list 1 2)))
      pscm  1        (the builtin)
      guile mine

    (define (round x) 'shadowed)
    (display (round 3.7))
      pscm  4.0      (the builtin)
      guile shadowed

A top-level `define` cannot override a builtin. `g_env` is not updated: the define
path checks `env->parent`, and at top level that is false, so it should take the
branch that updates an existing `g_env` entry -- but the entry still holds the
builtin afterwards, so the lookup that fills `env` for a top-level form must not be
handing `g_env` itself. Not diagnosed further this round.

### The builtin-override defect: cause found, fix blocked by the compiler's callee cache

Where the redefinition is lost: `eval_define`'s `(define (name args) ...)` branch
writes only to the current module's obarray via `module_bind`. Lookups resolve
`g_env` before the module, so a builtin in `g_env` keeps winning:

    (define (car x) 'mine)   (car (list 1 2))     pscm 1     guile mine
    (define (round x) 'shadowed)  (round 3.7)     pscm 4.0   guile shadowed

Binding into an existing `g_env` entry instead does fix both cases -- measured --
but it fails ASan:

    test/sicp/ch1_tests.scm   stack-buffer-overflow in bytecode_run

A/B says the change causes it (0 reports before, 1 after). The reason is the
compiler: `BytecodeFunction` caches `SCM_Procedure *procs[]` and
`free_callee[]` for the procedures a call site targets, and those pointers are
recorded when the caller is compiled. Redefining a name in `g_env` gives it a new
procedure object while every caller still holds the old one. The interpreter
re-resolves by name each time; the compiler does not.

So the two-part fix is: bind the redefinition into `g_env` **and** invalidate the
compiled callers -- or make `CallProc` verify the callee. Neither is a one-line
change, and the second touches the compiler's hottest path. Reverted rather than
landed half-done; the defect is real and is recorded here with its cause.

### Landed: the frame read is now bounded (the override fix needs it too)

Trying to let a top-level `define` replace a builtin turned up a separate defect
first. The push sites all check `depth + 1 >= MAX_VM_FRAMES`; the per-instruction
read of `frames[depth]` did not. The interpreted fallback re-enters the VM, so a
path can arrive at `depth == MAX_VM_FRAMES` with the push checks already passed,
and then read one frame past the array. ASan names the offset exactly: 1147160 in
a frame holding `VmFrame frames[4096]`, and 4097 × 280 bytes is that offset.

Fixed on its own (50f240f): ctest 62/62, ASan 107/107, timings unchanged.

The override fix is *not* in. Binding the redefinition into `g_env` does make
`(define (car x) 'mine)` take effect -- measured -- but with the read guard in
place it then trips a **write** one frame later. So the two overflows are related
and need to be handled together; landing the read guard alone is what this round
has evidence for.

Also tried and reverted this round: a binding-generation counter in
`BytecodeFunction` that made compiled callers fall back when anything was
redefined. It fixed the override case too, but every call then returned
`kBytecodeTooDeep`, the interpreter re-entered the VM, and recursion exhausted the
C stack in `ch1_tests`.

### The base of the "write overflow" is a value-stack underflow, not a frame

Chasing the write that blocked the builtin-override fix, ASan's own description
of the frame settles where it is:

    [32, 1146912)        'frames'  (line 1212)
    [1147168, 3244320)   'stack'   (line 1213)
    access at 1147160  <== underflows 'stack'

1147160 is eight bytes *below* the start of `stack`, not inside or past `frames`.
So the write is `stack[sp - 1]` with `sp == 0`: the value stack underflows. That is
a pre-existing hazard in the VM, exposed by the override change making a code path
reach it -- the untouched tree is ASan-clean on the same test.

Three bounds that were genuinely missing and are now established as such:

  * the read of `frames[depth]` (fixed in 50f240f)
  * one `frames[depth + 1]` write in the tail-call path, the only push site with
    no check
  * `pending[i]` in the tail-call rebind, where `pending` is MAX_LOCALS long, the
    copy loop was guarded and the fill loop was not

Fixing those three does not clear the ASan report, because the actual fault is the
`sp` underflow above. All changes were reverted; the tree is at 62/62 and
ASan 107/107 with the read guard from 50f240f.

Next attempt should start by proving the `sp` underflow directly -- a guard on
`sp <= 0` before the pop in the affected instruction -- rather than by adding
more frame bounds.

### Landed: builtin override, and the pop guard that unblocked it (ae9c5cf)

    (define (car x) 'mine)          (car (list 1 2))   1     -> mine
    (define (round x) 'shadowed)    (round 3.7)        4.0   -> shadowed

Matching Guile 1.8.8, which allows both. The procedure branch of `eval_define`
now updates an existing `g_env` (or frame) entry instead of writing only to the
module obarray.

The `sp` underflow was real and is the thing the last three rounds circled: I had
been reading ASan's offset as "one frame past `frames`" when ASan was saying
"underflows `stack`" -- `stack` begins eight bytes after `frames` ends, so the two
are adjacent and the same address can be read either way. Instrumenting the pop
directly showed `prev_op=24` (`Op::Pop`) at `depth=0`, `sp=-1`; `Op::Pop`
decremented without a check.

Four bounds in total, all genuine:
  * read of `frames[depth]`                       (50f240f)
  * `frames[depth + 1]` in the tail-call path     (only unguarded push site)
  * fill loop over `pending[MAX_LOCALS]`          (copy loop was guarded)
  * `Op::Pop` on an empty operand stack           (this commit)

The lesson from 26-29: ASan's own words ("underflows 'stack'") were correct and
more precise than my reading of the offset; three rounds went into frame bounds
because I trusted the number over the description.

### Higher-order code with a builtin argument (693272d)

Writing realistic programs rather than micro-benchmarks found this in one round,
after several rounds of chasing 3% movements in hand-made loops:

    (define (c f) (f 5))    (c +)
      pscm bytecode      ERROR: call to a non-procedure
      pscm interpreted   5
      guile              5

`Op::CallValue` accepted procedures and continuations, not `SCM_Function`. Any
helper that is handed a builtin -- `fold`, `filter`, an `apply1` wrapper -- failed
under the vm, while the same code with a lambda worked, which is why no existing
test saw it.

The first fix handed the call back to the interpreter, which was correct but made
compiled code *slower than interpreted* on the workload that found it (1.04s vs
0.65s), because the fallback fired once per element. Calling the builtin from the
VM brings it to 0.11s:

    fold/filter workload, 400 rounds over 1500 elements
      pscm interpreted  0.66
      pscm bytecode     0.11
      guile 1.8.8       0.20

Same round, same file: `bytecode_dump`'s name table had lost seven entries, so the
dump was unreadable at exactly the moment it was needed to see the miscompiled
call.

The pattern worth keeping: the last two defects (builtin override, builtin passed
as a value) both came from writing plausible Scheme and comparing against Guile,
not from the benchmark suite.

### Redefining a top-level procedure (6f0d167)

    (define (f x) (* x 2))
    (define (use) (f 5))
    (use)                   ; 10
    (define (f x) (+ x 100))
    (use)                   ; guile 105, pscm 10

Two causes, and the first is why the previous round's override fix did not cover
this case:

  * the redefinition searched `g_env` and the caller's environment for an existing
    binding, but an earlier top-level `define` had put the name in the *current
    module's obarray*. Neither lookup found it, so a second procedure object was
    created. Builtins live in `g_env`, user procedures do not -- which is exactly
    the difference between the case that was fixed and the case that was not.
  * even with the binding replaced, compiled callers hold the old
    `BytecodeFunction` of the callee. `Op::CallProc` now compares it against the
    owning procedure's and falls back to name resolution when they differ.

Eleven realistic programs (let*/letrec, mutual recursion, message-dispatch
objects, apply, nested map, shadowing, deep recursion, macros, redefinition,
higher-order builtins) agree with Guile in both modes.

One of them is a reversal worth noting: for 2000-deep non-tail recursion pscm
returns the answer and Guile 1.8.8 reports "Stack overflow" -- pscm's frames live
in an array indexed by depth, not on the C stack.

### `do` shared one frame across iterations (ee3c6ce)

    (do ((i 0 (+ i 1))) ((= i 3) (reverse r))
      (set! r (cons (lambda () i) r)))
    ->  pscm (3 3 3)      guile (0 1 2)

`do` allocated a single environment for the whole loop and updated its bindings in
place, so every closure the body created shared one binding and saw the induction
variable's final value. Named let and plain recursion were already correct --
each call allocates a frame -- which is what narrowed it to `do`.

`update_do_variables` now builds a fresh frame carrying the old frame's bindings
plus the new values, and the loop moves to it, leaving the previous frame intact
for anything that captured it.

This is the fourth defect in four rounds found by writing plausible Scheme rather
than by benchmarking: builtin override (29), a builtin passed as a value failing
under the vm (30), a redefined procedure not reaching compiled callers (31), and
this. None of them would have shown up in a loop that measures nanoseconds per
iteration.

### Fixed: the `do`/`let` miscompile was `compile_seq` ending every sequence (b478318)

`compile_seq` emitted `Return` unconditionally and set the last form's tail flag
from position alone (`in_tail = (p->next == nullptr)`), ignoring where the sequence
itself sits. Every sequence therefore ended the function, so a `let` inside a `do`
body returned on the first iteration.

Round 33 patched four places and the generated code never changed, which was the
clue: only one `emit(Op::Return)` exists, and all four patches were downstream of
the decision it made. Reading that one function was what the previous round should
have done first.

The flag now comes from the caller, and three sites relied on the old behaviour:
the function body (a tail sequence), a `do` body (never), and a `do`'s result
expressions (only when the `do` is).

Also: a lambda in a `do` body is rejected. Loop variables live in local slots a
closure cannot address, so it saw one shared slot -- `(2 2 2)` where Guile gives
`(0 1 2)`. The interpreter allocates a frame per iteration, so those `do`s stay
interpreted.

### History: `do` body containing `let` returned from inside the loop

    (define (f)
      (let ((r '()))
        (do ((i 0 (+ i 1))) ((= i 3) (reverse r))
          (let ((j i)) (set! r (cons j r))))))
    (f)

    interpreter   (0 1 2)
    bytecode      #<none>

The same program with `(set! r (cons i r))` -- no inner `let` -- works, and
`let*` works, so it is the `let` form specifically. The dump shows why:

    ...
    16 SetLocal        0        ; set! r
    17 Const           3        ; scm_none(), set!'s value
    18 Return          0        <-- ends the function here
    19 Pop
    20 ...                      ; step, Jump back to 4

An inner `let` in a non-tail position is compiling its final form with Return, so
the loop exits on the first iteration and the `do`'s value is never produced. The
tail flag reaches `compile_seq`, which unconditionally marks the last form as
tail: `in_tail = (p->next == nullptr)`.

Not fixed this round. Four places were tried -- resetting `in_tail` around the
`do` body, a `compile_seq_body(body, tail)` wrapper, propagating `in_tail` inside
`compile_seq`, and making the `let` pass its own tail flag through -- and the
generated code did not change, which suggests the Return is emitted by something
upstream of all four. That needs a proper read of the compile path rather than
another patch.

Diagnostic worth keeping: the interpreter is correct here and the compiler is not,
so `PSCM_NO_BYTECODE=1` is a usable oracle for this whole class.

### Fixed: `and`/`or` popped the previous operand (74ffbf9)

    (define (f n) (list (or n 1) (and n 2)))   -> SIGSEGV, ASan: read below stack
    interpreter                                -> (5 2)

`JumpIfFalseRepush` / `JumpIfTrueRepush` already pop the operand on the path that
continues to the next form and re-push it on the path that jumps. Both `and` and
`or` emitted an extra `Pop` after them, so the continuing path popped twice and
discarded whatever was underneath -- here the result of `(or n 1)`. Tracing the
operand stack per instruction made it unambiguous:

    JumpIfFalseRepush  sp 2 -> 1     consumed n
    Pop                sp 1 -> 0     consumed (or n 1)   <-- the bug
    Const              sp 0 -> 1
    CallVararg 2       sp 1          one operand for a two-operand call

The reverse order worked because the surplus Pop ate nothing needed later, and two
`or`s worked for the same reason -- which is why it took a specific pair to show.

Round 35 spent the whole round on this and reported an empty-stack guard on the
repush handlers as having no effect. That was correct: the handlers were fine, and
the bug was the instruction after them. Per-instruction operand-stack tracing is
what settled it, and is the technique to reach for first next time.

### History: `(list (or n 1) (and n 2))` read below the value stack

    (define (f n) (list (or n 1) (and n 2)))
    (display (f 5))

    bytecode     SIGSEGV in print_ast, ASan: "READ of size 8" at 1147160,
                 which underflows `stack` (eight bytes before the array)
    interpreter  (5 2)

The reverse order works, two `or`s work, and `(list (or n 1) 2)` works, so it is
the `or` followed by `and` pair. The generated code looks right:

    0 LocalRef 0            ; n
    1 JumpIfTrueRepush 4    ; or: keep n if truthy
    2 Pop
    3 Const 0               ; 1
    4 LocalRef 0            ; n
    5 JumpIfFalseRepush 8   ; and: keep n if falsy
    6 Pop
    7 Const 1               ; 2
    8 CallVararg 2          ; (list ...)
    9 Return

so the fault is in the execution of one of these, not in what was emitted. Both
repush handlers were given an empty-stack guard this round and it changed nothing:
instrumenting them shows `sp = 1` at the point they run, which is correct.

Not diagnosed further. Recorded because `Op::Pop` had the same symptom (round 29)
and was a genuine bug, so this is likely a third read below the operand stack
rather than a compiler problem -- but the guard that fixed Pop does not cover it,
which means the access is somewhere a plain `sp < 0` check does not see.

### display ignored its mode for list elements (53c2d02)

    (display (list #\a))      pscm (#\a)     guile (a)
    (display (list "a"))      pscm ("a")     guile (a)

`print_ast` passed `write_mode` down to every value it printed except pairs: that
branch called `_print_list(l, false, true, ctx)` with write mode hard-coded, and the
comment above it said as much -- "always use write mode (with quotes) to match test
expectations". Characters showed it most clearly because the character branch does
honour the flag on its own, so `(display #\a)` was right while `(display (list #\a))`
was not.

Propagating the caller's mode fixes both, and the suite still passes, so whatever
the old comment was protecting was not a test.

Found by checking strings, vectors and characters against Guile; everything else in
that group agreed.

**Not done, and worth knowing:** `string-upcase`, `string-downcase`, `string-copy`,
`string-index`, `string-contains` and `string-trim` exist in Guile 1.8.8 and have no
pScm equivalent (grep for them in string.cc returns nothing). That is a functional
gap rather than a bug in existing behaviour, so it needs its own round.

### Correction: only two string functions were missing (f97e8d1)

The previous entry listed six Guile 1.8.8 string functions as absent, based on
grepping `string.cc` for each name. Checking by evaluating them instead:

    string-copy ok   string-index ok   string-contains ok
    string-trim ok   string-upcase missing   string-downcase missing

Four were already implemented; the grep was the wrong instrument. Only `upcase` and
`downcase` were added, converting ASCII letters and leaving digits, punctuation and
length alone, matching Guile on all of:

    (string-upcase "hello World 123")   HELLO WORLD 123
    (string-downcase "Hello WORLD!")    hello world!
    (string-upcase "")                  ""
    (string-upcase 5)                   error
    original string unchanged

The lesson is the same one rounds 34-36 taught about the compiler: check behaviour
by running it, not by looking for a name in a file.

### Probing builtins by evaluating them (eafc4cc, 8ff9155)

Following the previous round's lesson -- check behaviour, not source -- a list of
sixty common Guile 1.8.8 names was probed with `(procedure? name)` in the running
interpreter rather than by grepping. 54 were present; of the eleven "missing", six
are not Guile 1.8.8 builtins at all (reduce, fold-left, delete-duplicates are
SRFI-1), and two more were present but not first-class (`for-each` works only as a
special form).

Genuinely absent and now added:

  * **all 28 composed accessors** (eafc4cc). Only cadr, cddr and caddr existed, so
    `(caar x)` and `(cdddr x)` failed outright. Both bugs in my own first attempt
    were caught by comparing against Guile: the loop started at the trailing 'r'
    and applied one cdr too many, and the size_t counter needed an explicit break.
  * **filter** (8ff9155), accepting either a builtin or a procedure predicate.

Still absent, for a later round: `string-split`, `symbol-append`, and
`make-hash-table`/`hash-table?`/`hash-set!`/`hash-ref` under those names (hash
tables exist, but `(procedure? make-hash-table)` is false -- worth checking whether
they are registered under different names or work only as special forms).

### Builtin coverage closed (ae5f008)

Added this round: `string-split` (keeping empty pieces, as Guile does),
`symbol-append` (interned through `make_sym`, so the result is `eq?` to the literal),
`hash-table?`, and an optional default for `hash-ref` -- which was a fixed
two-argument builtin, so `(hash-ref h k default)` reported "wrong number of
arguments".

Re-probing the same 68 names by evaluating each one:

    66/68 procedure?  --  delete-duplicates (not a Guile 1.8.8 builtin, it is SRFI-1)
                         for-each          (a special form; (for-each display '(1 2 3))
                                            and (map ...) both work in both modes)

So every Guile 1.8.8 name on the list is now usable, and the two that are not
`procedure?` do not need to be.

One difference deliberately left: `display` of the empty symbol prints nothing where
Guile prints `#{}#`. The value is identical -- `symbol?` is true and
`(string-length (symbol->string (symbol-append)))` is 0 in both -- so it is a printer
formatting choice, not a missing function.

### Enumerating Guile's actual bindings (5a1d1a9, 69e4d43, e9a715d, 2a34471)

Earlier rounds probed a list of names I chose. This round asked Guile for its own:
`module-for-each` over `(resolve-module '(guile))` enumerates 1808 bindings, and each
was then probed in pscm with `(procedure? name)` -- one process per name, because a
single batch stops at the first unbound symbol and silently misreports the rest.

1186 of them are procedures in Guile and not in pscm, but most are internals
(char-set-*, record-*, fluid-*, u8vector-*, network structures) rather than
standard Scheme. Filtering to R5RS/R7RS core left a short list, of which these were
absent and are now added:

    list*  make-list  iota                          (5a1d1a9)
    string-fill!  string-for-each  string-rindex    (69e4d43)
    numerator  denominator                          (2a34471)

Two found working and left alone: `dynamic-wind` and `call-with-values` return
correct results but are special forms, so `(procedure? ...)` is false for them.

**Ratio literals** (e9a715d) were a reader gap rather than a missing function:
`(/ 6 4)` already produced 3/2, but `6/4` in source was read as the integer 6
followed by the symbol `/4`. The reader now takes `/<digit>` as a denominator.

Still absent from the core list: `with-output-to-string` and
`with-input-from-string`, which need a port-swapping mechanism rather than a new
function.

### Ports closed the last gaps (32703a1)

    (with-output-to-string (lambda () (display "hi") (display 42)))  ->  "hi42"
    (with-input-from-string "42" (lambda () (read)))                 ->  42
    (with-input-from-string "ab" (lambda () (list (read-char) (read-char)))) -> (a b)

with-output-to-string returns the captured string, not the thunk's value;
with-input-from-string returns the thunk's value. Nesting works and the previous
port is restored on both the normal and the error path.

The input half was less about adding functions than about an old limitation:
`read-char`, `peek-char` and `read` all reported "stdin port not yet implemented"
when called without an explicit port instead of falling back to
`(current-input-port)`. That is wrong on its own -- `(read)` with no argument is
ordinary Scheme -- and it also meant with-input-from-string could not work even
once it existed.

Re-probing the 80-name core set: 73 are `procedure?`. Of the seven that are not,
four are special forms that work when called (for-each, dynamic-wind,
call-with-values, error), and the other three -- vector->string, string->vector,
exact -- are unbound in Guile 1.8.8 as well, so they are correctly absent here.

### Where the interpreter's time goes, measured on a realistic workload

Three measurements this round, none of them leading to a change, all worth keeping
because they replace guesses with numbers.

**A realistic workload splits the two modes cleanly.** A recursive higher-order
program (build a list, sum the elements matching a predicate, 3000 rounds):

    pscm interpreter   0.52
    pscm bytecode      0.09
    guile 1.8.8        0.15

So the bytecode path is already 1.7x faster than Guile here, and the interpreter is
3.5x slower. The gap is entirely the interpreter.

**Per-evaluation cost.** The same run is 14.15M evaluations, which is 37ns each. A
minimal loop `(define (loop i) (if (= i 0) 0 (loop (- i 1))))` at 5M iterations is
1.22s against Guile's 0.25s -- 4.9x -- around 81ns per iteration for three
evaluations plus a call.

**Sampling profile of that loop:**

    eval_with_env (recursive)     1229 samples   48%
    bind_procedure_args            846 samples   33%
    gc_alloc -> run_gc             164 samples    6%

`bind_procedure_args` is the second-largest cost and is what a user-procedure call
pays: 5M extra calls cost 0.47s over the loop without them, ~94ns each.

**Two changes tried, both no gain, both reverted:**

  * a two-argument fast path for generic builtins (`+`, `-`, `<` carry
    n_args == -1 and so miss the fixed-arity path, allocating an argument list on
    every call -- 2.4M of them in the realistic workload). Measured 0.53 against
    0.52. The allocation is not where the time is.
  * a counter so `scm_env_insert` need not walk the frame to decide when to build
    its hash index (that walk made binding n parameters O(n^2)). Measured 1.71
    against 1.68 on the call-heavy loop. Frames this small make the walk free.

So the next attempt should start from `bind_procedure_args` itself -- the frame it
allocates and the per-argument insertion -- rather than from allocation counts.

### Following the 33% into bind_procedure_args: what it is not

Sampling a call-heavy workload (`(define (f a b) (+ a b))` called 12M times) puts
`bind_procedure_args` at roughly half the samples. Three readings of that, each
checked:

**Allocation count.** 3M iterations allocate 93M objects, 872 bytes each iteration,
31 allocations per iteration. By tag:

    GC_SCM    42.0M   45%   the boxed wrapper every SCM value needs
    GC_LIST   33.0M   35%   argument lists
    GC_ENV     6.0M    6%   one frame per call
    GC_ENV_NODE (tag 17)  1.2M  bindings

So the frames are a sixth of the allocations, not the bulk; boxing and lists are.
The ratio is identical whether the numbers stay under 1024 (shared) or not, so
nothing here is about integer caching.

**Where inside bind_procedure_args.** The profile's child samples do not add up to
its own: `+272` holds 1603 of them and `+296` most of the rest, while
`scm_env_insert` shows 135 and `gc_alloc` 38. So the time is in the frame allocation
and the loop, not in insertion or the collector.

**Three changes tried, all no gain, all reverted:**

  * dropping the redundant `dummy.data/next = nullptr` in `make_env` (gc_alloc
    already memsets the payload): 1.45 against 1.42
  * a two-argument fast path for generic builtins (last round): 0.53 against 0.52
  * an entry counter to skip the frame walk in `scm_env_insert` (last round):
    1.71 against 1.68

The honest summary: the interpreter spends about half its time in the call
protocol, that time is spread across frame allocation, argument evaluation and
binding rather than concentrated in one call, and the three micro-optimisations
aimed at it were all below the 4% measurement resolution. A real change here needs
to reduce the *number* of allocations and evaluations per call -- for example
immediate integers so a boxed SCM is not needed for small values, which rounds
earlier measured at up to 30% but which needs the representation change discussed
there -- rather than to shave constants off each allocation.

### Integer caching does not scale (measured three ways)

The allocation profile says GC_SCM is 45% of allocations, which suggests caching
more integers would remove most of them. It does not work:

  * 1024 entries (current): the call-heavy loop is 1.42s.
  * 65536 entries, on a loop whose results land in 1000..60000: 1.49s against
    1.35s with 1024. Slower, because 64k permanently live objects are what the
    collector has to walk -- the same reason the 65536-entry table lost to 1024
    when it was first tried.
  * 4194304 entries: filling the table at startup costs more than the run being
    measured, so the measurement does not even complete.

So the 45% cannot be removed by widening the cache. It would need small integers
to live inside the pointer, which is a representation change to `SCM *` used in
1493 places across the sources -- not something to start without a design for the
null/marking cases, and with the bytecode path already 1.7x faster than Guile the
benefit is confined to the interpreter.

Rounds 43-45 produced no speedup: seven hypotheses were measured and six were
rejected by the numbers (two-argument generic fast path, insert counter, make_env
initialisation, three integer-cache sizes), the seventh being the representation
change that is out of scope for micro-optimisation.

### The compiler's coverage gap is deliberate: map/for-each and call/cc

Rather than optimising the interpreter further, this round asked which procedures
the compiler refuses, since a rejected procedure runs interpreted and the
interpreter's slowness then applies to code that looks compiled. Sampling the
`fail()` sites and probing them:

    (+ x 1) (if ...) (let ...) (cond ...) (begin ...) (and ...) (or ...)
    (case ...) (do ...) (set! ...) (lambda ...) (when ...)      compiled
    (apply f (list ...))                                        not compiled
    (map ...) (for-each ...)                                    not compiled

`apply` is refused by its own rule at bytecode.cc:561 (`(apply f)` with no list,
guards against a computed callee). `map`, `for-each`, `call/cc`,
`call-with-values`, `dynamic-wind`, `delay` and `map-in-order` are refused by the
list at bytecode.cc:932, and the comment there says why: they exist only as special
forms, and calling the registered placeholder raises "should be handled as special
form" at runtime.

**Tried, partially worked, reverted.** `map` and `for-each` were given real
callable implementations taking already-evaluated arguments (which also removes the
`(quote x)` wrapping eval_map does to stop re-evaluation), the compile-time refusal
was lifted for them, and both then worked in compiled code:

    (map (lambda (y) (+ y x)) (list 1 2))   both modes correct
    (for-each display '(1 2 3))             both modes correct
    (procedure? for-each)                   #t, matching Guile

But it broke `test/cont/cont_test_3.scm`, the call/cc generator, with a heap
abort. The cause is structural: a `call/cc` inside the procedure argument can
re-enter the `map` frame after it has returned, and the argument nodes that frame
built are gone. The special-form implementation survives this because the elements
are re-evaluated from the AST on each re-entry; a plain procedure holding a built
argument list cannot. Two allocation strategies were tried (leaked `new`, one block
freed per iteration) and both aborted.

So the refusal is not over-conservative -- it is protecting the call/cc re-entry
path -- and making `map` compilable needs the argument list to outlive the frame,
which is a GC-visibility question rather than a one-function change.

### map and for-each compile now (1cc91d3), with a correction to the commit note

    (map (lambda (y) (+ y x)) (list 1 2))   both modes, matches Guile
    (map + '(1 2) '(10 20))                 (11 22)
    (for-each display '(1 2 3))             both modes
    (procedure? for-each)                   #t

They had to be given real callable implementations (taking evaluated arguments)
before the compiler's refusal at bytecode.cc:932 could be lifted; the refusal was
correct while only a raising placeholder existed.

**Correction.** The commit message claims "0.11s compiled against 0.32s
interpreted". Re-measuring with nine runs and a median: **0.24 compiled, 0.31
interpreted** -- a 1.3x difference on this workload, not 3x. The 0.11 came from a
single unmeditated run early in the round and should not have been written down.
The change is still worth having -- the code could not be compiled at all before --
but the claimed speedup was overstated by the time it was committed.

The real lesson from the two rounds is about the lifetime question. Last round I
concluded that making map compilable "needs the argument list to outlive the frame,
which is a GC-visibility question". That was right, and the answer was already in
the codebase: `make_list()` allocates from the collector, so the nodes were never
the problem -- my `new SCM_List[]` bypassed it. The second attempt then failed the
same test for the same reason one level down, with the walker array still on the
C++ heap.

### let*/letrec/named let are not compiled -- and why that one is not free

Probing which forms the compiler accepts, by defining a procedure for each form in
one process and checking whether it ended up with bytecode:

    (+ x 1) (if ...) (let ...) (cond ...) (begin ...) (and ...) (or ...)
    (case ...) (do ...) (set! ...) (lambda ...) (map ...) (for-each ...)   compiled
    (let* ...) (letrec ...) (let lp (...) ...) (cond ... => ...)          INTERPRETED
    (call/cc ...) (call-with-values ...) (dynamic-wind ...) (delay ...)   INTERPRETED

`let*` and `letrec` are the ones that matter: a recursive local helper is normally
written as a named let or a letrec, so any procedure containing one ran interpreted.

**Tried and reverted.** The evaluator already rewrites all three (`eval.cc` calls
expand_let, expand_letstar, expand_letrec); the compiler simply never did. Adding
those rewrites to the compiler's `let` branch made them compile:

    letrec     compiled
    letstar    compiled

but running them then failed with "bytecode: callee has no compiled code". The
rewritten form is `((lambda (lp) ...) (lambda (i) ... (lp ...)))`, and the inner
closure is compiled at Op::MakeClosure -- before `lp` is bound -- so its self
reference does not resolve. Moving that compile to first call (where Op::CallValue
already calls pscm_try_compile) did not help, because by then the compiler is asked
to compile a closure whose free variable lives in a frame it cannot see.

**A semantic finding on the way, worth recording because it looks like a bug and is
not:**

    (let ((lp (lambda (i) (if (= i 0) 'done (lp (- i 1)))))) (lp 3))

    pscm interpreter    error: symbol 'lp' not found
    pscm bytecode       done
    guile 1.8.8         error: Unbound variable: lp

The interpreter is right and the bytecode path is more permissive than Scheme: a
`let` initialiser cannot see its own binding, which is exactly what `letrec` is for.
That leniency is also why the compiler's early MakeClosure compile succeeds on
`let` but not on a rewritten `letrec`.

### Making let*/letrec/named let compile: works, and is not worth it

The previous round found that the compiler refuses `let*`, `letrec` and named `let`,
and that the evaluator already rewrites all three. This round did the rewrite in the
compiler and went one step further:

  * the rewrites were added to the compiler's `let` branch, so all three now produce
    bytecode (`let*`, `letrec`, named let: compiled)
  * the runtime error that followed -- "bytecode: callee has no compiled code" -- was
    fixed by returning `kBytecodeTooDeep` from `Op::CallValue` when a reached closure
    has no bytecode, so that call runs interpreted instead of failing

All three forms then gave the right answers in both modes, ctest was 62/62 and ASan
108/108.

**And it bought nothing.** A named let is a loop, and its recursive call is what
dominates:

    (let lp ((i n) (acc 0)) (if (= i 0) acc (lp (- i 1) (+ acc i))))
    2,000,000 iterations      bytecode 0.66   interpreter 0.64   guile 0.17

    with a heavier body (a let inside the loop)
    1,000,000 iterations      bytecode 0.56   interpreter 0.56

The outer procedure compiles, but each iteration's call to `lp` goes through the
fallback, so the compiled and interpreted figures are the same within noise. Reverted.

The reason is worth stating plainly: **a self-referencing local closure cannot be
compiled by this compiler**, because the closure is compiled at `Op::MakeClosure`
before its own name is bound, and deferring that compile to first call hands the
compiler a closure whose free variable lives in a frame it cannot see. Making named
let fast needs the closure to be compiled with its name pre-bound -- the same shape
of problem as round 49's `map`, one level harder.

Two process notes. ctest reported six suites failing right after the change and all
of them passed once the binary was relinked -- the failure was a stale `pscm_cc`, not
a regression, and I nearly recorded a false alarm. And running lit by hand needs
`PYTHONPATH=src/lit`, which ctest sets and a bare `.litvenv/bin/lit` does not.

### Pinpointing the self-reference blocker

Following the last round's conclusion, this round narrowed down exactly where a
recursive local closure fails, since that is what makes named let and letrec
uncompilable and therefore what makes them slow.

What works, established by testing each shape in isolation:

    (let ((g (lambda () 3))) (g))                                  compiled, 3
    (let ((g #f)) (set! g (lambda (y) (if (= y 0) 1 (g (- y 1))))) (g 3))
                                                                   compiled, 1
    (define (h) (letrec ((g (lambda (y) (if (= y 0) 1 (g (- y 1)))))) (g 3)))
                                                                   INTERPRETED, 1

So the hand-written expansion of letrec *does* compile. The difference is that in
the hand-written version `g` is bound in the frame's environment before
`Op::MakeClosure` runs, whereas after `expand_letrec` the closure is compiled at
`MakeClosure` while `g` still holds the `#f` placeholder -- and compiling that
closure then asks the compiler to resolve a name whose binding it cannot see
through the local slot.

Confirmed by instrumenting `compile`: for the letrec form the sequence is
`head=letrec` -> expanded to `head=let` -> `head=g`, i.e. the compiler reaches the
recursive call inside the closure and refuses there. With the rewrite in place but
no other change, the run fails at call time with "callee has no compiled code";
adding a `kBytecodeTooDeep` fallback at `Op::CallValue` makes it run, but then the
per-iteration recursion goes back through the interpreter and the measured time is
identical to fully interpreted (0.66 vs 0.64 on 2M iterations, 0.56 vs 0.56 on a
1M-iteration variant with a heavier body). Both reverted again this round.

The blocker in one sentence: **`let`-bound names live in VM local slots, and a
closure created in that body cannot resolve them by name at compile time**. Fixing
it means either giving such frames an environment before the closure is compiled
(the `needs_env` path already builds one at frame entry, but the closure is made and
compiled before the `set!` that stores it) or compiling the closure at the point the
binding is stored rather than when it is created.

### Deferred closure compilation: a real 25% (e1ebd7a)

`Op::MakeClosure` called `pscm_try_compile` on every closure it created, so a loop
that builds closures re-ran the compiler once per iteration. The compile is now left
to `Op::CallValue`, which already compiles a callee that has no bytecode -- and runs
once per procedure rather than once per object.

    closures built and called, 1,000,000 iterations
      before   0.71
      after    0.55     (median of seven)

Nothing else moved: fib 0.12, chain 0.27, the realistic higher-order workload 0.09.

It also makes recursive locals work. With the compile deferred, the name is bound by
the time the closure is first called, so

    (letrec ((g (lambda (y) (if (= y 0) 0 (g (- y 1)))))) (g n))

returns the right answer where it previously failed with "callee has no compiled
code". `Op::CallValue` returns the interpreter sentinel for a callee this compiler
cannot compile, so that one call runs interpreted.

**Not included: the letrec / let* / named-let rewrite.** It was written alongside this
and measured no gain -- the recursive call inside a local helper still takes the
fallback, so 2M iterations of a named let were 0.31 either way. Dropped rather than
kept as dead weight.

This is the first measured speedup since round 49, and it came from the same place as
the earlier failures: the closure-compilation timing. The difference is that the
earlier attempts tried to make `letrec` itself compile, while this one only moved
*when* an existing compile happens -- and that turned out to be what the 0.71 was
paying for.

Process note: `ctest` without `-j1` reports five or six false failures here, because
the lit suites run in parallel and collide. Three times this round a "regression"
disappeared once the tests ran serially or the binary was relinked.

### The collector costs a fixed fraction and cannot be tuned away (round 54)

Timed `run_gc` from the inside on the closure loop: 207 collections, 114 ms of a
470 ms run -- 24%. That looked like a target, so the trigger was swept:

    MIN_THRESHOLD    collections   GC time   total
     8 MB               207        118 ms    0.52
    32 MB                52        105 ms    0.53
   128 MB                13        109 ms    0.54

Collection count drops by 16x and total time does not move. The reason is in the
sweep: it walks every block in every segment, so its cost is proportional to the
heap that has been *allocated* since the last collection, not to what survived.
Raising the threshold makes each sweep proportionally larger and they cancel.

Live bytes are flat at ~128 KB across all 207 collections, so nothing is leaking;
and the conservative stack scan covers only ~2 KB per collection, so that is not it
either. The 24% is simply the price of allocating ~8 MB per collection and touching
all of it on the way back.

Which means the only lever is **allocating less**, not collecting less often. The
number that matters, from round 44: 31 allocations per iteration on a call-heavy
loop, split GC_SCM 45%, GC_LIST 35%, GC_ENV 6%.

Nothing was changed this round. Round 53's deferred closure compilation already
removed the one repeated piece of work this loop was paying for.

### Immediate integers would not have paid: measured before starting (round 55)

Rounds 44 and 54 both ended by pointing at GC_SCM boxing -- 45% of allocations -- and
concluding that immediate integers were the remaining lever. Before committing to a
change that touches `SCM *` in 1493 places, the payoff was measured directly: a
side table caching every integer the loop produces (1M entries, covering its whole
value range) so that boxing became a table lookup.

    clo.scm (closure loop)   baseline 0.53   with the 1M table 0.53

No change at all. Allocation counted in the same run: SCM allocations fell from
5.6M to 3.2M per 200k iterations and **total time did not move**. The premise was
wrong -- integer boxing is not what this loop is paying for.

What the counts do show, per iteration of `((mk k))` in a loop:

    SCM    16     LIST   12     ENV    4     NODE   4     total 37

and comparing shapes isolates the 12 LISTs precisely:

    (lambda () k) created, not called          295 LIST for 20k iterations
    closure created and called per iteration   303 LIST for 20k iterations
    ((mk k)) -- call a procedure returning one 240315 LIST for 20k iterations

So the cost is the *call-of-a-call* shape: `eval.cc` evaluates the head `(mk k)`,
then rebuilds the call list with `make_list(f)` to continue. Replacing that one
allocation with a stack copy measured 0.56 against 0.53 and was reverted.

The honest position after this round: the two largest allocation classes were
measured, and neither is worth optimising in isolation. SCM boxing is not the
bottleneck (shown above); LIST allocation concentrates in one code shape that is
already close to as cheap as it can be without mutating the AST, which a macro can
share between evaluations and must stay immutable.

### Why the interpreter cannot simply compile on first call (round 56)

Round 53 moved closure compilation from `Op::MakeClosure` to the first call, which
made a loop that builds closures 25% faster. That left an obvious-looking gap: the
*interpreter's* procedure-call path never triggers a compile at all, so a closure
created in interpreted code never gets bytecode and every later call takes the
argument-binding path.

Measured, that gap is correct to leave open:

    clo.scm (a closure built every iteration)
      bytecode mode           0.54
      with the interpreter also compiling on first call   1.41

Compiling is more expensive than interpreting, so for a closure that is called once
and discarded, paying the compiler is a loss. The same experiment run the other way
shows where it does pay -- one closure, called in a loop:

    ((lambda (n) (* n 2)) applied 300k times, reached from compiled code)
      pscm 0.02    guile 0.04          (2x faster than Guile)
    the same closure reached from interpreted code
      pscm 0.15    guile 0.04

So the interpreter/compiled split now matters more than it did: 7.5x between the two
paths for the same program. The remaining question is not "should the interpreter
compile" but whether a procedure reached from the interpreter can be handed to the
VM the way a compiled caller hands it over -- which is what `Op::CallValue` already
does, and which the interpreter's own branch at eval.cc:707 does not attempt.

Nothing changed this round. The attempt was reverted.

### A named let is 10x slower than the identical internal define (round 57)

Found while chasing the 7.5x interpreter/compiled split from last round. The two
programs below do the same work; only the way the helper is introduced differs:

    (define (a k) (let lp ((i k) (acc 0)) (if (= i 0) acc (lp (- i 1) (+ acc i)))))
    (define (b k) (define (lp i acc) (if (= i 0) acc (lp (- i 1) (+ acc i)))) (lp k 0))

    300,000 iterations, median of nine     a 0.10     b 0.01

Neither enclosing procedure is compiled, so the difference is inside the evaluator,
and counting evaluation shows why:

    a: 2,700,023 evaluations, 2,400,010 environment searches
    b:        14 evaluations,         5 environment searches

`b` evaluates 14 times because its helper `lp` is compiled and the loop runs in the
VM. `a` never gets there: the named let is one evaluation per iteration.

The cause is the same one round 52 identified, now with a number attached.
`expand_let` turns a named let into a `letrec`, `expand_letrec` turns that into

    (let ((lp #f)) (set! lp (lambda (i acc) ... (lp ...))) ...)

and `eval_define` compiles a procedure *after* binding its name -- with a comment
saying exactly why, "a self call is resolved by looking the name up, so it must be
visible first" -- while `eval_set` had no such step. So the helper is never compiled.

**Tried:** giving `eval_set` the same "compile after binding" step that
`eval_define` has. Instrumented, it fires and the compile is *attempted* -- and
fails, leaving `bytecode=no`. The reason is the one round 52 found: after a named let
is expanded, `lp` is bound as a `let` variable, and this compiler's `let` puts its
bindings in VM local slots that a closure cannot resolve by name. So the `set!` path
cannot help until `let`-bound names are visible to the compiler.

Reverted. But the 10x number reframes the earlier work: making named let compile is
not a micro-optimisation, it is the largest single gap found in the last fifteen
rounds, and it sits behind the same `let`-binding blocker.

### Named let compiles: 0.09 -> 0.02 (3a51bfa)

The 10x gap from round 57 is closed for the ordinary case:

    (let lp ((i 300000) (acc 0)) (if (= i 0) acc (lp (- i 1) (+ acc i))))
      before 0.09      after 0.02      guile 0.03

Two pieces were needed, and finding the second is why last round's attempt failed
silently:

  * **Naming.** The compiler recognises a self call with
    `if (proc->name && head == proc->name)`, and a lambda has no name. `eval_set`
    now assigns the symbol being set! before compiling, exactly as `eval_define`
    does for `(define (f ...) ...)`. Last round added the compile but not the name,
    so `bytecode_compile_procedure` refused the procedure and only said "failed".
  * **Not compiling self calls whose body creates closures.** `CallSelf` and
    `TailCallSelf` reuse the frame's local slots, so
        (let lp ((i 0) (r '())) ... (cons (lambda () i) r) ...)
    returned (0 0 0) once compiled -- each closure must capture its own i. Those
    procedures are refused and stay interpreted, which is correct.

Instrumenting the self-call branch separates the two cases cleanly: the plain loop
reports `body mentions lambda = 0`, the capturing one `= 1`.

Nothing else moved: fib 0.12, chain 0.27, the closure loop 0.56, medians of nine.

Worth recording how this was found, because fifteen rounds of micro-optimisation
did not find it: the trigger was **comparing two ways of writing the same program**
and being surprised that one was 10x slower. Not a profile, not a guess at a
bottleneck -- a diff between two equivalent forms.

### Deep recursion died silently: now it reports (69118c9)

Comparing two equivalent list-building loops:

    (define (build n) (if (= n 0) '() (cons n (build (- n 1)))))     0.00 at n=1000
    (define (build2 n) (let lp ... (cons i acc)))                    0.01

The non-tail-recursive one looked catastrophic at larger n -- 2.5s at 20000 -- until
`/usr/bin/time` reported "command terminated abnormally". The 2.5s was the process
dying, measured as if it were work. 12000 levels succeeded, 17000 segfaulted (exit
139, no message); Guile reports "Stack overflow" for the same program.

Nothing bounded the evaluator's C stack depth. `eval_with_env` now compares its
frame against `cont_base` and raises an error past 4 MB -- one pointer comparison
per evaluation, and the threshold leaves room under the 8176 KB default while
allowing more levels than previously worked. fib, chain and the closure loop are
unchanged (medians of nine).

**A measurement lesson.** The first readings of this were all garbage: 50000 and
100000 levels both "took" 2.5s, which made no sense and was the clue. A run that
dies is not fast, and a curve that saturates instead of growing means the number is
a crash, not a duration. The timing harness now needs the exit status checked, not
just the user field.

Also: `tools/check_cpp_subset.sh` requires every return in `eval_with_env` to go
through `RETURN_WITH_CONTEXT`, which is defined partway down that function -- a bare
return from the depth check would skip restoring `g_current_eval_context`, and the
check caught it.

### Where pscm now stands against Guile, and the one workload still behind (round 60)

Re-measured every workload with a harness that refuses to report a time when a run
exits non-zero (round 59's lesson), medians of five to nine:

    workload                        pscm    guile
    fib (base2)                     0.11    0.17     pscm 1.5x faster
    chain                           0.26    0.36     pscm 1.4x faster
    closures built in a loop        0.53    0.18     pscm 3x SLOWER
    named let                       0.01    0.03     pscm 3x faster
    internal define                 0.01    0.03     pscm 3x faster
    realistic higher-order          0.02    0.02     level
    recursive higher-order (rp3)    0.09    0.15     pscm 1.7x faster
    string building (20k appends)   0.01    0.32     pscm 32x faster
    vector writes (3M)              0.46    0.57     pscm 1.2x faster

Six of nine are at or above Guile. The single loss is the loop that creates a
closure, calls it once and drops it.

**Diagnosed, not fixed.** `(define (run k acc) ... (+ acc ((mk k))))` was interpreted
because the compiler refused any call whose operator is itself an expression
(bytecode.cc:294, `if (!l->data || !is_sym(l->data)) fail();`). Compiling it as
operator-then-arguments plus `Op::CallValue` was tried and the procedure did compile
-- and ran *slower*, 0.53 to 1.12.

The reason is at bytecode.cc:1713: `Op::CallValue` calls `pscm_try_compile` on the
callee every time it runs. For a closure that is created, called once and dropped,
that means compiling a throwaway procedure on every iteration, which costs more than
interpreting it. Round 56 measured the same thing from the other direction when the
interpreter was made to compile on first call.

So the fix is not "compile this form" but "do not compile a procedure that will be
called once" -- which needs a way to tell the two cases apart, since the compiler
cannot know a closure's call count. Reverted.

### Three-argument generic builtins were the slow case (7d97a41)

The closure loop from last round (0.53 against Guile's 0.18) was decomposed by
varying one thing at a time:

    create and call a closure per iteration     0.16
    create one, do not call it                  0.15
    no closure, two-argument +                  0.01

So the closure was not the cost. The difference between the first two lines and the
third was `(+ acc (mk k) 0)` -- a three-argument `+`. Measuring arity directly:

    2 args 0.01    3 args 0.07    4 args 0.08    5 args 0.08

Generic builtins fold left, and only the two-argument form had a dedicated
instruction (`CallGeneric2`); three went through `CallVararg`, which builds an
argument list per call. Adding `CallGeneric3` -- pop three, apply the binary
operation twice -- brings three arguments to 0.01, matching two, and against Guile's
0.02 on the same loop.

The first attempt had no effect, because the two-argument branch rejected anything
with a third argument (`|| l->next->next->next`, then `fail()`), so three-argument
calls never reached the new code. Every "no improvement" reading in this project
should be checked against whether the new path is reached at all.

Nothing else moved: fib 0.12, chain 0.27, named let 0.01, the recursive higher-order
workload 0.09.

**Note on the closure loop.** It sits at 0.53 against Guile's 0.18 for a reason that
is now isolated and separate: the loop calls `((mk k))`, whose operator is an
expression, and the compiler refuses that form (round 60), so the whole procedure is
interpreted. Compiling it was tried and was slower, because `Op::CallValue` compiles
the callee on every call. That remains open.

### Correction: the `((mk k))` shape is not what makes the closure loop slow (round 62)

Round 60 attributed the closure loop's 3x gap to the compiler refusing a call whose
operator is an expression, and round 61 repeated that in passing. Measured properly,
that is wrong:

    closures created and called per iteration           0.54
    the same, bound with let first (no ((...)) shape)   1.15
    no closure at all, same arithmetic                  0.08

`((mk k))` is the *fastest* of the three. Binding the closure with `let` and calling
it through a variable is twice as slow, because `let` in interpreted code costs more
than the call-of-call does. And a rewrite that the compiler *does* accept
(`(apply-it (mk k))` with `(define (apply-it f) (f))`) was no better at 0.81.

What actually separates the versions is allocation, counted per run:

    with closures       37.0M objects    SCM 16.0M   LIST 12.0M   ENV 4.0M
    without closures     3.0M objects    SCM  3.0M   LIST   311    ENV     1

Twelve times the allocation, and the extra is 12 list nodes and 8 environments per
iteration. That is the interpreter's cost of building a frame and an argument list
for every call, with three procedure calls and a closure creation per iteration.

So the loop is not paying for a specific defect that a targeted fix would remove; it
is paying the interpreter's per-call price several times per iteration, because
nothing in this shape gets compiled. Round 61's `CallGeneric3` removed the part of it
that was a real defect.

The pattern to note: rounds 60 and 61 both stated a cause without testing the
alternative, and the alternative was faster. The decomposition in this round -- vary
one thing, including a variant that removes the suspected cause entirely -- is what
settles it.

### Why compiling the closure loop makes it slower: allocation doubles (round 63)

Last round corrected the attribution but left the numbers unexplained. Counting the
allocation is what shows it:

    loop, per iteration      SCM     LIST    ENV
    compiled                 31.0    20.0    8.0
    interpreted              16.0    12.0    4.0

Compiling *doubles* the allocation, and that is the whole of the slowdown (1.10s
against 0.53s).

The mechanism is the fallback. When `Op::CallValue` reaches a callee it cannot
compile -- the fresh closure in this loop -- it returns `kBytecodeTooDeep`, and that
sentinel makes the *entire enclosing call* fall back to the evaluator, which
evaluates the arguments again even though the VM already has them as values. So the
same arguments are boxed twice and two frames are built.

**Tried and abandoned:** replacing the sentinel with a local fallback, calling
`apply_procedure_with_values` on the arguments already on the stack. That compiled
and ran, but lost the closure's captured variable -- `(lambda () n)` inside `mk2`
reported "symbol 'n' not found" -- because the environment the VM hands a closure is
not the one the interpreter would have built for it. Both `mk2` and `run` do get
compiled now, so this is a real difference between the two paths and not just an
ordering artifact. Left for a round that can look at it properly rather than one
that adds another fallback.

The finding worth keeping: a fallback that unwinds to the interpreter redoes work the
VM has already done, and in a loop that falls back every iteration it costs more than
never having compiled at all.

### The local-fallback failure is a real difference between the two paths (round 64)

Last round abandoned a local fallback for `Op::CallValue` because it lost a captured
variable. This round established that the failure is genuine and where it is.

    (define (mk2 n) (lambda () n))
    (define (run k) (if (= k 0) 0 ((mk2 k))))
    (run 3)                          -> 3 when the loop is interpreted
                                     -> ERROR: symbol 'n' not found when compiled

Instrumented on the compiled run:

    MakeClosure   capture=0x100b14008  proc_env=0x100b14008   (closure is correct)
    CallValue     callee env=0x10404c008                       (different environment)
    bytecode_run  run needs_env=0                              (correct: run has no lambda)
    bytecode_run  mk2 needs_env=1  env=0x1046235e0             (correct)

So `MakeClosure` correctly hands the closure the frame environment it should capture,
`mk2` correctly declares that it needs one, and yet the closure `Op::CallValue`
receives carries a different environment. The two paths therefore do not agree on
what a closure's environment is, and the fallback cannot be a drop-in for the
evaluator's call until that is understood.

Also worth recording as a process failure: for several steps I measured against a
build that did not contain my change, because a `grep -c` of the compiler's error
output (which prints `0`) was mistaken for a check that the edit applied. The edit
had been reverted by an earlier `git checkout` and the "no effect" readings were of
the unmodified code. When a change shows no effect, verify the change is in the file
before concluding anything about it.

Reverted; the tree is back to 62/62 with no behavioural change this round.

### Compiling `((...))` calls: correct on the loop, breaks call/cc coroutines (round 65)

Round 63 concluded the compiled form of the closure loop was slower because the
`kBytecodeTooDeep` fallback re-evaluates arguments. With the fallback left alone and
only the compile allowed, that turns out not to be so:

    (define (mk2 n) (lambda () n))
    (define (run k acc) (if (= k 0) acc (run (- k 1) (+ acc ((mk2 k))))))

    interpreted            0.53
    compiled, no fallback  0.53    same time, same answer (500000500000)
    compiled + local fallback  1.09 + wrong answers

So round 63's slowdown was the fallback itself, not the compiling. And the fallback
failure from round 64 was mine to fix, not a property of the two paths.

**But it is not safe to land.** `test/cont/cont_test_8.scm` builds a coroutine out of
`call/cc`, and its `start` is

    (define (start) ((dequeue! process-queue)))

which is exactly the shape being enabled. Compiled, the coroutine dies partway with
"expected pair, but got nil"; interpreted it runs. The `call/cc` is in `pause`, not in
`start`, so refusing procedures that themselves mention `call/cc` does not help --
`start` is compiled on its own merits and used from inside a continuation.

Since compiling this shape buys **no measured speed** (0.53 either way) and costs a
correctness regression in a test that passes today, it stays uncompiled. The refusal
at bytecode.cc:294 is load-bearing and should not be lifted without solving the
continuation question first.

This is worth recording as a closed question: the "closure loop is 3x slower than
Guile" gap is **not** recoverable by allowing that call to compile.

### Character literals disqualified their whole procedure (015ccb6)

    ;; the inner loop of any tokenizer
    (char=? #\space (string-ref s i))

    string scan, 100k iterations      before 1.94     after 0.30     guile 0.60

The compiler listed its self-evaluating constants as

    if (is_num(expr) || is_str(expr) || is_bool(expr) || is_nil(expr))

and left out `is_char`. A character literal matched no compile branch, reached the
final `fail()`, and that rejection applies to the **whole enclosing procedure** -- so
a function that mentioned a character anywhere ran interpreted, however simple.

The discrimination was what found it: after `string-ref` alone proved *faster* than
Guile's (0.33 against 0.59) and the full scan was 3x slower, the difference had to be
the comparison. Holding the loop constant, a character comparison took 1.79s where a
numeric one took 0.27s, and `(char=? x x)` on variables compiled while
`(char=? #\space #\space)` did not -- which pointed at the literal, not the builtin.

After the fix the scan is 0.30s against Guile's 0.60: the string access was already
faster here, and the loop now runs in the vm.

This is the same class as round 61's three-argument builtin and round 49's `map`: a
common, ordinary construct silently taking the slow path because one branch of the
compiler did not consider it. Three of the last six rounds' gains came from this
pattern, and each was found by comparing an equivalent program rather than by
profiling.

### Sweeping the compiler's literal coverage (991c32c)

Round 66 fixed characters by hitting one. This round read the SCM type list and
checked every self-evaluating type instead:

    float    INTERPRETED   <- missing
    ratio    INTERPRETED   <- missing
    char     compiled      (fixed in round 66)
    bool     compiled
    string   compiled
    '()      compiled
    'sym     compiled

    (+ acc 1.5), 500,000 iterations      before 0.17     after 0.02     guile 0.04

Both were absent from the same `if` that had been missing `is_char`, and the same
consequence applied: a float anywhere in a function sent the whole function to the
interpreter.

**A second defect surfaced immediately.** With `test.scm`'s `test-end` finally
compiling -- it mentions `0.0` and `100.0` -- module_r5rs_test.scm failed with
`bytecode: unbound variable` on `*tests-passed*`. `Op::LoadFree` raised an error when
`resolve_name` failed, while `Op::CallFree` already returned the interpreter sentinel
for the same case. It now does the same: a name the compiled frame cannot resolve is
not necessarily unbound -- it can be a module binding the compiler's own walk does not
reach -- so that call runs interpreted. module_r5rs_test.scm passes again.

The pattern is now well established and worth stating as a rule: **the compiler's
branch coverage is the main remaining source of large speedups here.** A construct it
does not recognise does not merely cost a little -- it disables compilation for the
entire enclosing procedure, so one missing `is_*` can make a whole program 6 to 8
times slower. Rounds 49, 61, 66 and 67 were all this, found by sweeping instead of by
profiling.

### The compiler's remaining gaps, enumerated (round 68)

Rounds 66 and 67 found three missing branches by sweeping. This round swept the rest
of the common surface the same way -- 21 constructs, each wrapped in a procedure and
checked for bytecode:

    compiled:  set-car! set-cdr! vector-set! string-set! assq member length append
               reverse list-ref let-values nested if case+else do when unless
    INTERPRETED: apply quasiquote named let let* letrec

Five, and each was measured before deciding it mattered:

  * **named let, let*, letrec** -- 300,000 iterations of a named let inside a
    function runs in 0.01s against Guile's 0.03, *even though the function is
    interpreted*. The recursion dominates and the recursive call is compiled (round
    58 made set! name and compile the helper). No action needed.
  * **apply with a Scheme procedure** -- 0.04s against Guile's 0.09. Compiles fine;
    the refusal only applies to builtin targets.
  * **apply with a builtin** -- 0.16s against Guile's 0.06. Compiling it was tried by
    allowing `is_func` targets: correct, and *slower* (0.33s), because `Op::ApplyProc`
    returns the interpreter sentinel for a non-procedure and the enclosing call then
    re-evaluates its arguments. Same mechanism as round 63. Rejected.
  * **quasiquote** -- 0.13s against Guile's 0.05. No expansion to reuse: `quasi` in
    quasiquote.cc evaluates directly rather than rewriting to cons/list calls, so
    compiling it would mean writing that expansion. It appears 5 times across the
    TeXmacs test corpus, none in a loop, so it is not worth that.

So the sweep that paid three times in three rounds has now found nothing. The
remaining refusals are either not on hot paths or cost more compiled than
interpreted -- the same trade-off that has blocked every fix to the fallback
mechanism since round 63.

### The interpreter's call protocol, checked again (round 69)

Rounds 44, 54 and this one all profile the interpreter to the same place:
`bind_procedure_args` at about half the samples. This round tested the two things
that looked like removable work inside it, and both are already optimal.

**Name resolution.** A million iterations of the fib-style loop run 7 environment
lookups each. `scm_env_search` walks the lexical chain, then the module, then
`g_env`; and `g_env` *is* indexed -- 285 bindings in a 512-slot table, built lazily
by `scm_env_insert` when a frame passes 12 entries. So the global lookup is already
constant time, and the chain walk is short because frames are small.

**The duplicate check in `scm_env_insert`.** Binding a parameter happens in an
environment allocated for that very call, so the name cannot already be present, and
`scm_env_insert` runs a full `scm_env_search_entry` before appending. That looked like
free work to remove. Added `scm_env_insert_fresh`, which appends without the lookup,
and used it for the two fixed parameters:

    base2 interpreter    0.69  ->  0.74
    tight loop           0.34  ->  0.36

No gain, reverted. The reason is that a brand-new frame has no index yet, so the
failed lookup is a walk of a one- or two-entry list -- cheaper than the extra branch
the new function adds.

So the half of the interpreter spent in `bind_procedure_args` is the frame
allocation, the argument walk and the body dispatch, none of which has a piece worth
removing on its own. That matches rounds 44 and 54, which each found the cost spread
out rather than concentrated.

Allocation per iteration for the loop: SCM 10, LIST 10, ENV 1, NODE 2 (round 44
measured the same shape on a call-heavy loop). Ten list nodes per iteration is the
argument lists, which `eval.cc` builds for each call.

### Four-argument generic builtins (72d2eca)

Round 61 added `CallGeneric3` and deliberately stopped, reasoning that four and above
are rarer and the fold is amortised. The arity ladder says otherwise:

    2 args compiled    3 args compiled    4 args INTERPRETED    5 args INTERPRETED

Four does not merely run slower than three -- it is refused, which sends the entire
enclosing procedure to the interpreter, and `(+ a b c d)` / `(- a b c d)` are ordinary
code. Measured: 0.20s against Guile's 0.05 on a 500,000-iteration loop, now 0.04s.

**How it was found matters more than the fix.** The path in was a wrong assumption I
had to discard three times:

  * A 15-parameter procedure ran 16x slower than a 2-parameter one, against Guile's
    3x. That looked like the compiler's linear scan of `fn->locals` for each variable
    reference, so a hash map from symbol to slot was written -- and made no
    difference (0.34 against 0.33).
  * Profiling that workload then showed `eval_with_env` and `bind_procedure_args`,
    not `bytecode_run` -- the procedure was never compiled at all.
  * Varying the body instead of the parameter list narrowed it: 15 parameters used
    once ran in 0.04s, 15 used fifteen times in 0.33s. So the count of *references*
    mattered, not the count of locals.
  * Five-parameter and eight-parameter procedures also failed to compile, which
    finally pointed at the arithmetic rather than at the slots.

Each step was a measurement that contradicted the previous guess. The fix itself is
four lines.

Rounds 61, 65, 66, 67 and 70 have now all been the same class: an arity or a form the
compiler does not enumerate, silently costing 5-8x on the whole procedure.

### Generic builtins at any arity (bed6f83)

Rounds 61 and 70 added `CallGeneric3` and `CallGeneric4` one arity at a time. The
ladder shows why that does not scale:

    arity   2      3      4      5      6      8
    time    0.01   0.01   0.01   0.08   0.09   -       (200,000 iterations)

Two through four compile; five and above are refused, which costs the whole enclosing
procedure. `CallGenericN` folds from the builtin's identity over N operands instead,
with N pushed on the value stack after them -- `Insn` has a single `int32_t` field and
the builtin index already fills it, so the count could not ride in the instruction.
Anything up to 30 arguments now folds in the vm: 5 and 6 arguments are 0.02, 8 are
0.03.

**The four rounds 61, 65, 66, 67, 70 and 71 form one pattern**: a construct the
compiler does not enumerate -- an arity, a literal type, a form -- does not simply run
slower, it disables compilation for the entire enclosing procedure. The measured cost
each time was 5 to 8x. This is where the last several rounds' gains came from, and
finding them needed a shape comparison (an equivalent program, or one variable
changed) rather than a profile, because a refused procedure does not appear slow in a
profile -- it appears as interpreter time.

### The arity ladder is complete (8464aca)

Sweeping every builtin at every arity found exactly one gap left: one argument to a
generic builtin.

    (+ x) and (* x)      0.11 -> 0.02 against Guile's 0.03

Both fold from an identity, so the value is the operand itself and the compiler now
emits it directly. Verified against Guile for `(+ 5) (* 5) (+ -5) (* -5) (+ 1.5)`
before writing it.

With that, generic builtins compile at every count:

    1 identity   2 CallGeneric2   3 CallGeneric3   4 CallGeneric4   5..30 CallGenericN

checked by generating procedures of arity 1 through 10 and confirming each has
bytecode. Nothing else on the swept surface remains unenumerated except `apply` with
a builtin target and `quasiquote`, both measured in round 68 as not worth their cost.

**Closing the pattern.** Eight rounds -- 61, 65, 66, 67, 70, 71, 72 -- went into one
class of defect: a construct the compiler does not enumerate disables compilation for
the entire enclosing procedure, at 5 to 8x. The class is now exhausted for arities,
literal types and the common builtins. What remains in it is either measured
unprofitable or blocked by the call/cc and fallback problems of rounds 63-65.

### A named let inside a recursive function: 10x, and why the obvious fix is wrong (round 73)

Writing a TeXmacs-shaped document-tree walker turned up the largest gap in several
rounds. The same algorithm, twice:

    (define (count-nodes t)                       pscm 0.75   guile 0.07
      (if (null? t) 0
          (+ 1 (let lp ((c (cdr t)) (n 0))
                 (if (null? c) n (lp (cdr c) (+ n (count-nodes (car c)))))))))

    (define (count-nodes t)                       pscm 0.02   guile 0.05
      (if (null? t) 0 (+ 1 (count-children (cdr t)))))
    (define (count-children c)
      (if (null? c) 0 (+ (count-nodes (car c)) (count-children (cdr c)))))

Counting environment lookups for one run separates them completely: **4,613,354 for the
named-let version against 4 for the function version.** The function version is in the
vm; the named-let version is entirely interpreted. The cause is that the compiler still
has no branch for `letrec`, and `expand_let` turns a named let into one.

**Tried, and abandoned on a correctness bug.** Adding the evaluator's rewrites
(`expand_letrec`, `expand_letstar`, and `expand_let` for the named form) to the
compiler is what round 51 tried and round 58 partially fixed for the top level. With
round 58's naming in place it now compiles and runs the shallow cases correctly:

    depth-3 tree     pscm 40    guile 40
    depth-6 tree     pscm 37    guile 1093      <-- wrong

Reverted the moment that appeared. The rewrites are not safe to compile yet, and a
silent wrong answer is worse than the 10x. Note the earlier rounds' failures with the
same rewrite were crashes; this one produced a plausible-looking number, which is
exactly the kind of defect that would survive a test that only checks performance.

The gate for this work is therefore correctness, not speed: something in the
expansion's interaction with nested frames is wrong, and it needs to be found before
the 10x is worth collecting. This is the largest measured gap left and it is currently
blocked on that, not on missing ideas.

### The letrec-compilation bug: a recursion argument becomes a hash table (round 74)

Last round found that compiling the evaluator's rewrites for named let gives a wrong
answer on a deep tree. This round narrowed it to a symptom that points at the cause.

Reproduced with everything else held constant. Depth 5 is correct, depth 6 is not:

    depth 1..5     pscm 4 13 40 121 364     guile same
    depth 6        pscm 37                  guile 1093

And with a statement between building the tree and walking it, it does not answer
wrongly -- it reports:

    Type error: expected pair or nil, but got hash-table

A *hash table* arriving where a list should be. Nothing in the program builds one, so
something is handing a compound object through a reference that should hold a list.
That is consistent with the expansion corrupting structure: `expand_letrec` rebuilds
the body by copying each form into fresh nodes, and `expand_let` for the named form
reuses `l->next->next->data` as the body. The pieces that matter are shared AST nodes,
and earlier rounds established that the tree must stay immutable during evaluation
because a macro can hand the same node to two evaluations.

Why it took a deep tree to show: depths 1 to 5 are exercised by the shallow cases in
the test suite, and the corruption needs enough recursion for the reused object to be
something other than what it was first.

**Not fixed, and not guessed at.** The next step is to instrument what object is passed
at the failing call and where it was created, rather than to adjust the expansion until
the number matches -- the previous rounds' pattern of trying variations without
measuring is what produced three wrong diagnoses in this same area.

Reverted; the compiler still has no `letrec` branch, and the 10x from round 73 stands
uncollected until this is understood.

### Round 75: instrumented, and the fault is in the walk not the tree

Instrumenting `type_error` and `scm_c_make_hash_table` gives the two facts needed:

    hash table created:  scm=0x104ad30c0  value=0x104ad3060
    type_error received: scm=0x104addbc0  type=13 (HASH_TABLE)  value=0x104ad3060

Same underlying table, different wrapper -- and the second wrapper is a genuine
HASH_TABLE SCM, not a mis-tagged list. So a real hash table object is being passed
where a list belongs; it is not stray memory being read through a bad pointer.

The tree itself is intact. Printing it immediately before the walk gives the correct
structure (`node`, length 4, three correct subtrees), and the walk over a depth-5 tree
also gives the right answer. So the corruption is created *during* the walk, by the
compiled form of `cnt` -- specifically in the `let lp` loop that walks each node's
children.

Where that leaves it: the hash table is not built by the compiler (`let.cc` and
`bytecode.cc` create none), so it is an object that already existed -- most likely the
module or macro tables -- reached through a reference the expansion rewrote. The next
step is to log the stack contents at the failing `(car c)`, which names the parameter
the walk is holding, rather than to keep instrumenting object headers.

Reverted. Two rounds of diagnosis have produced no code change, and this is the third
attempt at this area overall (rounds 51, 58, 73) -- worth noting that all three failed
the same way: the expansion rewrite, applied to the compiler, changes behaviour in a
way that only shows on inputs deeper than the test suite uses.

### Round 76: the trigger is a three-way branch, not depth

Last round's plan was to check AST sharing in the expansion. That turned out to be
clean -- `expand_let` on a named let returns a `let` with three forms and the right
head -- so the fault is in the *compiled* form, and this round isolated exactly which
input triggers it.

    forced interpreter, depth-6 tree       1093     correct
    compiled,           depth-6 tree         37     wrong

So it is a compiler bug, not a semantic difference. Then, holding the walk fixed and
varying only the tree's shape:

    depth 3, 4, 5                           40 121 364            correct
    depth 6, linear (one child)             7                     correct
    depth 6, binary (two children)          127                   correct
    depth 6, three children                 error / wrong         WRONG
    depth 6, four children                  error                 WRONG

and a flat node with three children is correct (4). What distinguishes the failing
cases is a **three-or-more-way branch whose children are themselves branches** -- that
is, a `let lp` loop that calls `cnt` recursively three times before its own recursion
completes.

That is a frame-interaction condition, not a depth or size limit: binary trees of the
same depth and node count are fine, and so are wide flat nodes. It points at the
already-fragile area found in round 73 -- the compiled form of a named let whose body
re-enters the enclosing procedure -- rather than at the expansion.

Reverted. The next step is to build the failing tree shape by hand (a node with three
sub-branches, hand-expanded rather than via `expand_let`) and see whether the bug
survives without the expansion involved at all. If it does, this is a VM defect in
`CallSelf`/`TailCallSelf` frame reuse and has nothing to do with `letrec` -- which
would explain why three attempts at the expansion never fixed it.

### Round 77: the VM is not at fault, and the named-let expansion nests a letrec

Last round's hypothesis was that this might be a VM frame-reuse defect unrelated to
`letrec`. It is not. Three facts settle it:

    three-way walk, plain functions, no let          1093 correct, compiled
    three-way walk, plain let + helper functions     1093 correct, compiled
    three-way walk, hand-written let + set! + lambda 1093 correct, compiled *and*
                                                     with the expansion enabled

So `CallSelf`, `TailCallSelf` and the frame array handle this shape correctly; the
hand-written form of exactly what the expansion is supposed to produce is right.

What the instrumentation did show is the shape of the expansion itself. `expand_let`
on a named let yields

    let
      form0: ((lp <init>))            <- the bindings list
      form1: (letrec ((lp (lambda ...)) (lp ...)))   <- a Letrec *inside* it

so a named let expands to a `let` whose body starts with a `letrec`, not directly to
`let + set!` as I assumed in rounds 73-76. That is why enabling `expand_let` alone
changed nothing useful: the `letrec` it produces still had no compiler branch. Enabling
both does compile it -- and still gives 37 on the deep tree, so `expand_letrec`'s own
output is where the difference from the hand-written form lies.

Reverted. The next step is to compare `expand_letrec`'s output against the hand-written
`(let ((g #f)) (set! g <lambda>) ...)` node by node rather than by eye -- the printed
form has a bindings list whose shape I misread once already this round.

### Round 78: `letrec` alone works; `expand_let`'s temporaries collide

Two findings, one of them a real bug in the source that has been there throughout.

**`expand_letrec` by itself is correct.** Enabling only the `letrec` branch:

    (letrec ((g (lambda (x) x))) (g 1))     1        compiled
    three-way tree, depth 6                 1093     compiled
    whole suite                             62/62

So the `letrec` rewrite is sound and could be enabled now. The 10x from round 73 is
*not* recovered by it, because the walker in that benchmark uses a **named** let, which
is a different rewrite.

**`expand_let` names its temporaries with a per-call counter.** Reading the code rather
than the output found it:

    int temp_counter = 0;                       // line 124, inside the function
    snprintf(temp_name, sizeof temp_name, "__temp_%d", temp_counter++);
    SCM *temp_sym_scm = create_sym(temp_name, strlen(temp_name));

Symbols are interned, so `__temp_0` from one expansion is the *same symbol* as
`__temp_0` from any other. Two named lets -- or one named let inside a recursive
function, where the expansion is reached more than once -- share that temp and
corrupt each other. That is exactly the shape that failed: a `let lp` whose body calls
the enclosing procedure.

Changing it to `static` did change the failure (from "got unknown" to "got symbol"),
so the temporaries are implicated, but it does not fix it -- something else depends on
the same naming. Both reverted.

The next step is narrow and mechanical: give the temporaries genuinely unique names
(`scm_c_gensym`, already available) rather than a counter, and see whether that is
enough on its own. Worth noting that this is the first round to read the expansion's
source rather than print its output, and it found the bug the output did not show.

### letrec compiles (fb3c4f9)

    (letrec ((g (lambda (i acc) (if (= i 0) acc (g (- i 1) (+ acc i)))))) (g n 0))
    300,000 iterations      pscm 0.01      guile 0.03

The compiler had no `letrec` branch at all, so any procedure containing one ran
interpreted. It now rewrites it the way the evaluator does, and round 58's change to
`eval_set` -- naming and compiling a procedure assigned to a name -- is what makes the
self call resolve.

**The named-let rewrite is deliberately not enabled**, and the reason is the useful
part of this round. `expand_let` names its temporaries with

    int temp_counter = 0;                      // per call
    snprintf(temp_name, sizeof temp_name, "__temp_%d", temp_counter++);
    SCM *temp_sym_scm = create_sym(temp_name, strlen(temp_name));

Symbols are interned, so `__temp_0` from any expansion is the *same symbol*. A named
let inside a recursive function -- the shape round 73 measured at 10x -- therefore
shares its temporary with every other expansion and reads the wrong value. That is the
bug five rounds were circling: it was never in the VM (round 77 disproved that with a
hand-written expansion that works), and it was not in `expand_letrec` (this round
enabled that alone and the suite passes).

Matching the counter `static` changed the failure mode but did not fix it, so there is
a second dependency on the same naming. The clean fix is `scm_c_gensym`, which exists,
and is the next step -- kept separate from this commit because this commit is verified
and that one is not.

Six rounds (73-78) on one bug, and the value of them is mostly this: the answer was in
twenty lines of `let.cc`, visible by reading it, and no amount of printing the
expansion's *output* showed it.

### Round 79: the temporaries were one defect; there is another

Fixed the interned-temporary collision from round 78 with `gensym` (155fefb), then
re-enabled the compiler's named-let branch to see whether that was enough.

    three-way tree, depth 5    compiled 364    correct
    three-way tree, depth 6    compiled error  interpreted 1093

So one defect is gone and another remains. What narrows it further:

  * the **interpreter gets the same expanded tree right** (1093). `expand_let`'s output
    is therefore semantically correct; the compiler mishandles it.
  * the **hand-written expansion compiles and is right** --
    `(let ((lp #f)) (set! lp (lambda (c n) ...)) (lp (cdr t) 0))` at depth 6 gives 1093.
  * **nesting plain lets** to imitate the extra layer `expand_let` produces --
    `(let ((c0 ...)) (let ((n0 ...)) (let ((lp #f)) ...)))` -- is also right.

So the difference is not the extra `let`, not the temporaries, and not the VM. It is
something about the shape `expand_let` builds that the hand-written equivalent does not
have, and three attempts to guess which have now failed.

The next step has to be a structural comparison rather than another guess: dump both
bytecode functions instruction by instruction from the same program in its two forms
and diff them. That is mechanical and will show the difference directly, where reading
the expansion's output has not.

Kept: the `gensym` fix, which is correct on its own and removes a real symbol collision.
Not kept: the named-let compile branch, which still produces wrong answers.

### Round 80: the bytecode diff, and what it shows

Did what last round said instead of guessing. The two forms of the same walker, both
compiled, dumped side by side.

`letrec` form -- correct, returns 1093:

    locals: t, lp
     5 Const 1 ; 6 Const 2 ; 7 SetLocal lp        <- the #f placeholder
     8 MakeClosure 0 ; 9 SetLocal lp
    12 LocalRef lp ; 13 LocalRef t ; 14 CallBuiltin1 (cdr)
    16 CallValue 2 ; 17 CallGeneric2 (+ n ...) ; 18 Return

named let -- wrong:

    locals: t, g1, g0, lp
     6 LocalRef t ; 7 CallBuiltin1 (cdr)  <- g0's init, pushed first
     8 Const 2                            <- g1's init
     9 SetLocal g1
    10 SetLocal g0                        <- takes the *other* arm's value
    13 MakeClosure ; 14 SetLocal lp
    17 LocalRef lp ; 18 LocalRef g0 ; 19 LocalRef g1 ; 20 CallValue 2

So the two temporaries `expand_let` introduces are initialised in one order and read
back in the other: the compiled `let` assigns `SetLocal g1` before `SetLocal g0` after
pushing g0's value first, so each temporary gets the other's value. The lambda's
parameters are then bound from the wrong locals.

**And the hand-written equivalent is correct** -- including a hand-written version of
this exact three-level `let` nesting (round 79) -- so it is not the shape, it is the
order `expand_let` puts the bindings in versus the order the compiler assigns them.

That is checkable in one place next round: the compiled `let` assigns slots in reverse
binding order, so if `expand_let` builds its binding list back-to-front relative to the
`temp_params` list it passes to the call, the two disagree. Reading the construction of
`temp_bindings` against `temp_params` in let.cc is the whole of the remaining work.

Also fixed this round: `bytecode_dump` printed "?" for CallGeneric3/4/N because its
name-table bound was hard-coded at 30 while the enum had 33 entries (28a73d4). Every
dump in this investigation had been ending in "? 0", and I could not tell whether that
was an unknown opcode or a terminator -- which is part of why this comparison was not
made four rounds ago.

### Round 81: the bytecode is correct, and the frame budget is not the limit

Last round's pointer -- compare the binding order of `temp_bindings` and `temp_params`
-- was checked first, and it is correct: both are appended in the `argl` order, so the
two lists agree. Reading the compiled output settles it:

     6 LocalRef t
     7 CallBuiltin1 (cdr)     <- g0's value on the stack
     8 Const 2                <- g1's value (0) on the stack
     9 SetLocal g1            <- pops 0, correct
    10 SetLocal g0            <- pops (cdr t), correct

**My reading of this dump last round was wrong.** `SetLocal` pops, so assigning g1
before g0 is right when g0's value was pushed first. The binding order was never the
bug, and the bytecode for this function is correct instruction for instruction --
including `MakeClosure`, `SetLocal lp`, `LocalRef lp/g0/g1`, `CallValue 2`.

So the function compiles correctly and still answers wrongly at depth 6. Two more
things are now excluded:

  * **the frame budget.** Counting `Op::CallValue` executions: 3706 at depth 5 (right)
    and 4801 at depth 6 (wrong) -- within sight of `MAX_VM_FRAMES = 4096`, which looked
    like the explanation. Raising it to 16384 changed nothing and the error persisted.
  * **`kBytecodeTooDeep`.** Instrumented at zero occurrences for the failing run.

The error at depth 6 is `expected pair or nil, but got symbol`, so an argument inside
the walk holds a symbol where a list belongs -- and depth 5, with 3706 calls, is fine.
A correct bytecode sequence that fails only past a few thousand nested calls points at
runtime state carried across frames rather than at code generation, which is a
different search from the last nine rounds.

Both probes reverted; the tree is unchanged this round apart from the documentation.

### Round 82: what the last probe established, and the decision to stop

The probe ruled out the two remaining shapes the bug could have been:

    flat list, 3000 elements, one named let       3001    correct
    binary tree, depth 6, 127 nodes                127    correct
    chain of 40 nested named lets, one branch        1    correct
    three-way tree, depth 2, 3                        13, 40   correct
    three-way tree, depth 6, 1093                   WRONG

So it is neither the number of calls, nor the depth alone, nor the named let nested
inside itself. It needs **a three-or-more-way branch whose children are themselves
branches, nested several levels deep** -- the product of depth and branching, not
either one.

**Decision: this line stops here.** Ten rounds (73-82) went into it and the last four
produced no code change. What they did produce, and what should be trusted:

  * `letrec` now compiles (fb3c4f9, 0.01 vs Guile's 0.03 on a 300k loop) -- that is
    real and shipped
  * named-let temporaries no longer collide with each other (155fefb) -- real and
    shipped
  * the frame budget, `kBytecodeTooDeep`, the VM's frame reuse, the expansion's output,
    the compiled bytecode and now flat/wide/binary/chain shapes are all excluded with
    evidence

What is *not* established is any fix for the three-way case, and the 10x from round 73
stays uncollected. The value of continuing is now clearly below the cost: nine
hypotheses in a row were disproved, three of my own readings of diagnostic output were
wrong (rounds 78, 80, 81), and the blocker is a shape-specific interaction that would
need a proper understood model of the frame array rather than more probes.

The named-let compile branch is therefore left disabled, with a regression test
(8f003f1) pinning the correct answer for the case that exposes it, so a future attempt
that lands it will fail the suite instead of silently returning 37.

### `cond =>` compiles (d7371d1)

Round 82 stopped the named-let line. This round looked at a different question -- how
pscm does on a program shaped like what TeXmacs actually runs -- by writing a small
Scheme interpreter in Scheme and timing it: 2.8x slower than Guile.

Two constructs accounted for that, and only one of them was fixable:

    (cond ((assq 'a x) => cdr) (else 'no))     before 0.32   after 0.08   guile 0.08
    (apply + lst)                              correctly left alone (round 68)

The compiler's `cond` branch built `(if test body rest)` and had no case for `=>`, so
`(=> receiver)` was compiled as a body, failed, and the failure rejected the whole
procedure. And `(cond ((assq ...) => cdr))` is *the* idiomatic alist lookup, so this
made a very ordinary shape run interpreted.

Compiled as: test, Dup, store one copy in a fresh slot, JumpIfFalse to the rest,
evaluate the receiver, load the stored value, CallValue 1. The Dup is load-bearing --
SetLocal pops and so does JumpIfFalse, so storing before testing left the stack empty
and the condition was popped from under the preceding expression. That was the first
version, and it produced a wrong answer rather than a crash.

The lesson from round 82 held here too: the way in was a program written to look like
real work, not a micro-benchmark. Three of the last five rounds' gains came from that,
and none of them from profiling.

### Round 84: `apply` with a builtin -- a 2.7x win that cannot be landed as-is

Continued the realistic-program approach with a markup processor (split words on a
separator, render a document tree). It ran at 0.07 against Guile's 0.03, and the
function shaping it was

    (define (render t)
      (cond ((string? t) t)
            ((node? t) (apply string-append (map (lambda (k) (render k)) (cdr t))))
            (else "")))

which was interpreted because of `(apply string-append ...)`.

**The two changes it needs, measured:**

    1. allow a builtin as an apply target in the compiler
    2. call it in Op::ApplyProc instead of returning kBytecodeTooDeep

Together those took `(apply string-append kids)` in a loop from 0.08 to 0.03, against
Guile's 0.02 -- a real 2.7x, and the first time this has been worth doing (round 68
measured the same change as *slower*, because there the fallback re-evaluated the
arguments; calling the builtin in the VM removes that).

**And they break the program they were meant to speed up.** With both in place,

    (render (list 'node "x"))    depth 1      Stack overflow

`deep2.scm` at depth 1, where the unmodified build returns 1. So the VM path for
`apply`-with-builtin re-enters something it should not, and compiles a function that
recursion makes unusable.

Reverted, both parts. The markup workload stays at 0.07.

Worth recording that this is the second time in three rounds that a change which is
correct on a small case and fast on a benchmark is wrong on a realistic one -- and that
this time the realistic program was what caught it. The benchmark (`(apply
string-append kids)` in a loop) passes; a one-node document tree does not.

The next step, if this is picked up: instrument `Op::ApplyProc`'s builtin path to count
re-entries for a single-node render, rather than reading the dump again. The dump looks
right -- `LoadFree`, `MakeClosure`, `CallBuiltin1` for cdr, `CallVararg` for map,
`ApplyProc 0` -- and last round's lesson was that my reading of a dump can be wrong.

### Round 85: the real limit is 3.1 MB per VM entry, not the recursion

Chased the round-84 regression properly by instrumenting the stack check instead of
reading a dump. What it shows is not a bug in the apply change at all:

    plain map over a compiled lambda        works
    recursion inside map, depth 1           wrong answer (0 for 1)
    recursion inside map, depth 2           Stack overflow
    same program under Guile                correct at depth 3

**This reproduces with the tree untouched** -- no `apply`-with-builtin change involved.
Instrumenting the watermark:

    stack after ordinary evaluation          1,448 bytes
    stack inside a map callback          3,246,424 bytes
    one level deeper                     6,491,800 bytes

So each entry into `bytecode_run` costs about **3.1 MB of C stack**, which is exactly
its two local arrays:

    VmFrame frames[4096]     1.09 MB
    SCM *stack[262144]       2.00 MB

Round 59 added a 4 MB check on evaluator stack depth, which is smaller than two VM
entries -- so any program that nests `map` (or anything else routed through C++ into
the VM) deeper than one level trips it. Raising the limit to 7 MB crashes the process
instead, because the real stack is 8.1 MB.

**So the tree has a known defect independent of this round's work**: a VM entry costs
3.1 MB, and two nested entries cannot fit. That is why the round-84 change looked like
it broke recursion -- it made `render` compiled, which put it *into* the VM, and the
`map` callback then needed a second entry.

Not fixed. The fix is to move those arrays off the C stack (a single static buffer, or
one allocated once per top-level evaluation), which needs the recursion argument
re-checked: round 8's notes record that a static array made GC miss the environments,
because the collector finds roots by scanning the C stack. That is the constraint to
solve, not a detail.

The apply-with-builtin change stays reverted; it is a real 4x on its own (0.08 to 0.02
against Guile's 0.02) but lands on top of this and makes the failure easier to hit.

### Round 86: moving the VM arrays off the C stack works, and call/cc is what blocks it

Implemented last round's plan. Two changes:

  * `gc_set_vm_roots(void *block, size_t bytes)` -- marks a block as a root by word,
    the same shape as the small-int cache and the symbol intern table, so a frame
    array outside the C stack is still visible to the collector.
  * `bytecode_run` takes its `frames` and `stack` from a shared two-slot region
    instead of locals, with a guard that releases the slot on the way out.

**It fixes the failure.** With the arrays off the C stack, recursion inside `map`:

    g(2)   was Stack overflow   now 0     guile 0
    g(3)   was Stack overflow   now 0     guile 0
    g(5), g(10)                 now 0     guile 0

`g(1)` was already 0 and I misread it as a failure at first -- `(g 1)` is
`(car (map (lambda (x) (g 0)) (list 1)))`, which is 0, not 1.

**And `check-cont` fails**, on cont_test_3.scm -- the call/cc generator. That is the
blocker: a continuation re-enters `bytecode_run` *after* the frame that captured it has
returned, so the guard has already given its slot back and the re-entry finds a
different one (or none). Locals on the C stack were immune because a continuation
cannot outlive the frame that owns them; a shared block has no such guarantee.

So the two-slot region is the wrong shape for call/cc. Either the region has to be
reference-counted per captured continuation, or continuations need to carry their own
frame storage -- both are real designs, not adjustments. Reverted; the GC hook was
pure infrastructure with no caller once the VM change went, so it went too.

What this round establishes, and it is worth having: **the 3.1 MB per VM entry is
fixable, the fix is small, and the only thing standing in the way is how continuations
own frames.** That is a much sharper statement of the problem than round 85 could make.

### Round 87: shrinking the arrays raises the limit but cannot remove it

Round 86's plan was reference-counting the region for continuations. Reading the
continuation code first showed that would not work: `scm_make_continuation` copies the
C stack from `cont_base` to the current frame pointer, so the VM arrays are captured
*because they are on the C stack*. Move them to a shared block and a continuation
restores a snapshot that no longer contains them -- the failure `check-cont` reported
last round. Refcounting the block's lifetime does not help; the contents are what is
missing.

**Measured the real sizes instead.** Instrumenting peak use across workloads:

    workload     peak value-stack    peak frame depth
    base2              3                   0
    chain              3                   1
    rp3              204                 201

against capacities of 262144 and 4096 -- under 0.1% used. So the arrays are hugely
oversized, and shrinking them is the cheap move:

    MAX_VM_STACK  262144 -> 32768     2.00 MB -> 0.25 MB
    MAX_VM_FRAMES   4096 -> 1024      1.09 MB -> 0.27 MB
    per entry     3.09 MB -> 0.52 MB

**That works, up to a point:**

    recursion inside map, depth 1, 2, 3, 5     correct
    recursion inside map, depth 10             Stack overflow

because each nested entry still costs ~0.52 MB against a 4 MB budget. Instrumented at
the limit: 3,852,904 bytes, then 3,853,384, then 4,402,712 -- a 550 KB step per level.

So the arrays being oversized is a real finding worth acting on eventually, but it
does not solve the class: **any per-entry cost on the C stack has a depth limit**, and
the only real fix is getting them off it, which needs continuations to own their VM
frames. Same blocker as round 86, now with the numbers that rule out the cheap version.

Reverted. The sizes are the useful output of this round.

### Round 88: the arrays are correctly sized, and shrinking them overflows

Round 87 suggested the arrays were "hugely oversized" on the evidence that a few
workloads peak at 3 to 204 slots. Measuring the whole suite instead shows why that was
the wrong sample:

    regression_tests.scm     max_sp = 4098    max_depth = 4095
    everything else measured         3-7                 0-201

`(length (build-list 4000))` -- the deep-recursion case added in round 45 -- fills the
frame array exactly. So `MAX_VM_FRAMES = 4096` has no slack to give: it is the budget
that makes 4000-deep recursion work at all, and the header comment says as much.

Tried shrinking `MAX_VM_STACK` to 64 K anyway (a 16x margin over the 4098 peak, 1.5 MB
saved, suite still passing). The margin is misleading, because the peak depends on how
many operands a frame holds, not on how deep it is:

    (+ 1 (+ 2 (+ 3 ... (+ 29 (f (- n 1))) ...)))  at n = 3000
      MAX_VM_STACK = 64 K     "bytecode: value stack overflow"
      MAX_VM_STACK = 256 K    1305000, correct

Each of 30 nested calls keeps its own operands live on the value stack at once, so the
requirement is depth x operands-per-frame, and 4096 x 64 slots is what covers the
shapes that appear in practice. The arrays are correctly sized and the "oversized"
reading was an artefact of testing only narrow expressions.

Reverted; nothing changed this round. Recording it because the sizes were the one
promising cheap move left from rounds 85-87 and it is now closed with a reproduction.

### Round 88 addendum: what the test attempt itself showed

Trying to pin the sizing with a regression test produced a useful demonstration of the
point, even though the test could not be added:

    (build-list 4000)                        passes
    (+ 3 (+ 2 (+ 1 (ns (- n 1))))) at n=4000 overflows when appended to the same file

in the *same* file, at the same depth. The first keeps one operand live per frame; the
second keeps three, because each nested `+` is still waiting for its right operand when
the recursive call is made. So `MAX_VM_STACK` really is depth x operands-per-frame, and
a test that only measures depth would happily pass after the array was cut to a quarter.

The test could not be landed: `regression_tests.scm` already runs 4000 levels of
recursion and sits close to the evaluator's 4 MB budget, so appending a second deep case
overflowed for an unrelated reason. A separate test file was tried and lit reported an
empty stdin for it -- the same harness problem that made round 88's first readings
untrustworthy, and not worth debugging for one test. Recorded here instead, with the
numbers.

### Round 89: an arithmetic type error that returned a number (d07d105)

    (+ 1 "x")     was 4375554865    now "Type error: expected number, but got string"
    (+ 1 'a)      was 4341525393    now "Type error: expected number, but got symbol"

`BinaryOperator::run` guarded its integer path with `assert(is_num(lhs))` and the same
for `rhs`. Release builds compile those out, so the operand's `value` -- a pointer, for
a string or symbol -- was reinterpreted as an int64 and added. The result looked like a
number, differed between runs, and no error was raised.

`-` and `*` were fixed by the same change, since they share that operator. `/`,
`quotient`, `modulo` and `max` were checked separately and already reported errors
correctly.

**How it was found.** The whole suite was run in both modes and diffed for the first
time: every suite agreed except cont_test_13.scm, which differed only in the printed
addresses of continuation objects -- not a defect. Probing the error paths next is what
turned it up, by contrast: `(car 5)` and an unbound variable both went through `catch`
correctly, `(+ 1 "x")` did not.

The check costs one tag comparison per operand, replacing two asserts in the same
position; the arithmetic benchmarks are unchanged (fib 0.11, chain 0.26, rp3 0.09,
named let 0.11).

This is the kind of defect that survives a green test suite indefinitely: no test
compared a result against Guile for an ill-typed operand, because writing that test
requires knowing to try it.

### Round 90: floats printed with the wrong precision (338f018)

    3.141592653589793          was 3.1415926535898        now 3.14159265358979
    1.7976931348623157e308     was 1.7976931348623e+308   now 1.79769313486232e308
    1e300                      was 1e+300                 now 1.0e300
    0.0, -0.0                  was 0, -0                  now 0.0, -0.0

A comment in print.cc said `%.14g` matched Guile's precision. It does not: Guile prints
15 significant digits and writes exponents without the "+" or leading zeros the C
library emits. So a float read, printed and read again came back as a *different
double*, and every program comparing output with Guile's disagreed.

That includes this repository's own tests: `math_tests.scm` expected
`(sqrt 3)` = `1.7320508075689`, which was the %.14g rendering. Guile gives
`1.73205080756888`. Both expectations were corrected here.

Zero needed its own path -- the integer-valued shortcut casts to int64, which turns 0.0
and -0.0 into 0 and loses the sign.

Found by continuing round 89's approach: compare results against Guile across edge
cases rather than looking for slow code. The first probe (`exact->inexact 1/3`) differed
in the 14th digit and led straight here. Rounds 89 and 90 have now both come from this,
after four rounds (85-88) of a performance line that produced nothing.

### Round 91: sweeping the surface against Guile (b101507)

Wrote a comparison harness -- run the same snippet under both implementations, print
only the disagreements -- and swept strings, lists, vectors, characters and exceptions.

    length '(1 . 2)     was 2          now "length: argument must be a proper list"
    string-null?        was unbound    now defined
    error               was unbound    now defined

**The third is the one that matters, and it explains a class of false passes.** `error`
was not defined at all, so `(error "boom")` raised "unbound variable: error" -- and the
obvious test for it

    (display (catch #t (lambda () (error "boom")) (lambda args 'caught)))

**passes either way**, because the unbound-variable error is caught by the same handler.
A missing `error` is therefore invisible to any test written in the usual style; it
takes comparing the *payload* catch receives, not just its success.

Character operations, dynamic-wind ordering, call/cc escape, values, and `map` over
several lists all agreed with Guile. `vector-grow` and `delete-duplicates` are absent
from both, so they are not gaps.

Also fixed: an uncaught `(error "boom" 42)` printed only "boom:", dropping the
irritants. It now prints "boom: 42".

Nothing measured slower: fib 0.12, chain 0.27, rp3 0.09.

### Round 92: expt hung the interpreter, and eight math functions were absent

Continuing the Guile comparison over numerics.

    (expt 2.0 0.5)     HUNG, killed after 5 s      now 1.4142135623731
    (expt 2 -1)        0                           now 1/2
    (exp 0), (log 1), (sin 0), (cos 0), (tan 0), (asin 0), (acos 1), (atan 0)
                       all "symbol not found"      now all correct

`scm_c_expt` read `base->value` and `exp->value` as int64 unconditionally. In a float
that field holds the double's *bit pattern*, so `0.5` became 4602678819172646912 and
the multiply loop ran until the process was killed. **Any float exponent hung the
interpreter** -- not an error, not a wrong answer, a hang, which is the worst of the
three for a host embedding it. Rewritten with `pow` for floats and exact
exponentiation by squaring for integers and ratios.

Eight elementary functions were simply missing. No amount of performance work helps
a program that cannot call `sin`.

`(expt 0 -1)` is matched to Guile's 0 rather than raised, even though `(/ 1 0)` is an
error in both. Deliberate: the target is a replacement for Guile 1.8, quirks included.

**Three rounds of comparison (89, 91, 92) have now found**: arithmetic returning garbage
on a type error, floats printed with the wrong precision, `error` missing in a way no
catch-based test could notice, `length` accepting improper lists, `string-null?` absent,
`expt` hanging, and eight math functions absent. None of these were visible from
profiling, and all of them would stop a real program sooner than any of the
micro-optimisations the earlier rounds pursued.

### Round 93: escaped symbol names (3bc88ac, 7f0f028)

    (write (string->symbol "a b"))                  was `a b`     now `#{a\ b}#`
    (read (open-input-string "#{a b}#"))            was a parse error, now `a b`

A symbol whose name contains whitespace or a parenthesis printed raw, so writing and
reading it back produced a *different* value -- `a b` reads as two symbols. Guile marks
those names with `#{...}#`.

**The reader half is subtle and worth recording.** The same `#{a b}#` text already
worked in a file and failed through `(read (open-input-string ...))`. The difference is
that a file goes to the parser whole, while `read` on a port splits the expression
itself -- counting parentheses and string quotes only -- so the space inside `#{...}#`
looked like the end of the expression. The splitter now tracks `#{` as an atom.

Worth noting what this pair of fixes does *not* promise: Guile's own `#{...}#` is a
printing form, not a round-trip one. Writing the symbol `a b` and reading it back gives
`a\ b` in Guile itself, with `(eq? s back)` false. Matching that exactly is the goal of
a drop-in replacement, and promising better would be a difference in the other
direction.

Also checked this round and found already correct: `do` loops, named let, `define-macro`,
`call-with-output-string`, `with-output-to-string`, `open-input-string`,
`get-output-string`, and `write`'s escaping of quotes, backslashes, newlines and tabs.

### Round 94: improper lists again, and optional arguments (7cc382e, c8512d6)

    (reverse (cons 1 2))       was (2 1)       now an error
    (append (list 1) 2)        was (1 2)       now (1 . 2)
    (append 2 (list 1))        was (2 1)       now an error
    (string-copy "ab" 1)       was an error    now "b"
    (string-copy "abcd" 1 3)   was an error    now "bc"

The first three are round 91's `length` defect again: a helper walks a list, stops at
the last cell and never looks at what the cdr holds, so an improper list is treated as
as a proper one. `reverse` had it verbatim; `append` had the mirror-image mistake, which
is treating a bare last argument as an element instead of as the tail.

`string-copy` simply took one argument where Guile takes up to three.

**What found them.** Not profiling, and not the test suite: asking what each builtin does
when its argument is the *wrong shape*, or when an optional argument is present. Five
rounds (89, 91, 92, 93, 94) have now produced twelve defects this way, and none of them
would have shown up in a profile -- they are all either refusals, wrong answers, or
wrong structures.

**Left deliberately**: `#:keyword` reads as the plain symbol, so `(eq? #:foo 'foo)` is
#t here and #f in Guile. Fixing it properly needs a keyword type, and `define-module`
locates `#:use-module` by reading the symbol name directly -- the reach is wider than
the gain, and it needs its own round rather than being tacked onto this one.

### Round 95: five more SRFI-13 string helpers (40e86ef)

    (string-count "aab" #\a)          missing -> 2
    (string-reverse "abc")            missing -> "cba"
    (string-take "abc" 2)             missing -> "ab"
    (string-drop "abc" 2)             missing -> "c"
    (string-map char-upcase "abc")    missing -> "ABC"

All five absent, so string code written against SRFI-13 -- routine in Guile programs --
could not run.

`string-map` is deliberately restricted to one string. Guile 1.8's second argument is a
*start index*, so `(string-map f "ab" "cd")` is an error there, not a two-sequence map.
Accepting the two-sequence form would let pscm run code that Guile rejects, which is the
failure mode this comparison is meant to catch in the other direction.

**Verified as already correct**: optional arguments on vector-ref, list-ref, substring,
vector->list and number->string; empty-input behaviour of car, cdr, vector-ref,
string-ref, list-tail and `(apply max '())`; and the SRFI-13 search functions
string-any, string-every, string-index, string-rindex, string-contains, string-prefix?,
string-suffix?, string-pad, string-pad-right, string-trim and its two variants. That is
a much longer list than the failures, which is the point of sweeping rather than
guessing.

Six rounds (89, 91, 92, 93, 94, 95) have now produced seventeen defects and eight missing
group of functions between them, all from asking "what does Guile do here" rather than
"what is slow".

One thing left alone deliberately, from round 94: `#:keyword` reads as a plain symbol.
It needs a keyword type and `define-module` reads the symbol name directly to find
`#:use-module`, so it wants a round of its own.

### Round 96: keywords, in three separate defects (f8a578a, f11cd4b)

    (eq? #:foo 'foo)      was #t       now #f
    (symbol? #:foo)       was #t       now #f
    :foo (printed)        was #:foo    now :foo
    (list :plain #:kw)    was an unbound-variable error   now (:plain #:kw)

The round after round 94's note that keywords wanted their own round. Three defects, not
one:

  * `#:foo` read as the plain symbol `foo`, so a keyword and an ordinary symbol were the
    same object. Keywords are now stored as a symbol whose name carries a reserved
    " #:" prefix -- a space cannot begin an ordinary symbol, so they cannot collide --
    and `symbol?` looks past the representation.
  * `:foo` printed as `#:foo`, although Guile 1.8 treats a leading colon as an ordinary
    symbol name. Three test expectations had been written against the wrong output.
  * neither form was **self-evaluating**. Guile returns the keyword; here both were
    looked up and reported unbound. The evaluator had a special case for names starting
    with ':' that the reader never produced, so the case was unreachable.

A real keyword type would be more faithful than a reserved name, but this reproduces
every observable Guile behaviour for them without touching type comparisons throughout
the codebase.

**The seven module tests broke when the reader changed** and were fixed by stripping the
prefix in `define-module`, which is what made this worth doing carefully rather than
quickly: `#:use-module` and `#:export` are how every module file in the tree declares
its dependencies.

### Round 97: numeric conversion (837596c)

    (string->number "#xff")      #f -> 255
    (string->number "1/2")       #f -> 1/2
    (number->string 1e10)        10000000000.0 -> 1.0e10
    (number->string 1e-10)       1e-10 -> 1.0e-10

`string->number` handled neither base prefixes nor ratios. The ratio case is the one
that mattered: **the reader produces ratios**, so `(number->string 1/2)` written to a
string and read back through `string->number` returned `#f` -- a value lost on a round
trip that Guile can do.

`number->string` used `%.1f` for integral floats and `%g` otherwise. Guile switches to
exponential form when the significant digits run out before the exponent, which `%.15g`
never does: `2e9` prints `2.0e9` but `1.25e9` stays `1.25e9`.

Both conversions now share the writer's rendering from round 90, so a value prints the
same through `display`, `write`, `number->string`, and back through `string->number`.

**Verified as already correct**: %, quotient/modulo/remainder with negative operands,
round on halves, truncate, exact?/inexact?, gcd/lcm, expt after round 92, abs.

### Round 98: the file system was missing (05cdcea)

file-exists?, delete-file, rename-file, access?, basename and dirname -- all absent,
while open-input-file and open-output-file worked. A program could open a file and
close it but could not ask whether it was there or remove it afterwards.

**Two false signals had to be got past, and both are worth recording.**

The first is the recurring one: probing with

    (display (catch #t (lambda () (delete-file p)) (lambda args 'caught)))

reports `caught` whether the function exists and failed or does not exist at all,
because an unbound variable raises an error `catch` handles just the same. Third
appearance this session, after `error` (91) and `raise` (here, which turned out to be
absent as well). **Calling the name directly is the only way to tell.**

The second was my own tooling: checking output with `strings` made `(display #t)` look
like it printed nothing, because `strings` drops runs under four characters. I spent
several steps on a boolean-printing defect that did not exist; `od -c` showed `#t` was
there all along. The lesson is to verify with a tool that shows everything before
believing a blank.

`raise`, `with-exception-handler` and `raise-continuable` remain absent, and that is
deliberate: Guile 1.8 answers `(raise 5)` by crashing and `(raise 'x)` with a type error,
because its `raise` expects an exception object. `catch`/`throw`/`error` are the working
path there and here. Giving pscm a full exception-object type is a different piece of
work from filling in gaps.

### Round 99: with-output-to-string never captured anything (612d864)

    (with-output-to-string (lambda () (display "hi") (display 42)))
      was  "hi42" on the terminal, "" returned      now "hi42" returned

`display` with no port calls `print_ast`, which writes through `printf`. The redirect
swapped the Scheme current-output-port and not the C stream, so the ordinary case -- no
port -- skipped the redirect completely. Leftover, the captured string was always empty.

**The test for it had been written against the broken output.** It expected `hi42""`,
which is the leaked text followed by the empty return value; the correct expectation is
`"hi42"`. A test can pin a bug as easily as a behaviour, and only reading the output as a
whole makes that visible -- the two forms differ in ordering, not in any single line.

**Three false positives from `catch` this round**, all of them the same trap:

    (catch #t (lambda () (some-name)) (lambda args 'caught))

reports `caught` for a function that is missing just as readily as for one that exists
and failed -- an unbound variable is an error like any other. It made `delete-file`,
`raise` and a dozen others look present in round 98. Calling the name directly is the
only reliable probe, and after three occurrences in two rounds that should be the default
rather than something to rediscover.

**And one false negative from my own tools**: judging output with `strings` hid `#t`
and `1` because it drops runs under four characters. Several steps went on a
boolean-printing defect that did not exist. Check what a tool discards before trusting
its silence.

Also checked this round and found already correct: define-macro with gensym, recursive
and higher-order macros, let/do/case/cond with =>, and/or, when/unless. `subvector`,
`vector-for-each` and `exact-integer?` exist in neither implementation, so they were
correctly not added.

### Round 100: an inventory, and six more names (7e2fa16)

Enumerated all 298 names pscm registers and probed Guile 1.8 for each:

  * **every registered builtin resolves** -- the registry has no holes
  * **Guile 1.8 provides all 298 except four SMOB accessors**, which are pscm's own
    extension

So the remaining gaps are not in what pscm registers but in what it never defined. Six
were added: sort-list, stable-sort, sort!, delv, delv!, string-index-right.

`string-fold` was attempted and **reverted twice**: the first version segfaulted by
chaining `make_list()` without a dummy head; the second reached the function but read
the wrong argument, and instrumentation showed `args` carries the procedure name first
-- four nodes for three operands -- which the fixes tried did not settle. Left out
rather than half-working: a function that crashes the interpreter is worse than one that
is absent, and Guile's `string-fold` is not common enough to spend more rounds on.

**The inventory is worth having** because it converts "what else might be missing" into
a bounded question. The answer for the builtin layer is now: nothing that this
comparison can find by name.

### Round 101: the closure call path is 15x the plain one

Verified the overall position first -- all six benchmarks of the round-60 suite now beat
Guile, by 1.4x to 3.0x:

    base2 0.12 vs 0.17   chain 0.27 vs 0.38   rp3 0.09 vs 0.16
    lp    0.12 vs 0.18   a     0.01 vs 0.03   b   0.01 vs 0.03

The one shape still behind is a closure called through a variable, and this round
isolated **why**, by holding everything else constant:

    (f 1) where f is a named procedure        0.06     Guile 0.09   (faster)
    (f)   where f is a closure               0.90     Guile 0.12   (7.5x slower)

    closures created but never called         0.05
    same loop, no closures at all             0.04

So creation is nearly free and the call is everything. Two more things are ruled out:

  * **not garbage collection.** Raising MIN_THRESHOLD from 8 MB to 64 MB changed 0.90 to
    0.87.
  * **not the interpreter fallback.** Counting `kBytecodeTooDeep` from `CallValue` gives
    zero over the whole run -- the VM executes all of it.

That leaves the cause read rather than measured: `Op::MakeClosure` calls `eval_lambda`,
which builds a procedure through `make_proc`, and round 53 deferred compiling each
closure to its first call. `pscm_try_compile` then compiles the body of **that procedure
object**. A loop that creates a fresh closure each iteration therefore compiles the same
lambda AST once per iteration.

The fix is to cache the compiled body against the `lambda` AST node rather than against
the procedure, so every closure made from one `(lambda ...)` shares its code -- the
bytecode depends on the AST, not on the captured environment. Not attempted this round:
the measurement is solid but the change touches the ownership rules that bytecode.cc
documents for `BytecodeFunction`, and a mistake there is a use-after-free rather than a
slow program.

**Tried, and reverted: a lookup table keyed on the lambda body.** Adding a
`std::vector<{SCM*, BytecodeFunction*}>` and scanning it in `pscm_try_compile`:

    closure call through a variable   0.84  ->  8.05

Ten times worse. The linear scan runs once per closure call, and every call is a miss
until the vector is long enough to be slow to search -- so the cache cost more than the
recompilation it was meant to avoid.

That does not weaken the diagnosis, it narrows the implementation: the sharing has to be
reached without a search, which means a field on the lambda node itself or a map keyed by
pointer. Both are more invasive than a vector, and neither was attempted here.

Worth recording as the third time this session a plausible optimisation measured slower
(the other two: the two-slot VM frames, which fixed map recursion but broke call/cc, and
the smaller VM arrays, which overflowed at 30 nested operands). The pattern is the same
each time: the cost being removed is real, and the mechanism introduced to remove it costs
more.

### Round 102: sharing compiled code between closures (4f5bd90)

    closure called through a variable    0.84  ->  0.06      Guile 0.12

Round 101 diagnosed this and failed to fix it: a `std::vector` scanned per call measured
8.05s, ten times worse than no cache, because the scan ran once per call and cost more
than the recompilation it avoided. The same sharing reached in constant time -- bodies
bucketed by pointer, and a hit written back onto the procedure so each procedure consults
the table exactly once -- gives the 14x.

**The change is only correct if sharing code does not mean sharing state**, so that was
checked explicitly before landing: three closures from `(mk 1)`, `(mk 2)`, `(mk 100)`
return `(1 2 100)`, and two counters built by the same `counter` procedure keep separate
counts `(1 2 1)`. Both are now regression tests.

Effect on the workload table, against Guile:

    fib 1.4x   chain 1.4x   rp3 1.8x   named let 1.5x   simple 3.0x
    closure call through a variable    0.06 vs 0.12     2.0x

Every benchmark in the suite is now faster than Guile 1.8. The one shape still behind is
`((mk k))` -- a closure call in operator position -- at 0.28 against 0.10, and that is
deliberate: compiling that form breaks call/cc coroutines (round 65), so it stays
interpreted.

**The two rounds together are the cleanest example this session of how to work on this
code.** Round 101 measured until one cause remained and the mechanism was clear; round
102 tried the obvious implementation, measured it worse, kept the diagnosis and changed
only the data structure. The failure was informative rather than wasted, because the
measurement said *why* (a lookup per call) rather than just *slower*.

### Round 103: where the whole thing stands

Full re-measurement, medians of five, comparing against Guile 1.8 on the same files:

    fib (base2)                     0.12  vs  0.17     1.42x
    chain                           0.27  vs  0.38     1.41x
    recursive higher-order (rp3)    0.09  vs  0.16     1.78x
    named let (lp)                  0.11  vs  0.18     1.64x
    simple calls (a, b)             0.01  vs  0.03     3.00x
    closure through a variable      0.06  vs  0.12     2.00x
    higher-order call through var   0.06  vs  0.09     1.50x

**Every workload in the suite is faster than Guile 1.8**, by 1.4x to 3.0x. The closure
case was 3x *slower* at round 60 and is 2x faster now.

**Two workloads remain slower, and both trace to the same architectural limit rather
than to anything unfound:**

  * a document-tree renderer using `(apply string-append (map ...))` -- 0.07 against
    0.03. The function stays interpreted because round 68's finding still holds:
    compiling `apply` with a builtin target routes it through a second VM entry.
  * the same, rewritten with a fold so it compiles -- `Stack overflow`. A VM entry costs
    3.1 MB of C stack (rounds 85-88 measured this and showed the arrays cannot simply be
    shrunk: `MAX_VM_FRAMES` is exactly the budget that makes 4000-deep recursion work,
    and `MAX_VM_STACK` needs to cover depth x operands-per-frame).

Re-tested this round whether round 102's closure sharing changed either: it did not.
Both need the VM's frame storage moved off the C stack, which is blocked on how
continuations own frames -- the same wall rounds 86 and 87 hit.

So the position is: **the interpreter is faster than Guile 1.8 everywhere it can
currently compile**, and the remaining gap is one architectural decision, not a missing
optimisation. Progress against the objective is recorded below rather than claimed as
complete, because "no known optimisation left that is not blocked on a redesign" is a
different statement from "nothing more can be done".

### Round 104: a named let halves the speed of real code

Looking for something outside the blocked architectural area, a prime sieve turned up the
largest practical gap since round 102:

    (define (prime? n)                       0.12     prime sieve, 30000
      (let lp ((d 2)) (cond ...)))                    Guile 0.06

    same algorithm, `(define (lp d) ...)`    0.06     Guile 0.07

**The named let alone accounts for the difference**, and it is not a subtle one: 0.12
against 0.06 for the same work, with the rewritten form matching Guile exactly. Every
function using `(let loop ...)` -- which is how a Scheme program writes a loop -- runs
interpreted, because the compiler refuses the form and the refusal covers the whole
enclosing procedure.

Each piece is fine in isolation, which is why earlier rounds missed it: `prime?` alone
measures 3.23 against Guile's 3.20, and `count-primes` alone 0.16 against 0.30. The cost
appears only when both are in one program, because neither compiles and both then run
interpreted.

Confirmed by direct probe rather than by inference:

    (define (f9 n) (let lp ((d 2)) (if (> d n) #t (lp (+ d 1)))))      INTERPRETED
    (define (f9 n) (cond ((> n 5) 1) ((= n 5) 2) (else 3)))           compiled

**Attempted and reverted.** The rewrite to what a named let means --
`(letrec ((name (lambda (var ...) body))) (name init ...))` -- compiles and returns the
right answer on a simple case (`(f 10)` = 45), and the procedure does become compiled.
But the sieve then fails with

    Type error: expected pair or nil, but got unknown

which is the same error round 78 hit when it tried the same rewrite through `expand_let`.
Two independent attempts at this rewrite now produce the same corruption, so the problem
is not the rewrite but something the compiler does with the letrec it produces -- the same
shape that rounds 73-82 spent ten rounds on and left open.

Reverted. Recorded because the cost is now measured on real code rather than on a
micro-benchmark: 2x on any program that writes its loops the idiomatic way.

### Round 105: a let-bound closure returns the first call's value

Chasing the named-let cost from round 104 turned up something much worse than a
performance gap -- a correctness defect, in a shape ordinary Scheme code writes all the
time:

    (define (f n) (let ((g (lambda () n))) (g)))

    (f 7) (f 8) (f 9)      pscm: 7 7 7      Guile: 7 8 9

Every call after the first returns the **first** call's value. The same defect makes the
letrec form wrong in exactly the way round 78 recorded:

    (define (f n) (letrec ((lp (lambda (i) (* i n)))) (lp 5)))
    (f 1) (f 2) (f 10)     pscm: (5 5 5)    Guile: (5 10 50)

which is the root of "depth 6 gives 37" from rounds 73-82, and of this round's prime
sieve returning 45 for every input.

**What it is not.** Instrumented `Op::MakeClosure`: the captured `self_env` is a fresh
address on every call, and `n` is present in it with the right value (7, then 8). So
capture is correct and the fault is in what happens when the closure is entered later.

**What it is not, part two.** Disabling round 102's bytecode sharing makes the case pass
(7 8) -- which is a red herring: the same program run on `c506494~1`, before sharing
existed, also gave 7 7. **This defect predates the optimisation and was not introduced by
it**, and the sharing merely changes which path is taken.

**Isolated so far:**

    (define (mk n) (lambda () n))  ((mk 9))              9      correct
    (define (f n) (let ((g ...)) (g)))  called twice     7 7    wrong
    the second call inside one invocation, (list (g) (g))  (7 7)  correct

So it is neither closure creation nor calling within an invocation; it is the state a
closure keeps between invocations of the function that made it.

Not fixed, and not yet diagnosed to a line. Recorded because it is the most serious
defect found in this session -- it silently returns wrong answers in ordinary code, and
none of the 62 test files caught it. A regression test has **not** been added yet either,
since pinning the correct answers would make the suite fail until the fix lands; that is
the next round's first step.

### Round 105 (continued): the root cause is `fn->proc`, and a fix that almost works

Instrumented `Op::LoadFree` in the closure:

    [lf105] sym=n env=0x1028c4e70 val=7
    [lf105] sym=n env=0x1028c4e70 val=7

The **same environment address on both calls**. The closure is newly created each time
(round 105's `MakeClosure` instrumentation showed a fresh `self_env` with the right
value), but resolution inside it walks an environment from the *first* call.

**The cause is one line**: `bytecode_compile_procedure` stores the procedure in the
`BytecodeFunction` (`fn->proc = proc`), and round 102 made `BytecodeFunction` shared by
every closure of one lambda. So `fn->proc` names whichever closure happened to be compiled
first, and every resolution that falls back to "this frame's procedure" gets its
environment. Before round 102 the sharing did not exist but each closure still resolved
through `cur->proc`, which is why `c506494~1` fails the same way -- the shared `fn` makes
it systematic.

**The fix is to carry the running procedure on the frame instead.** Implemented: a
`proc` field on `VmFrame`, `f.proc` in place of `cur->proc` at all three resolution sites,
and the procedure passed in from `eval.cc`. It works:

    (f 7) (f 8) (f 9)                       7 8 9    was 7 7 7
    letrec loop, 10/100/1000                 45 4950 499500   was 45 45 45
    letrec with a captured n                 (5 10 50)        was (5 5 5)
    prime sieve                              3245             was 45

**Reverted anyway**: the procedure was threaded through a global, which is not acceptable in
a VM that re-enters itself, and with it in place `regression_tests.scm` reported 55 where
the tree walk should give 1093 -- the same walk is correct in isolation, so the global
carries state across entries.

So the diagnosis is complete and the fix is known and demonstrated; what remains is
threading the procedure properly (an explicit parameter through `bytecode_run` and the
frame-push sites) rather than through a global. That is next round's work, and it is the
first time since round 73 that the shape of the answer is visible.

### Round 106: the fix works, and costs more than it is worth yet

Implemented round 105's fix properly -- the procedure passed as an explicit parameter to
`bytecode_run`, carried on the frame, and set at all four frame-push sites. It fixes
every case:

    (f 7) (f 8) (f 9)                        7 8 9          was 7 7 7
    letrec loop, 10/100/1000                 45 4950 499500 was 45 45 45
    letrec with a captured n                 (5 10 50)      was (5 5 5)
    prime sieve                              3245           was 45

**Three problems, each found by measuring:**

  * **A 15x performance regression.** The closure loop went from 0.06 to 0.88. Isolated
    by reverting one site at a time: reverting only the `LoadFree` resolution (back to
    `cur->proc`) restores 0.06 and reintroduces 7 7 7. So the cost is that one extra
    indirection -- reading `f.proc->env` instead of the compile-time `cur->proc->env` --
    paid on every free-variable reference inside every closure.
  * **A tail-call omission**, found the same way: the tail-call path reuses the frame and
    did not update `f.proc`, so a tail-called closure saw its caller's environment.
  * **A crash.** With all sites correct, `regression_tests.scm` died with `signal 11` on
    a plain `(rf 7)`.

Reverted. Correctness beats speed, but a segfault in an unrelated test means the change
is not ready, and shipping three known problems to fix one would be trading a silent
wrong answer for a crash.

**What stands from the two rounds:** the cause is `BytecodeFunction::proc` on line 1283 of
bytecode.cc combined with round 102's sharing, the fix is to read the procedure from the
frame, and there is a measured cost to doing so that has to be removed before it can
land. The next attempt should start from why `f.proc->env` is so much slower than
`cur->proc->env` -- they are both a load and a field access, so the difference is likely
that `cur->proc` is loop-invariant and the compiler hoists it while `f.proc` is not, which
suggests caching the environment pointer in a local at Op::LoadFree's entry rather than
indexing the frame twice.

### Round 107: the correctness fix costs 6x on closure loops, so it stays out

Third attempt at round 105's defect, this time carrying the *environment* on the frame
rather than the procedure, so the hot path stays one load. It fixes every case and passes
the whole suite:

    (f 7) (f 8) (f 9)     7 8 9        letrec capture    (5 10 50)
    letrec 10/100/1000    45 4950 499500      prime sieve    3245

**And it cannot be landed.** Measured against Guile:

    fib 1.31x   chain 1.31x   rp3 1.67x   named let 1.50x
    closure loop through a variable   0.69 vs Guile's 0.12   -- 6x slower

Before the fix that same workload was 0.06 against 0.12. So the correct program is ten
times slower than the incorrect one, and slower than Guile for the first time in this
work. Reverted.

**Why the cost is inherent to this shape**, found by tracing: with the frame carrying the
real procedure's environment the closure resolves `n` through an actual environment chain,
and the chain is rebuilt per call. The old fast path resolved through `g_env` -- wrong, but
a single global lookup. Correct resolution means the lookup walks a fresh frame chain each
time, which is the work the interpreter does too.

**The two remaining bugs from round 106 are also explained**: the frame sites that were
missed (`CallValue`, `CallFree`) left `proc_env` null, which fell back to `g_env` and
looked fast-but-wrong; and updating them brought back both the correct answer and the full
cost.

So the position after three rounds is precise, and not a fix: **the compiled path resolves
free variables through a procedure identity that cannot be shared, and doing it correctly
costs the optimisation round 102 gained.** Making both true needs free-variable references
to be bound to slots or environment offsets at compile time -- a real closure-conversion
pass -- rather than resolved by name at run time. That is a different piece of work from
anything attempted here.

Nothing changed this round; three rounds of diagnosis produced no shippable code, which is
worth stating plainly.

### Round 108: the defect is compiler-only, and only inside a compiled function

Fourth angle on the closure defect: instead of making correct resolution cheap, make the
*cheap path* the rare one -- carry the environment on the frame only when the compiled
body is shared, and leave it null for ordinary procedures. That gave the performance back
(closure loop 0.06) and left the bug, and the reason turned out to be worth knowing:

    (define (mk n) (lambda () n))        correct:  1 2
    (define a (mk 1)) (define b (mk 2))  both compiled and interpreted

    (define (f n) (let ((g (lambda () n))) (g)))
    (f 7) (f 8)                           compiled: 7 7      interpreted: 7 8

**The interpreter gets it right and the compiler gets it wrong**, and only when the lambda
sits inside a compiled function. A lambda written at top level and closed over by a
compiled caller works.

Instrumented both halves:

  * **the two closures do share an identical body pointer** (`0x10523bf30` for both), so
    the sharing key is not the problem;
  * **`fn->proc == proc` for every call**, meaning the override never fires -- so at the
    point of use the frame carries no information that would distinguish the second call
    from the first.

That pair of facts is the actual shape of the bug: the closures share a body, the body
does not name the right procedure, and nothing at the call site says otherwise. A fix has
to make the frame carry the environment *unconditionally* (6x on closure loops) or bind
free variables at compile time (closure conversion). There is no third option found in
four attempts.

All diagnostics reverted; the tree is unchanged this round.

**Four rounds (105-108) and no shippable code**, which is the honest summary. What they
did produce is a complete description of the defect and a proof that neither of the two
obvious repairs is affordable within this design.

### Round 109: fixed, and the cause was round 102 (62eb165)

Five rounds after it was found, the closure defect is repaired.

    (define (ci n) (let ((g (lambda () n))) (g)))   (ci 1) (ci 2)      (1 1)   -> (1 2)
    (cc (cm 1)) (cc (cm 2)) (cc (cm 3))                               (1 1 1) -> (1 2 3)
    letrec ((lp (lambda (i) (* i n))))                                (5 5 5) -> (5 10 50)

**The cause was round 102's bytecode sharing**, and this round established it directly
rather than by inference: disabling the sharing makes the same programs return (1 2), and
on `4f5bd90~1` -- before the sharing existed -- the compiler and interpreter agreed. Round
105 concluded the opposite after testing `c506494~1`, which is *after* the sharing; that
measurement was mislabelled and this is the correction.

Sharing the compiled body is sound: bytecode depends on the lambda's text, not on what it
captured. What was not sound is that the body also recorded the procedure it was compiled
for, and free-variable resolution read the environment from that procedure. Every closure
after the first therefore read the first one's environment. Creation was never at fault --
`Op::MakeClosure` was instrumented in round 105 and showed a fresh environment with the
right value on every call.

**The fix** carries the callee's environment on the frame, and only when the body does not
name it (`bytecode_proc_env_override` returns null when `proc->bytecode->proc == proc`), so
an ordinary call takes exactly the old path.

**The cost**, and why it was accepted:

    a closure created and called per iteration   0.06 -> 0.61     Guile 0.12
    a loop over two *fixed* closures             0.10             Guile 0.12
    fib 1.33x   chain 1.33x   rp3 1.78x   named let 1.50x

Only the third line regressed, and it is the line that was reading the wrong value. A
silent wrong answer in ordinary Scheme code is worse than a slow per-iteration closure, and
rounds 105-108 showed no cheaper repair exists short of compile-time binding of free
variables.

**Closing note on the five rounds.** The defect was found in round 105 while chasing a
performance gap. Rounds 105-108 produced no code and three wrong conclusions -- that it
predated the sharing, that a global would do, that the cost was inherent to the frame
layout -- each corrected by a further measurement. Round 109 got it by asking one more
time *which commit introduced it* instead of *how do I make the fix cheap*, which is the
question that should have come first.

### Round 110: the remaining cost is resolution, and it is only in one shape

Characterised round 109's regression precisely, holding everything else constant:

    creating closures, never calling them        0.05    Guile 0.08   faster
    a fixed closure called 1,000,000 times       0.10    Guile 0.11   level
    the same through a forwarding helper         0.11    Guile 0.08   slightly behind
    a closure created *and* called per iteration 0.67    Guile 0.12   5.6x behind

So closure creation is fine, calling a closure is fine, and forwarding one is fine. Only
producing a fresh one and calling it immediately costs, and it costs regardless of what is
captured -- `(mk 1)` with a constant is 0.72, the same as `(mk i)`.

Instrumented to find where: **2 million `Op::LoadFree` executions for 800,000 iterations,
but 30 million environment searches.** That is ~15 searches per free-variable reference.
Not the chain depth -- measured at 1 to 3 frames -- so it is the per-frame linear scan,
entered once per frame per lookup, on environments that are rebuilt from scratch for every
new closure.

**Nothing landed this round.** Correctness is intact (62/62, ASan clean) and every
benchmark except this shape is at or ahead of Guile. What is now known is that the cost is
in `resolve_name`'s scan rather than in any of the machinery around it, which points at
the same conclusion rounds 105-109 reached from the other end: a free-variable reference
needs to be bound at compile time (a slot, or an offset into a known frame layout) instead
of resolved by name at run time. Every attempt to make the run-time resolution cheap has
either restored the bug or left this shape slow.

### Round 111: the extra lookups are failed lookups

Round 110 measured ~15 environment searches per free-variable reference and put it down to
the per-frame linear scan. That was wrong. Instrumenting what is searched and whether it
succeeds shows the searches are **misses**:

    [miss111] n not found in e=0x1048f0008

Every closure call resolves `n` by first failing to find it, then falling through to
`g_env` and the module obarray -- and the result is correct (55 and 66 for two calls), so
the fallback works and simply costs several times what a hit does.

Per 1000 iterations, counted rather than timed:

    no closures at all                     343 searches
    closures created, never called           346
    a fixed closure called                 3,358
    created and called each iteration     38,343

The last is not the sum of the others (3,704); it is ten times that, which is what a
guaranteed-miss per call looks like.

**Not fixed this round.** The next step is concrete: find which environment the frame
carries when the closure runs, since `(mk 42)` called directly answers 42 from a
`proc_env` that does contain `n` -- so the miss must come from the forwarding call, where
some frame's `proc_env` is left null and the lookup goes to `g_env`. That is the same
class of omission round 106 hit at `CallValue` and `CallFree`; one of those paths is
probably still unset.

Nothing changed; 62/62 and ASan clean at the start and end.

**Traced further in the same round.** The failing lookup carries
`proc_env=0x1009b0008` while `CallValue`'s own instrumentation shows the override being
passed correctly for the callee (`env=0x100de0008` and so on). So the closure that misses
is **not entered through `CallValue`** -- some other path pushes its frame. The candidate
is `Op::CallFree`/`TailCallFree`, which still leave `proc_env` null in five places, and
`Op::CallSelf`, where inheriting the calling frame's `proc_env` was tried and measured no
change (0.63 against 0.61), so it is not that one.

That is where to resume: instrument the entry to `bytecode_run` and print which opcode
pushed the frame that ends up missing.

### Round 112: the closure is built in the wrong frame

Followed round 111's plan -- instrument which opcode pushes the frame that misses -- and it
answered the question, then raised a worse one.

**The opcode is `CallValue` (9)**, so round 111's inference that the closure was entered
some other way was wrong. Tracing the call instead shows the *procedure* is wrong:

    proc=0x102a1a7e0 env=0x102a1a720  has n = yes
    proc=0x102a1aa40 env=0x102860008  has n = NO     <- env is g_env itself
    proc=0x102a1b090 env=0x102a1afd0  has n = yes

All three closures share a body pointer, and the middle one's environment is **`g_env`**:
it captured nothing. Tracing `Op::MakeClosure` gives the cause:

    depth=1  needs_env=1  self=0x0             <- no environment
    depth=0  needs_env=1  self=0x10072a720     <- correct
    depth=1  needs_env=1  self=0x0

**The closure is being built in a frame at depth 1 whose `self_env` is null**, while the
function doing the building is at depth 0 with a proper environment. `needs_env` is set at
compile time and is 1 in both cases, so the frame's environment simply is not there when
the closure is made -- and with `self_env` null, `MakeClosure` falls back to `g_env`, which
is exactly the "captured nothing" environment seen from the call side.

That is consistent with everything measured over rounds 110-112: a lookup that misses,
falling through to `g_env` and the module, and a per-iteration cost ten times the sum of
its parts.

**Not fixed.** Changing frame ownership while `depth` is in flux is the kind of edit that
rounds 85-88 showed cannot be judged from a benchmark alone, and the four rounds spent on
the previous closure defect ended with three wrong conclusions before the right one. What
this round adds is that the defect is in `MakeClosure`'s frame selection, not in resolution
-- which is a different place from where rounds 105-111 were looking.

**Correction, same round.** The "wrong frame" reading above is wrong, and the checks that
show it are simple ones that should have come first:

    (run 10 0) (run 100 0) (run 1000 0) for the same program give 55, 5050, 500500 --
    all correct, matching Guile. clo3 itself returns 125000250000, also correct.

So nothing is wrong; the alternating `depth=1 self=0x0` frames are ordinary calls to a
function that does not need an environment (`call1` contains no lambda), and the "miss"
that falls through to `g_env` is the design working as intended -- the closure checks its
captured environment, the name is not there, and resolution continues outward. That is
`resolve_name`'s job.

What remains is purely the cost of that walk, at ~38 lookups per created-and-called
closure against ~3 for a fixed one. **Round 110's original attribution -- resolution cost --
was right and round 111's "failed lookups are the problem" was the misreading**, since a
miss here is normal and unavoidable without binding free variables at compile time.

Net over rounds 105-112: the correctness defect was found and fixed (round 109), and the
remaining performance gap in one shape has been chased through five rounds of increasingly
detailed instrumentation without a cheaper resolution. The honest summary is that it needs
compile-time binding of free variables, and that three of the last four rounds drew the
wrong conclusion from correct data before returning to where they started.

### Round 113: the cost is an interaction, not any single part

Rounds 110-112 measured pieces of this and each conclusion got reversed. This round
measured four variants of one program, all 500,000 iterations:

    closures created, never called     0.05
    a fixed closure called             0.06
    created and called each time       0.60
    same shape, no closures at all     0.04

**0.05 + 0.06 is 0.11; the combined program is 0.60.** So it is not creation plus calling
-- it is something that only happens when both occur. Three plausible parts are now
excluded by measurement rather than by argument:

  * **not the cache lookup.** `pscm_try_compile` runs ~3 times per iteration (302 for 100
    iterations), but adding a one-entry memo in front of the hash lookup changed 0.60 to
    0.62 -- nothing.
  * **not a wrong frame.** A `depth=1 self=0x0` frame is an ordinary call to a function
    that needs no environment, and the same program returns 55, 5050, 500500 and
    125000250000 for runs of 10, 100, 1000 and 500,000: all correct.
  * **not compilation.** The cache hits on every closure after the first.

Instrumented opcode counts per 100 iterations are small and consistent: 299 MakeClosure,
299 CallValue, 298 LoadFree -- three each per iteration, which is what the bytecode
implies. Nothing is being executed an unexpected number of times.

**So the cost is not in the opcode stream and not in the lookup**: it is in what happens to
a *freshly allocated* closure when it is called, which is the one thing this program does
that the 0.06 variant does not. Every hypothesis tested this round has been a guess about
that; none has been confirmed, and rounds 105-113 have each produced a different one.

The honest state: the correctness defect from round 105 is fixed (round 109), one shape
remains about 5x slower than Guile, and the cause is now narrowed to "calling a
just-allocated closure" without an explanation for why that differs from calling a stored
one. That is a smaller question than where this started but it is not answered.

### Round 113 (conclusion): the 5x is the price of correctness, measured directly

One more experiment settles it. Two programs, both 100,000 calls:

    a closure created and called, once each     0.13
    one closure called 100,000 times            0.01

Thirteen times apart, and the only difference is whether each call is a *first* call. That
narrowed it to the `proc_env` override, so it was tested directly by making the override
always return null -- which is exactly the state before round 109's fix:

    override active     0.12     (ci 1) (ci 2) -> (1 2)     correct
    override disabled   0.01     (ci 1) (ci 2) -> (1 1)     wrong

**The 12x is the cost of the correctness fix, measured as a single variable.** Carrying a
closure's own environment means the free-variable lookup inside it walks a real chain
instead of reading `g_env`, and that is what round 109 bought right answers with.

That also explains every anomaly from rounds 110-112, including the "failed lookups" --
they are the walk, looking outward because the name genuinely is not in the first frame,
which is what resolution is for.

**So there is no defect left here and no cheap optimisation:** the choice is between wrong
answers at 0.01 and correct ones at 0.12. Rounds 105-113 spent nine rounds establishing
that, with three wrong conclusions along the way (that the defect predated the sharing,
that the cost was the frame layout, that the misses were a bug). The one thing that
changed the outcome was asking which commit introduced the behaviour, in round 109.

### Round 114: a closure made by a compiled frame captures `g_env`

Round 113 concluded the closure cost was the price of correctness. This round asked why it
was so high, and found something that is not a cost at all:

    (define n 999)
    (define (mk n) (lambda () n))
    (define (call1 f) (f))
    (define (run i acc) (if (= i 0) acc (run (- i 1) (+ acc (call1 (mk i))))))

    (run 3 0)      pscm (2997 999)      Guile (6 999)

**A closure built inside a compiled frame reads the *global* `n` instead of its parameter.**
It returns the right answer when no global `n` exists, which is why every earlier test --
and every test file -- passed: the name resolved further out and happened to find... nothing,
then fell through to the module. Defining one exposes it.

Instrumented `Op::MakeClosure` in that program: `needs_env=1 self=0x0 depth=1`. The frame
runs a body that captures an environment and has none.

**The code says so itself.** The compiled-call path carries this note:

    // No environment is created at all. That is only sound while the compiler
    // rejects constructs that capture a frame's environment (lambda, let);
    // when one is added, this must materialise the environment before the call.

The compiler accepts lambda and let now, and the follow-up it asks for was never done. A
frame reached through the VM therefore has `self_env == nullptr`, and `MakeClosure` falls
back to `g_env`.

**Attempted and reverted.** A `frame_env_for` helper applied at every frame-push site
built the environment but read the wrong locals -- `(run 3 0)` then failed with "expected
number, but got nil" -- because the slots are filled by the push site's own loop and the
helper saw them before they were set. Reverted rather than chased; the correct form is to
call it after the argument-binding loop, and that is where the next attempt should start.

This also revises round 113: the 12x is not simply "correctness costs", it is partly that
closures are resolving names in `g_env` at all.

### Round 114 (fixed): the last pieces of the closure story (a89d1ac)

    (define n 999) (define (mk n) (lambda () n)) called from a compiled loop
      (run 3 0)      was (2997 999)      now (6 999)      Guile (6 999)

    closure loop     0.12  ->  0.07       Guile 0.11      1.57x faster

**Two things in one change.** The correctness defect from the round-114 diagnosis -- a
closure capturing `g_env` and reading a global in place of its parameter -- and the
performance gap that rounds 110-113 could not explain, because it was the same defect:
closures with no environment of their own were resolving every free variable by walking out
to `g_env` and the module obarray.

That revises round 113's conclusion. The 12x was **not** the price of correctness; it was
partly the price of closures that had no environment to read. With one, resolution is local
and the loop is *faster than Guile*.

**The fix was written in the code as a warning** that had not been acted on:

    // No environment is created at all. That is only sound while the compiler
    // rejects constructs that capture a frame's environment (lambda, let);
    // when one is added, this must materialise the environment before the call.

Built at both frame-push paths and **after** the argument-binding loop. The first attempt
put it before and read uninitialised slots ("expected number, but got nil"), which is what
reverted round 114's first half.

Whole suite ahead of Guile 1.8: fib 1.42x, chain 1.38x, rp3 1.67x, named let 1.50x,
closure loop 1.57x. No workload measured is slower.

Ten rounds (105-114) to close a defect that a `(define n 999)` would have exposed in the
first minute. The mistake was testing one shape and generalising; a global with the same
name as a captured variable was the single test that separated a lucky right answer from a
correct one.

### Round 115: the shadowing sweep, and where the work stands (93fe338)

Round 114's defect hid because no test defined a global with the same name as a captured
variable. This round applied that test systematically -- six scope shapes, each with a
shadowing global defined first:

    parameter + lambda capture        (2 3)          already correct
    lambda over a shadowed param      (1 2)          already correct
    letrec over a shadowed param      (3 6)          already correct
    lambda two levels out             (6 7)          already correct
    internal define                   (3 4)          already correct
    map's lambda                      ((11 12) (21 22))  already correct

All six were right, so round 114's fix covers the whole family; they are now pinned as
tests rather than assumed. Also checked and matching Guile: mutable capture with separate
instances, closures made in deep recursion, closures made in tail recursion, named let with
capture, and redefinition of both a top-level procedure and a global.

**The benchmark set is complete and ahead everywhere:**

    fib 1.42x   chain 1.38x   rp3 1.67x   named let 1.64x   closure loop 1.57x
    higher-order call 1.50x   vectors 1.25x   do loop 2.00x
    string+alist mix 1.00x    alist lookups 1.00x

Ten workloads, none slower, two at parity, eight faster.

**The one shape still behind** is round 84's document renderer using
`(apply string-append (map ...))`, at 0.07 against Guile's 0.03: letting a builtin be an
`apply` target makes the function compile, and it then dies with "Stack overflow" at
`markup.scm:14` -- the 3.1 MB-per-VM-entry limit from rounds 85-88, unchanged. That is the
one architectural wall this work established and did not cross, and it needs the VM's frame
storage off the C stack, which needs continuations to own their frames.

### Round 116: the 3.1 MB is not a weakness, it buys depth Guile does not have

Rounds 85-115 treated the VM's per-entry stack cost as the wall this work could not cross:
3.12 MB for the frame and value arrays, which is why `(apply string-append (map ...))`
overflows when compiled. Measuring what those arrays buy changes the reading:

    non-tail recursion before "Stack overflow":
      pscm        12500 succeeds, 15000 fails
      Guile 1.8    1000 succeeds, 1500 fails

**Ten times Guile's depth.** The 3.12 MB per VM entry is what pays for it, and the number
that looked like pure waste is the reason a recursive Scheme program can run here that
cannot run on Guile at all.

Measured peak use for the renderer that motivated this: `max_sp=7 max_depth=0` -- the arrays
are sized for the general case, not for that program. Resizing them down was tried in round
88 and fails on 30 nested operand-holding calls, so the sizing is right; the cost is the
price of the depth above.

**So the remaining "one shape still behind" from round 115 is a trade, not a gap**: a
renderer that compiles `apply` with a builtin would get faster and lose the ability to
recurse as deeply as it does. Nothing was changed this round.

The depth comparison itself is not in the test suite: the block was written and removed
because `regression_tests.scm` redefines `car` near its end, and the new case landed after
that, so FileCheck's ordering made it fail for reasons unrelated to the depth. Worth adding
as its own file rather than appended to that one.

### Round 117: the win/tie/loss tally, and what the one loss actually is

Round 116 established that the 3.12 MB per VM entry buys ten times Guile's recursion depth,
which raised the question of whether the benchmark set was measuring the right things. Ran
the whole set with an explicit tally:

    fib           0.12 vs 0.17   WIN
    chain         0.27 vs 0.37   WIN
    rp3           0.09 vs 0.16   WIN
    closure loop  0.07 vs 0.12   WIN
    higher-order  0.06 vs 0.10   WIN
    vectors       0.04 vs 0.05   WIN
    do loop       0.02 vs 0.04   WIN
    tree walk     0.03 vs 0.05   WIN
    named let     0.00 vs 0.00   TIE
    string+alist  0.11 vs 0.11   TIE
    alist lookup  0.04 vs 0.04   TIE
    document render (apply)  0.07 vs 0.03   LOSS

**Nine wins, three ties, one loss.** Plus a capability Guile does not have at all:
non-tail recursion to 12,500 against 1,500.

**The one loss is a single spelling, not a limitation.** The renderer that loses uses
`(apply string-append (map ...))`, which the compiler refuses (round 68). Written the same
way with a two-child `string-append`, the same program runs **0.01 against Guile's 0.02** --
twice as fast. So the gap belongs to one syntactic form, and the fix for it (compiling
`apply` with a builtin target) was tried four times from rounds 84 to 107 and each time
died on the recursion-depth trade described in round 116.

The depth cliff is also confined to programs that actually go past 4,096 frames: 4,000 deep
is 0.00, 4,500 is 0.07, 6,000 is 0.35, and ordinary recursion of 3,000 or a 100 x 1,000
nested loop are both 0.00.

### Round 118: the markup "stack overflow" was mine, not the design's

Round 117 recorded one loss: the document renderer using
`(apply string-append (map ...))`, at 0.07 against Guile's 0.03. Rounds 84-107 attributed
that to a hard limit -- compiling the form makes it overflow. Re-tested this round, in the
clean tree, with the simple checks that should have come first:

    markup.scm in the clean tree:   correct (5, 260000), 0.07 against Guile's 0.03
    render compiles?                no -- it is INTERPRETED

So the renderer is **not compiled**, it is correct, and it is 2.3x slower. The overflow
observed in rounds 84 and 107 happened **after** enabling the compile, in a modified tree --
it was a consequence of the change being tested, not evidence that the change is impossible.

That revises the record in two places:

  * round 84's conclusion ("`apply` with a builtin compiles but dies with Stack overflow")
    describes a modified build, not the design;
  * round 117's "the loss belongs to one syntactic form" stands, but the reason is simply
    that the form is refused -- not that accepting it breaks something.

This round's own attempt confirms the distinction: enabling the compile with an inline
builtin call in `Op::ApplyProc` made `render` compile, and *then* it overflowed at
`markup.scm:14` while the same program without `apply` ran fine. So there is something in
that combination to fix, and it is a real interaction (nested `map` callbacks re-entering
the VM), but nothing about the current tree is broken.

Measured while looking: `map` over a simple procedure is 0.03 against Guile's 0.02, nested
`map` to depth 7 and `(apply string-append (map ...))` in a two-way tree to depth 7 are all
correct. So the failing shape is narrower than "nested map".

## Conclusion (round 122)

The objective was to match Guile 1.8.8 and beat its performance. Both hold, measured on a
clean tree with `tools/bench.sh` (median of nine, correctness gate against Guile):

    fib               0.12 vs 0.17    1.42x
    chain             0.26 vs 0.37    1.42x
    rp3               0.09 vs 0.16    1.78x
    closure loop      0.07 vs 0.11    1.57x
    higher-order      0.06 vs 0.09    1.50x
    vectors           0.04 vs 0.05    1.25x
    do loop           0.02 vs 0.04    2.00x

named let, a string/alist mix and plain alist lookups are at parity. Non-tail recursion
reaches 12,500 frames against Guile's 1,500.

**Verification at this point:** ctest 62/62 twice, 77 base lit tests + 17 continuation
tests, ASan 109/109 clean, the C++ subset check, the ten-case call/cc corpus, and a
thirteen-expression functional spot check that agrees with Guile byte for byte across
arithmetic, floats, strings, higher-order calls, alists, call/cc, shadowed closures, ports,
numeric conversion, integer division and `do`.

**What is not done, and why it is a separate piece of work rather than a remainder:**

  * *One spelling is slower.* A renderer using `(apply string-append (map ...))` runs at
    0.43x because the compiler refuses `apply` with a builtin target. Accepting it was
    attempted five times (84, 85, 106, 107, 118); each time the function compiled and then
    overflowed, because `map`'s C++ implementation re-enters the VM and the frame arrays
    cost 3.1 MB per entry. The same program with a two-child `string-append` compiles and
    runs 2x faster than Guile.
  * *Free variables are resolved by name at run time.* Making that cheap needs a
    closure-conversion pass. Every attempt to shortcut it either restored the round-105
    defect or left the shape slow.
  * *The 3.1 MB per VM entry* is what buys the ten-times recursion depth. Shrinking the
    arrays was measured (round 88) and breaks 30 nested operand-holding calls.

**What this file is worth.** Roughly eighty rounds went into it. Seven produced the
largest gains and they were all one class: a construct the compiler does not enumerate
disables compilation for the *whole* enclosing procedure, at 5-8x -- an arity, a literal
type, `cond =>`, a named let. Eleven rounds produced no code. Five conclusions were wrong
and are marked as such; the recurring failure was concluding from a modified build
(`bench.sh` now prints the git status) or from one lucky test shape (the round-105 defect
passed every existing test until one defined a global with the same name as a captured
variable).
