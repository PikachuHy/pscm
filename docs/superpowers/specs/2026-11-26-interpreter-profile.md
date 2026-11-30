# Where pscm's interpreter time actually goes

Measured while implementing Guile's dispatch scheme (AST interpreter + integer switch). The
implementation turned out not to help, but the profile is the useful result.

## The baseline, median of 5 runs of user CPU

| benchmark | pscm VM | pscm interpreter | Guile 1.8.8 |
|---|---|---|---|
| `(loop 1000000)` tail recursion | 0.54 | 0.37 | 0.09 |
| `(fib 25)` | 0.12 | 0.07 | 0.02 |
| `(cond ...)` dispatch, 200k iterations | 0.27 | 0.14 | 0.04 |

pscm's own bytecode VM is **slower than its interpreter** on every one of these, which is the
opposite of what a VM is for. That is a separate, larger problem.

## Counted operations, `(loop 1000000)` on the interpreter

| counter | value | per evaluated list |
|---|---|---|
| evaluated lists | 9,000,016 | 1 |
| symbol lookups | 7,000,006 | 0.8 |
| environment hops per lookup | 1.3 | — |
| **allocations** | **22,999,945** | **2.6** |
| garbage collections | 117 | — |

## What that rules out, and what it points at

**Not the bottleneck:** special-form dispatch. Replacing the 29-entry else-if chain of interned
pointer comparisons with a switch on a symbol tag (the way Guile tags `SCM_IM_IF` at read time)
changed nothing measurable: 0.37 before, 0.37-0.38 after. The change was reverted.

**Not the bottleneck:** environment lookup depth. A symbol lookup visits 1.3 environments on
average, and frames large enough to have an index use a hash.

**Not the bottleneck:** garbage collection. 117 collections for 9M evaluates is almost nothing;
the cost is the 23M allocations themselves, not collecting them.

**Is the bottleneck: allocation volume.** 2.6 allocations per evaluated list. In a tail loop
whose body is `(if (= n 0) acc (loop (- n 1) (+ acc 1)))` there is nothing in the source that
needs to allocate, so those come from the evaluator's own machinery -- environment creation per
call is the obvious candidate (`bind_procedure_args` calls `make_env` for every application).

## What to measure next

Attribute the 2.6 allocations per list to call sites: env per call, argument lists, and whatever
`eval_if`/`eval_and` build. Guile's ceval avoids most of this by evaluating in place and
reusing the expression tree; if the counts confirm environments dominate, the fix is frame
reuse on the interpreter path -- the same shape as what the VM needs, and the same shape as the
`bytecode_run` stack problem recorded in ice-9/STATUS.md.
## Allocation attribution, second pass: it is the value representation itself

Round 1 established that dispatch is not the bottleneck (integer switch: 0.37 -> 0.37) and
guessed the cost was per-call environments. This round attributed all 19M allocations of a
1M-iteration loop by GC tag, counting at the allocation sites.

| source | count | per iteration |
|---|---|---|
| `wrap(SCM_List *)` | 5,000,134 | 5 |
| `wrap(SCM_Symbol *)` | 1,000,148 | 1 |
| other SCM wrappers | 2,000,355 | 2 |
| `make_int` beyond the 0..1023 cache | 2,996,929 | 3 |
| **LIST nodes** | **10,000,299** | **10** |
| ENV | 1,000,001 | 1 |
| **total** | **19,001,657** | **19** |

Startup accounts for 1,631 allocations, so all of that is the loop.

**The `SCM` struct has no immediate representation.** `struct SCM { Type type; void *value;
SCM_SourceLocation *source_loc; }` is 24 bytes on the heap; producing any value -- a cons cell
handed back to the evaluator, a symbol reference, an integer above 1023 -- allocates one. Guile
does the opposite:

    libguile/numbers.h:73   #define SCM_I_MAKINUM(x)  (((x) << 2) + scm_tc2_int)
    libguile/tags.h:101     typedef union { struct { scm_t_bits n; } n; } SCM;

Guile's `SCM` is one machine word holding either an immediate (integer, character, special-form
marker) or a pointer to a heap object. Integers cost no allocation and one shift to decode.

**Measured ceiling that follows.** Forcing every integer in the loop into the 0..1023 cache
removes 3M of the 19M allocations and changes the time by nothing: 1.22s against 1.26s. The
remaining 16M are the representation overhead, and they are worth ~17x against Guile (0.07s).

**So the target is not "AST interpreter + integer switch" but the value representation under it.**
Integer dispatch is a real but small win, and it only becomes visible once producing values stops
allocating. The order matters: dispatch first measured nothing, because at 19 allocations per
iteration the branch cost is buried.

## A build-configuration trap found on the way

A `cmake -B build` without `-DCMAKE_BUILD_TYPE` produces `-O0`, and at `-O0` the interpreter
overflows its stack at 2,000 levels where the `-O3` build reaches 3,000 -- so
test/base/depth_tests.scm fails and it looks like a code regression. It is not: rebuilding the
same commit with `-DCMAKE_BUILD_TYPE=Release` passes 62/62. CMakeLists.txt sets no default and no
optimisation flags of its own.

## Isolating the representation cost, without touching the codebase

Two more experiments inside pscm, both negative, then a standalone prototype.

**Widening the integer cache does nothing.** The cache covers `[0, 1024)`; a loop's counter and
running sum usually straddle zero. Replacing it with a symmetric `[-2048, 2048)` range:

    loop        0.37 -> 0.37
    intheavy    0.37 -> 0.37
    fib         0.07 -> 0.07

Every integer in those loops is now cache-hit and not one tenth of a second changed.

**A proxy for the wrapper cost is not measurable this way.** Handing out `SCM` wrappers for lists
from a fixed ring made the program finish in 0.00s -- the aliasing is a correctness bug, not a
measurement, and the experiment was discarded rather than reinterpreted.

**So the cost was isolated outside the codebase**, in a standalone C++ prototype that runs the
same workload under both representations:

    boxed  (24-byte heap object per value)          0.023 s
    tagged (integer encoded in the pointer)         0.002 s
                                                  15.1x

The prototype's boxed side does not even collect garbage, so 15x is an upper bound on what a real
change would buy; pscm against Guile measures 4-6x on the same loops, which is the plausible
share of the difference that the representation accounts for.

**What this settles.** The goal as stated -- "AST interpreter + integer switch" -- cannot pay off
on this codebase, and the reason is now measured from three directions: integer dispatch is
0.37 -> 0.37, integer caching is 0.37 -> 0.37, and the representation that produces the 19
allocations per iteration is worth an order of magnitude. The switch becomes worth having only
after values stop being boxed, and boxing is a change to `struct SCM` with 1,100 access sites.

## Why Guile's memoizing rewrite cannot work here, and where the allocation really comes from

Guile's special forms are *memoizing macros*. `scm_m_if` does `SCM_SETCAR (expr, SCM_IM_IF)`,
and libguile/macros.c documents `procedure->memoizing-macro` as replacing "the original macro
expression **in the memoized form of the containing code**". The rewrite happens once, the
rewritten tree is what later evaluations walk, and that is why ceval can dispatch on an integer.

pscm's evaluator does not memoize, and a probe shows it plainly: evaluating `(f 3)`-style
recursion five levels deep touched **nine distinct list nodes with zero repeats**. Every
evaluation builds new nodes. Two consequences:

**1. Rewriting the head would be pure loss.** The rewritten node is discarded immediately; the
next evaluation arrives with a fresh one. Guile's mechanism assumes persistence that pscm does
not have.

**2. The construction site is the allocation source.** In the function-call path:

    auto new_list = make_list(val);   // eval.cc, the "build call expression" branch
    new_list->next = l->next;
    ast = wrap(new_list);
    goto entry;

every procedure call rebuilds the call expression and then wraps it -- one LIST node and one SCM
wrapper per call, before the body runs. That accounts for the two largest rows in the allocation
table (10.0M LIST nodes and 5.0M list wrappers per million iterations) without any appeal to the
value representation.

**So there are two independent costs, in this order of addressability:**

| cost | per iteration | fixable without changing `struct SCM`? |
|---|---|---|
| rebuilding the call expression per call | 1 LIST + 1 SCM | **yes** |
| boxing every value | the other 17 allocations | no |

The first is a straight-line change to the evaluator: the resolved procedure is already known,
and nothing needs the rebuilt list unless the callee is a macro or a builtin that wants the
source form. That is the next thing to measure, and it is measurable on its own before any
representation work.

## The call rebuild cannot be removed in place

Round 5 identified the rebuild of the call expression as the addressable half of the allocation
cost: `make_list` + `wrap` on the resolved-procedure path, hit **4,000,000 times** on a
million-iteration loop (`[rb] rebuilds=4000000 type=3`, type 3 being `PROC`).

Three attempts to skip it, all measured, all reverted:

| attempt | result |
|---|---|
| route the resolved head into the call branches via a label | 14 of 62 tests fail; the label is skipped by the intervening `else if` chain, so continuations never reach their handler |
| rewrite `l->data` in place for procedure/builtin/continuation | 5 fail, `cont_test_3.scm` prints its sentinel three times |
| rewrite `l->data` in place for builtins only | 3 fail, `r4rstest.scm` and `r4rs_load` |

The in-place write is unsafe even for a fixed builtin, which means the evaluator's behaviour
depends on a form's head still being the original symbol at some later point -- most likely the
paths that re-examine the form: `define`, macro expansion, and the `begin`/`cond` re-entry that
does `ast = current->data; goto entry`. Changing the head makes those observe a different tree.

**So this cost cannot be removed without understanding every consumer of the form**, which is a
larger piece of work than a local edit and the kind of change that needs the evaluator's
invariants written down first. Reverted rather than approximated.

## Where the goal stands after six rounds

The stated goal was "AST interpreter + integer switch". Six rounds of measurement say:

| hypothesis | measured result |
|---|---|
| special-form dispatch (integer switch) | 0.37 -> 0.37 |
| wider integer cache | 0.37 -> 0.37 |
| Guile's memoizing rewrite of the AST | impossible: pscm builds fresh nodes every evaluation (nine distinct nodes, zero repeats, for five levels of recursion) |
| skipping the per-call rebuild | hits 4M times, but removing it breaks the evaluator at three different levels of ambition |
| boxing every value (prototype) | 15.1x in isolation |

Every lever the goal names is either zero or blocked by an invariant; the one lever with a large
measured effect is the value representation, which the goal does not mention.

## Correction: the AST *is* re-evaluated; the earlier probe was wrong

Round 5 concluded "pscm builds fresh nodes on every evaluation -- nine distinct nodes, zero
repeats for five levels of recursion" and used that to argue Guile's memoizing rewrite cannot
apply. **The zero was an artefact of the probe**: it recorded at most 256 nodes, and once that
filled up every later node looked new.

Re-measured without a cap:

    (map (lambda (x) (list x x)) (list 1 2 3))
      [rp2] repeats=2 distinct=17

The body of the lambda passed to `map` is evaluated once per element, from the *same* list
nodes. So pscm does have persistent AST nodes, in exactly the case that matters for macros and
special forms -- a lambda body or a `for-each` body.

## Why rewriting the head in place breaks the evaluator

With that corrected, the earlier failures are explained rather than mysterious. The failing
region of `r4rstest.scm` is:

    (map (lambda (x)
           (let ((t (map (lambda (f) (f x)) disjoint-type-functions))) ...))
         type-examples)

The inner `(f x)` node is evaluated once per element of `disjoint-type-functions`. Writing the
resolved procedure into its head fixes the head for the *first* `f`; every later iteration then
calls the first predicate. That is exactly the `(#t #t ...)` turning into `(#f #f ...)` output,
and it is why the failure appears at the first test that calls a lambda parameter in a loop.

**So the head cannot be rewritten when the node persists and its head is a variable** -- which
is the common case for higher-order code. A correct version has to distinguish "the head is a
symbol that will resolve the same way every time" from "the head is a parameter whose value
changes per iteration", and the evaluator does not currently record that distinction.

## Compared against ceval directly: what is still different

Round 10 read libguile/eval.c alongside pscm's loop. What matches, and what does not.

**Matches.** ceval dispatches special forms on an integer tag (SCM_IM_IF et al., assigned at read
time); pscm assigns the same kind of tag at init and switches on it. ceval tail-recurse into the
last form of a list with `x = last_form; goto loop`; pscm does the same with `ast = ...;
goto entry` (14 sites). ceval's EVALCAR inlines the trivial operand cases; pscm has the equivalent
checks, though not all of them inlined -- see below.

**Still different, measured.** `eval_with_env` is called **8,000,000 times per million-iteration
loop** (8 per iteration), and the inputs split evenly three ways:

| input kind | calls | fixable by inlining? |
|---|---|---|
| self-evaluating atom | 2.67M | yes in principle |
| symbol | 2.67M | no, needs a lookup |
| pair | 2.67M | no, needs the evaluator |

**The atom case cannot be short-circuited here.** Three attempts:

1. an early `return` at function entry -- rejected by tools/check_cpp_subset.sh, which requires
   every exit from `eval_with_env` to go through RETURN_WITH_CONTEXT so the context restore and
   pop_eval_stack cannot be skipped;
2. moving `push_eval_stack` below the atom test -- leaves the push and pop unbalanced;
3. a thin wrapper that handles atoms before calling the evaluator proper -- the check rejects the
   bare return there too, and, more importantly, it broke cont_test_3.scm: the evaluation stack
   is what continuations are captured against, so changing when frames are pushed changes
   continuation behaviour.

The single-exit rule is therefore not a style constraint to work around -- it is the invariant
that keeps error reporting and continuation capture correct. An atom fast path would have to be
added inside `eval_with_env` after the push, where it saves only the depth check and the keyword
test, which is not worth the risk measured here.
