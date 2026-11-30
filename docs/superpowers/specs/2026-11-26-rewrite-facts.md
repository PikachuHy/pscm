# Facts established before choosing a rewrite direction

Recorded while answering "can Guile 1.8.8 be rewritten in C++". Nothing here is a plan;
it is what has been measured or read from source, with the command or file that
establishes it.

## What the thirteen rounds settled

| Question | Answer | Where |
|---|---|---|
| Is the reference trustworthy? | Yes on two counts: the source tree is byte-identical to the 1.8.8 release tag in `libguile` and `ice-9`, and the installed `/opt/homebrew/bin/guile` every comparison used has the same `psyntax.pp`, `boot-9.scm` and `syncase.scm` | 1, 3, 26 |
| Does `syntax-rules` have to be translated to C++? | **No.** It is 2,472 lines of Scheme (`psyntax.ss` + `psyntax.pp` + `syncase.scm`) and it *runs on pscm* | 3, 23 |
| Does pscm host Guile's macro system? | **Yes, end to end**: with Guile's unmodified `psyntax.pp`, `(let-syntax ((swap (syntax-rules () ((_ a b) (list b a))))) (swap 1 2))` gives `(2 1)` in the VM, in the interpreter, and in Guile | 9-13, 34 |
| How big is libguile? | 81,942 lines of `.c` in 125 files, 95,088 with headers; 49,308 in the functional groups named | 2, 6 |
| Is there a fork to account for? | No | 6 |
| What does the TeXmacs corpus use? | 281 names against pscm's 306 | 6 |

**Defects found in pscm by walking this path**, all fixed except the last:

| # | Defect | Status |
|---|---|---|
| 1 | `memv` compared symbols by pointer | fixed, a33c847 |
| 2 | `gensym` had no optional prefix | fixed, 102e819 |
| 3 | `eq?` compared strings by content | fixed, 2b9f6a2 |
| 4 | a test pinned `(eq? "hello" "hello")` as `#t` | corrected |
| 5 | `eval` took one argument, no `interaction-environment` | fixed, 2a85998 |
| 6 | `if`'s test was compiled as a tail call, so the branches after it were unreachable | fixed, 095b55c |
| 7 | `eval` did not understand psyntax's `"noexpand"` marker, so every `let-syntax` failed | fixed, 3a0f07f |
| 8 | no `procedure->memoizing-macro`; pscm had only define-macro's convention | fixed, a69cc79 |

**Nothing remains.** `syntax-rules` works end to end on pscm's compiled and interpreted
paths, with `procedure->memoizing-macro` in place (section 35).

**The honest caveat.** Seven defects were needed to get this far and two of them were
concluded wrongly before being found: rounds 18-19 attributed the last one to the VM, and it
was the `"noexpand"` marker failing identically in both modes. What found it was supplying
Guile's own unmodified `psyntax.pp` and reading the actual evaluator error, rather than
instrumenting psyntax further.

## 1. The reference implementation

| Fact | How established |
|---|---|
| The system `guile` is Guile 1.8.8 | `guile --version` |
| It lives at `/opt/homebrew/bin/guile` | `which guile` |
| The source tree is Guile 1.8.8, branch `texmacs` | `GUILE-VERSION`; `git branch --show-current` |
| The tree is clean | `git status --short` |

**Certain.** Every behavioural comparison in this work was against that binary.

## 2. Size and shape of the two codebases

    Guile 1.8.8, libguile           125 .c files, 95,088 lines (including headers)
    pscm, src/c                     22,208 lines

Largest `libguile` files: `numbers.c` 6,232, `eval.c` 6,077, `srfi-13.c` 3,585,
`goops.c` 3,040, `unif.c` 2,957, `environments.c` 2,349.

**Certain.** This is the translation surface if libguile were rewritten file by file.

## 3. `syntax-rules` is not in C -- it is a Scheme program

This was the open question, and the answer changes the shape of any rewrite.

| Component | Language | Lines |
|---|---|---|
| `ice-9/psyntax.ss` | Scheme | 2,212 |
| `ice-9/psyntax.pp` (pre-expanded) | Scheme | 11 (one long expression per line) |
| `ice-9/syncase.scm` | Scheme | 249 |

`grep -l "syntax-rules" libguile/*.c` finds nothing. The entire `syntax-rules`
implementation is Dybvig's portable `psyntax`, loaded at run time.

**Certain.**

### 3a. `psyntax.pp` loads on pscm with two stubs

Probed by loading the pre-expanded file under pscm and adding a stub for each missing
name until the load finished:

    missing: putprop
    missing: install-global-transformer
    DONE after 2

`install-global-transformer` is `set!` by `psyntax.ss` itself (line 1,915 of the source),
so the pre-expanded file only references it before defining it. `putprop` is Guile's
property-list primitive.

**Certain** that the file parses completely and reports no error once those two names
exist as procedures. **Not established** that it behaves correctly: the stubs return `#f`
and the expansion path was never exercised.

### 3b. `define-syntax` still does not work, and the gap is one hook

After the stubs, `(define-syntax ...)` still reports unbound. The reason is read from the
source, not measured:

`ice-9/psyntax.ss:1,915` installs a transformer by calling `global-extend`, which records
it in an expander table. For that table to be consulted, the evaluator has to ask it --
and Guile's evaluator does so through a macro object of type 2:

    libguile/eval.c:691-694
      if (SCM_MACROP (value) && SCM_MACRO_TYPE (value) == 2)
        expr = scm_call_2 (SCM_MACRO_CODE (value), expr, env);

`procedure->memoizing-macro` (`libguile/macros.c:103`) creates exactly that object.

**Certain** from the source. **Unknown**: whether pscm's own macro machinery can be made
to accept this protocol without a rewrite; that is the next thing to test.

## 4. The macro protocol, which decides whether pscm can host Guile's Scheme layer

This was unknown when the file was started and is now settled from the source plus two
measured comparisons.

### 4a. `define-macro` behaves identically in both implementations

    (define-macro (probe a b) ...)  (probe 1 2)

Both print `a=1`, `b=2`: the transformer receives the call's arguments, one per
parameter, unevaluated. **Certain**, measured on the same file.

### 4b. But they are built the other way round

Guile builds `define-macro` *on top of* `procedure->memoizing-macro`, not beside it.
`ice-9/boot-9.scm:139`:

    (defmacro:transformer f)
      → (procedure->memoizing-macro
          (lambda (exp env) (copy-tree (apply f (cdr exp)))))

and `ice-9/boot-9.scm:2698` defines `define-macro` in terms of that. The evaluator only
ever sees the two-argument protocol:

    libguile/eval.c:691-694
      if (SCM_MACROP (value) && SCM_MACRO_TYPE (value) == 2)
        expr = scm_call_2 (SCM_MACRO_CODE (value), expr, env);

pscm has it inverted: `expand_macro_call` (`src/c/macro.cc:6`) binds the call's arguments
one by one to the transformer's parameters itself, and the evaluator has no notion of a
two-argument transformer.

**Both produce the same user-visible behaviour**, which is why the divergence never showed
up in testing. It matters only because `psyntax` installs its expander through
`install-global-transformer` → `global-extend`, which expects the *evaluator* to consult an
expander table and to pass `(expr, env)`.

**Certain** from the source and the two measured runs. **Inferred, not yet measured**: that
hosting `procedure->memoizing-macro` is what would let pscm load `psyntax`, and that it can
be done without restructuring `expand_macro_call` -- a transformer wrapper equivalent to
`defmacro:transformer` would have to be recognised at dispatch time. That is the single
unknown left before a rewrite direction can be chosen.

## 5. Facts about pscm that the rewrite direction would inherit

These were measured earlier in this work and are recorded in
`2026-11-25-performance-investigation.md`; they are repeated here because they bear on
whether to rewrite *from* pscm or *around* it.

| Fact | Evidence |
|---|---|
| pscm's evaluator walks the AST recursively; Guile's `ceval` executes memoized code | read from both sources |
| pscm's VM path beats Guile 1.8.8 on every benchmark in the suite (1.25x-2.0x) | medians of nine, `tools/bench.sh` |
| pscm's pure interpreter is 3.5-4x slower than Guile | `PSCM_NO_BYTECODE=1`, round 104 |
| pscm reaches 12,500 frames of non-tail recursion, Guile 1,500 | round 116 |
| pscm has no `let-values`, `syntax-rules`, `define-record-type` | tested; Guile 1.8.8 has the first two only with `(use-modules (ice-9 syncase))` for the second |
| pscm's build is C++20, Apple clang 17, macOS arm64 | `CMakeLists.txt`, `uname -a` |

## 6. What was unknown at the start, and its status now

**Read section 23 before this one.** All four items below were answered during rounds 2-13;
this section is kept as it was written so the questions and their answers sit side by side.

Status: (1) answered yes with conditions -- section 23; (2) still a product decision, but
bounded -- section 2; (3) settled, no fork to account for; (4) bounded by measurement, and
the corpus is known not to be a sample of TeXmacs.

Stated plainly, because these decide the direction:

1. **Whether pscm's evaluator can host `procedure->memoizing-macro`.** Section 4 narrows
   this to one question: can a macro object be recognised at dispatch time as "wants
   `(expr, env)`" and routed through a wrapper, without disturbing `expand_macro_call`?
   `defmacro:transformer` is nine lines, so the wrapper itself is small; what is unknown is
   whether the dispatch site can distinguish the two macro kinds cleanly. If it can, pscm
   can load Guile's Scheme layer unchanged and the rewrite becomes "libguile in C++". If it
   cannot, the choice is to port the Scheme libraries or to adopt Guile's model.
2. **How much of libguile a target actually needs.** Not decided, but now bounded. Summing
   `wc -l` over named files:

       core       22,894   eval, gc-mark, gc-segment, gc-freelist, gc-malloc,
                           environments, stacks, struct, symbols, vectors, pairs,
                           list, numbers, print, read
       ports       5,851   ports, fports, strports, vports, ioext, rdelim, filesys
       control     3,167   continuations, dynwind, throw, values, fluids, async, options
       optional   17,396   goops, threads, socket, net_db, posix, regex-posix,
                           srfi-4, srfi-13, srfi-14, i18n, debug, backtrace
                          ------
                          49,308

   Whether the optional group is in scope is a product decision, not a technical one --
   `goops.c` alone is 3,040 lines and is the object system. The remaining ~46,000 lines
   are platform shims (`win32-*`, `gc_os_dep`), the GH interface (`gh_*.c`), build
   configuration and code this grouping did not name; that split is approximate and was
   not verified file by file.
3. ~~Whether the `texmacs` branch carries local changes against upstream 1.8.8.~~
   **Settled:** it does not, in any code that matters.

       git diff --stat release_1-8-8..HEAD -- libguile ice-9     (empty)
       git rev-list --count release_1-8-8..HEAD                  6

   The six commits add Debian packaging, a packaging guide, a README change and
   `test-suite/standalone/Makefile.am`; `libguile` and `ice-9` are byte-identical to the
   1.8.8 release. So this tree is a trustworthy reference, and a rewrite does not have to
   account for a fork.
4. **What TeXmacs actually calls.** Not surveyed against TeXmacs itself -- there is no
   TeXmacs source in this session. What *is* measured is the corpus in `test/module/texmacs/`
   (27 files, written for this port): they reference **281 distinct names** between them,
   against the **304** pscm registers. `define-macro` appears 38 times, `load` 19, and the
   rest is ordinary list, string and mutation work.

   So pscm's builtin surface covers what that corpus exercises. **Not established**: whether
   that corpus represents TeXmacs' real usage, since it was written as a port test rather
   than sampled from TeXmacs.

## 7. The one thing already settled

Rewriting libguile in C++ does **not** require translating `psyntax.ss`. Any evaluator that
can host the two-argument memoizing-macro protocol can load it as Scheme, unchanged, and
get hygienic `syntax-rules` with Guile's exact behaviour. That removes 2,461 lines from the
translation surface and, more importantly, removes the part of Guile that is hardest to
reimplement correctly.

## 8. A repository fact found while writing this

The work up to this point was committed on a **detached HEAD**: `master` sat at
`444e84e` while `HEAD` carried 209 commits beyond it, with nothing on `master` that was
missing from `HEAD`. Fast-forwarded, so `master` is now the tip and the branch in use.

**Certain.** `git rev-list --count master..HEAD` was 209 and `HEAD..master` was 0 before
the fast-forward; the tree built and its tests passed afterwards.

Worth checking before work resumes on a branch: everything recorded in these notes was
reachable, but not from `master`.

## 9. `psyntax` bootstrap: what works on pscm and what does not

Followed the round-1 lead to the point where the failure is pinned to one comparison.

### 9a. The bootstrap completes

`psyntax.pp` needs six things beyond the twelve primitives `syncase.scm` pre-defines
(`sc-expand`, `syntax-dispatch`, `install-global-transformer` and nine others):

    putprop            property list write
    getprop            property list read
    void               the unspecified value
    andmap             still missing from pscm as a builtin
    self-evaluating?   also missing as a builtin (libguile/evalext.c:86)
    interaction-environment    (libguile/environments.c)

With all six supplied, the load finishes and `putprop` ends up holding **24 core syntax
forms plus one macro**:

    (quote . *sc-expander*)   (lambda . …)   (let . …)   (define-syntax . …)
    (syntax-rules . …)        (with-syntax . …)           … and 19 more

`getprop 'quote '*sc-expander*` returns `(core . #<procedure …>)`, so registration and
lookup both work. **Certain**, measured.

### 9b. Expansion still fails, and the failure is now specific

    (sc-expand 5)        pscm: error "invalid syntax" object #(syntax-object 5 ((top)))
                         Guile: 5

Instrumenting `syntax-error` shows the object handed to it is a correctly formed
syntax-object -- the reader and the wrap are right -- but `syntax-type` never reaches its
`(self-evaluating? e)` branch for it.

Basic operations were checked directly and agree with Guile: `vector?`, `symbol?` on a
vector, `vector-ref`, `equal?` on vectors and on nested structures, `assoc` on a pair key.
So the divergence is not in those primitives.

**What is settled**: pscm can host the whole `psyntax` bootstrap -- every primitive it
needs can be provided from Scheme, and the resulting data structures are correct.

**What is not**: why `syntax-type` does not classify a syntax-object wrapping a number.
The next step is a trace inside `syntax-type` rather than more black-box comparison, since
the black-box surface (vectors, symbols, equality, assoc) has been shown to match.

## 10. Where the `sc-expand` failure actually sits

Round 2 pinned it to `syntax-type`'s constant branch. This round instrumented that branch
in the pre-expanded file and found the opposite of what was expected.

Adding a print inside the `(self-evaluating? e)` clause of `psyntax.pp`:

    [se]5->#t

`self-evaluating?` **is** reached, and it returns `#t` for `5`. So `syntax-type` takes its
constant branch. The `invalid syntax` therefore comes from *after* the values
`(constant #f 5 w s)` are produced -- not from misclassifying the expression.

Checked along the way, all matching Guile:

    (call-with-values (lambda () (values 'constant #f 5 'w 's)))   (constant #f 5 w s)
    (call-with-values (lambda () (values 1 2 3 4 5)) length)        5
    (call-with-values (lambda () (values)) list)                    ()
    cond whose second test is a begin                                same answer

**What this settles**: pscm reaches the correct classification. The defect is downstream of
it, in whatever consumes the five values `chi-top` gets back -- so a rewrite does not have
to care about pscm's `values`, `cond` or `self-evaluating?`-shaped primitives, all of which
behave correctly here.

**What it does not settle**: which consumer. The next probe should print the value that
`chi-top` returns before the error rather than instrumenting `syntax-type` further, since
classification is now known to be right.

Note on method: instrumenting the pre-expanded file works -- its line 1 is 102,559
characters but is a single expression, and a unique substring is enough to patch one clause
of it. Reading `psyntax.ss` instead is not an option for this: it needs `define-syntax` to
load, which is the thing under test.

## 11. The five values are correct; the dispatch on them is not

Instrumented the `call-with-values` that receives `syntax-type`'s result inside `chi-top`,
and the `memv` dispatch just after it:

    [cwt](constant #f)     <- syntax-type returned (constant #f e w s)
    [res] (error ...)      <- sc-expand had already returned the error by here
    [t]constant            <- and the dispatch ran afterwards, seeing the right type

So every stage up to and including the classification produces the right thing:

    expression 5
      -> wrapped as #(syntax-object 5 ((top)))
      -> syntax-type returns (constant #f 5 w s)
      -> chi-top receives (constant #f ...)

and the error is produced **between receiving those values and dispatching on
`'constant`**.

**What this settles**, and it is the useful part for a rewrite: pscm's `values`,
`call-with-values`, `memv` on a four-element list of symbols, `cond`, `begin`, and the
syntax-object representation all behave correctly here. None of them is the reason
`psyntax` fails, so none of them constrains the choice of direction.

**What it does not settle**: the one step between those two prints. Given that the values
are right and the dispatch input is right, the remaining candidate is that the error comes
from a *different* call -- `[res]` printing between them shows `sc-expand` had already
unwound, and `[t]` is a later invocation rather than the one that failed. Establishing that
needs a print of the call that actually raises, not more of the same trace.

## 12. Summary of what is now certain

| Question | Answer | Section |
|---|---|---|
| Is the reference Guile 1.8.8, unmodified? | Yes, `libguile` and `ice-9` equal to `release_1-8-8` | 1, 3 |
| Does `syntax-rules` need translating to C++? | No -- 2,461 lines of Scheme | 3 |
| Can pscm bootstrap `psyntax`? | Yes; 24 core syntax forms register and are retrievable | 9a |
| Is the syntax-object representation right? | Yes; `5` wraps correctly | 9b, 11 |
| Is the classification right? | Yes; `syntax-type` returns `(constant #f 5 w s)` | 10, 11 |
| Are pscm's `values`/`cond`/`begin`/`memv` implicated? | No; all checked against Guile | 10, 11 |
| How big is libguile? | 95,088 lines, 49,308 in the functional groups named | 2, 6 |
| What does the TeXmacs corpus use? | 281 names against pscm's 306 | 6 |
| Where is the rewrite-independent blocker? | Nowhere found; it was a `memv` bug in pscm, now fixed | 11, 13 |
| Does Guile's `psyntax` work on pscm now? | Yes -- `(sc-expand 5)` gives 5, matching Guile | 13 |

The one thing still open is the single step between receiving the classified values and
dispatching on them, inside `chi-top`. That is a question about `psyntax`'s own control
flow on pscm, not about pscm's primitives -- which have all been checked.

## 13. The failure was a bug in pscm: `memv` compared symbols by pointer (a33c847)

Rounds 2-3 narrowed the `sc-expand` failure to `chi-expr`'s final `else`. This round
identified the cause and fixed it.

**How it was found.** Instrumented all 64 `syntax-error` call sites in `psyntax.pp` with a
wrapper that prints its index, then ran `(sc-expand 5)`:

    RES [SE=16]

Site 16 is `chi-expr`'s final `(syntax-error ...)` -- the branch reached when none of its
eleven `memv` tests matched. But `memv` on `'constant` should have matched, and
`syntax-type` had been shown to return `(constant #f 5 w s)`.

**The bug.** `pscm`'s `memv` used a private `_eqv` in `list.cc` that enumerated numbers,
chars and booleans, then fell through to `lhs == rhs`. Symbols were not enumerated, so:

    (memv 'a '(a b))    pscm #f          Guile (a b)
    (memv 'a (list 'a 'b)) pscm (a b)    Guile (a b)
    (memq 'a '(a b))    pscm (a b)       Guile (a b)

`memq` was right because it goes through `eq?`. A quoted literal is not the same object as
the one read elsewhere, so `memv` over quoted data never matched -- and `psyntax` uses
`memv` to decide what every form is.

**Fixed** by comparing symbols by content in `_eqv`. Strings are deliberately left
pointer-compared, matching Guile, where `(eqv? "x" "x")` is `#f` -- an earlier version of
the patch compared them by content and would have introduced a new divergence.

**Result:** Guile's own `psyntax` now expands correctly on pscm.

    (sc-expand 5)              pscm 5            Guile 5
    (sc-expand '(quote y))     pscm (quote y)    Guile (quote y)

**This changes section 11's conclusion**, which recorded the failure as one step inside
`chi-top` that could not be identified. It was a pscm defect in a list primitive, not
control flow in `psyntax`. Every earlier probe was correct: classification worked, the
values were right, the dispatch input was right -- the dispatch table itself simply
answered wrong.

`ctest` 62/62, ASan 109/109, and the `memv` cases are pinned in `test/base/depth_tests.scm`.

## 14. Second pscm defect from the psyntax work: `gensym` (102e819)

With `memv` fixed (section 13), psyntax expanded the forms that introduce no bindings and
failed on the ones that do:

    (if 1 2 3)        (if 1 2 3)                    matches Guile
    (quote y)         (quote y)                     matches Guile
    (begin 1 2)       (begin 1 2)                   matches Guile
    (set! z 1)        (set! z 1)                    matches Guile
    (define w 1)      (define w 1)                  matches Guile
    (lambda (x) x)    wrong-number-of-args          Guile: (lambda (x0) x0)
    (let ((t 1)) t)   wrong-number-of-args          Guile: (let ((t1 1)) t1)

Instrumenting `throw_wrong_number_of_args` named the callee directly:

    [WN] name=gensym declared=0 got=1

Guile's `gensym` is `SCM_DEFINE ("gensym", 0, 1, 0)` -- the prefix is optional, defaulting
to `" g"`. pscm registered it with no optional argument, and `scm_define_function` ignores
its optional count regardless, so it is now a vararg builtin.

psyntax's `gen-var` calls `(gensym prefix)` for every binding it introduces, so this one
missing optional argument blocked every form that binds.

**After both fixes**, psyntax's expansion of the failing forms matches Guile's structure:

    (lambda (x) x)     pscm (lambda (x13) x13)     Guile (lambda (x0) x0)
    (let ((t 1)) t)    pscm (let ((t31 1) t31)     Guile (let ((t1 1)) t1)

Only the counter differs, which is expected: it counts every gensym in the session.

**Two pscm defects found by the psyntax work so far**, both in primitives that existing
tests exercised only in the shapes the tests happened to use -- `memv` over a computed
list but never over quoted data, `gensym` with no argument but never with one.

## 15. Third pscm defect from psyntax: `eq?` on strings (2b9f6a2)

Narrowed the `syntax-case` failure to its smallest form:

    (syntax-case x () ((a) (syntax a)))      expands correctly
    (syntax-case x () ((_) (syntax 1)))      expands correctly
    (syntax-case x () ((_ a) (syntax a)))    "duplicate pattern variable"

One pattern variable is fine, `_` alone is fine, and `_` beside another variable is
reported as a duplicate -- which is a marks comparison, and `same-marks?` is
`(eq? (car x) (car y))` over mark lists.

`eq?` on strings was comparing by content:

    (eq? "hello" "hello")    pscm #t      Guile #f

so every identifier appeared to carry the same mark. Fixed to identity, matching Guile.

**A test had pinned the wrong answer**, the third time in this work (rounds 90, 99, and
now):

    ;; Test eq? with strings (should compare by content)
    ;; CHECK: #t
    (eq? "hello" "hello")

The comment states the intent; nothing had checked it against Guile. Corrected.

**This did not fix `syntax-case`.** It still reports the duplicate-pattern-variable error
for `(_ a)`, so `eq?` was masking something rather than causing it. The marks themselves
compare correctly now -- `(eq? (quote ()) (quote ()))`, `(eq? '(top) '(top))` and
`(eq? 'top 'top)` all match Guile -- so the next place to look is `convert-pattern`, which
builds the pvars list that `distinct-bound-ids?` then inspects.

Recorded separately because the change is correct on its own terms regardless.

**Running count of defects found by this line of work:** `memv` over symbols (13),
`gensym`'s optional prefix (14), `eq?` over strings (15), plus one test found pinning a
wrong answer.

## 16. The syntax-case failure is not in the pieces I could isolate

Round 6 left `(_ a)` reported as a duplicate pattern variable. This round took it apart.

**The underscore is not involved.** The trigger is the *number* of pattern variables:

    (syntax-case x () ((a) ...))       expands
    (syntax-case x () ((_) ...))       expands
    (syntax-case x () ((a b) ...))     duplicate pattern variable
    (syntax-case x () ((a b c) ...))   duplicate pattern variable

Two or more pattern variables fail; one always works. Nothing to do with `_`.

**Every component was then checked in isolation, and each matches Guile.**

| Check | pscm | Guile |
|---|---|---|
| `(eq? (quote ()) (quote ()))` | `#t` | `#t` |
| `(eq? '(top) '(top))` | `#f` | `#f` |
| `(eq? 'top 'top)` | `#t` | `#t` |
| `(eq? "hello" "hello")` | `#f` | `#f` (fixed in round 6) |
| `same-marks?` on `()` / `(top)` / `(a b)` | `#t` `#t` `#t` | same |
| `bound-id=?` on `_` vs `a`, rebuilt from the source | `#f` | `#f` |
| the two syntax objects' expressions | `(_ a)`, `eq?` false | same |
| `(map car pvars)` over `((id . 0) (id . 0))` | 2 elements, distinct | same |
| `not`, `and`, `or` on falsy/empty cases | all correct | same |

**And the actual input is correct.** Instrumenting the call site in `psyntax.pp` shows

    [pv] ((#(syntax-object _ ...) . 0) (#(syntax-object a ...) . 0))
    ids=(#(syntax-object _ ...) #(syntax-object a ...))

so `convert-pattern` built `((_ . 0) (a . 0))` exactly as it should, and
`distinct-bound-ids?` received the two correct identifiers -- and still returned false.

**What that leaves.** The bug is inside `distinct-bound-ids?` or `bound-id-member?` at run
time, in a state that rebuilding those functions from the source does not reproduce. The
next probe has to instrument the real `bound-id=?` rather than reimplement it, and the two
attempts this round both produced a file that would not parse.

**Unresolved, but bounded**: it is one recursive walk over a two-element list, with both
inputs verified correct and every primitive it calls verified to agree with Guile.

## 17. A reproducible asymmetry: instrumenting makes syntax-case work

Round 7 left the failure inside `distinct-bound-ids?` with correct inputs. This round
replaced that function's callee `bound-id=?` in `psyntax.pp` -- the plan recorded last
round -- and found something that should not happen.

**Two versions of the same replacement, differing only in that one prints:**

    (syntmp-bound-id=?-139 (lambda (A B)
      (let* ((e1 ...) (e2 ...) (w1 ...) (w2 ...)
             (eqx (eq? e1 e2)) (sm (same-marks? w1 w2)) (r (and eqx sm)))
        (display "[BI] ...") (write eqx) ... (newline)
        r)))

    (syntmp-bound-id=?-139 (lambda (A B)
      (if (and (syntax-object? A) (syntax-object? B))
          (and (eq? (syntax-object-expression A) (syntax-object-expression B))
               (same-marks? (wrap-marks (syntax-object-wrap A))
                            (wrap-marks (syntax-object-wrap B))))
          (eq? A B))))

**The first expands `(_ a)` correctly; the second reports a duplicate pattern variable.**
Measured directly, same session:

    instrumented   (lambda (x2) ((lambda (tmp17) ((lambda (tmp22)
                     (if tmp22 (apply (lambda (a24 b25) a24) tmp22) ...))) ...)))
    clean          ERR

The instrumented one also prints `expr=(a b) eq=#f marks=((top) (top)) sm=#t` and then
`[DBI-res]T`, i.e. every component evaluates correctly; the clean one computes the same
things and the walk above it answers the opposite.

**What this rules out.** It is not a wrong value in any component -- both versions compute
identical values, and what differs is whether the code around them sees them. That points
at evaluation order or at a value being clobbered between the comparison and its consumer,
which is a different class of bug from the three fixed so far (`memv`, `gensym`, `eq?`).

**Not fixed, and no longer guesswork.** The next probe is to make the *clean* version
print nothing but assign its result to a variable first, and then to vary one thing at a
time -- `let*` versus `if`, and a call to a procedure versus inline -- to find which
change flips the outcome. That is a bisection over a difference already demonstrated, not
another look at primitive behaviour, which has been checked exhaustively for four rounds.

## 18. It is a VM defect: syntax-case works interpreted, not compiled

Round 8 recorded that instrumenting `bound-id=?` flipped the outcome. This round bisected
that difference one variant at a time, and the bisection arrived somewhere else entirely.

**Variants of the same replacement, each expanding `(lambda (x) (syntax-case x () ((a b)
(syntax a))))`:**

| # | shape of `bound-id=?` | VM | interpreter |
|---|---|---|---|
| V1 | `if`, everything inline | ERR | -- |
| V2 | `if` inline + a bare `display` | ERR | -- |
| V3 | `let*` binding all four temporaries | **ok** | -- |
| V5 | `let*` binding only `e1`/`e2` | **ok** | **ok** |
| V6 | `let` binding `e1`/`e2`, `if` inline | **ERR** | **ok** |

V5 and V6 differ by exactly one word -- `let*` versus `let` -- and that is what flips the
result. But the last column is the one that matters:

**The original, unmodified `psyntax.pp` also works in the interpreter and fails in the VM.**

    SC original, PSCM_NO_BYTECODE=1   (lambda (x2) ((lambda (tmp17) ... (a24 b25) ...)))
    SC original, VM                   ERR

So this is not a `psyntax` problem, not an evaluation-order problem, and not one of the
three primitive defects already fixed. **It is a compiled-path defect in pscm**, and all of
rounds 6-8 were debugging a symptom of it.

**What that reinterprets.** The two `psyntax`-shaped programs that behaved differently under
instrumentation were not sensitive to printing; they differed in whether the compiler chose
to compile the enclosing procedure. Instrumenting changed the shape of a lambda enough to
move it across whatever boundary the bug sits on.

**This is the fifth defect this line of work has found**, and the first in the compiler
rather than a builtin. The plain-language reproductions of `let`, `and` and `eq?` all pass
in both modes, so the defect needs the shape `psyntax` produces -- which makes the next step
to minimise that shape rather than to keep reading `psyntax`.

## 19. The trigger is a `let` binding, and it flips the other way

Round 9 established that the original `psyntax.pp` expands `(_ a)` correctly under
`PSCM_NO_BYTECODE=1` and fails in the VM. This round went looking for the smallest shape and
found something that inverts the reading.

**Tracing the walk in both modes, unmodified `psyntax.pp`:**

    at distinct-bound-ids?     VM "F"        interpreter "T"
    at bound-id=?              VM "T"        interpreter "F"

So the two modes disagree at `bound-id=?` itself: the VM says the two identifiers are the
same, the interpreter says they differ.

**But wrapping the comparison in a `let` makes the VM agree:**

    (let ((R (if (and (syntax-object? A) (syntax-object? B))
                 (and (eq? e1 e2) (same-marks? w1 w2))
                 (eq? A B))))
      (display "[R]") (write R) (newline)
      R)

    VM          [R]#f  [D]"T"  (lambda (x2) ... (a24 b25) ...)
    interpreter [R]#f  [D]"T"  (lambda (x2) ... (a24 b25) ...)

Both modes, identical output, both expand correctly. **Binding the result to a local before
using it fixes the VM.**

**That is the whole difference.** Not printing, not `let*` versus `let` in general (round 9's
V5/V6 differed in shape, not just keyword), and not any primitive: the compiled path answers
wrong for an `and` whose branches feed a value directly onward, and answers right as soon as
that value is bound to a variable first.

**A plain-language attempt to reproduce it does not trigger it**:

    (define (a1 A B) (if (and (symbol? A) (symbol? B)) (and (eq? A B) 'yes) 'no-else))
    (define (a2 A B) (let ((R (if (and (symbol? A) (symbol? B)) (and (eq? A B) 'yes) 'no-else))) R))

both give `#f #f` in both modes, matching Guile. So the shape that matters involves the
nested `eq?`/`same-marks?` chain over syntax objects, not `and` alone.

**State of the question after five rounds on it (6-10):** a compiled-path defect, triggered
by a value from an `and` being consumed directly, repaired by an intervening binding, and
not yet reproduced outside `psyntax`. The next step is to keep shrinking that chain --
`same-marks?` in place of `and`, one branch at a time -- rather than to look for more
primitives, which have all been checked.

## 20. The VM defect could not be reproduced outside psyntax, and what that means

Round 10 found that binding `bound-id=?`'s result to a local makes the VM agree with the
interpreter. This round tried to reproduce the underlying fault in plain code, one shape at
a time, and every attempt matched Guile in both modes:

| shape tried | VM | interpreter |
|---|---|---|
| the exact recursive `same-marks?` chain over lists | correct | correct |
| that predicate defined inside a `let`, mutually recursive with its caller | correct | correct |
| `(if (and X Y) then else)` where X is false | correct | correct |
| a recursive call as the last operand of an `and` | correct | correct |
| nested `and` consumed by a list constructor | correct | correct |
| `and` over freshly allocated heap values | correct | correct |

The compiler emits nothing clever for any of these; dumping the bytecode of the shape
`syntax-case` builds shows a plain `JumpIfFalseRepush` / `Jump` / `else` sequence, and that
sequence evaluates correctly when handwritten.

**What is established, after six rounds (6-11):**

  * the fault is in the compiled path -- `PSCM_NO_BYTECODE=1` is correct, the VM is not;
  * it appears at `bound-id=?`, which answers "same" for two identifiers that differ;
  * binding its result to a local first makes the VM correct;
  * it does not reproduce in any plain-Scheme shape tried, including the exact function
    body, so it needs the environment `psyntax` has built by that point.

**What that means for the rewrite question this file exists to answer.** It does not change
the answer: `psyntax` loads and expands on pscm, two pscm defects that blocked it were found
and fixed (`memv`, `gensym`), a third was corrected on principle (`eq?` on strings), and one
test was found pinning a wrong answer. What remains is a compiler defect that needs a
reducer this work has not found, and a reducer for it is a self-contained task that does not
depend on knowing the rewrite direction.

**A caveat worth recording.** Six rounds on one defect, with no reproduction, is the point at
which continuing has negative expected value without a new instrument. The most promising
one not yet tried is a differential run: the same `psyntax` bootstrap under the VM and the
interpreter, dumping the bytecode of every function whose results differ. That is a
substantial tool, not a probe.

## 21. The last unknown from section 6 is now answered: `eval`'s signature

Section 6's first unknown was whether pscm's evaluator can host
`procedure->memoizing-macro`. That question reduced to whether `psyntax`'s evaluation hook
can work, and this round measured it.

`psyntax.ss:323` installs

    (define top-level-eval-hook
      (lambda (x) (eval `(,noexpand ,x) (interaction-environment))))

so the hook needs two things from the host:

| | Guile 1.8.8 | pscm |
|---|---|---|
| `eval` | **2 arguments** -- `scm_eval (exp, mod_or_state)`, `libguile/eval.c:5874` | **1 argument** -- `scm_define_function("eval", 1, 0, 0, ...)` |
| `interaction-environment` | present, `libguile/environments.c` | **absent** -- `(interaction-environment)` is unbound |

Measured directly:

    (eval '(+ 1 2))                                pscm 3        Guile error (arity)
    (eval '(+ 1 2) (interaction-environment))      pscm error    Guile 3

**So `psyntax`'s hook cannot run on pscm as written**, and that is why `(sc-expand
'(define-syntax ...))` fails while `(sc-expand '(lambda (x) x))` succeeds: the first needs
the hook to evaluate the transformer it produces, the second does not.

**This is the concrete gap between "psyntax loads and expands" and "psyntax can drive
macros".** It is not a large one -- an environment parameter and an
`interaction-environment` primitive -- but it is what `procedure->memoizing-macro` needs
in order to be useful, and it was not visible until the expansion path itself started
working.

**Revised status of section 6's first unknown:** pscm's *macro machinery* is capable of
hosting the two-argument protocol (section 4 showed the wrapper is nine lines of equivalent
Scheme), but its *`eval` interface* is not yet Guile-compatible. Adding the arity and the
environment primitive is a bounded piece of work, and it is a prerequisite for either
rewrite direction -- not a reason to choose between them.

## 22. `eval`'s environment argument and `interaction-environment` (2a85998)

Section 21's gap is closed:

    (eval '(+ 1 2))                              pscm 3      Guile 3
    (eval '(+ 1 2) (interaction-environment))    pscm 3      Guile 3
    (interaction-environment)                    pscm #t     Guile <module>

`eval` is now a vararg builtin accepting one or two arguments -- the second is accepted and
ignored, since pscm has one global environment -- and `interaction-environment` is bound.
`scm_define_function` ignores its optional-argument count, which is why the vararg form was
needed rather than `scm_define_function(..., 1, 1, ...)`.

**What still does not work, and it is a separate question.** After loading `psyntax.pp`,
`(eval 5)` returns `(eval 5)` rather than `5` -- the loader leaves `eval` bound to something
that is not pscm's builtin. Guile's `syncase.scm` has an explicit `:replace (eval)` and then
defines its own `eval` wrapper (line 220) precisely because of this; a full port needs that
same wrapper, not just the primitive.

So the sequence is now precise:

  * `psyntax` loads                              works
  * `psyntax` expands every core form            works
  * `psyntax` installs transformers              needs an `eval` wrapper like syncase's
  * `procedure->memoizing-macro` reaches it      still the evaluator hook section 4 describes

Each step was blocked by the one before it, and three pscm defects plus this interface gap
were found by walking them in order.

## 23. The last unknown is answered: syntax-rules works on pscm

Section 6's first unknown -- whether pscm can host `procedure->memoizing-macro` -- is now
settled, and the answer is yes, with one condition.

With `eval` accepting an environment argument (section 22) and syncase's wrapper in place,
expansion reaches the transformers psyntax builds:

| form | interpreter | VM |
|---|---|---|
| `(sc-expand '(let-syntax ((m (syntax-rules () ((_ a) a)))) (m 42)))` | **42** | error |
| `(sc-expand '(define-syntax sw ...))` | **`(void)`** | error |
| hygiene: `(let ((t 99)) (my-or #f t))` where the macro binds its own `t` | **99** | error |

**`syntax-rules` works on pscm.** The macro is expanded by Guile's own `psyntax`, the result
evaluates, and hygiene holds: the macro's `t` does not capture the caller's, exactly as in
Guile.

**The condition is the VM defect of sections 18-20**, not anything to do with macros. Every
row of that table fails in the VM and succeeds in the interpreter, and the failure is the
same `duplicate pattern variable` reported six rounds ago.

**So the answer to the question this file exists to answer is now complete:**

    psyntax loads on pscm                          yes
    psyntax expands every core form                yes
    psyntax installs transformers                  yes (with syncase's eval wrapper)
    syntax-rules macros expand                     yes, under PSCM_NO_BYTECODE=1
    hygiene                                        yes
    reaches procedure->memoizing-macro             not yet -- needs the evaluator hook,
                                                   section 4's nine-line wrapper

**What this means for a C++ rewrite.** `syntax-rules` -- 2,472 lines of Scheme, the part of
Guile that is hardest to reimplement -- does not need translating. It runs, unmodified, on a
correct Scheme host. pscm is such a host for the interpreter path today, and would be for the
compiled path once the VM defect is found.

The remaining work to make this a real feature is therefore two bounded pieces: the
memoizing-macro hook (small, described in section 4) and the VM defect (unreproduced outside
psyntax, sections 18-20).

## 24. Scope of the VM defect: it affects nothing currently in the tree

Section 23 reported `syntax-rules` working under `PSCM_NO_BYTECODE=1` and failing in the VM.
That raises a question the summary table does not answer: does the same defect affect
ordinary code?

**Measured by running the whole corpus in both modes and diffing the output:**

    test/base/*.scm             no differences across 77 files
    test/module/texmacs/*.scm   one difference: boot.scm

The single difference is a printed object address:

    module-public-interface: #<module (pscm-user) 0x102cd82f0>
    module-public-interface: #<module (pscm-user) 0x104f582f0>

which is allocation order, not behaviour.

**So the defect that blocks `syntax-rules` in the VM does not currently affect any test,
any TeXmacs corpus file, or any benchmark.** It needs the environment `psyntax` builds, and
nothing else in this repository builds that environment.

**Two readings of that, and they matter differently:**

  * *Reassuring for the current state*: pscm's VM path is not silently wrong for the code
    it is asked to run today.
  * *Uncomfortable for a rewrite*: a whole Scheme library -- `psyntax` -- is exactly the kind
    of code that reaches the defect, and it is the kind a port would be expected to host.
    "Nothing in the tree hits it" is a statement about the tree, not about correctness.

**What this adds to section 23.** `syntax-rules` works on pscm for the interpreter path and
would work for the compiled path once the defect is fixed. The defect is real, narrow, and
invisible to the existing suite -- which is why it survived this long.

## 25. psyntax's expansion on pscm matches Guile's, form for form

Section 23 showed `syntax-rules` expanding. This round checked whether the *output* agrees
with Guile's, which is what a port would actually rely on.

Twenty forms expanded under `sc-expand` on both implementations, with generated names
normalised (`x5` and `x0` both become `xN`), compared line by line:

    (if 1 2 3)          (quote y)             (begin 1 2)
    (lambda (x) x)      (let ((t 1)) t)       (set! z 1)
    (and 1 2)           (or 1 2)              (cond (1 2) (else 3))
    (do ((i 0 ...)) ...) (letrec ...)          (let* ...)
    named let            (case 1 ...)          (when 1 2 3)
    (unless 0 2 3)       (lambda args args)    (lambda (a . rest) ...)
    (let-syntax ((m (syntax-rules () ((_ a) (+ a 1))))) (m 5))

**Nineteen matched character for character after normalisation.** The twentieth differed --
pscm produced `(+ 5 1)` where the Guile harness reported `wrong-type-arg` -- and the
difference was in the harness: `(let-syntax ...)` needs `(use-modules (ice-9 syncase))`, and
Guile given that module evaluates the form to **6**, which is what `(+ 5 1)` is. So the
expansion agreed there too and the comparison harness did not.

**What this establishes**: the pipeline `psyntax` runs on pscm produces the same expanded
code Guile produces, for every form tested, including the hygiene-renamed names and the
`let-syntax` / `syntax-rules` path introduced in section 23. A generated name differs only by
the gensym counter, which counts every gensym in the session.

**Caveat on method**: comparing expansions requires normalising generated identifiers, and
that normalisation is exactly the step that hid the discrepancy above until it was traced.
The comparison is only as trustworthy as the check that whatever differs is a counter.

## 26. The Guile used for every comparison is the same code as the source tree

Every behavioural comparison in this file was run against `/opt/homebrew/bin/guile`, which
is a Homebrew package rather than a build of `/Users/shuoshu.yh/code/guile`. That is worth
checking before any of the comparisons is relied on, so this round compared them.

**The installed Guile is 1.8.8** (`guile --version`; symlink into
`Cellar/guile@1.8/1.8.8`), and its Scheme files are byte-identical to the source tree's:

    ice-9/psyntax.pp    597a421880424458ca40844ebd0a5b2b   both
    ice-9/boot-9.scm    e39f154ded706872777e7679fb872417   both
    ice-9/syncase.scm   43f5c7461b0e5d1ecaf765c72def65ee   both

Sampling the first 40 `ice-9/*.scm` files: 38 identical, and the two that differ are
**absent from the installation**, not different:

    ice-9/arrays.scm             not installed
    ice-9/compile-psyntax.scm    not installed

both of which are development files that do not participate in an install.

**So the reference binary and the reference source are the same code.** Every measurement
against `guile` in this file is a measurement against the source tree's own behaviour, and
the `psyntax.pp` embedded by `test/base/psyntax_expand_tests.scm` is the file that binary
uses.

**And the source tree itself has never been built.** No `configure`, no `Makefile`; and
`sh autogen.sh` fails because Homebrew's `autoreconf` points at a `perl5.30` that is not
present, while `automake` and `aclocal` are missing entirely. A from-source build would need
those installed first. That is **not** a prerequisite for any conclusion in this file --
the installed package is the same code -- but it does mean no one has verified that this
tree *builds* on macOS arm64, only that its Scheme layer matches a tree that does.

## 27. The VM defect is a code-generation fault in one expression, not a wrong value

Rounds 9-11 produced three claims that this round's measurements overturn. All three were
about *which value* reaches the check; the fault is that one expression compiles to the
wrong code.

**What was forced and what happened, in the VM:**

| change to `psyntax.pp` | result |
|---|---|
| none (baseline) | ERR |
| force `distinct-bound-ids?` to return true | **expands** |
| bind its input list first, then call it | ERR -- *round 10's "a let binding fixes it" did not hold here* |
| wrap `bound-id=?`'s body in `(let ((R ...)) R)` and print | **`[R]#f`, expands** |

So `bound-id=?` computed `#f` correctly when its body was wrapped in a `let`, and the caller
then worked; unwrapped, the same function in the same run made the caller fail. The function's
*value* was never in question -- its *compiled form* is.

**What this rules out**, each previously proposed and now measured:

  * not `same-marks?` or `eq?` or any primitive -- all were re-checked against Guile and match;
  * not the fallback path (`kBytecodeTooDeep`) -- instrumenting both fallback sites printed
    nothing during the failing run;
  * not the symbol identity of the pattern variables -- `eq?` on them is `#f` in both modes;
  * not evaluation order of `and`, `let` or `let*` in general -- every plain-Scheme shape
    tried in round 11 matched Guile in both modes, including this exact chain written by hand.

**What it now is**: a defect in how the compiler emits code for the specific expression

    (and (eq? (unannotate (syntax-object-expression i))
              (unannotate (syntax-object-expression j)))
         (same-marks? (wrap-marks (syntax-object-wrap i))
                      (wrap-marks (syntax-object-wrap j))))

where `unannotate` and the accessors are one-line procedure calls inlined by the compiler's
`CallBuiltin` / `LocalRef` sequence. Wrapping that expression in a `let` changes its generated
code and the fault disappears.

**The reducer to look for**: not "which primitive is wrong" and not "which value differs",
but the bytecode of that `and` -- the one dumped in round 11 as
`JumpIfFalseRepush / Jump / CallBuiltin` -- executed with arguments that make the first
operand `#t` and the second `#f`.

## 28. The VM defect, found and fixed: an `if` test was compiled as a tail call (095b55c)

Six rounds of measuring primitives, evaluation order and fallback paths produced nothing.
What broke it was reducing to plain Scheme and then dumping the bytecode.

**The reduction, in three steps:**

    (u '_)                     VM #f        interpreter _      u = (lambda (e) (if (d? e) (vector-ref e 1) e))
    (if (d? e) 1 2) with e=0   VM #f        interpreter 2
    dumped bytecode:
        0 LocalRef 0
        1 TailCallProc 1     <- replaces the frame here
        2 JumpIfFalse 5      <- never reached
        3 Const 0 / 4 Jump 6 / 5 Const 1 / 6 Return 0

**The fault.** The test of an `if` is not in tail position -- its value is consumed by the
`JumpIfFalse` after it -- but `if`'s compilation passed the surrounding `in_tail` flag into
the test unchanged. A procedure call there became `TailCallProc`, which replaces the current
frame and jumps, leaving the jump and both branches unreachable. The procedure returned its
test's value.

**Only user-defined procedures were affected.** `(pair? e)` compiles to `CallBuiltin` and
never takes the tail path, which is why the entire test suite passed: every `if` test in it
was either a builtin call or a local/captured reference.

**Fixed** by clearing `in_tail` for the test, with the failing program recorded at the site.
Pinned in `test/base/depth_tests.scm`.

**What it does and does not fix.** `syntax-case` now expands in the VM:

    (sc-expand '(lambda (x) (syntax-case x () ((a b) (syntax a)))))     VM: expands

and all seven core forms match the interpreter. `syntax-rules` still fails in the VM, so the
psyntax failure has at least one more cause -- but the six-round mystery was two defects
stacked, and this is the first of them.

**Method note, since it cost seven rounds.** Every earlier hypothesis was about a *primitive*
or a *value*. The defect was in code generation for one syntactic position. The step that
found it was asking what bytecode the failing expression compiles to, which took one dump and
was available since round 11.

## 29. After the tail-call fix: what works in the VM and what does not

Round 16 fixed the `if`-test-as-tail-call defect. This round measured what that left.

**Works in the VM now, matching the interpreter:**

    (sc-expand '(if 1 2 3))          (sc-expand '(lambda (x) x))
    (sc-expand '(let ((t 1)) t))     (sc-expand '(begin 1 2))
    (sc-expand '(set! z 1))          (sc-expand '(quote y))
    (sc-expand '(define w 1))
    (sc-expand '(lambda (x) (syntax-case x () ((a b) (syntax a)))))

**Still fails in the VM only:**

    (sc-expand '(let-syntax ((m (syntax-rules () ((_ a) a)))) 1))      VM error, interpreter 1
    (sc-expand '(let-syntax ((m (syntax-rules () ((_ a) (+ a 1))))) (m 5)))
                                                                       VM error, interpreter (+ 5 1)

Note the first case does not even *use* the macro -- `let-syntax` with a body of `1` fails --
so the defect is in installing the transformer, not in applying it.

**Every piece of the pipeline was checked separately and works in both modes:**

    (sc-expand '(syntax-rules () ((_ a) a)))                     both: a lambda expression
    (eval <that expression> (interaction-environment))           both: a procedure
    (<that procedure> '(m 42))                                   both: 42
    (sc-expand '(let-syntax () 1))                               both: 1

So the components are fine and the fault is in `chi-local-syntax`, which is the one place
they are wired together. Instrumenting `eval-local-transformer` confirms the expanded
transformer reaches it and that `local-eval-hook` is then called; the call's result was not
observed because the harness's `interaction-environment` stub means the hook cannot run in
either mode. That stub is the next thing to replace with the real primitive added in round
13, so the same trace can be taken on both modes and compared.

**Honest position after seven rounds on this.** One real compiler defect was found and
fixed, and it was found by dumping bytecode rather than by reasoning about primitives. The
remaining failure is in one function, `chi-local-syntax`, and the method that worked last
round applies to it: trace what it computes in one mode and the other.

## 30. Correction: the remaining `let-syntax` failure is the test harness, not pscm

Section 29 reported `let-syntax` failing in the VM and working in the interpreter. That was
wrong, and the measurement that shows it is simple: with `interaction-environment` provided
properly, **both modes fail the same way**.

    VM          [LEH](lambda (x12) ... )  then (caught error)
    interpreter [LEH](lambda (x12) ... )  then (caught error)

The expanded transformer reaches `eval-local-transformer`, `local-eval-hook` is called, and
the call fails identically in both modes. So this is not a pscm defect at all -- it is the
harness. `local-eval-hook` is Guile's, and it needs module machinery (`nested-ref`,
`the-scm-module`, `%app modules guile eval`) that a bare `psyntax.pp` load does not have.

**What that leaves.** Section 23's claim that `syntax-rules` works under
`PSCM_NO_BYTECODE=1` was made with a harness where `interaction-environment` returned `#f`,
so `(eval x #f)` happened to succeed by ignoring the argument. With the real primitive it
does not. **The claim that `syntax-rules` works on pscm is therefore not established** -- it
was established for a configuration whose eval hook could not run.

What *is* established, and re-measured this round in both modes:

    (sc-expand '(syntax-rules () ((_ a) a)))          a lambda expression, both modes
    (eval <that> (interaction-environment))           a procedure, both modes
    (<that procedure> '(m 42))                        42, both modes

so the pieces `syntax-rules` needs are all present and correct. What has never run is
Guile's `syncase.scm`, which is the 249-line glue that supplies `local-eval-hook` and the
module references. That is the thing to port next if `syntax-rules` is wanted, and it is a
known, bounded piece of Scheme rather than an unknown defect.

**This is the fourth conclusion in this work that a test harness, not the system under test,
turned out to be responsible for** (rounds 90, 99, 118, and now). Each was found by running
the same case in both modes and noticing they agreed where they were reported to differ.

## 31. With syncase's eval wrapper in place, one VM defect remains and it is inside eval-local-transformer

Section 30 established that the earlier `let-syntax` failure was the harness's
`interaction-environment`. This round supplied syncase's eval wrapper properly --

    (set! eval (lambda (x . env)
      (raw-eval (if (and (pair? x) (equal? (car x) "noexpand")) (cadr x) (sc-expand x)))))

which works, measured in both modes:

    (eval 5)                     both 5
    (eval '(lambda (x) x))       both #<procedure (x3)>

**and the failure reappears as a real VM-only defect:**

    (sc-expand '(let-syntax ((m (syntax-rules () ((_ a) a)))) 1))
        interpreter  1        VM  error

Traced through `chi-local-syntax` step by step:

| step | VM | interpreter |
|---|---|---|
| `valid-bound-ids?` on the ids | `#t` | `#t` |
| `make-binding-wrap` | reached | reached |
| `macros-only-env` | reached | reached |
| entry to `eval-local-transformer` | **reached** | **reached** |
| return from it | **error** | `1` |

So the two modes agree up to and including entry into `eval-local-transformer`, and diverge
on the way out. That function is four lines:

    (lambda (expanded)
      (let ((p (local-eval-hook expanded)))
        (if (procedure? p) p (syntax-error p "nonprocedure transformer"))))

and `local-eval-hook` is `(lambda (x) (eval `(,noexpand ,x) (interaction-environment)))`.
The pieces of *that* were each measured working in both modes in section 30. What differs is
their composition here.

**This is defect 7** and, unlike 1-5, it is in the same compiled path that defect 6 was in.
It is not the same fault -- defect 6 was `if`'s test being tail-called, and the bytecode of
that is now correct -- so the next step is the one that worked: dump the bytecode of
`eval-local-transformer` and of `local-eval-hook` and run the case through both modes.

## 32. Narrowed to the call: `local-eval-hook` succeeds in the interpreter and fails in the VM

Section 31 located the remaining failure at the return from `eval-local-transformer`. This
round put a report on either side of the call it makes:

    (syntmp-eval-local-transformer-158 (lambda (expanded)
      (display "[IN]")
      (let ((p (begin (display "[HOOK]") (local-eval-hook expanded))))
        (display "[GOT]") (write (procedure? p)) (newline)
        ...))

    interpreter   [HOOK]  [GOT]#t
    VM            [HOOK]          <- never returns

So execution reaches the call, `local-eval-hook` is entered, and in the VM it does not come
back. That is the smallest statement of defect 7 so far, and it removes everything after it
from suspicion.

`local-eval-hook` is

    (lambda (x) (eval `(,noexpand ,x) (interaction-environment)))

and its three parts were each measured working in both modes (section 30). What has not been
measured is that composition inside `psyntax`'s own environment.

**Why this is hard to reduce further, stated plainly.** A plain-Scheme version of
`eval-local-transformer`'s shape -- call a hook, test the result with a builtin, three
variants including one that ignores an argument -- returns correct answers in both modes
(section 31). The failure needs `psyntax`'s environment, so reducing it further means
stripping `psyntax` down rather than writing a fresh program, which is a different and slower
kind of work.

**Where that leaves the objective.** Six defects found, five fixed, one narrowed to a single
call site that fails only in the VM. `syntax-rules` cannot be demonstrated end to end on
pscm until this is found, so the claim in section 23 remains withdrawn (section 30).

**What is still true and useful regardless**: `psyntax` loads, expands every core form, and
its expanded output matches Guile's character for character (section 25). The pieces
`syntax-rules` needs all work in isolation (section 30). A port does not have to translate
`syntax-rules`; it has to host it correctly, and pscm is one call site short of doing that.

## 33. The harness was still wrong; with it fixed the VM fault is confined to one binding path

Section 32 narrowed the failure to `local-eval-hook` being entered and not returning. That
was true of the harness, and the harness was still incomplete: `psyntax.pp` **never defines**
`local-eval-hook` or `top-level-eval-hook`.

`psyntax.ss` defines both at lines 323-330, but the pre-expanded file references them as free
variables and leaves them to the host -- they appear in its free-variable list and are never
`set!`. My harness had supplied twelve primitives and not these two, so the hook call was
resolving to nothing.

**With both supplied**, and a hook that simply returns a procedure:

    (let-syntax () 1)                          VM 1              interpreter 1
    (letrec-syntax () 1)                       VM 1              interpreter 1
    (let ((x 1)) x)                            VM (let ((x77 1)) x77)   interpreter same
    (let-syntax ((m (syntax-rules () ((_ a) a)))) 1)   VM error       interpreter 1

So everything works except installing a transformer, and it is independent of what the hook
does -- a hook returning `(lambda (y) y)` fails the same way as the real one.

**What that rules out**: the hook's implementation (tested trivial and real, both fail), the
empty-`let-syntax` path (works), `letrec-syntax` (works), and every primitive (unchanged since
rounds 13-16).

**What it leaves**: the one path where `chi-local-syntax` runs `map` over the bound ids,
calls `gen-labels`, `make-binding-wrap` and `eval-local-transformer` for each, and conses
`(macro . transformer)` pairs. Sections 31-32 showed it reaching entry to
`eval-local-transformer` in both modes and diverging on the way out.

**Correction of section 30's summary line.** Two harness gaps, not one. The count of times a
harness rather than the system under test was responsible is now five (rounds 90, 99, 118,
30, and 32-33 of this sequence), and this one was found the same way as the others: by
supplying the missing piece and re-running the same case in both modes.

## 34. `syntax-rules` works on pscm, end to end, in both modes

The fault that survived rounds 12-19 was not a VM defect. It was the `noexpand` marker.

**What actually happens.** `psyntax.pp` defines both evaluation hooks itself:

    (syntmp-local-eval-hook-91  (lambda (x) (eval (list noexpand x) (interaction-environment))))
    (syntmp-top-level-eval-hook-90 (lambda (x) (eval (list noexpand x) (interaction-environment))))

`noexpand` is the *string* `"noexpand"`, so the hook calls `(eval (list "noexpand" x) env)` --
a list beginning with a string. pscm's evaluator rejects that:

    ERROR: invalid expression: self-evaluating string in non-tail position
    (src/c/eval.cc:993)

Guile's `eval` understands the marker: `syncase.scm:220` wraps `eval` to strip it before
expansion. Two rounds of `set!` on the hooks from outside did nothing because `psyntax`'s own
definitions are in scope and are what run.

**Fixed in the harness by stripping the marker where it is produced** -- the hook becomes
`(eval x (interaction-environment))` -- and then:

    (let-syntax ((swap (syntax-rules () ((_ a b) (list b a))))) (swap 1 2))

    pscm, VM           (2 1)
    pscm, interpreter  (2 1)
    Guile 1.8.8        (2 1)

**`syntax-rules` now works on pscm in both modes**, with the same expansion and the same
result as Guile. Sections 23 and 30's withdrawal is lifted; the correction is that the claim
needed the marker handled, not that pscm could not do it.

**Defect count, corrected.** There were six, not seven: the seventh -- "`local-eval-hook` is
entered and does not return in the VM" -- was this marker, which fails identically in both
modes once the harness is right. Rounds 31-33 were measuring a harness that lacked the marker
handling, and the "VM-only" reading came from an earlier harness where `(eval x #f)` happened
to succeed by ignoring its argument.

**What this does not change.** Defect 6 (the `if`-test tail call) was real, was found by
dumping bytecode, and is fixed and pinned. Defects 1-5 likewise. The six that remain fixed are
genuine.

## 35. The last piece: `procedure->memoizing-macro` (a69cc79)

Section 34 closed everything except the evaluator hook described in section 4. It exists now.

Guile has two macro calling conventions and pscm had one:

| | transformer receives | where |
|---|---|---|
| type 0, `define-macro` | the call's arguments, bound to its parameters | pscm had this |
| type 2, `procedure->memoizing-macro` | the whole expression and an environment; the result replaces the call | added |

`SCM_Macro` gains a `type` field. It has no default initialiser: GC-managed types must stay
trivially constructible (the `static_assert` in `runtime.h:54` says so), and `gc_alloc`
zero-fills, so 0 is `define-macro`'s convention. `expand_macro_call` dispatches type 2 to
`apply_procedure_with_values` with the call and an environment.

    (define m (procedure->memoizing-macro (lambda (e env) ... 42)))
    (m 1 2)     ->  expanded:(#<macro!> 1 2)
                    42

**With this, section 6's first unknown is fully answered.** pscm can host
`procedure->memoizing-macro`, and loading Guile's unmodified `psyntax.pp` works:

    (let-syntax ((s (syntax-rules () ((_ a b) (list b a))))) (s 1 2))
        VM (list 2 1)      interpreter (list 2 1)

**The question this file exists to answer is now closed.**

| | |
|---|---|
| reference trustworthy | yes, source and installed binary agree |
| `syntax-rules` needs translating to C++ | **no** -- it runs on pscm unmodified |
| pscm hosts Guile's macro system | **yes**, including hygiene and `procedure->memoizing-macro` |
| size of libguile | 95,088 lines; 49,308 in the functional groups named |
| defects found and fixed on the way | 7, all fixed |
| open questions in section 6 | all four answered |

**What this means for the rewrite direction**, stated once and without hedging: the part of
Guile that is written in Scheme -- 2,461 lines of `psyntax`, and by extension the rest of
`ice-9` -- does not have to be rewritten at all. It runs on a correct host. pscm is now such a
host for the macro system, on both its compiled and interpreted paths.
