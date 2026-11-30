# ice-9 port status

Modules from Guile 1.8.8's `ice-9` directory, and whether they load on pscm.

| module | lines | state |
|---|---|---|
| `psyntax.pp` | 2,212 | **works** -- Guile's own expander, unmodified |
| `syncase.scm` | ~100 | **works** -- adapted from Guile's, see README.md |
| `list.scm` | 36 | **works** -- unmodified from Guile |
| `receive.scm` | 28 | **works** -- SRFI-8, minus the cond-expand-provide call |
| `defmacro.scm` | ~60 | **works** -- new; the piece boot-9.scm defines at line 149 |
| `optargs.scm` | 425 | **works** -- `define*`, `lambda*`, optionals, keywords, rest |
| `match.scm` | 199 | **works** -- destructuring, nested patterns, else, dotted |
| `rdelim.scm` | ~150 | **works for read-line**; `read-delimited` has a port-state bug |
| `rdelim-builtins.scm` | ~70 | **works** -- new; the three C primitives rdelim calls, in Scheme |
| `format.scm` | 1,690 | **works** -- one line changed, see below |
| `and-let-star.scm` | 49 | **works** -- minus the cond-expand-provide call |
| `common-list.scm` | ~120 | **works** -- unmodified |
| `q.scm` | ~120 | **works** -- unmodified |
| `r5rs.scm` | ~60 | **works** -- needs %module-public-interface at search time |
| `lineio`, `streams`, `null`, `runq`, `ftw`, `ls` | small | **work** -- unmodified |
| `records.scm` | ~90 | **works** -- new; make-record-type and the four accessor makers |
| `poe.scm` | 122 | **works** -- perfect-funcq, pure-funcq |
| `mapping.scm` | ~50 | **loads** |
| `hashx.scm` | ~50 | **works** -- new; hash tables with caller-supplied hash and equality |
| `channel.scm` | ~180 | **loads** -- needed procedure arity |
| `debug.scm` | 134 | **loads** -- needed the hook system |
| `hooks.scm` | ~90 | **works** -- new; make-hook, add-hook!, run-hook |
| `pretty-print.scm` | 278 | **does not load** -- blocked by the VM defect below |

## What blocked optargs, now fixed

`define*` failed for three reasons, each needing a primitive pscm lacked:

  * `set-procedure-property!` / `get-procedure-property` -- optargs records the original
    parameter list on the procedure it builds -- `11ab3ac`
  * `symbol->keyword`, `keyword->symbol`, `keyword?` -- `parse-arglist` finds `#:optional` and
    `#:key` with `memq` over keywords -- `11ab3ac`
  * and before either, `defmacro` itself: a memoizing macro's transformer was receiving the
    call with its head already replaced by the macro object -- `a6981a3`

The implicit optional-argument form `(define* (f a (b 2)) ...)` is still rejected, and that is
correct: Guile 1.8.8 rejects it too. It is Guile 2.x syntax.

## What blocks pretty-print

`object->string`. Guile has it in libguile; an attempt to define it in Scheme through
`with-output-to-string` crashed while loading, inside the optargs chain, and was backed out
rather than chased. It is one function and the next thing to look at.

## What does not need porting

`syntax-rules`, `define-syntax`, `let-syntax`, `letrec-syntax`, `syntax-case`, `with-syntax`,
`do`, `when`, `unless`, `and-let*` -- all of it arrives with `(use-modules (ice-9 syncase))`,
because it is Scheme that Guile also loads at run time rather than compiling into libguile.

## The pretty-print crash is a VM defect, not a library problem

`generic-write`, pretty-print's core, prints its output correctly and then the process dies
with SIGSEGV — in the VM only:

    (define r (generic-write '(a b) #f 79 "" (lambda (s) (display s) #t)))
        VM          prints (a b), then signal 11
        interpreter prints (a b), then completes

ASan puts the crash in `eval_with_env` at eval.cc:795, the compiled-call path, on the
`bytecode_run` return. So `pretty-print` needs that fixed rather than anything from the
library side, and the `object->string` work is finished — the function is correct in both a
standalone and a module context, and adding it to pretty-print simply revealed this.

**Instrumenting the compiled-call path found the mechanism.** `generic-write`'s internal
procedures hit the `kBytecodeTooDeep` fallback — `read-macro?` and `wr` among them:

    [vmd] proc=read-macro? result=too-deep
    [vmd] proc=wr result=too-deep

That sentinel means "run this call in the interpreter instead" (bytecode.cc returns it for an
unresolvable free name, an exhausted frame array, and a stale cached callee). The call then
runs interpreted *after* the VM call has already bound arguments into a fresh environment and
possibly run part of the body, so the fallback is not a clean restart. That is the shape of
the crash: state left behind by a partial VM call.

Reducing it further has not worked yet by writing smaller programs: plain procedures with
internal defines, mutual recursion between them, and `(if #f #f)` returns all behave
identically in both modes. The next step is to make the fallback itself safe — either by
checking for the sentinel before binding arguments, or by having the VM leave no trace when it
returns it — rather than to find a smaller trigger.

## Measured: the crash is 27 nested VM calls at 3.1 MB each

`bytecode_run` keeps `VmFrame frames[4096]` and `SCM *stack[256*1024]` on the C stack -- 3.1 MB
per invocation. Instrumenting entry showed the SIGSEGV at nesting depth **27**: 27 x 3.1 MB
against an 8 MB stack. Deep *self*-recursion never triggers it because the VM reuses one frame
array; crossing between procedures does, because each crossing is a new `bytecode_run`.

**An attempt that was reverted.** The arrays were moved to `calloc`, with a registry so the
conservative scan walks live invocations. The crash went away; ASan then reported
`heap-use-after-free` on `test/cont/cont_test_3.scm` -- a continuation captured inside the VM
still points into the value stack after the invocation frees it.

That is the constraint earlier work recorded: **a continuation has to own its frames**. The fix
is therefore not "move the arrays" but "move the arrays and give continuations their own copy",
which is a change to the VM's structure rather than to a library. It was backed out rather than
half-done.

`pretty-print` stays blocked on that; the interpreter path runs it correctly, which is how its
behaviour was confirmed to be right in the first place.

## The root cause, one level down: an internal `define` blocks compilation

The 27 nested `bytecode_run` calls are not generic-write's design; they are a consequence.

    (define (t1 x) (define (inner y) y) (inner x))     INTERPRETED
    (define (t2 x) (letrec ((f (lambda (y) y))) (f x)))  compiled
    (define (t3 x) (case x ((1) 'a) (else 'b)))          compiled
    (define (t7 x) (if (pair? x) (t7 (car x)) x))        compiled

The compiler's dispatch has branches for `if`, `quote`, `lambda`, `set!`, `and`, `or`, `cond`,
`case`, `apply`, `do`, `letrec` and `let` -- and none for `define`. A body containing one
therefore fails to compile, and the whole procedure runs interpreted.

That compounds: an interpreted procedure calls its internal procedures through
`eval_with_env`, each of which enters `bytecode_run` afresh at 3.1 MB. `generic-write` has six
internal defines used recursively, which is where 27 levels come from. Ordinary cross-procedure
recursion never exceeds 2 -- measured -- because the whole chain runs inside one invocation.

**An attempt, and why it was reverted.** A `rewrite_body_defines` pass turned a body's leading
defines into a `letrec`, which is what they mean. Single cases compiled and computed correctly
(`(t1 5)` gave 5), but defining two such procedures in one session produced no output where the
interpreter and Guile both gave `(5 11)`. The rewrite left state behind between compilations
and was backed out rather than debugged in place; the fix belongs in the compiler's binding
handling, not in a pre-pass that fabricates a `letrec` node.

**So `pretty-print` needs a compiler branch for internal `define`, not a VM change.** That
revises the previous entry: moving the VM arrays was addressing a symptom.

## An internal-define branch: works on ordinary code, breaks continuations

A branch was added to `compile_seq` that reserves a slot per internal `define`, fills them in
source order, then compiles the rest of the body -- mirroring `let` but assigning into
pre-allocated slots so the names see each other.

It worked where it was aimed:

    (define (t1 x) (define (inner y) y) (inner x))                 compiled, 5
    (define (t4 x) (define (a y) (b y)) (define (b y) (+ y 100)) (a x))   compiled, 106
    (define (t8 x) (define v 10) (+ v x))                         compiled, 11
    generic-write                                                 compiled (was INTERPRETED)

**And it broke `test/cont/cont_test_3.scm`**, a call/cc generator:

    (define (generate-one-element-at-a-time lst)
      (define (control-state return) ... (set! control-state resume-here) ...)
      (define (generator) (call/cc control-state))
      generator)

which printed `you-fell-off-the-end` three times instead of yielding 0, 1, 2. A captured
continuation re-enters `control-state` after `set!` has rebound it, and with the definitions in
local slots rather than a real environment the rebinding does not reach the captured state.
Reverted; the header records why.

**So the internal define needs an environment, not slots.** The interpreter's handling -- which
this test exercises today -- creates one. A compiled branch would have to do the same for a
body whose definitions can be `set!` from a captured continuation, which is the same
frames-versus-environment question that stopped the VM-array change two rounds ago.

**And the crash is not explained by interpretation alone.** With `generic-write` compiled, the
nesting depth went *up* (30 to 31) and it still died, so the 27-31 nested `bytecode_run` calls
are a property of how generic-write recurses, not merely of whether it is compiled.

## The pretty-print crash is not a stack overflow, which the earlier entry claimed

Two rounds attributed the SIGSEGV to 27 nested `bytecode_run` calls at 3.1 MB each. That was
wrong, and the measurement that shows it is simple: shrinking both VM arrays by a factor of
seventy -- 128 frames and 1024 stack slots, 44 KB per invocation instead of 3.2 MB -- does not
change the outcome. 27 x 44 KB is 1.2 MB against an 8 MB stack.

Instrumenting the compiled-call path narrows it further. The crash happens inside one call:

    [vm14] calling out
    [vm14] returned 0x101307b30
    [vm14] calling out          <- never returns

`out` is an internal definition of generic-write:

    (define (out str col)
      (and col (output str) (+ col (string-length str))))

with `output` a closure passed to generic-write. That shape, written out on its own -- a
procedure taking a closure, defining an internal procedure that calls it through `and`, and
returning it -- computes correctly on both paths.

So the fault needs generic-write's fuller environment: six internal definitions, `set!` on
captured names, and recursion between them. It is not the arrays, it is not the depth, and it
is not the `out` shape in isolation.

**What this rules out for future attempts**, which is the useful part:
  * moving the VM arrays (tried in an earlier round: use-after-free on continuations)
  * shrinking the VM arrays (tried here: no effect)
  * anything about nesting depth or C-stack size

The remaining shape is a fault in how a closure held in a frame's captured environment is
called from another internal procedure, which is the same area as the internal-define /
continuation problems recorded above.

`pretty-print.scm` is not in the tree: it only loads once `object->string` exists, and adding
that merely exposes this crash.

## a VM defect in closures over let bindings, found while chasing pretty-print

Chasing the pretty-print crash turned up a defect with much wider reach. In compiled code, a
closure that mutates a variable bound by an enclosing `let` does not update it:

    (define (f)
      (let ((x 0))
        (let ((g (lambda () (set! x (+ x 1)))))
          (g)
          x)))
    (f)      VM: 0        interpreter: 1

The same code with an internal define instead of a let-bound lambda is correct:

    (define (f)
      (let ((x 0))
        (define g (lambda () (set! x (+ x 1))))
        (g) (g)
        x))
    (f)      VM: 2        interpreter: 2

So the fault is specific to a lambda introduced by `let`.

**What the trace shows.** At the StoreFree that performs the set!, both environments the frame
could offer are null:

    [sf2] x self=0x0 proc=0x0 curproc=0x101006420 curenv=0x101006360

Only cur->proc->env has a chain, and the original StoreFree consults f.self_env alone, so it
reports "set! of an unbound variable". Giving StoreFree the same fallback LoadFree uses makes
the error go away and produces 0 instead of 1: the write lands on the environment's copy while
the enclosing frame reads the let binding from its own slot. That is a silent wrong answer where
there had been a loud error, so the change was backed out rather than kept.

**Why this matters more than pretty-print.** Any compiled loop that closes over a let-bound
accumulator and mutates it through a let-bound lambda returns the initial value. generic-write's
internal `out` is exactly that shape, and moving `out` to top level made the crash there
disappear -- which is how this was found.

**Not fixed here.** The fix is either to have SetLocal's environment stay authoritative for
let-bound names a closure can capture, or to make the closure capture the slot rather than a
copy. Both are changes to how the VM relates slots to environments, which is the same area as
the internal-define and continuation problems in the sections above.

The pretty-print entry above is now known to be a special case of this, not a separate fault.

## The let-binding closure defect: root cause found, fix not yet right

Three things had to be true at once for the interpreter's answer to be reproduced, and applying
all three did make the failing case return 1 on both paths:

    (define (f) (let ((x 0)) (let ((g (lambda () (set! x (+ x 1))))) (g) x)))   both 1

but it broke `let` semantics elsewhere -- test/base/let_tests2.scm and let_tests4.scm stopped
terminating -- so it was reverted. What each part does, since the next attempt should start here:

**1. bytecode_proc_env_override returned null for a closure.**

    return proc->bytecode->proc == proc ? nullptr : proc->env;

The reasoning was that a self call needs no separate environment. A traced closure showed
`same=1` with a real env (`env=0x10471dfa0`) being discarded, so its captured bindings were
unreachable. This is a genuine defect on its own.

**2. StoreFree consulted only f.self_env.** A closure's captured bindings live in proc_env, and
the frame it runs in has no binding for them, so `(set! x ...)` raised "set! of an unbound
variable". LoadFree already falls back through self_env, proc_env, cur->proc->env; StoreFree did
not. Also a genuine defect on its own.

**3. With 1 and 2 alone the answer was silently 0, not 1.** Tracing the store showed it reaching
an entry and writing a new value (`old=0x101128eb0 new=0x10110bb60`), so the write landed --
on the environment's copy, while the enclosing frame read the let binding from its own slot.

**3 is where the wrong fix went in.** Making LocalRef prefer the environment when the frame owns
one does make the two agree, and it is also what broke let_tests2/4: a frame's environment chain
contains outer bindings with the same name, so a slot read started resolving to an unrelated
binding, and a loop whose counter had the same name as an outer variable never advanced.

The right shape is therefore not "read the environment instead of the slot" but one of:
  * give let-bound names a single home: keep them out of slots entirely once the frame has an
    environment, and compile them as frees -- which is what makes `define` work today
  * or make the closure capture the slot itself, so a write is visible without a lookup

Either keeps one authoritative location per binding, which is what 3 violated.

## The let-binding closure defect is fixed

    (define (f) (let ((x 0)) (let ((g (lambda () (set! x (+ x 1))))) (g) (g) x)))
        before: "bytecode: set! of an unbound variable"
        after:  2                           interpreter 2, Guile 2

A frame stored let bindings in slots only, and a closure made in that frame has its own slots,
so the closure reached the name through the environment instead. The two sides owned different
copies. The fix gives each name one home: a frame that holds any lambda -- pre-scanned before
compiling, because the `let` has to know before it emits -- keeps its let bindings in its
environment alone, bound with a new `BindLocal` opcode. Frames with no lambda keep using slots,
so ordinary loops are unaffected: fib(22) is 0.01s against Guile's 0.04s.

This also retires the note above about LocalRef preferring the environment: that was the wrong
direction and is recorded there as such.

**pretty-print still crashes**, on a separate fault: generic-write's internal `out`, called with
a closure held in a frame, never returns from bytecode_run. That is now the last blocker for
ice-9.

## Internal definitions compile now

A body's leading (define ...) forms are rewritten as a letrec, which already expands to
environment bindings:

    (define (a1 x) (define (inner y) y) (inner x))                     compiled (was interpreted)
    (define (a2 x) (define v 10) (+ v x))                              compiled
    (define (a3 x) (define (p y) (q y)) (define (q y) (+ y 1)) (p x))  compiled

The same rewrite was attempted in an earlier round and reverted: test/cont/cont_test_3.scm
printed its sentinel three times. The cause was the closure defect fixed last round -- the
letrec expands to let + set!, and set! on a captured variable was broken. That test passes now,
which is what makes the rewrite sound rather than merely untested.

A second fix came out of the same trace: TailCallProc set proc_env to null unconditionally
while the non-tail path supplies the callee's captured environment, so a tail call into a
closure lost its bindings.

## pretty-print: one fault left, not yet minimised

With those two in place generic-write compiles. It still crashes. The trace shows the last
internal `out` call returning a valid value and the SIGSEGV happening after that return, not
during it, so the fault is in what the caller does with the result rather than in the call.

Minimising it has not worked: each candidate shape -- an internal procedure calling a procedure
passed as a parameter, a recursive call passing a closure over two let bindings, nested calls
feeding one another's arguments -- computes correctly on both paths. The fault needs
generic-write's full structure, which has seven internal definitions including nested ones
inside `pp`.

## pretty-print: the corruption is in `out`'s bytecode, and it is a body-keyed cache collision

Dumping the instructions showed generic-write's internal `out` compiled to something that
cannot come from its source:

    (define (out str col) (and col (output str) (+ col (string-length str))))
      -> Const 1 / JumpIfTrue / Const 0 / **CallSelf 1** / JumpIfTrue / Const 1 / Const 0 /
         CallBuiltin0 / CallChain2 / **TailCallProc 0**

`CallSelf` appears in a procedure that does not call itself, and the final tail call takes zero
arguments where `+` takes two. A frame running that bytecode reads slots it never bound, which
is the SIGSEGV.

**Where it comes from.** `out` is compiled twice, and both times against a different procedure
and environment:

    [cmp] out proc=0x1049fe440 body=0x10497dc10 n_args=2 env=0x1049fce00
    [cmp] out proc=0x104a12bd0 body=0x10497dc10 n_args=2 env=0x104a11d70

The bytecode cache is keyed on `proc->body` alone (lambda_code_lookup). Two compilations of the
same body therefore collide: the second is served the first's code, and the compiler's notion of
who it is compiling -- which decides CallSelf versus a call to another procedure -- came from
whichever procedure happened to be first.

Why generic-write triggers it and the minimised shapes do not: `out`'s body is shared by more
than one procedure object only when the enclosing internal definitions are rewritten through the
letrec path introduced last round. Each rewrite builds a fresh lambda node, but the *body list*
underneath is the same list object, so the cache key matches across procedures that are not the
same procedure.

The next attempt should either key the cache on (body, proc) or refuse to cache when the same
body has already been compiled for a different procedure.

## pretty-print: `out` is compiled against `wr`'s body

The trace that named the fault: logging every self-call resolution while loading pretty-print
shows

    [self] proc=wr head=wr
    [self] proc=out head=out     <- out does not call out

`out`'s source is (and col (output str) (+ col (string-length str))) -- no `wr`, no recursion --
yet its compiled form contains CallSelf and a zero-argument tail call. Its body list is the
correct (and ...) at the moment compilation starts, and `n_locals` is 2 for str and col, so the
procedure is right and the *body list is right*; what is wrong is inside.

**Cache keying was a real defect and is worth fixing regardless**, though it is not the whole
cause: pscm_try_compile's cache was keyed on proc->body alone, and out's body was compiled twice
with different procedures and environments:

    [body] out proc=0x100c43160 bodylist=0x100bb1ad0
    [body] out proc=0x100c57aa0 bodylist=0x100bb1ad0

Keying on (body, proc) was tried this round: it is correct and removed one collision, but the
crash remained, so the corruption happens inside a single compilation.

**Where to look next.** The `and` branch compiles its operands with `in_tail` set for the last
one, and `out` is itself compiled as part of a letrec rewrite. The suspicion is that compiling
one lambda leaves `slot_base`, `n_locals` or the callee table (*fn->procs*) in a state the next
one inherits -- `n_procs=1` on out means it believes it has one statically known callee, and
that callee is itself. Instrumenting *fn->procs* at add_callee, and slot_base across nested
compile calls, is the next step rather than more minimisation.

## Two real defects fixed; the pretty-print crash has moved, not gone

Instrumenting the load rather than minimising found both.

**The bytecode cache keyed on the body alone** -- out was handed another procedure's code:

    [hit] out proc=0x104c4b770 got cached fn=0x13d021600 (fn->proc=0x104c36fe0)

out's source is (and col (output str) (+ col (string-length str))): no recursion, no `wr`. The
code it ran contained CallSelf. A body list is shared more often than it looks because the
letrec rewrite from the previous round builds a fresh lambda node whose tail is the original
body list. The key now includes the procedure.

**bytecode_proc_env_override discarded a closure's environment** for a self call. A closure's
environment holds what it captured, so this made (set! x ...) on an enclosing let binding unable
to reach its target. It now always returns proc->env.

**Where the crash is now.** With both in place, `out` and `wr` compile to correct bytecode --
verified instruction by instruction -- and no cross-procedure cache hit occurs. generic-write
compiles. Its internal `pp` does not:

    [fail] generic-write ok=1
    [fail] pp ok=0

`pp` fails at code=3 with locals=2, i.e. immediately after its own parameters are reserved, so
the letrec rewrite that compiles internal definitions is producing something the compiler
rejects for this body. `pp` has eight internal definitions that call each other and nest
(`indent` calls `spaces` calls `out`), which is a shape the earlier minimal cases did not have.

**Next step**: find which construct inside the rewritten `pp` fails -- the probe is
`internal_defines_as_letrec`'s output fed to `compile`, logged one branch at a time. That is a
narrow question now, unlike the earlier rounds.

## pp's compile failure: capacity was half of it, and there is a second wall at code=130

`pp` fails to compile, and generic-write's compilation of it leaves the caller holding a callee
slot for code that was discarded. That is the remaining pretty-print crash.

**Capacity was real.** With the shipped limits, `pp` dies at `code=43 frees=16` -- the seventeenth
free name hits MAX_BUILTINS=16 and add_free calls fail(). `pp` has more than twenty internal
definitions, and compiling them through the letrec rewrite makes each one a free name of that
function, so this is not a contrived case.

Raising the limits moves the wall and does not remove it:

    MAX_BUILTINS 16 -> 64, MAX_CODE 256 -> 8192, MAX_CONSTS 128 -> 2048, MAX_CALLEES 8 -> 64
        pp: ok=0 code=130 frees=21

`code=130` is where it stops now, with no counter anywhere near its limit, so the second failure
is a construct rather than a capacity. All the raised numbers were reverted: they buy nothing on
their own and enlarge four per-function arrays.

**Next step is now very narrow.** Compile `pp` with the limits raised and log, for each
`compile()` return of false, which construct was being compiled -- the `code` counter is close
enough to bisect by hand from the letrec's set! sequence. That is a one-function question, and
everything else in ice-9 works.

## Acceptance: what works, and one limit that the tests were hiding

Loaded through use-modules, on a clean tree -- 25 modules:

    syncase list receive match rdelim rdelim-builtins optargs and-let-star common-list q
    format r5rs streams null runq ftw ls records poe mapping hashx channel debug hooks defmacro

Functional checks against Guile 1.8.8, all matching:

    (match '(1 2) ((a b) (list b a)))                       -> (2 1)
    (format #f "~a-~d" "x" 7)                               -> x-7
    (define* (f a #:optional (b 2) #:key (c 3)) (list a b c))  -> (1 2 3) and (1 5 9)
    read-line over a persistent port                        -> l1 then l2

### The limit the tests were hiding

`let-syntax`, `define-syntax`, `syntax-rules` and `syntax-case` are **not callable from source**:

    (use-modules (ice-9 syncase))
    (let-syntax ((s (syntax-rules () ((_ a b) (list b a))))) (s 1 2))
      -> symbol 'let-syntax' not found

They are registered by psyntax through install-global-transformer, into a property table that
only sc-expand consults. pscm's evaluator never calls sc-expand -- grep finds sc-expand in
src/c only in comments -- so a macro form written in a file is never expanded, and the global
lookup fails.

**test/base/syncase_tests.scm passes because it goes through the expander itself:**

    (define (run form) (eval (sc-expand form)))

That is a real path and worth testing, but it is not the path a user takes. The recorded
"let-syntax works in pscm VM, interpreter and Guile" was this indirect one, and it does not
hold for source. Closing it means hooking the evaluator's top-level dispatch to sc-expand, which
is the same kind of change as Guile's module-transformer machinery -- not a library port.

syntax-rules used *through* (ice-9 match), (ice-9 format), (ice-9 optargs) and (ice-9
and-let-star) does work, because those modules expand their own macros at load time.
