# Benchmarks

Each file is a self-contained Scheme program that prints one line. They are timed against Guile
1.8.8 because that is the implementation pscm is meant to match.

## Running

```
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j8
./bench/run.sh                # all, both paths, 5 runs each
./bench/run.sh fib loop       # named ones only
RUNS=9 ./bench/run.sh         # more runs per measurement
```

`-DCMAKE_BUILD_TYPE=Release` matters: an unconfigured build is `-O0`, where the interpreter
overflows its stack at 2,000 levels instead of 3,000 and `test/base/depth_tests.scm` fails. It
looks like a code regression and is not.

## Two paths

pscm has two interpreters and both are timed:

| path | how | state |
|---|---|---|
| `VM` | default — bodies compiled to bytecode | slower on every benchmark |
| `INTERP` | `PSCM_NO_BYTECODE=1` — the AST interpreter | what rounds 8–10 optimised |

The VM being the slower of the two is a real, unexplained gap: a VM exists to beat interpretation.

## What each one exercises

| file | workload | measures |
|---|---|---|
| `fib.scm` | `(fib 25)`, 242,785 calls | call overhead, non-tail recursion |
| `loop.scm` | 1M tail calls accumulating | tail-call path, small-integer arithmetic |
| `cond.scm` | 200k iterations of a 4-clause `cond` | special-form dispatch |
| `closure.scm` | 100k calls through a closure mutating a `let` binding | closure capture and environment updates |
| `string.scm` | 20k `string-append` | string building |
| `vector.scm` | fill and sum a 100k vector | vector access, non-tail recursion |
| `list.scm` | `map`/`filter`/`reverse` over 100k elements | builtin-heavy list work |

`cond.scm` and `loop.scm` together separate dispatch cost from call cost: the round-9 switch
changed dispatch and showed up on `cond`, while the round-8 call-path change showed up on `loop`.

## How the numbers are produced

Everything goes through `tools/bench.sh`, which:

* runs both implementations and **refuses to report a time if they print different answers**,
* reports the **median** of N runs, because timings on this host are bimodal — the same binary
  that takes 0.15s nine times will occasionally take 0.04s,
* warns when the working tree is dirty, so a number is not attributed to the wrong source.

## Current results

Median of 9, on the machine this was developed on. Absolute times are not portable; the ratio to
Guile is the number to compare.

| benchmark | VM | AST interpreter | Guile | INTERP ratio |
|---|---|---|---|---|
| `loop` 1M tail calls | 0.54 | 0.29 | 0.09 | **0.31x** |
| `fib 25` | 0.12 | 0.05 | 0.02 | 0.40x |
| `cond` 200k dispatch | 0.27 | 0.10 | 0.04 | 0.40x |
| `closure` 100k | 0.11 | 0.03 | 0.01 | 0.33x |
| `vector` 100k | 0.14 | 0.09 | 0.02 | 0.22x |
| `list` 100k | 0.08 | 0.09 | 0.02 | 0.22x |
| `string` 20k appends | **0.02** | **0.01** | **0.35** | **35x faster** |

**pscm is slower than Guile on six of the seven, by 2.5x to 4.5x on the AST path — and much
further on the bytecode VM, which is 5.9x slower on `loop`.**

The exception is string building, where pscm is 17x to 35x faster: Guile 1.8's `string-append`
degrades badly when appending repeatedly, and pscm's does not. That is one workload, not a general
result.

**The bytecode VM is slower than the AST interpreter on every single benchmark** — 1.9x on `loop`,
2.4x on `fib`, 2.7x on `closure`. A VM exists to beat interpretation; this one does not. That gap
is unexplained and is not something the rounds recorded here addressed.

Before the round-8 and round-9 changes the AST interpreter was at 0.38 on `loop` and 0.14 on
`cond`; it is now 0.29 and 0.10.

## The remaining gap

The interpreter is 2.5–4x off Guile. The measured cause is the value representation, not the
evaluator: `struct SCM` is a 24-byte heap object allocated for every value produced, while Guile's
`SCM` is one machine word that encodes small integers directly. A standalone prototype of the two
representations measured 15x in isolation.

Changing it means touching `struct SCM` and roughly 1,100 access sites, so it is a separate piece
of work rather than a tuning change. The profile behind this claim, including what was tried and
reverted, is in `docs/superpowers/specs/2026-11-26-interpreter-profile.md`.
