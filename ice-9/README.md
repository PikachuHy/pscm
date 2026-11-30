# ice-9

Guile's Scheme libraries, adapted for pscm.

## Files

| file | origin | licence |
|---|---|---|
| `psyntax.pp` | `ice-9/psyntax.pp` from Guile 1.8.8, copied **unmodified** | see below |
| `syncase.scm` | adapted from `ice-9/syncase.scm` in Guile 1.8.8 | LGPL v2.1 or later |

## `psyntax.pp`

This is Dybvig's portable `syntax-case` expander, the whole implementation of `syntax-rules`.
It is pre-expanded, so the file carries no comments and no copyright header of its own; the
provenance and terms are those of `ice-9/psyntax.ss` in Guile 1.8.8:

> Portable implementation of syntax-case
> Extracted from Chez Scheme Version 5.9f
> Authors: R. Kent Dybvig, Oscar Waddell, Bob Hieb, Carl Bruggeman
>
> Copyright (c) 1992-1997 Cadence Research Systems
> Permission to copy this software, in whole or in part, to use this software for any lawful
> purpose, and to redistribute this software is granted subject to the restriction that all
> copies made of this software must include this copyright notice in full. This software is
> provided AS IS, with NO WARRANTY, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO
> IMPLIED WARRANTIES OF MERCHANTABILITY OR FITNESS FOR ANY PARTICULAR PURPOSE. IN NO EVENT
> SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR CONSEQUENTIAL OR INCIDENTAL DAMAGES OF
> ANY NATURE WHATSOEVER.

Guile's own modifications to it (1997-2001, Mikael Djurfeldt) are under the same terms as the
rest of Guile, LGPL v2.1 or later.

## Why it is not rewritten

`syntax-rules` is not part of libguile. It is 2,212 lines of Scheme that Guile loads at run
time, and it runs on pscm unchanged once the host provides the dozen primitives and two
evaluation hooks it expects -- which is what `syncase.scm` here does. See
`docs/superpowers/specs/2026-11-26-rewrite-facts.md`, sections 3 and 34-35.

## Using it

```scheme
(set! %load-path (list "/path/to/pscm"))
(use-modules (ice-9 syncase))
```

`%load-path` defaults to the empty list, as in Guile 1.8.

Verified by `test/base/syncase_tests.scm`, on both the compiled and interpreted paths.
