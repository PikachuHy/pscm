# Third-party code

pscm itself is MIT-licensed (see `LICENSE`). The following files are not original to this
project and carry their own terms.

## `ice-9/psyntax.pp`

Dybvig's portable `syntax-case` expander, taken unmodified from Guile 1.8.8's
`ice-9/psyntax.pp`. Upstream is `ice-9/psyntax.ss`, whose header reads in part:

> Portable implementation of syntax-case
> Extracted from Chez Scheme Version 5.9f
> Authors: R. Kent Dybvig, Oscar Waddell, Bob Hieb, Carl Bruggeman
>
> Copyright (c) 1992-1997 Cadence Research Systems
> Permission to copy this software, in whole or in part, to use this software for any lawful
> purpose, and to redistribute this software is granted subject to the restriction that all
> copies made of this software must include this copyright notice in full.

Guile's modifications to it (1997-2001, Mikael Djurfeldt; further changes 2001-2008 by the
Guile authors) are under the LGPL v2.1 or later, as is `ice-9/syncase.scm`, from which
`ice-9/syncase.scm` here is adapted.

The pre-expanded `.pp` file contains no comments, so the notice above is reproduced in
`ice-9/README.md` and here rather than in the file itself -- which satisfies the "must include
this copyright notice in full" condition in the copies this repository distributes.

See `ice-9/README.md` for what was adapted and why.
