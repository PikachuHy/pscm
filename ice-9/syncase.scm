;;; Guile's (ice-9 syncase), adapted for pscm.
;;;
;;; Original: ice-9/syncase.scm in Guile 1.8.8, Copyright (C) 1997, 2000, 2001, 2002, 2003,
;;; 2006, 2008 Free Software Foundation, released under the LGPL v2.1 or later.
;;;
;;; What this file does. psyntax.pp -- Dybvig's portable syntax-case expander -- is the whole
;;; implementation of syntax-rules, and it is written in Scheme. It expects its host to
;;; provide a dozen primitive bindings, two evaluation hooks, and a property list; this
;;; adapts pscm to those expectations so the expander runs unmodified.
;;;
;;; What differs from Guile's version, and why:
;;;
;;;   * No module system integration. Guile's version uses nested-ref, module-eval-closure,
;;;     set-module-transformer! and fluids to make macros see the right module. pscm has one
;;;     global environment, so the hooks below evaluate there.
;;;   * No debug/read option juggling around the load; there is nothing to turn off.
;;;   * The eval wrapper is simpler: environments are not first-class values, so the second
;;;     argument is accepted and ignored.
;;;
;;; The primitives themselves -- putprop, getprop, andmap, void, self-evaluating? -- are
;;; defined here rather than in C, because psyntax expects a property list and pscm has no
;;; symbol-property facility; a Scheme association list is enough for one expander.

(define-module (ice-9 syncase))

;;; The expander's exported variables, filled in by psyntax.pp below.

(define sc-expand #f)
(define sc-expand3 #f)
(define sc-chi #f)
(define install-global-transformer #f)
(define syntax-dispatch #f)
(define syntax-error #f)
(define bound-identifier=? #f)
(define datum->syntax-object #f)
(define free-identifier=? #f)
(define generate-temporaries #f)
(define identifier? #f)
(define syntax-object->datum #f)

;;; Hooks needed by the syntax-case macro package.
;;;
;;; psyntax.pp falls back to definitions of these in psyntax.ss, which the pre-expanded file
;;; does not carry, so a host that provides none of them gets unbound-variable errors the
;;; first time it evaluates a transformer.

(define (void) #f)

(define andmap
  (lambda (f first . rest)
    (or (null? first)
        (if (null? rest)
            (let andmap ((first first))
              (let ((x (car first)) (first (cdr first)))
                (if (null? first)
                    (f x)
                    (and (f x) (andmap first)))))
            (let andmap ((first first) (rest rest))
              (let ((x (car first))
                    (xr (map car rest))
                    (first (cdr first))
                    (rest (map cdr rest)))
                (if (null? first)
                    (apply f (cons x xr))
                    (and (apply f (cons x xr)) (andmap first rest)))))))))

(define (self-evaluating? x)
  (or (number? x) (string? x) (char? x) (boolean? x) (vector? x)))

;;; A property list for the expander's core-form table.
;;;
;;; psyntax stores each core syntax form under (putprop symbol '*sc-expander* binding) and
;;; reads them back with getprop. An association list keyed on the pair (symbol . property)
;;; is the whole requirement.

(define *psyntax-properties* '())

(define (putprop symbol key value)
  (set! *psyntax-properties*
        (cons (cons (cons symbol key) value) *psyntax-properties*))
  value)

(define (getprop symbol key)
  (let ((hit (assoc (cons symbol key) *psyntax-properties*)))
    (if hit (cdr hit) #f)))

;;; The evaluation hooks.
;;;
;;; psyntax's own definitions call (eval (list noexpand x) (interaction-environment)), where
;;; noexpand is the string "noexpand". pscm's eval understands that marker (see eval.cc), so
;;; the hooks can simply call eval.

(define (psyntax-eval-hook x)
  (eval x))

;;; Load the expander. It fills in every variable defined above via set!.

(primitive-load "ice-9/psyntax.pp")

;;; Re-export the expander's entry points with the names Guile's syncase module uses.

(define (syncase exp) (sc-expand exp))
