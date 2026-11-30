;; RUN: %pscm_cc --test %s | FileCheck %s
;; RUN: env PSCM_NO_BYTECODE=1 %pscm_cc --test %s | FileCheck %s
;;
;; (use-modules (ice-9 syncase)) must give pscm Guile's syntax-rules.
;;
;; ice-9/syncase.scm in this repository provides the primitives psyntax expects and loads
;; ice-9/psyntax.pp, which is Guile's own portable syntax-case expander, unmodified. The
;; expander is 2,212 lines of Scheme that Guile implements entirely below the C layer, so
;; this file tests the claim that a correct host does not have to reimplement it.
;;
;; %load-path points at the repository root so the module resolves the same way it would
;; from an installed Guile.

(set! %load-path (list (getenv "PSCM_SOURCE_ROOT")))
(use-modules (ice-9 syncase))

;; The expander installed itself: sc-expand is a procedure and the core forms are registered.
;; CHECK: expander: #t
(display "expander: ")(write (procedure? sc-expand))(newline)

;; A trivial form expands unchanged.
;; CHECK: trivial: (+ 1 2)
(display "trivial: ")(write (sc-expand '(+ 1 2)))(newline)

;; let-syntax installs a transformer and applies it. This end-to-end path needs three things
;; that each cost a defect to find: procedure->memoizing-macro, eval understanding the
;; "noexpand" marker, and the if-test tail-call fix in the compiler.
;;
;; Note that (run FORM) goes through the expander explicitly. A let-syntax written directly in a
;; file, or handed to plain eval, is NOT expanded -- pscm's evaluator never calls sc-expand, so
;; the form is never seen as a macro and the name lookup fails. The negative case is pinned below
;; so the limitation stays visible instead of being implied by how this file is written.
;; CHECK: direct: UNBOUND
(define (direct-works?)
  (catch #t
    (lambda () (eval '(let-syntax ((s (syntax-rules () ((_ a b) (list b a))))) (s 1 2))) #t)
    (lambda args #f)))
(display "direct: ")(write (if (direct-works?) 'EXPANDED 'UNBOUND))(newline)
;; CHECK: swap: (2 1)
(define (run form) (eval (sc-expand form)))
(display "swap: ")(write (run '(let-syntax ((s (syntax-rules () ((_ a b) (list b a)))))
                                 (s 1 2))))(newline)

;; Hygiene: the macro's own binding of `t` must not capture the caller's.
;; CHECK: hygienic: 99
(display "hygienic: ")(write (run '(let-syntax ((o (syntax-rules ()
                                                   ((_ a b) (let ((t a)) (if t t b))))))
                                    (let ((t 99)) (o #f t)))))(newline)
