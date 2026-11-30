;; RUN: %pscm_cc --test %s | FileCheck %s
;; RUN: env PSCM_NO_BYTECODE=1 %pscm_cc --test %s | FileCheck %s
;;
;; (ice-9 hooks): Guile's hook objects, which boot-9 defines and pscm had none of.
;;
;; Kept in its own file rather than appended to ice9_tests.scm: pscm re-runs a module's file
;; when it is resolved again, and loading this one after a dozen other modules exercised a
;; second-load path that a fresh process does not reach. Both are worth testing, separately.

(set! %load-path (list (getenv "PSCM_SOURCE_ROOT")))
(use-modules (ice-9 hooks))

;; CHECK: #t
(display (hook? (make-hook 'dt)))(newline)

;; Handlers run oldest first, and each receives the run-hook arguments.
(define dt-hook (make-hook 'dt))
(define dt-seen '())
(add-hook! dt-hook (lambda (x) (set! dt-seen (cons x dt-seen))))
(add-hook! dt-hook (lambda (x) (set! dt-seen (cons (* x 10) dt-seen))))
(run-hook dt-hook 7)
;; CHECK: (70 7)
(display dt-seen)(newline)

;; remove-hook! takes one back out.
(define dt-odd (lambda (x) (set! dt-seen (cons 'odd dt-seen))))
(add-hook! dt-hook dt-odd)
(remove-hook! dt-hook dt-odd)
(set! dt-seen '())
(run-hook dt-hook 1)
;; CHECK: (10 1)
(display dt-seen)(newline)

;; The standard hooks exist, which is what debug.scm and emacs.scm add handlers to.
;; CHECK: (#t #t #t)
(display (list (hook? abort-hook) (hook? before-error-hook) (hook? after-backtrace-hook)))(newline)
