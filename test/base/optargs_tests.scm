;; RUN: %pscm_cc --test %s | FileCheck %s
;; RUN: env PSCM_NO_BYTECODE=1 %pscm_cc --test %s | FileCheck %s
;;
;; (use-modules (ice-9 optargs)) must give pscm Guile's lambda* / define*.
;;
;; optargs is built on defmacro, and defmacro on procedure->memoizing-macro, so this is the
;; first ice-9 module whose loading exercises the whole macro chain rather than just the
;; expander. Three primitives had to be added for it: set-procedure-property!, which records
;; a define*'d procedure's original parameter list, and symbol->keyword / keyword?, which
;; parse-arglist uses to find #:optional and #:key.

(set! %load-path (list (getenv "PSCM_SOURCE_ROOT")))
(use-modules (ice-9 optargs))

;; Optional and keyword arguments, the form Guile 1.8 accepts. The implicit form
;; (define* (f a (b 2)) ...) is Guile 2.x syntax and is rejected by 1.8 as well.
;; CHECK: (1 2 3)
(define* (dt-f a #:optional (b 2) #:key (c 3)) (list a b c))
(display (dt-f 1))(newline)
;; CHECK: (1 5 9)
(display (dt-f 1 5 #:c 9))(newline)

;; A rest argument alongside optionals.
;; CHECK: (1 2 (3 4))
(define* (dt-g a #:optional (b 2) #:rest r) (list a b r))
(display (dt-g 1 2 3 4))(newline)

;; lambda* is the same machinery without the define.
;; CHECK: (7 8)
(display ((lambda* (x #:optional (y 8)) (list x y)) 7))(newline)

;; keyword? and symbol->keyword, which parse-arglist relies on.
;; CHECK: (#t #f #t)
(display (list (keyword? #:key) (keyword? 'key)
               (eq? (symbol->keyword 'key) #:key)))(newline)
