;; RUN: %pscm_cc --test %s | FileCheck %s
;;
;; Macros must be pure syntax transformers.
;;
;; Two defects lived here and both are easy to reintroduce:
;;
;;  1. (define-macro (m e) ...) -- one fixed parameter -- was misread as a
;;     rest parameter, so the transformer received the argument wrapped in a
;;     list. `,e` then spliced in that wrapper and the expansion grew an extra
;;     set of parentheses: (begin ((set! n 1))), which the evaluator could not
;;     use as an expression.
;;
;;  2. Evaluating a call wrote the evaluated arguments back into the AST node
;;     (`l->next = func_argl`). A macro that duplicates its argument hands the
;;     same node to the evaluator twice, so the second evaluation saw the first
;;     one's *result* instead of the expression.
;;
;; Guile 1.8.8 gets both of these right; the expectations below match it.

;; A single fixed parameter must not be treated as a rest parameter.
;; CHECK: 3
(define-macro (add-one e) `(+ ,e 1))
(add-one 2)

;; Rest parameters must keep working after that fix.
;; CHECK: (1 2 3)
(define-macro (collect . xs) `(list ,@xs))
(collect 1 2 3)

;; Mixed fixed and rest parameters.
;; CHECK: (1 (2 3))
(define-macro (split a . rest) `(list ,a (list ,@rest)))
(split 1 2 3)

;; A duplicated argument containing a mutation must be evaluated twice.
;; CHECK: 2
(define counter 0)
(define-macro (twice e) `(begin ,e ,e))
(twice (set! counter (+ counter 1)))
counter

;; A duplicated argument containing a definition likewise.
;; CHECK: 1
(define-macro (twice2 e) `(begin ,e ,e))
(twice2 (define defined-by-macro 1))
defined-by-macro

;; Duplicated argument that is a plain call result.
;; CHECK: 22
(define (add1 x) (+ x 1))
(define-macro (twice3 e) `(+ ,e ,e))
(twice3 (add1 10))
