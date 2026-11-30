;; RUN: %pscm_cc --test %s | FileCheck %s
;; RUN: env PSCM_NO_BYTECODE=1 %pscm_cc --test %s | FileCheck %s
;;
;; A closure that mutates a variable bound by an enclosing `let`.
;;
;; Both paths are pinned. The compiled one used to raise "set! of an unbound variable" here,
;; because a frame kept let bindings in slots only while a closure reached them through the
;; environment, so the two sides owned different copies. A frame that holds a lambda now keeps
;; those bindings in its environment alone, giving each name one home.

(set! %load-path (list (getenv "PSCM_SOURCE_ROOT")))

;; The reference semantics, from the interpreter: the closure's set! must reach the let binding.
;; CHECK: 1
(display (let ((x 0))
           (let ((g (lambda () (set! x (+ x 1)))))
             (g)
             x)))(newline)

;; The shape that already works compiled, pinned so a fix cannot regress it.
;; CHECK: 2
(define (ct-with-define)
  (let ((x 0))
    (define g (lambda () (set! x (+ x 1))))
    (g) (g)
    x))
(display (ct-with-define))(newline)

;; An escaping closure: the counter must keep its binding after the defining frame returns.
;; CHECK: (1 2 3)
(define (ct-make-counter)
  (let ((n 0))
    (lambda () (set! n (+ n 1)) n)))
(define ct-counter (ct-make-counter))
(display (list (ct-counter) (ct-counter) (ct-counter)))(newline)
