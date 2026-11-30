;; RUN: %pscm_cc --test %s | FileCheck %s
;; RUN: env PSCM_NO_BYTECODE=1 %pscm_cc --test %s | FileCheck %s

;; How deep non-tail recursion can go before the evaluator's stack guard reports an
;; overflow. Not a correctness test for pscm alone -- Guile 1.8 fails at 1,500 while this
;; reaches 12,500 -- but a regression test in this repository, where a change that quietly
;; lowered the limit would otherwise go unnoticed.
;;
;; Kept out of regression_tests.scm on purpose: that file redefines `car` near its end to
;; test builtin override, so anything appended after it runs against a redefined car and
;; reads confusingly in FileCheck output.

(define (depth-rec n) (if (= n 0) 0 (+ 1 (depth-rec (- n 1)))))

;; Guile 1.8 cannot do this -- it gives "Stack overflow" at 1,500. The compiled path
;; reaches 12,500 and the interpreter around 5,000, so 3,000 passes in both modes.
;; CHECK: (depth ok)
(display (list 'depth (if (= (depth-rec 3000) 3000) 'ok 'bad)))(newline)

;; And the guard still reports rather than crashing when the limit is passed.
;; CHECK: (depth guarded)
(display (list 'depth (catch #t (lambda () (depth-rec 50000)) (lambda args 'guarded))))(newline)

;; A renderer written so that the compiler accepts it. The variant using
;; (apply string-append (map ...)) is not compiled (round 68) and measures 0.07 against
;; Guile's 0.03; this one is compiled and measures 0.01 against 0.02, so the gap belongs to
;; that one form rather than to the design.
;; CHECK: (render ok)
(define (node? x) (and (pair? x) (eq? (car x) 'node)))
(define (cat2 a b) (string-append a b))
(define (render t)
  (cond ((string? t) t)
        ((node? t) (cat2 (render (car (cdr t))) (render (car (cdr (cdr t))))))
        (else "")))
(display (list 'render (if (string=? (render (list 'node (list 'node "hello " "world ") "!"))
                                       "hello world !")
                           'ok 'bad)))(newline)

;; memv compared symbols by pointer, so a quoted literal was never found:
;; (memv 'a '(a b)) gave #f while (memq 'a '(a b)) gave the list. psyntax uses memv to
;; decide a form's type, so every expansion fell through to "invalid syntax".
;;
;; Strings are deliberately still pointer-compared, matching Guile: (eqv? "x" "x") is #f
;; there and (memv "x" (list "x")) is #f too.
;;
;; Kept here rather than in regression_tests.scm because that file redefines `car` near
;; its end, which changes what the surrounding tests see.
;; CHECK: ((a b) (a b) (1 2) #f)
(display (list (memv 'a '(a b)) (memv 'a (list 'a 'b)) (memv 1 '(1 2)) (memv "x" (list "x"))))(newline)

;; gensym's prefix argument is optional in Guile ("gensym", 0, 1, 0) and defaults to " g".
;; pscm registered it with no optional argument, so (gensym "x") raised
;; wrong-number-of-args -- which is what stopped psyntax from expanding any lambda or let,
;; since its gen-var calls (gensym prefix) for every binding it introduces.
;;
;; The counter is global, so this pins the shape of the name rather than a number.
;; CHECK: (#t #t #t #t)
(let ((plain (gensym))
      (prefixed (gensym "pre")))
  (display (list (symbol? plain)
                 (symbol? prefixed)
                 (string=? (substring (symbol->string prefixed) 0 3) "pre")
                 (string=? (substring (symbol->string plain) 0 2) " g")))(newline))

;; eval's second argument and interaction-environment.
;;
;; Guile's eval is scm_eval (exp, mod_or_state) at libguile/eval.c:5874, and psyntax's
;; top-level-eval-hook calls (eval `(,noexpand ,x) (interaction-environment)). pscm took
;; one argument and had no interaction-environment, which is what stopped psyntax installing
;; the transformers it produces.
;; CHECK: (3 3 #t)
(let ((one (eval '(+ 1 2)))
      (two (eval '(+ 1 2) (interaction-environment))))
  (display (list one two (if (interaction-environment) #t #f)))(newline))

;; A user procedure as an if test was compiled as a tail call, so the frame was replaced
;; and the JumpIfFalse after it never ran: (v 0) returned the test's #f instead of 2.
;; The test is not in tail position -- its value is consumed by the jump.
;; CHECK: (2 2 1 5)
(define (dt-false? x) #f)
(define (dt-true? x) #t)
(define (dt-v e) (if (dt-false? e) 1 2))
(define (dt-y e) (if (dt-true? e) 1 2))
(define (dt-echo e) (if (dt-false? e) 1 e))
(display (list (dt-v 0) (dt-v 0) (dt-y 0) (dt-echo 5)))(newline)

;; eval understands psyntax's "noexpand" marker.
;;
;; psyntax's evaluation hooks call (eval (list "noexpand" x) env) to say the expression is
;; already fully expanded. Guile's syncase wraps eval to strip the marker; without that the
;; hook hands the evaluator a list beginning with a string, which is rejected:
;;   invalid expression: self-evaluating string in non-tail position
;; psyntax defines those hooks itself, so the marker has to be understood inside eval.
;; CHECK: (3 #t)
(display (list (eval (list "noexpand" '(+ 1 2)) #t)
               (procedure? (eval (list "noexpand" '(lambda (y) y)) #t))))(newline)
;; An ordinary list beginning with a string is still an error, not silently accepted.
;; CHECK: caught
(display (catch #t (lambda () (eval '("notmexpand" 1))) (lambda a 'caught)))(newline)

;; procedure->memoizing-macro: Guile's other macro calling convention.
;; The transformer receives the call with its head still a symbol, which is what makes
;; (apply f (cdr exp)) work in Guile's defmacro.
;;
;; libguile/macros.c:103 and eval.c:691 -- a type-2 macro's transformer is applied to the
;; whole expression and an environment, and its return value replaces the call. define-macro's
;; transformer instead receives the call's arguments bound to its parameters one by one.
;; psyntax installs its expanders through this form, so hosting Guile's macro system needs it.
;; CHECK: expanded:(dt-m 1 2) -> 42
(define (dt-mm e env) (display "expanded:") (write e) (display " -> ") 42)
(define dt-m (procedure->memoizing-macro dt-mm))
(display (dt-m 1 2))(newline)
;; define-macro still binds arguments, unaffected by the new kind.
;; CHECK: (7 8 9)
(define-macro (dt-three a b c) (list 'list a b c))
(display (dt-three 7 8 9))(newline)
