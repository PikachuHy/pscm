;; RUN: %pscm_cc --test %s | FileCheck %s
;; RUN: env PSCM_NO_BYTECODE=1 %pscm_cc --test %s | FileCheck %s
;;
;; Every special form must still behave as itself now that the dispatch is a switch on a tag
;; stamped onto the symbol at init time (eval.cc, PSCM_SPECIAL_FORM_TAGS).
;;
;; The risk this covers: a tag assigned to the wrong form, or two forms sharing one, makes the
;; switch run the wrong branch -- and the symptom would be a wrong answer, not a crash. The
;; spot cases below each depend on a different tag.

;; if / begin / and / or
;; CHECK: (yes 3 3 5)
(display (list (if #t 'yes 'no) (begin 1 2 3) (and 1 2 3) (or #f 5)))(newline)

;; let / let* / letrec / do
;; CHECK: (1 2 2 3)
(display (list (let ((x 1)) x)
               (let* ((a 1) (b (+ a 1))) b)
               (letrec ((f (lambda (n) (if (= n 0) 0 (+ 1 (f (- n 1))))))) (f 2))
               (do ((i 0 (+ i 1))) ((= i 3) i))))(newline)

;; cond / case
;; CHECK: (b two)
(display (list (cond ((= 1 2) 'a) (else 'b))
               (case 2 ((1) 'one) ((2) 'two))))(newline)

;; lambda / set! / quote / quasiquote
;; CHECK: (9 9 (1 2) (1 2))
(define sft-x 0)
(display (let ((f (lambda () (set! sft-x 9) sft-x)))
           (list (begin (f) sft-x) sft-x '(1 2) `(1 ,(+ 1 1)))))(newline)

;; apply / map / for-each / call-with-values
;; CHECK: (6 (2 4) (2 3))
(define sft-seen '())
(for-each (lambda (x) (set! sft-seen (cons x sft-seen))) '(2 3))
(display (list (apply + '(1 2 3))
               (map (lambda (x) (* 2 x)) '(1 2))
               (call-with-values (lambda () (values 2 3)) list)))(newline)

;; delay
;; CHECK: 10
(define sft-p (delay (* 2 5)))
(display (force sft-p))(newline)
