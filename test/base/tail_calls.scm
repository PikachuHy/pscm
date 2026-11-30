;; RUN: %pscm_cc --test %s | FileCheck %s
;;
;; Proper tail calls.
;;
;; R5RS requires a tail call to run in constant space. Before this was fixed,
;; pscm grew the C stack on every call -- apply_procedure -> eval_with_list ->
;; eval_with_env -- and died with a segfault somewhere between 5000 and 10000
;; iterations. Guile 1.8.8 runs all of these to completion.
;;
;; The iteration counts here are far past the old failure point; a regression
;; shows up as a crash rather than a wrong value.

;; Plain tail recursion.
;; CHECK: done
(define (loop1 n) (if (= n 0) 'done (loop1 (- n 1))))
(loop1 200000)

;; Accumulating tail recursion must still compute the right answer.
;; CHECK: 125000250000
(define (sum-to n acc) (if (= n 0) acc (sum-to (- n 1) (+ acc n))))
(sum-to 500000 0)

;; A tail call in the last position of `begin` is still a tail call.
;; CHECK: done
(define (loop2 n) (if (= n 0) 'done (begin (loop2 (- n 1)))))
(loop2 200000)

;; A tail call in the else branch of `cond` used as the final form of begin.
;; CHECK: done
(define (loop3 n)
  (cond ((= n 0) 'done)
        (else (begin 1 (loop3 (- n 1))))))
(loop3 200000)

;; Mutual recursion through tail calls.
;; CHECK: even
(define (is-even n) (if (= n 0) 'even (is-odd (- n 1))))
(define (is-odd n) (if (= n 0) 'odd (is-even (- n 1))))
(is-even 200000)

;; Non-tail recursion still works, just bounded by the stack: this depth is
;; well inside what the evaluator has always handled.
;; CHECK: 5000
(define (count-down n) (if (= n 0) 0 (+ 1 (count-down (- n 1)))))
(count-down 5000)
