;; RUN: %pscm_cc --test %s | FileCheck %s
;;
;; Builtins that Guile 1.8.8 provides and pscm was missing.
;; Every expectation below was produced by running the same expression under
;; the locally installed Guile 1.8.8, so these encode Guile's behaviour rather
;; than pscm's.

;; --- numeric rounding -------------------------------------------------------
;; Inexact in, inexact out.
;; CHECK: 2.0
(floor 2.7)
;; CHECK: -3.0
(floor -2.7)
;; CHECK: 3.0
(ceiling 2.1)
;; CHECK: -2.0
(truncate -2.7)
;; Round half to even, not half away from zero.
;; CHECK: 2.0
(round 2.5)
;; CHECK: 4.0
(round 3.5)
;; CHECK: -2.0
(round -2.5)

;; --- exactness --------------------------------------------------------------
;; CHECK: 0.25
(exact->inexact (/ 1 4))
;; CHECK: 1/4
(inexact->exact 0.25)

;; --- vectors ----------------------------------------------------------------
;; CHECK: #(7 7 7)
(let ((v (make-vector 3 0))) (vector-fill! v 7) v)
;; CHECK: #(1 2 3)
(vector-copy (vector 1 2 3))

;; --- lists ------------------------------------------------------------------
;; CHECK: (3 2 1)
(reverse! (list 1 2 3))
;; CHECK: (1 2 3 4)
(append! (list 1 2) (list 3 4))
;; CHECK: (1 2 3)
(list-copy '(1 2 3))
;; CHECK: (1 3)
(delete 2 '(1 2 3 2))
;; CHECK: (1 3)
(delete! 2 (list 1 2 3 2))
;; last-pair returns the final cell, not its cdr.
;; CHECK: (3)
(last-pair '(1 2 3))
;; CHECK: (1 2)
(list-head '(1 2 3 4) 2)

;; --- strings ----------------------------------------------------------------
;; CHECK: "hello"
(string-copy "hello")
;; CHECK: 2
(string-index "hello" #\l)
;; CHECK: #f
(string-index "hello" #\z)
;; CHECK: "a-b-c"
(string-join '("a" "b" "c") "-")
;; Delimiter defaults to a single space.
;; CHECK: "a b"
(string-join '("a" "b"))

;; --- sort -------------------------------------------------------------------
;; CHECK: (1 2 3)
(sort '(3 1 2) <)
;; CHECK: ("a" "b")
(sort '("b" "a") string<?)

;; --- alist ------------------------------------------------------------------
;; CHECK: 1
(assq-ref '((a . 1) (b . 2)) 'a)
;; CHECK: x
(assv-ref '((1 . x)) 1)

;; --- string search and trimming ---------------------------------------------
;; CHECK: 6
(string-contains "hello world" "world")
;; CHECK: #f
(string-contains "abc" "z")
;; CHECK: #t
(string-prefix? "he" "hello")
;; CHECK: #t
(string-suffix? "lo" "hello")
;; string-trim strips the left side only; -both strips both.
;; CHECK: "hi  "
(string-trim "  hi  ")
;; CHECK: "  hi"
(string-trim-right "  hi  ")
;; CHECK: "hi"
(string-trim-both "  hi  ")

;; --- hash tables ------------------------------------------------------------
;; CHECK: #f
(let ((h (make-hash-table))) (hash-set! h 'a 1) (hash-clear! h) (hash-ref h 'a))
;; CHECK: (x 10)
(let ((h (make-hash-table))) (hash-set! h 'x 10) (hash-for-each (lambda (k v) (write (list k v))) h) (newline))
