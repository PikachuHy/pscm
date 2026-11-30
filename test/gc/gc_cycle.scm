;; RUN: %pscm_cc --test %s | FileCheck %s

;; (gc) returns the unspecified value, so it prints nothing.
;; CHECK-NOT: ()
;; CHECK: 1
(define l (list 1 2 3))
(set-cdr! (cddr l) l)
(gc)
(car l)
