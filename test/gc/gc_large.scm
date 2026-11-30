;; RUN: %pscm_cc --test %s | FileCheck %s

;; (gc) returns the unspecified value, so it prints nothing.
;; CHECK-NOT: ()
;; CHECK: 0
(define v (make-vector 1000 0))
(gc)
(vector-ref v 999)
