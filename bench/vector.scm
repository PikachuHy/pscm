;; Vector fill and sum: no closures, no recursion on the hot path.
(define v (make-vector 100000 0))
(define (fill i) (if (< i 100000) (begin (vector-set! v i i) (fill (+ i 1))) 0))
(fill 0)
(define (sum i acc) (if (< i 100000) (sum (+ i 1) (+ acc (vector-ref v i))) acc))
(display (sum 0 0))(newline)
