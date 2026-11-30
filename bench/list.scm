;; Builtin-heavy list work: map/filter/reverse, minimal evaluator dispatch.
(define (range a b acc) (if (< a b) (range (+ a 1) b (cons a acc)) (reverse acc)))
(define l (range 0 100000 '()))
(display (length (map (lambda (x) (+ x 1)) (filter even? l))))(newline)
