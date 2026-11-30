(define (loop n acc) (if (= n 0) acc (loop (- n 1) (+ acc 1))))
(display (loop 1000000 0))(newline)
