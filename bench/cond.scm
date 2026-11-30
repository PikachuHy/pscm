(define (classify n)
  (cond ((= n 0) 'zero) ((= n 1) 'one) ((= n 2) 'two) (else 'many)))
(define (loop n acc) (if (= n 0) acc (loop (- n 1) (if (eq? (classify (modulo n 4)) 'many) (+ acc 1) acc))))
(display (loop 200000 0))(newline)
