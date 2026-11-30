(define k #f)
(define (f n) (if (= n 0) (call/cc (lambda (c) (set! k c) 0)) (+ 1 (f (- n 1)))))
(display (f 5)) (newline)
(display (k 100)) (newline)
