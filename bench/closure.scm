(define (make) (let ((n 0)) (lambda () (set! n (+ n 1)) n)))
(define c (make))
(define (go i) (if (= i 0) (c) (begin (c) (go (- i 1)))))
(display (go 100000))(newline)
