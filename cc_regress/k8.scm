;; 多个 continuation 交错
(define k1 #f) (define k2 #f)
(define trace '())
(display (+ 100 (call/cc (lambda (c) (set! k1 c) 0)))) (newline)
(display (+ 200 (call/cc (lambda (c) (set! k2 c) 0)))) (newline)
(if k1 (let ((s k1)) (set! k1 #f) (s 1)))
(if k2 (let ((s k2)) (set! k2 #f) (s 2)))
