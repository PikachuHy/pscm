;; 在深层递归里捕获后，用更大的栈深度调用
(define k #f)
(define (f n) (if (= n 0) (call/cc (lambda (c) (set! k c) 0)) (+ 1 (f (- n 1)))))
(display (f 50)) (newline)
;; 现在调用 k，但当前栈比捕获时深
(define (deep d) (if (= d 0) (k 1000) (deep (- d 1))))
(display (deep 200)) (newline)
