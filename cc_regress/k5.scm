;; 深层递归中捕获，浅层调用（需要 stack 快照跨深度）
(define k #f)
(define (deep n) (if (= n 0) (call/cc (lambda (c) (set! k c) 0)) (+ 1 (deep (- n 1)))))
(display (deep 100)) (newline)
(display (k 999)) (newline)
