;; 在 for-each 回调里捕获 continuation，之后重入
(define saved #f)
(define acc '())
(define (visit x)
  (call/cc (lambda (k) (set! saved k)))
  (set! acc (cons x acc)))
(for-each visit '(1 2 3))
(display (reverse acc)) (newline)
