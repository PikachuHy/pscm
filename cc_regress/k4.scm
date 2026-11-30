;; 1) 跨 dynamic-wind 边界的重入（longjmp 最难的场景）
(define k #f)
(define log '())
(display (call/cc (lambda (c) (set! k c) 'first))) (newline)
(dynamic-wind
  (lambda () (set! log (cons 'in log)) (display "before ") )
  (lambda () (display "body ") )
  (lambda () (set! log (cons 'out log)) (display "after ") ))
(newline)
(if (< (length log) 6) (k 'again))
(display log) (newline)
