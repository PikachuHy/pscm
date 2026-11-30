;; 重入 continuation 之后，闭包捕获的局部变量必须仍然有效。
;; (gc) 的返回值不参与比较，避免把诊断输出误当成语义差异。
(define k #f)
(define (f)
  (let ((v (list 1 2 3)))
    (call/cc (lambda (c) (set! k c)))
    (display v) (newline)))
(f)
(gc)
(display "after gc") (newline)
(k #f)
