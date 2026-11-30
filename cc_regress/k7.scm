;; 关键测试：continuation 逃逸出仍然存活的 C++ 帧，且该帧有局部状态
(define escaped #f)
(define (outer)
  (let ((local-state 'alive))
    (call/cc (lambda (k) (set! escaped k)))
    (display "outer resumed: ") (display local-state) (newline)))
(outer)
(display "now re-enter") (newline)
(escaped #f)
