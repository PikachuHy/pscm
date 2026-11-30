;; 逃逸型：guile 必然支持
(display (+ 1 (call/cc (lambda (k) (k 41))))) (newline)
