;; String building: the case Guile's mutating string-append is optimised for.
(define (build n acc)
  (if (= n 0) (string-length acc) (build (- n 1) (string-append acc "x"))))
(display (build 20000 ""))(newline)
