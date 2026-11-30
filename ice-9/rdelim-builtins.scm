;;; The three C primitives (ice-9 rdelim) calls, written in Scheme.
;;;
;;; libguile/rdelim.c provides %read-delimited!, %read-line and write-line, and
;;; ice-9/rdelim.scm is a thin Scheme wrapper over them. pscm has read-char and peek-char but
;;; none of the three, so this supplies them and rdelim.scm loads unchanged.

(define-module (ice-9 rdelim-builtins)
  :export (%read-line %read-delimited! write-line string-index-char port-column port-line object->string))

;; Is CHAR among the characters of DELIMS? Guile's string-index takes a predicate and its
;; modules pass (lambda (c) ...); rdelim needs the plain character form.
(define (string-index-char delims c)
  (let loop ((i 0))
    (cond ((>= i (string-length delims)) #f)
          ((char=? (string-ref delims i) c) i)
          (else (loop (+ i 1))))))

;; (%read-line [port]) -> (line . delimiter).
;;
;; The delimiter is #\newline, or the eof object when the line ran to end of file; at end of
;; file with nothing read, both parts are the eof object.
(define (%read-line . port-arg)
  (let ((port (if (null? port-arg) (current-input-port) (car port-arg))))
    (let loop ((chars (list)))
      (let ((c (peek-char port)))
        (cond
         ((eof-object? c)
          (if (null? chars)
              (cons c c)
              (cons (list->string (reverse chars)) c)))
         ((char=? c #\newline)
          (read-char port)
          (cons (list->string (reverse chars)) c))
         (else (read-char port) (loop (cons c chars))))))))

;; (write-line obj [port]) -- write then a newline.
(define (write-line obj . port-arg)
  (let ((port (if (null? port-arg) (current-output-port) (car port-arg))))
    (write obj port)
    (newline port)))

;; (%read-delimited! delims buf handle-delim [port] [start] [end]) -> (terminator . nchars).
;;
;; Guile returns a pair, not two values (libguile/rdelim.c:90-100): ice-9/rdelim.scm binds it
;; with (let* ((rv (%read-delimited! ...))) (car rv) (cdr rv)).
;;
;; HANDLE-DELIM is 'trim (discard the terminator), 'keep (store it in BUF) or 'concat (leave it
;; unread in the stream); anything else is the 'trim behaviour, which is what read-delimited
;; passes when it wants the delimiter dropped.
(define (%read-delimited! delims buf handle-delim . rest)
  (let* ((port (if (pair? rest) (car rest) (current-input-port)))
         (start (if (and (pair? rest) (pair? (cdr rest))) (cadr rest) 0))
         (end (if (and (pair? rest) (pair? (cdr rest)) (pair? (cddr rest)))
                  (caddr rest)
                  (string-length buf))))
    (let loop ((i start) (count 0))
      (if (>= i end)
          (cons #f count)
          (let ((c (peek-char port)))
            (cond
             ((eof-object? c) (cons c count))
             ((string-index-char delims c)
              (if (eq? handle-delim 'concat)
                  (cons #f count)
                  (begin
                    (read-char port)
                    (cond
                     ((eq? handle-delim 'keep)
                      (if (< i end) (string-set! buf i c))
                      (cons c (+ count 1)))
                     (else (cons c count))))))
             (else (read-char port) (string-set! buf i c) (loop (+ i 1) (+ count 1)))))))))

;; (port-column port) / (port-line port).
;;
;; Guile tracks these in the port. pscm does not, and ice-9/format.scm uses port-column only
;; to decide whether a line has wrapped; answering 0 -- "at the start of a line" -- makes it
;; take the simple path rather than a wrong one.
(define (port-column port) 0)
(define (port-line port) 0)

;; (object->string obj [printer]).
;;
;; Guile has this in libguile; it renders with write by default. Two ice-9 modules want it --
;; format.scm for ~s and pretty-print for its output path -- and both pass a printer.
(define (object->string obj . printer)
  (let ((render (if (null? printer) write (car printer))))
    (with-output-to-string (lambda () (render obj)))))
