;;; Guile's hashx functions: hash tables with caller-supplied hash and equality procedures.
;;;
;;; libguile/hashtab.c provides hashx-get-handle and hashx-set! on top of the hash table
;;; representation. pscm's tables are opaque to Scheme, so these are built on hash-ref and
;;; hash-set! keyed by the caller's own hash procedure; the assoc procedure then resolves
;;; collisions within a bucket, which is what it is for.
;;;
;;; A handle is a pair whose car is the key and whose cdr is the value, matching Guile -- code
;;; that receives one does (car cached) and (cdr cached).

(define-module (ice-9 hashx)
  :export (hashx-get-handle hashx-set!))

(define (hashx-bucket-tag hash-fn key)
  ;; The caller's hash decides the bucket. Taking it modulo a fixed size keeps the table from
  ;; growing, which is what Guile's fixed-size tables do too.
  (modulo (abs (hash-fn key 256)) 256))

(define (hashx-table-for table hash-fn assoc-fn)
  ;; One internal table per user table, holding a bucket list per hash value.
  (or (hash-ref *hashx-tables* table)
      (let ((t (make-hash-table 31)))
        (hash-set! *hashx-tables* table t)
        t)))

(define *hashx-tables* (make-hash-table 31))

(define (hashx-get-handle hash-fn assoc-fn table key)
  (let* ((t (hashx-table-for table hash-fn assoc-fn))
         (bucket (hash-ref t (hashx-bucket-tag hash-fn key))))
    (let loop ((l (if (list? bucket) bucket '())))
      (cond ((null? l) #f)
            ((assoc-fn key (caar l)) (car l))
            (else (loop (cdr l)))))))

(define (hashx-set! hash-fn assoc-fn table key value)
  (let* ((t (hashx-table-for table hash-fn assoc-fn))
         (tag (hashx-bucket-tag hash-fn key))
         (bucket (hash-ref t tag)))
    (let loop ((l (if (list? bucket) bucket '())) (rev '()))
      (cond ((null? l)
             (hash-set! t tag (cons (cons key value) bucket))
             value)
            ((assoc-fn key (caar l))
             (set-cdr! (car l) value)
             value)
            (else (loop (cdr l) (cons (car l) rev)))))))
