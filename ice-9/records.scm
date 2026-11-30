;;; Record types: make-record-type and the four accessor makers.
;;;
;;; libguile/struct.c provides these, and ice-9/channel, mapping and gap-buffer build on them.
;;; Guile's real struct system supports inheritance, GC-managed fields and stand-alone
;;; accessors; what those three modules need is a tagged vector, so that is what this is.
;;;
;;; A record is a vector: slot 0 holds the type descriptor, slots 1..n the fields. The type
;;; descriptor is itself a vector holding the tag and the field names, so record-predicate can
;;; compare slot 0 against it with eq? and the accessors can look their index up by name.
;;;
;;; Layout of a type descriptor:
;;;   #(record-type TAG FIELD-NAME ...)
;;; Layout of an instance:
;;;   #(TYPE-DESCRIPTOR FIELD-VALUE ...)
;;;
;;; Guile's instances do not carry the descriptor in slot 0 -- the type is in a hidden header
;;; word. Carrying it here means eq? works for the predicate without a registry, and nothing
;;; in these three modules inspects the raw representation.

(define-module (ice-9 records)
  :export (make-record-type record-constructor record-accessor
           record-modifier record-predicate))

(define (rt-field-names type)
  (if (and (vector? type) (eq? (vector-ref type 0) 'record-type))
      (let loop ((i 1) (acc (list)))
        (if (>= i (vector-length type))
            (reverse acc)
            (loop (+ i 1) (cons (vector-ref type i) acc))))
      (error "expected a record type" type)))

(define (rt-field-index type name)
  (let loop ((names (rt-field-names type)) (i 1))
    (cond ((null? names) (error "no such field" name type))
          ((eq? (car names) name) i)
          (else (loop (cdr names) (+ i 1))))))

;; (make-record-type name field-names) -> a type descriptor. The optional printer argument of
;; Guile's version is accepted and ignored; nothing in these modules passes one.
(define (make-record-type name fields . rest)
  (let ((n (length fields)))
    (let ((desc (make-vector (+ n 1) #f)))
      (vector-set! desc 0 'record-type)
      (let loop ((l fields) (i 1))
        (if (null? l)
            desc
            (begin
              (vector-set! desc i (car l))
              (loop (cdr l) (+ i 1))))))))

;; (record-constructor type) -> (lambda (field ...) instance).
;;
;; Guile's version also accepts a list of field names, to build an alternate constructor; the
;; modules here call it with one argument.
(define (record-constructor type . field-names)
  (let* ((wanted (if (null? field-names) (rt-field-names type) (car field-names)))
         (n (length (rt-field-names type))))
    (lambda fields
      (let ((inst (make-vector (+ n 1) #f)))
        (vector-set! inst 0 type)
        (let loop ((names wanted) (vals fields))
          (if (null? names)
              inst
              (begin
                (vector-set! inst (rt-field-index type (car names)) (car vals))
                (loop (cdr names) (cdr vals)))))))))

;; (record-accessor type field) -> (lambda (instance) value).
(define (record-accessor type field)
  (let ((i (rt-field-index type field)))
    (lambda (inst) (vector-ref inst i))))

;; (record-modifier type field) -> (lambda (instance value) instance).
(define (record-modifier type field)
  (let ((i (rt-field-index type field)))
    (lambda (inst val) (vector-set! inst i val))))

;; (record-predicate type) -> (lambda (obj) boolean).
(define (record-predicate type)
  (lambda (obj)
    (and (vector? obj)
         (> (vector-length obj) 0)
         (eq? (vector-ref obj 0) type))))
