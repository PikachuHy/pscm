;;; Hook objects: make-hook, add-hook!, remove-hook!, run-hook.
;;;
;;; Guile defines these in boot-9.scm, which pscm has no equivalent of. ice-9/debug.scm and
;;; ice-9/emacs.scm use them -- (add-hook! abort-hook (lambda () ...)) -- so this supplies the
;;; small piece they need rather than the whole of boot-9.
;;;
;;; A hook is a record with a name and a list of procedures; adding and removing are cons and
;;; delete!, and running applies each in order.
;;;
;;; Loading twice must be harmless. pscm re-runs a module's file when it is resolved again after
;;; another module has pulled it in, and redefining the record type would make hooks built by
;;; the first load fail the second load's predicate. So the type descriptor and everything built
;;; on it are defined only when absent, and the standard hook objects are created once.

(define-module (ice-9 hooks)
  :use-module (ice-9 records)
  :export (make-hook hook? add-hook! remove-hook! run-hook
           abort-hook before-error-hook after-error-hook
           before-backtrace-hook after-backtrace-hook
           before-read-hook after-read-hook))

;; delete, which Scheme's base library does not guarantee. Defined first so the guarded block
;; below can use it.
(define (hook-delq x l)
  (cond ((null? l) '())
        ((eq? x (car l)) (hook-delq x (cdr l)))
        (else (cons (car l) (hook-delq x (cdr l))))))

(if (defined? 'hook-type)
    #f
    (begin
      (define hook-type (make-record-type 'hook '(name handlers)))
      (define hook? (record-predicate hook-type))
      (define hook-handlers (record-accessor hook-type 'handlers))
      (define set-hook-handlers! (record-modifier hook-type 'handlers))

      ;; (make-hook) or (make-hook name). Guile's arity argument only pre-sizes an array these
      ;; lists do not have, and is ignored.
      (define (make-hook . args)
        ((record-constructor hook-type)
         (if (pair? args) (car args) #f)
         '()))

      ;; (add-hook! hook proc [append?]). Newest first unless APPEND? is true.
      ;;
      ;; The rest parameter is not called `append`: a parameter shadows the procedure of the
      ;; same name, so the call below would reach the flag instead of the list function.
      (define (add-hook! hook proc . append?)
        (set-hook-handlers! hook
          (if (and (pair? append?) (car append?))
              (append (hook-handlers hook) (list proc))
              (cons proc (hook-handlers hook))))
        hook)

      (define (remove-hook! hook proc)
        (set-hook-handlers! hook (hook-delq proc (hook-handlers hook)))
        hook)

      ;; (run-hook hook arg ...) -- apply each handler to the arguments, oldest first.
      (define (run-hook hook . args)
        (let loop ((hs (reverse (hook-handlers hook))) (last #t))
          (if (null? hs)
              last
              (loop (cdr hs) (apply (car hs) args)))))))

;; The standard hooks Guile's boot-9 defines. debug.scm resets its trace level from abort-hook;
;; emacs.scm adds handlers to the backtrace, error and read hooks.
(if (not (defined? 'abort-hook))
    (begin
      (define abort-hook (make-hook 'abort-hook))
      (define before-error-hook (make-hook 'before-error-hook))
      (define after-error-hook (make-hook 'after-error-hook))
      (define before-backtrace-hook (make-hook 'before-backtrace-hook))
      (define after-backtrace-hook (make-hook 'after-backtrace-hook))
      (define before-read-hook (make-hook 'before-read-hook))
      (define after-read-hook (make-hook 'after-read-hook))))
