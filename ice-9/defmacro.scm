;;; `defmacro`, the foundation boot-9.scm builds on, reduced to what a loader needs.
;;;
;;; Guile's boot-9.scm is 3,478 lines and defines defmacro near the top (line 149) on top of
;;; copy-tree, eval-case and two weak hash tables. Everything that follows in boot-9 -- and
;;; every ice-9 module that uses defmacro, such as optargs -- needs only the small piece
;;; here: a way to make a macro whose transformer receives the call's arguments.
;;;
;;; defmacro differs from define-macro in one respect that matters: its transformer receives
;;; the arguments as a *list* spliced into (apply f (cdr exp)), not bound one per parameter,
;;; so it is written as (defmacro name args . body) exactly like define-macro but with the
;;; body written as a normal procedure of the arguments.
;;;
;;; What is left out, and why:
;;;   * macro-table / xformer-table and defmacro?, assert-defmacro?!, defmacro-transformer,
;;;     set-defmacro-transformer!. Those exist so boot-9 can recover the original transformer
;;;     when expanding defmacro itself. Nothing in this repository does that.
;;;   * eval-case around the definition. It distinguishes load time from run time; a
;;;     top-level define is the load-time case.

(define-module (ice-9 defmacro))

(define (scm-copy-tree x)
  (if (pair? x)
      (cons (scm-copy-tree (car x)) (scm-copy-tree (cdr x)))
      x))

(define defmacro:transformer
  (lambda (f)
    (procedure->memoizing-macro
      (lambda (exp env)
        (scm-copy-tree (apply f (cdr exp)))))))

;; (defmacro (name arg ...) body ...) or (defmacro name transformer)
;;
;; The first form is what ice-9 uses: the call's arguments are bound to the transformer's
;; parameters, so the body reads like a define. The second takes a procedure of the whole
;; argument list, which is what defmacro:transformer expects.
(define defmacro
  (defmacro:transformer
    (lambda (first . rest)
      ;; (defmacro (name parm ...) body ...) or (defmacro name (parm ...) body ...).
      ;;
      ;; Both are the form ice-9 uses; the name is either the head of a list or the first
      ;; symbol, and the parameter list follows in either case.
      (let* ((name (if (pair? first) (car first) first))
             (parms (if (pair? first) (cdr first) (car rest)))
             (body (if (pair? first) rest (cdr rest))))
        (list 'define name
              (list 'defmacro:transformer
                    (cons 'lambda (cons parms body))))))))

(define defmacro:syntax-transformer defmacro:transformer)
