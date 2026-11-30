;; RUN: %pscm_cc --test %s | FileCheck %s
;; RUN: env PSCM_NO_BYTECODE=1 %pscm_cc --test %s | FileCheck %s
;;
;; ice-9 modules that load and work, beyond the expander and optargs.
;;
;; match and rdelim both needed small pscm changes: match's :use-module chain pulled in
;; pretty-print, which is blocked by a VM defect, so it uses write for its error path instead;
;; rdelim calls three C primitives that pscm lacks, supplied in Scheme by (ice-9
;; rdelim-builtins), which needed (eof-object) to exist.

(set! %load-path (list (getenv "PSCM_SOURCE_ROOT")))

;; (ice-9 match): destructuring, nested patterns, else, dotted.
(use-modules (ice-9 match))
;; CHECK: (2 1)
(display (match (list 1 2) ((a b) (list b a))))(newline)
;; CHECK: 6
(display (match '(1 2 3) ((a b c) (+ a b c))))(newline)
;; CHECK: (1 2 3)
(display (match '(1 (2 3)) ((a (b c)) (list a b c))))(newline)
;; CHECK: other
(display (match 'x ((1) 'one) (else 'other)))(newline)
;; CHECK: (a b)
(display (match '(a . b) ((x . y) (list x y))))(newline)

;; (ice-9 rdelim): read-line over a persistent port.
(use-modules (ice-9 rdelim))
(define dt-port (open-input-string "abc\ndef\n"))
;; CHECK: abc
(display (read-line dt-port))(newline)
;; CHECK: def
(display (read-line dt-port))(newline)
;; CHECK: #t
(display (eof-object? (read-line dt-port)))(newline)

;; The primitives rdelim is built on.
(use-modules (ice-9 rdelim-builtins))
;; CHECK: #t
(display (eof-object? (eof-object)))(newline)

;; (ice-9 format): the full formatter, all 1,690 lines of it.
;;
;; It needed three things from pscm: #x/#o/#b/#d literals in the reader (it writes #x20),
;; (provided? 'inexact) so it knows flonums exist, and (ice-9 and-let-star) which needed
;; defmacro. object->string, port-column and port-line came from rdelim-builtins.
(use-modules (ice-9 format))
;; CHECK: x and "y"
(display (format #f "~a and ~s" "x" "y"))(newline)
;; CHECK: 255 ff 377 11111111
(display (format #f "~d ~x ~o ~b" 255 255 255 255))(newline)
;; CHECK: |   42|
(display (format #f "|~5d|" 42))(newline)

;; Radix literals in the reader itself.
;; CHECK: (32 5 15 255)
(display (list #x20 #b101 #o17 #xff))(newline)
;; CHECK: (10 10)
(display (list #d10 #X0A))(newline)

;; provided? answers for the numeric features format asks about.
;; CHECK: (#t #f)
(display (list (provided? 'inexact) (provided? 'complex)))(newline)

;; (ice-9 r5rs): the R5RS library module.
;;
;; It reads %module-public-interface as a bare variable while defining itself, which pscm
;; answered only from module-ref. Supplying it from module_search_variable rather than binding
;; it at define-module time matters: the eager version made (ice-9 defmacro) stop exporting
;; defmacro, breaking optargs and format.
(use-modules (ice-9 r5rs))
;; CHECK: ((4 6) (2 3) (2 . b))
(display (list (map + '(1 2) '(3 4))
               (list-tail '(1 2 3) 1)
               (assoc 2 '((1 . a) (2 . b)))))(newline)

;; Small utility modules, each loaded through use-modules.
(use-modules (ice-9 lineio))
(use-modules (ice-9 streams))
(use-modules (ice-9 null))
(use-modules (ice-9 runq))
(use-modules (ice-9 ftw))
(use-modules (ice-9 ls))
;; CHECK: loaded
(display "loaded")(newline)

;; (ice-9 records), (ice-9 poe), (ice-9 mapping): Guile's record types and the memoising
;; combinators built on them.
;;
;; make-record-type and its four accessor makers live in libguile/struct.c. pscm has no struct
;; system, so ice-9/records.scm implements them as a tagged vector -- slot 0 holds the type
;; descriptor -- which is all channel, mapping and gap-buffer actually use.
(use-modules (ice-9 records))
(define dt-point (make-record-type 'point '(x y)))
(define dt-mk-point (record-constructor dt-point))
(define dt-point-x (record-accessor dt-point 'x))
(define dt-set-point-x! (record-modifier dt-point 'x))
(define dt-point? (record-predicate dt-point))
(define dt-p (dt-mk-point 1 2))
;; CHECK: (1 #t #f 99)
(dt-set-point-x! dt-p 99)
(display (list 1 (dt-point? dt-p) (dt-point? 'x) (dt-point-x dt-p)))(newline)

;; poe: a perfect function caches by its arguments.
(use-modules (ice-9 poe))
(define dt-perfect (perfect-funcq 1 car))
;; CHECK: (a a)
(display (list (dt-perfect '(a b)) (dt-perfect '(a c))))(newline)

;; mapping loads and its constructors work.
(use-modules (ice-9 mapping))
;; CHECK: #t
(display (procedure? make-mapping))(newline)

;; The primitives those needed, which pscm lacked.
;; CHECK: (3 1 2 -1 #t 16 #t)
;; The hashq value itself is implementation-defined; what matters is that it is an integer
;; usable as a table key, so the last element checks that rather than a number.
(display (list (logior 1 2) (logand 1 3) (logxor 1 3) (lognot 0) (if (logtest 1 3) #t #f)
               (ash 1 4) (integer? (hashq 'x 256))))(newline)

;; (ice-9 channel) and (ice-9 debug), and the two primitives they needed.
;;
;; channel asks for a procedure's arity:
;;   (if (= (car (procedure-property guile:eval 'arity)) 1) ...)
;; to decide whether eval takes one argument or two. Guile records arity as a property on every
;; procedure; pscm left it to fail on (car #f). It is now answered from n_args for builtins and
;; from the parameter list for Scheme procedures, in Guile's (required optional . rest?) form.
(use-modules (ice-9 channel))
;; CHECK: ((1 0 #f) (2 0 #f) (1 0 #t))
(display (list (procedure-property car 'arity)
               (procedure-property (lambda (a b) 1) 'arity)
               (procedure-property (lambda (a . r) 1) 'arity)))(newline)

;; (ice-9 debug) is built on hooks, which Guile's boot-9 defines and pscm had none of.
(use-modules (ice-9 debug))
;; CHECK: loaded
(display "loaded")(newline)
