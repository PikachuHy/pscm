;; RUN: %pscm_cc --test %s | FileCheck %s
;; RUN: env PSCM_NO_BYTECODE=1 %pscm_cc --test %s | FileCheck %s
;;
;; Regressions for defects found between rounds 29 and 42 by running realistic
;; Scheme against Guile 1.8.8. Each case is here because the program below used
;; to give the wrong answer, crash, or report an unbound name.

;; --- a builtin passed as a value -------------------------------------------
;; Op::CallValue accepted procedures and continuations but not SCM_Function, so
;; any helper handed `+` failed under the vm.
(define (apply1 f a b) (f a b))
;; CHECK: 7
(apply1 + 3 4)

(define (fold f init l)
  (if (null? l) init (fold f (f init (car l)) (cdr l))))
;; CHECK: 6
(fold + 0 (list 1 2 3))

;; --- and/or must not consume the previous operand --------------------------
;; JumpIf*Repush already popped the operand, and both forms emitted an extra Pop,
;; so (list (or n 1) (and n 2)) reached the call with one argument instead of two.
(define (tf n) (list (or n 1) (and n 2)))
;; CHECK: (5 2)
(tf 5)

;; --- a do body is not a tail sequence --------------------------------------
;; compile_seq emitted Return unconditionally, so a `let` inside a do body
;; returned from inside the loop and the do's value was never produced.
(define (d1)
  (let ((r '()))
    (do ((i 0 (+ i 1))) ((= i 3) (reverse r))
      (let ((j i)) (set! r (cons j r))))))
;; CHECK: (0 1 2)
(d1)

;; Each iteration gets its own frame, so a closure captures its own binding.
(define (d2)
  (let ((r '()))
    (do ((i 0 (+ i 1))) ((= i 3) (map (lambda (f) (f)) (reverse r)))
      (set! r (cons (lambda () i) r)))))
;; CHECK: (0 1 2)
(d2)

;; --- a redefined procedure reaches compiled callers ------------------------
(define (rf x) (* x 2))
(define (use-rf) (rf 5))
;; CHECK: 10
(use-rf)
(define (rf x) (+ x 100))
;; CHECK: 105
(use-rf)

;; --- composed accessors ----------------------------------------------------
;; Only cadr, cddr and caddr existed; the other 25 of Guile's 28 were unbound.
(define nest '((((1 2) (3 4)) ((5 6) (7 8))) ((9 10) (11 12)) ((13 14) (15 16))))
;; CHECK: (((1 2) (3 4)) (9 10) ((5 6) (7 8)) ((13 14) (15 16)))
(list (caar nest) (caadr nest) (cadar nest) (caddr nest))
;; CHECK: ((1 2) 9 ((3 4)) ())
(list (caaar nest) (caaadr nest) (cdaar nest) (cdddr nest))

;; --- list*, make-list, iota ------------------------------------------------
;; CHECK: (1 2 3 4)
(list* 1 2 '(3 4))
;; CHECK: (a a a)
(make-list 3 'a)
;; CHECK: (0 1 2 3)
(iota 4)

;; --- filter ----------------------------------------------------------------
;; CHECK: (1 3)
(filter odd? '(1 2 3 4))
;; CHECK: (2 4 6)
(filter even? '(1 2 3 4 5 6))
;; CHECK: (3)
(filter (lambda (x) (> x 2)) '(1 2 3))

;; --- map and for-each compile ----------------------------------------------
;; Every procedure containing either was refused by the compiler and ran
;; interpreted, because both existed only as special forms.
;; CHECK: (11 12)
(map (lambda (y) (+ y 10)) (list 1 2))
;; CHECK: (11 22)
(map + (list 1 2) (list 10 20))
;; CHECK: ((3 6) (4 8))
(map (lambda (x) (map (lambda (y) (* x y)) '(1 2))) (list 3 4))
;; CHECK: #t
(procedure? for-each)
;; CHECK: 7
(let ((acc 0)) (for-each (lambda (x) (set! acc (+ acc x))) (list 3 4)) acc)

;; --- closures-built-in-a-loop -------------------------------------------------
;; Op::MakeClosure compiled each closure it made; now the compile happens on first
;; call. A loop that builds closures must still see each one's own capture.
;; CHECK: (0 1 2)
(map (lambda (f) (f))
     (let lp ((i 0) (r '()))
       (if (= i 3) (reverse r) (lp (+ i 1) (cons (lambda () i) r)))))
;; CHECK: (15 101)
(let ((a ((lambda (n) (lambda (x) (+ x n))) 5))
      (b ((lambda (n) (lambda (x) (+ x n))) 100)))
  (list (a 10) (b 1)))
;; CHECK: (1 2 3)
(let ((c (let ((n 0)) (lambda () (set! n (+ n 1)) n))))
  (list (c) (c) (c)))

;; --- named let compiles -------------------------------------------------------
;; A named let is expanded to (let ((lp #f)) (set! lp (lambda ...)) ...); the set!
;; now names and compiles the procedure, so the loop runs in the vm.
;; CHECK: 45000150000
(let lp ((i 300000) (acc 0)) (if (= i 0) acc (lp (- i 1) (+ acc i))))
;; CHECK: 55
(let lp ((i 10) (acc 0)) (if (= i 0) acc (lp (- i 1) (+ acc i))))
;; A self-recursive procedure whose body creates closures must NOT be compiled:
;; the recurred frame would share one local slot between all the closures.
;; CHECK: (0 1 2)
(map (lambda (f) (f))
     (let lp ((i 0) (r '()))
       (if (= i 3) (reverse r) (lp (+ i 1) (cons (lambda () i) r)))))

;; --- deep recursion reports an error ------------------------------------------
;; Running off the C stack used to kill the process with no message; Guile reports
;; "Stack overflow" and so must we. Recursion that fits still has to work.
;; CHECK: 4000
(define (build-list n) (if (= n 0) '() (cons n (build-list (- n 1)))))
(length (build-list 4000))
;; CHECK: caught
(catch #t (lambda () (length (build-list 100000))) (lambda args 'caught))
;; Non-numbers were added as integers: the type guards were `assert`s, which release
;; builds compile out, so (+ 1 "x") returned a pointer reinterpreted as an int64 and
;; the value changed from run to run.
;; length must reject an improper list; the walk used to stop at the last pair and
;; report a plausible count.
;; reverse refused an improper list's cdr the way length did, and append put a bare
;; last argument in as an element instead of as the tail.
;; CHECK: (caught (3 2 1) (1 . 2) (1 2) (1 2 . 3) caught)
(list (catch #t (lambda () (reverse (cons 1 2))) (lambda args 'caught))
      (reverse (list 1 2 3))
      (append (list 1) 2)
      (append (list 1) (list 2))
      (append (list 1) (cons 2 3))
      (catch #t (lambda () (append 2 (list 1))) (lambda args 'caught)))
;; SRFI-13 helpers that were missing entirely.
;; A keyword read as the plain symbol, so (eq? #:foo 'foo) was true; and :foo printed
;; as #:foo although Guile treats a leading-colon name as an ordinary symbol.
;; string->number read neither #x prefixes nor ratios -- and the reader produces
;; ratios, so writing one out and reading it back through a string lost it.
;; The file-system predicates did not exist -- and a catch-wrapped probe reported
;; 'caught' for them just as readily as for the error it was testing for.
;; CHECK: (#t #f "reg-b.txt" "/tmp")
(define reg-f "/tmp/pscm_regression_tmp.txt")
(define reg-out (open-output-file reg-f))
(write "x" reg-out)
(close-output-port reg-out)
(define reg-in (open-input-file reg-f))
(read reg-in)
(close-input-port reg-in)
(let ((existed (file-exists? reg-f)))
  (delete-file reg-f)
  (list existed (file-exists? reg-f) (basename "/tmp/reg-b.txt") (dirname "/tmp/reg-b.txt")))
;; Guile 1.8 names for operations pscm had under only one of them.
;; Closures made from one lambda share its compiled code but must not share the
;; environment they captured.
;; A closure created inside a compiled function resolved its captures through the
;; procedure its compiled body was built for, and round 102 made that body shared by every
;; closure of one lambda -- so the second call read the first call's environment.
;; A compiled frame created no environment, so a closure it made captured g_env and read
;; a *global* of the same name instead of its parameter. Right answers unless a global with
;; that name exists.
;; The round-114 defect was invisible until a global with the same name existed. These
;; pin the shadowing cases directly, so a future lookup that resolves outward by mistake
;; shows up as a wrong answer rather than a coincidence.
;; CHECK: ((2 3) (1 2) (3 6) (6 7) (3 4) ((11 12) (21 22)))
(define sh-x 999)
(define (sh-f sh-x) (+ sh-x 1))
(define sh-y 888)
(define (sh-g sh-y) (let ((h (lambda () sh-y))) (h)))
(define sh-z 777)
(define (sh-h sh-z) (letrec ((lp (lambda (i) (* i sh-z)))) (lp 3)))
(define sh-a 100)
(define (sh-outer sh-a) (let ((b 5)) (let ((c (lambda () (+ sh-a b)))) (c))))
(define sh-b2 200)
(define (sh-two sh-b2) (define (inner) sh-b2) (inner))
(define sh-c3 300)
(define (sh-three sh-c3) (map (lambda (x) (+ x sh-c3)) (list 1 2)))
(list (list (sh-f 1) (sh-f 2))
      (list (sh-g 1) (sh-g 2))
      (list (sh-h 1) (sh-h 2))
      (list (sh-outer 1) (sh-outer 2))
      (list (sh-two 3) (sh-two 4))
      (list (sh-three 10) (sh-three 20)))
;; CHECK: (6 999)
(define rg-n 999)
(define (rg-mk n) (lambda () n))
(define (rg-call f) (f))
(define (rg-run i acc) (if (= i 0) acc (rg-run (- i 1) (+ acc (rg-call (rg-mk i))))))
(display (list (rg-run 3 0) rg-n))(newline)
;; CHECK: ((1 2) (1 2 3) (7 8 9))
(define (ci n) (let ((g (lambda () n))) (g)))
(define (cm n) (lambda () n))
(define (cc f) (f))
(list (list (ci 1) (ci 2))
      (list (cc (cm 1)) (cc (cm 2)) (cc (cm 3)))
      (list (ci 7) (ci 8) (ci 9)))
;; The same defect through letrec.
;; CHECK: (5 10 50)
(define (cl n) (letrec ((lp (lambda (i) (* i n)))) (lp 5)))
(list (cl 1) (cl 2) (cl 10))
;; CHECK: ((1 2 100) (1 2 1))
(define (cl-mk n) (lambda () n))
(define (cl-counter)
  (let ((n 0)) (lambda () (set! n (+ n 1)) n)))
(let ((f1 (cl-mk 1)) (f2 (cl-mk 2)) (f3 (cl-mk 100)))
  (let ((c1 (cl-counter)) (c2 (cl-counter)))
    (list (list (f1) (f2) (f3)) (list (c1) (c1) (c2)))))
;; CHECK: ((1 2 3) (1 2 3) (1 2 3) (2 3) (2 3) 3 1)
(list (sort-list (list 3 1 2) <) (stable-sort (list 3 1 2) <) (sort! (list 3 1 2) <)
      (delv 1 (list 1 2 1 3)) (delv! 1 (list 1 2 1 3))
      (string-index-right "abcb" #\b) (string-index "abcb" #\b))
;; CHECK: (255 5 15 1/2 -3/4 10)
(list (string->number "#xff") (string->number "#b101") (string->number "#o17")
      (string->number "1/2") (string->number "-3/4") (string->number "10"))
;; number->string uses Guile's exponential switch: significant digits running out
;; before the exponent.
;; CHECK: ("1.0e10" "2.0e9" "1.25e9" "1234567890123.0" "1.0e-10" "3.0")
(list (number->string 1e10) (number->string 2e9) (number->string 1.25e9)
      (number->string 1234567890123.0) (number->string 1e-10) (number->string 3.0))
;; CHECK: (#f #f #f)
(list (eq? #:key-a 'key-a) (symbol? #:key-a) (eq? #:key-a (quote :key-a)))
;; Keywords are self-evaluating, as in Guile.
;; CHECK: (:plain #:kw)
(list :plain #:kw)
;; CHECK: (2 "cba" "ab" "c" "ABC")
(list (string-count "aab" #\a) (string-reverse "abc") (string-take "abc" 2)
      (string-drop "abc" 2) (string-map char-upcase "abc"))
;; string-map takes one string, as Guile 1.8 does -- its second argument is a start
;; index, so a second string is an error rather than a second sequence to map over.
;; CHECK: caught
(catch #t (lambda () (string-map char-upcase "ab" "cd")) (lambda args 'caught))
;; CHECK: ("b" "bc" "ab")
(list (string-copy "ab" 1) (string-copy "abcd" 1 3) (string-copy "ab"))
;; CHECK: (caught caught 3 0)
(list (catch #t (lambda () (length (cons 1 2))) (lambda args 'caught))
      (catch #t (lambda () (length (cons 1 (cons 2 3)))) (lambda args 'caught))
      (length (list 1 2 3))
      (length '()))
;; string-null? was missing, and so was error -- which a test wrapping it in catch
;; would pass anyway, because the unbound-variable error was caught just as well.
;; A symbol whose name needs escaping is written as #{...}#, and read() must accept it
;; from a string port as well as from a file -- it only did the latter.
;; CHECK: "a b"
(symbol->string (read (open-input-string "#{a b}#")))
;; CHECK: #{a\ b}#
(let ((p (open-output-string)))
  (write (string->symbol "a b") p)
  (display (get-output-string p))
  (newline))
;; CHECK: (#t #f (error "boom" 42))
(list (string-null? "") (string-null? "a")
      (catch #t (lambda () (error "boom" 42)) (lambda args args)))
;; expt read float operands as their bit patterns, so any float exponent hung the
;; interpreter; negative exponents returned 0.
;; CHECK: (1/2 1/4 1.4142135623731 1024 0)
(list (expt 2 -1) (expt 2 -2) (expt 2.0 0.5) (expt 2 10) (expt 0 -1))
;; The elementary transcendental functions were all missing.
;; CHECK: (1.0 0.0 0.0 1.0 0.0 2.71828182845905)
(list (exp 0) (log 1) (sin 0) (cos 0) (atan 0) (exp 1))
;; CHECK: (caught caught caught caught)
(list (catch #t (lambda () (+ 1 "x")) (lambda args 'caught))
      (catch #t (lambda () (* 2 'a)) (lambda args 'caught))
      (catch #t (lambda () (- "x" 1)) (lambda args 'caught))
      (catch #t (lambda () (/ 1 #t)) (lambda args 'caught)))

;; --- generic builtins at several arities ---------------------------------------
;; Two arguments had a dedicated instruction and three did not; three is common
;; ((+ a b c)) and went through the argument-list path.
;; CHECK: (6 5 24 10 0)
(list (+ 1 2 3) (- 10 3 2) (* 2 3 4) (+ 1 2 3 4) (+ 1 2 -3))
;; CHECK: 6000000
(let lp ((i 200000) (acc 0)) (if (= i 0) acc (lp (- i 1) (+ acc 10 20))))
;; Four arguments had no instruction and disqualified the whole procedure.
;; CHECK: (10 4 120 0)
(list (+ 1 2 3 4) (- 10 1 2 3) (* 2 3 4 5) (+ 1 2 -3 0))
;; Five and above fold through CallGenericN instead of refusing the procedure.
;; CHECK: (15 10 720 36 85)
(list (+ 1 2 3 4 5) (- 20 1 2 3 4) (* 2 3 4 5 6) (+ 1 2 3 4 5 6 7 8) (- 100 1 2 3 4 5))
;; One argument to + or * is the operand itself; it used to disqualify the procedure.
;; CHECK: (5 5 -5 -5 1.5)
(list (+ 5) (* 5) (+ -5) (* -5) (+ 1.5))

;; --- character literals -------------------------------------------------------
;; A character literal was missing from the compiler's self-evaluating constants, so
;; any procedure mentioning one was interpreted in full.
;; CHECK: #\a
#\a
;; CHECK: (#t #f #\space)
(list (char=? #\a #\a) (char=? #\a #\b) #\space)
;; CHECK: 7
(define (count-spaces str i n acc)
  (if (= i n) acc
      (count-spaces str (+ i 1) n (if (char=? (string-ref str i) #\space) (+ acc 1) acc))))
(count-spaces "a b c d e f g h" 0 15 0)

;; --- float and ratio literals --------------------------------------------------
;; Like the character literal above, a float used to reject its whole procedure.
;; Floats print with Guile's 15 significant digits and exponent style; %.14g lost a
;; digit on a round trip and wrote e+300 where Guile writes e300.
;; CHECK: (3.14159265358979 1.0e300 0.0 -0.0 1.0e-10)
(list 3.141592653589793 1e300 0.0 -0.0 1e-10)
;; CHECK: (1.5 1/2 3)
(list 1.5 1/2 (+ 1 2))
;; CHECK: 750000.0
(let lp ((i 500000) (acc 0.0)) (if (= i 0) acc (lp (- i 1) (+ acc 1.5))))

;; --- named let inside a recursive function -------------------------------------
;; The compiler has no letrec branch, so a named let nested in a recursive function
;; runs interpreted. Compiling it via the evaluator's rewrites was tried and gave a
;; wrong answer on a deep tree (37 instead of 1093), so this pins the correct one.
;; CHECK: 1093
(define (rt-build d)
  (if (= d 0) (list 'leaf) (list 'node (rt-build (- d 1)) (rt-build (- d 1)) (rt-build (- d 1)))))
(define (rt-count t)
  (if (null? t) 0
      (+ 1 (let lp ((c (cdr t)) (n 0))
             (if (null? c) n (lp (cdr c) (+ n (rt-count (car c)))))))))
(rt-count (rt-build 6))

;; --- letrec --------------------------------------------------------------------
;; The compiler had no letrec branch, so any procedure containing one ran interpreted.
;; CHECK: 45000150000
(letrec ((g (lambda (i acc) (if (= i 0) acc (g (- i 1) (+ acc i)))))) (g 300000 0))
;; CHECK: 1093
(define (lr-build d)
  (if (= d 0) (list 'leaf) (list 'node (lr-build (- d 1)) (lr-build (- d 1)) (lr-build (- d 1)))))
(define (lr-count t)
  (if (null? t) 0
      (+ 1 (letrec ((walk (lambda (c n)
                            (if (null? c) n (walk (cdr c) (+ n (lr-count (car c))))))))
             (walk (cdr t) 0)))))
(lr-count (lr-build 6))

;; --- cond with => --------------------------------------------------------------
;; Building each clause as (if test body rest) had no case for =>, so any function
;; using an alist lookup with => was refused compilation.
;; CHECK: (1 no)
(define (ar-lookup x) (cond ((assq 'a x) => cdr) (else 'no)))
(list (ar-lookup (list (cons 'a 1))) (ar-lookup '()))

;; --- strings ---------------------------------------------------------------
;; CHECK: "HELLO"
(string-upcase "hello")
;; CHECK: "hello"
(string-downcase "HELLO")
;; CHECK: 3
(string-rindex "hello" #\l)
;; CHECK: ("a" "b" "" "c")
(string-split "a,b,,c" #\,)
(define sf (make-string 3 #\a))
(string-fill! sf #\z)
;; CHECK: "zzz"
sf

;; --- ratio literals --------------------------------------------------------
;; The reader had no rule for 6/4 and split it into the integer 6 and symbol /4.
;; CHECK: 3/2
6/4
;; CHECK: (3 2)
(list (numerator 6/4) (denominator 6/4))

;; --- ports -----------------------------------------------------------------
;; read/read-char/peek-char reported "stdin port not yet implemented" when given
;; no port instead of using (current-input-port).
;; CHECK: "hi42"
(with-output-to-string (lambda () (display "hi") (display 42)))
;; CHECK: 42
(with-input-from-string "42" (lambda () (read)))
;; CHECK: (#\a #\b)
(with-input-from-string "ab" (lambda () (list (read-char) (read-char))))

;; --- hash tables -----------------------------------------------------------
(define ht (make-hash-table))
(hash-set! ht 'a 1)
;; CHECK: (1 #f d #t)
(list (hash-ref ht 'a) (hash-ref ht 'z) (hash-ref ht 'z 'd) (hash-table? ht))

;; --- a top-level define replaces a builtin ---------------------------------
;; Last, and deliberately not restored: a redefinition went to the module obarray
;; while lookup resolved g_env first, so the builtin stayed in effect. Redefining
;; `car` itself would make every later (car ...) call this definition, so it goes
;; at the end -- and it is written to not call car.
(define (car x) 'mine)
;; CHECK: mine
(car (list 1 2))
;; CHECK: mine
(car '(1 2 3))
