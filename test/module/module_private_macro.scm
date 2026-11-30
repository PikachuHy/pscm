;; Test: module-private variables are visible during macro expansion.
;; This verifies the environment chain module fix -- macro transformers
;; defined inside a module can reference that module's private (define) bindings.
;;
;; Note on quasiquote: `,name` substitutes the *value* of name at expansion
;; time, so `,make-message` would splice in the procedure object itself, not
;; its result. Guile 1.8.8 behaves the same way (it reports "Wrong type
;; (expecting string): #<procedure make-message>"), so the call is written
;; explicitly. Both private bindings below are still resolved through the
;; module environment, which is what this test is about.

(define-module (test macro-private) #:export (use-private))

;; Module-private variable -- NOT exported
(define secret-value "module-secret")

;; Module-private function -- NOT exported
(define (make-message x)
  (string-append "MSG:" x))

;; Macro whose transformer references module-private bindings
(define-macro (use-private)
  `(string-append ,(make-message "prefix:") ,secret-value))

;; Now use the macro (within the same module)
(display (use-private)) (newline)
(display "PASS") (newline)
