;; Utils-wide loading driver for TeXmacs.

;; --- TeXmacs source location -------------------------------------------
;; The TeXmacs source tree is not vendored with pscm. Point TEXMACS_PATH at
;; it (the directory containing progs/ and fonts/) to run these checks.
;; Without it we SKIP rather than report a vacuous pass: these harnesses
;; previously caught every load error and printed a success banner anyway,
;; so e.g. load_all printed "ALL-LOADED" while all 703 files failed.
(set! tm-root (getenv "TEXMACS_PATH"))
(if (not tm-root)
    (begin
      (display "SKIP: TEXMACS_PATH is not set\n")
      (exit 0)))
(set! tm-progs (string-append tm-root "/progs"))
(set! tm-fonts (string-append tm-root "/fonts"))
(set! tm-pscm-tests (getenv "PSCM_TEXMACS_TEST_DIR"))
(set! %load-path (cons tm-progs %load-path))
(set! %load-path (cons tm-fonts %load-path))

;; Define bp, try-load and utils-files BEFORE loading kernel, so these
;; bindings live in load-kernel-module and survive module changes.
(define bp (string-append tm-progs "/"))

(define load-ok 0)
(define load-fail 0)
(define (try-load path)
  (display "Loading ") (display path) (newline)
  (catch #t
    (lambda () (load path) (set! load-ok (+ load-ok 1)))
    (lambda (key . args)
      (set! load-fail (+ load-fail 1))
      (display "  ERROR: ") (display key)
      (display " ") (display args) (newline))))

;; Collected from: find progs/utils -name '*.scm' | sort
(define utils-files
  (list
    "utils/automate/auto-build.scm"
    "utils/automate/auto-edit.scm"
    "utils/automate/auto-kbd.scm"
    "utils/automate/auto-menu.scm"
    "utils/automate/auto-tmfs.scm"
    "utils/base/environment.scm"
    "utils/cas/cas-out.scm"
    "utils/cas/cas-rewrite.scm"
    "utils/cite/cite-sort-test.scm"
    "utils/cite/cite-sort.scm"
    "utils/edit/auto-close.scm"
    "utils/edit/selections.scm"
    "utils/edit/variants.scm"
    "utils/email/email-tmfs.scm"
    "utils/handwriting/handwriting.scm"
    "utils/library/cpp-wrap.scm"
    "utils/library/cursor.scm"
    "utils/library/length.scm"
    "utils/library/ptrees.scm"
    "utils/library/smart-table.scm"
    "utils/library/tree.scm"
    "utils/literate/lp-build.scm"
    "utils/literate/lp-edit.scm"
    "utils/literate/lp-menu.scm"
    "utils/misc/ai.scm"
    "utils/misc/artwork.scm"
    "utils/misc/doxygen.scm"
    "utils/misc/extern-demo.scm"
    "utils/misc/gui-keyboard.scm"
    "utils/misc/gui-utils.scm"
    "utils/misc/markup-funcs.scm"
    "utils/misc/tiles.scm"
    "utils/misc/tm-keywords.scm"
    "utils/misc/tooltip.scm"
    "utils/misc/translation-list.scm"
    "utils/misc/updater.scm"
    "utils/plugins/plugin-cmd.scm"
    "utils/plugins/plugin-convert.scm"
    "utils/plugins/plugin-eval.scm"
    "utils/relate/live-connection.scm"
    "utils/relate/live-document.scm"
    "utils/relate/live-menu.scm"
    "utils/relate/live-view.scm"
    "utils/relate/relate-menu.scm"
    "utils/test/test-convert.scm"
    "utils/test/test-latex-export.scm"))

;; Load kernel stubs and init chain (restores module on exit)
(load (string-append tm-pscm-tests "/load_kernel.scm"))

;; Load all utils files
(for-each (lambda (f) (try-load (string-append bp f))) utils-files)

(display "UTILS-LOADED ok=") (display load-ok)
(display " failed=") (display load-fail) (newline)
(if (> load-fail 0) (exit 1))
