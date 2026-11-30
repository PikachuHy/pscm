#include "pscm.h"
#include "runtime.h"

#include "eval.h"
#include "bytecode.h"
#include "smob.h"
#include "throw.h"
#include <cstdio>
#include <cstring>
#include <cstdlib>

SCM *eval_with_list(SCM_Environment *env, SCM_List *l) {
  assert(l);
  SCM *ret = nullptr;
  while (l) {
    ret = eval_with_env(env, l->data);
    l = l->next;
  }
  return ret;
}

SCM_List *eval_list_with_env(SCM_Environment *env, SCM_List *l) {
  SCM_List dummy = make_list_dummy();
  SCM_List *it = &dummy;
  while (l) {
    auto val = eval_with_env(env, l->data);
    auto next = make_list(val);
    it->next = next;
    it = it->next;
    l = l->next;
  }
  return dummy.next;
}


// scm_c_eval_string: Evaluate a C string containing Scheme code (compatible with Guile 1.8)
// Parses and evaluates all expressions in the string, returns the result of the last expression
SCM *scm_c_eval_string(const char *expr) {
  if (!expr) {
    return nullptr;
  }
  
  // Parse all expressions from the string
  SCM_List *exprs = parse_string(expr);
  if (!exprs) {
    return nullptr;
  }
  
  // Evaluate all expressions, return the last result
  if (!cont_base) {
    long stack_base;
    cont_base = &stack_base;
  }
  SCM *last_result = nullptr;
  SCM_List *current = exprs;
  while (current) {
    if (current->data) {
      last_result = eval_with_env(&g_env, current->data);
    }
    current = current->next;
  }
  
  // Return last result, or unspecified if no expressions
  return last_result ? last_result : scm_none();
}

// Helper functions for special forms
static SCM *eval_quote(SCM_List *l) {
  return l->next ? l->next->data : scm_nil();
}

SCM *eval_quasiquote(SCM_Environment *env, SCM_List *l);

static SCM *eval_set(SCM_Environment *env, SCM_List *l) {
  assert(l->next && is_sym(l->next->data));
  auto sym = as<SCM_Symbol>(l->next->data);
  auto val = eval_with_env(env, l->next->next->data);
  
  // Basic safety check: val should not be null
  if (!val) {
    eval_error("set!: evaluation of value returned null");
    return nullptr;
  }
  
  // Name the procedure when it has none, then compile it once the binding exists
  // -- the same treatment eval_define gives (define (f ...) ...), and for the same
  // reason: a self call resolves by looking the name up, so it must be visible, and
  // the compiler's self-call rule keys on proc->name, which a lambda does not have.
  //
  // This is the path a named let takes: expand_let -> letrec -> (let ((lp #f))
  // (set! lp (lambda ...)) ...). Before this, a named let ran interpreted: 300,000
  // iterations took 0.09s against 0.02s for the identical internal-define form.
  if (is_proc(val) && getenv("PSCM_NO_BYTECODE") == nullptr) {
    if (as<SCM_Procedure>(val)->name == nullptr) {
      as<SCM_Procedure>(val)->name = sym;
    }
    pscm_try_compile(as<SCM_Procedure>(val));
  }

  // First try to update in current environment (no parent search)
  // This ensures set! updates the binding in the current lexical scope
  auto entry = scm_env_search_entry(env, sym, /*search_parent=*/false);
  if (entry) {
    entry->value = val;
  } else {
    // Not found in current environment, search in parent environments
    // This handles cases where set! is used to update a binding in a parent scope
    entry = scm_env_search_entry(env, sym, /*search_parent=*/true);
    if (entry) {
      entry->value = val;
    } else {
      // Not found in environment, check if it's in the current module
      SCM *current_mod = scm_current_module();
      if (current_mod && is_module(current_mod)) {
        SCM_Module *module = as<SCM_Module>(current_mod);
        SCM_Module *var_module = module_find_variable_module(module, sym);
        if (var_module) {
          // Variable exists in a module, update it
          module_bind(var_module, sym, val);
        } else {
          // Variable not found in any module, create new binding in environment
          scm_env_insert(env, sym, val, /*search_parent=*/false);
        }
      } else {
        // No module, create new binding in environment
        scm_env_insert(env, sym, val, /*search_parent=*/false);
      }
    }
  }
  
  if (debug_enabled) {
    SCM_DEBUG_EVAL("set! ");
    printf("%s to ", sym->data);
    print_ast(val);
    printf("\n");
  }
  // set! returns an unspecified value, which should not be printed
  return scm_none();
}

SCM *eval_lambda(SCM_Environment *env, SCM_List *l) {
  SCM *param_spec = l->next->data;
  SCM_List *proc_sig = nullptr;
  
  // Check if parameter is a single symbol (e.g., (lambda x body))
  // In Scheme, (lambda x body) is equivalent to (lambda (. x) body)
  if (is_sym(param_spec)) {
    // Convert single symbol to a rest parameter list: (. symbol)
    auto rest_sym = as<SCM_Symbol>(param_spec);
    SCM_List *rest_param_node = make_list(param_spec);
    rest_param_node->is_dotted = true;  // Mark as rest parameter
    proc_sig = rest_param_node;
  } else if (is_pair(param_spec) || is_nil(param_spec)) {
    // Normal parameter list (list or nil)
    proc_sig = as<SCM_List>(param_spec);
  } else {
    type_error(param_spec, "symbol, pair, or nil");
    return nullptr;
  }

  auto proc = make_proc(nullptr, proc_sig, l->next->next, env);
  auto ret = wrap(proc);
  if (debug_enabled) {
    SCM_DEBUG_EVAL("create proc ");
    print_ast(ret);
    printf(" from ");
    print_list(l);
    printf("\n");
  }
  return ret;
}


// Helper function to count list length
// Helper function to lookup symbol in environment
// Resolve a name in the current module's use list.
//
// (define-module (ice-9 optargs) :use-module (ice-9 defmacro)) records the dependency in
// module->uses, and a name that comes from a used module has to be visible here. Only the
// macro path consulted that list; an ordinary procedure or variable from a :use-module
// module raised "symbol not found", which is what stopped ice-9/optargs.scm loading -- it
// calls defmacro, provided by another module.
static SCM *lookup_in_module_uses(SCM_Symbol *sym) {
  SCM *current_mod = scm_current_module();
  if (!current_mod || !is_module(current_mod) || current_mod == g_root_module) return nullptr;
  SCM_Module *module = as<SCM_Module>(current_mod);
  SCM *var = module_obarray_lookup(module, sym);
  if (var) return var;
  for (SCM_List *uses = module->uses; uses; uses = uses->next) {
    if (!is_module(uses->data)) continue;
    var = module_obarray_lookup(as<SCM_Module>(uses->data), sym);
    if (var) return var;
  }
  return nullptr;
}

static SCM *lookup_symbol(SCM_Environment *env, SCM_Symbol *sym) {
  auto val = scm_env_search(env, sym);
  if (!val) {
    val = lookup_in_module_uses(sym);
  }
  if (!val) {
    eval_error("symbol '%s' not found", sym->data);
  }
  return val;
}

// Helper function for if special form
static SCM *eval_if(SCM_Environment *env, SCM_List *l, SCM **ast) {
  assert(l->next);
  auto pred = eval_with_env(env, l->next->data);
  // In Scheme, only #f is falsy, everything else is truthy
  if (is_truthy(pred)) {
    *ast = l->next->next->data;
    return nullptr; // Signal to continue evaluation
  }
  if (l->next->next->next) {
    *ast = l->next->next->next->data;
    return nullptr; // Signal to continue evaluation
  }
  return scm_none();
}

// Helper function for and special form
static SCM *eval_and(SCM_Environment *env, SCM_List *l, SCM **ast) {
  if (!l->next) {
    // No arguments, return #t
    return scm_bool_true();
  }
  SCM_List *current = l->next;
  // Evaluate all expressions except the last one
  while (current && current->next) {
    SCM *result = eval_with_env(env, current->data);
    // If any expression evaluates to #f (falsy), return #f immediately
    // In Scheme, only #f is falsy, everything else is truthy
    if (is_falsy(result)) {
      return scm_bool_false();
    }
    current = current->next;
  }
  // Evaluate and return the last expression
  if (current) {
    *ast = current->data;
    return nullptr; // Signal to continue evaluation
  }
  return scm_bool_true();
}

// Helper function for or special form
static SCM *eval_or(SCM_Environment *env, SCM_List *l, SCM **ast) {
  if (!l->next) {
    // No arguments, return #f
    return scm_bool_false();
  }
  SCM_List *current = l->next;
  // Evaluate expressions until we find one that's truthy
  while (current && current->next) {
    SCM *result = eval_with_env(env, current->data);
    // If any expression evaluates to truthy (not #f), return it immediately
    // In Scheme, only #f is falsy, everything else is truthy
    if (is_truthy(result)) {
      return result;
    }
    current = current->next;
  }
  // Evaluate and return the last expression
  if (current) {
    *ast = current->data;
    return nullptr; // Signal to continue evaluation
  }
  return scm_bool_false();
}

// Helper function for call/cc special form
static SCM *eval_call_cc(SCM_Environment *env, SCM_List *l, SCM **ast) {
  assert(l->next);
  auto proc = eval_with_env(env, l->next->data);
  int first;
  auto cont = scm_make_continuation(&first, env);
  SCM_DEBUG_CONT("jump back: ");
  if (!first) {
    if (debug_enabled) {
      printf("cont is ");
      print_ast(cont);
      printf("\n");
    }
    return cont;
  }
  *ast = scm_list2(proc, cont);
  if (debug_enabled) {
    print_ast(*ast);
    printf("\n");
  }
  return nullptr; // Signal to continue evaluation
}


// ---------------------------------------------------------------------------
// Special-form dispatch symbols
// ---------------------------------------------------------------------------
//
// The dispatch chain tests 29 special forms. It used to do that with
// is_sym_val(), which strcmp's the spelling on every test -- up to 29 string
// comparisons per evaluated list, and this is the single hottest branch in the
// interpreter.
//
// Symbols are interned (see symbol.cc), so an interned symbol has exactly one
// address and the test collapses to a pointer comparison. The table is built
// lazily on first use rather than in init_eval(), so it cannot depend on
// initialisation order, and make_sym() is idempotent, so re-entry is harmless.
#define PSCM_SPECIAL_FORMS(X)                                                                                          \
  X(define, "define")                                                                                                  \
  X(define_macro, "define-macro")                                                                                      \
  X(define_module, "define-module")                                                                                    \
  X(use_modules, "use-modules")                                                                                        \
  X(export_sym, "export")                                                                                              \
  X(re_export, "re-export")                                                                                            \
  X(define_public, "define-public")                                                                                    \
  X(let, "let")                                                                                                        \
  X(let_star, "let*")                                                                                                  \
  X(letrec, "letrec")                                                                                                  \
  X(call_cc, "call/cc")                                                                                                \
  X(call_cc_long, "call-with-current-continuation")                                                                    \
  X(lambda, "lambda")                                                                                                  \
  X(set, "set!")                                                                                                       \
  X(quote, "quote")                                                                                                    \
  X(quasiquote, "quasiquote")                                                                                          \
  X(if_sym, "if")                                                                                                      \
  X(and_sym, "and")                                                                                                    \
  X(or_sym, "or")                                                                                                      \
  X(delay_sym, "delay")                                                                                                \
  X(cond_sym, "cond")                                                                                                  \
  X(case_sym, "case")                                                                                                  \
  X(begin, "begin")                                                                                                    \
  X(for_each, "for-each")                                                                                              \
  X(do_sym, "do")                                                                                                      \
  X(map_sym, "map")                                                                                                    \
  X(map_in_order, "map-in-order")                                                                                      \
  X(apply_sym, "apply")                                                                                                \
  X(call_with_values, "call-with-values")                                                                              \
  X(dynamic_wind, "dynamic-wind")

// Per-form tags, stamped onto the symbol when the table is built.
//
// Guile does the equivalent at read time: scm_m_if runs SCM_SETCAR (expr, SCM_IM_IF) and the
// macro is memoizing, so the code that later evaluates the form sees an integer in head
// position. Here the tag lives on the symbol, stamped once, and the dispatcher switches on it.
// Numbering starts at 1 because symbol memory is zero-filled, so 0 means "not a special form".
#define PSCM_SPECIAL_FORM_TAGS(X)                                                                                      \
  X(define, 1) X(define_macro, 2) X(define_module, 3) X(use_modules, 4) X(export_sym, 5)                                \
  X(re_export, 6) X(define_public, 7) X(let, 8) X(let_star, 9) X(letrec, 10) X(call_cc, 11)                             \
  X(call_cc_long, 12) X(lambda, 13) X(set, 14) X(quote, 15) X(quasiquote, 16) X(if_sym, 17)                             \
  X(and_sym, 18) X(or_sym, 19) X(delay_sym, 20) X(cond_sym, 21) X(case_sym, 22) X(begin, 23)                            \
  X(for_each, 24) X(do_sym, 25) X(map_sym, 26) X(map_in_order, 27) X(apply_sym, 28)                                     \
  X(call_with_values, 29) X(dynamic_wind, 30)

struct SpecialFormSyms {
#define PSCM_DECLARE_SYM(field, spelling) SCM_Symbol *field;
  PSCM_SPECIAL_FORMS(PSCM_DECLARE_SYM)
#undef PSCM_DECLARE_SYM
};

static const SpecialFormSyms &special_form_syms() {
  static SpecialFormSyms table;
  static bool built = false;
  if (!built) {
    // Every field starts as a symbol with the empty spelling via zero-init;
    // assign the real ones once.
#define PSCM_FILL_SYM(field, spelling) table.field = make_sym(spelling);
    PSCM_SPECIAL_FORMS(PSCM_FILL_SYM)
#undef PSCM_FILL_SYM
    // Stamp the tag so dispatch is a byte compare rather than a chain of pointer tests.
#define PSCM_TAG_SYM(field, tag) table.field->isym = (unsigned char)(tag);
    PSCM_SPECIAL_FORM_TAGS(PSCM_TAG_SYM)
#undef PSCM_TAG_SYM
    built = true;
  }
  return table;
}

// True when `v` is the special form spelled `spelling`. Pointer comparison:
// requires the caller to pass an interned symbol.
inline bool is_special_form(SCM *v, SCM_Symbol *interned) {
  return is_sym(v) && as<SCM_Symbol>(v) == interned;
}

// The tag of a list head, or 0 when it is not a special form. One load and one byte compare.
static inline unsigned char special_form_tag(SCM *v) {
  return is_sym(v) ? as<SCM_Symbol>(v)->isym : 0;
}

// ---------------------------------------------------------------------------
// Non-macro cache
// ---------------------------------------------------------------------------
//
// Deciding whether a list head is a macro costs up to three environment
// lookups per evaluated list: the current frame, the current module and its
// use chain, then g_env. Counting lookups in a 3M-iteration loop showed 8 per
// iteration against 3 distinct symbols -- and for a call like (f) or (+ 1 2),
// every one of them misses.
//
// A symbol observed not to be a macro is remembered. Defining any macro bumps
// a generation counter, which drops the whole cache at once, so a name that
// becomes a macro later is still seen.
static uint32_t g_macro_generation = 1;

struct NonMacroEntry { SCM_Symbol *sym; uint32_t gen; };
static const size_t NON_MACRO_SLOTS = 4096;
static NonMacroEntry g_non_macro[NON_MACRO_SLOTS];

void pscm_note_macro_defined() {
  g_macro_generation++;
  if (g_macro_generation == 0) {
    g_macro_generation = 1;  // 0 marks an empty slot
  }
}

static inline bool known_not_macro(SCM_Symbol *sym) {
  size_t i = ((((size_t)(uintptr_t)sym) >> 3)) & (NON_MACRO_SLOTS - 1);
  for (size_t n = 0; n < 8; n++) {
    NonMacroEntry &e = g_non_macro[(i + n) & (NON_MACRO_SLOTS - 1)];
    if (e.gen == 0) {
      return false;
    }
    if (e.gen == g_macro_generation && e.sym == sym) {
      return true;
    }
  }
  return false;
}

static inline void note_not_macro(SCM_Symbol *sym) {
  size_t i = ((((size_t)(uintptr_t)sym) >> 3)) & (NON_MACRO_SLOTS - 1);
  for (size_t n = 0; n < 8; n++) {
    NonMacroEntry &e = g_non_macro[(i + n) & (NON_MACRO_SLOTS - 1)];
    if (e.gen != g_macro_generation) {
      e.sym = sym;
      e.gen = g_macro_generation;
      return;
    }
  }
}

// How far below the recorded stack base this frame may go before the evaluator
// reports an error instead of overflowing the C stack.
//
// Deep non-tail recursion used to die silently: (build 17000) on a list-building
// loop terminated with no message, where Guile reports "Stack overflow". The check
// is one pointer comparison per evaluation.
static const long STACK_LIMIT_BYTES = 4 * 1024 * 1024;

SCM *eval_with_env(SCM_Environment *env, SCM *ast) {
  assert(env);
  assert(ast);
  const SpecialFormSyms &sf = special_form_syms();

  // Push onto evaluation stack for call trace
  push_eval_stack(ast);

  // Save current context for error reporting
  SCM *old_context = g_current_eval_context;

  g_current_eval_context = ast;

// Single exit path for eval_with_env.
//
// Every return from the body must go through this. A plain `return` skips
// both the context restore and pop_eval_stack(), which leaves
// g_current_eval_context pointing at an expression that is no longer being
// evaluated and leaves a frame on the error stack that will never be popped.
// Five such returns existed; they sat behind eval_error()/scm_dynthrow(),
// both of which longjmp, so they were unreachable in practice -- but relying
// on that is fragile, and a future edit that adds an early return on a live
// path would corrupt error reporting silently.
//
// tools/check_cpp_subset.sh fails the build if a bare `return` reappears in
// this function, so the invariant is enforced rather than remembered.
#define RETURN_WITH_CONTEXT(val)                                                                                       \
  do {                                                                                                                 \
    g_current_eval_context = old_context;                                                                              \
    pop_eval_stack();                                                                                                  \
    return (val);                                                                                                      \
  } while (0)

  // Refuse to recurse deeper than the C stack allows.
  //
  // Deep non-tail recursion used to die silently -- (build 17000) on a
  // list-building loop terminated with no message and exit 139, where Guile
  // reports "Stack overflow". One pointer comparison per evaluation; 4 MB leaves
  // room under the 8176 KB default while still allowing more levels than the
  // interpreter handled before.
  if (__builtin_expect(cont_base != nullptr, 1)) {
    char stack_marker;
    if ((char *)cont_base - &stack_marker > STACK_LIMIT_BYTES) {
      eval_error("Stack overflow");
      RETURN_WITH_CONTEXT(nullptr);
    }
  }

entry:
  SCM_DEBUG_EVAL("eval ");
  if (debug_enabled) {
    print_ast(ast);
    printf("\n");
  }
  if (!is_pair(ast)) {
    if (is_sym(ast)) {
      SCM_Symbol *sym = as<SCM_Symbol>(ast);
      // Keywords are self-evaluating, both the reserved " #:name" form the reader
      // produces for #:name and a name that simply starts with ':'.
      if (sym->data && ((sym->data[0] == ':') ||
                        (sym->data[0] == ' ' && sym->data[1] == '#' && sym->data[2] == ':'))) {
        RETURN_WITH_CONTEXT(ast);
      }
      SCM *result = lookup_symbol(env, sym);
      RETURN_WITH_CONTEXT(result);
    }
    RETURN_WITH_CONTEXT(ast);
  }
  SCM_List *l = as<SCM_List>(ast);
  assert(l->data);
  // When a symbol head has been resolved to something callable, this holds it and the call
  // branches read it instead of l->data. The AST is not modified: the same node can resolve to
  // a different procedure on the next iteration (a lambda parameter called in a loop does).
  SCM *resolved_head = nullptr;
  if (is_sym(l->data)) {
    SCM_Symbol *sym = as<SCM_Symbol>(l->data);

    // Check if this is a macro call (before checking special forms).
    // A symbol already seen not to be a macro skips all three lookups.
    SCM *val = nullptr;
    if (!known_not_macro(sym)) {
    if (!val) {
      // Search module obarray + use chain for macros imported via use-modules.
      // Only when we're in a non-root module (root has everything in g_env already).
      SCM *current_mod = scm_current_module();
      if (current_mod && is_module(current_mod) && current_mod != g_root_module) {
        SCM_Module *module = as<SCM_Module>(current_mod);
        SCM *var = module_obarray_lookup(module, sym);
        if (!var) {
          // Search uses list
          SCM_List *uses = module->uses;
          while (uses && !var) {
            SCM *use_mod = uses->data;
            if (is_module(use_mod))
              var = module_obarray_lookup(as<SCM_Module>(use_mod), sym);
            uses = uses->next;
          }
        }
        val = var;
      }
    }
    // Fallback: search global environment for macros defined at top
    // level (e.g., texmacs-module in boot.scm). These go into g_env
    // but are not in any module obarray. Only check for macros here —
    // non-macro symbols are resolved via lookup_symbol (parent chain
    // search) in the else branch below; pulling them from g_env here
    // would shadow local lambda bindings (e.g., exit in cont tests).
    if (!val) {
      SCM *g_val = scm_env_exist(&g_env, sym);
      if (g_val && is_macro(g_val)) {
        val = g_val;
      }
    }
    if (!val || !is_macro(val)) {
      note_not_macro(sym);
    }
    }
    if (val && is_macro(val)) {
      // Found a macro, expand it and continue evaluation
      SCM_Macro *macro = as<SCM_Macro>(val);
      SCM *expanded = expand_macro_call(env, macro, l->next, ast);
      // Recursively expand the result, then evaluate
      ast = expand_macros(env, expanded);
      // If macro expansion returns a non-pair value (e.g., a number), 
      // we need to handle it directly instead of trying to evaluate it as a list
      if (!is_pair(ast)) {
        RETURN_WITH_CONTEXT(ast);
      }
      // After macro expansion, we need to re-check the structure
      // If ast is a pair but l->data is not a symbol/proc/func, it might be
      // a self-evaluating value wrapped in a list, which should be evaluated directly
      // We need to recast l since ast might have changed
      l = as<SCM_List>(ast);
      if (l && l->data && !is_sym(l->data) && !is_proc(l->data) && !is_func(l->data) && !is_cont(l->data) && !is_pair(l->data) && !l->next) {
        // This is a self-evaluating value (number, string, etc.) wrapped in a single-element list
        // Return it directly
        RETURN_WITH_CONTEXT(l->data);
      }
      goto entry;
    }

    // Switch on the special-form tag, as Guile's ceval does.
    //
    // The chain this replaces tested up to 29 interned pointers in order; `if` came fourth,
    // so the commonest form paid three failed comparisons and `dynamic-wind` paid
    // twenty-nine.
    switch (special_form_tag(l->data)) {
      case 1: {
      SCM *result = eval_define(env, l);
      RETURN_WITH_CONTEXT(result);
      }
      case 13: {
      SCM *result = eval_lambda(env, l);
      RETURN_WITH_CONTEXT(result);
      }
      case 8: {
      ast = expand_let(ast);
      goto entry;
      }
      case 17: {
      auto ret = eval_if(env, l, &ast);
      if (ret) {
        RETURN_WITH_CONTEXT(ret);
      }
      goto entry;
      }
      case 21: {
      auto ret = eval_cond(env, l, &ast);
      if (ret) {
        RETURN_WITH_CONTEXT(ret);
      }
      goto entry;
      }
      case 23: {
      // begin: evaluate all expressions in sequence, return the last one
      if (!l->next) {
        // No expressions, return #f
        RETURN_WITH_CONTEXT(scm_bool_false());
      }
      SCM_List *current = l->next;
      SCM *result = scm_bool_false();
      // Evaluate all expressions except the last one
      while (current && current->next) {
        eval_with_env(env, current->data);
        current = current->next;
      }
      // The last expression is in tail position: continue the loop with it
      // rather than recursing, so (begin (f) (loop ...)) does not grow the C
      // stack. Without this, a loop whose recursive call sits inside begin
      // still overflowed at ~10000 iterations even after proper tail calls
      // were added for plain applications.
      if (current) {
        ast = current->data;
        goto entry;
      }
      RETURN_WITH_CONTEXT(result);
      }
      case 18: {
      auto ret = eval_and(env, l, &ast);
      if (ret) {
        RETURN_WITH_CONTEXT(ret);
      }
      goto entry;
      }
      case 22: {
      SCM *result = eval_case(env, l);
      RETURN_WITH_CONTEXT(result);
      }
      case 15: {
      SCM *result = eval_quote(l);
      RETURN_WITH_CONTEXT(result);
      }
      case 19: {
      auto ret = eval_or(env, l, &ast);
      if (ret) {
        RETURN_WITH_CONTEXT(ret);
      }
      goto entry;
      }
      case 14: {
      SCM *result = eval_set(env, l);
      RETURN_WITH_CONTEXT(result);
      }
      case 25: {
      SCM *result = eval_do(env, l);
      RETURN_WITH_CONTEXT(result);
      }
      case 16: {
      SCM *result = eval_quasiquote(env, l);
      RETURN_WITH_CONTEXT(result);
      }
      case 10: {
      ast = expand_letrec(ast);
      goto entry;
      }
      case 26: {
      SCM *result = eval_map(env, l);
      RETURN_WITH_CONTEXT(result);
      }
      case 28: {
      SCM *result = eval_apply(env, l);
      RETURN_WITH_CONTEXT(result);
      }
      case 9: {
      ast = expand_letstar(ast);
      goto entry;
      }
      case 24: {
      SCM *result = eval_for_each(env, l);
      RETURN_WITH_CONTEXT(result);
      }
      case 20: {
      SCM *result = eval_delay(env, l);
      RETURN_WITH_CONTEXT(result);
      }
      case 27: {
      SCM *result = eval_map(env, l);
      RETURN_WITH_CONTEXT(result);
      }
      case 29: {
      SCM *result = eval_call_with_values(env, l);
      RETURN_WITH_CONTEXT(result);
      }
      case 30: {
      SCM *result = eval_dynamic_wind(env, l);
      RETURN_WITH_CONTEXT(result);
      }
      case 2: {
      SCM *result = eval_define_macro(env, l);
      RETURN_WITH_CONTEXT(result);
      }
      case 3: {
      SCM *result = eval_define_module(env, l);
      RETURN_WITH_CONTEXT(result);
      }
      case 4: {
      SCM *result = eval_use_modules(env, l);
      RETURN_WITH_CONTEXT(result);
      }
      case 5: {
      SCM *result = eval_export(env, l);
      RETURN_WITH_CONTEXT(result);
      }
      case 6: {
      SCM *result = eval_re_export(env, l);
      RETURN_WITH_CONTEXT(result);
      }
      case 7: {
      SCM *result = eval_define_public(env, l);
      RETURN_WITH_CONTEXT(result);
      }
      case 11:
      case 12: {
      auto ret = eval_call_cc(env, l, &ast);
      if (ret) {
        RETURN_WITH_CONTEXT(ret);
      }
      goto entry;
      }
      default:
        break;  // not a special form
    }

    {
      // Variable reference: resolve symbol and build call expression
      // (val was already looked up above for macro check)
      if (!val) {
        val = lookup_symbol(env, sym);
      }
      
      // Safety check: validate val before using it
      if (!val) {
        eval_error("symbol '%s' not found", sym->data);
        RETURN_WITH_CONTEXT(nullptr);
      }
      
      // Validate the resolved value before building a list around it.
      //
      // This used to be wrapped in try/catch, which could not fire: reading an
      // enum member out of a struct never throws. The guard that actually
      // matters is the null check -- callers can legitimately store null for
      // an unbound variable, and dereferencing it here would crash. C++
      // exceptions are unusable in this runtime anyway (Scheme's catch/throw
      // is built on longjmp), so this is a plain check.
      bool type_valid = (val != nullptr);
      if (!type_valid) {
        fprintf(stderr, "Error: symbol '%s' resolved to invalid value with type %d (0x%x) at %p\n",
                sym->data, 
                (val ? (int)val->type : -1), 
                (val ? (unsigned int)val->type : 0), 
                (void *)val);
        fprintf(stderr, "  This suggests the symbol lookup returned a corrupted pointer.\n");
        fprintf(stderr, "  Valid type range: %d (NONE) to %d (MODULE)\n", 
                (int)SCM::NONE, (int)SCM::MODULE);
        fflush(stderr);
        eval_error("symbol '%s' resolved to corrupted value", sym->data);
        RETURN_WITH_CONTEXT(nullptr);
      }
      
      // Skip the rebuild for a resolved procedure.
      //
      // make_list + wrap here ran 4M times on a million-iteration loop, once per call and always
      // before the body ran. The AST is deliberately left untouched -- the same expression node
      // is evaluated again on the next iteration and may resolve to a different procedure -- so
      // the resolved value travels in resolved_head instead.
      if (is_proc(val)) {
        resolved_head = val;
        goto call_proc;
      }
      if (is_func(val)) {
        resolved_head = val;
        goto call_func;
      }
      auto new_list = make_list(val);
      new_list->next = l->next;
      ast = wrap(new_list);
      goto entry;
    }
  }
  else if (is_cont(l->data)) {
    SCM *cont_arg = scm_nil();
    if (l->next) {
      cont_arg = eval_with_env(env, l->next->data);
    }
    scm_dynthrow(l->data, cont_arg);
    // scm_dynthrow never returns; keep the compiler satisfied via the
    // single exit path so context restoration cannot be skipped.
    RETURN_WITH_CONTEXT(nullptr);
  }
  else if (is_proc(l->data)) {
    resolved_head = l->data;
  }
call_proc:
  if (resolved_head) {
    auto proc = as<SCM_Procedure>(resolved_head);
    // Compiled code runs in the VM.
    //
    // This branch is the only route into a procedure from the evaluator: it
    // inlines argument binding instead of calling apply_procedure(), so hooking
    // the VM into apply_procedure alone had no effect on recursive code.
    if (proc->bytecode && !proc->has_rest_param) {
      SCM_List *a = l->next;
      SCM_List *argv[16];
      int n = 0;
      bool ok_args = true;
      for (; a; a = a->next) {
        if (!a->data || n >= 16) { ok_args = false; break; }
        argv[n++] = a;
      }
      if (ok_args && n == (int)proc->n_req_args) {
        SCM *vals[16];
        for (int i = 0; i < n; i++) {
          vals[i] = eval_with_env(env, argv[i]->data);
        }
        SCM_Environment *venv = make_env(proc->env);
        SCM_List *param = proc->args;
        for (int i = 0; i < n && param; i++, param = param->next) {
          scm_env_insert(venv, as<SCM_Symbol>(param->data), vals[i], false);
        }
        SCM *vm_result = bytecode_run(proc->bytecode, venv, bytecode_proc_env_override(proc));
        if (vm_result != kBytecodeTooDeep) {
          RETURN_WITH_CONTEXT(vm_result);
        }
        // Too deep for the VM: fall through and run this call interpreted.
        // The interpreter handles deeper recursion than the VM's frame array,
        // so compiled code must not be more limited than interpreted code.
      }
    }
    // Proper tail call: bind the arguments, then re-enter the evaluator at the
    // top of the loop with the body as the new expression, instead of
    // recursing through apply_procedure -> eval_with_list -> eval_with_env.
    //
    // The old path added three C frames per call, so a tail-recursive loop ran
    // out of stack at a few thousand iterations even though the Scheme
    // semantics require constant space. Note the loop below: a body of more
    // than one form evaluates all but the last, then continues with the last.
    SCM_Environment *tail_env = nullptr;
    SCM_List *tail_body = nullptr;
    if (!bind_procedure_args(env, proc, l->next, &tail_env, &tail_body)) {
      RETURN_WITH_CONTEXT(nullptr);
    }
    env = tail_env;
    while (tail_body && tail_body->next) {
      eval_with_env(env, tail_body->data);
      tail_body = tail_body->next;
    }
    if (!tail_body) {
      RETURN_WITH_CONTEXT(scm_none());
    }
    ast = tail_body->data;
    goto entry;
  }
  else if (is_smob(l->data)) {
    SCM_Smob *s = as<SCM_Smob>(l->data);
    SCM_SmobDescriptor *desc = scm_get_smob_descriptor(s->tag);
    
    if (!desc) {
      eval_error("eval: invalid smob type");
      RETURN_WITH_CONTEXT(scm_none());
    }
    
    // Count arguments
    int arg_count = 0;
    SCM_List *arg_list = l->next;
    while (arg_list) {
      arg_count++;
      if (!arg_list->next) break;
      arg_list = arg_list->next;
    }
    
    // Call appropriate apply function
    SCM *result = scm_none();
    if (arg_count == 0 && desc->apply_0) {
      result = desc->apply_0(l->data);
    } else if (arg_count == 1 && desc->apply_1) {
      SCM *arg1 = eval_with_env(env, l->next->data);
      result = desc->apply_1(l->data, arg1);
    } else if (arg_count == 2 && desc->apply_2) {
      SCM *arg1 = eval_with_env(env, l->next->data);
      SCM *arg2 = eval_with_env(env, l->next->next->data);
      result = desc->apply_2(l->data, arg1, arg2);
    } else if (arg_count == 3 && desc->apply_3) {
      SCM *arg1 = eval_with_env(env, l->next->data);
      SCM *arg2 = eval_with_env(env, l->next->next->data);
      SCM *arg3 = eval_with_env(env, l->next->next->next->data);
      result = desc->apply_3(l->data, arg1, arg2, arg3);
    } else {
      eval_error("eval: smob does not support %d arguments", arg_count);
      RETURN_WITH_CONTEXT(scm_none());
    }
    
    RETURN_WITH_CONTEXT(result);
  }
  else if (is_func(l->data)) {
    resolved_head = l->data;
  }
call_func:
  if (resolved_head) {
    auto func = as<SCM_Function>(resolved_head);
    // Compare interned name pointers, not spellings.
    //
    // Every builtin called directly as an operator lands here -- `=` and the
    // other vararg arithmetic builtins included -- and each test was a strcmp
    // against a literal, up to five of them. Symbols are interned, so the name
    // pointer identifies the function. This is the same mistake function.cc had;
    // converting only one of the two sites (round 2) showed no gain because the
    // other was the hot one for this workload.
    static SCM_Symbol *const sym_apply = make_sym("apply");
    static SCM_Symbol *const sym_map = make_sym("map");
    static SCM_Symbol *const sym_map_in_order = make_sym("map-in-order");
    static SCM_Symbol *const sym_call_cc = make_sym("call/cc");
    static SCM_Symbol *const sym_call_cc_long = make_sym("call-with-current-continuation");
    // Special handling for apply: it needs access to environment and handles argument evaluation itself
    if (func->name == sym_apply) {
      // For apply, when called as a function value, arguments are already evaluated
      // We need to pass them to eval_apply, which will handle them correctly
      // l->data is the apply function, l->next contains the already-evaluated arguments
      SCM *result = eval_apply(env, l);
      RETURN_WITH_CONTEXT(result);
    }
    if (func->name == sym_map) {
      // For map, when called as a function value, arguments are already evaluated
      // We need to pass them to eval_map, which will handle them correctly
      // l->data is the map function, l->next contains the already-evaluated arguments
      SCM *result = eval_map(env, l);
      RETURN_WITH_CONTEXT(result);
    }
    if (func->name == sym_map_in_order) {
      // For map-in-order, when called as a function value, arguments are already evaluated
      // We need to pass them to eval_map, which will handle them correctly
      // l->data is the map-in-order function, l->next contains the already-evaluated arguments
      SCM *result = eval_map(env, l);
      RETURN_WITH_CONTEXT(result);
    }
    if (func->name == sym_call_cc || func->name == sym_call_cc_long) {
      // For call-with-current-continuation, when called as a function value, arguments are already evaluated
      // We need to handle it specially, similar to how it's handled as a special form
      // l->data is the call-with-current-continuation function, l->next contains the already-evaluated arguments
      if (!l->next) {
        eval_error("call-with-current-continuation: requires 1 argument (procedure)");
        RETURN_WITH_CONTEXT(nullptr);
      }
      // The argument is already evaluated, so we can use it directly
      // But we need to create a continuation and call the procedure with it
      SCM *proc = l->next->data;
      if (!is_proc(proc) && !is_func(proc)) {
        eval_error("call-with-current-continuation: argument must be a procedure");
        RETURN_WITH_CONTEXT(nullptr);
      }
      // Create continuation and call procedure
      int first;
      auto cont = scm_make_continuation(&first, env);
      if (!first) {
        // Continuation was invoked, return the argument
        RETURN_WITH_CONTEXT(cont);
      }
      // Call procedure with continuation
      SCM_List *cont_list = make_list(cont);
      SCM_List proc_call;
      proc_call.data = proc;
      proc_call.next = cont_list;
      if (is_proc(proc)) {
        SCM *result = apply_procedure(env, as<SCM_Procedure>(proc), cont_list);
        RETURN_WITH_CONTEXT(result);
      } else {
        // For function, evaluate arguments and call
        SCM_List *evaled_args = eval_list_with_env(env, cont_list);
        SCM_List func_call;
        func_call.data = proc;
        func_call.next = evaled_args;
        SCM *result = eval_with_func(as<SCM_Function>(proc), &func_call);
        RETURN_WITH_CONTEXT(result);
      }
    }
    // Fixed-arity builtins read their arguments and return before anything
    // can longjmp, so their arguments can live in a stack array instead of a
    // heap-allocated list. eval_list_with_env() costs one 24-byte cell per
    // argument (~24ns each measured) and this path is taken for every
    // (+ ...), (< ...), cons, car, ... in a loop.
    if (func->n_args >= 0 && func->n_args <= 3) {
      const int arity = func->n_args;
      SCM *argv[3] = {nullptr, nullptr, nullptr};
      SCM_List *args_iter = l->next;
      for (int i = 0; i < arity; i++) {
        if (!args_iter) {
          throw_wrong_number_of_args(func, l->next, nullptr);
        }
        argv[i] = eval_with_env(env, args_iter->data);
        args_iter = args_iter->next;
      }
      if (args_iter) {
        throw_wrong_number_of_args(func, l->next, nullptr);
      }
      SCM *r = nullptr;
      switch (arity) {
      case 0: r = eval_with_func_0(func); break;
      case 1: r = eval_with_func_1(func, argv[0]); break;
      case 2: r = eval_with_func_2(func, argv[0], argv[1]); break;
      default: r = eval_with_func_3(func, argv[0], argv[1], argv[2]); break;
      }
      RETURN_WITH_CONTEXT(r);
    }

    auto func_argl = eval_list_with_env(env, l->next);
    if (debug_enabled) {
      SCM_DEBUG_EVAL(" ");
      printf("before eval args: ");
      print_list(l->next);
      printf("\n");
      printf("after eval args: ");
      print_list(func_argl);
      printf("\n");
    }
    // Call through a stack-local node rather than writing the evaluated
    // arguments back into the AST.
    //
    // This used to be `l->next = func_argl`, which replaced the argument
    // *expressions* in the source tree with their results. Macro expansion can
    // hand the same node to more than one evaluation -- `(twice (set! n ...))`
    // expands to (begin <node> <node>) -- so the second evaluation saw the
    // first one's value instead of the expression, and failed with
    // "not supported expression type". Guile 1.8.8 evaluates that form fine.
    // The AST must stay immutable during evaluation.
    SCM_List func_call;
    func_call.data = l->data; // the boxed function, as before
    func_call.next = func_argl;
    func_call.is_dotted = false;
    SCM *result = eval_with_func(func, &func_call);
    RETURN_WITH_CONTEXT(result);
  }
  else if (is_pair(l->data)) {
    // Nested list: evaluate first element and continue
    auto f = eval_with_env(env, l->data);
    auto new_l = make_list(f);
    new_l->next = l->next;
    ast = wrap(new_l);
    goto entry;
  }
  else if (is_num(l->data) || is_float(l->data) || is_str(l->data) || is_char(l->data) || is_bool(l->data) || is_nil(l->data)) {
    // Self-evaluating values: numbers, strings, characters, booleans, nil
    // If this is a single-element list with a self-evaluating value, return it directly
    if (!l->next) {
      RETURN_WITH_CONTEXT(l->data);
    }
    // Otherwise, this is an error - can't have a list starting with a self-evaluating value
    eval_error("invalid expression: self-evaluating %s in non-tail position",
               get_type_name(l->data->type));
    RETURN_WITH_CONTEXT(nullptr);
  }
  else if (is_macro(l->data)) {
    // Macro object in expression position — expand it
    SCM_Macro *macro = as<SCM_Macro>(l->data);
    SCM *expanded = expand_macro_call(env, macro, l->next, ast);
    ast = expand_macros(env, expanded);
    if (!is_pair(ast)) {
      RETURN_WITH_CONTEXT(ast);
    }
    l = as<SCM_List>(ast);
    if (l && l->data && !is_sym(l->data) && !is_proc(l->data) && !is_func(l->data) && !is_cont(l->data) && !is_pair(l->data) && !l->next) {
      RETURN_WITH_CONTEXT(l->data);
    }
    goto entry;
  }
  else {
    // Enhanced error reporting for unsupported expression types.
    //
    // This block used to be wrapped in fourteen try/catch clauses that were
    // meant to survive a corrupted pointer by catching the resulting fault.
    // They could never fire: dereferencing a bad pointer raises SIGSEGV, not
    // a C++ exception, and reading an enum member out of a struct never
    // throws at all. The guard that does work is the null check, plus
    // consulting the heap bounds before dereferencing anything that came back
    // from an environment lookup (see gc_is_heap_object). The diagnostic
    // output is unchanged; only the mechanism that produced it is.
    SCM *expr = l ? l->data : nullptr;
    const char *type_name = get_type_name(expr ? expr->type : SCM::NONE);
    const char *loc_str = gc_is_heap_object(expr) ? get_source_location_str(expr) : nullptr;
    const char *list_loc_str = nullptr;
    if (l) {
      SCM *list_wrapped = wrap(l);
      list_loc_str = get_source_location_str(list_wrapped);
    }
    if (!loc_str && !list_loc_str && gc_is_heap_object(g_current_eval_context)) {
      loc_str = get_source_location_str(g_current_eval_context);
    }

    fprintf(stderr, "<unknown location>: Error: not supported expression type: %s\n", type_name);
    if (loc_str || list_loc_str) {
      fprintf(stderr, "  Location: %s\n", loc_str ? loc_str : list_loc_str);
    }
    if (expr) {
      fprintf(stderr, "\n  Problematic expression");
      if (loc_str) {
        fprintf(stderr, " (at %s)", loc_str);
      }
      fprintf(stderr, ": ");
      print_ast_to_stderr(expr);
    } else {
      fprintf(stderr, "\n  Expression is null");
    }

    fprintf(stderr, "\n  Full expression");
    if (list_loc_str) {
      fprintf(stderr, " (at %s)", list_loc_str);
    }
    fprintf(stderr, ": ");
    if (l) {
      print_ast_to_stderr(wrap(l));
    } else {
      fprintf(stderr, "<list is null>");
    }

    if (gc_is_heap_object(g_current_eval_context) && g_current_eval_context != expr) {
      const char *ctx_loc = get_source_location_str(g_current_eval_context);
      fprintf(stderr, "\n  While evaluating");
      if (ctx_loc) {
        fprintf(stderr, " (at %s)", ctx_loc);
      }
      fprintf(stderr, ": ");
      print_ast_to_stderr(g_current_eval_context);
    }
    fprintf(stderr, "\n");

    fprintf(stderr, "\n=== Evaluation Call Stack (showing how we got here) ===\n");
    if (g_eval_stack) {
      print_eval_stack();
    } else {
      fprintf(stderr, "Call stack is empty (error occurred at top level)\n");
    }
    fprintf(stderr, "=== End of Call Stack ===\n");

    fprintf(stderr, "\n=== Error Summary ===\n");
    fprintf(stderr, "Error Type: not supported expression type: %s\n", type_name);
    if (loc_str) {
      fprintf(stderr, "Error Location: %s\n", loc_str);
    } else if (list_loc_str) {
      fprintf(stderr, "Error Location: %s\n", list_loc_str);
    } else {
      fprintf(stderr, "Error Location: <unknown> (check call stack above for details)\n");
    }
    fprintf(stderr, "Problematic Expression: ");
    if (expr) {
      print_ast_to_stderr(expr);
    } else {
      fprintf(stderr, "<null>");
    }
    fprintf(stderr, "\n");
    fflush(stderr);

    eval_error("not supported expression type: %s", type_name);
    RETURN_WITH_CONTEXT(nullptr);
  }
}

// Scheme eval function: (eval expr) -> evaluates expr in the current environment
SCM *scm_c_eval(SCM *expr) {
  // Evaluate the expression in the global environment
  return eval_with_env(&g_env, expr);
}

// (eval expr) or (eval expr env).
//
// Guile's eval takes two arguments -- scm_eval (exp, mod_or_state) at libguile/eval.c:5874
// -- and psyntax's top-level-eval-hook relies on that:
//
//   (lambda (x) (eval `(,noexpand ,x) (interaction-environment)))
//
// Without the second argument psyntax cannot install the transformers it produces, which
// is why (sc-expand '(lambda (x) x)) worked on pscm while (sc-expand '(define-syntax ...))
// did not. The environment argument is accepted and ignored: pscm has one global
// environment, which is what interaction-environment returns.
SCM *scm_c_eval_vararg(SCM_List *args) {
  if (!args || is_nil(wrap(args))) {
    eval_error("eval: expected an expression");
    return nullptr;
  }
  if (args->next && !is_nil(wrap(args->next)) && args->next->next && !is_nil(wrap(args->next->next))) {
    eval_error("eval: too many arguments");
    return nullptr;
  }
  SCM *expr = args->data;
  // The "noexpand" marker.
  //
  // psyntax's evaluation hooks call (eval (list "noexpand" x) env) to say "this expression is
  // already fully expanded". Guile's syncase wraps eval to strip the marker before expanding;
  // without that, the hook passes a list beginning with a string to the evaluator, which
  // rejects it:
  //
  //   ERROR: invalid expression: self-evaluating string in non-tail position
  //
  // psyntax defines those hooks itself, so wrapping eval from outside does not reach them --
  // the marker has to be understood here.
  if (is_pair(expr)) {
    SCM_List *l = as<SCM_List>(expr);
    if (l->data && is_str(l->data) && strcmp(as<SCM_String>(l->data)->data, "noexpand") == 0 && l->next) {
      expr = l->next->data;
    }
  }
  return eval_with_env(&g_env, expr);
}

// (interaction-environment) -- the environment eval uses when given one.
SCM *scm_c_interaction_environment(SCM_List *args) {
  (void)args;
  // Environments are not first-class SCM objects in pscm, and eval ignores the argument,
  // so any non-false value stands for "the interaction environment".
  return scm_bool_true();
}

// defined?: Check if a symbol is defined in the current environment or module
// (defined? sym) -> #t if sym is defined, #f otherwise
SCM *scm_c_defined(SCM *sym) {
  if (!is_sym(sym)) {
    eval_error("defined?: expected symbol");
    return nullptr;  // Never reached, but satisfies compiler
  }
  
  SCM_Symbol *symbol = as<SCM_Symbol>(sym);
  
  // 1. Check in lexical environment (search parent environments too)
  SCM_Environment::Entry *entry = scm_env_search_entry(&g_env, symbol, /*search_parent=*/true);
  if (entry) {
    return scm_bool_true();  // Found in environment
  }
  
  // 2. Check in current module
  SCM *current_mod = scm_current_module();
  if (current_mod && is_module(current_mod)) {
    SCM_Module *module = as<SCM_Module>(current_mod);
    SCM *var = module_search_variable(module, symbol);
    if (var) {
      return scm_bool_true();  // Found in module (value can be #f, but it's still defined)
    }
  }
  
  return scm_bool_false();  // Not found
}

void init_eval() {
  // scm_define_function ignores its optional count, so a vararg builtin dispatches arity:
  // one argument evaluates in the global environment, two accept and ignore the second.
  scm_define_vararg_function("eval", scm_c_eval_vararg);
  scm_define_vararg_function("interaction-environment", scm_c_interaction_environment);
  scm_define_function("defined?", 1, 0, 0, scm_c_defined);
}
