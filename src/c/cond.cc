#include "pscm.h"
#include "runtime.h"
#include "eval.h"

// Helper function to check if a symbol is literal (not bound in environment)
// Similar to Guile's literal_p function
static bool is_literal(SCM_Environment *env, SCM_Symbol *sym) {
  return scm_env_exist(env, sym) == nullptr;
}

// Helper function for cond special form

// Evaluate a cond clause body in tail position.
//
// Rather than recursing through eval_with_list(), hand the last form back to
// the caller, which continues its evaluation loop. Without this, a recursive
// call sitting inside cond still consumed C stack:
// (define (loop n) (cond ((= n 0) 'done) (else (loop (- n 1))))) crashed.
static SCM *tail_eval_body(SCM_Environment *env, SCM_List *body, SCM **ast) {
  if (!body) {
    return scm_none();
  }
  while (body->next) {
    eval_with_env(env, body->data);
    body = body->next;
  }
  *ast = body->data;
  return nullptr;  // caller loops
}

SCM *eval_cond(SCM_Environment *env, SCM_List *l, SCM **ast) {
  assert(l->next);
  for (auto it = l->next; it; it = it->next) {
    auto clause = as<SCM_List>(it->data);
    if (debug_enabled) {
      SCM_DEBUG_EVAL("eval cond clause ");
      print_list(clause);
      printf("\n");
    }
    if (is_sym_val(clause->data, "else")) {
      return tail_eval_body(env, clause->next, ast);
    }
    auto pred = eval_with_env(env, clause->data);
    // In Scheme, only #f is falsy, everything else is truthy
    if (is_falsy(pred)) {
      continue;
    }
    if (!clause->next) {
      return scm_bool_true();
    }
    // Check for => syntax BEFORE evaluating clause->next->data
    // Similar to Guile's approach: check if => is a literal (not bound)
    // This allows => to be bound to a value and still work as cond syntax
    if (is_sym(clause->next->data) && is_sym_val(clause->next->data, "=>")) {
      SCM_Symbol *arrow_sym = as<SCM_Symbol>(clause->next->data);
      // Check if => is literal (not bound in environment), similar to Guile's literal_p
      if (is_literal(env, arrow_sym)) {
        assert(clause->next->next);
        // First evaluate the procedure (clause->next->next->data) to get the actual procedure
        // Then call it with pred as argument
        // Build: (proc (quote pred))
        // Note: eval_with_env will handle quote expressions and return the quoted value
        // If the result is a symbol, we need to look it up in the environment to get the procedure
        SCM *proc = eval_with_env(env, clause->next->next->data);
        // If proc is a symbol (from quote), look it up in the environment
        // This handles the case where 'ok is evaluated to symbol ok, then we look up ok
        // But if the symbol is not found, it means we're trying to use a quoted symbol as a procedure
        // In that case, we should just return the symbol itself (not call it)
        if (is_sym(proc)) {
          SCM *val = scm_env_exist(env, as<SCM_Symbol>(proc));
          if (val) {
            proc = val;
          } else {
            // Symbol not found in environment - this means 'ok was just a quoted symbol
            // Return the symbol itself (not as a procedure call)
            return proc;
          }
        }
        *ast = scm_list2(proc, scm_list2(scm_sym_quote(), pred));
        return nullptr; // Signal to continue evaluation
      }
      // If => is bound to a value, treat it as a regular expression (not => syntax)
      // Fall through to normal evaluation
    }
    // Normal clause: evaluate the expressions in sequence
    return tail_eval_body(env, clause->next, ast);
  }
  return scm_none();
}

