#include "pscm.h"
#include "runtime.h"
#include "eval.h"
#include "bytecode.h"
#include <cstdlib>

SCM *eval_define(SCM_Environment *env, SCM_List *l) {
  if (l->next && is_sym(l->next->data)) {
    // Define variable: (define var value)
    SCM_Symbol *varname = as<SCM_Symbol>(l->next->data);
    SCM_DEBUG_EVAL("define variable %s\n", varname->data);
    if (!l->next->next) {
      eval_error("define: missing value for variable %s", varname->data);
      return nullptr;
    }
    auto val = eval_with_env(env, l->next->next->data);
    assert(val);
    if (is_proc(val)) {
      auto proc = as<SCM_Procedure>(val);
      if (proc->name == nullptr) {
        proc->name = varname;
        SCM_DEBUG_EVAL("define proc from lambda\n");
      }
    }
    // A macro object made by procedure->memoizing-macro has no name of its own -- the
    // constructor only sees a procedure -- but a type-2 transformer has to be handed the call
    // with its head still a symbol, so record it when the macro is bound.
    if (is_macro(val)) {
      auto macro = as<SCM_Macro>(val);
      if (macro->name == nullptr) {
        macro->name = varname;
      }
    }
    // If we're in a nested environment (lambda/let), define in environment
    // Otherwise, if current module exists, define in module
    // This ensures define creates local bindings in let/lambda contexts
    if (env->parent) {
      // Check if this is a module environment (env->module from scm_resolve_module)
      if (env->module) {
        scm_c_hash_set_eq(wrap(env->module->obarray), wrap(varname), val);
      } else {
        // We're in a nested environment (lambda/let), create local binding
        scm_env_insert(env, varname, val, /*search_parent=*/false);
      }
      } else {
        // Top-level: check if symbol exists in global environment
        // If it exists, update it; otherwise define in module or environment
        auto global_entry = scm_env_search_entry(&g_env, varname, /*search_parent=*/false);
        if (global_entry) {
          // Symbol exists in global environment, update it
          global_entry->value = val;
        } else {
          // Symbol doesn't exist in global environment
          // Check if current module exists, define in module
          SCM *current_mod = scm_current_module();
          if (current_mod && is_module(current_mod)) {
            SCM_Module *module = as<SCM_Module>(current_mod);
            // Create binding in module's obarray
            module_bind(module, varname, val);
          } else {
            // Otherwise define in environment
            scm_env_insert(env, varname, val, /*search_parent=*/false);
          }
        }
      }
    return scm_none();
  }
  // Define procedure: (define (name args...) body...)
  // Handle curried form: (define ((name args1...) args2...) body...)
  SCM_DEBUG_EVAL("define a procedure");
  
  // Handle curried form: (define ((name args1...) args2...) body...)
  // Convert to: (define name (lambda (args1...) (lambda (args2...) body...)))
  SCM *key = l->next->data;
  SCM_List *val_list = l->next->next;
  
  while (is_pair(key) && !is_sym(key)) {
    // key is a list, extract proc_name and proc_args
    SCM_List *key_list = as<SCM_List>(key);
    SCM *proc_name = key_list->data;
    SCM_List *proc_args = key_list->next;
    
    // Create lambda: (lambda proc_args val)
    // First, create the lambda symbol
    SCM_Symbol *lambda_sym = make_sym("lambda");
    
    // Create lambda list: (lambda proc_args . val_list)
    // The structure should be: (lambda . (proc_args . val_list))
    SCM_List *lambda_list = make_list(wrap(lambda_sym));
    
    // proc_args is already a list structure, so we can use it directly
    // But we need to make sure it's wrapped properly
    SCM *proc_args_wrapped = proc_args ? wrap(proc_args) : scm_nil();
    SCM_List *lambda_args_list = make_list(proc_args_wrapped);
    
    // Link lambda to args
    lambda_list->next = lambda_args_list;
    
    // Link args to body (val_list)
    SCM_List *lambda_body_tail = lambda_args_list;
    while (lambda_body_tail->next) {
      lambda_body_tail = lambda_body_tail->next;
    }
    // Copy val_list to lambda body
    if (val_list) {
      lambda_body_tail->next = val_list;
    }
    
    // Wrap lambda in a list for val: (lambda_list)
    SCM_List *new_val_list = make_list(wrap(lambda_list));
    val_list = new_val_list;
    key = proc_name;
  }
  
  if (!is_sym(key)) {
    // Regular define: (define (name args...) body...)
    SCM_List *proc_sig = as<SCM_List>(l->next->data);
    if (!is_sym(proc_sig->data)) {
      eval_error("not supported define form");
      return nullptr;
    }
    SCM_Symbol *proc_name = as<SCM_Symbol>(proc_sig->data);
    SCM_DEBUG_EVAL(" %s with params ", proc_name->data);
    if (debug_enabled) {
      printf("(");
      if (proc_sig->next) {
        print_ast(proc_sig->next->data);
      }
      printf(")\n");
    }
    auto proc = make_proc(proc_name, proc_sig->next, l->next->next, env);
    SCM *ret = wrap(proc);
    // If current module exists, define in module
    SCM *current_mod = scm_current_module();
    if (current_mod && is_module(current_mod)) {
      SCM_Module *module = as<SCM_Module>(current_mod);
      module_bind(module, proc_name, ret);
    } else {
      scm_env_insert(env, proc_name, ret, /*search_parent=*/false);
    }
    return ret;
  }
  
  SCM_Symbol *proc_name = as<SCM_Symbol>(key);
  SCM_DEBUG_EVAL(" %s with params ", proc_name->data);
  if (debug_enabled) {
    printf("(");
    printf(")\n");
  }
  
  // Evaluate the lambda expression
  // val_list->data should be a wrapped list (lambda ...)
  // We need to unwrap it to get the actual list structure
  SCM *lambda_wrapped = val_list->data;
  if (is_pair(lambda_wrapped)) {
    // Unwrap to get the actual list
    SCM_List *lambda_list = as<SCM_List>(lambda_wrapped);
    // Now evaluate it as a lambda expression
    // Create a dummy list with lambda as first element
    SCM_List *dummy_lambda_call = make_list(lambda_list->data);
    dummy_lambda_call->next = lambda_list->next;
    SCM *val = eval_lambda(env, dummy_lambda_call);
    assert(val);
    if (is_proc(val)) {
      auto proc = as<SCM_Procedure>(val);
      if (proc->name == nullptr) {
        proc->name = proc_name;
        SCM_DEBUG_EVAL("define proc from lambda\n");
      }
    }
    // Replace an existing binding first, wherever it lives.
    //
    // (define (car x) ...) must replace the builtin, as it does in Guile. Writing
    // only to the module obarray left g_env holding the builtin, and lookups
    // resolve g_env before the module, so the redefinition was invisible:
    // (define (car x) 'mine) followed by (car '(1 2)) still returned 1.
    SCM_Environment::Entry *rebound =
        scm_env_search_entry(&g_env, proc_name, /*search_parent=*/false);
    if (!rebound) {
      rebound = scm_env_search_entry(env, proc_name, /*search_parent=*/false);
    }
    if (!rebound) {
      // A name defined earlier lives in the current module's obarray rather than in
      // g_env, so look it up there too before creating a fresh binding: replacing
      // the obarray entry is what makes a redefinition visible, and the old
      // procedure's cached bytecode has to be dropped with it.
      SCM *cm = scm_current_module();
      if (cm && is_module(cm)) {
        SCM_Module *m = as<SCM_Module>(cm);
        SCM_Module *owner = module_find_variable_module(m, proc_name);
        if (owner) {
          SCM *existing = module_search_variable(owner, proc_name);
          if (existing && is_proc(existing) && as<SCM_Procedure>(existing) != as<SCM_Procedure>(val)) {
            as<SCM_Procedure>(existing)->bytecode = nullptr;
          }
          module_bind(owner, proc_name, val);
          rebound = nullptr;
        }
      }
    }
    if (rebound) {
      // A call site compiled against the old procedure caches its BytecodeFunction,
      // so replacing the binding is not enough: compiled callers keep jumping into
      // the old body. Clearing the old procedure's `bytecode` makes those call
      // sites see a callee whose proc no longer owns the cached function, and they
      // fall back to resolving the name.
      if (is_proc(rebound->value) && as<SCM_Procedure>(rebound->value) != as<SCM_Procedure>(val)) {
        as<SCM_Procedure>(rebound->value)->bytecode = nullptr;
      }
      rebound->value = val;
    } else {
      SCM *current_mod = scm_current_module();
      if (current_mod && is_module(current_mod)) {
        SCM_Module *module = as<SCM_Module>(current_mod);
        module_bind(module, proc_name, val);
      } else {
        scm_env_insert(env, proc_name, val, /*search_parent=*/false);
      }
    }
    // Compile after the name is bound: a self call is resolved by looking the
    // name up, so it must be visible first. A body the compiler cannot handle
    // leaves bytecode null and the procedure stays interpreted.
    // PSCM_NO_BYTECODE forces the interpreter, so a test suite can be run both
    // ways and the outputs compared.
    if (is_proc(val) && getenv("PSCM_NO_BYTECODE") == nullptr) {
      pscm_try_compile(as<SCM_Procedure>(val));
    }
    return scm_none();
  } else {
    // Should not happen, but handle it
    eval_error("invalid lambda expression in define");
    return nullptr;
  }
}

