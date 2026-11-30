#include "pscm.h"
#include "runtime.h"
#include "eval.h"

// Helper function to expand a macro call
SCM *expand_macro_call(SCM_Environment *env, SCM_Macro *macro, SCM_List *args, SCM *original_call) {
  // A memoizing macro -- procedure->memoizing-macro -- takes the whole expression and an
  // environment, and returns the code to run in its place. That is Guile's SCM_MACRO_TYPE 2
  // protocol (libguile/eval.c:691), which is what psyntax installs its expanders through.
  //
  // define-macro's type 0 binds the call's arguments to the transformer's parameters instead,
  // which is why the two need separate paths: a type-2 transformer must see the call as a
  // list, not its arguments one by one.
  if (macro->type == 2) {
    // Pass the call as (name arg ...), with the head still a symbol.
    //
    // Guile hands a type-2 transformer the expression the reader produced, and defmacro does
    // (apply f (cdr exp)). original_call is that expression when it has not been rewritten
    // yet; expand_macro_call is called both before and after the head is replaced, so check
    // the head and rebuild it from the macro's name when it is no longer a symbol.
    SCM *call = original_call;
    if (!call || !is_pair(call) || !is_sym(as<SCM_List>(call)->data)) {
      SCM_List rebuilt;
      rebuilt.data = macro->name ? wrap(macro->name) : scm_nil();
      rebuilt.next = args;
      rebuilt.is_dotted = false;
      call = wrap(&rebuilt);
      SCM_List call_args[2];
      call_args[0].data = call;
      call_args[0].next = &call_args[1];
      call_args[0].is_dotted = false;
      call_args[1].data = scm_bool_true();  // environments are not first-class here
      call_args[1].next = nullptr;
      call_args[1].is_dotted = false;
      return apply_procedure_with_values(macro->env, macro->transformer, &call_args[0]);
    }
    SCM_List call_args[2];
    call_args[0].data = call;
    call_args[0].next = &call_args[1];
    call_args[0].is_dotted = false;
    call_args[1].data = scm_bool_true();
    call_args[1].next = nullptr;
    call_args[1].is_dotted = false;
    return apply_procedure_with_values(macro->env, macro->transformer, &call_args[0]);
  }

  // Create macro environment (use macro's definition environment)
  SCM_Environment *macro_env = make_env(macro->env);

  // Bind macro arguments (pass syntax objects directly, without evaluation)
  SCM_List *macro_args = macro->transformer->args;
  SCM_List *actual_args = args;
  
  // Check if the last parameter is a rest parameter (dotted pair: (a b . c) or (. rest))
  // Similar to apply_procedure, we need to handle rest parameters specially
  bool has_rest_param = false;
  SCM_Symbol *rest_param_sym = nullptr;
  SCM_List *penultimate_param = nullptr;
  bool only_rest_param = false;  // True if the only parameter is a rest parameter
  if (macro_args) {
    // Check if the last parameter is a rest parameter by checking is_dotted flag
    SCM_List *last_param = macro_args;
    SCM_List *penultimate = nullptr;
    while (last_param->next) {
      penultimate = last_param;
      last_param = last_param->next;
    }
    
    // Check if last parameter is marked as dotted (rest parameter)
    if (last_param->is_dotted && is_sym(last_param->data)) {
      has_rest_param = true;
      rest_param_sym = as<SCM_Symbol>(last_param->data);
      penultimate_param = penultimate;
      only_rest_param = (penultimate == nullptr);  // Only rest param if no penultimate
    }
  }
  
  // Bind regular parameters
  SCM_List *current_param = macro_args;
  
  // Special case: only rest parameter (e.g., (define-macro (test . args) ...))
  if (only_rest_param) {
    // Bind all arguments to the rest parameter (as syntax objects, not evaluated)
    SCM_List rest_args_dummy = make_list_dummy();
    SCM_List *rest_args_tail = &rest_args_dummy;
    while (actual_args) {
      // Pass the argument as-is (syntax object), not evaluated
      SCM_List *node = make_list(actual_args->data);
      rest_args_tail->next = node;
      rest_args_tail = node;
      actual_args = actual_args->next;
    }
    SCM *rest_args = rest_args_dummy.next ? wrap(rest_args_dummy.next) : scm_nil();
    scm_env_insert(macro_env, rest_param_sym, rest_args, /*search_parent=*/false);
    if (debug_enabled) {
      SCM_DEBUG_EVAL("bind macro rest arg ");
      printf("%s to ", rest_param_sym->data);
      print_ast(rest_args);
      printf("\n");
    }
  } else {
    // Bind regular parameters and handle rest parameter if present
    while (actual_args && current_param) {
      // Check if this is the penultimate parameter before rest parameter
      if (has_rest_param && current_param == penultimate_param) {
        // Bind the penultimate parameter
        assert(is_sym(current_param->data));
        auto param_sym = as<SCM_Symbol>(current_param->data);
        // Pass the argument as-is (syntax object), not evaluated
        scm_env_insert(macro_env, param_sym, actual_args->data, /*search_parent=*/false);
        if (debug_enabled) {
          SCM_DEBUG_EVAL("bind macro arg ");
          printf("%s to ", param_sym->data);
          print_ast(actual_args->data);
          printf("\n");
        }
        actual_args = actual_args->next;
        current_param = current_param->next;
        
        // Now bind all remaining arguments to the rest parameter
        SCM_List rest_args_dummy = make_list_dummy();
        SCM_List *rest_args_tail = &rest_args_dummy;
        while (actual_args) {
          // Pass the argument as-is (syntax object), not evaluated
          SCM_List *node = make_list(actual_args->data);
          rest_args_tail->next = node;
          rest_args_tail = node;
          actual_args = actual_args->next;
        }
        SCM *rest_args = rest_args_dummy.next ? wrap(rest_args_dummy.next) : scm_nil();
        scm_env_insert(macro_env, rest_param_sym, rest_args, /*search_parent=*/false);
        if (debug_enabled) {
          SCM_DEBUG_EVAL("bind macro rest arg ");
          printf("%s to ", rest_param_sym->data);
          print_ast(rest_args);
          printf("\n");
        }
        break;
      }
      
      if (!is_sym(current_param->data)) {
        fprintf(stderr, "\nError binding macro parameter");
        if (macro->name) {
          fprintf(stderr, " in macro '%s'", macro->name->data);
        }
        fprintf(stderr, "\n  Expected a symbol, got: ");
        print_ast(current_param->data);
        fprintf(stderr, "\n  Parameter list: ");
        print_ast(wrap(macro->transformer->args));
        fprintf(stderr, "\n");
        fflush(stderr);
        eval_error("macro: malformed parameter in lambda list (expected symbol)");
        return nullptr;
      }
      auto param_sym = as<SCM_Symbol>(current_param->data);
      // Pass the argument as-is (syntax object), not evaluated
      scm_env_insert(macro_env, param_sym, actual_args->data, /*search_parent=*/false);
      if (debug_enabled) {
        SCM_DEBUG_EVAL("bind macro arg ");
        printf("%s to ", param_sym->data);
        print_ast(actual_args->data);
        printf("\n");
      }
      actual_args = actual_args->next;
      current_param = current_param->next;
    }
  }
  
  // Check for argument mismatch (only if no rest parameter)
  if (!has_rest_param && (actual_args || current_param)) {
    report_arg_mismatch(macro->transformer->args, args, "Macro", original_call, macro->name);
    return nullptr;
  }

  // Call the macro transformer (evaluate in macro environment).
  // The transformer's proc->env was set to a module-aware environment
  // by make_proc, so module-private variables are found through the
  // normal environment parent chain during eval_with_list.
  SCM *expanded = eval_with_list(macro_env, macro->transformer->body);

  // Basic safety check: expanded should not be null
  if (!expanded) {
    eval_error("macro expansion returned null");
    return nullptr;
  }

  // Copy source location from original macro call to expanded result
  // This ensures errors in macro-expanded code point to the original macro call location
  if (original_call && expanded) {
    // First, try to copy recursively to preserve structure
    copy_source_location_recursive(expanded, original_call);
    // Also ensure the top-level node has source location
    if (!expanded->source_loc && original_call->source_loc) {
      copy_source_location(expanded, original_call);
    }
  }

  if (debug_enabled) {
    SCM_DEBUG_EVAL("macro expanded to ");
    print_ast(expanded);
    printf("\n");
  }

  return expanded;
}

// Helper function to expand macros in an expression
SCM *expand_macros(SCM_Environment *env, SCM *ast) {
  // Basic safety check: null check
  if (!ast) {
    return ast;
  }
  
  if (!is_pair(ast)) {
    return ast; // Atoms don't need expansion
  }

  SCM_List *l = as<SCM_List>(ast);
  if (!l || !l->data) {
    return ast;
  }

  // Check if this is a macro call
  if (is_sym(l->data)) {
    SCM_Symbol *sym = as<SCM_Symbol>(l->data);
    SCM *val = scm_env_exist(env, sym);

    if (val && is_macro(val)) {
      // Found a macro, expand it
      SCM_Macro *macro = as<SCM_Macro>(val);
      SCM *expanded = expand_macro_call(env, macro, l->next, ast);
      
      // Basic safety check: if expansion failed, return original
      if (!expanded) {
        return ast;
      }
      
      // Recursively expand the result
      return expand_macros(env, expanded);
    }
  }

  // Recursively expand each element in the list
  SCM_List dummy = make_list_dummy();
  SCM_List *tail = &dummy;
  SCM_List *current = l;

  while (current) {
    if (!current->data) {
      // Skip null data
      current = current->next;
      continue;
    }
    
    SCM *expanded = expand_macros(env, current->data);
    
    // Basic safety check: if expansion returned null, skip this element
    if (!expanded) {
      current = current->next;
      continue;
    }
    
    SCM_List *node = make_list(expanded);
    // Preserve dotted-pair structure: copy is_dotted flag from original node.
    // This is critical for forms like (lambda (x y . z) ...) where the
    // parameter list is represented using the is_dotted flag on the cdr node.
    node->is_dotted = current->is_dotted;
    tail->next = node;
    tail = node;
    current = current->next;
  }

  if (dummy.next) {
    SCM *scm = wrap((SCM_List *)dummy.next);
    scm->source_loc = nullptr;  // Initialize to nullptr
    // Copy source location from original list
    copy_source_location(scm, ast);
    return scm;
  }
  SCM *result = scm_nil();
  copy_source_location(result, ast);
  return result;
}

// Helper function for define-macro special form
SCM *eval_define_macro(SCM_Environment *env, SCM_List *l) {
  if (!l->next) {
    eval_error("define-macro: missing arguments");
  }

  if (is_sym(l->next->data)) {
    // (define-macro name transformer)
    SCM_Symbol *name = as<SCM_Symbol>(l->next->data);
    if (!l->next->next) {
      eval_error("define-macro: missing transformer");
    }
    SCM *transformer = eval_with_env(env, l->next->next->data);

    if (!is_proc(transformer)) {
      eval_error("define-macro: transformer must be a procedure");
    }

    SCM_Macro *macro = gc_new<SCM_Macro>(GC_MACRO);
    macro->name = name;
    macro->transformer = as<SCM_Procedure>(transformer);
    macro->env = env;

    SCM *macro_scm = wrap(macro);
    pscm_note_macro_defined();

    // Module-aware insertion: check module first (module-aware env has
    // a parent chain, so env->parent alone doesn't distinguish module
    // scope from lambda scope).
    SCM *current_mod = scm_current_module();
    if (current_mod && is_module(current_mod) && current_mod != g_root_module) {
      SCM_Module *module = as<SCM_Module>(current_mod);
      module_bind(module, name, macro_scm);
    } else if (env->parent) {
      scm_env_insert(env, name, macro_scm);
    } else {
      auto global_entry = scm_env_search_entry(&g_env, name, /*search_parent=*/false);
      if (global_entry) {
        global_entry->value = macro_scm;
      } else {
        scm_env_insert(env, name, macro_scm);
      }
    }

    if (debug_enabled) {
      SCM_DEBUG_EVAL("define-macro ");
      printf("%s\n", name->data);
    }

    return scm_none();
  }

  // (define-macro (name args...) body...)
  if (!is_pair(l->next->data)) {
    eval_error("define-macro: invalid macro definition");
  }
  SCM_List *proc_sig = as<SCM_List>(l->next->data);
  if (!is_sym(proc_sig->data)) {
    eval_error("define-macro: macro name must be a symbol");
  }
  SCM_Symbol *name = as<SCM_Symbol>(proc_sig->data);

  // proc_sig->next is the parameter list as the reader produced it, already
  // carrying the is_dotted marker for a rest parameter. It must be passed
  // through untouched.
  //
  // This used to force is_dotted on whenever the list was a single symbol,
  // intending to accept `(define-macro (name . args) ...)`. But `(name args)`
  // and `(name . args)` collapse to the same shape here -- one node holding a
  // symbol -- and the reader has already distinguished them via is_dotted.
  // Overriding it turned every one-parameter macro into a rest-argument macro,
  // so `,e` spliced in a list wrapping the argument and
  // `(twice (set! n (+ n 1)))` expanded to (begin ((set! ...)) ((set! ...))).
  SCM_List *args_list = proc_sig->next;

  SCM_Procedure *transformer = make_proc(name, args_list, l->next->next, env);

  SCM_Macro *macro = gc_new<SCM_Macro>(GC_MACRO);
  macro->name = name;
  macro->transformer = transformer;
  macro->env = env;

  SCM *macro_scm = wrap(macro);
  pscm_note_macro_defined();

  // Module-aware insertion: check module first
  SCM *current_mod = scm_current_module();
  if (current_mod && is_module(current_mod) && current_mod != g_root_module) {
    SCM_Module *module = as<SCM_Module>(current_mod);
    module_bind(module, name, macro_scm);
  } else if (env->parent) {
    scm_env_insert(env, name, macro_scm);
  } else {
    auto global_entry = scm_env_search_entry(&g_env, name, /*search_parent=*/false);
    if (global_entry) {
      global_entry->value = macro_scm;
    } else {
      scm_env_insert(env, name, macro_scm);
    }
  }

  if (debug_enabled) {
    SCM_DEBUG_EVAL("define-macro ");
    printf("%s\n", name->data);
  }

  return scm_none();
}

// macroexpand-1: Expand macro once (if it's a macro call)
// Similar to Guile 1.8's macroexpand-1
// Usage: (macroexpand-1 expr)
SCM *scm_c_macroexpand_1(SCM *expr) {
  if (!is_pair(expr)) {
    return expr;  // Atoms don't need expansion
  }
  
  SCM_List *l = as<SCM_List>(expr);
  if (!l || !l->data) {
    return expr;
  }
  
  // Check if first element is a symbol (potential macro name)
  if (is_sym(l->data)) {
    SCM_Symbol *sym = as<SCM_Symbol>(l->data);
    
    // Search for macro in current environment
    // Use scm_env_search to search in lexical environment, modules, and global
    SCM *val = scm_env_search(&g_env, sym);
    
    if (val && is_macro(val)) {
      // Found a macro, expand it once
      SCM_Macro *macro = as<SCM_Macro>(val);
      SCM *expanded = expand_macro_call(&g_env, macro, l->next, expr);
      
      if (!expanded) {
        return expr;  // Expansion failed, return original
      }
      
      return expanded;  // Return expanded form (only one level)
    }
  }
  
  // Not a macro call, return as-is
  return expr;
}

// macroexpand: Recursively expand macros until no more macros
// Similar to Guile 1.8's macroexpand
// Usage: (macroexpand expr)
SCM *scm_c_macroexpand(SCM *expr) {
  SCM *current = expr;
  SCM *expanded = scm_c_macroexpand_1(current);
  
  // Keep expanding until no change (no more macros to expand)
  while (expanded != current) {
    current = expanded;
    expanded = scm_c_macroexpand_1(current);
  }
  
  return expanded;
}

// (procedure->memoizing-macro code) -- Guile's macro constructor, libguile/macros.c:103.
//
// Returns a macro object whose transformer is called as (code expression environment) and
// whose return value replaces the call. That is a different calling convention from
// define-macro's, which binds the call's arguments to the transformer's parameters.
//
// psyntax installs its expanders through this form (install-global-transformer -> global-extend
// -> a macro value), so before this existed pscm could not host Guile's macro system except
// through syncase's eval wrapper.
SCM *scm_c_procedure_to_memoizing_macro(SCM *code) {
  if (!is_proc(code)) {
    eval_error("procedure->memoizing-macro: expected a procedure");
    return nullptr;
  }
  SCM_Macro *macro = gc_new<SCM_Macro>(GC_MACRO);
  macro->name = nullptr;
  macro->transformer = as<SCM_Procedure>(code);
  macro->env = &g_env;
  macro->type = 2;
  return wrap(macro);
}

void init_macro() {
  scm_define_function("macroexpand-1", 1, 0, 0, scm_c_macroexpand_1);
  scm_define_function("macroexpand", 1, 0, 0, scm_c_macroexpand);
  scm_define_function("procedure->memoizing-macro", 1, 0, 0, scm_c_procedure_to_memoizing_macro);
}

