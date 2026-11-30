#include "pscm.h"
#include "runtime.h"
#include "eval.h"

// Apply procedure with already-evaluated arguments (values)
// This is used by catch/throw handlers, where arguments are already evaluated
SCM *apply_procedure_with_values(SCM_Environment *env, SCM_Procedure *proc, SCM_List *args) {
  auto proc_env = make_env(proc->env);
  auto args_l = proc->args;
  // args are ALREADY evaluated, so we don't call eval_with_env on them
  
  // Check if the last parameter is a rest parameter (dotted pair: (a b . c))
  bool has_rest_param = false;
  SCM_Symbol *rest_param_sym = nullptr;
  SCM_List *penultimate_param = nullptr;
  bool only_rest_param = false;
  if (args_l) {
    SCM_List *last_param = args_l;
    SCM_List *penultimate = nullptr;
    while (last_param->next) {
      penultimate = last_param;
      last_param = last_param->next;
    }
    
    if (last_param->is_dotted && is_sym(last_param->data)) {
      has_rest_param = true;
      rest_param_sym = as<SCM_Symbol>(last_param->data);
      penultimate_param = penultimate;
      only_rest_param = (penultimate == nullptr);
    }
  }
  
  // Bind regular parameters
  SCM_List *current_param = args_l;
  SCM_List *args_iter = args;
  
  // Special case: only rest parameter (e.g., (values . things))
  if (only_rest_param) {
    // Bind all arguments to the rest parameter (args are already evaluated)
    SCM *rest_val = args_iter ? wrap(args_iter) : scm_nil();
    scm_env_insert(proc_env, rest_param_sym, rest_val, /*search_parent=*/false);
    
    // Execute procedure body
    auto body = proc->body;
    return eval_with_list(proc_env, body);
  }
  
  // Bind regular parameters (not rest parameter)
  while (current_param && current_param != penultimate_param && !only_rest_param) {
    if (!is_sym(current_param->data)) {
      eval_error("procedure parameter must be a symbol");
    }
    SCM_Symbol *param_sym = as<SCM_Symbol>(current_param->data);
    
    if (!args_iter) {
      eval_error("procedure called with too few arguments");
    }
    
    // args_iter->data is already evaluated
    scm_env_insert(proc_env, param_sym, args_iter->data, /*search_parent=*/false);
    
    current_param = current_param->next;
    args_iter = args_iter->next;
  }
  
  // Handle penultimate parameter before rest (e.g., for (key . args), bind key)
  if (has_rest_param && penultimate_param && !only_rest_param) {
    if (!is_sym(penultimate_param->data)) {
      eval_error("procedure parameter must be a symbol");
    }
    SCM_Symbol *param_sym = as<SCM_Symbol>(penultimate_param->data);
    
    if (!args_iter) {
      eval_error("procedure called with too few arguments");
    }
    
    // args_iter->data is already evaluated
    scm_env_insert(proc_env, param_sym, args_iter->data, /*search_parent=*/false);
    args_iter = args_iter->next;
  }
  
  // Bind rest parameter if present
  if (has_rest_param) {
    // Collect remaining arguments into a list (they are already evaluated)
    SCM *rest_val = args_iter ? wrap(args_iter) : scm_nil();
    scm_env_insert(proc_env, rest_param_sym, rest_val, /*search_parent=*/false);
  } else {
    // No rest parameter - check for too many arguments
    if (args_iter) {
      eval_error("procedure called with too many arguments");
    }
  }
  
  // Execute procedure body
  auto body = proc->body;
  return eval_with_list(proc_env, body);
}

// Helper function to apply procedure with arguments
// Bind the arguments of `proc` into a fresh environment and hand back the body
// to evaluate, without evaluating it here.
//
// Splitting this out is what makes proper tail calls possible: the caller can
// loop back to the top of eval_with_env() instead of recursing through
// apply_procedure -> eval_with_list -> eval_with_env, which grew the C stack by
// three frames per call. Measured before this change: a tail-recursive loop
// overflowed the stack somewhere between 5000 and 7000 iterations, while
// Guile 1.8.8 runs the same loop 100000 times.
//
// Returns false when the call is malformed (arity/parameter errors, which have
// already been reported); *out_env and *out_body are otherwise set.
bool bind_procedure_args(SCM_Environment *env, SCM_Procedure *proc, SCM_List *args,
                         SCM_Environment **out_env, SCM_List **out_body) {
  auto proc_env = make_env(proc->env);
  auto args_l = proc->args;
  // Save original args for error reporting - create a copy of the list structure
  // (we only need the structure, not the values, for error reporting)
  SCM_List *original_args = args; // Save original args pointer for error reporting
  SCM_List *args_iter = args;     // Use separate iterator for the loop
  
  // Check if the last parameter is a rest parameter (dotted pair: (a b . c))
  // For (a b), the structure is: (a . (b . nil))
  // For (a b . rest), the structure is: (a . (b . (rest . nil)))
  // For (. rest), the structure is: (rest . nil) with is_dotted = true
  // The difference: in (a b . rest), we have 3 nodes, and the last node's data is the rest symbol
  // In (a b), we have 2 nodes, and the last node's data is b (not a rest symbol)
  // In (. rest), we have 1 node, and it has is_dotted = true
  // Parameter shape was computed once in make_proc(); re-deriving it here by
  // walking the parameter list on every call was pure repetition.
  const bool has_rest_param = proc->has_rest_param;
  SCM_Symbol *rest_param_sym = proc->rest_param;
  const bool only_rest_param = has_rest_param && proc->n_req_args == 0;
  // The node *before* the rest parameter, used to stop the fixed-parameter
  // loop. Walked once here only when a rest parameter is present.
  SCM_List *penultimate_param = nullptr;
  if (has_rest_param && proc->n_req_args > 0) {
    penultimate_param = args_l;
    for (int i = 1; i < proc->n_req_args; i++) {
      penultimate_param = penultimate_param->next;
    }
  }
  
  // Bind regular parameters
  SCM_List *current_param = args_l;
  
  // Special case: only rest parameter (e.g., (values . things))
  if (only_rest_param) {
    // Bind all arguments to the rest parameter
    SCM_List rest_args_dummy = make_list_dummy();
    SCM_List *rest_args_tail = &rest_args_dummy;
    while (args_iter) {
      SCM *arg_val = eval_with_env(env, args_iter->data);
      SCM_List *node = make_list(arg_val);
      rest_args_tail->next = node;
      rest_args_tail = node;
      args_iter = args_iter->next;
    }
    SCM *rest_args = rest_args_dummy.next ? wrap(rest_args_dummy.next) : scm_nil();
    scm_env_insert(proc_env, rest_param_sym, rest_args, /*search_parent=*/false);
    if (debug_enabled) {
      SCM_DEBUG_EVAL("bind rest arg ");
      printf("%s to ", rest_param_sym->data);
      print_ast(rest_args);
      printf("\n");
    }
  } else {
    while (args_iter && current_param) {
      // Check if this is the penultimate parameter before rest parameter
      if (has_rest_param && current_param == penultimate_param) {
      // Bind the penultimate parameter
      if (!is_sym(current_param->data)) {
        fprintf(stderr, "\nError binding penultimate parameter");
        if (proc->name) {
          fprintf(stderr, " in procedure '%s'", proc->name->data);
        }
        fprintf(stderr, "\n  Expected a symbol, got: ");
        print_ast(current_param->data);
        fprintf(stderr, "\n  Parameter list: ");
        print_ast(wrap(proc->args));
        fprintf(stderr, "\n");
        fflush(stderr);
        eval_error("procedure: malformed parameter in lambda list (expected symbol)");
        return false;
      }
      auto arg_sym = as<SCM_Symbol>(current_param->data);
      auto arg_val = eval_with_env(env, args_iter->data);
      scm_env_insert(proc_env, arg_sym, arg_val, /*search_parent=*/false);
      if (debug_enabled) {
        SCM_DEBUG_EVAL("bind func arg ");
        printf("%s to ", arg_sym->data);
        print_ast(arg_val);
        printf("\n");
      }
      args_iter = args_iter->next;
      current_param = current_param->next;
      
      // Now bind all remaining arguments to the rest parameter
      SCM_List rest_args_dummy = make_list_dummy();
      SCM_List *rest_args_tail = &rest_args_dummy;
      while (args_iter) {
        SCM *arg_val = eval_with_env(env, args_iter->data);
        SCM_List *node = make_list(arg_val);
        rest_args_tail->next = node;
        rest_args_tail = node;
        args_iter = args_iter->next;
      }
      SCM *rest_args = rest_args_dummy.next ? wrap(rest_args_dummy.next) : scm_nil();
      scm_env_insert(proc_env, rest_param_sym, rest_args, /*search_parent=*/false);
      if (debug_enabled) {
        SCM_DEBUG_EVAL("bind rest arg ");
        printf("%s to ", rest_param_sym->data);
        print_ast(rest_args);
        printf("\n");
      }
        break;
      }
      
      if (!is_sym(current_param->data)) {
        fprintf(stderr, "\nError binding procedure parameter");
        if (proc->name) {
          fprintf(stderr, " in procedure '%s'", proc->name->data);
        }
        fprintf(stderr, "\n  Expected a symbol, got: ");
        print_ast(current_param->data);
        fprintf(stderr, "\n  Parameter list: ");
        print_ast(wrap(proc->args));
        fprintf(stderr, "\n");
        fflush(stderr);
        eval_error("procedure: malformed parameter in lambda list (expected symbol)");
        return false;
      }
      auto arg_sym = as<SCM_Symbol>(current_param->data);
      auto arg_val = eval_with_env(env, args_iter->data);
      scm_env_insert(proc_env, arg_sym, arg_val, /*search_parent=*/false);
      if (debug_enabled) {
        SCM_DEBUG_EVAL("bind func arg ");
        printf("%s to ", arg_sym->data);
        print_ast(arg_val);
        printf("\n");
      }
      args_iter = args_iter->next;
      current_param = current_param->next;
    }
  }
  
  // Check for argument mismatch (only if no rest parameter)
  if (!has_rest_param && (args_iter || current_param)) {
    // Construct the call expression for better error reporting
    SCM *call_expr = nullptr;
    if (proc->name) {
      // Create a list starting with the procedure name
      SCM_List *call_list = make_list(wrap(proc->name));
      SCM_List *call_tail = call_list;
      SCM_List *arg_iter = original_args;
      while (arg_iter) {
        SCM_List *arg_node = make_list(arg_iter->data);
        call_tail->next = arg_node;
        call_tail = arg_node;
        arg_iter = arg_iter->next;
      }
      call_expr = wrap(call_list);
    }
    report_arg_mismatch(proc->args, original_args, "Procedure", call_expr, proc->name);
    return false;
  }

  *out_env = proc_env;
  *out_body = proc->body;
  return true;
}

SCM *apply_procedure(SCM_Environment *env, SCM_Procedure *proc, SCM_List *args) {
  SCM_Environment *proc_env = nullptr;
  SCM_List *body = nullptr;
  if (!bind_procedure_args(env, proc, args, &proc_env, &body)) {
    return nullptr;
  }
  return eval_with_list(proc_env, body);
}

SCM *scm_c_procedure_name(SCM *arg) {
  if (!is_proc(arg)) {
    eval_error("procedure-name: expected procedure");
    return nullptr;
  }
  SCM_Procedure *proc = as<SCM_Procedure>(arg);
  if (proc->name) {
    return wrap(proc->name);
  }
  return scm_bool_false();
}

// (set-procedure-property! proc key value)
//
// Guile keeps a property table on every procedure (libguile/procprop.c). The only user here
// is ice-9/optargs.scm, which records a define*'d procedure's original parameter list under
// 'arglist so procedure->arglist can return it; an alist keyed with eq? covers that.
SCM *scm_c_set_procedure_property(SCM *proc, SCM *key, SCM *value) {
  if (!is_proc(proc)) {
    eval_error("set-procedure-property!: expected a procedure");
    return nullptr;
  }
  SCM_Procedure *p = as<SCM_Procedure>(proc);
  for (SCM_List *l = p->properties ? as<SCM_List>(p->properties) : nullptr; l; l = l->next) {
    if (is_pair(l->data) && as<SCM_List>(l->data)->data == key) {
      as<SCM_List>(l->data)->next->data = value;
      return value;
    }
  }
  // The entry is (key . value); the table is a list of those, newest first.
  SCM *entry = wrap(make_list(key));
  as<SCM_List>(entry)->next = make_list(value);
  SCM *node = wrap(make_list(entry));
  if (p->properties) {
    as<SCM_List>(node)->next = as<SCM_List>(p->properties);
  }
  p->properties = node;
  return value;
}

// (get-procedure-property proc key) -- the value set above, or #f.
SCM *scm_c_get_procedure_property(SCM *proc, SCM *key) {
  // 'arity on a builtin.
  //
  // Guile records every procedure's arity as a property, and ice-9/channel asks for it:
  //   (if (= (car (procedure-property guile:eval 'arity)) 1) ...)
  // to decide whether eval takes one argument or two. pscm's builtins know their arity in
  // n_args, so answer from there rather than leaving the lookup to fail on (car #f).
  if (is_func(proc)) {
    SCM_Function *fn = as<SCM_Function>(proc);
    if (is_sym(key) && strcmp(as<SCM_Symbol>(key)->data, "arity") == 0) {
      // Guile's form is (required optional . rest?), which is what ice-9 and user code
      // expect; (car ...) is the required count either way.
      //   (arity car)        -> (1 0 #f)
      //   (arity (lambda (a b) ...)) -> (2 0 #f)
      //   (arity (lambda (a . r) ...)) -> (1 0 #t)
      if (fn->n_args >= 0) {
        return wrap(make_list(make_int(fn->n_args), make_int(0), scm_bool_false()));
      }
      return wrap(make_list(make_int(0), make_int(0), scm_bool_true()));
    }
    return scm_bool_false();
  }
  if (!is_proc(proc)) return scm_bool_false();
  for (SCM_List *l = as<SCM_Procedure>(proc)->properties ? as<SCM_List>(as<SCM_Procedure>(proc)->properties) : nullptr;
       l; l = l->next) {
    if (is_pair(l->data) && as<SCM_List>(l->data)->data == key) {
      return as<SCM_List>(l->data)->next->data;
    }
  }
  // A Scheme procedure's arity comes from its parameter list, the same way Guile computes it.
  if (is_sym(key) && strcmp(as<SCM_Symbol>(key)->data, "arity") == 0) {
    SCM_Procedure *p = as<SCM_Procedure>(proc);
    int n = (int)p->n_req_args;
    SCM_List *out = make_list(make_int(n));
    out->next = make_list(make_int(0));
    out->next->next = make_list(p->has_rest_param ? scm_bool_true() : scm_bool_false());
    return wrap(out);
  }
  return scm_bool_false();
}

// (symbol->keyword sym) / (keyword->symbol kw).
//
// A keyword is stored as the interned symbol " #:name" so that (eq? #:foo 'foo) is false
// without a separate type; these two convert across that boundary.
SCM *scm_c_symbol_to_keyword(SCM *sym) {
  if (!is_sym(sym)) {
    eval_error("symbol->keyword: expected a symbol");
    return nullptr;
  }
  const char *n = as<SCM_Symbol>(sym)->data;
  if (n && n[0] == ' ' && n[1] == '#' && n[2] == ':') return sym;
  // A stack buffer rather than std::string: the C++ subset this project allows excludes the
  // standard container types from hot-path files, and this one is checked.
  char buf[256];
  int written = snprintf(buf, sizeof(buf), " #:%s", n ? n : "");
  if (written < 0 || (size_t)written >= sizeof(buf)) {
    eval_error("symbol->keyword: name too long");
    return nullptr;
  }
  return wrap(make_sym(buf));
}

// (keyword? x) -- true for the " #:name" representation the reader produces.
SCM *scm_c_is_keyword(SCM *x) {
  if (!x || !is_sym(x)) return scm_bool_false();
  const char *n = as<SCM_Symbol>(x)->data;
  return (n && n[0] == ' ' && n[1] == '#' && n[2] == ':') ? scm_bool_true() : scm_bool_false();
}

SCM *scm_c_keyword_to_symbol(SCM *kw) {
  if (!is_sym(kw)) {
    eval_error("keyword->symbol: expected a keyword");
    return nullptr;
  }
  const char *n = as<SCM_Symbol>(kw)->data;
  if (n && n[0] == ' ' && n[1] == '#' && n[2] == ':') {
    return wrap(make_sym(n + 3));
  }
  return kw;
}

void init_procedure() {
  scm_define_function("procedure-name", 1, 0, 0, scm_c_procedure_name);
  scm_define_function("set-procedure-property!", 3, 0, 0, scm_c_set_procedure_property);
  scm_define_function("get-procedure-property", 2, 0, 0, scm_c_get_procedure_property);
  // Guile 1.8 also calls this procedure-property / set-procedure-property!.
  scm_define_function("procedure-property", 2, 0, 0, scm_c_get_procedure_property);
  scm_define_function("symbol->keyword", 1, 0, 0, scm_c_symbol_to_keyword);
  scm_define_function("keyword->symbol", 1, 0, 0, scm_c_keyword_to_symbol);
  scm_define_function("keyword?", 1, 0, 0, scm_c_is_keyword);
}

