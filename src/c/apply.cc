#include "pscm.h"
#include "runtime.h"
#include "eval.h"

// Wrapper function for apply as a builtin function
// This function is called when apply is used as a value (not as a special form)
// It receives already-evaluated arguments, but apply needs to handle evaluation itself
// So we create a dummy function that will be handled specially in eval.cc
SCM *scm_c_apply(SCM_List *args) {
  // This function should never be called directly
  // It's registered as a placeholder, and eval.cc will handle it specially
  eval_error("apply: internal error - should be handled as special form");
  return nullptr;
}

// scm_call_0: Call procedure with 0 arguments
SCM *scm_call_0(SCM *proc) {
  if (!proc) {
    eval_error("scm_call_0: procedure is null");
    return nullptr;
  }
  
  if (is_proc(proc)) {
    SCM_Procedure *proc_obj = as<SCM_Procedure>(proc);
    SCM_Environment *env = proc_obj->env ? proc_obj->env : &g_env;
    return apply_procedure(env, proc_obj, nullptr);
  } else if (is_func(proc)) {
    SCM_Function *func_obj = as<SCM_Function>(proc);
    SCM_List dummy_list;
    dummy_list.data = proc;
    dummy_list.next = nullptr;
    dummy_list.is_dotted = false;
    return eval_with_func(func_obj, &dummy_list);
  } else {
    eval_error("scm_call_0: expected procedure or function");
    return nullptr;
  }
}

// scm_call_1: Call procedure with 1 argument
SCM *scm_call_1(SCM *proc, SCM *arg1) {
  if (!proc) {
    eval_error("scm_call_1: procedure is null");
    return nullptr;
  }
  
  if (is_proc(proc)) {
    SCM_Procedure *proc_obj = as<SCM_Procedure>(proc);
    SCM_Environment *env = proc_obj->env ? proc_obj->env : &g_env;
    SCM_List *args = make_list(arg1);
    return apply_procedure(env, proc_obj, args);
  } else if (is_func(proc)) {
    SCM_Function *func_obj = as<SCM_Function>(proc);
    SCM_List dummy_list;
    dummy_list.data = proc;
    SCM_List *arg_list = make_list(arg1);
    dummy_list.next = arg_list;
    dummy_list.is_dotted = false;
    return eval_with_func(func_obj, &dummy_list);
  } else {
    eval_error("scm_call_1: expected procedure or function");
    return nullptr;
  }
}

// scm_call_2: Call procedure with 2 arguments
SCM *scm_call_2(SCM *proc, SCM *arg1, SCM *arg2) {
  if (!proc) {
    eval_error("scm_call_2: procedure is null");
    return nullptr;
  }
  
  if (is_proc(proc)) {
    SCM_Procedure *proc_obj = as<SCM_Procedure>(proc);
    SCM_Environment *env = proc_obj->env ? proc_obj->env : &g_env;
    SCM_List *args = make_list(arg1);
    args->next = make_list(arg2);
    return apply_procedure(env, proc_obj, args);
  } else if (is_func(proc)) {
    SCM_Function *func_obj = as<SCM_Function>(proc);
    SCM_List dummy_list;
    dummy_list.data = proc;
    SCM_List *arg_list = make_list(arg1);
    arg_list->next = make_list(arg2);
    dummy_list.next = arg_list;
    dummy_list.is_dotted = false;
    return eval_with_func(func_obj, &dummy_list);
  } else {
    eval_error("scm_call_2: expected procedure or function");
    return nullptr;
  }
}

// scm_call_3: Call procedure with 3 arguments
SCM *scm_call_3(SCM *proc, SCM *arg1, SCM *arg2, SCM *arg3) {
  if (!proc) {
    eval_error("scm_call_3: procedure is null");
    return nullptr;
  }
  
  if (is_proc(proc)) {
    SCM_Procedure *proc_obj = as<SCM_Procedure>(proc);
    SCM_Environment *env = proc_obj->env ? proc_obj->env : &g_env;
    SCM_List *args = make_list(arg1);
    args->next = make_list(arg2);
    args->next->next = make_list(arg3);
    return apply_procedure(env, proc_obj, args);
  } else if (is_func(proc)) {
    SCM_Function *func_obj = as<SCM_Function>(proc);
    SCM_List dummy_list;
    dummy_list.data = proc;
    SCM_List *arg_list = make_list(arg1);
    arg_list->next = make_list(arg2);
    arg_list->next->next = make_list(arg3);
    dummy_list.next = arg_list;
    dummy_list.is_dotted = false;
    return eval_with_func(func_obj, &dummy_list);
  } else {
    eval_error("scm_call_3: expected procedure or function");
    return nullptr;
  }
}

// scm_apply_0: Apply procedure with arguments in a list
SCM *scm_apply_0(SCM *proc, SCM *args) {
  if (!proc) {
    eval_error("scm_apply_0: procedure is null");
    return nullptr;
  }
  
  // args can be nil (empty list) or a pair (list)
  SCM_List *args_list = nullptr;
  if (is_pair(args)) {
    args_list = as<SCM_List>(args);
  } else if (!is_nil(args)) {
    eval_error("scm_apply_0: args must be a list or nil");
    return nullptr;
  }
  
  if (is_proc(proc)) {
    SCM_Procedure *proc_obj = as<SCM_Procedure>(proc);
    SCM_Environment *env = proc_obj->env ? proc_obj->env : &g_env;
    return apply_procedure(env, proc_obj, args_list);
  } else if (is_func(proc)) {
    SCM_Function *func_obj = as<SCM_Function>(proc);
    SCM_List dummy_list;
    dummy_list.data = proc;
    dummy_list.next = args_list;
    dummy_list.is_dotted = false;
    // For functions, arguments are already evaluated (this is C API)
    // So we need to use apply_procedure_with_values if it's a procedure,
    // or handle it specially for functions
    // Actually, eval_with_func expects arguments in a specific format
    // Let's check if we need to use apply_procedure_with_values for procedures
    // For now, use eval_with_func which should work if args are already evaluated
    return eval_with_func(func_obj, &dummy_list);
  } else {
    eval_error("scm_apply_0: expected procedure or function");
    return nullptr;
  }
}

void init_apply() {
  scm_define_vararg_function("apply", scm_c_apply);
}

// Helper function for apply special form
// (apply proc arg1 arg2 ... args-list) -> apply proc to (arg1 arg2 ... args-list elements)
// When called as a function value, l->next contains already-evaluated arguments
SCM *eval_apply(SCM_Environment *env, SCM_List *l) {
  if (!l->next) {
    eval_error("apply: requires at least 2 arguments (procedure and arguments list)");
  }
  
  // Arguments are NOT evaluated when coming from eval.cc (whether as symbol or function value)
  // They are only evaluated when this is a recursive call from within eval_apply itself
  // For now, always evaluate arguments
  bool args_evaluated = false;
  
  // Evaluate the procedure
  SCM *proc = eval_with_env(env, l->next->data);
  
  // When args are evaluated, proc might already be a procedure or continuation
  // But we still need to check
  if (!is_proc(proc) && !is_func(proc) && !is_cont(proc)) {
    eval_error("apply: first argument must be a procedure");
  }
  
  // Special handling for continuation: it accepts a single argument (a list)
  if (is_cont(proc)) {
    if (!l->next->next) {
      eval_error("apply: requires at least 2 arguments (procedure and arguments list)");
    }
    // For continuation, if there's only one argument after proc, use it directly
    // Otherwise, collect all arguments (before the last one) and the last list
    if (!l->next->next->next) {
      // Only one argument: (apply cont things) -> use things directly
      SCM *arg = eval_with_env(env, l->next->next->data);
      if (!is_pair(arg) && !is_nil(arg)) {
        eval_error("apply: last argument must be a list");
      }
      scm_dynthrow(proc, arg);
      return nullptr;
    }
    
    // Multiple arguments: collect them
    SCM_List *args_before_last = l->next->next;
    SCM_List *last_arg_node = nullptr;
    
    // Find the last argument (which should be a list)
    SCM_List *current = args_before_last;
    while (current->next) {
      current = current->next;
    }
    last_arg_node = current;
    
    // Evaluate the last argument (should be a list)
    SCM *last_arg = eval_with_env(env, last_arg_node->data);
    if (!is_pair(last_arg) && !is_nil(last_arg)) {
      eval_error("apply: last argument must be a list");
    }
    
    // Build combined list: args_before_last elements + last_arg elements
    SCM_List args_dummy = make_list_dummy();
    SCM_List *args_tail = &args_dummy;
    
    // Add all arguments before the last one
    current = args_before_last;
    while (current != last_arg_node) {
      SCM *arg_val = eval_with_env(env, current->data);
      SCM_List *node = make_list(arg_val);
      args_tail->next = node;
      args_tail = node;
      current = current->next;
    }
    
    // Append all elements from the last argument list
    if (is_pair(last_arg)) {
      SCM_List *last_list = as<SCM_List>(last_arg);
      while (last_list) {
        SCM *elem = last_list->data;
        SCM_List *node = make_list(elem);
        args_tail->next = node;
        args_tail = node;
        last_list = last_list->next;
      }
    }
    
    // Pass the combined list to continuation
    SCM *combined_list = args_dummy.next ? wrap(args_dummy.next) : scm_nil();
    scm_dynthrow(proc, combined_list);
    return nullptr;  // Never reached, but satisfies compiler
  }
  
  // Collect all arguments before the last one
  SCM_List *args_before_last = l->next->next;
  SCM_List *last_arg_node = nullptr;
  
  // Find the last argument (which should be a list)
  if (!args_before_last) {
    eval_error("apply: requires at least 2 arguments (procedure and arguments list)");
  }
  
  SCM_List *current = args_before_last;
  while (current->next) {
    current = current->next;
  }
  last_arg_node = current;
  
  // Evaluate or use the last argument (should be a list)
  SCM *last_arg;
  if (args_evaluated) {
    // Arguments are already evaluated
    last_arg = last_arg_node->data;
  } else {
    // Evaluate the last argument (should be a list)
    last_arg = eval_with_env(env, last_arg_node->data);
  }
  if (!is_pair(last_arg) && !is_nil(last_arg)) {
    eval_error("apply: last argument must be a list");
  }
  
  // Build the combined argument list
  // First, evaluate or use all arguments before the last one
  SCM_List args_dummy = make_list_dummy();
  SCM_List *args_tail = &args_dummy;
  
  current = args_before_last;
  while (current != last_arg_node) {
    SCM *arg_val;
    if (args_evaluated) {
      arg_val = current->data; // Already evaluated
    } else {
      arg_val = eval_with_env(env, current->data);
    }
    SCM_List *node = make_list(arg_val);
    args_tail->next = node;
    args_tail = node;
    current = current->next;
  }
  
  // Then append all elements from the last argument list
  if (is_pair(last_arg)) {
    SCM_List *last_list = as<SCM_List>(last_arg);
    while (last_list) {
      SCM *elem;
      if (args_evaluated) {
        // Arguments are already evaluated, use directly
        elem = last_list->data;
      } else {
        // Wrap each element in quote to prevent double evaluation
        elem = scm_list2(scm_sym_quote(), last_list->data);
      }
      SCM_List *node = make_list(elem);
      args_tail->next = node;
      args_tail = node;
      last_list = last_list->next;
    }
  } else if (args_evaluated && !is_nil(last_arg)) {
    // When args are evaluated and last_arg is not a pair, it might be a single value
    // This shouldn't happen for apply, but handle it gracefully
    SCM_List *node = make_list(last_arg);
    args_tail->next = node;
  }
  
  // Apply the procedure with the combined arguments
  if (is_proc(proc)) {
    SCM_Procedure *proc_obj = as<SCM_Procedure>(proc);
    return apply_procedure(env, proc_obj, args_dummy.next);
  } else if (is_func(proc)) {
    SCM_Function *func_obj = as<SCM_Function>(proc);
    // Special handling for apply: if apply is being applied, we need to handle it specially
    // Interned pointer comparison: same class of waste as the two sites in
    // eval.cc and function.cc, on the apply path.
    static SCM_Symbol *const sym_apply_a = make_sym("apply");
    static SCM_Symbol *const sym_map_a = make_sym("map");
    static SCM_Symbol *const sym_call_cc_a = make_sym("call/cc");
    static SCM_Symbol *const sym_call_cc_long_a = make_sym("call-with-current-continuation");
    if (func_obj->name == sym_apply_a) {
      // This is apply being applied - construct a call list and use eval_apply
      // args_dummy.next contains the arguments for apply: (proc arg1 arg2 ... args-list)
      // We need to mark that arguments are already evaluated
      SCM_List apply_call;
      apply_call.data = proc;
      apply_call.next = args_dummy.next;
      // Mark that arguments are already evaluated by setting args_evaluated flag
      // But we can't pass that flag, so we need to detect it in eval_apply
      // Actually, we can detect it by checking if l->data is a function (not a symbol)
      return eval_apply(env, &apply_call);
    }
    // Special handling for map: if map is being applied, we need to handle it specially
    if (func_obj->name == sym_map_a) {
      // This is map being applied - construct a call list and use eval_map
      // args_dummy.next contains the arguments for map: (proc list1 list2 ...)
      SCM_List map_call;
      map_call.data = proc;
      map_call.next = args_dummy.next;
      return eval_map(env, &map_call);
    }
    // Special handling for call-with-current-continuation: if it's being applied, handle it specially
    if (func_obj->name == sym_call_cc_a || func_obj->name == sym_call_cc_long_a) {
      // This is call-with-current-continuation being applied
      // args_dummy.next should contain a single argument (the procedure)
      if (!args_dummy.next) {
        eval_error("call-with-current-continuation: requires 1 argument (procedure)");
        return nullptr;
      }
      // The argument might be wrapped in quote, so we need to evaluate it
      SCM *proc_arg_expr = args_dummy.next->data;
      SCM *proc_arg = eval_with_env(env, proc_arg_expr);
      if (!proc_arg) {
        eval_error("call-with-current-continuation: failed to evaluate argument");
        return nullptr;
      }
      if (!is_proc(proc_arg) && !is_func(proc_arg)) {
        eval_error("call-with-current-continuation: argument must be a procedure");
        return nullptr;
      }
      // Create continuation and call procedure
      int first;
      auto cont = scm_make_continuation(&first, env);
      if (!first) {
        // Continuation was invoked, return the argument
        return cont;
      }
      // Call procedure with continuation
      SCM_List *cont_list = make_list(cont);
      if (is_proc(proc_arg)) {
        return apply_procedure(env, as<SCM_Procedure>(proc_arg), cont_list);
      } else {
        // For function, evaluate arguments and call
        SCM_List *evaled_args = eval_list_with_env(env, cont_list);
        SCM_List func_call;
        func_call.data = proc_arg;
        func_call.next = evaled_args;
        return eval_with_func(as<SCM_Function>(proc_arg), &func_call);
      }
    }
    SCM_List *evaled_args = eval_list_with_env(env, args_dummy.next);
    SCM_List func_call;
    func_call.data = proc;
    func_call.next = evaled_args;
    return eval_with_func(func_obj, &func_call);
  } else {
    eval_error("apply: first argument must be a procedure");
    return nullptr; // Never reached
  }
}

