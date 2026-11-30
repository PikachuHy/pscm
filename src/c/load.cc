#include "pscm.h"
#include "runtime.h"
#include "eval.h"

// Common function to evaluate a parsed expression list
// Returns the result of the last expression evaluated, or scm_none() if no expressions
SCM *scm_eval_expression_list(SCM_List *expr_list) {
  if (!expr_list) {
    return scm_none();
  }

  // Evaluate each expression in the top-level environment
  SCM *result = scm_none();
  SCM_Environment *top_env = g_env.parent ? g_env.parent : &g_env;
  SCM_List *it = expr_list;
  while (it) {
    result = eval_with_env(top_env, it->data);
    it = it->next;
  }

  return result;
}

// Resolve a relative load name against %load-path, like Guile's load-from-path.
//
// primitive-load used to parse the name as given, which meant a library that loads a
// companion file by its installed name -- ice-9/syncase.scm loading "ice-9/psyntax.pp" --
// failed unless the process happened to run from the installation root.
static const char *resolve_against_load_path(const char *name) {
  if (!name) return name;
  if (name[0] == '/') return name;
  if (!g_root_module || !is_module(g_root_module)) return name;
  SCM *load_path = module_obarray_lookup(as<SCM_Module>(g_root_module), make_sym("%load-path"));
  if (!load_path || !is_pair(load_path)) return name;
  static char candidate[4096];
  for (SCM_List *l = as<SCM_List>(load_path); l && l->data; l = l->next) {
    if (!is_str(l->data)) continue;
    snprintf(candidate, sizeof(candidate), "%s/%s", as<SCM_String>(l->data)->data, name);
    FILE *f = fopen(candidate, "r");
    if (f) { fclose(f); return candidate; }
  }
  return name;
}

// primitive-load: core file loading implementation (accepts const char *)
SCM *scm_c_primitive_load(const char *filename) {
  filename = resolve_against_load_path(filename);
  // Debug log: print the file path being loaded
  fprintf(stderr, "[load] Loading file: %s\n", filename);

  // Use existing parse_file helper to get list of expressions
  SCM_List *expr_list = parse_file(filename);
  if (!expr_list) {
    eval_error("primitive-load: failed to load file: %s", filename);
  }

  return scm_eval_expression_list(expr_list);
}

// Load a file evaluating each expression in the provided environment.
// Unlike scm_c_primitive_load (which delegates to scm_eval_expression_list
// which always uses &g_env), this allows loading module files in a
// module-aware environment so define forms capture the module's obarray
// in their procedure environments.
SCM *scm_c_primitive_load_with_env(const char *filename, SCM_Environment *env) {
  fprintf(stderr, "[load] Loading file: %s\n", filename);

  SCM_List *expr_list = parse_file(filename);
  if (!expr_list) {
    eval_error("primitive-load: failed to load file: %s", filename);
    return nullptr;
  }

  SCM *result = scm_none();
  SCM_List *it = expr_list;
  while (it) {
    result = eval_with_env(env, it->data);
    it = it->next;
  }

  return result;
}

// Helper function: load from SCM string (used by Scheme-level load/primitive-load)
SCM *scm_primitive_load(SCM *filename) {
  if (!is_str(filename)) {
    eval_error("primitive-load: expected string");
  }

  SCM_String *s = as<SCM_String>(filename);
  const char *fname = s->data;
  
  return scm_c_primitive_load(fname);
}

// Initialize file loading functions
void init_load() {
  // primitive-load: low-level file loading, used by load
  scm_define_function("primitive-load", 1, 0, 0, scm_primitive_load);
  // load: user-facing interface, initial implementation is same as primitive-load
  scm_define_function("load", 1, 0, 0, scm_primitive_load);
  
  // Define %load-path variable (initialized to empty list, like Guile 1.8)
  // Always define in root module (pscm-user) so it's accessible from all modules
  // Get root module directly (g_root_module is set in init_modules)
  if (!g_root_module || !is_module(g_root_module)) {
    eval_error("init_load: root module not initialized");
    return;
  }
  SCM_Module *root_module = as<SCM_Module>(g_root_module);
  
  // Define in root module's obarray
  SCM_Symbol *load_path_sym = make_sym("%load-path");
  module_bind(root_module, load_path_sym, scm_nil());
}



