#include "pscm.h"
#include "runtime.h"
#include "eval.h"

// Current module (using simple global variable, can be changed to fluid in the future)
static SCM *g_current_module = nullptr;
// g_root_module is now in pscm.h as inline variable

// Recursion guard for binder calls to prevent infinite recursion
// when the binder body triggers symbol lookup in the same module
static bool g_in_binder_call = false;

// Module registry: module name -> module object
static SCM_HashTable *g_module_registry = nullptr;

// Create a module
SCM *scm_make_module(SCM_List *name, int obarray_size) {
  auto module = gc_new<SCM_Module>(GC_MODULE);
  
  // Create obarray (hash table)
  SCM *size_scm = make_int((int64_t)obarray_size);
  SCM *obarray_scm = scm_c_make_hash_table(size_scm);
  module->obarray = as<SCM_HashTable>(obarray_scm);
  
  // Initialize other fields
  module->uses = nullptr;
  module->binder = nullptr;
  module->eval_closure = nullptr;
  module->transformer = nullptr;
  module->name = name;
  module->kind = nullptr;  // Default to 'module, can be set later
  module->public_interface = nullptr;
  module->exports = nullptr;
  module->autoload_specs = nullptr;

  return wrap(module);
}

// Get current module
SCM *scm_current_module() {
  if (g_current_module) {
    return g_current_module;
  }
  // If no current module, return root module
  if (!g_root_module) {
    // Initialize root module
    SCM_List *name = make_list(wrap(make_sym("pscm-user")));
    g_root_module = scm_make_module(name, 31);
    g_current_module = g_root_module;
  }
  return g_root_module;
}

// Set current module
SCM *scm_set_current_module(SCM *module) {
  if (!is_module(module)) {
    eval_error("set-current-module: expected module");
  }
  SCM *old = scm_current_module();
  g_current_module = module;
  return old;
}

// Helper function to lookup variable in module's obarray
// Returns the value if found (can be #f), or nullptr if not found
// This allows us to distinguish between "not found" and "value is #f"
SCM *module_obarray_lookup(SCM_Module *module, SCM_Symbol *sym) {
  
  SCM *handle = scm_c_hash_get_handle_eq(wrap(module->obarray), wrap(sym));
  // hash-get-handle returns #f if key not found, or (key . value) if found
  // We check if handle is #f (not found) vs. a pair (found, value could be #f)
  if (handle && handle != scm_bool_false() && is_pair(handle)) {
    // Handle exists (it's a pair, not #f)
    // handle is the entry pair (key . value) wrapped
    auto pair = as<SCM_List>(handle);
    // pair->data is the key, pair->next->data is the value
    if (pair->next) {
      return pair->next->data;  // Return value (can be #f)
    } else {
      // value is nil (entry->next is nullptr)
      return scm_nil();
    }
  }
  
  return nullptr;  // Not found
}

// Helper function to search variable in module (obarray, uses list, root module, binder, and autoload)
// Returns the value if found (can be #f), or nullptr if not found
// This allows us to distinguish between "not found" and "value is #f"
static SCM_Module *scm_ensure_public_interface(SCM_Module *module);

SCM *module_search_variable(SCM_Module *module, SCM_Symbol *sym) {
  // 1. Check module obarray
  SCM *var = module_obarray_lookup(module, sym);
  if (var) {
    return var;  // Found (value can be #f)
  }

  // %module-public-interface, while a module's own file is being loaded.
  //
  // Guile makes this a variable inside the module and ice-9/r5rs reads it directly:
  //   (module-use! %module-public-interface (resolve-interface '(ice-9 safe-r5rs)))
  // pscm answered it only from module-ref, so a bare reference was unbound. Binding it here
  // rather than at define-module time keeps it out of the way of everything else -- binding
  // it eagerly made (ice-9 defmacro) stop exporting defmacro to the modules that use it.
  if (sym->data && strcmp(sym->data, "%module-public-interface") == 0) {
    SCM_Module *iface = scm_ensure_public_interface(module);
    return iface ? wrap(iface) : wrap(module);
  }

  // 2. Search uses list
  SCM_List *uses = module->uses;
  while (uses) {
    SCM *use_module_scm = uses->data;
    if (is_module(use_module_scm)) {
      SCM_Module *use_module = as<SCM_Module>(use_module_scm);
      var = module_obarray_lookup(use_module, sym);
      if (var) {
        return var;  // Found (value can be #f)
      }
    }
    uses = uses->next;
  }

  // 3. If not found, also search root module (pscm-user) for global variables like %load-path
  if (g_root_module && module != as<SCM_Module>(g_root_module)) {
    SCM_Module *root_module = as<SCM_Module>(g_root_module);
    var = module_obarray_lookup(root_module, sym);
    if (var) {
      return var;  // Found (value can be #f)
    }
  }

  // 4. Call binder (if exists), with recursion guard
  if (module->binder && !g_in_binder_call) {
    g_in_binder_call = true;
    // Binder signature: (binder module sym definep) -> variable | #f
    // Arguments are already evaluated values, not AST nodes
    // Use apply_procedure_with_values to pass them directly without re-evaluation
    SCM *args = scm_list3(wrap(module), wrap(sym), scm_bool_true());
    SCM *result = apply_procedure_with_values(&g_env, module->binder, as<SCM_List>(args));
    g_in_binder_call = false;
    if (result && !is_falsy(result)) {
      // Binder returns a variable object, unwrap it to get the value
      if (is_variable(result)) {
        return scm_variable_ref(result);
      }
      return result;
    }
  }

  // 5. Check autoload specs
  {
    SCM_List *specs = module->autoload_specs;
    SCM_List *prev_spec = nullptr;
    while (specs) {
      SCM *spec = specs->data;
      if (is_pair(spec)) {
        SCM_List *spec_pair = as<SCM_List>(spec);
        // spec is (module-name . sym-list)
        SCM_List *mod_name = as<SCM_List>(spec_pair->data);
        SCM_List *sym_list = as<SCM_List>(spec_pair->next->data);

        // Check if the requested symbol is in sym_list
        SCM_List *s = sym_list;
        while (s) {
          if (s->data && is_sym(s->data) &&
              as<SCM_Symbol>(s->data)->len == sym->len &&
              memcmp(as<SCM_Symbol>(s->data)->data, sym->data, sym->len) == 0) {
            // Found: remove this autoload spec first to prevent re-triggering
            if (prev_spec) {
              prev_spec->next = specs->next;
            } else {
              module->autoload_specs = specs->next;
            }
            // Load the module and re-search
            SCM *mod_scm = scm_resolve_module(mod_name);
            if (mod_scm && is_module(mod_scm)) {
              // Add loaded module to current module's uses
              SCM_Module *loaded = as<SCM_Module>(mod_scm);
              SCM_Module *interface = loaded->public_interface ? loaded->public_interface : loaded;
              SCM_List *new_use = make_list(wrap(interface));
              new_use->next = module->uses;
              module->uses = new_use;

              // Now re-search with the newly added use
              SCM *var = module_search_variable(module, sym);
              if (var) return var;
            }
            return nullptr;
          }
          s = s->next;
        }
      }
      prev_spec = specs;
      specs = specs->next;
    }
  }

  return nullptr;  // Not found
}

// Helper function to find which module contains a variable (for updating)
// Returns the module that contains the variable, or nullptr if not found
// Searches: current module obarray, uses list, and root module
SCM_Module *module_find_variable_module(SCM_Module *module, SCM_Symbol *sym) {
  // 1. Check module obarray
  if (module_obarray_lookup(module, sym)) {
    return module;  // Found in current module
  }
  
  // 2. Search uses list
  SCM_List *uses = module->uses;
  while (uses) {
    SCM *use_module_scm = uses->data;
    if (is_module(use_module_scm)) {
      SCM_Module *use_module = as<SCM_Module>(use_module_scm);
      if (module_obarray_lookup(use_module, sym)) {
        return use_module;  // Found in use module
      }
    }
    uses = uses->next;
  }
  
  // 3. Check root module
  if (g_root_module && module != as<SCM_Module>(g_root_module)) {
    SCM_Module *root_module = as<SCM_Module>(g_root_module);
    if (module_obarray_lookup(root_module, sym)) {
      return root_module;  // Found in root module
    }
  }
  
  return nullptr;  // Not found
}

// Look up variable in module
SCM *scm_module_variable(SCM_Module *module, SCM_Symbol *sym, bool definep) {
  // Delegate to module_search_variable which handles obarray, uses, root, binder, and autoload
  SCM *var = module_search_variable(module, sym);
  if (var) {
    return var;  // Found (value can be #f)
  }
  return scm_bool_false();  // #f (not found)
}

// Helper function to convert module name to file path
// e.g., (test) -> "test.scm"
// e.g., (ice-9 common-list) -> "ice-9/common-list.scm"
// Returns allocated string, caller must free it
static char *module_name_to_path(SCM_List *name) {
  // First pass: calculate total length needed
  size_t total_len = 0;
  SCM_List *current = name;
  bool first = true;
  while (current && current->data) {
    if (!first) {
      total_len += 1; // "/"
    }
    first = false;
    if (is_sym(current->data)) {
      SCM_Symbol *sym = as<SCM_Symbol>(current->data);
      total_len += sym->len;
    }
    current = current->next;
  }
  total_len += 5; // ".scm" + null terminator
  
  // Allocate buffer
  char *path = (char *)malloc(total_len);
  if (!path) {
    return nullptr;
  }
  
  // Second pass: build the path
  char *p = path;
  current = name;
  first = true;
  while (current && current->data) {
    if (!first) {
      *p++ = '/';
    }
    first = false;
    if (is_sym(current->data)) {
      SCM_Symbol *sym = as<SCM_Symbol>(current->data);
      memcpy(p, sym->data, sym->len);
      p += sym->len;
    }
    current = current->next;
  }
  memcpy(p, ".scm", 4);
  p += 4;
  *p = '\0';
  
  return path;
}

// Helper function to check if file exists
static bool file_exists(const char *path) {
  FILE *f = fopen(path, "r");
  if (f) {
    fclose(f);
    return true;
  }
  return false;
}

// Resolve module name, return module object
SCM *scm_resolve_module(SCM_List *name) {
  // Initialize registry if needed
  if (!g_module_registry) {
    g_module_registry = gc_new<SCM_HashTable>(GC_HASH);
    g_module_registry->capacity = 61;
    g_module_registry->size = 0;
    g_module_registry->buckets = (SCM **)calloc(61, sizeof(SCM *));
    for (size_t i = 0; i < 61; i++) {
      g_module_registry->buckets[i] = scm_nil();
    }
  }
  
  // 1. Check registry
  SCM *name_key = wrap(name);
  // Use equal? comparison for module names (lists), not eq?
  SCM *module = scm_c_hash_ref_equal(wrap(g_module_registry), name_key);
  bool module_exists = (module && !is_falsy(module) && is_module(module));
  
  // 2. Try to load from file system
  // Convert module name to file path
  char *module_path = module_name_to_path(name);
  if (!module_path) {
    // If path conversion failed and module doesn't exist, create empty module
    if (!module_exists) {
      module = scm_make_module(name, 31);
      scm_c_hash_set_equal(wrap(g_module_registry), wrap(name), module);
    }
    return module;
  }
  
  // Get %load-path from root module
  SCM *load_path = nullptr;
  if (g_root_module) {
    SCM_Module *root_module = as<SCM_Module>(g_root_module);
    SCM_Symbol *load_path_sym = make_sym("%load-path");
    load_path = module_obarray_lookup(root_module, load_path_sym);
  }
  
  // Search in %load-path
  const char *found_path = nullptr;
  char *full_path = nullptr;
  if (load_path && is_pair(load_path)) {
    SCM_List *path_list = as<SCM_List>(load_path);
    while (path_list && path_list->data) {
      if (is_str(path_list->data)) {
        SCM_String *path_str = as<SCM_String>(path_list->data);
        size_t path_str_len = path_str->len;
        size_t module_path_len = strlen(module_path);
        
        // Calculate total length: path_str + "/" (if needed) + module_path + null
        size_t total_len = path_str_len + module_path_len + 2;
        if (path_str_len > 0 && path_str->data[path_str_len - 1] != '/') {
          total_len += 1; // Need to add "/"
        }
        
        char *full = (char *)malloc(total_len);
        if (full) {
          memcpy(full, path_str->data, path_str_len);
          char *p = full + path_str_len;
          if (path_str_len > 0 && path_str->data[path_str_len - 1] != '/') {
            *p++ = '/';
          }
          memcpy(p, module_path, module_path_len);
          p += module_path_len;
          *p = '\0';
          
          if (file_exists(full)) {
            found_path = full;
            full_path = full;
            break;
          } else {
            free(full);
          }
        }
      }
      path_list = path_list->next;
    }
  }
  
  // If not found in %load-path, try current directory
  if (!found_path) {
    if (file_exists(module_path)) {
      size_t len = strlen(module_path);
      full_path = (char *)malloc(len + 1);
      if (full_path) {
        strcpy(full_path, module_path);
        found_path = full_path;
      }
    }
  }
  
  // Free module_path (no longer needed)
  free(module_path);
  
  // Create module if it doesn't exist (before loading, so define-module can find it)
  if (!module_exists) {
    module = scm_make_module(name, 31);
    // Register module (before loading, so define-module can register it)
    scm_c_hash_set_equal(wrap(g_module_registry), wrap(name), module);
  }
  
  // If file found AND module didn't already exist, load it.
  // Only load once — re-loading on every scm_resolve_module call causes
  // infinite loops with circular module dependencies (e.g. logic-bind ↔ logic-unify).
  // Guile 1.8 uses the same idempotent approach.
  if (found_path && !module_exists) {
    // Save current module
    SCM *old_module = scm_current_module();

    // Create a module-aware environment so procedures defined in this
    // file (including macro transformers) capture the module's obarray
    // in their environment chain via proc->env.
    SCM_Module *mod = as<SCM_Module>(module);
    SCM_Environment *module_env = make_module_environment(mod, &g_env);

    // Set current module for define forms (they check scm_current_module
    // to decide where to insert bindings).
    scm_set_current_module(module);

    // Load and evaluate file in module-aware environment
    scm_c_primitive_load_with_env(found_path, module_env);

    // Restore current module
    scm_set_current_module(old_module);

    if (full_path) {
      free(full_path);
    }
  } else {
    // File not found: warn if module was just created (no code for module)
    // This matches Guile 1.8's behavior: use-modules warns/errors when no code found
    if (!module_exists) {
      fprintf(stderr, "[module] Warning: no code for module (");
      // Print module name manually
      SCM_List *name_it = name;
      bool first = true;
      while (name_it && name_it->data) {
        if (!first) {
          fprintf(stderr, " ");
        }
        first = false;
        if (is_sym(name_it->data)) {
          SCM_Symbol *sym = as<SCM_Symbol>(name_it->data);
          fprintf(stderr, "%s", sym->data);
        }
        name_it = name_it->next;
      }
      fprintf(stderr, ")\n");
    }
  }
  
  return module;
}

// Ensure module has a public interface module, creating one if needed.
// The public interface is a separate module whose obarray contains
// only exported bindings.  Returns the interface module.
static SCM_Module *scm_ensure_public_interface(SCM_Module *module) {
  if (module->public_interface) {
    return module->public_interface;
  }

  // Create the interface module
  SCM_Module *iface = as<SCM_Module>(scm_make_module(module->name, 31));
  iface->kind = make_sym("interface");
  iface->public_interface = module; // bidirectional

  module->public_interface = iface;

  // Populate interface obarray from exports list
  SCM_List *exp = module->exports;
  while (exp) {
    if (exp->data && is_sym(exp->data)) {
      SCM_Symbol *sym = as<SCM_Symbol>(exp->data);
      SCM *val = module_obarray_lookup(module, sym);
      if (val) {
        scm_c_hash_set_eq(wrap(iface->obarray), wrap(sym), val);
      }
    }
    exp = exp->next;
  }

  return iface;
}

// Helper function to export symbol
// True when `sym` appears in the module's export list.
static bool module_exports_symbol(SCM_Module *module, SCM_Symbol *sym) {
  for (SCM_List *exp = module->exports; exp; exp = exp->next) {
    if (!exp->data || !is_sym(exp->data)) {
      continue;
    }
    SCM_Symbol *e = as<SCM_Symbol>(exp->data);
    if (e == sym) {
      return true;
    }
    if (e->len == sym->len && e->data && sym->data &&
        memcmp(e->data, sym->data, (size_t)sym->len) == 0) {
      return true;
    }
  }
  return false;
}

void module_bind(SCM_Module *module, SCM_Symbol *sym, SCM *val) {
  if (!module) {
    return;
  }
  scm_c_hash_set_eq(wrap(module->obarray), wrap(sym), val);

  // A module's public interface and the module itself hold separate copies of
  // each exported binding, so writing one leaves the other stale. Which one a
  // given `set!` reaches depends on how the name was resolved: use-modules
  // puts the *interface* into the using module's uses list, so an imported
  // variable resolves to the interface, while code running inside the module
  // resolves to the module. Both have to end up consistent, otherwise
  // (define x 0) (export x) (set! x 1) leaves (module-ref m 'x) reporting 0.
  //
  // iface->public_interface points back at the defining module (set up in
  // scm_ensure_public_interface), which is what lets us find the other side
  // from either end.
  SCM_Module *other = module->public_interface;
  if (other) {
    // Export lists live on the defining module. If we are holding the
    // interface, `other` is the defining module; if we are holding the
    // module, `other` is the interface.
    SCM_Module *defining = other->public_interface ? other : module;
    if (module_exports_symbol(defining, sym)) {
      scm_c_hash_set_eq(wrap(other->obarray), wrap(sym), val);
    }
  }
}

void scm_module_export(SCM_Module *module, SCM_Symbol *sym) {
  // Add to export list
  SCM_List *new_export = make_list(wrap(sym));
  if (module->exports) {
    new_export->next = module->exports;
  }
  module->exports = new_export;

  // Update public interface
  SCM_Module *iface = scm_ensure_public_interface(module);
  // Use module_search_variable instead of module_obarray_lookup so that
  // re-export after use-modules works: the symbol may live in a used
  // module's obarray, not the current module's own obarray.
  SCM *val = module_search_variable(module, sym);
  if (val) {
    scm_c_hash_set_eq(wrap(iface->obarray), wrap(sym), val);
  }
}

// Update module's public interface
void scm_update_module_public_interface(SCM_Module *module) {
  // Force rebuild: clear and recreate
  module->public_interface = nullptr;
  scm_ensure_public_interface(module);
}

// C API 函数
SCM *scm_c_current_module(SCM *arg) {
  (void)arg;  // Unused
  return scm_current_module();
}

SCM *scm_c_set_current_module(SCM *module) {
  return scm_set_current_module(module);
}

// Define a variable in the current module (Guile 1.8 compatible).
// Inserts or overwrites the binding in the module's obarray.
// Returns a variable object wrapping the value.
SCM *scm_c_define(const char *name, SCM *val) {
  SCM_Symbol *sym = make_sym(name);
  SCM *module = scm_current_module();
  SCM_Module *mod = as<SCM_Module>(module);

  module_bind(mod, sym, val);

  return scm_make_variable(val);
}

// Register a C function as a Scheme procedure in the current module
// (Guile 1.8 compatible).
// req/opt/rst: number of required, optional, and rest arguments.
// If rst > 0, the function receives a list of remaining arguments.
SCM *scm_c_define_gsubr(const char *name, int req, int opt, int rst,
                        SCM *(*fcn)(void)) {
  auto func = gc_new<SCM_Function>(GC_FUNC);
  auto func_name = gc_new<SCM_Symbol>(GC_SYMBOL);
  func_name->len = strlen(name);
  func_name->data = new char[func_name->len + 1];
  memcpy(func_name->data, name, func_name->len);
  func_name->data[func_name->len] = '\0';
  func->name = func_name;
  func->func_ptr = (void *)fcn;

  if (rst) {
    func->n_args = -2;   // vararg
    func->generic = nullptr;
  } else if (opt > 0) {
    func->n_args = -2;   // treat optional-arg functions as vararg for now
    func->generic = nullptr;
  } else {
    func->n_args = req;  // 0, 1, 2, or 3
  }

  SCM *proc = wrap(func);

  // Register in current module (not g_env)
  scm_c_define(name, proc);

  return proc;
}

SCM *scm_c_resolve_module(SCM *name_arg) {
  if (!name_arg) {
    eval_error("resolve-module: expected module name");
  }
  if (!is_pair(name_arg)) {
    eval_error("resolve-module: module name must be a list");
  }
  return scm_resolve_module(as<SCM_List>(name_arg));
}

// Resolve a module by C string name (Guile 1.8 compatible).
// Parses "(foo bar)" string into a symbol list, then delegates.
SCM *scm_c_resolve_module(const char *name) {
  SCM *parsed = parse(name);
  if (!parsed || !is_pair(parsed)) {
    eval_error("scm_c_resolve_module: invalid module name: %s", name);
    return nullptr;
  }
  return scm_resolve_module(as<SCM_List>(parsed));
}

SCM *scm_c_module_lookup(SCM *module, const char *name) {
  if (!is_module(module)) {
    eval_error("scm_c_module_lookup: expected module");
    return nullptr;
  }
  SCM_Symbol *sym = make_sym(name);
  SCM_Module *mod = as<SCM_Module>(module);
  SCM *val = module_search_variable(mod, sym);
  if (!val) {
    eval_error("scm_c_module_lookup: unbound variable: %s", name);
    return nullptr;
  }
  return scm_make_variable(val);
}

SCM *scm_c_module_define(SCM *module, const char *name, SCM *val) {
  if (!is_module(module)) {
    eval_error("scm_c_module_define: expected module");
    return nullptr;
  }
  SCM_Symbol *sym = make_sym(name);
  SCM_Module *mod = as<SCM_Module>(module);
  module_bind(mod, sym, val);
  return scm_make_variable(val);
}

SCM *scm_module_lookup(SCM *module, SCM *sym) {
  if (!is_module(module)) {
    eval_error("module-lookup: expected module");
    return nullptr;
  }
  if (!is_sym(sym)) {
    eval_error("module-lookup: expected symbol");
    return nullptr;
  }
  SCM_Module *mod = as<SCM_Module>(module);
  SCM_Symbol *s = as<SCM_Symbol>(sym);
  SCM *val = module_search_variable(mod, s);
  if (!val) {
    eval_error("module-lookup: unbound variable");
    return nullptr;
  }
  return scm_make_variable(val);
}

SCM *scm_module_define(SCM *module, SCM *sym, SCM *val) {
  if (!is_module(module)) {
    eval_error("module-define: expected module");
    return nullptr;
  }
  if (!is_sym(sym)) {
    eval_error("module-define: expected symbol");
    return nullptr;
  }
  SCM_Module *mod = as<SCM_Module>(module);
  SCM_Symbol *s = as<SCM_Symbol>(sym);
  module_bind(mod, s, val);
  return scm_make_variable(val);
}

SCM *scm_c_module_ref(SCM_List *args) {
  if (!args || !args->data) {
    eval_error("module-ref: requires at least 2 arguments");
    return nullptr;
  }
  
  SCM *module = args->data;
  if (!is_module(module)) {
    eval_error("module-ref: expected module");
    return nullptr;
  }
  
  if (!args->next || !args->next->data) {
    eval_error("module-ref: expected symbol");
    return nullptr;
  }
  
  SCM *symbol = args->next->data;
  if (!is_sym(symbol)) {
    eval_error("module-ref: expected symbol");
    return nullptr;
  }
  
  // Get optional default value
  SCM *default_val = nullptr;
  if (args->next->next && args->next->next->data) {
    default_val = args->next->next->data;
  }
  
  SCM_Module *mod = as<SCM_Module>(module);
  SCM_Symbol *sym = as<SCM_Symbol>(symbol);
  
  // Special handling for %module-public-interface
  if (strcmp(sym->data, "%module-public-interface") == 0) {
    // Return the public interface module, or the module itself if no public interface exists
    if (mod->public_interface) {
      return wrap(mod->public_interface);
    } else {
      // If no public interface, return the module itself (Guile behavior)
      return module;
    }
  }
  
  // Search module (obarray, uses list, and root module)
  SCM *var = module_search_variable(mod, sym);
  if (var) {
    return var;  // Found (value can be #f)
  }
  
  // Variable not found, return default value if provided
  if (default_val) {
    return default_val;
  }
  
  eval_error("module-ref: symbol '%s' not found in module", sym->data);
  return nullptr;
}

// (module-set! module symbol value) -- bind SYMBOL in MODULE.
//
// ice-9/format.scm ends with (module-set! the-root-module 'format format) so that the
// procedure is reachable from everywhere, which needs both this and the-root-module below.
SCM *scm_c_module_set(SCM *module, SCM *symbol, SCM *value) {
  if (!is_module(module)) {
    eval_error("module-set!: expected a module");
    return nullptr;
  }
  if (!is_sym(symbol)) {
    eval_error("module-set!: expected a symbol");
    return nullptr;
  }
  SCM_Module *mod = as<SCM_Module>(module);
  SCM_Symbol *sym = as<SCM_Symbol>(symbol);
  SCM *existing = scm_module_variable(mod, sym, false);
  if (existing) {
    existing->value = value;
  } else {
    module_bind(mod, sym, value);
  }
  return value;
}

SCM *scm_c_module_bound_p(SCM *module, SCM *symbol) {
  if (!is_module(module)) {
    eval_error("module-bound?: expected module");
  }
  if (!is_sym(symbol)) {
    eval_error("module-bound?: expected symbol");
  }
  
  SCM_Module *mod = as<SCM_Module>(module);
  SCM_Symbol *sym = as<SCM_Symbol>(symbol);
  SCM *var = scm_module_variable(mod, sym, false);
  
  return var && !is_falsy(var) ? scm_bool_true() : scm_bool_false();
}

SCM *scm_c_module_p(SCM *obj) {
  return is_module(obj) ? scm_bool_true() : scm_bool_false();
}

// define-module special form
SCM *eval_define_module(SCM_Environment *env, SCM_List *l) {
  // Syntax: (define-module name [options ...])
  if (!l || !l->next || !l->next->data) {
    eval_error("define-module: missing module name");
  }
  
  SCM *name_scm = l->next->data;
  if (!is_pair(name_scm)) {
    eval_error("define-module: module name must be a list");
  }
  
  SCM_List *name = as<SCM_List>(name_scm);
  
  // Parse options (simplified version, only handle basic options)
  SCM_List *options = l->next->next;
  
  // Check if module already exists in registry (e.g., created by scm_resolve_module)
  if (!g_module_registry) {
    g_module_registry = gc_new<SCM_HashTable>(GC_HASH);
    g_module_registry->capacity = 61;
    g_module_registry->size = 0;
    g_module_registry->buckets = (SCM **)calloc(61, sizeof(SCM *));
    for (size_t i = 0; i < 61; i++) {
      g_module_registry->buckets[i] = scm_nil();
    }
  }
  
  // Use equal? comparison for module names (lists), not eq?
  SCM *existing = scm_c_hash_ref_equal(wrap(g_module_registry), wrap(name));
  bool mod_exists = (existing && !is_falsy(existing) && is_module(existing));

  SCM *module_scm;
  if (mod_exists) {
    // Module already exists (e.g., created by scm_resolve_module), use it
    module_scm = existing;
  } else {
    // Create new module
    module_scm = scm_make_module(name, 31);
    // Register module
    // Use equal? comparison for module names (lists), not eq?
    scm_c_hash_set_equal(wrap(g_module_registry), wrap(name), module_scm);
  }

  // Process options
  SCM_List *opts = options;
  while (opts) {
    SCM *kw = opts->data;
    if (is_sym(kw)) {
      const char *kw_name = as<SCM_Symbol>(kw)->data;
      // A keyword is stored as " #:name" now that keywords are distinct from plain
      // symbols; compare against the name itself.
      //
      // ice-9 files also write a bare ":use-module" -- a plain symbol with a leading colon,
      // which Guile 1.8 accepts -- so strip that too. Without it every :use-module and
      // :export in an ice-9 module was silently ignored: the option fell through every
      // branch, the dependency was never recorded, and (ice-9 cons2) could not see
      // (ice-9 prov)'s exports.
      if (kw_name[0] == ' ' && kw_name[1] == '#' && kw_name[2] == ':') kw_name += 3;
      else if (kw_name[0] == ':') kw_name += 1;

      if (strcmp(kw_name, "use-module") == 0 && opts->next) {
        // #:use-module (mod-name)
        SCM *mod_name = opts->next->data;
        if (is_pair(mod_name)) {
          SCM *resolved = scm_resolve_module(as<SCM_List>(mod_name));
          if (resolved && is_module(resolved)) {
            SCM_Module *use_mod = as<SCM_Module>(resolved);
            SCM_Module *iface = use_mod->public_interface ? use_mod->public_interface : use_mod;
            SCM_List *node = make_list(wrap(iface));
            node->next = as<SCM_Module>(module_scm)->uses;
            as<SCM_Module>(module_scm)->uses = node;
          }
        }
        opts = opts->next;
      }
      else if (strcmp(kw_name, "export") == 0) {
        // #:export sym ...
        opts = opts->next;
        while (opts && opts->data && is_sym(opts->data)) {
          scm_module_export(as<SCM_Module>(module_scm),
                            as<SCM_Symbol>(opts->data));
          opts = opts->next;
        }
        continue; // already advanced past the symbols
      }
      else if (strcmp(kw_name, "pure") == 0) {
        as<SCM_Module>(module_scm)->kind = make_sym("pure");
      }
      else if (strcmp(kw_name, "autoload") == 0 && opts->next) {
        // #:autoload (mod-name) sym ...
        // opts->next->data is the module name, e.g. (autoload-target)
        // opts->next->next... are the symbols, e.g. (lazy-func ...)
        SCM *mod_name_spec = opts->next->data;
        if (is_pair(mod_name_spec)) {
          SCM_List *mod_name = as<SCM_List>(mod_name_spec);
          // Collect symbols from opts->next->next onward
          SCM_List *sym_tail = opts->next->next;
          // Build symbol list: (sym1 sym2 ...)
          SCM_List sym_list_dummy = make_list_dummy();
          SCM_List *sym_list_tail = &sym_list_dummy;
          while (sym_tail) {
            if (sym_tail->data && is_sym(sym_tail->data)) {
              SCM_List *node = make_list(sym_tail->data);
              sym_list_tail->next = node;
              sym_list_tail = node;
            }
            sym_tail = sym_tail->next;
          }
          if (sym_list_dummy.next) {
            // Build autoload spec: (mod-name . sym-list)
            SCM_List *autoload_spec = make_list(wrap(mod_name));
            autoload_spec->next = make_list(wrap(sym_list_dummy.next));
            autoload_spec->is_dotted = false;
            // Prepend to module's autoload_specs
            SCM_List *node = make_list(wrap(autoload_spec));
            node->next = as<SCM_Module>(module_scm)->autoload_specs;
            as<SCM_Module>(module_scm)->autoload_specs = node;
          }
        }
        opts = opts->next;
      }
      else if (strcmp(kw_name, "no-backtrace") == 0) {
        // Flag stored for future use in error.cc
        as<SCM_Module>(module_scm)->kind = make_sym("no-backtrace");
      }
    }
    opts = opts->next;
  }

  // Set current module
  scm_set_current_module(module_scm);
  
  return scm_none();
}

// use-modules special form
SCM *eval_use_modules(SCM_Environment *env, SCM_List *l) {
  // Syntax: (use-modules spec ...)
  SCM_Module *current = as<SCM_Module>(scm_current_module());
  
  // l is (use-modules spec ...), so specs start from l->next
  SCM_List *specs = l->next;
  while (specs) {
    SCM *spec_scm = specs->data;
    // spec can be a module name list, e.g. (ice-9 common-list)
    if (is_pair(spec_scm)) {
      SCM_List *name = as<SCM_List>(spec_scm);
      SCM *module_scm = scm_resolve_module(name);
      print_list(name); printf("\n");
      SCM_Module *module = as<SCM_Module>(module_scm);
      
      // Get module's public interface
      SCM_Module *interface = module->public_interface;
      if (!interface) {
        // If no public interface, use module itself
        interface = module;
      }
      
      // Add to uses list
      SCM_List *new_use = make_list(wrap(interface));
      if (current->uses) {
        new_use->next = current->uses;
      }
      current->uses = new_use;
    }
    specs = specs->next;
  }
  
  return scm_none();
}

// export special form
SCM *eval_export(SCM_Environment *env, SCM_List *l) {
  // Syntax: (export symbol ...)
  SCM_Module *module = as<SCM_Module>(scm_current_module());
  
  // l is (export symbol ...), so symbols start from l->next
  SCM_List *symbols = l->next;
  while (symbols) {
    SCM *sym_scm = symbols->data;
    if (is_sym(sym_scm)) {
      scm_module_export(module, as<SCM_Symbol>(sym_scm));
    }
    symbols = symbols->next;
  }
  
  return scm_none();
}

// re-export special form
// Re-export symbols from other modules (typically imported via use-modules)
SCM *eval_re_export(SCM_Environment *env, SCM_List *l) {
  // Syntax: (re-export symbol ...)
  // Similar to export, but used to re-export symbols from other modules
  SCM_Module *module = as<SCM_Module>(scm_current_module());
  
  // l is (re-export symbol ...), so symbols start from l->next
  SCM_List *symbols = l->next;
  while (symbols) {
    SCM *sym_scm = symbols->data;
    if (is_sym(sym_scm)) {
      // Check if symbol is available in current module (from uses or obarray)
      SCM_Symbol *sym = as<SCM_Symbol>(sym_scm);
      SCM *var = module_search_variable(module, sym);
      if (!var) {
        // Symbol not found, but we still add it to exports
        // This allows re-exporting symbols that will be available later
        // (e.g., from modules that will be used)
        // In a strict implementation, we might want to error here
        // For now, we allow it for flexibility
      }
      // Add to export list regardless
      scm_module_export(module, sym);
    }
    symbols = symbols->next;
  }
  
  return scm_none();
}

// define-public special form
SCM *eval_define_public(SCM_Environment *env, SCM_List *l) {
  // Syntax: (define-public name value) or (define-public (name args ...) body ...)
  // First call regular define
  SCM *result = eval_define(env, l);
  
  // Then export symbol
  if (l->next) {
    SCM *name_scm = l->next->data;
    if (is_pair(name_scm)) {
      // (name args ...) form
      SCM_List *name_list = as<SCM_List>(name_scm);
      if (name_list && name_list->data && is_sym(name_list->data)) {
        name_scm = name_list->data;
      }
    }
    
    if (is_sym(name_scm)) {
      SCM_Symbol *sym = as<SCM_Symbol>(name_scm);
      scm_module_export(as<SCM_Module>(scm_current_module()), sym);
    }
  }
  
  return result;
}

// module-map: Apply procedure to each binding in module
// (module-map proc module) -> list of results
SCM *scm_c_module_map(SCM_List *args) {
  if (!args || !args->data) {
    eval_error("module-map: requires at least 2 arguments");
    return nullptr;
  }
  
  SCM *proc = args->data;
  if (!is_proc(proc) && !is_func(proc)) {
    eval_error("module-map: first argument must be a procedure");
    return nullptr;
  }
  
  if (!args->next || !args->next->data) {
    eval_error("module-map: requires module argument");
    return nullptr;
  }
  
  SCM *module = args->next->data;
  if (!is_module(module)) {
    eval_error("module-map: second argument must be a module");
    return nullptr;
  }
  
  SCM_Module *mod = as<SCM_Module>(module);
  
  // Collect results by iterating over module's obarray
  SCM_List *result_head = nullptr;
  SCM_List *result_tail = nullptr;
  
  // Iterate over all buckets in the hash table
  for (size_t i = 0; i < mod->obarray->capacity; i++) {
    SCM *bucket = mod->obarray->buckets[i];
    if (bucket && !is_nil(bucket)) {
      auto l = as<SCM_List>(bucket);
      while (l) {
        if (is_pair(l->data)) {
          auto entry = as<SCM_List>(l->data);
          if (entry->data && entry->next) {
            SCM *key = entry->data;  // Symbol
            SCM *value = entry->next->data;  // Variable value
            
            // Call proc with (key value)
            // Build call expression: (proc key value)
            SCM_List args_dummy = make_list_dummy();
            args_dummy.data = proc;
            auto args_tail = &args_dummy;
            
            // Wrap key in quote to prevent re-evaluation
            SCM *quoted_key = scm_list2(scm_sym_quote(), key);
            args_tail->next = make_list(quoted_key);
            args_tail = args_tail->next;
            
            // Wrap value in quote
            SCM *quoted_value = scm_list2(scm_sym_quote(), value);
            args_tail->next = make_list(quoted_value);
            
            // Build and evaluate call expression
            SCM call_expr;
            call_expr.type = SCM::LIST;
            call_expr.value = &args_dummy;
            call_expr.source_loc = nullptr;  // Mark as temporary to skip call stack tracking
            
            SCM *proc_result = eval_with_env(&g_env, &call_expr);
            
            // Append result to result list
            SCM_List *new_node = make_list(proc_result);
            if (!result_head) {
              result_head = new_node;
              result_tail = new_node;
            } else {
              result_tail->next = new_node;
              result_tail = new_node;
            }
          }
        }
        l = l->next;
      }
    }
  }
  
  return result_head ? wrap(result_head) : scm_nil();
}

// module-use!: Add module to uses list
// (module-use! module spec) -> unspecified
SCM *scm_c_module_use(SCM_List *args) {
  if (!args || !args->data) {
    eval_error("module-use!: requires at least 2 arguments");
    return nullptr;
  }
  
  SCM *module = args->data;
  if (!is_module(module)) {
    eval_error("module-use!: first argument must be a module");
    return nullptr;
  }
  
  if (!args->next || !args->next->data) {
    eval_error("module-use!: requires module spec argument");
    return nullptr;
  }
  
  SCM *spec = args->next->data;
  SCM_Module *mod = as<SCM_Module>(module);
  
  // spec can be a module name list or a module object
  SCM *use_module = nullptr;
  if (is_pair(spec)) {
    // spec is a module name list, resolve it
    SCM_List *name = as<SCM_List>(spec);
    use_module = scm_resolve_module(name);
  } else if (is_module(spec)) {
    // spec is already a module object
    use_module = spec;
  } else {
    eval_error("module-use!: second argument must be a module name list or module object");
    return nullptr;
  }
  
  if (!use_module || !is_module(use_module)) {
    eval_error("module-use!: failed to resolve module");
    return nullptr;
  }
  
  SCM_Module *use_mod = as<SCM_Module>(use_module);
  
  // Get module's public interface
  SCM_Module *interface = use_mod->public_interface;
  if (!interface) {
    // If no public interface, use module itself
    interface = use_mod;
  }
  
  // Add to uses list
  SCM_List *new_use = make_list(wrap(interface));
  if (mod->uses) {
    new_use->next = mod->uses;
  }
  mod->uses = new_use;
  
  return scm_none();
}

// Temporarily set current module, call func, restore on exit (Guile 1.8 compatible).
SCM *scm_c_call_with_current_module(SCM *module,
                                    SCM *(*func)(void *), void *data) {
  if (!is_module(module)) {
    eval_error("scm_c_call_with_current_module: expected module");
    return nullptr;
  }
  SCM *old = scm_set_current_module(module);

  SCM *result = func(data);

  scm_set_current_module(old);
  return result;
}

// Create (or resolve) a module and optionally run an init function (Guile 1.8 compatible).
SCM *scm_c_define_module(const char *name,
                         void (*init)(void *), void *data) {
  SCM *parsed = parse(name);
  if (!parsed || !is_pair(parsed)) {
    eval_error("scm_c_define_module: invalid module name: %s", name);
    return nullptr;
  }
  SCM_List *name_list = as<SCM_List>(parsed);

  SCM *module = scm_resolve_module(name_list);
  if (!module || !is_module(module)) {
    eval_error("scm_c_define_module: failed to resolve module: %s", name);
    return nullptr;
  }

  if (init) {
    SCM *old = scm_current_module();
    g_current_module = module;
    init(data);
    g_current_module = old;
  }

  return module;
}

// (set-module-binder! module proc)
SCM *scm_c_set_module_binder(SCM *module, SCM *proc) {
  if (!is_module(module)) {
    eval_error("set-module-binder!: expected module");
  }
  if (!is_proc(proc)) {
    eval_error("set-module-binder!: expected procedure");
  }
  SCM_Module *mod = as<SCM_Module>(module);
  mod->binder = as<SCM_Procedure>(proc);
  return scm_none();
}

// Use (import) a module from C (Guile 1.8 compatible).
void scm_c_use_module(const char *name) {
  SCM *parsed = parse(name);
  if (!parsed || !is_pair(parsed)) {
    eval_error("scm_c_use_module: invalid module name: %s", name);
    return;
  }
  SCM *module = scm_resolve_module(as<SCM_List>(parsed));
  if (!module || !is_module(module)) {
    eval_error("scm_c_use_module: module not found: %s", name);
    return;
  }

  SCM *current = scm_current_module();
  SCM_Module *mod = as<SCM_Module>(current);

  // Resolve through public_interface (like eval_use_modules and scm_c_module_use do)
  SCM_Module *use_mod = as<SCM_Module>(module);
  SCM_Module *interface = use_mod->public_interface;
  if (!interface) {
    interface = use_mod;
  }

  // Add to uses list (prepend)
  SCM_List *node = make_list(wrap(interface));
  node->next = mod->uses;
  mod->uses = node;
}

// Register file-static module variables as GC roots
void register_module_roots() {
  gc_register_root(&g_current_module, "g_current_module");
  gc_register_root((SCM **)&g_module_registry, "g_module_registry");
}

void init_modules() {
  // Create root module
  SCM_List *name = make_list(wrap(make_sym("pscm-user")));
  g_root_module = scm_make_module(name, 31);
  g_current_module = g_root_module;
  
  // Initialize module registry
  g_module_registry = gc_new<SCM_HashTable>(GC_HASH);
  g_module_registry->capacity = 61;
  g_module_registry->size = 0;
  g_module_registry->buckets = (SCM **)calloc(61, sizeof(SCM *));
  for (size_t i = 0; i < 61; i++) {
    g_module_registry->buckets[i] = scm_nil();
  }
  
  // Register root module
  // Use equal? comparison for module names (lists), not eq?
  scm_c_hash_set_equal(wrap(g_module_registry), wrap(name), g_root_module);
  
  // Register built-in functions
  scm_define_function("current-module", 0, 0, 0, scm_c_current_module);
  scm_define_function("set-current-module", 1, 0, 0, scm_c_set_current_module);
  scm_define_function("resolve-module", 1, 0, 0, +[](SCM *name_arg) -> SCM * { return scm_c_resolve_module(name_arg); });
  // (resolve-interface '(foo bar)) -> the module's public interface.
  //
  // Guile exposes this separately from resolve-module because a module's
  // internals are private; only its exported bindings are visible through the
  // interface. module-use! / use-modules operate on the interface, not on the
  // module itself. pscm already builds the interface lazily in
  // scm_ensure_public_interface() for use-modules, so this only exposes it.
  scm_define_function("resolve-interface", 1, 0, 0, +[](SCM *name_arg) -> SCM * {
    SCM *mod = scm_c_resolve_module(name_arg);
    if (!mod || !is_module(mod)) {
      return mod;
    }
    return wrap((SCM_Module *)scm_ensure_public_interface(as<SCM_Module>(mod)));
  });
  scm_define_vararg_function("module-ref", scm_c_module_ref);
  scm_define_function("module-bound?", 2, 0, 0, scm_c_module_bound_p);
  scm_define_function("module-set!", 3, 0, 0, scm_c_module_set);
  // the-root-module is a *variable* holding the module, not a procedure: ice-9 writes
  // (module-set! the-root-module 'format format).
  if (g_root_module) {
    module_bind(as<SCM_Module>(g_root_module), make_sym("the-root-module"), g_root_module);
  }
  scm_define_function("module?", 1, 0, 0, scm_c_module_p);
  scm_define_vararg_function("module-map", scm_c_module_map);
  scm_define_vararg_function("module-use!", scm_c_module_use);
  scm_define_function("set-module-binder!", 2, 0, 0, scm_c_set_module_binder);
}

