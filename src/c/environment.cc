#include "pscm.h"
#include "runtime.h"
#include "eval.h"  // For g_current_eval_context and get_source_location_str
#include <cstring>

// ---------------------------------------------------------------------------
// Per-environment hash index
// ---------------------------------------------------------------------------
//
// Built lazily once a frame's entry count exceeds ENV_INDEX_THRESHOLD. Small
// frames (a lambda's two or three bindings) are faster to scan linearly than
// to hash, and the index would dominate their allocation cost.
namespace {

const size_t ENV_INDEX_THRESHOLD = 12;

size_t env_sym_hash(SCM_Symbol *sym) {
  // Pointers are already well distributed; mix in the length to break up
  // aligned allocations.
  uintptr_t h = reinterpret_cast<uintptr_t>(sym);
  h ^= h >> 33;
  h *= 0xff51afd7ed558ccdULL;
  h ^= h >> 33;
  return (size_t)h;
}

void env_index_put(SCM_Environment *env, SCM_Environment::Entry *entry) {
  if (!env->index || !entry->sym) {
    return;
  }
  size_t mask = env->index_cap - 1;
  size_t slot = env_sym_hash(entry->sym) & mask;
  while (env->index[slot]) {
    if (env->index[slot]->sym == entry->sym) {
      env->index[slot] = entry;  // redefinition: point at the newest entry
      return;
    }
    slot = (slot + 1) & mask;
  }
  env->index[slot] = entry;
  env->index_count++;
}

void env_index_grow(SCM_Environment *env) {
  size_t old_cap = env->index_cap;
  SCM_Environment::Entry **old = env->index;
  env->index_cap = old_cap ? old_cap * 2 : 64;
  env->index = (SCM_Environment::Entry **)calloc(env->index_cap, sizeof(SCM_Environment::Entry *));
  env->index_count = 0;
  if (!env->index) {
    env->index_cap = 0;
    return;
  }
  if (old) {
    for (size_t i = 0; i < old_cap; i++) {
      if (old[i]) {
        env_index_put(env, old[i]);
      }
    }
    free(old);
  }
}

SCM_Environment::Entry *env_index_get(SCM_Environment *env, SCM_Symbol *sym) {
  if (!env->index || !sym) {
    return nullptr;
  }
  size_t mask = env->index_cap - 1;
  size_t slot = env_sym_hash(sym) & mask;
  while (env->index[slot]) {
    if (env->index[slot]->sym == sym) {
      return env->index[slot];
    }
    slot = (slot + 1) & mask;
  }
  return nullptr;
}

} // namespace


SCM_Environment::Entry *scm_env_search_entry(SCM_Environment *env, SCM_Symbol *sym, bool search_parent) {
  // Iterative, not recursive.
  //
  // Every variable reference walks the lexical chain one frame at a time, and the
  // frame usually does not contain the name (a call to a global, or anything
  // bound further out), so this is entered once per frame per lookup. The
  // recursion was a tail call the compiler could not merge across the indexed and
  // unindexed paths.
  for (;;) {
  SCM_DEBUG_SYMTBL("search %p\n", env);
  // Hash fast path for frames large enough to have an index. Same answer as the
  // linear walk below, in constant time.
  if (env->index) {
    if (auto hit = env_index_get(env, sym)) {
      return hit;
    }
    if (search_parent && env->parent) {
      env = env->parent;
      continue;
    }
    return nullptr;
  }
  auto l = env->dummy.next;
  while (l) {
    // Fast path: interned symbols compare by address. This is the hottest loop
    // in the interpreter -- every variable reference walks it.
    bool hit = false;
    if (l->data && sym) {
      if (l->data->sym == sym) {
        hit = true;
      } else if (!l->data->sym && sym->data) {
        hit = false;  // entries without a symbol cannot be matched
      }
    }
    if (hit) {
      SCM_DEBUG_SYMTBL("find %s\n", sym->data);
      if (debug_enabled) {
        printf("  ->  ");
        if (l->data->value) {
          print_ast(l->data->value);
        } else {
          printf("<null>");
        }
        printf("\n");
      }

      return l->data;
    }
    l = l->next;
  }
  if (search_parent && env->parent) {
    env = env->parent;
    continue;
  }
  return nullptr;
  }
}

void scm_env_insert(SCM_Environment *env, SCM_Symbol *sym, SCM *value, bool search_parent) {
  auto entry = scm_env_search_entry(env, sym, search_parent);
  if (entry) {
    entry->value = value;
    return;
  }
  // One allocation per binding: the Entry lives inside its List node, and the
  // name is borrowed from the interned symbol rather than copied.
  // Allocated from the collector, not with new.
  //
  // Every call binds its parameters, so a loop that calls anything allocated one
  // node per binding per iteration with `new`, and sweep_env released each with
  // `delete`: sampling put free_tiny/tiny_free_no_lock inside sweep_env, reached
  // from bind_procedure_args (894 of 2583 samples). Bump-allocating them makes
  // binding cheap and lets a frame's nodes be reclaimed together.
  auto node = (SCM_Environment::List *)gc_alloc(GC_ENV_NODE, sizeof(SCM_Environment::List));
  node->data_store.sym = sym;
  node->data_store.value = value;
  node->data = &node->data_store;
  entry = node->data;
  node->next = env->dummy.next;
  env->dummy.next = node;

  // Maintain the accelerator. Frames smaller than the threshold keep using the
  // linear walk, which is cheaper than hashing for a handful of bindings.
  if (!env->index) {
    size_t n = 0;
    for (auto it = env->dummy.next; it; it = it->next) {
      n++;
    }
    if (n > ENV_INDEX_THRESHOLD) {
      env_index_grow(env);
      for (auto it = env->dummy.next; it; it = it->next) {
        env_index_put(env, it->data);
      }
    }
  } else {
    if ((env->index_count + 1) * 10 >= env->index_cap * 7) {
      env_index_grow(env);
    }
    env_index_put(env, entry);
  }
}

SCM *scm_env_exist(SCM_Environment *env, SCM_Symbol *sym) {
  // Search only in current environment (no parent search)
  // This ensures local bindings take precedence over parent bindings
  auto entry = scm_env_search_entry(env, sym, /*search_parent=*/false);
  if (entry) {
    return entry->value;  // Value can be null (e.g., for #f)
  }
  return nullptr;
}

SCM *scm_env_search(SCM_Environment *env, SCM_Symbol *sym) {
  // 1. Walk the lexical chain: this environment first, then its parents.
  //
  // A separate "current environment only" lookup used to run first and then the
  // same environment was handed to the parent-searching walk below, so every
  // name resolving in the local frame was looked up twice. The walk already
  // visits this environment first and in the same order, so it gives identical
  // precedence -- and scm_env_exist() returned a value where this returns an
  // entry, so the first check could not even distinguish an unbound name from
  // one bound to #f.
  auto entry = scm_env_search_entry(env, sym, /*search_parent=*/true);
  if (entry) {
    return entry->value;  // Value can be null (e.g., for #f)
  }

  // 2.5. Search the module baked into the environment chain (if any).
  // This finds module-private variables (e.g. cur-props in tm-define.scm)
  // during evaluation of code loaded inside that module.  The module is
  // set by make_module_environment when the module's file is loaded.
  // We walk the parent chain to find the first non-null module pointer;
  // child environments inherit it from make_module_environment via make_env.
  {
    SCM_Environment *e = env;
    while (e) {
      if (e->module) {
        SCM *var = module_search_variable(e->module, sym);
        if (var) {
          return var;
        }
        break;  // found a module but symbol wasn't in it; don't check again
      }
      e = e->parent;
    }
  }

  // 3. If current module exists, search in module (module bindings override global)
  // This is important: when define is used in a module, it should shadow global bindings
  // But module bindings come after lexical bindings (let/lambda)
  SCM *current_mod = scm_current_module();
  if (current_mod && is_module(current_mod)) {
    SCM_Module *module = as<SCM_Module>(current_mod);
    SCM *var = module_search_variable(module, sym);
    if (var) {
      return var;  // Found (value can be #f)
    }
  }
  
  // 4. Finally, search in global environment (g_env) if we haven't found it yet
  // This ensures built-in functions registered via scm_define_function are accessible
  // This is needed because when env != &g_env, we need to check g_env for built-ins
  // When env == &g_env, we've already searched it in step 1 and 2, so this is a fallback
  // for cases where the symbol might be in g_env but not found in the current search path
  if (env != &g_env) {
    auto global_entry = scm_env_search_entry(&g_env, sym, /*search_parent=*/false);
    if (global_entry) {
      return global_entry->value;  // Value can be null (e.g., for #f)
    }
  }

  // Try to get source location from current eval context for debugging
  const char *loc_str = nullptr;
  if (g_current_eval_context) {
    loc_str = get_source_location_str(g_current_eval_context);
  }

  if (loc_str) {
    SCM_ERROR_SYMTBL("find %s, not found (at %s)\n", sym->data, loc_str);
  } else {
    SCM_ERROR_SYMTBL("find %s, not found\n", sym->data);
  }
  return nullptr;
}