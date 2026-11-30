#include "pscm.h"
#include <string>
#include "runtime.h"
#include "eval.h"
#include <string.h>
#include <stdio.h>

// Helper macro to define singleton SCM values
#define DEFINE_SCM_SINGLETON(func_name, type_val, value_val) \
  SCM *scm_##func_name() { \
    static SCM *value = nullptr; \
    if (!value) { \
      value = gc_new<SCM>(GC_SCM); \
      value->type = SCM::type_val; \
      value->value = value_val; \
      gc_register_root(&value, "scm_" #func_name); \
    } \
    return value; \
  }

DEFINE_SCM_SINGLETON(none, NONE, nullptr)
DEFINE_SCM_SINGLETON(nil, NIL, nullptr)
DEFINE_SCM_SINGLETON(bool_false, BOOL, 0)
DEFINE_SCM_SINGLETON(bool_true, BOOL, (void *)1)

// ---------------------------------------------------------------------------
// Symbol interning
// ---------------------------------------------------------------------------
//
// Every symbol with the same spelling must be the same object. Without that,
// comparing two symbols means strcmp, which is what is_sym_val() does 29
// times per special form and what the environment lookup does for every
// variable reference.
//
// The table is a plain open-addressed array of symbol pointers, deliberately
// not GC-allocated: it is bookkeeping, not Scheme data. The array of live
// entries is registered with the collector, so an interned symbol is never
// swept even when no Scheme object refers to it -- otherwise the table could
// retain a dangling pointer to a freed symbol, and sweep_symbol() would have
// already deleted its character data.
#define SYM_INTERN_CAPACITY 8192
static SCM_Symbol **g_sym_intern = nullptr;
static size_t g_sym_intern_cap = 0;
static size_t g_sym_intern_count = 0;

static size_t sym_hash(const char *data, size_t len) {
  // FNV-1a; good distribution on the short identifiers Scheme sees.
  size_t h = 1469598103934665603ULL;
  for (size_t i = 0; i < len; i++) {
    h ^= (unsigned char)data[i];
    h *= 1099511628211ULL;
  }
  return h;
}

static void sym_intern_init() {
  if (g_sym_intern) {
    return;
  }
  g_sym_intern_cap = SYM_INTERN_CAPACITY;
  g_sym_intern = (SCM_Symbol **)calloc(g_sym_intern_cap, sizeof(SCM_Symbol *));
  // The intern table is scanned explicitly by the collector (see
  // gc_set_symbol_intern). Registering it with gc_register_root() would only
  // mark the single object at *ptr -- i.e. element 0 -- and would additionally
  // go stale when the table is resized, because the registry stores the array
  // address rather than the address of the variable.
  gc_set_symbol_intern(g_sym_intern, g_sym_intern_cap);
}

// Grow and rehash when the table passes 70% occupancy. The old array is not
// freed because the collector still scans it; it is simply abandoned.
static void sym_intern_grow() {
  size_t old_cap = g_sym_intern_cap;
  SCM_Symbol **old = g_sym_intern;
  g_sym_intern_cap = old_cap * 2;
  g_sym_intern = (SCM_Symbol **)calloc(g_sym_intern_cap, sizeof(SCM_Symbol *));
  for (size_t i = 0; i < old_cap; i++) {
    SCM_Symbol *s = old[i];
    if (!s) {
      continue;
    }
    size_t slot = sym_hash(s->data, (size_t)s->len) & (g_sym_intern_cap - 1);
    while (g_sym_intern[slot]) {
      slot = (slot + 1) & (g_sym_intern_cap - 1);
    }
    g_sym_intern[slot] = s;
  }
  // Re-point the collector at the new array; the old one is abandoned.
  gc_set_symbol_intern(g_sym_intern, g_sym_intern_cap);
}

static SCM_Symbol *sym_intern_lookup(const char *data, size_t len) {
  sym_intern_init();
  if ((g_sym_intern_count + 1) * 10 >= g_sym_intern_cap * 7) {
    sym_intern_grow();
  }
  size_t mask = g_sym_intern_cap - 1;
  size_t slot = sym_hash(data, len) & mask;
  while (g_sym_intern[slot]) {
    SCM_Symbol *s = g_sym_intern[slot];
    if ((size_t)s->len == len && memcmp(s->data, data, len) == 0) {
      return s;
    }
    slot = (slot + 1) & mask;
  }
  return nullptr;
}

static void sym_intern_insert(SCM_Symbol *sym) {
  size_t mask = g_sym_intern_cap - 1;
  size_t slot = sym_hash(sym->data, (size_t)sym->len) & mask;
  while (g_sym_intern[slot]) {
    slot = (slot + 1) & mask;
  }
  g_sym_intern[slot] = sym;
  g_sym_intern_count++;
}

// symbol-append: concatenate the spellings of its arguments.
//
// Present in Guile 1.8.8 and absent here. Interning is done by make_sym, so
// (symbol-append 'foo 'bar) and 'foobar are the same object, as they must be.
SCM *scm_c_symbol_append(SCM_List *args) {
  std::string acc;
  for (SCM_List *p = args; p; p = p->next) {
    if (!p->data || !is_sym(p->data)) {
      eval_error("symbol-append: expected symbols");
      return nullptr;
    }
    SCM_Symbol *sym = as<SCM_Symbol>(p->data);
    if (sym->data) {
      acc += sym->data;
    }
  }
  return wrap(make_sym(acc.c_str()));
}

SCM_Symbol *make_sym(const char *data) {
  size_t len = strlen(data);
  if (SCM_Symbol *existing = sym_intern_lookup(data, len)) {
    return existing;
  }
  auto sym = gc_new<SCM_Symbol>(GC_SYMBOL);
  sym->data = new char[len + 1];
  memcpy(sym->data, data, len);
  sym->data[len] = '\0';
  sym->len = (int)len;
  sym_intern_insert(sym);
  return sym;
}

// Helper macro to define symbol singleton functions
#define DEFINE_SYMBOL_SINGLETON(func_name, symbol_name) \
  SCM *scm_sym_##func_name() { \
    static SCM *value = nullptr; \
    if (!value) { \
      value = wrap(make_sym(symbol_name)); \
      gc_register_root(&value, "scm_sym_" #func_name); \
    } \
    return value; \
  }

DEFINE_SYMBOL_SINGLETON(let, "let")
DEFINE_SYMBOL_SINGLETON(quote, "quote")
DEFINE_SYMBOL_SINGLETON(quasiquote, "quasiquote")
DEFINE_SYMBOL_SINGLETON(unquote, "unquote")
DEFINE_SYMBOL_SINGLETON(unquote_splicing, "unquote-splicing")
DEFINE_SYMBOL_SINGLETON(letrec, "letrec")
DEFINE_SYMBOL_SINGLETON(set, "set!")
DEFINE_SYMBOL_SINGLETON(lambda, "lambda")

SCM *create_sym(const char *data, int len) {
  if (len < 0) {
    return nullptr;
  }
  if (SCM_Symbol *existing = sym_intern_lookup(data, (size_t)len)) {
    return wrap(existing);
  }
  SCM_Symbol *sym = gc_new<SCM_Symbol>(GC_SYMBOL);
  sym->data = new char[len + 1];
  memcpy(sym->data, data, len);
  sym->data[len] = '\0';  // Ensure null terminator
  sym->len = len;
  sym_intern_insert(sym);
  SCM *scm = wrap((SCM_Symbol *)sym);
  scm->source_loc = nullptr;  // Initialize to nullptr
  return scm;
}

// (gensym) or (gensym prefix).
//
// Guile's prefix argument is optional (SCM_DEFINE ("gensym", 0, 1, 0)) and its default is
// " g". Without it psyntax could not load: its gen-var calls (gensym prefix) for every
// lambda or let it expands, so (sc-expand '(lambda (x) x)) raised wrong-number-of-args
// while (sc-expand '(if 1 2 3)) worked.
SCM *scm_c_gensym(SCM_List *args) {
  static int index = 0;
  char number[32];
  snprintf(number, sizeof(number), "%d", index++);
  const char *prefix = " g";
  if (args && !is_nil(wrap(args)) && args->data) {
    if (is_str(args->data)) {
      prefix = as<SCM_String>(args->data)->data;
    } else if (is_sym(args->data)) {
      prefix = as<SCM_Symbol>(args->data)->data;
    }
  }
  std::string buf(prefix);
  buf += number;
  return wrap(make_sym(buf.c_str()));
}

// Note: scm_from_c_string is now defined in string.cc

// symbol->string: Convert symbol to string
SCM *scm_c_symbol_to_string(SCM *sym) {
  if (!is_sym(sym)) {
    eval_error("symbol->string: expected symbol");
    return nullptr;
  }
  auto s = as<SCM_Symbol>(sym);
  return scm_from_c_string(s->data, s->len);
}

// scm_symbol_to_string: C API version (same as scm_c_symbol_to_string)
SCM *scm_symbol_to_string(SCM *sym) {
  return scm_c_symbol_to_string(sym);
}

// scm_from_locale_symbol: Create symbol from C locale string
SCM *scm_from_locale_symbol(const char *sym) {
  if (!sym) {
    eval_error("scm_from_locale_symbol: sym is null");
    return nullptr;
  }
  return create_sym(sym, (int)strlen(sym));
}

// scm_from_locale_symboln: Create symbol from C locale string with specified length
SCM *scm_from_locale_symboln(const char *sym, size_t len) {
  if (!sym) {
    eval_error("scm_from_locale_symboln: sym is null");
    return nullptr;
  }
  
  // If len is (size_t)-1, use strlen
  if (len == (size_t)-1) {
    len = strlen(sym);
  }
  
  return create_sym(sym, (int)len);
}

// string->symbol: Convert string to symbol
SCM *scm_c_string_to_symbol(SCM *str) {
  if (!is_str(str)) {
    eval_error("string->symbol: expected string");
    return nullptr;
  }
  auto s = as<SCM_String>(str);
  return create_sym(s->data, s->len);
}

void init_symbol() {
  scm_define_vararg_function("gensym", scm_c_gensym);
  scm_define_function("symbol->string", 1, 0, 0, scm_c_symbol_to_string);
  scm_define_function("string->symbol", 1, 0, 0, scm_c_string_to_symbol);
  scm_define_vararg_function("symbol-append", scm_c_symbol_append);
}

