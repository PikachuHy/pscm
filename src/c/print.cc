#include "pscm.h"
#include "runtime.h"
#include "smob.h"
#include "error.h"

// Print context to track if we're inside a quasiquote expression
struct PrintContext {
  bool in_quasiquote;
  bool in_unquote;
  
  PrintContext() : in_quasiquote(false), in_unquote(false) {}
  PrintContext(bool in_qq, bool in_unq = false) : in_quasiquote(in_qq), in_unquote(in_unq) {}
};

// Helper function to initialize a print state (compatible with Guile 1.8)
static void init_print_state(scm_print_state *pstate, bool write_mode) {
  pstate->handle = nullptr;
  pstate->revealed = 0;
  pstate->writingp = write_mode ? 1 : 0;
  pstate->fancyp = 0;
  pstate->level = 0;
  pstate->length = 0;
  pstate->hot_ref = nullptr;
  pstate->list_offset = 0;
  pstate->top = 0;
  pstate->ceiling = 0;
  pstate->ref_vect = nullptr;
  pstate->highlight_objects = nullptr;
}

// Format a double the way Guile 1.8 prints one: %.15g, with the exponent written
// without a sign for positive powers and without leading zeros.
static void format_guile_double(double val) {
  char buf[64];
  snprintf(buf, sizeof buf, "%.15g", val);
  char *e = strchr(buf, 'e');
  if (!e) {
    // No exponent: make sure the value still reads as a float.
    printf("%s%s", buf, strchr(buf, '.') ? "" : ".0");
    return;
  }
  *e = '\0';
  char *exp_part = e + 1;
  bool neg = (*exp_part == '-');
  if (*exp_part == '-' || *exp_part == '+') exp_part++;
  while (*exp_part == '0' && exp_part[1] != '\0') exp_part++;
  bool has_point = strchr(buf, '.') != nullptr;
  printf("%s%s%s%s", buf, has_point ? "" : ".0", neg ? "e-" : "e", exp_part);
}

// Forward declarations
static void _print_list(SCM_List *l, bool nested, bool write_mode, const PrintContext &ctx);
static void _print_ast_with_context(SCM *ast, bool write_mode, const PrintContext &ctx);

void print_ast(SCM *ast, bool write_mode) {
  PrintContext ctx;
  _print_ast_with_context(ast, write_mode, ctx);
}

static void _print_ast_with_context(SCM *ast, bool write_mode, const PrintContext &ctx) {
  // Safety check: validate ast pointer and type before processing
  if (!ast) {
    printf("<null>");
    return;
  }
  
  // Check if type is valid (within enum range)
  if (ast->type < SCM::NONE || ast->type > SCM::VARIABLE) {
    // Invalid type - print error message instead of crashing
    printf("<invalid-type:%d(0x%x)@%p>", ast->type, ast->type, (void *)ast);
    return;
  }
  
  if (is_proc(ast)) {
    auto proc = as<SCM_Procedure>(ast);
    printf("#<");
    if (proc->name) {
      printf("procedure %s ", proc->name->data);
    } else {
      printf("procedure #f ");
    }
    print_list(proc->args);
    printf(">");
    return;
  }
  if (is_func(ast)) {
    auto func = as<SCM_Function>(ast);
    assert(func->name);
    printf("#<%s %s>", func->generic ? "primitive-generic" : "builtin-func", func->name->data);
    return;
  }
  if (is_cont(ast)) {
    auto cont = as<SCM_Continuation>(ast);
    printf("#<continuation@%p>", cont);
    return;
  }
  if (is_num(ast)) {
    int64_t num = (int64_t)ast->value;
    printf("%lld", num);
    return;
  }
  if (is_float(ast)) {
    double val = ptr_to_double(ast->value);
    // Printed the way Guile prints it: 15 significant digits, and an exponent without
    // the C library's "+" or leading zeros.
    //
    // This was %.14g, on a comment claiming that matched Guile -- it does not.
    // 3.141592653589793 came out as 3.1415926535898 and 1.7976931348623157e308 as
    // 1.7976931348623e+308, so a round trip through the reader lost the low digit and
    // any program comparing printed output against Guile's disagreed.
    if (val != val || val * 2 == val) {
      // nan and inf, and zero, which must keep its decimal point: the int64 cast
      // below turns 0.0 and -0.0 into 0 and loses the sign.
      format_guile_double(val);
      return;
    }
    if (val == (double)(int64_t)val) {
      // Integer value stored as float: print with .0 to show it's a float
      printf("%.1f", val);
    } else {
      format_guile_double(val);
    }
    return;
  }
  if (is_ratio(ast)) {
    SCM_Rational *rat = as<SCM_Rational>(ast);
    printf("%lld/%lld", rat->numerator, rat->denominator);
    return;
  }
  if (is_char(ast)) {
    char ch = ptr_to_char(ast->value);
    // write_mode: print as #\A, #\., etc. (write format)
    // !write_mode: print as A, ., etc. (display format)
    if (write_mode) {
      // Write format: #\A, #\., #\space, etc.
      // Follow guile convention: space -> #\space, newline -> #\newline, tab -> #\ht
      if (ch == ' ') {
        printf("#\\space");
      } else if (ch == '\n') {
        printf("#\\newline");
      } else if (ch == '\t') {
        printf("#\\ht");
      } else {
        printf("#\\%c", ch);
      }
    } else {
      // Display format: just the character
      printf("%c", ch);
    }
    return;
  }
  if (is_sym(ast)) {
    auto sym = as<SCM_Symbol>(ast);
    const char *name = sym->data ? sym->data : "";
    // A keyword's reserved form is " #:name"; write it back as `#:name`.
    if (name[0] == ' ' && name[1] == '#' && name[2] == ':') {
      printf("%s", name + 1);
      return;
    }
    // Ordinary symbols keep their name, including a leading colon. Guile 1.8 treats
    // `:foo` as a plain symbol and prints it back as `:foo`; printing it as `#:foo`
    // made it look like a keyword, which in Guile is a different object entirely.
    // Keywords are written `#:foo` by the reader into the reserved " #:name" form and
    // printed below.
    // A symbol whose name would not read back as one symbol goes in Guile's
    // #{...}# escape.
    //
    // (write (string->symbol "a b")) printed `a b`, which reads back as *two*
    // symbols -- the name did not survive a round trip, and read/write is the only
    // way a program has to persist them.
    if (write_mode) {
      bool needs_escape = name[0] == '\0';
      for (const char *c = name; *c && !needs_escape; c++) {
        if (*c == ' ' || *c == '\t' || *c == '\n' || *c == '(' || *c == ')'
            || *c == '"' || *c == ';' || *c == '\'' || *c == '|') {
          needs_escape = true;
        }
      }
      if (needs_escape) {
        printf("#{");
        for (const char *c = name; *c; c++) {
          if (*c == ' ' || *c == '\t' || *c == '\n' || *c == '(' || *c == ')'
              || *c == '"' || *c == ';' || *c == '\'' || *c == '|') {
            printf("\\");
          }
          putchar(*c);
        }
        printf("}#");
        return;
      }
    }
    printf("%s", name);
    return;
  }
  if (is_str(ast)) {
    auto str = as<SCM_String>(ast);
    if (write_mode) {
      // Write format: with quotes and escaped special characters
      printf("\"");
      for (size_t i = 0; i < str->len; i++) {
        char c = str->data[i];
        switch (c) {
          case '\\': printf("\\\\"); break;
          case '"': printf("\\\""); break;
          case '\n': printf("\\n"); break;
          case '\t': printf("\\t"); break;
          case '\r': printf("\\r"); break;
          default:
            if (c >= 32 && c < 127) {
              printf("%c", c);
            } else {
              // For non-printable characters, use octal escape
              printf("\\%03o", (unsigned char)c);
            }
            break;
        }
      }
      printf("\"");
    } else {
      // Display format: without quotes
      printf("%s", str->data);
    }
    return;
  }
  if (is_port(ast)) {
    auto port = as<SCM_Port>(ast);
    printf("#<");
    if (port->is_input) {
      printf("input");
    } else {
      printf("output");
    }
    if (port->port_type == PORT_FILE_INPUT || port->port_type == PORT_FILE_OUTPUT) {
      printf(": file");
    } else if (port->port_type == PORT_STRING_INPUT || port->port_type == PORT_STRING_OUTPUT) {
      printf(": string");
    }
    printf(" port>");
    return;
  }
  if (is_pair(ast)) {
    auto l = as<SCM_List>(ast);
    if (!l) {
      type_error(ast, "pair");
      return;
    }
    // Propagate the caller's mode to the elements.
    //
    // This always used write mode for pairs, so (display (list #\a)) printed
    // (#\a) where Guile prints (a): display must print a character inside a list
    // the same way it prints one on its own. The note that write mode was chosen
    // to match test expectations suggests some test relies on the old behaviour,
    // so the full suite is the check on this change.
    _print_list(l, false, write_mode, ctx);
    return;
  }
  if (is_vector(ast)) {
    auto vec = as<SCM_Vector>(ast);
    printf("#(");
    for (size_t i = 0; i < vec->length; i++) {
      if (i > 0) {
        printf(" ");
      }
      // Pass context to vector elements
      _print_ast_with_context(vec->elements[i], write_mode, ctx);
    }
    printf(")");
    return;
  }
  if (is_nil(ast)) {
    printf("()");
    return;
  }
  if (is_none(ast)) {
    printf("none");
    return;
  }
  if (is_smob(ast)) {
    SCM_Smob *s = as<SCM_Smob>(ast);
    SCM_SmobDescriptor *desc = scm_get_smob_descriptor(s->tag);
    
    // Create and initialize a print state for this print operation
    scm_print_state pstate;
    init_print_state(&pstate, write_mode);
    
    // Use nullptr for port (stdout is used by default)
    SCM *port = nullptr;
    
    if (desc && desc->print) {
      desc->print(ast, port, &pstate);
    } else {
      // Use default print function from smob.cc
      default_smob_print(ast, port, &pstate);
    }
    return;
  }
  if (is_bool(ast)) {
    printf("%s", ast->value ? "#t" : "#f");
    return;
  }
  if (is_macro(ast)) {
    auto macro = as<SCM_Macro>(ast);
    printf("#<macro!");
    if (macro->name) {
      printf(" %s", macro->name->data);
    }
    printf(">");
    return;
  }
  if (is_hash_table(ast)) {
    auto hash_table = as<SCM_HashTable>(ast);
    printf("#<hash-table %zu/%zu>", hash_table->size, hash_table->capacity);
    return;
  }
  if (is_promise(ast)) {
    auto promise = as<SCM_Promise>(ast);
    printf("#<promise");
    if (promise->is_forced) {
      printf(" forced");
    } else {
      printf(" pending");
    }
    printf(">");
    return;
  }
  if (is_module(ast)) {
    auto module = as<SCM_Module>(ast);
    printf("#<");
    // Print module kind (default to "module")
    if (module->kind) {
      printf("%s", module->kind->data);
    } else {
      printf("module");
    }
    // Print module name if available
    if (module->name) {
      printf(" ");
      _print_list(module->name, false, true, ctx);
    }
    // Print module address in hex
    printf(" %p", (void *)module);
    printf(">");
    return;
  }
  if (is_variable(ast)) {
    auto var = as<SCM_Variable>(ast);
    printf("#<variable %p", (void *)var);
    if (var->value) {
      printf(" value: ");
      _print_ast_with_context(var->value, write_mode, ctx);
    } else {
      printf(" unbound");
    }
    printf(">");
    return;
  }
  // Enhanced error reporting for unsupported types
  fprintf(stderr, "%s:%d: Error: unsupported type value %d (0x%x)\n", 
          __FILE__, __LINE__, ast->type, ast->type);
  fprintf(stderr, "  AST pointer: %p\n", (void *)ast);
  if (ast) {
    fprintf(stderr, "  Type enum values: NONE=%d, NIL=%d, LIST=%d, PROC=%d, CONT=%d, FUNC=%d, NUM=%d, FLOAT=%d, CHAR=%d, BOOL=%d, SYM=%d, STR=%d, MACRO=%d, HASH_TABLE=%d, RATIO=%d, VECTOR=%d, PORT=%d, PROMISE=%d, MODULE=%d, SMOB=%d, VARIABLE=%d\n",
            (int)SCM::NONE, (int)SCM::NIL, (int)SCM::LIST, (int)SCM::PROC, (int)SCM::CONT, 
            (int)SCM::FUNC, (int)SCM::NUM, (int)SCM::FLOAT, (int)SCM::CHAR, (int)SCM::BOOL,
            (int)SCM::SYM, (int)SCM::STR, (int)SCM::MACRO, (int)SCM::HASH_TABLE, (int)SCM::RATIO,
            (int)SCM::VECTOR, (int)SCM::PORT, (int)SCM::PROMISE, (int)SCM::MODULE, (int)SCM::SMOB, (int)SCM::VARIABLE);
  }
  fflush(stderr);
  eval_error("unsupported type value %d in print", (int)ast->type);
}

// Helper function to check if a list is a dotted pair by finding the last node
// and checking its is_dotted flag
static bool _is_dotted_pair(SCM_List *l) {
  if (!l || !l->next) {
    return false;
  }
  
  // Find the last node
  SCM_List *last = l;
  while (last->next) {
    last = last->next;
  }
  
  // Check if the last node is marked as dotted pair's cdr
  return last->is_dotted;
}

// Helper function to check if a list starts with a specific symbol
static bool _list_starts_with(SCM_List *l, const char *sym_name) {
  if (!l || !l->data || !is_sym(l->data)) {
    return false;
  }
  SCM_Symbol *sym = as<SCM_Symbol>(l->data);
  return strcmp(sym->data, sym_name) == 0;
}

static void _print_list(SCM_List *l, bool nested, bool write_mode, const PrintContext &ctx) {
  if (!l) {
    printf("()");
    return;
  }
  
  PrintContext new_ctx = ctx;
  
  // Handle quasiquote special form
  if (_list_starts_with(l, "quasiquote")) {
    new_ctx.in_quasiquote = true;
    printf("(quasiquote");
    if (l->next) {
      printf(" ");
      _print_ast_with_context(l->next->data, write_mode, new_ctx);
    } else {
      printf(" ()");
    }
    printf(")");
    return;
  }
  
  // Handle quote special form
  if (_list_starts_with(l, "quote")) {
    // In quasiquote context, use '... format for quotes, unless we're inside an unquote
    // This matches the test expectations:
    // - '(unquote name) should print as '(unquote name)
    // - (unquote (quote (unquote name))) should print as (unquote (quote (unquote name)))
    if (ctx.in_quasiquote && !ctx.in_unquote) {
      printf("'");
      if (l->next) {
        _print_ast_with_context(l->next->data, write_mode, new_ctx);
      } else {
        printf("()");
      }
    } else {
      // Use (quote ...) format when not in quasiquote context or inside unquote
      printf("(quote");
      if (l->next) {
        printf(" ");
        _print_ast_with_context(l->next->data, write_mode, new_ctx);
      }
      printf(")");
    }
    return;
  }
  
  // Handle unquote special form
  if (_list_starts_with(l, "unquote")) {
    new_ctx.in_unquote = true;
    printf("(unquote");
    if (l->next) {
      printf(" ");
      _print_ast_with_context(l->next->data, write_mode, new_ctx);
    }
    printf(")");
    return;
  }
  
  // Handle unquote-splicing special form
  if (_list_starts_with(l, "unquote-splicing")) {
    printf("(unquote-splicing");
    if (l->next) {
      printf(" ");
      _print_ast_with_context(l->next->data, write_mode, new_ctx);
    }
    printf(")");
    return;
  }
  
  // Check if this is a dotted pair using is_dotted flag
  bool is_dotted_pair = _is_dotted_pair(l);
  
  if (is_dotted_pair) {
    // Find the last node (which has is_dotted = true)
    SCM_List *prev = nullptr;
    SCM_List *last = l;
    while (last->next) {
      prev = last;
      last = last->next;
    }
    
    // Check if cdr is a proper list - if so, expand it
    SCM *cdr_val = last->data;
    if (is_pair(cdr_val)) {
      // cdr is a list - check if it's a proper list
      SCM_List *cdr_list = as<SCM_List>(cdr_val);
      bool cdr_is_proper = !_is_dotted_pair(cdr_list);
      
      if (cdr_is_proper) {
        // Expand: (a b . (c d)) -> (a b c d)
        // Print all elements before last (which contains the cdr)
        printf("(");
        SCM_List *current = l;
        bool first = true;
        while (current && current != last) {
          if (!first) {
            printf(" ");
          }
          first = false;
          if (is_pair(current->data)) {
            _print_list(as<SCM_List>(current->data), true, write_mode, new_ctx);
          } else {
            _print_ast_with_context(current->data, write_mode, new_ctx);
          }
          current = current->next;
        }
        // Now print the cdr list elements
        SCM_List *cdr_current = cdr_list;
        while (cdr_current) {
          if (!first) {
            printf(" ");
          }
          first = false;
          if (is_pair(cdr_current->data)) {
            _print_list(as<SCM_List>(cdr_current->data), true, write_mode, new_ctx);
          } else {
            _print_ast_with_context(cdr_current->data, write_mode, new_ctx);
          }
          cdr_current = cdr_current->next;
        }
        printf(")");
        return;
      }
    }
    
    // Print as dotted pair: (a b c . d)
    printf("(");
    SCM_List *current = l;
    while (current) {
      if (current != l) {
        printf(" ");
      }
      
      // If this is the last element before the dotted pair cdr
      if (current == prev) {
        _print_ast_with_context(current->data, write_mode, new_ctx);
        printf(" . ");
        _print_ast_with_context(last->data, write_mode, new_ctx);
        break;
      }
      
      // Print element
      if (is_pair(current->data)) {
        _print_list(as<SCM_List>(current->data), true, write_mode, new_ctx);
      } else {
        _print_ast_with_context(current->data, write_mode, new_ctx);
      }
      
      current = current->next;
    }
    printf(")");
  } else {
    // Regular list printing: (a b c)
    printf("(");
    SCM_List *current = l;
    while (current) {
      if (current != l) {
        printf(" ");
      }
      
      // Print element
      if (is_pair(current->data)) {
        _print_list(as<SCM_List>(current->data), true, write_mode, new_ctx);
      } else {
        _print_ast_with_context(current->data, write_mode, new_ctx);
      }
      
      current = current->next;
    }
    printf(")");
  }
}

void print_list(SCM_List *l) {
  PrintContext ctx;
  _print_list(l, false, true, ctx);  // Use write mode for print_list
}
