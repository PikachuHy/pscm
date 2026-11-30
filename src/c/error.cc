#include "error.h"
#include "throw.h"
#include <stdarg.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "runtime.h"

// External globals written by the catch-all handler for public API boundary
extern char *g_last_error_message;
extern char *g_last_error_key;

static const int MAX_STACK_DEPTH = 100;
static int g_stack_depth = 0;

// Helper function to convert expression to string (with length limit)
static char *expr_to_string(SCM *expr, size_t max_len = 200) {
  if (!expr) {
    return nullptr;
  }

  // Capture print_ast output in memory.
  //
  // This used to go through tmpfile(): every call created a real temporary
  // file, wrote the expression into it, read it back and closed it. Because
  // push_eval_stack() calls this once per evaluation frame, a 100-iteration
  // loop made roughly 700 tmpfile round trips and the interpreter spent about
  // 80% of its wall time in the kernel instead of in user code.
  //
  // open_memstream gives the same redirect-stdout / print / read-back shape
  // with no filesystem involvement.
  char *mem_buf = nullptr;
  size_t mem_len = 0;
  FILE *tmp_file = open_memstream(&mem_buf, &mem_len);
  if (!tmp_file) {
    return nullptr;
  }

  FILE *original_stdout = stdout;
  stdout = tmp_file;
  print_ast(expr, false);
  stdout = original_stdout;
  fclose(tmp_file);

  size_t take = (mem_len < max_len) ? mem_len : max_len;
  size_t buf_size = (mem_len < max_len) ? mem_len + 1 : max_len + 4;
  char *buf = new char[buf_size];
  if (!buf) {
    free(mem_buf);
    return nullptr;
  }
  if (take) {
    memcpy(buf, mem_buf, take);
  }
  if (mem_len > max_len) {
    memcpy(buf + max_len, "...", 3);
    buf[max_len + 3] = '\0';
  } else {
    buf[take] = '\0';
  }
  free(mem_buf);
  return buf;
}

// Push a frame onto the evaluation stack
// Frames are pooled rather than allocated per evaluation.
//
// push_eval_stack() runs once per eval and the depth is capped at
// MAX_STACK_DEPTH, so a fixed pool is sufficient and removes a malloc/free
// pair from the hottest path in the interpreter. Disabling the tracking
// entirely -- an upper bound on what pooling can win -- was worth 33% of
// fib(25) run time.
static EvalStackFrame g_frame_pool[MAX_STACK_DEPTH];
static EvalStackFrame *g_frame_free = nullptr;
static bool g_frame_pool_ready = false;

static void init_frame_pool() {
  g_frame_free = nullptr;
  for (int i = 0; i < MAX_STACK_DEPTH; i++) {
    g_frame_pool[i].expr = nullptr;
    g_frame_pool[i].next = g_frame_free;
    g_frame_free = &g_frame_pool[i];
  }
  g_frame_pool_ready = true;
}

void push_eval_stack(SCM *expr) {
  if (g_stack_depth >= MAX_STACK_DEPTH) {
    return;
  }

  if (!expr) {
    return;
  }

  // Only track expressions that carry a source location, so a frame never
  // points at a temporary that dies with its caller.
  //
  // Neither the location string nor the expression's textual form is built
  // here: both exist only for print_eval_stack(), which runs when something
  // has already gone wrong. Formatting them on every evaluation cost ~2.3x
  // total run time on fib(22) for output that almost never gets read.
  if (!expr->source_loc) {
    return;
  }

  // Initialise once, on first use. The earlier form inferred "not yet
  // initialised" from the pool looking empty, which is also what it looks like
  // when every frame is checked out -- so a full pool could be re-initialised
  // underneath live frames, corrupting the list. An explicit flag says what we
  // mean.
  if (!g_frame_pool_ready) {
    init_frame_pool();
  }
  if (!g_frame_free) {
    return;  // pool exhausted; tracking is best-effort
  }
  EvalStackFrame *frame = g_frame_free;
  g_frame_free = frame->next;

  frame->expr = expr;
  frame->next = g_eval_stack;
  g_eval_stack = frame;
  g_stack_depth++;
}

// Pop a frame from the evaluation stack
void pop_eval_stack() {
  if (g_eval_stack) {
    EvalStackFrame *old = g_eval_stack;
    g_eval_stack = g_eval_stack->next;
    // expr is borrowed; return the node to the pool.
    old->expr = nullptr;
    old->next = g_frame_free;
    g_frame_free = old;
    g_stack_depth--;
  }
}

// Print the evaluation call stack
void print_eval_stack() {
  if (!g_eval_stack) {
    fprintf(stderr, "\nEvaluation call stack: (empty)\n");
    return;
  }

  fprintf(stderr, "\nEvaluation call stack (most recent first):\n");
  EvalStackFrame *frame = g_eval_stack;
  int depth = 0;
  while (frame && depth < 20) {
    fprintf(stderr, "  #%d: ", depth);
    const char *loc = frame->expr ? get_source_location_str(frame->expr) : nullptr;
    if (loc) {
      fprintf(stderr, "%s\n", loc);
    } else {
      fprintf(stderr, "<no source location>\n");
    }
    // Render the expression on demand: it was normally never materialised,
    // because push_eval_stack() only records the pointer.
    if (frame->expr) {
      char *rendered = expr_to_string(frame->expr, 200);
      if (rendered) {
        fprintf(stderr, "      %s\n", rendered);
        delete[] rendered;
      }
    }
    fprintf(stderr, "\n");
    frame = frame->next;
    depth++;
  }
  if (frame) {
    fprintf(stderr, "  ... (%d more frames)\n", g_stack_depth - depth);
  }
  fflush(stderr);
}

// Helper function to get type name as string
const char *get_type_name(SCM::Type type) {
  switch (type) {
    case SCM::NONE: return "none";
    case SCM::NIL: return "nil";
    case SCM::LIST: return "pair/list";
    case SCM::PROC: return "procedure";
    case SCM::CONT: return "continuation";
    case SCM::FUNC: return "function";
    case SCM::NUM: return "number";
    case SCM::FLOAT: return "float";
    case SCM::CHAR: return "character";
    case SCM::BOOL: return "boolean";
    case SCM::SYM: return "symbol";
    case SCM::STR: return "string";
    case SCM::MACRO: return "macro";
    case SCM::HASH_TABLE: return "hash-table";
    case SCM::RATIO: return "ratio";
    case SCM::VECTOR: return "vector";
    case SCM::PORT: return "port";
    case SCM::PROMISE: return "promise";
    case SCM::MODULE: return "module";
    default: return "unknown";
  }
}

void type_error(SCM *data, const char *expected_type) {
  char message[1024];
  int pos = 0;

  const char *loc_str = nullptr;
  if (data) {
    loc_str = get_source_location_str(data);
  }
  if (!loc_str && g_current_eval_context) {
    loc_str = get_source_location_str(g_current_eval_context);
  }

  if (loc_str) {
    pos += snprintf(message + pos, sizeof(message) - pos, "%s: ", loc_str);
  }

  pos += snprintf(message + pos, sizeof(message) - pos, "Type error: expected %s, but got ", expected_type);

  if (data) {
    const char *actual_type = get_type_name(data->type);
    pos += snprintf(message + pos, sizeof(message) - pos, "%s", actual_type);
  } else {
    pos += snprintf(message + pos, sizeof(message) - pos, "null");
  }

  if (g_current_eval_context && g_current_eval_context != data) {
    const char *ctx_loc = get_source_location_str(g_current_eval_context);
    if (ctx_loc) {
      pos += snprintf(message + pos, sizeof(message) - pos, "\n  While evaluating at %s", ctx_loc);
    }
  }

  eval_error("%s", message);
}

void eval_error(const char *format, ...) {
  va_list args;
  va_start(args, format);

  char message[1024];
  vsnprintf(message, sizeof(message), format, args);
  va_end(args);

  char full_message[2048];
  int pos = 0;

  if (g_current_eval_context) {
    const char *loc_str = get_source_location_str(g_current_eval_context);
    if (loc_str) {
      pos += snprintf(full_message + pos, sizeof(full_message) - pos, "%s: ", loc_str);
    }
  }

  pos += snprintf(full_message + pos, sizeof(full_message) - pos, "%s", message);

  SCM_String *s = gc_new<SCM_String>(GC_STRING);
  int len = (int)strlen(full_message);
  s->data = new char[len + 1];
  memcpy(s->data, full_message, len);
  s->data[len] = '\0';
  s->len = len;
  SCM *error_message = wrap((SCM_String *)s);
  SCM_List *error_args = make_list(error_message);
  SCM *error_args_wrapped = wrap(error_args);

  if (g_error_key) {
    scm_throw(g_error_key, error_args_wrapped);
  }
  // Fallthrough: if scm_throw did not longjmp (should not happen normally
  // since g_error_key is set during init and the API boundary wraps in
  // catch-all), print the error and return so the host stays alive.
  fprintf(stderr, "%s\n", full_message);
  fprintf(stderr, "\n=== Evaluation Call Stack ===\n");
  if (g_eval_stack) {
    print_eval_stack();
  } else {
    fprintf(stderr, "Call stack is empty (error occurred at top level)\n");
  }
  fprintf(stderr, "=== End of Call Stack ===\n");
  fflush(stderr);
}

// Catch-all handler for public API boundary.
// Stores error details in globals so the host can retrieve them after
// pscm_eval/pscm_parse returns NULL.
SCM *scm_api_catch_handler(void *data, SCM *tag, SCM *args) {
  (void)data;

  // Free previous error info
  delete[] g_last_error_message;
  delete[] g_last_error_key;
  g_last_error_message = nullptr;
  g_last_error_key = nullptr;

  // Store error tag as a C string
  if (tag && is_sym(tag)) {
    const char *name = as<SCM_Symbol>(tag)->data;
    g_last_error_key = new char[strlen(name) + 1];
    strcpy(g_last_error_key, name);
  }

  // Extract message from args.
  // Two formats are supported:
  //   1. Standard format from eval_error: (message)  -- first element is the string.
  //   2. Guile 1.8 throw format (e.g. throw_wrong_number_of_args):
  //      (caller message proc extra)  -- second element is the string.
  if (args && is_pair(args)) {
    SCM_List *args_list = as<SCM_List>(args);
    // Try first element first (standard format).
    if (args_list->data && is_str(args_list->data)) {
      SCM_String *s = as<SCM_String>(args_list->data);
      g_last_error_message = new char[s->len + 1];
      memcpy(g_last_error_message, s->data, s->len);
      g_last_error_message[s->len] = '\0';
    }
    // Try second element (Guile 1.8 format: (caller message ...)).
    else if (args_list->next && args_list->next->data && is_str(args_list->next->data)) {
      SCM_String *s = as<SCM_String>(args_list->next->data);
      g_last_error_message = new char[s->len + 1];
      memcpy(g_last_error_message, s->data, s->len);
      g_last_error_message[s->len] = '\0';
    }
  }

  return nullptr;
}
