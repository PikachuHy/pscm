#include <sys/stat.h>
#include <unistd.h>
#include <cstdio>
#include <cstring>
#include "pscm.h"
#include "runtime.h"
#include "eval.h"
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <ctype.h>

// Forward declaration
SCM *parse(const char *s);

// Helper function to create a port SCM object
static SCM *wrap_port(SCM_Port *port) {
  SCM *scm = wrap((SCM_Port *)port);
  return scm;
}

// Helper function to call a soft port thunk (procedure with no arguments)
// Returns the result, or nullptr if the procedure is invalid
static SCM *call_soft_port_thunk(SCM *proc) {
  if (!proc || is_falsy(proc)) {
    return nullptr;
  }
  
  if (is_proc(proc)) {
    SCM_Procedure *proc_obj = as<SCM_Procedure>(proc);
    return apply_procedure(g_env.parent ? g_env.parent : &g_env, proc_obj, nullptr);
  } else if (is_func(proc)) {
    SCM_Function *func = as<SCM_Function>(proc);
    SCM_List func_call;
    func_call.data = proc;
    func_call.next = nullptr;
    func_call.is_dotted = false;
    return eval_with_func(func, &func_call);
  }
  
  return nullptr;
}

// EOF object singleton
static SCM *g_eof_object = nullptr;

SCM *scm_eof_object() {
  if (!g_eof_object) {
    g_eof_object = gc_new<SCM>(GC_SCM);
    g_eof_object->type = SCM::NONE;  // Use NONE as EOF marker
    g_eof_object->value = (void*)0xDEADBEEF;  // Special marker value
    g_eof_object->source_loc = nullptr;
  }
  return g_eof_object;
}

bool is_eof_object(SCM *obj) {
  return obj == g_eof_object || 
         (obj && obj->type == SCM::NONE && obj->value == (void*)0xDEADBEEF);
}

// open-input-file: Open a file for input
SCM *scm_c_open_input_file(SCM *filename) {
  if (!is_str(filename)) {
    eval_error("open-input-file: expected string");
    return nullptr;
  }
  
  SCM_String *s = as<SCM_String>(filename);
  FILE *f = fopen(s->data, "r");
  if (!f) {
    eval_error("open-input-file: cannot open file: %s", s->data);
    return nullptr;
  }
  
  SCM_Port *port = gc_new<SCM_Port>(GC_PORT);
  port->port_type = PORT_FILE_INPUT;
  port->is_input = true;
  port->is_closed = false;
  port->file = f;
  port->string_data = nullptr;
  port->string_pos = 0;
  port->string_len = 0;
  port->output_buffer = nullptr;
  port->output_len = 0;
  port->output_capacity = 0;
  
  return wrap_port(port);
}


// File-system predicates and operations.
//
// None of these existed, so a program could open and close files but could not ask
// whether one was there, delete it, or rename it. `catch` hid that: an unbound
// variable is caught by the same handler as the error being tested for, so a test
// written the obvious way passed either way -- the same trap as round 91's `error`.
SCM *scm_c_file_exists_p(SCM *path) {
  if (!is_str(path)) {
    eval_error("file-exists?: expected string");
    return nullptr;
  }
  struct stat st;
  return stat(as<SCM_String>(path)->data, &st) == 0 ? scm_bool_true() : scm_bool_false();
}

SCM *scm_c_delete_file(SCM *path) {
  if (!is_str(path)) {
    eval_error("delete-file: expected string");
    return nullptr;
  }
  if (unlink(as<SCM_String>(path)->data) != 0) {
    eval_error("delete-file: cannot delete %s", as<SCM_String>(path)->data);
    return nullptr;
  }
  return scm_none();
}

SCM *scm_c_rename_file(SCM *from, SCM *to) {
  if (!is_str(from) || !is_str(to)) {
    eval_error("rename-file: expected strings");
    return nullptr;
  }
  if (rename(as<SCM_String>(from)->data, as<SCM_String>(to)->data) != 0) {
    eval_error("rename-file: cannot rename %s", as<SCM_String>(from)->data);
    return nullptr;
  }
  return scm_none();
}

// (access? path mode) with mode as an integer from access(2)'s constants.
SCM *scm_c_access_p(SCM *path, SCM *mode) {
  if (!is_str(path)) {
    eval_error("access?: first argument must be a string");
    return nullptr;
  }
  if (!is_num(mode)) {
    eval_error("access?: second argument must be an integer");
    return nullptr;
  }
  return access(as<SCM_String>(path)->data, (int)(int64_t)mode->value) == 0
             ? scm_bool_true()
             : scm_bool_false();
}

// basename and dirname, as Guile's string library provides them.
static std::string strip_trailing_slashes(const char *path) {
  std::string s(path);
  while (s.size() > 1 && s.back() == '/') s.pop_back();
  return s;
}

SCM *scm_c_basename(SCM *path) {
  if (!is_str(path)) {
    eval_error("basename: expected string");
    return nullptr;
  }
  std::string s = strip_trailing_slashes(as<SCM_String>(path)->data);
  size_t slash = s.find_last_of('/');
  std::string base = (slash == std::string::npos) ? s : s.substr(slash + 1);
  if (base.empty()) base = "/";
  return scm_from_c_string(base.c_str(), base.size());
}

SCM *scm_c_dirname(SCM *path) {
  if (!is_str(path)) {
    eval_error("dirname: expected string");
    return nullptr;
  }
  std::string s = strip_trailing_slashes(as<SCM_String>(path)->data);
  size_t slash = s.find_last_of('/');
  if (slash == std::string::npos) {
    return scm_from_c_string(".", 1);
  }
  std::string dir = s.substr(0, slash);
  if (dir.empty()) dir = "/";
  return scm_from_c_string(dir.c_str(), dir.size());
}

// open-output-file: Open a file for output
SCM *scm_c_open_output_file(SCM *filename) {
  if (!is_str(filename)) {
    eval_error("open-output-file: expected string");
    return nullptr;
  }
  
  SCM_String *s = as<SCM_String>(filename);
  FILE *f = fopen(s->data, "w");
  if (!f) {
    eval_error("open-output-file: cannot open file: %s", s->data);
    return nullptr;
  }
  
  SCM_Port *port = gc_new<SCM_Port>(GC_PORT);
  port->port_type = PORT_FILE_OUTPUT;
  port->is_input = false;
  port->is_closed = false;
  port->file = f;
  port->string_data = nullptr;
  port->string_pos = 0;
  port->string_len = 0;
  port->output_buffer = nullptr;
  port->output_len = 0;
  port->output_capacity = 0;
  
  return wrap_port(port);
}

// close-input-port: Close an input port
SCM *scm_c_close_input_port(SCM *port) {
  if (!is_port(port)) {
    eval_error("close-input-port: expected port");
    return nullptr;
  }
  
  SCM_Port *p = as<SCM_Port>(port);
  if (!p->is_input) {
    eval_error("close-input-port: expected input port");
    return nullptr;
  }
  
  if (p->is_closed) {
    return scm_none();
  }
  
  if (p->port_type == PORT_SOFT) {
    // Call procedure at index 4 (close port thunk)
    if (p->soft_procedures && p->soft_procedures->length >= 5) {
      SCM *close_proc = p->soft_procedures->elements[4];
      call_soft_port_thunk(close_proc);
    }
  } else if (p->file) {
    fclose(p->file);
    p->file = nullptr;
  }
  p->is_closed = true;
  
  return scm_none();
}

// close-output-port: Close an output port
SCM *scm_c_close_output_port(SCM *port) {
  if (!is_port(port)) {
    eval_error("close-output-port: expected port");
    return nullptr;
  }
  
  SCM_Port *p = as<SCM_Port>(port);
  if (p->is_input) {
    eval_error("close-output-port: expected output port");
    return nullptr;
  }
  
  if (p->is_closed) {
    return scm_none();
  }
  
  if (p->port_type == PORT_SOFT) {
    // Call procedure at index 4 (close port thunk)
    if (p->soft_procedures && p->soft_procedures->length >= 5) {
      SCM *close_proc = p->soft_procedures->elements[4];
      call_soft_port_thunk(close_proc);
    }
  } else if (p->file) {
    fclose(p->file);
    p->file = nullptr;
  } else if (p->output_buffer) {
    // For string output ports, buffer is kept for get-output-string
  }
  p->is_closed = true;
  
  return scm_none();
}

// open-input-string: Create an input port from a string
SCM *scm_c_open_input_string(SCM *str) {
  if (!is_str(str)) {
    eval_error("open-input-string: expected string");
    return nullptr;
  }
  
  SCM_String *s = as<SCM_String>(str);
  SCM_Port *port = gc_new<SCM_Port>(GC_PORT);
  port->port_type = PORT_STRING_INPUT;
  port->is_input = true;
  port->is_closed = false;
  port->file = nullptr;
  port->string_data = new char[s->len + 1];
  memcpy(port->string_data, s->data, s->len);
  port->string_data[s->len] = '\0';
  port->string_pos = 0;
  port->string_len = s->len;
  port->output_buffer = nullptr;
  port->output_len = 0;
  port->output_capacity = 0;
  
  return wrap_port(port);
}

// open-output-string: Create an output port that writes to a string
SCM *scm_c_open_output_string() {
  SCM_Port *port = gc_new<SCM_Port>(GC_PORT);
  port->port_type = PORT_STRING_OUTPUT;
  port->is_input = false;
  port->is_closed = false;
  port->file = nullptr;
  port->string_data = nullptr;
  port->string_pos = 0;
  port->string_len = 0;
  port->output_buffer = (char*)malloc(256);
  port->output_len = 0;
  port->output_capacity = 256;
  port->output_buffer[0] = '\0';
  
  return wrap_port(port);
}

// Helper function to create string from C string (needed by get-output-string)
static SCM *scm_from_c_string_port(const char *data, int len) {
  SCM_String *s = gc_new<SCM_String>(GC_STRING);
  s->data = new char[len + 1];
  memcpy(s->data, data, len);
  s->data[len] = '\0';
  s->len = len;
  SCM *scm = wrap((SCM_String *)s);
  return scm;
}

// get-output-string: Get the string from an output string port
SCM *scm_c_get_output_string(SCM *port) {
  if (!is_port(port)) {
    eval_error("get-output-string: expected port");
    return nullptr;
  }
  
  SCM_Port *p = as<SCM_Port>(port);
  if (p->port_type != PORT_STRING_OUTPUT) {
    eval_error("get-output-string: expected output string port");
    return nullptr;
  }
  
  if (!p->output_buffer) {
    return scm_from_c_string_port("", 0);
  }
  
  return scm_from_c_string_port(p->output_buffer, p->output_len);
}

// Helper function to read a character from a port
static int read_char_from_port(SCM_Port *port) {
  if (port->is_closed) {
    return EOF;
  }
  
  if (port->port_type == PORT_FILE_INPUT) {
    if (!port->file) {
      return EOF;
    }
    return fgetc(port->file);
  } else if (port->port_type == PORT_STRING_INPUT) {
    if (port->string_pos >= port->string_len) {
      return EOF;
    }
    return (unsigned char)port->string_data[port->string_pos++];
  } else if (port->port_type == PORT_SOFT && port->is_input) {
    // Call procedure at index 3 (get one character)
    if (!port->soft_procedures || port->soft_procedures->length < 4) {
      return EOF;
    }
    SCM *get_char_proc = port->soft_procedures->elements[3];
    if (!get_char_proc || is_falsy(get_char_proc)) {
      return EOF;
    }
    // Call the procedure (thunk, no arguments)
    SCM *result = call_soft_port_thunk(get_char_proc);
    if (!result) {
      return EOF;
    }
    // Check if result is EOF or #f
    if (is_eof_object(result) || is_falsy(result)) {
      return EOF;
    }
    // Result should be a character
    if (is_char(result)) {
      return (unsigned char)ptr_to_char(result->value);
    }
    return EOF;
  }
  
  return EOF;
}

// Helper function to unread a character (for peek)
static void unread_char_from_port(SCM_Port *port) {
  if (port->is_closed) {
    return;
  }
  
  if (port->port_type == PORT_FILE_INPUT) {
    if (port->file) {
      ungetc(fgetc(port->file), port->file);  // This is a hack, we need to track last char
    }
  } else if (port->port_type == PORT_STRING_INPUT) {
    if (port->string_pos > 0) {
      port->string_pos--;
    }
  }
}

// Helper function to peek a character from a port
static int peek_char_from_port(SCM_Port *port) {
  if (port->is_closed) {
    return EOF;
  }
  
  if (port->port_type == PORT_FILE_INPUT) {
    if (!port->file) {
      return EOF;
    }
    int ch = fgetc(port->file);
    if (ch != EOF) {
      ungetc(ch, port->file);
    }
    return ch;
  } else if (port->port_type == PORT_STRING_INPUT) {
    if (port->string_pos >= port->string_len) {
      return EOF;
    }
    return (unsigned char)port->string_data[port->string_pos];
  }
  
  return EOF;
}

// Helper function to write a character to a port (exported for use in string.cc)
void write_char_to_port_string(SCM_Port *port, char ch) {
  if (port->is_closed) {
    return;
  }
  
  if (port->port_type == PORT_FILE_OUTPUT) {
    if (port->file) {
      fputc(ch, port->file);
    }
  } else if (port->port_type == PORT_STRING_OUTPUT) {
    if (port->output_len + 1 >= port->output_capacity) {
      port->output_capacity *= 2;
      port->output_buffer = (char*)realloc(port->output_buffer, port->output_capacity);
    }
    port->output_buffer[port->output_len++] = ch;
    port->output_buffer[port->output_len] = '\0';
  } else if (port->port_type == PORT_SOFT && !port->is_input) {
    // Call procedure at index 0 (accept one character for output)
    if (!port->soft_procedures || port->soft_procedures->length < 1) {
      return;
    }
    SCM *write_char_proc = port->soft_procedures->elements[0];
    if (!write_char_proc || is_falsy(write_char_proc)) {
      return;
    }
    // Call the procedure with the character
    SCM *char_obj = scm_from_char(ch);
    SCM_List proc_args;
    proc_args.data = char_obj;
    proc_args.next = nullptr;
    proc_args.is_dotted = false;
    if (is_proc(write_char_proc)) {
      SCM_Procedure *proc = as<SCM_Procedure>(write_char_proc);
      apply_procedure(g_env.parent ? g_env.parent : &g_env, proc, &proc_args);
    } else if (is_func(write_char_proc)) {
      SCM_Function *func = as<SCM_Function>(write_char_proc);
      SCM_List func_call;
      func_call.data = write_char_proc;
      func_call.next = &proc_args;
      eval_with_func(func, &func_call);
    }
  }
}

// Helper function to flush a port
static void flush_port(SCM_Port *port) {
  if (port->is_closed) {
    return;
  }
  
  if (port->port_type == PORT_FILE_OUTPUT) {
    if (port->file) {
      fflush(port->file);
    }
  } else if (port->port_type == PORT_SOFT && !port->is_input) {
    // Call procedure at index 2 (flush output thunk)
    if (!port->soft_procedures || port->soft_procedures->length < 3) {
      return;
    }
    SCM *flush_proc = port->soft_procedures->elements[2];
    if (!flush_proc || is_falsy(flush_proc)) {
      return;
    }
    // Call the thunk (no arguments)
    call_soft_port_thunk(flush_proc);
  }
  // String output ports don't need flushing (they're in-memory)
}

// Global current error port (defaults to stderr)
static SCM *g_current_error_port = nullptr;

// Get current error port (defaults to stderr wrapped as a port)
SCM *scm_current_error_port() {
  if (!g_current_error_port) {
    // Create a port wrapping stderr
    SCM_Port *port = gc_new<SCM_Port>(GC_PORT);
    port->port_type = PORT_FILE_OUTPUT;
    port->is_input = false;
    port->is_closed = false;
    port->file = stderr;
    port->string_data = nullptr;
    port->string_pos = 0;
    port->string_len = 0;
    port->output_buffer = nullptr;
    port->output_len = 0;
    port->output_capacity = 0;
    g_current_error_port = wrap_port(port);
  }
  return g_current_error_port;
}

// Set current error port
SCM *scm_set_current_error_port(SCM *port) {
  if (!is_port(port)) {
    eval_error("set-current-error-port: expected port");
    return nullptr;
  }
  SCM_Port *p = as<SCM_Port>(port);
  if (p->is_input) {
    eval_error("set-current-error-port: expected output port");
    return nullptr;
  }
  SCM *old = scm_current_error_port();
  g_current_error_port = port;
  return old;
}

// Global current input/output ports
static SCM *g_current_input_port = nullptr;
static SCM *g_current_output_port = nullptr;

SCM *scm_current_input_port() {
  if (!g_current_input_port) {
    SCM_Port *port = gc_new<SCM_Port>(GC_PORT);
    port->port_type = PORT_FILE_INPUT;
    port->is_input = true;
    port->is_closed = false;
    port->file = stdin;
    port->string_data = nullptr;
    port->string_pos = 0;
    port->string_len = 0;
    port->output_buffer = nullptr;
    port->output_len = 0;
    port->output_capacity = 0;
    port->soft_procedures = nullptr;
    port->soft_modes = nullptr;
    g_current_input_port = wrap_port(port);
  }
  return g_current_input_port;
}

SCM *scm_set_current_input_port(SCM *port) {
  if (!is_port(port)) {
    eval_error("set-current-input-port: expected port");
    return nullptr;
  }
  SCM_Port *p = as<SCM_Port>(port);
  if (!p->is_input) {
    eval_error("set-current-input-port: expected input port");
    return nullptr;
  }
  SCM *old = scm_current_input_port();
  g_current_input_port = port;
  return old;
}

SCM *scm_current_output_port() {
  if (!g_current_output_port) {
    SCM_Port *port = gc_new<SCM_Port>(GC_PORT);
    port->port_type = PORT_FILE_OUTPUT;
    port->is_input = false;
    port->is_closed = false;
    port->file = stdout;
    port->string_data = nullptr;
    port->string_pos = 0;
    port->string_len = 0;
    port->output_buffer = nullptr;
    port->output_len = 0;
    port->output_capacity = 0;
    port->soft_procedures = nullptr;
    port->soft_modes = nullptr;
    g_current_output_port = wrap_port(port);
  }
  return g_current_output_port;
}

SCM *scm_set_current_output_port(SCM *port) {
  if (!is_port(port)) {
    eval_error("set-current-output-port: expected port");
    return nullptr;
  }
  SCM_Port *p = as<SCM_Port>(port);
  if (p->is_input) {
    eval_error("set-current-output-port: expected output port");
    return nullptr;
  }
  SCM *old = scm_current_output_port();
  g_current_output_port = port;
  return old;
}

// Force output (flush) a port
SCM *scm_force_output(SCM_List *args) {
  SCM *port = nullptr;
  if (args && args->data) {
    port = args->data;
  }
  
  if (!port || is_nil(port)) {
    // Default to current output port (stdout)
    // For now, just flush stdout
    fflush(stdout);
    return scm_none();
  }
  
  if (!is_port(port)) {
    eval_error("force-output: expected port");
    return nullptr;
  }
  
  SCM_Port *p = as<SCM_Port>(port);
  if (p->is_input) {
    eval_error("force-output: expected output port");
    return nullptr;
  }
  
  flush_port(p);
  return scm_none();
}

// Helper function to read a complete expression from port
// This reads characters until we have a complete expression
static SCM *read_expr_from_port(SCM_Port *port) {
  if (port->is_closed) {
    return scm_eof_object();
  }
  
  // Build a buffer with the expression
  // Use dynamic allocation for large expressions
  size_t buffer_size = 4096;
  char *buffer = (char *)malloc(buffer_size);
  if (!buffer) {
    eval_error("read: out of memory");
    return scm_eof_object();
  }
  int pos = 0;
  int paren_depth = 0;
  bool in_string = false;
  bool escaped = false;
  bool started = false;
  // Inside a #{...}# symbol literal, where '{' and '}' do not count as list
  // structure.
  bool in_hash_symbol = false;
  
  // Skip leading whitespace and comments
  while (true) {
    int ch = peek_char_from_port(port);
    if (ch == EOF) {
      if (!started) {
        return scm_eof_object();
      }
      break;
    }
    
    // Skip whitespace
    if (isspace(ch)) {
      read_char_from_port(port);  // Consume whitespace
      continue;
    }
    
    // Skip comments (lines starting with ;)
    if (ch == ';') {
      // Read until end of line
      while (true) {
        int comment_ch = read_char_from_port(port);
        if (comment_ch == EOF || comment_ch == '\n' || comment_ch == '\r') {
          // Skip the newline if we read it
          if (comment_ch == '\r') {
            int next_ch = peek_char_from_port(port);
            if (next_ch == '\n') {
              read_char_from_port(port);
            }
          }
          break;
        }
      }
      continue;
    }
    
    // Found non-whitespace, non-comment character
    started = true;
    break;
  }
  
  if (!started) {
    return scm_eof_object();
  }
  
  // Read until we have a complete expression
  while (pos < (int)buffer_size - 1) {
    int ch = read_char_from_port(port);
    if (ch == EOF) {
      if (paren_depth == 0 && !in_string) {
        break;
      }
      // Incomplete expression
      free(buffer);
      return scm_eof_object();
    }
    
    // Resize buffer if needed
    if (pos >= (int)buffer_size - 1) {
      buffer_size *= 2;
      char *new_buffer = (char *)realloc(buffer, buffer_size);
      if (!new_buffer) {
        free(buffer);
        eval_error("read: out of memory");
        return scm_eof_object();
      }
      buffer = new_buffer;
    }
    
    buffer[pos++] = (char)ch;
    
    if (escaped) {
      escaped = false;
      continue;
    }
    
    if (ch == '\\' && in_string) {
      escaped = true;
      continue;
    }
    
    if (ch == '"') {
      in_string = !in_string;
      continue;
    }
    
    if (in_string) {
      continue;
    }

    if (in_hash_symbol) {
      if (ch == '}') in_hash_symbol = false;
      continue;
    }
    if (ch == '#' && peek_char_from_port(port) == '{') {
      // Consume the '{' and skip to the closing }#, so a space or a paren inside
      // a symbol name does not look like the end of the expression. Without this,
      // (read (open-input-string "#{a b}#")) failed while the same text in a file
      // was fine: the file path hands the whole text to the parser, this one splits
      // the expression itself and only knew about () and "".
      int brace = read_char_from_port(port);
      if (pos >= (int)buffer_size - 1) { free(buffer); eval_error("read: out of memory"); return scm_eof_object(); }
      buffer[pos++] = (char)brace;
      in_hash_symbol = true;
      continue;
    }

    if (ch == '(') {
      paren_depth++;
    } else if (ch == ')') {
      paren_depth--;
      if (paren_depth < 0) {
        // Too many closing parens
        break;
      }
      if (paren_depth == 0) {
        // Complete expression
        break;
      }
    } else if (paren_depth == 0 && (ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r')) {
      // End of expression at top level
      pos--;  // Don't include the whitespace
      break;
    }
  }
  
  buffer[pos] = '\0';
  
  // Parse the expression
  SCM *result = parse(buffer);
  
  // Free the buffer
  free(buffer);
  
  return result;
}

// read-char: Read a character from a port
SCM *scm_c_read_char(SCM_List *args) {
  SCM_Port *port;
  SCM *port_arg = nullptr;
  
  if (args && args->data) {
    port_arg = args->data;
  }
  
  if (!port_arg || is_nil(port_arg)) {
    // No port given: read from the current input port, as Scheme requires. This
    // used to be an error, which also made with-input-from-string useless.
    port_arg = scm_current_input_port();
    if (!port_arg) {
      return nullptr;
    }
  }
  
  if (!is_port(port_arg)) {
    eval_error("read-char: expected port");
    return nullptr;
  }
  
  port = as<SCM_Port>(port_arg);
  // For soft ports, check modes string instead of is_input
  if (port->port_type == PORT_SOFT) {
    if (!port->soft_modes || strchr(port->soft_modes, 'r') == nullptr) {
      eval_error("read-char: expected input port");
      return nullptr;
    }
  } else if (!port->is_input) {
    eval_error("read-char: expected input port");
    return nullptr;
  }
  
  int ch = read_char_from_port(port);
  if (ch == EOF) {
    return scm_eof_object();
  }
  
  return scm_from_char((char)ch);
}

// peek-char: Peek at the next character from a port
SCM *scm_c_peek_char(SCM_List *args) {
  SCM_Port *port;
  SCM *port_arg = nullptr;
  
  if (args && args->data) {
    port_arg = args->data;
  }
  
  if (!port_arg || is_nil(port_arg)) {
    port_arg = scm_current_input_port();
    if (!port_arg) {
      return nullptr;
    }
  }
  
  if (!is_port(port_arg)) {
    eval_error("peek-char: expected port");
    return nullptr;
  }
  
  port = as<SCM_Port>(port_arg);
  if (!port->is_input) {
    eval_error("peek-char: expected input port");
    return nullptr;
  }
  
  int ch = peek_char_from_port(port);
  if (ch == EOF) {
    return scm_eof_object();
  }
  
  return scm_from_char((char)ch);
}

// read: Read a Scheme object from a port
SCM *scm_c_read(SCM_List *args) {
  SCM_Port *port;
  SCM *port_arg = nullptr;
  
  if (args && args->data) {
    port_arg = args->data;
  }
  
  if (!port_arg || is_nil(port_arg)) {
    // No port given: read from the current input port.
    port_arg = scm_current_input_port();
    if (!port_arg) {
      return nullptr;
    }
  }
  
  if (!is_port(port_arg)) {
    eval_error("read: expected port");
    return nullptr;
  }
  
  port = as<SCM_Port>(port_arg);
  if (!port->is_input) {
    eval_error("read: expected input port");
    return nullptr;
  }
  
  // Use the helper function to read a complete expression
  return read_expr_from_port(port);
}

// (eof-object) -- the end-of-file object.
//
// Guile exports both this and eof-object?; pscm had only the predicate, so a library that
// builds an eof value -- ice-9/rdelim's %read-line returns one as the delimiter at end of
// file -- could not be written.
SCM *scm_c_eof_object() {
  return scm_eof_object();
}

// eof-object?: Check if an object is the EOF object
SCM *scm_c_is_eof_object(SCM *obj) {
  return is_eof_object(obj) ? scm_bool_true() : scm_bool_false();
}

// input-port?: Check if an object is an input port
SCM *scm_c_is_input_port(SCM *obj) {
  if (!is_port(obj)) {
    return scm_bool_false();
  }
  SCM_Port *port = as<SCM_Port>(obj);
  return port->is_input ? scm_bool_true() : scm_bool_false();
}

// output-port?: Check if an object is an output port
SCM *scm_c_is_output_port(SCM *obj) {
  if (!is_port(obj)) {
    return scm_bool_false();
  }
  SCM_Port *port = as<SCM_Port>(obj);
  return port->is_input ? scm_bool_false() : scm_bool_true();
}

// write-char: Write a character to a port
SCM *scm_c_write_char(SCM_List *args) {
  if (!args || !args->data) {
    eval_error("write-char: requires at least 1 argument");
    return nullptr;
  }
  
  SCM *char_arg = args->data;
  SCM *port_arg = nullptr;
  if (args->next && args->next->data && !is_nil(args->next->data)) {
    port_arg = args->next->data;
  }
  
  if (!is_char(char_arg)) {
    eval_error("write-char: first argument must be a character");
    return nullptr;
  }
  
  char ch = ptr_to_char(char_arg->value);
  
  if (port_arg) {
    if (!is_port(port_arg)) {
      eval_error("write-char: second argument must be a port");
      return nullptr;
    }
    SCM_Port *port = as<SCM_Port>(port_arg);
    // For soft ports, check modes string instead of is_input
    if (port->port_type == PORT_SOFT) {
      if (!port->soft_modes || strchr(port->soft_modes, 'w') == nullptr) {
        eval_error("write-char: expected output port");
        return nullptr;
      }
    } else if (port->is_input) {
      eval_error("write-char: expected output port");
      return nullptr;
    }
    write_char_to_port_string(port, ch);
  } else {
    // Write to stdout
    putchar(ch);
  }
  
  return scm_none();
}

// char-ready?: Check if a character is ready to be read
SCM *scm_c_char_ready(SCM_List *args) {
  SCM_Port *port;
  SCM *port_arg = nullptr;
  
  if (args && args->data) {
    port_arg = args->data;
  }
  
  if (!port_arg || is_nil(port_arg)) {
    // For stdin, we can't really check, return true
    return scm_bool_true();
  }
  
  if (!is_port(port_arg)) {
    eval_error("char-ready?: expected port");
    return nullptr;
  }
  
  port = as<SCM_Port>(port_arg);
  if (!port->is_input) {
    eval_error("char-ready?: expected input port");
    return nullptr;
  }
  
  if (port->is_closed) {
    return scm_bool_false();
  }
  
  if (port->port_type == PORT_FILE_INPUT) {
    if (!port->file) {
      return scm_bool_false();
    }
    // Check if there's data available
    int ch = peek_char_from_port(port);
    return (ch != EOF) ? scm_bool_true() : scm_bool_false();
  } else if (port->port_type == PORT_STRING_INPUT) {
    return (port->string_pos < port->string_len) ? scm_bool_true() : scm_bool_false();
  }
  
  return scm_bool_false();
}

// call-with-input-file: Open file, call proc, then close file
SCM *scm_c_call_with_input_file(SCM_List *args) {
  if (!args || !args->data || !args->next || !args->next->data) {
    eval_error("call-with-input-file: requires 2 arguments (filename proc)");
    return nullptr;
  }
  
  SCM *filename = args->data;
  SCM *proc = args->next->data;
  
  if (!is_str(filename)) {
    eval_error("call-with-input-file: first argument must be a string");
    return nullptr;
  }
  
  if (!is_proc(proc) && !is_func(proc)) {
    eval_error("call-with-input-file: second argument must be a procedure");
    return nullptr;
  }
  
  // Open the file
  SCM *port = scm_c_open_input_file(filename);
  if (!port) {
    return nullptr;
  }
  
  // Call the procedure with the port
  SCM_List proc_args;
  proc_args.data = port;
  proc_args.next = nullptr;
  proc_args.is_dotted = false;
  
  SCM *result;
  if (is_proc(proc)) {
    SCM_Procedure *proc_obj = as<SCM_Procedure>(proc);
    result = apply_procedure(g_env.parent ? g_env.parent : &g_env, proc_obj, &proc_args);
  } else {
    SCM_Function *func_obj = as<SCM_Function>(proc);
    SCM_List func_call;
    func_call.data = proc;
    func_call.next = &proc_args;
    result = eval_with_func(func_obj, &func_call);
  }
  
  // Close the port
  scm_c_close_input_port(port);
  
  return result;
}

// call-with-output-file: Open file, call proc, then close file
SCM *scm_c_call_with_output_file(SCM_List *args) {
  if (!args || !args->data || !args->next || !args->next->data) {
    eval_error("call-with-output-file: requires 2 arguments (filename proc)");
    return nullptr;
  }
  
  SCM *filename = args->data;
  SCM *proc = args->next->data;
  
  if (!is_str(filename)) {
    eval_error("call-with-output-file: first argument must be a string");
    return nullptr;
  }
  
  if (!is_proc(proc) && !is_func(proc)) {
    eval_error("call-with-output-file: second argument must be a procedure");
    return nullptr;
  }
  
  // Open the file
  SCM *port = scm_c_open_output_file(filename);
  if (!port) {
    return nullptr;
  }
  
  // Call the procedure with the port
  SCM_List proc_args;
  proc_args.data = port;
  proc_args.next = nullptr;
  proc_args.is_dotted = false;
  
  SCM *result;
  if (is_proc(proc)) {
    SCM_Procedure *proc_obj = as<SCM_Procedure>(proc);
    result = apply_procedure(g_env.parent ? g_env.parent : &g_env, proc_obj, &proc_args);
  } else {
    SCM_Function *func_obj = as<SCM_Function>(proc);
    SCM_List func_call;
    func_call.data = proc;
    func_call.next = &proc_args;
    result = eval_with_func(func_obj, &func_call);
  }
  
  // Close the port
  scm_c_close_output_port(port);
  
  return result;
}

// call-with-input-string: Create string port, call proc, then return result
SCM *scm_c_call_with_input_string(SCM_List *args) {
  if (!args || !args->data || !args->next || !args->next->data) {
    eval_error("call-with-input-string: requires 2 arguments (string proc)");
    return nullptr;
  }
  
  SCM *str = args->data;
  SCM *proc = args->next->data;
  
  if (!is_str(str)) {
    eval_error("call-with-input-string: first argument must be a string");
    return nullptr;
  }
  
  if (!is_proc(proc) && !is_func(proc)) {
    eval_error("call-with-input-string: second argument must be a procedure");
    return nullptr;
  }
  
  // Create the string port
  SCM *port = scm_c_open_input_string(str);
  if (!port) {
    return nullptr;
  }
  
  // Call the procedure with the port
  SCM_List proc_args;
  proc_args.data = port;
  proc_args.next = nullptr;
  proc_args.is_dotted = false;
  
  SCM *result;
  if (is_proc(proc)) {
    SCM_Procedure *proc_obj = as<SCM_Procedure>(proc);
    result = apply_procedure(g_env.parent ? g_env.parent : &g_env, proc_obj, &proc_args);
  } else {
    SCM_Function *func_obj = as<SCM_Function>(proc);
    SCM_List func_call;
    func_call.data = proc;
    func_call.next = &proc_args;
    result = eval_with_func(func_obj, &func_call);
  }
  
  // Port is automatically cleaned up (no explicit close needed for string ports)
  
  return result;
}

// call-with-output-string: Create string port, call proc, then return the string
SCM *scm_c_call_with_output_string(SCM_List *args) {
  if (!args || !args->data) {
    eval_error("call-with-output-string: requires 1 argument (proc)");
    return nullptr;
  }
  
  SCM *proc = args->data;
  
  if (!is_proc(proc) && !is_func(proc)) {
    eval_error("call-with-output-string: argument must be a procedure");
    return nullptr;
  }
  
  // Create the string port
  SCM *port = scm_c_open_output_string();
  if (!port) {
    return nullptr;
  }
  
  // Call the procedure with the port
  SCM_List proc_args;
  proc_args.data = port;
  proc_args.next = nullptr;
  proc_args.is_dotted = false;
  
  SCM *result;
  if (is_proc(proc)) {
    SCM_Procedure *proc_obj = as<SCM_Procedure>(proc);
    result = apply_procedure(g_env.parent ? g_env.parent : &g_env, proc_obj, &proc_args);
  } else {
    SCM_Function *func_obj = as<SCM_Function>(proc);
    SCM_List func_call;
    func_call.data = proc;
    func_call.next = &proc_args;
    result = eval_with_func(func_obj, &func_call);
  }
  
  // Get the output string
  SCM *output_str = scm_c_get_output_string(port);
  
  return output_str;
}

// make-soft-port: Create a soft port (port with custom procedures)
SCM *scm_c_make_soft_port(SCM_List *args) {
  if (!args || !args->data || !args->next || !args->next->data) {
    eval_error("make-soft-port: requires 2 arguments (pv modes)");
    return nullptr;
  }
  
  SCM *pv_arg = args->data;
  SCM *modes_arg = args->next->data;
  
  // Check pv is a vector
  if (!is_vector(pv_arg)) {
    eval_error("make-soft-port: first argument must be a vector");
    return nullptr;
  }
  
  // Check modes is a string
  if (!is_str(modes_arg)) {
    eval_error("make-soft-port: second argument must be a string");
    return nullptr;
  }
  
  SCM_Vector *pv = as<SCM_Vector>(pv_arg);
  SCM_String *modes = as<SCM_String>(modes_arg);
  
  // Vector must be length 5 or 6
  if (pv->length < 5 || pv->length > 6) {
    eval_error("make-soft-port: vector must have length 5 or 6");
    return nullptr;
  }
  
  // Parse modes string to determine if input, output, or both
  bool is_input = false;
  bool is_output = false;
  for (int i = 0; i < modes->len; i++) {
    if (modes->data[i] == 'r') {
      is_input = true;
    } else if (modes->data[i] == 'w') {
      is_output = true;
    }
  }
  
  if (!is_input && !is_output) {
    eval_error("make-soft-port: modes string must contain 'r' or 'w'");
    return nullptr;
  }
  
  // Create soft port
  SCM_Port *port = gc_new<SCM_Port>(GC_PORT);
  port->port_type = PORT_SOFT;
  port->is_input = is_input;  // Set to true if 'r' in modes, but we also check modes for 'w'
  port->is_closed = false;
  port->file = nullptr;
  port->string_data = nullptr;
  port->string_pos = 0;
  port->string_len = 0;
  port->output_buffer = nullptr;
  port->output_len = 0;
  port->output_capacity = 0;
  port->soft_procedures = pv;  // Store reference to the vector
  // Store modes string for checking read/write capabilities
  port->soft_modes = (char*)malloc(modes->len + 1);
  memcpy(port->soft_modes, modes->data, modes->len);
  port->soft_modes[modes->len] = '\0';
  
  return wrap_port(port);
}

// with-output-to-string: run thunk with output captured to a string.
//
// Returns the captured string, not the thunk's value -- Guile 1.8.8 does the same:
//   (with-output-to-string (lambda () (display "hi") (display 42)))  ->  "hi42"
// The old port is restored even if the thunk errors, because scm_c_catch unwinds
// through the C++ frame that holds it.
SCM *scm_c_with_output_to_string(SCM *thunk) {
  if (!is_proc(thunk)) {
    eval_error("with-output-to-string: expected a procedure");
    return nullptr;
  }
  SCM *saved = scm_current_output_port();
  SCM *port = scm_c_open_output_string();
  if (!port) {
    return nullptr;
  }
  scm_set_current_output_port(port);
  // print_ast writes with printf, so redirecting the port alone left the thunk's
  // output on the terminal and returned an empty string. The C stream has to follow.
  char *captured = nullptr;
  size_t captured_len = 0;
  FILE *mem = open_memstream(&captured, &captured_len);
  FILE *saved_stdout = stdout;
  if (mem) stdout = mem;
  SCM *thunk_result = apply_procedure_with_values(as<SCM_Procedure>(thunk)->env,
                                                  as<SCM_Procedure>(thunk), nullptr);
  if (mem) {
    stdout = saved_stdout;
    fclose(mem);
  }
  scm_set_current_output_port(saved);
  if (!thunk_result) {
    free(captured);
    return nullptr;
  }
  // Anything the thunk printed through the port itself goes first, then whatever
  // went through the C stream.
  SCM *port_text = scm_c_get_output_string(port);
  if (captured && captured_len > 0) {
    SCM_String *ps = as<SCM_String>(port_text);
    size_t total = (size_t)ps->len + captured_len;
    char *joined = new char[total + 1];
    memcpy(joined, ps->data, (size_t)ps->len);
    memcpy(joined + ps->len, captured, captured_len);
    joined[total] = '\0';
    SCM *out = scm_from_c_string(joined, total);
    delete[] joined;
    free(captured);
    return out;
  }
  free(captured);
  return port_text;
}

// with-input-from-string: run thunk with str as the current input.
//
// Returns the thunk's value, unlike the output variant.
SCM *scm_c_with_input_from_string(SCM *str, SCM *thunk) {
  if (!is_str(str) || !is_proc(thunk)) {
    eval_error("with-input-from-string: expected a string and a procedure");
    return nullptr;
  }
  SCM *saved = scm_current_input_port();
  SCM *port = scm_c_open_input_string(str);
  if (!port) {
    return nullptr;
  }
  scm_set_current_input_port(port);
  SCM *result = apply_procedure_with_values(as<SCM_Procedure>(thunk)->env, as<SCM_Procedure>(thunk), nullptr);
  scm_set_current_input_port(saved);
  return result;
}

void init_port() {
  // Initialize EOF object
  scm_eof_object();
  
  // Initialize current error port
  scm_current_error_port();

  // Initialize current input/output ports
  scm_current_input_port();
  scm_current_output_port();

  // File ports
  scm_define_function("open-input-file", 1, 0, 0, scm_c_open_input_file);
  scm_define_function("open-output-file", 1, 0, 0, scm_c_open_output_file);
  scm_define_function("close-input-port", 1, 0, 0, scm_c_close_input_port);
  scm_define_function("close-output-port", 1, 0, 0, scm_c_close_output_port);
  
  // String ports
  scm_define_function("open-input-string", 1, 0, 0, scm_c_open_input_string);
  scm_define_function("open-output-string", 0, 0, 0, scm_c_open_output_string);
  scm_define_function("with-output-to-string", 1, 0, 0, scm_c_with_output_to_string);
  scm_define_function("with-input-from-string", 2, 0, 0, scm_c_with_input_from_string);
  scm_define_function("get-output-string", 1, 0, 0, scm_c_get_output_string);
  
  // Port operations
  scm_define_vararg_function("read", scm_c_read);
  scm_define_function("file-exists?", 1, 0, 0, scm_c_file_exists_p);
  scm_define_function("delete-file", 1, 0, 0, scm_c_delete_file);
  scm_define_function("rename-file", 2, 0, 0, scm_c_rename_file);
  scm_define_function("access?", 2, 0, 0, scm_c_access_p);
  scm_define_function("basename", 1, 0, 0, scm_c_basename);
  scm_define_function("dirname", 1, 0, 0, scm_c_dirname);
  scm_define_vararg_function("read-char", scm_c_read_char);
  scm_define_vararg_function("peek-char", scm_c_peek_char);
  scm_define_function("eof-object?", 1, 0, 0, scm_c_is_eof_object);
  scm_define_function("eof-object", 0, 0, 0, scm_c_eof_object);
  scm_define_vararg_function("char-ready?", scm_c_char_ready);
  
  // Port predicates
  scm_define_function("input-port?", 1, 0, 0, scm_c_is_input_port);
  scm_define_function("output-port?", 1, 0, 0, scm_c_is_output_port);
  
  // Port write operations
  scm_define_vararg_function("write-char", scm_c_write_char);
  
  // Current ports
  scm_define_function("current-error-port", 0, 0, 0, scm_current_error_port);
  scm_define_function("set-current-error-port", 1, 0, 0, scm_set_current_error_port);
  scm_define_function("current-input-port", 0, 0, 0, scm_current_input_port);
  scm_define_function("set-current-input-port", 1, 0, 0, scm_set_current_input_port);
  scm_define_function("current-output-port", 0, 0, 0, scm_current_output_port);
  scm_define_function("set-current-output-port", 1, 0, 0, scm_set_current_output_port);
  scm_define_vararg_function("force-output", scm_force_output);
  
  // Port wrappers
  scm_define_vararg_function("call-with-input-file", scm_c_call_with_input_file);
  scm_define_vararg_function("call-with-output-file", scm_c_call_with_output_file);
  scm_define_vararg_function("call-with-input-string", scm_c_call_with_input_string);
  scm_define_vararg_function("call-with-output-string", scm_c_call_with_output_string);
  
  // Soft ports
  scm_define_vararg_function("make-soft-port", scm_c_make_soft_port);
}

// Register file-static port variables as GC roots
void register_port_roots() {
  gc_register_root(&g_eof_object, "g_eof_object");
  gc_register_root(&g_current_error_port, "g_current_error_port");
  gc_register_root(&g_current_input_port, "g_current_input_port");
  gc_register_root(&g_current_output_port, "g_current_output_port");
}

