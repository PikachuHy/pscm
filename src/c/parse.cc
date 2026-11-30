#include "pscm.h"
#include "runtime.h"
#include "eval.h"
#include "error.h"
#include <ctype.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Simple Scheme parser implementation from scratch

// Parser state
struct Parser {
  const char *input;
  const char *pos;
  const char *filename;
  int line;
  int column;
};

// Parse stack for tracking nested parsing context
struct ParseStackFrame {
  const char *context_type;      // "list", "vector", "string", "quasiquote", etc.
  int start_line;
  int start_column;
  const char *start_pos;         // Position where this context started
  ParseStackFrame *next;
};

static ParseStackFrame *g_parse_stack = nullptr;
static const int MAX_PARSE_STACK_DEPTH = 50;

// Push a parse context onto the stack
static void push_parse_stack(Parser *p, const char *context_type) {
  if (!p) return;
  
  // Count current depth
  int depth = 0;
  ParseStackFrame *frame = g_parse_stack;
  while (frame) {
    depth++;
    frame = frame->next;
  }
  
  if (depth >= MAX_PARSE_STACK_DEPTH) {
    return;  // Stack too deep
  }
  
  ParseStackFrame *new_frame = new ParseStackFrame();
  if (!new_frame) return;
  
  new_frame->context_type = context_type;
  new_frame->start_line = p->line;
  new_frame->start_column = p->column;
  new_frame->start_pos = p->pos;
  new_frame->next = g_parse_stack;
  g_parse_stack = new_frame;
}

// Pop a parse context from the stack
static void pop_parse_stack() {
  if (g_parse_stack) {
    ParseStackFrame *old = g_parse_stack;
    g_parse_stack = g_parse_stack->next;
    delete old;
  }
}

// Print the parse stack
static void print_parse_stack(Parser *p) {
  if (!g_parse_stack) {
    fprintf(stderr, "\nParse stack: (empty - parsing at top level)\n");
    return;
  }
  
  fprintf(stderr, "\n=== Parse Stack (showing nested parsing context) ===\n");
  fprintf(stderr, "Most recent context first (innermost to outermost):\n\n");
  
  ParseStackFrame *frame = g_parse_stack;
  int depth = 0;
  while (frame && depth < 20) {  // Limit to 20 frames
    fprintf(stderr, "  #%d: Parsing %s\n", depth, frame->context_type);
    fprintf(stderr, "       Started at: %s:%d:%d\n", 
            p->filename ? p->filename : "<input>", 
            frame->start_line, frame->start_column);
    
    // Show a snippet of where this context started
    if (frame->start_pos && p->input && frame->start_pos >= p->input) {
      const char *start = frame->start_pos;
      const char *input_end = p->input + strlen(p->input);
      
      // Find line start for better context
      const char *line_start = start;
      while (line_start > p->input && line_start[-1] != '\n') {
        line_start--;
      }
      
      // Find line end
      const char *line_end = start;
      while (line_end < input_end && *line_end != '\n' && *line_end != '\r') {
        line_end++;
      }
      
      int line_len = (int)(line_end - line_start);
      if (line_len > 0 && line_len < 120) {
        // Calculate column in line
        int col_in_line = (int)(start - line_start) + 1;
        
        fprintf(stderr, "       Line %d: ", frame->start_line);
        fwrite(line_start, 1, line_len, stderr);
        fprintf(stderr, "\n");
        fprintf(stderr, "       ");
        for (int i = 0; i < 8 + (int)strlen("Line X: "); i++) {
          fprintf(stderr, " ");
        }
        for (int i = 1; i < col_in_line; i++) {
          fprintf(stderr, " ");
        }
        fprintf(stderr, "^\n");
      } else if (line_len > 0) {
        // Line too long, just show a snippet
        int snippet_len = 60;
        if (start + snippet_len > input_end) {
          snippet_len = (int)(input_end - start);
        }
        fprintf(stderr, "       Context: ");
        fwrite(start, 1, snippet_len, stderr);
        if (start + snippet_len < input_end) {
          fprintf(stderr, "...");
        }
        fprintf(stderr, "\n");
      }
    }
    
    fprintf(stderr, "\n");
    frame = frame->next;
    depth++;
  }
  
  if (frame) {
    fprintf(stderr, "  ... (%d more frames)\n\n", depth);
  }
  fprintf(stderr, "=== End of Parse Stack ===\n");
}

// Error reporting with context
static void parse_error(Parser *p, const char *msg) {
  const char *filename = p->filename ? p->filename : "<input>";
  fprintf(stderr, "%s:%d:%d: parse error: %s\n", filename, p->line, p->column, msg);
  
  // Print parse stack to show nested parsing context
  print_parse_stack(p);
  
  // Print evaluation call stack if available (shows which Scheme function was being evaluated)
  fprintf(stderr, "\n=== Scheme Evaluation Call Stack ===\n");
  print_eval_stack();
  fprintf(stderr, "=== End of Evaluation Call Stack ===\n");
  
  // Show context around the error position
  if (p->input && p->pos) {
    // Find the start of the current line
    const char *line_start = p->pos;
    while (line_start > p->input && line_start[-1] != '\n') {
      line_start--;
    }
    
    // Find the end of the current line
    const char *line_end = p->pos;
    while (*line_end && *line_end != '\n') {
      line_end++;
    }
    
    // Calculate column position in the line
    int col_in_line = (int)(p->pos - line_start) + 1;
    
    // Print the line with error
    int line_len = (int)(line_end - line_start);
    if (line_len > 0 && line_len < 200) {  // Only show if line is reasonable length
      fprintf(stderr, "  %d | ", p->line);
      fwrite(line_start, 1, line_len, stderr);
      fprintf(stderr, "\n");
      
      // Print caret pointing to error position
      fprintf(stderr, "     ");
      for (int i = 1; i < col_in_line; i++) {
        fprintf(stderr, " ");
      }
      fprintf(stderr, "^\n");
    }
    
    // Show surrounding context (previous and next lines if available)
    if (line_start > p->input) {
      // Find previous line
      const char *prev_line_start = line_start - 1;
      while (prev_line_start > p->input && prev_line_start[-1] != '\n') {
        prev_line_start--;
      }
      if (prev_line_start < line_start - 1) {
        const char *prev_line_end = line_start - 1;
        int prev_line_len = (int)(prev_line_end - prev_line_start);
        if (prev_line_len > 0 && prev_line_len < 200) {
          fprintf(stderr, "  %d | ", p->line - 1);
          fwrite(prev_line_start, 1, prev_line_len, stderr);
          fprintf(stderr, "\n");
        }
      }
    }
    
    // Show next line if available
    if (*line_end == '\n') {
      const char *next_line_start = line_end + 1;
      const char *next_line_end = next_line_start;
      while (*next_line_end && *next_line_end != '\n') {
        next_line_end++;
      }
      int next_line_len = (int)(next_line_end - next_line_start);
      if (next_line_len > 0 && next_line_len < 200) {
        fprintf(stderr, "  %d | ", p->line + 1);
        fwrite(next_line_start, 1, next_line_len, stderr);
        fprintf(stderr, "\n");
      }
    }
    
    // Show character context (what we're trying to parse)
    fprintf(stderr, "\n  Current position: column %d, character: ", col_in_line);
    if (*p->pos == '\0') {
      fprintf(stderr, "<EOF>\n");
    } else if (*p->pos == '\n') {
      fprintf(stderr, "<newline>\n");
    } else if (isprint((unsigned char)*p->pos)) {
      fprintf(stderr, "'%c' (0x%02x)\n", *p->pos, (unsigned char)*p->pos);
    } else {
      fprintf(stderr, "<0x%02x>\n", (unsigned char)*p->pos);
    }
    
    // Show next few characters for context
    if (*p->pos != '\0') {
      fprintf(stderr, "  Next characters: ");
      const char *next = p->pos;
      for (int i = 0; i < 20 && *next && *next != '\n'; i++, next++) {
        if (isprint((unsigned char)*next)) {
          fprintf(stderr, "%c", *next);
        } else {
          fprintf(stderr, "\\x%02x", (unsigned char)*next);
        }
      }
      if (*next == '\n') {
        fprintf(stderr, "\\n");
      } else if (*next != '\0') {
        fprintf(stderr, "...");
      }
      fprintf(stderr, "\n");
    }
  }
  
  fflush(stderr);
  eval_error("Parse error: %s", msg);
}

// Skip whitespace and comments
static void skip_whitespace(Parser *p) {
  while (true) {
    while (isspace((unsigned char)*p->pos)) {
      if (*p->pos == '\n') {
        p->line++;
        p->column = 1;
      } else {
        p->column++;
      }
      p->pos++;
    }
    if (*p->pos == ';') {
      // Skip comment until end of line
      while (*p->pos && *p->pos != '\n') {
        p->pos++;
        p->column++;
      }
    } else {
      break;
    }
  }
}

// Check if we're at end of input
static bool is_eof(Parser *p) {
  skip_whitespace(p);
  return *p->pos == '\0';
}

// Peek at current character
static char peek(Parser *p) {
  skip_whitespace(p);
  return *p->pos;
}

// Consume current character
static char consume(Parser *p) {
  skip_whitespace(p);
  char c = *p->pos;
  if (c) {
    p->pos++;
    p->column++;
    if (c == '\n') {
      p->line++;
      p->column = 1;
    }
  }
  return c;
}

SCM *scm_make_ratio(int64_t numerator, int64_t denominator);

// Parse a number (only if it starts with a digit, or +/- followed by a digit)
static SCM *parse_number(Parser *p) {
  const char *start = p->pos;
  int start_line = p->line;
  int start_column = p->column;
  bool negative = false;

  // Radix prefixes: #x #o #b #d, upper or lower case, optionally after a sign.
  //
  // Guile 1.8 reads these and pscm did not, so ice-9/format.scm -- which writes #x20 for the
  // control-character threshold -- failed to parse at all, and any program using a hex
  // literal was rejected.
  {
    const char *q = p->pos;
    bool neg = false;
    if (*q == '-') { neg = true; q++; }
    else if (*q == '+') { q++; }
    if (q[0] == '#' && q[1]) {
      int radix = 0;
      char k = (char)tolower((unsigned char)q[1]);
      if (k == 'x') radix = 16;
      else if (k == 'o') radix = 8;
      else if (k == 'b') radix = 2;
      else if (k == 'd') radix = 10;
      if (radix) {
        const char *digits = q + 2;
        if (!isxdigit((unsigned char)*digits) || (radix == 8 && !isdigit((unsigned char)*digits)) ||
            (radix == 2 && (*digits != '0' && *digits != '1')) ||
            (radix == 10 && !isdigit((unsigned char)*digits))) {
          return nullptr;
        }
        long value = 0;
        while (*digits) {
          int d;
          if (*digits >= '0' && *digits <= '9') d = *digits - '0';
          else if (*digits >= 'a' && *digits <= 'f') d = *digits - 'a' + 10;
          else if (*digits >= 'A' && *digits <= 'F') d = *digits - 'A' + 10;
          else break;              // end of the literal, not an error
          if (d >= radix) return nullptr;
          value = value * radix + d;
          digits++;
        }
        p->pos = digits;
        p->column += (int)(digits - start);
        int64_t result = neg ? -(int64_t)value : (int64_t)value;
        return make_int(result);
      }
    }
  }

  // Only parse as number if it starts with a digit, or +/- followed by a digit
  if (*p->pos == '-') {
    // Check if next char is a digit
    if (!isdigit((unsigned char)p->pos[1])) {
      return nullptr; // Not a number, let it be parsed as symbol
    }
    negative = true;
    p->pos++;
    p->column++;
  } else if (*p->pos == '+') {
    // Check if next char is a digit
    if (!isdigit((unsigned char)p->pos[1])) {
      return nullptr; // Not a number, let it be parsed as symbol
    }
    p->pos++;
    p->column++;
  } else if (!isdigit((unsigned char)*p->pos)) {
    return nullptr;
  }
  
  // Parse integer part
  long int_part = 0;
  while (isdigit((unsigned char)*p->pos)) {
    int_part = int_part * 10 + (*p->pos - '0');
    p->pos++;
    p->column++;
  }
  
  // Rational literal: 6/4 reads as the ratio 3/2, as Guile does.
  //
  // Only the "/" immediately after the integer part with a digit after it, so
  // that the symbol / and a trailing / in an identifier are unaffected.
  if (*p->pos == '/' && isdigit((unsigned char)p->pos[1])) {
    p->pos++;
    p->column++;
    long denom = 0;
    while (isdigit((unsigned char)*p->pos)) {
      denom = denom * 10 + (*p->pos - '0');
      p->pos++;
      p->column++;
    }
    if (denom == 0) {
      eval_error("read: zero denominator in ratio");
      return nullptr;
    }
    return scm_make_ratio(negative ? -int_part : int_part, denom);
  }

  // Check for decimal point
  bool is_float = false;
  double float_value = (double)int_part;
  
  if (*p->pos == '.') {
    is_float = true;
    p->pos++;
    p->column++;
  
    // Parse fractional part
    double fractional = 0.0;
    double divisor = 1.0;
    while (isdigit((unsigned char)*p->pos)) {
      fractional = fractional * 10 + (*p->pos - '0');
      divisor *= 10;
      p->pos++;
      p->column++;
    }
    float_value += fractional / divisor;
  }
  
  // Check for exponent (scientific notation)
  if (*p->pos == 'e' || *p->pos == 'E') {
    is_float = true;
    p->pos++;
    p->column++;
    
    // Parse exponent sign
    bool exp_negative = false;
    if (*p->pos == '-') {
      exp_negative = true;
      p->pos++;
      p->column++;
    } else if (*p->pos == '+') {
      p->pos++;
      p->column++;
    }
    
    // Parse exponent value
    long exp = 0;
    if (!isdigit((unsigned char)*p->pos)) {
      parse_error(p, "expected digit after exponent marker");
    }
    while (isdigit((unsigned char)*p->pos)) {
      exp = exp * 10 + (*p->pos - '0');
      p->pos++;
      p->column++;
    }
    
    // Apply exponent
    double multiplier = 1.0;
    for (long i = 0; i < exp; i++) {
      multiplier *= 10.0;
    }
    if (exp_negative) {
      float_value /= multiplier;
    } else {
      float_value *= multiplier;
    }
  }
  
  // Apply sign
  if (negative) {
    if (is_float) {
      float_value = -float_value;
    } else {
      int_part = -int_part;
    }
  }
  
  // Create SCM object
  SCM *scm = gc_new<SCM>(GC_SCM);
  if (is_float) {
    scm->type = SCM::FLOAT;
    scm->value = double_to_ptr(float_value);
  } else {
    scm->type = SCM::NUM;
    scm->value = (void *)int_part;
  }
  scm->source_loc = nullptr;
  set_source_location(scm, p->filename, start_line, start_column);
  return scm;
}
  
// Parse a character literal (#\A, #\., #\space, #\Space, etc.)
static SCM *parse_char(Parser *p) {
  // Must match '#\'
  if (p->pos[0] != '#' || p->pos[1] != '\\') {
    return nullptr;
  }
  
  const char *start = p->pos;
  int start_line = p->line;
  int start_column = p->column;
  
  p->pos += 2;  // Skip #\
  p->column += 2;
  
  if (*p->pos == '\0') {
    parse_error(p, "unexpected end of input in character literal");
  }
  
  char ch;
  
  // Check for whitespace character (space, tab, newline)
  // This handles #\ followed by a space character
  if (isspace((unsigned char)*p->pos)) {
    if (*p->pos == ' ') {
      ch = ' ';
      p->pos++;
      p->column++;
    } else if (*p->pos == '\n') {
      ch = '\n';
      p->pos++;
      p->column++;
    } else if (*p->pos == '\t') {
      ch = '\t';
      p->pos++;
      p->column++;
    } else {
      // Other whitespace, just use it as-is
      ch = *p->pos;
      p->pos++;
      p->column++;
    }
  }
  // Check for named characters (case-insensitive)
  else if (isalpha((unsigned char)*p->pos)) {
    const char *name_start = p->pos;
    while (isalpha((unsigned char)*p->pos)) {
      p->pos++;
      p->column++;
    }
    
    int len = p->pos - name_start;
    // Check for common named characters (case-insensitive)
    // Use case-insensitive comparison
    if (len == 5) {
      // Check for "space" (case-insensitive: space, Space, SPACE, etc.)
      char name_lower[6];
      for (int i = 0; i < 5; i++) {
        name_lower[i] = (char)tolower((unsigned char)name_start[i]);
      }
      name_lower[5] = '\0';
      if (strcmp(name_lower, "space") == 0) {
        ch = ' ';
      } else {
        // Not a named character, treat the first character as the character value
        p->pos = name_start;
        p->column = start_column + 2;
        ch = *p->pos;
        p->pos++;
        p->column++;
      }
    } else if (len == 7) {
      // Check for "newline" (case-insensitive)
      char name_lower[8];
      for (int i = 0; i < 7; i++) {
        name_lower[i] = (char)tolower((unsigned char)name_start[i]);
      }
      name_lower[7] = '\0';
      if (strcmp(name_lower, "newline") == 0) {
        ch = '\n';
      } else {
        // Not a named character, treat the first character as the character value
        p->pos = name_start;
        p->column = start_column + 2;
        ch = *p->pos;
        p->pos++;
        p->column++;
      }
    } else if (len == 3) {
      // Check for "tab" (case-insensitive)
      // Also support "ht" for compatibility, though it's 2 characters
      char name_lower[4];
      for (int i = 0; i < 3; i++) {
        name_lower[i] = (char)tolower((unsigned char)name_start[i]);
      }
      name_lower[3] = '\0';
      if (strcmp(name_lower, "tab") == 0) {
        ch = '\t';
      } else {
        // Not a named character, treat the first character as the character value
        p->pos = name_start;
        p->column = start_column + 2;
        ch = *p->pos;
        p->pos++;
        p->column++;
      }
    } else if (len == 2) {
      // Check for "ht" (horizontal tab, R4RS standard name)
      char name_lower[3];
      for (int i = 0; i < 2; i++) {
        name_lower[i] = (char)tolower((unsigned char)name_start[i]);
      }
      name_lower[2] = '\0';
      if (strcmp(name_lower, "ht") == 0) {
        ch = '\t';
      } else {
        // Not a named character, treat the first character as the character value
        p->pos = name_start;
        p->column = start_column + 2;
        ch = *p->pos;
        p->pos++;
        p->column++;
      }
    } else {
      // Not a named character, treat the first character as the character value
      // This handles cases like #\A where A is a letter
      p->pos = name_start;
      p->column = start_column + 2;
      ch = *p->pos;
      p->pos++;
      p->column++;
    }
  } else {
    // Single character (non-letter or any single char after #\)
    ch = *p->pos;
    p->pos++;
    p->column++;
  }
  
  SCM *scm = scm_from_char(ch);
  set_source_location(scm, p->filename, start_line, start_column);
  return scm;
}

// Forward declarations
static SCM *parse_expr(Parser *p);
static SCM *parse_unquote_in_list(Parser *p);

// Parse a vector (#(element1 element2 ...))
static SCM *parse_vector(Parser *p) {
  // Must match '#('
  if (p->pos[0] != '#' || p->pos[1] != '(') {
    return nullptr;
  }
  
  const char *start = p->pos;
  int start_line = p->line;
  int start_column = p->column;
  
  push_parse_stack(p, "vector");
  
  p->pos += 2;  // Skip #(
  p->column += 2;
  
  skip_whitespace(p);
  
  // Check for empty vector
  if (*p->pos == ')') {
    p->pos++; // consume ')'
    p->column++;
    
    pop_parse_stack();  // Successfully parsed empty vector
    
    auto vec = gc_new<SCM_Vector>(GC_VECTOR);
    vec->elements = nullptr;
    vec->length = 0;
    
    SCM *scm = wrap(vec);
    set_source_location(scm, p->filename, start_line, start_column);
    return scm;
  }
  
  // Parse vector elements
  SCM_List dummy = make_list_dummy();
  SCM_List *tail = &dummy;
  
  while (*p->pos && *p->pos != ')') {
    // Check for unquote/unquote-splicing in vector context
    SCM *elem = parse_unquote_in_list(p);
    if (!elem) {
      elem = parse_expr(p);
    }
    if (!elem) {
      pop_parse_stack();  // Pop before error
      parse_error(p, "expected expression in vector");
    }
    
    SCM_List *node = make_list(elem);
    tail->next = node;
    tail = node;
    
    skip_whitespace(p);
  }
  
  if (*p->pos != ')') {
    parse_error(p, "expected ')' to close vector");
  }
  p->pos++; // consume ')'
  p->column++;
  
  // Convert list to vector
  int count = 0;
  SCM_List *current = dummy.next;
  while (current) {
    count++;
    current = current->next;
  }
  
  auto vec = gc_new<SCM_Vector>(GC_VECTOR);
  vec->length = count;
  if (count > 0) {
    vec->elements = new SCM*[count];
    current = dummy.next;
    for (int i = 0; i < count; i++) {
      vec->elements[i] = current->data;
      current = current->next;
    }
  } else {
    vec->elements = nullptr;
  }
  
  SCM *scm = wrap(vec);
  set_source_location(scm, p->filename, start_line, start_column);
  return scm;
}

// Parse a string
static SCM *parse_string(Parser *p) {
  if (*p->pos != '"') {
    return nullptr;
  }
  int start_line = p->line;
  int start_column = p->column;
  
  push_parse_stack(p, "string");
  
  p->pos++; // consume opening quote
  p->column++;
  
  const char *start = p->pos;
  bool escape = false;
  
  // First pass: find the end of the string and track line numbers
  while (*p->pos) {
    if (escape) {
      escape = false;
      p->pos++;
      p->column++;
      continue;
    }
    if (*p->pos == '\\') {
      escape = true;
      p->pos++;
      p->column++;
      continue;
    }
    if (*p->pos == '"') {
      break;
    }
    if (*p->pos == '\n') {
      p->line++;
      p->column = 1;
    }
    p->pos++;
    p->column++;
  }
  
  if (*p->pos != '"') {
    pop_parse_stack();  // Pop before error
    parse_error(p, "unterminated string");
  }
  const char *end = p->pos;
  p->pos++; // consume closing quote
  p->column++;
  
  pop_parse_stack();  // Successfully parsed string
  
  // Second pass: process escape sequences and calculate actual length
  const char *src = start;
  int actual_len = 0;
  escape = false;
  
  while (src < end) {
    if (escape) {
      escape = false;
      // Escape sequence counts as one character
      actual_len++;
      src++;
    } else if (*src == '\\') {
      escape = true;
      src++;
    } else {
      actual_len++;
      src++;
    }
  }
  
  // Third pass: build the actual string
  char *str_data = new char[actual_len + 1];
  src = start;
  char *dst = str_data;
  escape = false;
  
  while (src < end) {
    if (escape) {
      escape = false;
      switch (*src) {
        case 'n': *dst++ = '\n'; break;
        case 't': *dst++ = '\t'; break;
        case 'r': *dst++ = '\r'; break;
        case '\\': *dst++ = '\\'; break;
        case '"': *dst++ = '"'; break;
        default: *dst++ = *src; break;
      }
      src++;
    } else if (*src == '\\') {
      escape = true;
      src++;
    } else {
      *dst++ = *src++;
    }
  }
  *dst = '\0';
  
  // Create string object directly
  SCM_String *s = gc_new<SCM_String>(GC_STRING);
  s->data = str_data;  // Use the allocated buffer directly
  s->len = actual_len;
  
  pop_parse_stack();  // Successfully parsed string
  
  SCM *scm = wrap((SCM_String *)s);
  set_source_location(scm, p->filename, start_line, start_column);
  return scm;
}

// Parse a symbol or special literal
static SCM *parse_symbol(Parser *p) {
  const char *start = p->pos;
  int start_line = p->line;
  int start_column = p->column;
  int len = 0;
  
  // Check for special literals first
  if (strncmp(p->pos, "#t", 2) == 0 && 
      (p->pos[2] == '\0' || isspace((unsigned char)p->pos[2]) || 
       p->pos[2] == ')' || p->pos[2] == '(' || p->pos[2] == ';')) {
    p->pos += 2;
    p->column += 2;
    SCM *result = scm_bool_true();
    set_source_location(result, p->filename, start_line, start_column);
    return result;
  }
  
  if (strncmp(p->pos, "#f", 2) == 0 && 
      (p->pos[2] == '\0' || isspace((unsigned char)p->pos[2]) || 
       p->pos[2] == ')' || p->pos[2] == '(' || p->pos[2] == ';')) {
    p->pos += 2;
    p->column += 2;
    SCM *result = scm_bool_false();
    set_source_location(result, p->filename, start_line, start_column);
    return result;
  }
  
  // Parse regular symbol
  // Symbols can contain: letters, digits, and special characters
  while (*p->pos &&
         (isalnum((unsigned char)*p->pos) ||
          *p->pos == '\\' ||
          strchr("!$%&*+-./:<=>?@^_~|", *p->pos) != nullptr)) {
    if (*p->pos == '\\') {
      // Guile 1.8 backslash escape: next character is part of the symbol literally
      len++; p->pos++; p->column++;  // consume backslash
      if (*p->pos && !isspace((unsigned char)*p->pos) &&
          *p->pos != '(' && *p->pos != ')' && *p->pos != ';') {
        len++; p->pos++; p->column++;  // consume escaped character
      }
    } else {
      len++;
      p->pos++;
      p->column++;
    }
  }
  
  if (len == 0) {
    return nullptr;
  }
  
  // Build symbol name, filtering out backslash escape characters
  char *sym_data = new char[len + 1];
  int dst = 0;
  for (int i = 0; i < len; i++) {
    if (start[i] == '\\' && i + 1 < len) {
      i++;  // skip backslash, next char is literal part of symbol
      sym_data[dst++] = start[i];
    } else if (start[i] != '\\') {
      sym_data[dst++] = start[i];
    }
  }
  sym_data[dst] = '\0';

  SCM *scm = create_sym(sym_data, dst);
  set_source_location(scm, p->filename, start_line, start_column);
  delete[] sym_data;
  return scm;
}


// Forward declarations
static SCM *parse_expr(Parser *p);
static SCM *parse_unquote_in_list(Parser *p);

// Parse a quoted expression
static SCM *parse_quote(Parser *p) {
  if (*p->pos != '\'') {
    return nullptr;
  }
  
  push_parse_stack(p, "quote");
  
  p->pos++; // consume quote
  p->column++;
  
  // Special case: '#\ followed by character literal
  // In Scheme, '#\Space is valid, and '#\  (with space) is also valid
  // where '#\  means a space character literal
  if (p->pos[0] == '#' && p->pos[1] == '\\') {
    // This is '#\... - parse as character literal
    SCM *quoted = parse_char(p);
    if (!quoted) {
      parse_error(p, "expected character literal after '#\\");
    }
    
    // Build (quote char)
    SCM *quote_sym = scm_sym_quote();
    SCM_List *list = make_list(quote_sym, quoted);
    
    SCM *scm = wrap((SCM_List *)list);
    return scm;
  }
  
  // After quote, we need to parse the expression
  // But in list context (like in quasiquote), we might have ',name
  // which should be parsed as (quote ,name) where ,name is an unquote
  // So we need to check for unquote first
  SCM *quoted = parse_unquote_in_list(p);
  if (!quoted) {
    // parse_expr will skip whitespace, which is correct for most cases
    quoted = parse_expr(p);
  }
  if (!quoted) {
    pop_parse_stack();  // Pop before error
    parse_error(p, "expected expression after quote");
  }
  
    // Build (quote expr)
    SCM *quote_sym = scm_sym_quote();
    SCM_List *list = make_list(quote_sym, quoted);
    
    pop_parse_stack();  // Successfully parsed quote
    
    SCM *scm = wrap((SCM_List *)list);
    return scm;
  }

// Parse a quasiquoted expression (backquote `)
static SCM *parse_quasiquote(Parser *p) {
  if (*p->pos != '`') {
    return nullptr;
  }
  
  push_parse_stack(p, "quasiquote");
  
  p->pos++; // consume backquote
  p->column++;
  
  // After quasiquote, we might have unquote directly (like `,expr)
  // Check for unquote first
  SCM *quoted = parse_unquote_in_list(p);
  if (!quoted) {
    quoted = parse_expr(p);
  }
  if (!quoted) {
    pop_parse_stack();  // Pop before error
    parse_error(p, "expected expression after quasiquote");
  }
  
  // Build (quasiquote expr)
  SCM *quasiquote_sym = scm_sym_quasiquote();
  SCM_List *list = make_list(quasiquote_sym, quoted);
  
  pop_parse_stack();  // Successfully parsed quasiquote
  
  SCM *scm = wrap((SCM_List *)list);
  return scm;
}

// Parse an unquote expression (comma ,)
// This is called when we encounter a comma in a list context
// Handles nested unquotes: ,,name means (unquote (unquote name))
static SCM *parse_unquote_in_list(Parser *p) {
  if (*p->pos != ',') {
    return nullptr;
  }
  
  // Check for unquote-splicing (,@)
  if (p->pos[1] == '@') {
    p->pos += 2; // consume ,@
    p->column += 2;
    
    SCM *expr = parse_expr(p);
    if (!expr) {
      parse_error(p, "expected expression after unquote-splicing");
    }
    
    // Build (unquote-splicing expr)
    SCM *unquote_splicing_sym = scm_sym_unquote_splicing();
    SCM_List *list = make_list(unquote_splicing_sym, expr);
    
    SCM *scm = wrap((SCM_List *)list);
    return scm;
  }
  
  // Regular unquote
  p->pos++; // consume comma
  p->column++;
  
  // Check if next token is an unquote (for nested unquotes)
  // But also check for quote (for ,'name syntax)
  skip_whitespace(p);
  
  // Check for quote after comma (,'name syntax)
  if (*p->pos == '\'') {
    // Parse the quote, which will handle the unquote inside
    SCM *quoted = parse_quote(p);
    if (!quoted) {
      parse_error(p, "expected expression after unquote");
    }
    
    // Build (unquote quoted)
    SCM *unquote_sym = scm_sym_unquote();
    SCM_List *list = make_list(unquote_sym, quoted);
    
    SCM *scm = wrap((SCM_List *)list);
    return scm;
  }
  
  // Check for another comma (nested unquote: ,,name means (unquote (unquote name)))
  // This happens in nested quasiquotes: `(a `(b ,,name d) e)
  if (*p->pos == ',') {
    // Recursively parse the inner unquote
    SCM *inner_unquote = parse_unquote_in_list(p);
    if (!inner_unquote) {
      parse_error(p, "expected expression after nested unquote");
    }
    
    // Build (unquote inner_unquote)
    SCM *unquote_sym = scm_sym_unquote();
    SCM_List *list = make_list(unquote_sym, inner_unquote);
    
    SCM *scm = wrap((SCM_List *)list);
    return scm;
  }
  
  SCM *expr = parse_expr(p);
  if (!expr) {
    parse_error(p, "expected expression after unquote");
  }
  
  // Build (unquote expr)
  SCM *unquote_sym = scm_sym_unquote();
  SCM_List *list = make_list(unquote_sym, expr);
  
  SCM *scm = wrap((SCM_List *)list);
  return scm;
}

// Parse a list
static SCM *parse_list(Parser *p) {
  if (*p->pos != '(') {
    return nullptr;
  }
  int start_line = p->line;
  int start_column = p->column;
  
  push_parse_stack(p, "list");
  
  p->pos++; // consume '('
  p->column++;
  
  SCM_List dummy = make_list_dummy();
  SCM_List *tail = &dummy;
  
  skip_whitespace(p);
  
  // Check for empty list
  if (*p->pos == ')') {
    p->pos++; // consume ')'
    p->column++;
    SCM *result = scm_nil();
    set_source_location(result, p->filename, start_line, start_column);
    return result;
  }
  
  // Parse list elements
  while (*p->pos && *p->pos != ')') {
    // Check for quote first (since ',name should be parsed as (quote ,name))
    SCM *elem = parse_quote(p);
    if (!elem) {
      // Check for unquote/unquote-splicing in list context
      elem = parse_unquote_in_list(p);
      if (!elem) {
        elem = parse_expr(p);
      }
    }
    if (!elem) {
      pop_parse_stack();  // Pop before error
      parse_error(p, "expected expression in list");
    }
    
    SCM_List *node = make_list(elem);
    tail->next = node;
    tail = node;
    
    skip_whitespace(p);
    
    // Check for dotted pair
    // But first, check if the dot is part of a symbol (like ... or !..)
    // A dot is a dotted pair marker only if it's followed by whitespace and then an expression
    if (*p->pos == '.') {
      // Peek ahead to see if this is part of a symbol
      const char *peek_pos = p->pos + 1;
      
      // Check if dot is immediately followed by another dot or symbol character
      // If so, it's part of a symbol (like ...)
      if (*peek_pos == '.' || 
          isalnum((unsigned char)*peek_pos) || 
          strchr("!$%&*+-./:<=>?@^_~", *peek_pos) != nullptr) {
        // This dot is part of a symbol, continue parsing the next element
        // The dot will be consumed as part of the symbol
        continue;
      }
      
      // Skip whitespace to check what comes after the dot
      while (isspace((unsigned char)*peek_pos)) {
        peek_pos++;
      }
      
      // If dot is followed by ')' or end of input, it's a dotted pair marker
      if (*peek_pos == ')' || *peek_pos == '\0') {
        // This is a dotted pair marker
        p->pos++;
        p->column++;
        skip_whitespace(p);
        
        // Check for unquote/unquote-splicing in dotted pair context
        SCM *cdr = parse_unquote_in_list(p);
        if (!cdr) {
          cdr = parse_expr(p);
        }
        if (!cdr) {
          pop_parse_stack();  // Pop before error
          parse_error(p, "expected expression after dot");
        }
        
        // Create node for cdr and mark it as dotted pair
        if (is_pair(cdr)) {
          // When cdr is a pair, wrap it in a node to store it
          // This allows us to mark the wrapper as dotted, while keeping the
          // cdr list itself unmarked (if it's a proper list)
          tail->next = make_list(cdr);
          tail->next->is_dotted = true;  // Mark the wrapper node as dotted
          // The cdr list itself (cdr) is not modified - its internal structure
          // remains unchanged. The printing code will check if cdr is a proper
          // list and expand it: (a b . (c d)) -> (a b c d)
        } else {
          tail->next = make_list(cdr);
          tail->next->is_dotted = true;  // Mark as dotted pair's cdr
        }
        skip_whitespace(p);
        break;
      }
      
      // Otherwise, the dot is followed by something else (might be part of symbol or dotted pair)
      // Try to parse as dotted pair first
      p->pos++;
      p->column++;
      skip_whitespace(p);
      
      // Check for unquote/unquote-splicing in dotted pair context
      SCM *cdr = parse_unquote_in_list(p);
      if (!cdr) {
        cdr = parse_expr(p);
      }
      if (!cdr) {
        pop_parse_stack();  // Pop before error
        parse_error(p, "expected expression after dot");
      }
      
      // Create node for cdr and mark it as dotted pair
      if (is_pair(cdr)) {
        tail->next = make_list(cdr);
        tail->next->is_dotted = true;
      } else {
        tail->next = make_list(cdr);
        tail->next->is_dotted = true;
      }
      skip_whitespace(p);
      break;
    }
  }
  
  if (*p->pos != ')') {
    pop_parse_stack();  // Pop before error
    parse_error(p, "expected ')' to close list");
  }
  p->pos++; // consume ')'
  p->column++;
  
  pop_parse_stack();  // Successfully parsed list
  
  if (dummy.next) {
    SCM *scm = wrap((SCM_List *)dummy.next);
    scm->source_loc = nullptr;  // Initialize to nullptr
    set_source_location(scm, p->filename, start_line, start_column);
    return scm;
  }
  SCM *result = scm_nil();
  set_source_location(result, p->filename, start_line, start_column);
  return result;
}

// Parse an expression
static SCM *parse_expr(Parser *p) {
  skip_whitespace(p);
  
  if (*p->pos == '\0') {
    return nullptr;
  }
  
  // Try different parsers
  SCM *result = nullptr;
  
  // Quote
  if (*p->pos == '\'') {
    return parse_quote(p);
  }
  
  // Quasiquote (backquote)
  if (*p->pos == '`') {
    return parse_quasiquote(p);
  }
  
  // List
  if (*p->pos == '(') {
    return parse_list(p);
  }
  
  // String
  if (*p->pos == '"') {
    return parse_string(p);
  }
  
  // #:keyword syntax (Guile style keywords like #:use-module, #:export, etc.)
  if (p->pos[0] == '#' && p->pos[1] == ':') {
    int kw_line = p->line;
    int kw_col = p->column;
    p->pos += 2; // skip #:
    // Read the keyword name and give it a representation that cannot collide with an
    // ordinary symbol: Guile 1.8's keywords are a separate type, and `(eq? #:foo
    // 'foo)` is #f there. A leading " #:" makes that distinction in an interned
    // symbol name -- a space cannot start an ordinary symbol, and the writer turns
    // the prefix back into `#:`.
    SCM *result = parse_symbol(p);
    if (result && is_sym(result)) {
      SCM_Symbol *plain = as<SCM_Symbol>(result);
      char *buf = new char[plain->data ? strlen(plain->data) + 4 : 4];
      snprintf(buf, plain->data ? strlen(plain->data) + 4 : 4, " #:%s", plain->data ? plain->data : "");
      SCM *kw = create_sym(buf, strlen(buf));
      delete[] buf;
      set_source_location(kw, p->filename, kw_line, kw_col);
      return kw;
    }
    if (!result) {
      parse_error(p, "expected identifier after #:");
    }
    return result;
  }

  // #{...}# symbol reader syntax (Guile 1.8)
  // Creates a symbol whose name is the literal content between #{ and }#
  if (p->pos[0] == '#' && p->pos[1] == '{') {
    int sym_start_line = p->line;
    int sym_start_col = p->column;
    p->pos += 2;  // skip #{
    p->column += 2;
    const char *content_start = p->pos;
    int brace_depth = 1;
    while (*p->pos && brace_depth > 0) {
      if (*p->pos == '{') brace_depth++;
      else if (*p->pos == '}') brace_depth--;
      if (brace_depth > 0) {
        if (*p->pos == '\n') { p->line++; p->column = 0; }
        else p->column++;
        p->pos++;
      }
    }
    if (brace_depth != 0) {
      parse_error(p, "unterminated #{...}# reader syntax");
      return nullptr;
    }
    int content_len = (p->pos) - content_start;
    p->pos++;  // skip closing }
    p->column++;
    if (p->pos[0] != '#') {
      parse_error(p, "expected # after } in #{...}#");
      return nullptr;
    }
    p->pos++;  // skip closing #
    p->column++;

    char *name = new char[content_len + 1];
    memcpy(name, content_start, content_len);
    name[content_len] = '\0';
    SCM *sym = create_sym(name, content_len);
    set_source_location(sym, p->filename, sym_start_line, sym_start_col);
    delete[] name;
    return sym;
  }

  // Character literal (#\A, #\., etc.)
  result = parse_char(p);
  if (result) {
    return result;
  }
  
  // Vector literal (#(element1 element2 ...))
  result = parse_vector(p);
  if (result) {
    return result;
  }
  
  // Special case: check for 1+ and 1- symbols before parsing as number
  // These are valid Scheme identifiers that start with a digit
  if ((strncmp(p->pos, "1+", 2) == 0 && 
       (p->pos[2] == '\0' || isspace((unsigned char)p->pos[2]) || 
        p->pos[2] == ')' || p->pos[2] == '(' || p->pos[2] == ';')) ||
      (strncmp(p->pos, "1-", 2) == 0 && 
       (p->pos[2] == '\0' || isspace((unsigned char)p->pos[2]) || 
        p->pos[2] == ')' || p->pos[2] == '(' || p->pos[2] == ';'))) {
    // Parse as symbol instead of number
    result = parse_symbol(p);
    if (result) {
      return result;
    }
  }
  
  // Number
  result = parse_number(p);
  if (result) {
    return result;
  }
  
  // Symbol or special literal
  result = parse_symbol(p);
  if (result) {
    return result;
  }
  
  // Unknown token - provide more context
  char context[128];
  if (*p->pos == '\0') {
    snprintf(context, sizeof(context), "unexpected end of input");
  } else if (isprint((unsigned char)*p->pos)) {
    snprintf(context, sizeof(context), "unexpected character '%c' (0x%02x)", *p->pos, (unsigned char)*p->pos);
  } else {
    snprintf(context, sizeof(context), "unexpected character (0x%02x)", (unsigned char)*p->pos);
  }
  parse_error(p, context);
  return nullptr;
}

// Parse a single expression from input
SCM *parse(const char *s) {
  Parser p;
  p.input = s;
  p.pos = s;
  p.filename = nullptr;
  p.line = 1;
  p.column = 1;
  
  SCM *result = parse_expr(&p);
  if (!result) {
    // Provide more context about what we were trying to parse
    skip_whitespace(&p);
    if (*p.pos == '\0') {
      parse_error(&p, "expected expression (reached end of input)");
    } else {
      char context[64];
      int len = 0;
      const char *pos = p.pos;
      while (len < 60 && *pos && *pos != '\n' && *pos != ' ' && *pos != '\t') {
        if (isprint((unsigned char)*pos)) {
          context[len++] = *pos;
        } else {
          break;
        }
        pos++;
      }
      context[len] = '\0';
      if (len > 0) {
        char msg[128];
        snprintf(msg, sizeof(msg), "expected expression (found: '%s'...)", context);
        parse_error(&p, msg);
      } else {
        parse_error(&p, "expected expression");
      }
    }
  }
  
  skip_whitespace(&p);
  if (*p.pos != '\0') {
    // Show what extra input we found
    char extra[64];
    int len = 0;
    const char *pos = p.pos;
    while (len < 60 && *pos && *pos != '\n') {
      if (isprint((unsigned char)*pos)) {
        extra[len++] = *pos;
      } else {
        break;
      }
      pos++;
    }
    extra[len] = '\0';
    if (len > 0) {
      char msg[128];
      snprintf(msg, sizeof(msg), "extra input after expression: '%s'...", extra);
      parse_error(&p, msg);
    } else {
      parse_error(&p, "extra input after expression");
    }
  }
  
  return result;
}

// Read file content
static char *read_file_content(const char *filename) {
  FILE *f = fopen(filename, "r");
  if (!f) {
    fprintf(stderr, "ERROR: cannot open file: %s\n", filename);
    return nullptr;
  }
  
  // Get file size
  fseek(f, 0, SEEK_END);
  long size = ftell(f);
  fseek(f, 0, SEEK_SET);
  
  // Allocate buffer
  char *buffer = new char[size + 1];
  size_t read = fread(buffer, 1, size, f);
  buffer[read] = '\0';
  fclose(f);
  
  return buffer;
}

// Parse file and return list of expressions
SCM_List *parse_file(const char *filename) {
  char *content = read_file_content(filename);
  if (!content) {
    return nullptr;
  }
  
  Parser p;
  p.input = content;
  p.pos = content;
  p.filename = filename;
  p.line = 1;
  p.column = 1;
  
  SCM_List dummy = make_list_dummy();
  SCM_List *tail = &dummy;
  
  int expr_count = 0;
  while (!is_eof(&p)) {
    // Save position before parsing
    const char *before_pos = p.pos;
    int before_line = p.line;
    int before_column = p.column;
    
    SCM *expr = parse_expr(&p);
    if (!expr) {
      // If we didn't make progress, break to avoid infinite loop
      if (p.pos == before_pos && p.line == before_line && p.column == before_column) {
        // We're stuck - provide helpful error message
        fprintf(stderr, "\nParse failed at expression #%d\n", expr_count + 1);
        fprintf(stderr, "Successfully parsed %d expressions before failure\n", expr_count);
        parse_error(&p, "failed to parse expression (parser made no progress)");
      }
      break;
    }
    
    expr_count++;
    SCM_List *node = make_list(expr);
    tail->next = node;
    tail = node;
    
    // Clear parse stack after successful parse of each expression
    while (g_parse_stack) {
      pop_parse_stack();
    }
    
    skip_whitespace(&p);
  }
  
  // Clear any remaining stack frames
  while (g_parse_stack) {
    pop_parse_stack();
  }
  
  delete[] content;
  return dummy.next;
}

// Parse string and return list of expressions (similar to parse_file but for strings)
// Forward declaration removed - function is now non-static
SCM_List *parse_string(const char *str) {
  if (!str) {
    return nullptr;
  }
  
  Parser p;
  p.input = str;
  p.pos = str;
  p.filename = nullptr;  // No filename for string input
  p.line = 1;
  p.column = 1;
  
  SCM_List dummy = make_list_dummy();
  SCM_List *tail = &dummy;
  
  int expr_count = 0;
  while (!is_eof(&p)) {
    // Save position before parsing
    const char *before_pos = p.pos;
    int before_line = p.line;
    int before_column = p.column;
    
    SCM *expr = parse_expr(&p);
    if (!expr) {
      // If we didn't make progress, break to avoid infinite loop
      if (p.pos == before_pos && p.line == before_line && p.column == before_column) {
        // We're stuck - provide helpful error message
        fprintf(stderr, "\nParse failed at expression #%d\n", expr_count + 1);
        fprintf(stderr, "Successfully parsed %d expressions before failure\n", expr_count);
        parse_error(&p, "failed to parse expression (parser made no progress)");
      }
      break;
    }
    
    expr_count++;
    SCM_List *node = make_list(expr);
    tail->next = node;
    tail = node;
    
    // Clear parse stack after successful parse of each expression
    while (g_parse_stack) {
      pop_parse_stack();
    }
    
    skip_whitespace(&p);
  }
  
  // Clear any remaining stack frames
  while (g_parse_stack) {
    pop_parse_stack();
  }
  
  return dummy.next;
}
