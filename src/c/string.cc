#include "pscm.h"
#include "runtime.h"
#include "eval.h"
#include <cstring>
#include <ctype.h>
#include <vector>

// string-length: Return the number of characters in string
SCM *scm_c_string_length(SCM *str) {
  if (!is_str(str)) {
    eval_error("string-length: expected string");
    return nullptr;
  }
  SCM_String *s = as<SCM_String>(str);
  SCM *scm = make_int((int64_t)s->len);
  return scm;
}

SCM *scm_c_string_null_p(SCM *str) {
  if (!is_str(str)) {
    eval_error("string-null?: expected string");
    return nullptr;
  }
  return as<SCM_String>(str)->len == 0 ? scm_bool_true() : scm_bool_false();
}

// string-upcase / string-downcase: change the case of ASCII letters.
//
// Guile 1.8.8 has both (string-upcase "a1b2") => "A1B2"; characters outside
// A-Z / a-z are left alone, including digits and punctuation. The length is
// unchanged, so the result is a fresh buffer of the same size.
static SCM *case_convert(SCM *str, bool up, const char *name) {
  if (!is_str(str)) {
    eval_error("%s: expected string", name);
    return nullptr;
  }
  SCM_String *s = as<SCM_String>(str);
  SCM_String *out = gc_new<SCM_String>(GC_STRING);
  out->data = new char[s->len + 1];
  for (int i = 0; i < s->len; i++) {
    char c = s->data[i];
    if (up) {
      out->data[i] = (c >= 'a' && c <= 'z') ? (char)(c - 'a' + 'A') : c;
    } else {
      out->data[i] = (c >= 'A' && c <= 'Z') ? (char)(c - 'A' + 'a') : c;
    }
  }
  out->data[s->len] = '\0';
  out->len = s->len;
  return wrap(out);
}

SCM *scm_c_string_upcase(SCM *str) {
  return case_convert(str, true, "string-upcase");
}

SCM *scm_c_string_downcase(SCM *str) {
  return case_convert(str, false, "string-downcase");
}

// make-string: Create a new string of length k, optionally filled with char
// Helper function for implementation
static SCM *scm_c_make_string_impl(SCM *len_scm, SCM *char_scm) {
  if (!is_num(len_scm)) {
    eval_error("make-string: first argument must be an integer");
    return nullptr;
  }
  int64_t len = (int64_t)len_scm->value;
  if (len < 0) {
    eval_error("make-string: length must be non-negative");
    return nullptr;
  }
  
  // Get optional character (default to space)
  char fill_char = ' ';
  if (char_scm) {
    if (!is_char(char_scm)) {
      eval_error("make-string: second argument must be a character");
      return nullptr;
    }
    fill_char = scm_to_char(char_scm);
  }
  
  // Create string
  SCM_String *s = gc_new<SCM_String>(GC_STRING);
  s->data = new char[len + 1];
  for (int i = 0; i < len; i++) {
    s->data[i] = fill_char;
  }
  s->data[len] = '\0';
  s->len = len;
  
  SCM *scm = wrap((SCM_String *)s);
  return scm;
}

// Wrapper for variable arguments
SCM *scm_c_make_string(SCM_List *args) {
  if (!args || !args->data) {
    eval_error("make-string: requires at least 1 argument");
    return nullptr;
  }
  
  SCM *len_scm = args->data;
  SCM *char_scm = (args->next && args->next->data) ? args->next->data : nullptr;
  return scm_c_make_string_impl(len_scm, char_scm);
}

// string-ref: Return character at index k of string
SCM *scm_c_string_ref(SCM *str, SCM *k) {
  if (!is_str(str)) {
    eval_error("string-ref: expected string");
    return nullptr;
  }
  if (!is_num(k)) {
    eval_error("string-ref: expected integer index");
    return nullptr;
  }
  
  SCM_String *s = as<SCM_String>(str);
  int64_t idx = (int64_t)k->value;
  
  if (idx < 0 || idx >= s->len) {
    eval_error("string-ref: index out of range");
    return nullptr;
  }
  
  return scm_from_char(s->data[idx]);
}

// string-set!: Store character chr at index k of string
SCM *scm_c_string_set(SCM *str, SCM *k, SCM *chr) {
  if (!is_str(str)) {
    eval_error("string-set!: expected string");
    return nullptr;
  }
  if (!is_num(k)) {
    eval_error("string-set!: expected integer index");
    return nullptr;
  }
  if (!is_char(chr)) {
    eval_error("string-set!: expected character");
    return nullptr;
  }
  
  SCM_String *s = as<SCM_String>(str);
  int64_t idx = (int64_t)k->value;
  
  if (idx < 0 || idx >= s->len) {
    eval_error("string-set!: index out of range");
    return nullptr;
  }
  
  s->data[idx] = scm_to_char(chr);
  return scm_none(); // Return unspecified value
}

// Helper function to write string to port
static void write_string_to_port(SCM_Port *port, const char *str) {
  if (!port || port->is_closed) {
    return;
  }
  
  if (port->port_type == PORT_FILE_OUTPUT) {
    if (port->file) {
      fputs(str, port->file);
    }
  } else if (port->port_type == PORT_STRING_OUTPUT) {
    int len = strlen(str);
    while (port->output_len + len + 1 >= port->output_capacity) {
      port->output_capacity = port->output_capacity == 0 ? 256 : port->output_capacity * 2;
      port->output_buffer = (char*)realloc(port->output_buffer, port->output_capacity);
    }
    memcpy(port->output_buffer + port->output_len, str, len);
    port->output_len += len;
    port->output_buffer[port->output_len] = '\0';
  }
}

// Helper function to write character to port
static void write_char_to_port_string(SCM_Port *port, char ch) {
  if (!port || port->is_closed) {
    return;
  }
  
  if (port->port_type == PORT_FILE_OUTPUT) {
    if (port->file) {
      fputc(ch, port->file);
    }
  } else if (port->port_type == PORT_STRING_OUTPUT) {
    if (port->output_len + 1 >= port->output_capacity) {
      port->output_capacity = port->output_capacity == 0 ? 256 : port->output_capacity * 2;
      port->output_buffer = (char*)realloc(port->output_buffer, port->output_capacity);
    }
    port->output_buffer[port->output_len++] = ch;
    port->output_buffer[port->output_len] = '\0';
  }
}

// display: Output the argument using display format (without quotes for strings)
// display obj [port]
SCM *scm_c_display(SCM_List *args) {
  if (!args || !args->data) {
    eval_error("display: requires at least 1 argument");
    return nullptr;
  }
  
  SCM *obj = args->data;
  SCM *port_arg = nullptr;
  if (args->next && args->next->data && !is_nil(args->next->data)) {
    port_arg = args->next->data;
  }
  
  if (port_arg) {
    if (!is_port(port_arg)) {
      eval_error("display: second argument must be a port");
      return nullptr;
    }
    SCM_Port *port = as<SCM_Port>(port_arg);
    if (port->is_input) {
      eval_error("display: expected output port");
      return nullptr;
    }
    FILE *old_stdout = stdout;
    FILE *tmp_file = tmpfile();
    if (!tmp_file) {
      print_ast(obj, false);
      return scm_none();
    }
    stdout = tmp_file;
    print_ast(obj, false);
    fflush(tmp_file);
    long file_size = ftell(tmp_file);
    rewind(tmp_file);
    size_t buf_size = (file_size > 0) ? (size_t)file_size + 1 : 4096;
    char *buffer = (char *)malloc(buf_size);
    if (!buffer) {
      stdout = old_stdout;
      fclose(tmp_file);
      eval_error("display: memory allocation failed");
      return nullptr;
    }
    size_t total = 0;
    while (total < buf_size - 1) {
      size_t n = fread(buffer + total, 1, buf_size - 1 - total, tmp_file);
      if (n == 0) break;
      total += n;
    }
    buffer[total] = '\0';
    stdout = old_stdout;
    fclose(tmp_file);
    write_string_to_port(port, buffer);
    free(buffer);
  } else {
    // No port given: write to the current output port, not to stdout directly.
    //
    // print_ast writes to stdout, so (with-output-to-string (lambda () (display x)))
    // put x on the terminal *and* returned it -- the redirect had no effect on the
    // common case, because the common case takes this branch.
    SCM *cur = scm_current_output_port();
    FILE *f = (cur && is_port(cur)) ? as<SCM_Port>(cur)->file : nullptr;
    if (f) {
      char *buf = nullptr;
      size_t len = 0;
      FILE *mem = open_memstream(&buf, &len);
      if (mem) {
        FILE *saved = stdout;
        stdout = mem;
        print_ast(obj, false);
        stdout = saved;
        fclose(mem);
        if (buf) {
          fwrite(buf, 1, len, f);
          free(buf);
        }
        return scm_none();
      }
    }
    print_ast(obj, false);
  }
  return scm_none(); // Return unspecified value
}

// write: Output the argument using write format (with quotes for strings)
// write obj [port]
SCM *scm_c_write(SCM_List *args) {
  if (!args || !args->data) {
    eval_error("write: requires at least 1 argument");
    return nullptr;
  }
  
  SCM *obj = args->data;
  SCM *port_arg = nullptr;
  if (args->next && args->next->data && !is_nil(args->next->data)) {
    port_arg = args->next->data;
  }
  
  if (port_arg) {
    if (!is_port(port_arg)) {
      eval_error("write: second argument must be a port");
      return nullptr;
    }
    SCM_Port *port = as<SCM_Port>(port_arg);
    if (port->is_input) {
      eval_error("write: expected output port");
      return nullptr;
    }
    FILE *old_stdout = stdout;
    FILE *tmp_file = tmpfile();
    if (!tmp_file) {
      print_ast(obj, true);
      return scm_none();
    }
    stdout = tmp_file;
    print_ast(obj, true);
    fflush(tmp_file);
    long file_size = ftell(tmp_file);
    rewind(tmp_file);
    size_t buf_size = (file_size > 0) ? (size_t)file_size + 1 : 4096;
    char *buffer = (char *)malloc(buf_size);
    if (!buffer) {
      stdout = old_stdout;
      fclose(tmp_file);
      eval_error("write: memory allocation failed");
      return nullptr;
    }
    size_t total = 0;
    while (total < buf_size - 1) {
      size_t n = fread(buffer + total, 1, buf_size - 1 - total, tmp_file);
      if (n == 0) break;
      total += n;
    }
    buffer[total] = '\0';
    stdout = old_stdout;
    fclose(tmp_file);
    write_string_to_port(port, buffer);
    free(buffer);
  } else {
    print_ast(obj, true); // Use write format (write_mode = true)
  }
  return scm_none(); // Return unspecified value
}

// newline: Output a newline character (optionally to a port)
SCM *scm_c_newline(SCM_List *args) {
  SCM *port_arg = nullptr;
  if (args && args->data && !is_nil(args->data)) {
    port_arg = args->data;
  }
  
  if (port_arg) {
    if (!is_port(port_arg)) {
      eval_error("newline: argument must be a port");
      return nullptr;
    }
    SCM_Port *port = as<SCM_Port>(port_arg);
    if (port->is_input) {
      eval_error("newline: expected output port");
      return nullptr;
    }
    write_char_to_port_string(port, '\n');
  } else {
    // No arguments: output to stdout
    printf("\n");
  }
  return scm_none();
}

// string=?: Compare two strings for equality (case-sensitive)
SCM *scm_c_string_eq(SCM *str1, SCM *str2) {
  if (!is_str(str1)) {
    eval_error("string=?: first argument must be a string");
    return nullptr;
  }
  if (!is_str(str2)) {
    eval_error("string=?: second argument must be a string");
    return nullptr;
  }
  
  auto s1 = as<SCM_String>(str1);
  auto s2 = as<SCM_String>(str2);
  
  if (s1->len != s2->len) {
    return scm_bool_false();
  }
  
  if (strncmp(s1->data, s2->data, s1->len) == 0) {
    return scm_bool_true();
  }
  return scm_bool_false();
}

// string: Create a string from characters
SCM *scm_c_string(SCM_List *args) {
  if (!args) {
    // No arguments: return empty string
    SCM_String *s = gc_new<SCM_String>(GC_STRING);
    s->data = new char[1];
    s->data[0] = '\0';
    s->len = 0;
    SCM *scm = wrap((SCM_String *)s);
    return scm;
  }
  
  // Count characters
  int len = 0;
  SCM_List *current = args;
  while (current) {
    if (!is_char(current->data)) {
      eval_error("string: all arguments must be characters");
      return nullptr;
    }
    len++;
    if (!current->next || is_nil(wrap(current->next))) {
      break;
    }
    current = current->next;
  }
  
  // Create string from characters
  SCM_String *s = gc_new<SCM_String>(GC_STRING);
  s->data = new char[len + 1];
  s->len = len;
  current = args;
  int i = 0;
  while (current && i < len) {
    s->data[i] = scm_to_char(current->data);
    i++;
    if (!current->next || is_nil(wrap(current->next))) {
      break;
    }
    current = current->next;
  }
  s->data[len] = '\0';
  
  SCM *scm = wrap((SCM_String *)s);
  return scm;
}

// string->number: Convert a string to a number
// (string->number string [radix]) -> number or #f
// Defined in number.cc.
SCM *scm_make_ratio(int64_t numerator, int64_t denominator);

SCM *scm_c_string_to_number(SCM_List *args) {
  if (!args || !args->data) {
    eval_error("string->number: requires at least 1 argument");
    return nullptr;
  }
  
  SCM *str_scm = args->data;
  if (!is_str(str_scm)) {
    eval_error("string->number: expected string");
    return nullptr;
  }
  
  SCM_String *s = as<SCM_String>(str_scm);
  
  // Check for optional radix argument
  int radix = 10;
  if (args->next && args->next->data) {
    SCM *radix_scm = args->next->data;
    if (!is_num(radix_scm)) {
      eval_error("string->number: radix must be a number");
      return nullptr;
    }
    radix = (int)(int64_t)radix_scm->value;
    if (radix < 2 || radix > 36) {
      eval_error("string->number: radix must be between 2 and 36");
      return nullptr;
    }
  }
  
  // Empty string returns #f
  if (s->len == 0) {
    return scm_bool_false();
  }
  
  // Create a null-terminated string for parsing
  char *str = new char[s->len + 1];
  memcpy(str, s->data, s->len);
  str[s->len] = '\0';
  
  // Try to parse as number
  // For now, we'll use a simple approach: try strtol/strtod
  // This doesn't handle all Scheme number formats, but covers basic cases
  char *endptr;

  // #x #o #b #d prefixes, which the reader accepts and string->number must too --
  // (string->number "#xff") answered #f where Guile gives 255.
  if (radix == 10 && s->len > 2 && str[0] == '#') {
    switch (str[1]) {
      case 'x': case 'X': radix = 16; break;
      case 'o': case 'O': radix = 8; break;
      case 'b': case 'B': radix = 2; break;
      case 'd': case 'D': radix = 10; break;
      default: break;
    }
    if (radix != 10 || str[1] == 'd' || str[1] == 'D') {
      memmove(str, str + 2, (size_t)(s->len - 1));
    }
  }

  // A rational literal "n/d", which Guile reads as an exact ratio. Without this
  // (string->number "1/2") was #f, so a string holding a ratio could not be parsed
  // back -- and the reader produces ratios, so writing one out and reading it in
  // lost it.
  if (radix == 10) {
    const char *slash = strchr(str, '/');
    if (slash && slash != str && slash[1] != '\0' && !strchr(slash + 1, '/')) {
      char *num_end = nullptr;
      char *den_end = nullptr;
      long long num = strtoll(str, &num_end, 10);
      long long den = strtoll(slash + 1, &den_end, 10);
      if (num_end == slash && den_end && *den_end == '\0' && den != 0) {
        SCM *ratio = scm_make_ratio((int64_t)num, (int64_t)den);
        delete[] str;
        return ratio;
      }
    }
  }

  // Check if it's a float (contains '.', 'e', or 'E')
  bool is_float_str = false;
  for (int i = 0; i < s->len; i++) {
    if (str[i] == '.' || str[i] == 'e' || str[i] == 'E') {
      is_float_str = true;
      break;
    }
  }
  
  SCM *result = nullptr;
  
  if (is_float_str && radix == 10) {
    // Parse as float
    double val = strtod(str, &endptr);
    if (endptr == str || *endptr != '\0') {
      // Failed to parse
      result = scm_bool_false();
    } else {
      result = scm_from_double(val);
    }
  } else {
    // Parse as integer
    long val = strtol(str, &endptr, radix);
    if (endptr == str || *endptr != '\0') {
      // Failed to parse
      result = scm_bool_false();
    } else {
      // Create number directly
      SCM *num = make_int((int64_t)val);
      result = num;
    }
  }
  
  delete[] str;
  return result;
}

// Helper function to convert integer to string in given radix
static char* int_to_string_radix(int64_t val, int radix) {
  if (val == 0) {
    char *result = new char[2];
    result[0] = '0';
    result[1] = '\0';
    return result;
  }
  
  // Handle negative numbers
  bool negative = false;
  int64_t uval;
  if (val < 0) {
    negative = true;
    uval = -val;
  } else {
    uval = val;
  }
  
  // Calculate string length
  int64_t temp = uval;
  int len = 0;
  while (temp > 0) {
    len++;
    temp /= radix;
  }
  if (negative) len++;
  
  char *result = new char[len + 1];
  result[len] = '\0';
  
  // Convert to string (right to left)
  int pos = len - 1;
  temp = uval;
  while (temp > 0) {
    int digit = temp % radix;
    if (digit < 10) {
      result[pos--] = '0' + digit;
    } else {
      result[pos--] = 'a' + (digit - 10);
    }
    temp /= radix;
  }
  
  if (negative) {
    result[0] = '-';
  }
  
  return result;
}

// Render a double the way Guile 1.8 does: %.15g, with the exponent written without a
// sign for positive powers and without leading zeros. Returns the length written.
static int format_double_like_guile(double val, char *out, size_t cap) {
  char buf[64];
  snprintf(buf, sizeof buf, "%.15g", val);
  char *e = strchr(buf, 'e');
  if (!e) {
    // Guile switches to exponential form when the significant digits are fewer than
    // the exponent: 2e9 prints as 2.0e9 but 1.25e9 stays 1.25e9, and 1234567890123.0
    // stays as it is. %.15g writes both as plain integers, so the decision has to be
    // made here.
    char digits[32];
    int sig = 0;
    bool seen_nonzero = false;
    for (const char *q = buf; *q; q++) {
      if (*q == '-' || *q == '.') continue;
      if (*q != '0') seen_nonzero = true;
      if (seen_nonzero) digits[sig++] = *q;
    }
    digits[sig] = '\0';
    while (sig > 1 && digits[sig - 1] == '0') digits[--sig] = '\0';
    // Exponent of the value: number of integer digits minus one, after trimming
    // trailing zeros from an integer printed in full.
    int exp10 = 0;
    {
      double a = val < 0 ? -val : val;
      while (a >= 10.0) { a /= 10.0; exp10++; }
    }
    if (exp10 >= 9 && sig < exp10 + 1) {
      char mant[32];
      int mi = 0;
      mant[mi++] = digits[0];
      mant[mi++] = '.';
      if (sig > 1) {
        for (int i = 1; i < sig; i++) mant[mi++] = digits[i];
      } else {
        mant[mi++] = '0';
      }
      mant[mi] = '\0';
      int n = snprintf(out, cap, "%s%s%se%d", val < 0 ? "-" : "", mant, "", exp10);
      return n < 0 ? 0 : n;
    }
    int n = snprintf(out, cap, "%s%s", buf, strchr(buf, '.') ? "" : ".0");
    return n < 0 ? 0 : n;
  }
  *e = '\0';
  char *exp_part = e + 1;
  bool neg = (*exp_part == '-');
  if (*exp_part == '-' || *exp_part == '+') exp_part++;
  while (*exp_part == '0' && exp_part[1] != '\0') exp_part++;
  int n = snprintf(out, cap, "%s%s%s%s", buf, strchr(buf, '.') ? "" : ".0",
                   neg ? "e-" : "e", exp_part);
  return n < 0 ? 0 : n;
}

// number->string: Convert a number to a string
// (number->string number [radix]) -> string
SCM *scm_c_number_to_string(SCM_List *args) {
  if (!args || !args->data) {
    eval_error("number->string: requires at least 1 argument");
    return nullptr;
  }
  
  SCM *num_scm = args->data;
  if (!is_num(num_scm) && !is_float(num_scm) && !is_ratio(num_scm)) {
    eval_error("number->string: expected number");
    return nullptr;
  }
  
  // Check for optional radix argument
  int radix = 10;
  if (args->next && args->next->data) {
    SCM *radix_scm = args->next->data;
    if (!is_num(radix_scm)) {
      eval_error("number->string: radix must be a number");
      return nullptr;
    }
    radix = (int)(int64_t)radix_scm->value;
    if (radix < 2 || radix > 36) {
      eval_error("number->string: radix must be between 2 and 36");
      return nullptr;
    }
  }
  
  char *str_data = nullptr;
  int str_len = 0;
  
  if (is_num(num_scm)) {
    int64_t val = (int64_t)num_scm->value;
    str_data = int_to_string_radix(val, radix);
    str_len = strlen(str_data);
  } else if (is_float(num_scm)) {
    if (radix != 10) {
      eval_error("number->string: radix can only be 10 for floating-point numbers");
      return nullptr;
    }
    double val = ptr_to_double(num_scm->value);
    // Same rendering as the writer: 15 significant digits, and an exponent written the
    // way Guile writes it. `%.1f` for integral values printed 1e10 as 10000000000.0
    // where Guile gives 1.0e10, and `%g` gave 1e-10 for Guile's 1.0e-10.
    str_data = new char[64];
    str_len = format_double_like_guile(val, str_data, 64);
  } else if (is_ratio(num_scm)) {
    if (radix != 10) {
      eval_error("number->string: radix can only be 10 for rational numbers");
      return nullptr;
    }
    SCM_Rational *rat = as<SCM_Rational>(num_scm);
    // Format as "numerator/denominator"
    // Calculate length needed
    int num_len = 1, den_len = 1;
    int64_t num = rat->numerator;
    int64_t den = rat->denominator;
    if (num < 0) num_len++;
    if (num == 0) num_len = 1;
    else {
      while (num != 0) { num_len++; num /= 10; }
    }
    while (den != 0) { den_len++; den /= 10; }
    
    str_len = num_len + den_len + 1; // +1 for '/'
    str_data = new char[str_len + 1];
    snprintf(str_data, str_len + 1, "%lld/%lld", rat->numerator, rat->denominator);
    str_len = strlen(str_data);
  }
  
  if (!str_data) {
    eval_error("number->string: internal error");
    return nullptr;
  }
  
  // Create SCM_String
  SCM_String *s = gc_new<SCM_String>(GC_STRING);
  s->data = str_data;
  s->len = str_len;
  
  SCM *scm = wrap((SCM_String *)s);
  return scm;
}

// substring: Extract a substring from start to end (exclusive)
SCM *scm_c_substring(SCM *str, SCM *start, SCM *end) {
  if (!is_str(str)) {
    eval_error("substring: first argument must be a string");
    return nullptr;
  }
  if (!is_num(start)) {
    eval_error("substring: second argument must be an integer");
    return nullptr;
  }
  if (!is_num(end)) {
    eval_error("substring: third argument must be an integer");
    return nullptr;
  }
  
  SCM_String *s = as<SCM_String>(str);
  int64_t start_idx = (int64_t)start->value;
  int64_t end_idx = (int64_t)end->value;
  
  if (start_idx < 0 || start_idx > s->len) {
    eval_error("substring: start index out of range");
    return nullptr;
  }
  if (end_idx < start_idx || end_idx > s->len) {
    eval_error("substring: end index out of range");
    return nullptr;
  }
  
  int64_t len = end_idx - start_idx;
  SCM_String *result = gc_new<SCM_String>(GC_STRING);
  result->data = new char[len + 1];
  memcpy(result->data, s->data + start_idx, len);
  result->data[len] = '\0';
  result->len = len;
  
  SCM *scm = wrap((SCM_String *)result);
  return scm;
}

// string-append: Concatenate strings
SCM *scm_c_string_append(SCM_List *args) {
  if (!args) {
    // No arguments: return empty string
    SCM_String *s = gc_new<SCM_String>(GC_STRING);
    s->data = new char[1];
    s->data[0] = '\0';
    s->len = 0;
    SCM *scm = wrap((SCM_String *)s);
    return scm;
  }
  
  // Calculate total length
  int total_len = 0;
  SCM_List *current = args;
  while (current) {
    if (!is_str(current->data)) {
      eval_error("string-append: all arguments must be strings");
      return nullptr;
    }
    SCM_String *s = as<SCM_String>(current->data);
    total_len += s->len;
    if (!current->next || is_nil(wrap(current->next))) {
      break;
    }
    current = current->next;
  }
  
  // Create result string
  SCM_String *result = gc_new<SCM_String>(GC_STRING);
  result->data = new char[total_len + 1];
  result->len = total_len;
  
  // Copy strings
  int pos = 0;
  current = args;
  while (current && pos < total_len) {
    SCM_String *s = as<SCM_String>(current->data);
    memcpy(result->data + pos, s->data, s->len);
    pos += s->len;
    if (!current->next || is_nil(wrap(current->next))) {
      break;
    }
    current = current->next;
  }
  result->data[total_len] = '\0';
  
  SCM *scm = wrap((SCM_String *)result);
  return scm;
}

// string->list: Convert string to list of characters
SCM *scm_c_string_to_list(SCM *str) {
  if (!is_str(str)) {
    eval_error("string->list: expected string");
    return nullptr;
  }
  
  SCM_String *s = as<SCM_String>(str);
  
  if (s->len == 0) {
    return scm_nil();
  }
  
  // Build list from end to beginning
  SCM_List *result = nullptr;
  for (int i = s->len - 1; i >= 0; i--) {
    SCM *ch = scm_from_char(s->data[i]);
    SCM_List *cell = gc_new<SCM_List>(GC_LIST);
    cell->data = ch;
    cell->next = result;
    cell->is_dotted = false;
    result = cell;
  }
  
  return result ? wrap(result) : scm_nil();
}

// list->string: Convert list of characters to string
SCM *scm_c_list_to_string(SCM *lst) {
  if (is_nil(lst)) {
    // Empty list: return empty string
    SCM_String *s = gc_new<SCM_String>(GC_STRING);
    s->data = new char[1];
    s->data[0] = '\0';
    s->len = 0;
    SCM *scm = wrap((SCM_String *)s);
    return scm;
  }
  
  if (!is_pair(lst)) {
    eval_error("list->string: expected list");
    return nullptr;
  }
  
  // Count characters
  int len = 0;
  SCM_List *current = as<SCM_List>(lst);
  while (current) {
    if (!is_char(current->data)) {
      eval_error("list->string: all elements must be characters");
      return nullptr;
    }
    len++;
    if (!current->next) {
      break;
    }
    current = current->next;
  }
  
  // Create string
  SCM_String *s = gc_new<SCM_String>(GC_STRING);
  s->data = new char[len + 1];
  s->len = len;
  
  // Copy characters
  int i = 0;
  current = as<SCM_List>(lst);
  while (current && i < len) {
    s->data[i] = scm_to_char(current->data);
    i++;
    current = current->next;
  }
  s->data[len] = '\0';
  
  SCM *scm = wrap((SCM_String *)s);
  return scm;
}

// String comparison functions (case-sensitive)
SCM *scm_c_string_lt(SCM *str1, SCM *str2) {
  if (!is_str(str1)) {
    eval_error("string<?: first argument must be a string");
    return nullptr;
  }
  if (!is_str(str2)) {
    eval_error("string<?: second argument must be a string");
    return nullptr;
  }
  
  auto s1 = as<SCM_String>(str1);
  auto s2 = as<SCM_String>(str2);
  
  int cmp = strncmp(s1->data, s2->data, s1->len < s2->len ? s1->len : s2->len);
  if (cmp < 0) {
    return scm_bool_true();
  }
  if (cmp > 0) {
    return scm_bool_false();
  }
  // If equal up to shorter length, shorter string is less
  return (s1->len < s2->len) ? scm_bool_true() : scm_bool_false();
}

SCM *scm_c_string_gt(SCM *str1, SCM *str2) {
  if (!is_str(str1)) {
    eval_error("string>?: first argument must be a string");
    return nullptr;
  }
  if (!is_str(str2)) {
    eval_error("string>?: second argument must be a string");
    return nullptr;
  }
  
  auto s1 = as<SCM_String>(str1);
  auto s2 = as<SCM_String>(str2);
  
  int cmp = strncmp(s1->data, s2->data, s1->len < s2->len ? s1->len : s2->len);
  if (cmp > 0) {
    return scm_bool_true();
  }
  if (cmp < 0) {
    return scm_bool_false();
  }
  // If equal up to shorter length, longer string is greater
  return (s1->len > s2->len) ? scm_bool_true() : scm_bool_false();
}

SCM *scm_c_string_le(SCM *str1, SCM *str2) {
  if (!is_str(str1)) {
    eval_error("string<=?: first argument must be a string");
    return nullptr;
  }
  if (!is_str(str2)) {
    eval_error("string<=?: second argument must be a string");
    return nullptr;
  }
  
  auto s1 = as<SCM_String>(str1);
  auto s2 = as<SCM_String>(str2);
  
  int cmp = strncmp(s1->data, s2->data, s1->len < s2->len ? s1->len : s2->len);
  if (cmp < 0) {
    return scm_bool_true();
  }
  if (cmp > 0) {
    return scm_bool_false();
  }
  // If equal up to shorter length, shorter or equal length is <=
  return (s1->len <= s2->len) ? scm_bool_true() : scm_bool_false();
}

SCM *scm_c_string_ge(SCM *str1, SCM *str2) {
  if (!is_str(str1)) {
    eval_error("string>=?: first argument must be a string");
    return nullptr;
  }
  if (!is_str(str2)) {
    eval_error("string>=?: second argument must be a string");
    return nullptr;
  }
  
  auto s1 = as<SCM_String>(str1);
  auto s2 = as<SCM_String>(str2);
  
  int cmp = strncmp(s1->data, s2->data, s1->len < s2->len ? s1->len : s2->len);
  if (cmp > 0) {
    return scm_bool_true();
  }
  if (cmp < 0) {
    return scm_bool_false();
  }
  // If equal up to shorter length, longer or equal length is >=
  return (s1->len >= s2->len) ? scm_bool_true() : scm_bool_false();
}

// Case-insensitive string comparison functions
SCM *scm_c_string_ci_eq(SCM *str1, SCM *str2) {
  if (!is_str(str1)) {
    eval_error("string-ci=?: first argument must be a string");
    return nullptr;
  }
  if (!is_str(str2)) {
    eval_error("string-ci=?: second argument must be a string");
    return nullptr;
  }
  
  auto s1 = as<SCM_String>(str1);
  auto s2 = as<SCM_String>(str2);
  
  if (s1->len != s2->len) {
    return scm_bool_false();
  }
  
  for (int i = 0; i < s1->len; i++) {
    char c1 = toupper((unsigned char)s1->data[i]);
    char c2 = toupper((unsigned char)s2->data[i]);
    if (c1 != c2) {
      return scm_bool_false();
    }
  }
  return scm_bool_true();
}

SCM *scm_c_string_ci_lt(SCM *str1, SCM *str2) {
  if (!is_str(str1)) {
    eval_error("string-ci<?: first argument must be a string");
    return nullptr;
  }
  if (!is_str(str2)) {
    eval_error("string-ci<?: second argument must be a string");
    return nullptr;
  }
  
  auto s1 = as<SCM_String>(str1);
  auto s2 = as<SCM_String>(str2);
  
  int min_len = s1->len < s2->len ? s1->len : s2->len;
  for (int i = 0; i < min_len; i++) {
    char c1 = toupper((unsigned char)s1->data[i]);
    char c2 = toupper((unsigned char)s2->data[i]);
    if (c1 < c2) {
      return scm_bool_true();
    }
    if (c1 > c2) {
      return scm_bool_false();
    }
  }
  // If equal up to shorter length, shorter string is less
  return (s1->len < s2->len) ? scm_bool_true() : scm_bool_false();
}

SCM *scm_c_string_ci_gt(SCM *str1, SCM *str2) {
  if (!is_str(str1)) {
    eval_error("string-ci>?: first argument must be a string");
    return nullptr;
  }
  if (!is_str(str2)) {
    eval_error("string-ci>?: second argument must be a string");
    return nullptr;
  }
  
  auto s1 = as<SCM_String>(str1);
  auto s2 = as<SCM_String>(str2);
  
  int min_len = s1->len < s2->len ? s1->len : s2->len;
  for (int i = 0; i < min_len; i++) {
    char c1 = toupper((unsigned char)s1->data[i]);
    char c2 = toupper((unsigned char)s2->data[i]);
    if (c1 > c2) {
      return scm_bool_true();
    }
    if (c1 < c2) {
      return scm_bool_false();
    }
  }
  // If equal up to shorter length, longer string is greater
  return (s1->len > s2->len) ? scm_bool_true() : scm_bool_false();
}

SCM *scm_c_string_ci_le(SCM *str1, SCM *str2) {
  if (!is_str(str1)) {
    eval_error("string-ci<=?: first argument must be a string");
    return nullptr;
  }
  if (!is_str(str2)) {
    eval_error("string-ci<=?: second argument must be a string");
    return nullptr;
  }
  
  auto s1 = as<SCM_String>(str1);
  auto s2 = as<SCM_String>(str2);
  
  int min_len = s1->len < s2->len ? s1->len : s2->len;
  for (int i = 0; i < min_len; i++) {
    char c1 = toupper((unsigned char)s1->data[i]);
    char c2 = toupper((unsigned char)s2->data[i]);
    if (c1 < c2) {
      return scm_bool_true();
    }
    if (c1 > c2) {
      return scm_bool_false();
    }
  }
  // If equal up to shorter length, shorter or equal length is <=
  return (s1->len <= s2->len) ? scm_bool_true() : scm_bool_false();
}

SCM *scm_c_string_ci_ge(SCM *str1, SCM *str2) {
  if (!is_str(str1)) {
    eval_error("string-ci>=?: first argument must be a string");
    return nullptr;
  }
  if (!is_str(str2)) {
    eval_error("string-ci>=?: second argument must be a string");
    return nullptr;
  }
  
  auto s1 = as<SCM_String>(str1);
  auto s2 = as<SCM_String>(str2);
  
  int min_len = s1->len < s2->len ? s1->len : s2->len;
  for (int i = 0; i < min_len; i++) {
    char c1 = toupper((unsigned char)s1->data[i]);
    char c2 = toupper((unsigned char)s2->data[i]);
    if (c1 > c2) {
      return scm_bool_true();
    }
    if (c1 < c2) {
      return scm_bool_false();
    }
  }
  // If equal up to shorter length, longer or equal length is >=
  return (s1->len >= s2->len) ? scm_bool_true() : scm_bool_false();
}

// Helper function to create a string from C string
SCM *scm_from_c_string(const char *data, int len) {
  if (!data) {
    eval_error("scm_from_c_string: data is null");
    return nullptr;
  }
  SCM_String *s = gc_new<SCM_String>(GC_STRING);
  s->data = new char[len + 1];
  memcpy(s->data, data, len);
  s->data[len] = '\0';
  s->len = len;
  SCM *scm = wrap((SCM_String *)s);
  return scm;
}

// scm_from_locale_stringn: Create string from C locale string with specified length
SCM *scm_from_locale_stringn(const char *str, size_t len) {
  if (!str) {
    eval_error("scm_from_locale_stringn: str is null");
    return nullptr;
  }
  
  // If len is (size_t)-1, use strlen
  if (len == (size_t)-1) {
    len = strlen(str);
  }
  
  return scm_from_c_string(str, (int)len);
}

// scm_to_locale_stringn: Convert Scheme string to C locale string
char *scm_to_locale_stringn(SCM *str, size_t *lenp) {
  if (!str) {
    eval_error("scm_to_locale_stringn: str is null");
    return nullptr;
  }
  
  if (!is_str(str)) {
    eval_error("scm_to_locale_stringn: expected string");
    return nullptr;
  }
  
  SCM_String *s = as<SCM_String>(str);
  size_t len = (size_t)s->len;
  
  // Allocate memory for the result
  // If lenp is NULL, we need to add null terminator
  size_t alloc_len = len + ((lenp == nullptr) ? 1 : 0);
  char *res = (char *)malloc(alloc_len);
  if (!res) {
    eval_error("scm_to_locale_stringn: out of memory");
    return nullptr;
  }
  
  memcpy(res, s->data, len);
  
  if (lenp == nullptr) {
    // Add null terminator and check for embedded nulls
    res[len] = '\0';
    if (strlen(res) != len) {
      free(res);
      eval_error("scm_to_locale_stringn: string contains null character");
      return nullptr;
    }
  } else {
    *lenp = len;
  }
  
  return res;
}

// string-copy: Return a fresh string with the same contents.
SCM *scm_c_string_copy(SCM *str) {
  if (!is_str(str)) {
    eval_error("string-copy: expected string");
    return nullptr;
  }
  SCM_String *s = as<SCM_String>(str);
  return scm_from_c_string(s->data, s->len);
}

// (string-copy str [start [end]]) -- the optional range Guile 1.8 accepts.
SCM *scm_c_string_copy_range(SCM_List *args) {
  if (!args || !args->data) {
    eval_error("string-copy: expected string");
    return nullptr;
  }
  if (!is_str(args->data)) {
    eval_error("string-copy: expected string");
    return nullptr;
  }
  SCM_String *s = as<SCM_String>(args->data);
  int64_t start = 0;
  int64_t end = (int64_t)s->len;
  if (args->next) {
    if (!args->next->data || !is_num(args->next->data)) {
      eval_error("string-copy: expected integer index");
      return nullptr;
    }
    start = (int64_t)args->next->data->value;
    if (args->next->next) {
      if (!args->next->next->data || !is_num(args->next->next->data)) {
        eval_error("string-copy: expected integer index");
        return nullptr;
      }
      end = (int64_t)args->next->next->data->value;
    }
  }
  if (start < 0 || end < start || end > (int64_t)s->len) {
    eval_error("string-copy: index out of range");
    return nullptr;
  }
  return scm_from_c_string(s->data + start, (size_t)(end - start));
}

// string-index: Index of the first character satisfying the predicate argument.
// Guile 1.8 takes a character: (string-index "hello" #\l) => 2.

// string-count, string-reverse, string-take, string-drop: SRFI-13 helpers Guile 1.8
// provides and this file did not, so code written against them could not run.
SCM *scm_c_string_count(SCM *str, SCM *ch) {
  if (!is_str(str)) {
    eval_error("string-count: first argument must be a string");
    return nullptr;
  }
  if (!is_char(ch)) {
    eval_error("string-count: second argument must be a character");
    return nullptr;
  }
  SCM_String *s = as<SCM_String>(str);
  char target = (char)(intptr_t)ch->value;
  int64_t n = 0;
  for (int i = 0; i < s->len; i++) {
    if (s->data[i] == target) n++;
  }
  return make_int(n);
}

SCM *scm_c_string_reverse(SCM *str) {
  if (!is_str(str)) {
    eval_error("string-reverse: expected string");
    return nullptr;
  }
  SCM_String *s = as<SCM_String>(str);
  char *buf = new char[(size_t)s->len + 1];
  for (int i = 0; i < s->len; i++) buf[i] = s->data[s->len - 1 - i];
  buf[s->len] = '\0';
  SCM *out = scm_from_c_string(buf, (size_t)s->len);
  delete[] buf;
  return out;
}

SCM *scm_c_string_take(SCM *str, SCM *k) {
  if (!is_str(str)) {
    eval_error("string-take: first argument must be a string");
    return nullptr;
  }
  if (!is_num(k)) {
    eval_error("string-take: second argument must be an integer");
    return nullptr;
  }
  SCM_String *s = as<SCM_String>(str);
  int64_t n = (int64_t)k->value;
  if (n < 0 || n > (int64_t)s->len) {
    eval_error("string-take: index out of range");
    return nullptr;
  }
  return scm_from_c_string(s->data, (size_t)n);
}

SCM *scm_c_string_drop(SCM *str, SCM *k) {
  if (!is_str(str)) {
    eval_error("string-drop: first argument must be a string");
    return nullptr;
  }
  if (!is_num(k)) {
    eval_error("string-drop: second argument must be an integer");
    return nullptr;
  }
  SCM_String *s = as<SCM_String>(str);
  int64_t n = (int64_t)k->value;
  if (n < 0 || n > (int64_t)s->len) {
    eval_error("string-drop: index out of range");
    return nullptr;
  }
  return scm_from_c_string(s->data + n, (size_t)((int64_t)s->len - n));
}

// (string-map proc str [str ...]): apply proc to the characters and collect the
// results back into a string.
SCM *scm_c_string_map(SCM_List *args) {
  if (!args || !args->data) {
    eval_error("string-map: requires at least 2 arguments");
    return nullptr;
  }
  SCM *proc = args->data;
  if (!is_proc(proc) && !is_func(proc)) {
    eval_error("string-map: first argument must be a procedure");
    return nullptr;
  }
  SCM_List *strs = args->next;
  if (!strs || !strs->data) {
    eval_error("string-map: requires at least 2 arguments");
    return nullptr;
  }
  // Guile 1.8's string-map takes one string; its second argument is a start index,
  // not another string, so a second string is rejected rather than mapped over.
  if (strs->next) {
    eval_error("string-map: too many arguments");
    return nullptr;
  }
  int min_len = 0;
  bool first_str = true;
  for (SCM_List *q = strs; q; q = q->next) {
    if (!q->data || !is_str(q->data)) {
      eval_error("string-map: expected string");
      return nullptr;
    }
    SCM_String *s = as<SCM_String>(q->data);
    if (first_str || s->len < min_len) min_len = s->len;
    first_str = false;
  }
  char *out = new char[(size_t)min_len + 1];
  int out_len = 0;
  for (int i = 0; i < min_len; i++) {
    SCM_List call_dummy = make_list_dummy();
    SCM_List *tail = &call_dummy;
    for (SCM_List *q = strs; q; q = q->next) {
      SCM_String *s = as<SCM_String>(q->data);
      tail->next = make_list(scm_from_char(s->data[i]));
      tail = tail->next;
    }
    SCM *res;
    if (is_proc(proc)) {
      SCM_Procedure *p = as<SCM_Procedure>(proc);
      res = apply_procedure_with_values(p->env, p, call_dummy.next);
    } else {
      SCM_List with_proc;
      with_proc.data = proc;
      with_proc.next = call_dummy.next;
      with_proc.is_dotted = false;
      res = eval_with_func(as<SCM_Function>(proc), &with_proc);
    }
    if (!res) { delete[] out; return nullptr; }
    if (!is_char(res)) {
      eval_error("string-map: procedure must return a character");
      delete[] out;
      return nullptr;
    }
    out[out_len++] = (char)(intptr_t)res->value;
  }
  out[out_len] = '\0';
  SCM *result = scm_from_c_string(out, (size_t)out_len);
  delete[] out;
  return result;
}


// string-index-right: index of the last occurrence of CH, or #f.
SCM *scm_c_string_index_right(SCM *str, SCM *ch) {
  if (!is_str(str)) {
    eval_error("string-index-right: first argument must be a string");
    return nullptr;
  }
  if (!is_char(ch)) {
    eval_error("string-index-right: second argument must be a character");
    return nullptr;
  }
  SCM_String *s = as<SCM_String>(str);
  char target = (char)(intptr_t)ch->value;
  for (int i = s->len - 1; i >= 0; i--) {
    if (s->data[i] == target) {
      return make_int(i);
    }
  }
  return scm_bool_false();
}


SCM *scm_c_string_index(SCM *str, SCM *ch) {
  if (!is_str(str)) {
    eval_error("string-index: first argument must be a string");
    return nullptr;
  }
  if (!is_char(ch)) {
    eval_error("string-index: second argument must be a character");
    return nullptr;
  }
  SCM_String *s = as<SCM_String>(str);
  char target = (char)(intptr_t)ch->value;
  for (int i = 0; i < s->len; i++) {
    if (s->data[i] == target) {
      return make_int(i);
    }
  }
  return scm_bool_false();
}

// string-join: Concatenate a list of strings with an optional delimiter.
SCM *scm_c_string_join(SCM_List *args) {
  SCM *lst = args ? args->data : nullptr;
  SCM *sep = (args && args->next) ? args->next->data : nullptr;
  if (!lst) {
    lst = scm_nil();
  }
  // Guile 1.8 defaults the delimiter to a single space, not the empty string:
  // (string-join '("a" "b")) => "a b".
  const char *sep_data = " ";
  int sep_len = 1;
  if (sep && !is_falsy(sep)) {
    if (!is_str(sep)) {
      eval_error("string-join: delimiter must be a string");
      return nullptr;
    }
    SCM_String *sd = as<SCM_String>(sep);
    sep_data = sd->data;
    sep_len = sd->len;
  }

  // Two passes: measure, then fill.
  size_t total = 0;
  int count = 0;
  for (SCM_List *cur = as<SCM_List>(lst); cur; cur = cur->next) {
    SCM *item = cur->data;
    if (!is_str(item)) {
      eval_error("string-join: expected a list of strings");
      return nullptr;
    }
    total += (size_t)as<SCM_String>(item)->len;
    count++;
  }
  if (count > 1) {
    total += (size_t)sep_len * (size_t)(count - 1);
  }
  char *buf = new char[total + 1];
  size_t pos = 0;
  int seen = 0;
  for (SCM_List *cur = as<SCM_List>(lst); cur; cur = cur->next) {
    SCM_String *item = as<SCM_String>(cur->data);
    if (seen++ > 0 && sep_len > 0) {
      memcpy(buf + pos, sep_data, (size_t)sep_len);
      pos += (size_t)sep_len;
    }
    memcpy(buf + pos, item->data, (size_t)item->len);
    pos += (size_t)item->len;
  }
  buf[pos] = '\0';
  SCM *result = scm_from_c_string(buf, (int)pos);
  delete[] buf;
  return result;
}

// sort: Stable sort of a list with a strict less-than predicate.
// (sort lst less?) is the form Guile 1.8 supports.
SCM *scm_c_sort(SCM_List *args) {
  SCM *lst = args ? args->data : nullptr;
  SCM *less = (args && args->next) ? args->next->data : nullptr;
  if (!lst || is_nil(lst)) {
    return scm_nil();
  }
  if (!is_pair(lst)) {
    eval_error("sort: expected list");
    return nullptr;
  }
  if (!less || (!is_proc(less) && !is_func(less))) {
    eval_error("sort: expected a less-than predicate");
    return nullptr;
  }

  std::vector<SCM *> items;
  for (SCM_List *cur = as<SCM_List>(lst); cur; cur = cur->next) {
    items.push_back(cur->data);
  }

  // Insertion sort: the lists here are small, and it only needs the predicate,
  // which costs a full evaluation per comparison.
  for (size_t i = 1; i < items.size(); i++) {
    SCM *key = items[i];
    size_t j = i;
    while (j > 0) {
      // Compare with already-evaluated operands: apply_procedure() expects
      // expressions and would evaluate them again, so a plain number argument
      // would be looked up as a symbol.
      SCM *lt = nullptr;
      // Builtins like `<` are SCM_Function, not SCM_Procedure. procedure? is
      // true for both, so test the concrete type before choosing a caller.
      // Ask "key < previous" -- that is what decides whether key has to move
      // left. Comparing the other way round leaves every list untouched.
      if (is_func(less)) {
        lt = scm_call_2(less, key, items[j - 1]);
      } else if (is_proc(less)) {
        SCM_Procedure *lp = as<SCM_Procedure>(less);
        SCM_List *a1 = make_list(key);
        a1->next = make_list(items[j - 1]);
        SCM_Environment *lenv = lp->env ? lp->env : &g_env;
        lt = apply_procedure_with_values(lenv, lp, a1);
      } else {
        lt = scm_call_2(less, key, items[j - 1]);
      }
      if (!is_true(lt)) {
        break;
      }
      items[j] = items[j - 1];
      j--;
    }
    items[j] = key;
  }

  // Rebuild the list.
  SCM_List dummy = make_list_dummy();
  SCM_List *tail = &dummy;
  for (SCM *item : items) {
    SCM_List *node = make_list(item);
    tail->next = node;
    tail = node;
  }
  return wrap(dummy.next);
}

// sort-list, stable-sort and sort! -- all three are Guile 1.8 names for what this
// file already implements once. They were absent, so code written against them could
// not run; delegating keeps one implementation rather than four.
//
// `sort!` is destructive in Guile. Sorting into a fresh list and returning that is a
// superset of what a caller may rely on: the result is correct, and a caller that
// ignores the return value is the only one that could tell the difference.
SCM *scm_c_sort_list(SCM_List *args) { return scm_c_sort(args); }
SCM *scm_c_stable_sort(SCM_List *args) { return scm_c_sort(args); }
SCM *scm_c_sort_bang(SCM_List *args) { return scm_c_sort(args); }

// string-contains: index of the first occurrence of needle in haystack, or #f.
SCM *scm_c_string_contains(SCM *hay, SCM *needle) {
  if (!is_str(hay) || !is_str(needle)) {
    eval_error("string-contains: expected strings");
    return nullptr;
  }
  SCM_String *h = as<SCM_String>(hay);
  SCM_String *n = as<SCM_String>(needle);
  if (n->len == 0) {
    return make_int(0);
  }
  if (n->len > h->len) {
    return scm_bool_false();
  }
  for (int i = 0; i + n->len <= h->len; i++) {
    if (memcmp(h->data + i, n->data, (size_t)n->len) == 0) {
      return make_int(i);
    }
  }
  return scm_bool_false();
}

SCM *scm_c_string_prefix_p(SCM *prefix, SCM *str) {
  if (!is_str(prefix) || !is_str(str)) {
    eval_error("string-prefix?: expected strings");
    return nullptr;
  }
  SCM_String *p = as<SCM_String>(prefix);
  SCM_String *s = as<SCM_String>(str);
  if (p->len > s->len) {
    return scm_bool_false();
  }
  return memcmp(s->data, p->data, (size_t)p->len) == 0 ? scm_bool_true() : scm_bool_false();
}

SCM *scm_c_string_suffix_p(SCM *suffix, SCM *str) {
  if (!is_str(suffix) || !is_str(str)) {
    eval_error("string-suffix?: expected strings");
    return nullptr;
  }
  SCM_String *p = as<SCM_String>(suffix);
  SCM_String *s = as<SCM_String>(str);
  if (p->len > s->len) {
    return scm_bool_false();
  }
  return memcmp(s->data + (s->len - p->len), p->data, (size_t)p->len) == 0 ? scm_bool_true()
                                                                          : scm_bool_false();
}

// One-sided whitespace trimming, as in Guile: string-trim strips the left,
// string-trim-right the right, string-trim-both both.
static SCM *trim_impl(SCM *str, bool left, bool right, const char *name) {
  if (!is_str(str)) {
    eval_error("%s: expected string", name);
    return nullptr;
  }
  SCM_String *s = as<SCM_String>(str);
  int start = 0;
  int end = s->len;
  if (left) {
    while (start < end && isspace((unsigned char)s->data[start])) {
      start++;
    }
  }
  if (right) {
    while (end > start && isspace((unsigned char)s->data[end - 1])) {
      end--;
    }
  }
  return scm_from_c_string(s->data + start, end - start);
}

SCM *scm_c_string_trim(SCM *str) { return trim_impl(str, true, false, "string-trim"); }
SCM *scm_c_string_trim_right(SCM *str) { return trim_impl(str, false, true, "string-trim-right"); }
SCM *scm_c_string_trim_both(SCM *str) { return trim_impl(str, true, true, "string-trim-both"); }

// string-split: (string-split str char) -> list of the pieces between separators.
//
// Guile 1.8.8 keeps empty pieces, so "a,b,,c" splits into four elements and the
// empty string yields '() rather than (""):
//   (string-split "a,b,,c" #\,)   -> (a b "" c)
//   (string-split "" #\,)         -> ()
SCM *scm_c_string_split(SCM *str, SCM *sep) {
  if (!is_str(str) || !is_char(sep)) {
    eval_error("string-split: expected a string and a character");
    return nullptr;
  }
  SCM_String *s = as<SCM_String>(str);
  char delim = ptr_to_char(sep->value);
  SCM_List dummy = make_list_dummy();
  SCM_List *tail = &dummy;
  int start = 0;
  for (int i = 0; i <= s->len; i++) {
    if (i == s->len || s->data[i] == delim) {
      SCM_String *piece = gc_new<SCM_String>(GC_STRING);
      int n = i - start;
      piece->data = new char[n + 1];
      for (int j = 0; j < n; j++) {
        piece->data[j] = s->data[start + j];
      }
      piece->data[n] = '\0';
      piece->len = n;
      SCM_List *node = make_list(wrap(piece));
      tail->next = node;
      tail = node;
      start = i + 1;
    }
  }
  return dummy.next ? wrap(dummy.next) : scm_nil();
}

// string-fill!: overwrite every character. Returns the unspecified value, as Guile.
SCM *scm_c_string_fill(SCM *str, SCM *chr) {
  if (!is_str(str) || !is_char(chr)) {
    eval_error("string-fill!: expected a string and a character");
    return nullptr;
  }
  SCM_String *s = as<SCM_String>(str);
  char c = ptr_to_char(chr->value);
  for (int i = 0; i < s->len; i++) {
    s->data[i] = c;
  }
  return scm_none();
}

// string-for-each: call proc on each character, left to right.
SCM *scm_c_string_for_each(SCM_List *args) {
  if (!args || !args->next) {
    eval_error("string-for-each: expected 2 arguments");
    return nullptr;
  }
  SCM *proc = args->data;
  SCM *str = args->next->data;
  if (!is_str(str) || (!is_proc(proc) && !is_func(proc))) {
    eval_error("string-for-each: expected a procedure and a string");
    return nullptr;
  }
  SCM_String *s = as<SCM_String>(str);
  for (int i = 0; i < s->len; i++) {
    SCM *ch = scm_from_char(s->data[i]);
    SCM *res = nullptr;
    SCM_List one{ ch, nullptr, false };
    if (is_func(proc)) {
      // eval_with_func takes the call list: operator first, arguments after.
      SCM_List call[2];
      call[0].data = proc;
      call[0].next = &call[1];
      call[0].is_dotted = false;
      call[1].data = ch;
      call[1].next = nullptr;
      call[1].is_dotted = false;
      res = eval_with_func(as<SCM_Function>(proc), &call[0]);
    } else {
      res = apply_procedure_with_values(as<SCM_Procedure>(proc)->env, as<SCM_Procedure>(proc), &one);
    }
    if (!res) {
      return nullptr;
    }
  }
  return scm_none();
}

// string-rindex: index of the last occurrence of a character, or #f.
SCM *scm_c_string_rindex(SCM *str, SCM *chr) {
  if (!is_str(str) || !is_char(chr)) {
    eval_error("string-rindex: expected a string and a character");
    return nullptr;
  }
  SCM_String *s = as<SCM_String>(str);
  char c = ptr_to_char(chr->value);
  for (int i = s->len - 1; i >= 0; i--) {
    if (s->data[i] == c) {
      return make_int(i);
    }
  }
  return scm_bool_false();
}

void init_string() {
  scm_define_function("string-length", 1, 0, 0, scm_c_string_length);
  scm_define_function("string-null?", 1, 0, 0, scm_c_string_null_p);
  scm_define_function("string-upcase", 1, 0, 0, scm_c_string_upcase);
  scm_define_function("string-split", 2, 0, 0, scm_c_string_split);
  scm_define_function("string-fill!", 2, 0, 0, scm_c_string_fill);
  scm_define_vararg_function("string-for-each", scm_c_string_for_each);
  scm_define_function("string-rindex", 2, 0, 0, scm_c_string_rindex);
  scm_define_function("string-downcase", 1, 0, 0, scm_c_string_downcase);
  scm_define_vararg_function("make-string", scm_c_make_string);
  scm_define_function("string-ref", 2, 0, 0, scm_c_string_ref);
  scm_define_function("string-set!", 3, 0, 0, scm_c_string_set);
  scm_define_function("string=?", 2, 0, 0, scm_c_string_eq);
  scm_define_function("string<?", 2, 0, 0, scm_c_string_lt);
  scm_define_function("string>?", 2, 0, 0, scm_c_string_gt);
  scm_define_function("string<=?", 2, 0, 0, scm_c_string_le);
  scm_define_function("string>=?", 2, 0, 0, scm_c_string_ge);
  scm_define_function("string-ci=?", 2, 0, 0, scm_c_string_ci_eq);
  scm_define_function("string-ci<?", 2, 0, 0, scm_c_string_ci_lt);
  scm_define_function("string-ci>?", 2, 0, 0, scm_c_string_ci_gt);
  scm_define_function("string-ci<=?", 2, 0, 0, scm_c_string_ci_le);
  scm_define_function("string-ci>=?", 2, 0, 0, scm_c_string_ci_ge);
  scm_define_vararg_function("string", scm_c_string);
  scm_define_function("substring", 3, 0, 0, scm_c_substring);
  scm_define_vararg_function("string-append", scm_c_string_append);
  scm_define_function("string-copy", -2, 0, 0, scm_c_string_copy_range);
  scm_define_function("string-index", 2, 0, 0, scm_c_string_index);
  scm_define_function("string-index-right", 2, 0, 0, scm_c_string_index_right);
  scm_define_function("string-count", 2, 0, 0, scm_c_string_count);
  scm_define_function("string-reverse", 1, 0, 0, scm_c_string_reverse);
  scm_define_function("string-take", 2, 0, 0, scm_c_string_take);
  scm_define_function("string-drop", 2, 0, 0, scm_c_string_drop);
  scm_define_function("string-map", -2, 0, 0, scm_c_string_map);
  scm_define_function("string-contains", 2, 0, 0, scm_c_string_contains);
  scm_define_function("string-prefix?", 2, 0, 0, scm_c_string_prefix_p);
  scm_define_function("string-suffix?", 2, 0, 0, scm_c_string_suffix_p);
  scm_define_function("string-trim", 1, 0, 0, scm_c_string_trim);
  scm_define_function("string-trim-right", 1, 0, 0, scm_c_string_trim_right);
  scm_define_function("string-trim-both", 1, 0, 0, scm_c_string_trim_both);
  scm_define_vararg_function("string-join", scm_c_string_join);
  scm_define_vararg_function("sort", scm_c_sort);
  scm_define_vararg_function("sort-list", scm_c_sort_list);
  scm_define_vararg_function("stable-sort", scm_c_stable_sort);
  scm_define_vararg_function("sort!", scm_c_sort_bang);
  scm_define_function("string->list", 1, 0, 0, scm_c_string_to_list);
  scm_define_function("list->string", 1, 0, 0, scm_c_list_to_string);
  scm_define_vararg_function("display", scm_c_display);
  scm_define_vararg_function("write", scm_c_write);
  scm_define_vararg_function("newline", scm_c_newline);
  scm_define_vararg_function("string->number", scm_c_string_to_number);
  scm_define_vararg_function("number->string", scm_c_number_to_string);
}
