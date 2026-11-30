#include "pscm.h"
#include "runtime.h"
#include "eval.h"
#include <stdlib.h>
#include <string.h>

// (getenv NAME) -> string | #f
//
// Minimal environment accessor. TeXmacs integration tests need to locate an
// external TeXmacs source tree without hardcoding an absolute path, so the
// harness can read it from the environment and skip when it is absent.
SCM *scm_c_getenv(SCM_List *args) {
  if (!args || !args->data || args->next) {
    eval_error("getenv: expected exactly 1 argument");
    return nullptr;
  }
  SCM *name = args->data;
  if (!is_str(name)) {
    eval_error("getenv: expected a string argument");
    return nullptr;
  }

  SCM_String *name_str = as<SCM_String>(name);
  const char *value = getenv(name_str->data);
  if (!value) {
    return scm_bool_false();
  }

  size_t len = strlen(value);
  SCM_String *result = gc_new<SCM_String>(GC_STRING);
  result->len = len;
  result->data = new char[len + 1];
  memcpy(result->data, value, len);
  result->data[len] = '\0';

  SCM *wrapped = wrap((SCM_String *)result);
  return wrapped;
}

void init_getenv() {
  scm_define_vararg_function("getenv", scm_c_getenv);
}
