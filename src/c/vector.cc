#include "pscm.h"
#include "eval.h"
#include "runtime.h"

// Helper function for make-vector implementation
static SCM *scm_c_make_vector_impl(SCM *len_scm, SCM *fill_scm) {
  int64_t signed_len = 0;
  if (!try_arg_int(len_scm, signed_len)) {
    eval_error("make-vector: first argument must be an integer");
    return nullptr;
  }
  if (signed_len < 0) {
    eval_error("make-vector: length must be non-negative");
    return nullptr;
  }
  size_t len = static_cast<size_t>(signed_len);

  // Get optional fill value (default to unspecified/none)
  SCM *fill = fill_scm ? fill_scm : scm_none();

  SCM_Vector *vec = gc_new<SCM_Vector>(GC_VECTOR);
  vec->length = len;
  vec->elements = allocate_elements<SCM *>(len);
  for (size_t i = 0; i < len; i++) {
    vec->elements[i] = fill;
  }

  return wrap(vec);
}

// Wrapper for variable arguments (make-vector k [fill])
SCM *scm_c_make_vector(SCM_List *args) {
  if (!args || !args->data) {
    eval_error("make-vector: requires at least 1 argument");
    return nullptr;
  }
  
  SCM *len_scm = args->data;
  SCM *fill_scm = (args->next && args->next->data) ? args->next->data : nullptr;
  return scm_c_make_vector_impl(len_scm, fill_scm);
}

// vector: Create a vector from arguments
SCM *scm_c_vector(SCM_List *args) {
  size_t count = static_cast<size_t>(arg_count(args));

  SCM_Vector *vec = gc_new<SCM_Vector>(GC_VECTOR);
  vec->length = count;
  vec->elements = allocate_elements<SCM *>(count);
  SCM_List *current = args;
  for (size_t i = 0; i < count; i++) {
    vec->elements[i] = current->data;
    current = current->next;
  }

  return wrap(vec);
}

// vector-length: Return the length of a vector
SCM *scm_c_vector_length(SCM *vec) {
  if (!is_vector(vec)) {
    eval_error("vector-length: expected vector");
    return nullptr;
  }
  SCM_Vector *v = as<SCM_Vector>(vec);
  return make_int(static_cast<int64_t>(v->length));
}

// vector-ref: Return element at index k of vector
SCM *scm_c_vector_ref(SCM *vec, SCM *k) {
  if (!is_vector(vec)) {
    eval_error("vector-ref: expected vector");
    return nullptr;
  }
  int64_t idx = 0;
  if (!try_arg_int(k, idx)) {
    eval_error("vector-ref: expected integer index");
    return nullptr;
  }

  SCM_Vector *v = as<SCM_Vector>(vec);
  
  if (idx < 0 || (size_t)idx >= v->length) {
    eval_error("vector-ref: index out of range");
    return nullptr;
  }
  
  return v->elements[idx];
}

// vector-set!: Set element at index k of vector to obj
SCM *scm_c_vector_set(SCM *vec, SCM *k, SCM *obj) {
  if (!is_vector(vec)) {
    eval_error("vector-set!: expected vector");
    return nullptr;
  }
  int64_t idx = 0;
  if (!try_arg_int(k, idx)) {
    eval_error("vector-set!: expected integer index");
    return nullptr;
  }

  SCM_Vector *v = as<SCM_Vector>(vec);
  
  if (idx < 0 || (size_t)idx >= v->length) {
    eval_error("vector-set!: index out of range");
    return nullptr;
  }
  
  v->elements[idx] = obj;
  return scm_none();
}

// vector-fill!: Set every element to obj. Returns the unspecified value, as
// Guile 1.8 does (the mutated vector is inspected by the caller).
SCM *scm_c_vector_fill(SCM *vec, SCM *obj) {
  if (!is_vector(vec)) {
    eval_error("vector-fill!: expected vector");
    return nullptr;
  }
  SCM_Vector *v = as<SCM_Vector>(vec);
  for (size_t i = 0; i < v->length; i++) {
    v->elements[i] = obj;
  }
  return scm_none();
}

// vector-copy: Shallow copy of a vector.
SCM *scm_c_vector_copy(SCM *vec) {
  if (!is_vector(vec)) {
    eval_error("vector-copy: expected vector");
    return nullptr;
  }
  SCM_Vector *src = as<SCM_Vector>(vec);
  SCM_Vector *dst = gc_new<SCM_Vector>(GC_VECTOR);
  dst->length = src->length;
  dst->elements = allocate_elements<SCM *>(src->length);
  for (size_t i = 0; i < src->length; i++) {
    dst->elements[i] = src->elements[i];
  }
  return wrap(dst);
}

// vector->list: Convert vector to list
SCM *scm_c_vector_to_list(SCM *vec) {
  if (!is_vector(vec)) {
    eval_error("vector->list: expected vector");
    return nullptr;
  }
  
  SCM_Vector *v = as<SCM_Vector>(vec);
  
  if (v->length == 0) {
    return scm_nil();
  }
  
  // Build list from end to beginning
  SCM_List *result = nullptr;
  for (int i = (int)v->length - 1; i >= 0; i--) {
    SCM_List *cell = gc_new<SCM_List>(GC_LIST);
    cell->data = v->elements[i];
    cell->next = result;
    result = cell;
  }
  
  return result ? wrap(result) : scm_nil();
}

// list->vector: Convert list to vector
SCM *scm_c_list_to_vector(SCM *list) {
  if (is_nil(list)) {
    // Empty list: return empty vector
    return wrap(gc_new<SCM_Vector>(GC_VECTOR));
  }
  
  if (!is_pair(list)) {
    eval_error("list->vector: expected list");
    return nullptr;
  }
  
  // Count elements
  size_t count = 0;
  SCM_List *current = as<SCM_List>(list);
  while (current) {
    count++;
    if (!current->next) {
      break;
    }
    current = current->next;
  }
  
  // Create vector
  SCM_Vector *vec = gc_new<SCM_Vector>(GC_VECTOR);
  vec->length = count;
  vec->elements = allocate_elements<SCM *>(count);
  current = as<SCM_List>(list);
  for (size_t i = 0; i < count && current; i++) {
    vec->elements[i] = current->data;
    current = current->next;
  }

  return wrap(vec);
}

void init_vector() {
  scm_define_vararg_function("make-vector", scm_c_make_vector);
  scm_define_vararg_function("vector", scm_c_vector);
  scm_define_function("vector-length", 1, 0, 0, scm_c_vector_length);
  scm_define_function("vector-ref", 2, 0, 0, scm_c_vector_ref);
  scm_define_function("vector-set!", 3, 0, 0, scm_c_vector_set);
  scm_define_function("vector->list", 1, 0, 0, scm_c_vector_to_list);
  scm_define_function("list->vector", 1, 0, 0, scm_c_list_to_vector);
  scm_define_function("vector-fill!", 2, 0, 0, scm_c_vector_fill);
  scm_define_function("vector-copy", 1, 0, 0, scm_c_vector_copy);
}
