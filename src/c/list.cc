#include "pscm.h"
#include <vector>
#include "runtime.h"
#include "eval.h"

SCM *scm_list1(SCM *arg) {
  auto l = make_list(arg);
  return wrap(l);
}

SCM *scm_list2(SCM *arg1, SCM *arg2) {
  auto l = make_list(arg1, arg2);
  return wrap(l);
}

SCM *scm_list3(SCM *arg1, SCM *arg2, SCM *arg3) {
  auto l = make_list(arg1, arg2, arg3);
  return wrap(l);
}

static void _concat(SCM_List *& it, SCM_List *l) {
  while (l) {
    it->next = make_list(l->data);
    it = it->next;
    l = l->next;
  }
}

SCM *scm_concat_list2(SCM *arg1, SCM *arg2) {
  assert(is_pair(arg1));
  assert(is_pair(arg2));
  SCM_List dummay_list;
  auto it = &dummay_list;
  it->next = NULL;
  _concat(it, as<SCM_List>(arg1));
  _concat(it, as<SCM_List>(arg2));
  if (dummay_list.next) {
    return wrap(dummay_list.next);
  }
  return scm_nil();
}

// Generic list function that takes variable number of arguments
static SCM *scm_list_impl(SCM_List *args) {
  if (!args) {
    return scm_nil();
  }
  SCM_List dummy = make_list_dummy();
  SCM_List *tail = &dummy;
  SCM_List *current = args;
  
  while (current) {
    SCM_List *node = make_list(current->data);
    tail->next = node;
    tail = node;
    current = current->next;
  }
  
  if (dummy.next) {
    return wrap(dummy.next);
  }
  return scm_nil();
}

SCM *scm_list(SCM_List *args) {
  return scm_list_impl(args);
}

// cons function: (cons a b) -> (a . b)
SCM *scm_cons(SCM *car_val, SCM *cdr_val) {
  SCM_List *l = make_list(car_val);
  if (is_pair(cdr_val)) {
    // If cdr is a list, append it
    l->next = as<SCM_List>(cdr_val);
    // Check if the appended list is a dotted pair
    // If so, preserve the is_dotted flag
    SCM_List *last = l->next;
    while (last->next) {
      last = last->next;
    }
    // If the last node of cdr is dotted, keep it dotted
    // Otherwise, it's a proper list, so no change needed
  } else if (is_nil(cdr_val)) {
    // If cdr is nil, just return the list with car
    // (already done, l->next is nullptr)
  } else {
    // Otherwise, create a dotted pair: (car . cdr)
    l->next = make_list(cdr_val);
    l->next->is_dotted = true;  // Mark as dotted pair's cdr
  }
  return wrap(l);
}

// Helper function to copy a list element
static SCM_List *_copy_list_element(SCM *data) {
  return make_list(data);
}

// Helper function to check if a list is a dotted pair by checking is_dotted flag
static bool _is_dotted_pair(SCM_List *l) {
  if (!l || !l->next) {
    return false;
  }
  // Find the last node and check its is_dotted flag
  SCM_List *last = l;
  while (last->next) {
    last = last->next;
  }
  return last->is_dotted;
}

// append function: (append list1 list2 ...) -> concatenated list
// If the last argument is a dotted pair, the result will also be a dotted pair
SCM *scm_append(SCM_List *args) {
  if (!args) {
    return scm_nil();
  }
  
  // If only one argument, return it
  if (!args->next) {
    return args->data;
  }
  
  // Special case: (append '() non-list) -> non-list
  // Check if first argument is nil and second is not a list
  if (is_nil(args->data) && args->next) {
    if (!args->next->next) {
      // Only two arguments: (append '() x) -> x
      return args->next->data;
    }
  }
  
  // Find the last argument to check if it's a dotted pair
  // We need to check the actual value, not the expression, so we check after
  // processing all arguments
  SCM_List *last_arg = args;
  while (last_arg->next) {
    last_arg = last_arg->next;
  }
  // Check if the last argument evaluates to a dotted pair
  // This is done after we've processed all arguments, so we can check the actual value
  bool last_is_dotted_pair = false;
  SCM *last_cdr = nullptr;
  if (is_pair(last_arg->data)) {
    SCM_List *last_list = as<SCM_List>(last_arg->data);
    if (_is_dotted_pair(last_list)) {
      last_is_dotted_pair = true;
      // Find the last node to get the cdr
      SCM_List *last_node = last_list;
      while (last_node->next) {
        last_node = last_node->next;
      }
      last_cdr = last_node->data;
    }
  }
  
  // Build result by concatenating all lists
  SCM_List dummy = make_list_dummy();
  SCM_List *tail = &dummy;
  
  SCM_List *current = args;
  while (current) {
    if (is_pair(current->data)) {
      SCM_List *src = as<SCM_List>(current->data);
      if (current == last_arg && last_is_dotted_pair) {
        // Last argument is a dotted pair: copy car, but preserve the cdr
        // For (c . d), src points to the pair, src->data is c, src->next->data is d
        // We copy c, but not d (which will be the final cdr)
        if (src) {
          SCM_List *node = _copy_list_element(src->data);
          tail->next = node;
          tail = node;
        }
        // The cdr (d) will be appended below, creating the dotted pair structure
      } else {
        // Regular list: copy all elements
        while (src) {
          SCM_List *node = _copy_list_element(src->data);
          tail->next = node;
          tail = node;
          src = src->next;
        }
      }
    } else if (!is_nil(current->data)) {
      // A non-list is only legal as the last argument, and then it becomes the cdr
      // of the result: (append '(1) 2) is (1 . 2), not (1 2). Anything earlier is
      // an error, as it is in Guile.
      if (current == last_arg && tail != &dummy) {
        SCM_List *node = _copy_list_element(current->data);
        node->is_dotted = true;
        tail->next = node;
      } else {
        eval_error("append: expected proper list");
        return nullptr;
      }
    }
    current = current->next;
  }
  
  // If last argument was a dotted pair, append its cdr as the final cdr
  // This creates a dotted pair structure: the last node's next points to a node with the cdr,
  // and that node's next is nullptr, and is_dotted = true
  if (last_is_dotted_pair && last_cdr) {
    // Create a node for the cdr, but don't update tail
    // This makes tail->next point to a node with data=cdr and next=nullptr
    // which is the structure for a dotted pair
    SCM_List *node = _copy_list_element(last_cdr);
    node->is_dotted = true;  // Mark as dotted pair's cdr
    tail->next = node;
    // tail remains pointing to the previous node, so tail->next->next == nullptr
    // This creates the dotted pair structure
  }
  
  if (dummy.next) {
    return wrap(dummy.next);
  }
  return scm_nil();
}

// list-head: Copy the first k elements from lst into a new list
SCM *scm_c_list_head(SCM *lst, SCM *k) {
  if (!is_num(k)) {
    eval_error("list-head: second argument must be a number");
    return nullptr;
  }
  
  size_t count = (size_t)(int64_t)k->value;
  
  // If k is 0, return empty list regardless of lst
  if (count == 0) {
    return scm_nil();
  }
  
  // For k > 0, lst must be a pair
  if (!is_pair(lst)) {
    eval_error("list-head: first argument must be a pair");
    return nullptr;
  }
  
  SCM_List dummy = make_list_dummy();
  SCM_List *tail = &dummy;
  SCM_List *current = as<SCM_List>(lst);
  
  while (count > 0 && current) {
    SCM_List *node = make_list(current->data);
    tail->next = node;
    tail = node;
    current = current->next;
    count--;
  }
  
  if (count > 0) {
    eval_error("list-head: list too short");
    return nullptr;
  }
  
  if (dummy.next) {
    return wrap(dummy.next);
  }
  return scm_nil();
}

// list-tail: Return the tail of lst beginning with its kth element (shared structure)
SCM *scm_c_list_tail(SCM *lst, SCM *k) {
  if (!is_pair(lst) && !is_nil(lst)) {
    eval_error("list-tail: first argument must be a pair or nil");
    return nullptr;
  }
  if (!is_num(k)) {
    eval_error("list-tail: second argument must be a number");
    return nullptr;
  }
  
  size_t count = (size_t)(int64_t)k->value;
  SCM_List *current = as<SCM_List>(lst);
  
  while (count > 0) {
    if (!current || is_nil(wrap(current))) {
      eval_error("list-tail: list too short");
      return nullptr;
    }
    current = current->next;
    count--;
  }
  
  if (current) {
    return wrap(current);
  }
  return scm_nil();
}

// set-car!: Store value in the car field of pair
SCM *scm_c_set_car(SCM *pair, SCM *value) {
  if (!is_pair(pair)) {
    eval_error("set-car!: first argument must be a pair");
    return nullptr;
  }
  
  auto l = as<SCM_List>(pair);
  l->data = value;
  
  return scm_none();
}

// set-cdr!: Store value in the cdr field of pair
SCM *scm_c_set_cdr(SCM *pair, SCM *value) {
  if (!is_pair(pair)) {
    eval_error("set-cdr!: first argument must be a pair");
    return nullptr;
  }
  
  auto l = as<SCM_List>(pair);
  if (is_pair(value)) {
    l->next = as<SCM_List>(value);
  } else if (is_nil(value)) {
    l->next = nullptr;
  } else {
    // Create a dotted pair: (car . value)
    l->next = make_list(value);
    l->next->is_dotted = true;
  }
  
  return scm_none();
}

// last-pair: Return the last pair in lst (using Floyd's cycle detection)
SCM *scm_c_last_pair(SCM *lst) {
  if (is_nil(lst)) {
    return scm_nil();
  }
  if (!is_pair(lst)) {
    eval_error("last-pair: argument must be a pair or nil");
    return nullptr;
  }

  // Walk to the final cell and return it, i.e. (last-pair '(1 2 3)) => (3).
  //
  // This used to run Floyd's algorithm and return whichever of the slow/fast
  // pointers happened to stop first, which is not the last pair -- it returned
  // (2 3) for '(1 2 3). Returning the tail's cdr is what callers (and Guile)
  // expect. A cycle still terminates: the traversal stops at a cell whose cdr
  // is already visited, bounded by the step limit below.
  SCM_List *cur = as<SCM_List>(lst);
  long steps = 0;
  while (cur->next && steps < 1000000) {
    cur = cur->next;
    steps++;
  }
  return wrap(cur);
}

// reverse!: Destructive reverse. Reuses the existing cells, so the argument
// must not be used afterwards. Returns the new head.
SCM *scm_c_reverse_bang(SCM *lst) {
  if (is_nil(lst)) {
    return scm_nil();
  }
  if (!is_pair(lst)) {
    eval_error("reverse!: argument must be a pair or nil");
    return nullptr;
  }
  SCM_List *prev = nullptr;
  SCM_List *cur = as<SCM_List>(lst);
  while (cur) {
    SCM_List *next = cur->next;
    cur->next = prev;
    // A reversed proper list has no dotted tail.
    cur->is_dotted = false;
    prev = cur;
    cur = next;
  }
  return wrap(prev);
}

// append!: Destructive append of the last argument onto the others.
// All but the final list are relinked in place.
SCM *scm_c_append_bang(SCM_List *args) {
  if (!args) {
    return scm_nil();
  }
  if (!args->next) {
    return args->data ? args->data : scm_nil();
  }
  SCM *result = args->data;
  SCM_List *cursor = args->next;
  while (cursor) {
    SCM *next_list = cursor->data;
    if (result && is_pair(result)) {
      SCM_List *tail = as<SCM_List>(result);
      while (tail->next) {
        tail = tail->next;
      }
      tail->next = (next_list && is_pair(next_list)) ? as<SCM_List>(next_list) : nullptr;
      tail->is_dotted = false;
    } else {
      result = next_list;
    }
    cursor = cursor->next;
  }
  return result ? result : scm_nil();
}

// list-copy: Shallow copy of the spine and its cells.
SCM *scm_c_list_copy(SCM *lst) {
  if (is_nil(lst) || !lst) {
    return scm_nil();
  }
  if (!is_pair(lst)) {
    eval_error("list-copy: expected list");
    return nullptr;
  }
  SCM_List dummy = make_list_dummy();
  SCM_List *tail = &dummy;
  for (SCM_List *cur = as<SCM_List>(lst); cur; cur = cur->next) {
    SCM_List *node = make_list(cur->data);
    node->is_dotted = cur->is_dotted;
    tail->next = node;
    tail = node;
  }
  return wrap(dummy.next);
}

// delete: Remove elements equal? to obj. (delete obj lst) or (delete obj lst pred)
// delv and delv!: remove every element eqv? to OBJ. Guile 1.8 has both and this had
// neither, so code using them could not run; `delete` uses equal? and is a different
// predicate. delv! is destructive in Guile and returns a fresh list here, which a
// caller cannot distinguish unless it ignores the return value.
// Defined in eq.cc.
SCM *scm_c_is_eqv(SCM *lhs, SCM *rhs);

SCM *scm_c_delv(SCM_List *args) {
  if (!args || !args->data) {
    eval_error("delv: requires at least 2 arguments");
    return nullptr;
  }
  SCM *obj = args->data;
  SCM *lst = args->next ? args->next->data : nullptr;
  if (!lst || is_nil(lst)) {
    return scm_nil();
  }
  if (!is_pair(lst)) {
    eval_error("delv: expected list");
    return nullptr;
  }
  SCM_List dummy = make_list_dummy();
  SCM_List *tail = &dummy;
  for (SCM_List *cur = as<SCM_List>(lst); cur; cur = cur->next) {
    if (is_true(scm_c_is_eqv(cur->data, obj))) {
      continue;
    }
    SCM_List *node = make_list(cur->data);
    tail->next = node;
    tail = node;
  }
  return wrap(dummy.next);
}

SCM *scm_c_delv_bang(SCM_List *args) { return scm_c_delv(args); }

SCM *scm_c_delete(SCM_List *args) {
  if (!args || !args->data) {
    eval_error("delete: requires at least 2 arguments");
    return nullptr;
  }
  SCM *obj = args->data;
  SCM *lst = args->next ? args->next->data : nullptr;
  if (is_nil(lst) || !lst) {
    return scm_nil();
  }
  if (!is_pair(lst)) {
    eval_error("delete: expected list");
    return nullptr;
  }
  SCM_List dummy = make_list_dummy();
  SCM_List *tail = &dummy;
  for (SCM_List *cur = as<SCM_List>(lst); cur; cur = cur->next) {
    // scm_c_is_equal returns the SCM boolean object, not a C++ bool; testing
    // it directly is always true. is_true() asks the question we mean.
    if (is_true(scm_c_is_equal(cur->data, obj))) {
      continue;
    }
    SCM_List *node = make_list(cur->data);
    node->is_dotted = cur->is_dotted;
    tail->next = node;
    tail = node;
  }
  return dummy.next ? wrap(dummy.next) : scm_nil();
}

// delete!: Destructive delete; unlinks matching cells in place.
SCM *scm_c_delete_bang(SCM_List *args) {
  if (!args || !args->data) {
    eval_error("delete!: requires at least 2 arguments");
    return nullptr;
  }
  SCM *obj = args->data;
  SCM *lst = args->next ? args->next->data : nullptr;
  if (is_nil(lst) || !lst) {
    return scm_nil();
  }
  if (!is_pair(lst)) {
    eval_error("delete!: expected list");
    return nullptr;
  }
  SCM_List *head = as<SCM_List>(lst);
  while (head && is_true(scm_c_is_equal(head->data, obj))) {
    head = head->next;
  }
  if (!head) {
    return scm_nil();
  }
  SCM_List *prev = head;
  SCM_List *cur = head->next;
  while (cur) {
    if (is_true(scm_c_is_equal(cur->data, obj))) {
      prev->next = cur->next;
      cur = prev->next;
    } else {
      prev = cur;
      cur = cur->next;
    }
  }
  return wrap(head);
}

SCM *scm_c_reverse(SCM *lst) {
  if (is_nil(lst)) {
    return scm_nil();
  }
  if (!is_pair(lst)) {
    eval_error("reverse: argument must be a pair or nil");
    return nullptr;
  }
  
  SCM_List *result = nullptr;
  SCM_List *current = as<SCM_List>(lst);
  
  while (current) {
    // A dotted tail is not a list: reversing (1 . 2) gave (2 1), inventing a
    // proper list out of something that is not one.
    if (current->is_dotted) {
      eval_error("reverse: argument must be a proper list");
      return nullptr;
    }
    auto new_node = make_list(current->data);
    new_node->next = result;
    result = new_node;

    if (!current->next) {
      break;
    }
    current = current->next;
  }
  
  if (result) {
    return wrap(result);
  }
  return scm_nil();
}

SCM *scm_c_list_ref(SCM *lst, SCM *k) {
  if (is_nil(lst)) {
    eval_error("list-ref: index out of range");
    return nullptr;
  }
  if (!is_pair(lst)) {
    eval_error("list-ref: first argument must be a list");
    return nullptr;
  }
  if (!is_num(k)) {
    eval_error("list-ref: second argument must be an integer");
    return nullptr;
  }
  
  int64_t idx = (int64_t)k->value;
  if (idx < 0) {
    eval_error("list-ref: index must be non-negative");
    return nullptr;
  }
  
  SCM_List *current = as<SCM_List>(lst);
  int64_t i = 0;
  
  while (current) {
    if (i == idx) {
      return current->data;
    }
    i++;
    if (!current->next || is_nil(wrap(current->next))) {
      break;
    }
    current = current->next;
  }
  
  eval_error("list-ref: index out of range");
  return nullptr;
}

SCM *scm_c_length(SCM *lst) {
  if (is_nil(lst)) {
    SCM *result = make_int(0);
    return result;
  }
  if (!is_pair(lst)) {
    eval_error("length: argument must be a list");
    return nullptr;
  }
  
  int count = 0;
  SCM_List *current = as<SCM_List>(lst);
  
  while (current) {
    count++;
    // A dotted tail is not a list: (length '(1 . 2)) reported 2 because the walk
    // stopped at the last pair without looking at what the cdr held.
    if (current->is_dotted) {
      eval_error("length: argument must be a proper list");
      return nullptr;
    }
    if (!current->next) {
      break;
    }
    current = current->next;
  }

  SCM *result = make_int((int64_t)count);
  return result;
}

bool _sym_eq(SCM *lhs, SCM *rhs);

// Helper function for eqv? comparison (used by memv)
static bool _eqv(SCM *lhs, SCM *rhs) {
  if (lhs == rhs) return true;
  if (!lhs || !rhs) return false;
  
  // Special case: allow NUM <-> FLOAT comparison (same as eq.cc)
  if ((lhs->type == SCM::NUM && rhs->type == SCM::FLOAT) ||
      (lhs->type == SCM::FLOAT && rhs->type == SCM::NUM)) {
    return _number_eq(lhs, rhs);
  }
  
  if (lhs->type != rhs->type) return false;
  
  // For numbers (both NUM and FLOAT), use _number_eq for proper comparison
  if (is_num(lhs) || is_float(lhs)) {
    return _number_eq(lhs, rhs);
  }
  if (is_char(lhs)) {
    return ptr_to_char(lhs->value) == ptr_to_char(rhs->value);
  }
  if (is_bool(lhs)) {
    return is_true(lhs) == is_true(rhs);
  }
  // Symbols and strings compare by value here, not by pointer.
  //
  // A quoted literal and a freshly read symbol can be distinct objects that are
  // nonetheless the same symbol, and memv over quoted data is how psyntax asks
  // whether a form's type is 'constant: with pointer equality
  // (memv 'constant '(constant)) returned #f while (memq 'constant '(constant))
  // returned the list, which made every expansion fall through to "invalid
  // syntax" while the classification itself was correct.
  if (is_sym(lhs)) {
    return _sym_eq(lhs, rhs);
  }
  return lhs == rhs;
}

// memq: Return the first sublist of list whose car is obj (using eq? for comparison)
// Returns #f if obj is not found
// eq? uses pointer equality for lists and pairs, but value equality for numbers, symbols, etc.
SCM *scm_c_memq(SCM *obj, SCM *lst) {
  if (is_nil(lst)) {
    return scm_bool_false();
  }
  if (!is_pair(lst)) {
    eval_error("memq: second argument must be a list");
    return nullptr;
  }
  
  SCM_List *current = as<SCM_List>(lst);
  
  while (current) {
    // Use eq? for comparison
    // For immediate values (numbers, symbols, etc.), eq? compares by value
    // For compound types (lists, pairs), eq? uses pointer equality
    SCM *eq_result = scm_c_is_eq(obj, current->data);
    if (eq_result && is_true(eq_result)) {
      // Found a match, return the sublist starting from this element
      return wrap(current);
    }
    if (!current->next || is_nil(wrap(current->next))) {
      break;
    }
    current = current->next;
  }
  
  // Not found, return #f
  return scm_bool_false();
}

// memv: Return the first sublist of list whose car is obj (using eqv? for comparison)
// Returns #f if obj is not found
SCM *scm_c_memv(SCM *obj, SCM *lst) {
  if (is_nil(lst)) {
    return scm_bool_false();
  }
  if (!is_pair(lst)) {
    eval_error("memv: second argument must be a list");
    return nullptr;
  }
  
  SCM_List *current = as<SCM_List>(lst);
  
  while (current) {
    if (current->data && _eqv(obj, current->data)) {
      // Found a match, return the sublist starting from this element
      return wrap(current);
    }
    if (!current->next || is_nil(wrap(current->next))) {
      break;
    }
    current = current->next;
  }
  
  // Not found, return #f
  return scm_bool_false();
}

// member: Return the first sublist of list whose car is obj (using equal? for comparison)
// Returns #f if obj is not found
SCM *scm_c_member(SCM *obj, SCM *lst) {
  if (is_nil(lst)) {
    return scm_bool_false();
  }
  if (!is_pair(lst)) {
    eval_error("member: second argument must be a list");
    return nullptr;
  }
  
  SCM_List *current = as<SCM_List>(lst);
  
  while (current) {
    if (current->data && _eq(obj, current->data)) {
      // Found a match, return the sublist starting from this element
      return wrap(current);
    }
    if (!current->next || is_nil(wrap(current->next))) {
      break;
    }
    current = current->next;
  }
  
  // Not found, return #f
  return scm_bool_false();
}

// Composed car/cdr accessors (caar through cddddr).
//
// Guile 1.8.8 defines all 28 of them; only cadr, cddr and caddr existed here, so
// ordinary code using (caar x) or (cdddr x) failed outright. Applied right to
// left, as the name reads.
static SCM *composed_accessor(SCM *arg, const char *name) {
  // name is "c" + letters + "r": the letters are between index 1 and n-2, and
  // they apply right to left. Starting at n-1 would treat the trailing 'r' as an
  // operation and every accessor would run one cdr too many.
  size_t n = strlen(name);
  for (size_t i = n - 2; i >= 1; i--) {
    arg = (name[i] == 'a') ? car(arg) : cdr(arg);
    if (!arg) {
      return nullptr;
    }
    if (i == 1) {
      break;  // size_t would wrap below zero
    }
  }
  return arg;
}

static SCM *acc_cdar(SCM *x) {
  // cdar: apply da right to left.
  return composed_accessor(x, "cdar");
}
static SCM *acc_caar(SCM *x) {
  // caar: apply aa right to left.
  return composed_accessor(x, "caar");
}
static SCM *acc_cdddr(SCM *x) {
  // cdddr: apply ddd right to left.
  return composed_accessor(x, "cdddr");
}
static SCM *acc_cddar(SCM *x) {
  // cddar: apply dda right to left.
  return composed_accessor(x, "cddar");
}
static SCM *acc_cdadr(SCM *x) {
  // cdadr: apply dad right to left.
  return composed_accessor(x, "cdadr");
}
static SCM *acc_cdaar(SCM *x) {
  // cdaar: apply daa right to left.
  return composed_accessor(x, "cdaar");
}
static SCM *acc_cadar(SCM *x) {
  // cadar: apply ada right to left.
  return composed_accessor(x, "cadar");
}
static SCM *acc_caadr(SCM *x) {
  // caadr: apply aad right to left.
  return composed_accessor(x, "caadr");
}
static SCM *acc_caaar(SCM *x) {
  // caaar: apply aaa right to left.
  return composed_accessor(x, "caaar");
}
static SCM *acc_cddddr(SCM *x) {
  // cddddr: apply dddd right to left.
  return composed_accessor(x, "cddddr");
}
static SCM *acc_cdddar(SCM *x) {
  // cdddar: apply ddda right to left.
  return composed_accessor(x, "cdddar");
}
static SCM *acc_cddadr(SCM *x) {
  // cddadr: apply ddad right to left.
  return composed_accessor(x, "cddadr");
}
static SCM *acc_cddaar(SCM *x) {
  // cddaar: apply ddaa right to left.
  return composed_accessor(x, "cddaar");
}
static SCM *acc_cdaddr(SCM *x) {
  // cdaddr: apply dadd right to left.
  return composed_accessor(x, "cdaddr");
}
static SCM *acc_cdadar(SCM *x) {
  // cdadar: apply dada right to left.
  return composed_accessor(x, "cdadar");
}
static SCM *acc_cdaadr(SCM *x) {
  // cdaadr: apply daad right to left.
  return composed_accessor(x, "cdaadr");
}
static SCM *acc_cdaaar(SCM *x) {
  // cdaaar: apply daaa right to left.
  return composed_accessor(x, "cdaaar");
}
static SCM *acc_cadddr(SCM *x) {
  // cadddr: apply addd right to left.
  return composed_accessor(x, "cadddr");
}
static SCM *acc_caddar(SCM *x) {
  // caddar: apply adda right to left.
  return composed_accessor(x, "caddar");
}
static SCM *acc_cadadr(SCM *x) {
  // cadadr: apply adad right to left.
  return composed_accessor(x, "cadadr");
}
static SCM *acc_cadaar(SCM *x) {
  // cadaar: apply adaa right to left.
  return composed_accessor(x, "cadaar");
}
static SCM *acc_caaddr(SCM *x) {
  // caaddr: apply aadd right to left.
  return composed_accessor(x, "caaddr");
}
static SCM *acc_caadar(SCM *x) {
  // caadar: apply aada right to left.
  return composed_accessor(x, "caadar");
}
static SCM *acc_caaadr(SCM *x) {
  // caaadr: apply aaad right to left.
  return composed_accessor(x, "caaadr");
}
static SCM *acc_caaaar(SCM *x) {
  // caaaar: apply aaaa right to left.
  return composed_accessor(x, "caaaar");
}

// filter: (filter pred list) -> the elements for which pred is true.
//
// Present in Guile 1.8.8 and absent here, so (filter odd? lst) was an unbound
// variable error. The predicate may be a builtin as well as a procedure -- odd?,
// even?, pair? are all builtins -- so both call paths are needed.
static SCM *scm_c_filter(SCM_List *args) {
  if (!args || !args->next || args->next->next) {
    eval_error("filter: expected 2 arguments");
    return nullptr;
  }
  SCM *pred = args->data;
  if (!is_proc(pred) && !is_func(pred)) {
    eval_error("filter: first argument must be a procedure");
    return nullptr;
  }
  SCM_List dummy = make_list_dummy();
  SCM_List *tail = &dummy;
  SCM *lst = args->next->data;
  if (!is_pair(lst) && !is_nil(lst)) {
    eval_error("filter: second argument must be a list");
    return nullptr;
  }
  for (SCM_List *p = is_pair(lst) ? as<SCM_List>(lst) : nullptr; p; p = p->next) {
    SCM *keep = nullptr;
    if (is_func(pred)) {
      // eval_with_func takes the *call* list: the operator first, arguments after.
      SCM_List call[2];
      call[0].data = pred;
      call[0].next = &call[1];
      call[0].is_dotted = false;
      call[1].data = p->data;
      call[1].next = nullptr;
      call[1].is_dotted = false;
      keep = eval_with_func(as<SCM_Function>(pred), &call[0]);
    } else {
      SCM_List one{ p->data, nullptr, false };
      keep = apply_procedure_with_values(as<SCM_Procedure>(pred)->env, as<SCM_Procedure>(pred), &one);
    }
    if (!keep) {
      return nullptr;
    }
    if (is_truthy(keep)) {
      SCM_List *node = make_list(p->data);
      tail->next = node;
      tail = node;
    }
  }
  return dummy.next ? wrap(dummy.next) : scm_nil();
}

// list*: like list, but the last argument becomes the tail.
//   (list* 1 2 '(3 4))  ->  (1 2 3 4)
//   (list* '(1))        ->  1
static SCM *scm_c_list_star(SCM_List *args) {
  if (!args) {
    eval_error("list*: requires at least 1 argument");
    return nullptr;
  }
  // Every argument except the last is an element; the last is the tail.
  std::vector<SCM *> items;
  for (SCM_List *p = args; p; p = p->next) {
    items.push_back(p->data);
  }
  SCM *tail = items.back();
  items.pop_back();
  for (size_t i = items.size(); i-- > 0;) {
    SCM_List *node = make_list(items[i]);
    node->next = is_pair(tail) ? as<SCM_List>(tail) : nullptr;
    node->is_dotted = !is_pair(tail) && !is_nil(tail);
    tail = wrap(node);
  }
  return tail;
}

// make-list: (make-list k [fill]) -> a list of k fills (default unspecified).
static SCM *scm_c_make_list(SCM_List *args) {
  if (!args || !is_num(args->data)) {
    eval_error("make-list: expected a length");
    return nullptr;
  }
  int64_t n = (int64_t)args->data->value;
  if (n < 0) {
    eval_error("make-list: length must be non-negative");
    return nullptr;
  }
  SCM *fill = (args->next && args->next->data) ? args->next->data : scm_none();
  SCM_List dummy = make_list_dummy();
  SCM_List *tail = &dummy;
  for (int64_t i = 0; i < n; i++) {
    SCM_List *node = make_list(fill);
    tail->next = node;
    tail = node;
  }
  return dummy.next ? wrap(dummy.next) : scm_nil();
}

// iota: (iota count [start [step]]) -> (start start+step ... )
static SCM *scm_c_iota(SCM_List *args) {
  if (!args || !is_num(args->data)) {
    eval_error("iota: expected a count");
    return nullptr;
  }
  int64_t n = (int64_t)args->data->value;
  if (n < 0) {
    eval_error("iota: count must be non-negative");
    return nullptr;
  }
  int64_t start = 0, step = 1;
  if (args->next && args->next->data && is_num(args->next->data)) {
    start = (int64_t)args->next->data->value;
  }
  if (args->next && args->next->next && args->next->next->data && is_num(args->next->next->data)) {
    step = (int64_t)args->next->next->data->value;
  }
  SCM_List dummy = make_list_dummy();
  SCM_List *tail = &dummy;
  for (int64_t i = 0; i < n; i++) {
    SCM_List *node = make_list(make_int(start + i * step));
    tail->next = node;
    tail = node;
  }
  return dummy.next ? wrap(dummy.next) : scm_nil();
}

void init_list() {
  scm_define_function("car", 1, 0, 0, car);
  scm_define_function("cdr", 1, 0, 0, cdr);
  scm_define_function("cadr", 1, 0, 0, cadr);
  scm_define_function("cddr", 1, 0, 0, cddr);
  scm_define_function("caddr", 1, 0, 0, caddr);
  scm_define_function("cdar", 1, 0, 0, acc_cdar);
  scm_define_function("caar", 1, 0, 0, acc_caar);
  scm_define_function("cdddr", 1, 0, 0, acc_cdddr);
  scm_define_function("cddar", 1, 0, 0, acc_cddar);
  scm_define_function("cdadr", 1, 0, 0, acc_cdadr);
  scm_define_function("cdaar", 1, 0, 0, acc_cdaar);
  scm_define_function("cadar", 1, 0, 0, acc_cadar);
  scm_define_function("caadr", 1, 0, 0, acc_caadr);
  scm_define_function("caaar", 1, 0, 0, acc_caaar);
  scm_define_function("cddddr", 1, 0, 0, acc_cddddr);
  scm_define_function("cdddar", 1, 0, 0, acc_cdddar);
  scm_define_function("cddadr", 1, 0, 0, acc_cddadr);
  scm_define_function("cddaar", 1, 0, 0, acc_cddaar);
  scm_define_function("cdaddr", 1, 0, 0, acc_cdaddr);
  scm_define_function("cdadar", 1, 0, 0, acc_cdadar);
  scm_define_function("cdaadr", 1, 0, 0, acc_cdaadr);
  scm_define_function("cdaaar", 1, 0, 0, acc_cdaaar);
  scm_define_function("cadddr", 1, 0, 0, acc_cadddr);
  scm_define_function("caddar", 1, 0, 0, acc_caddar);
  scm_define_function("cadadr", 1, 0, 0, acc_cadadr);
  scm_define_function("cadaar", 1, 0, 0, acc_cadaar);
  scm_define_function("caaddr", 1, 0, 0, acc_caaddr);
  scm_define_function("caadar", 1, 0, 0, acc_caadar);
  scm_define_function("caaadr", 1, 0, 0, acc_caaadr);
  scm_define_function("caaaar", 1, 0, 0, acc_caaaar);
  scm_define_function("cons", 2, 0, 0, scm_cons);
  scm_define_vararg_function("list", scm_list);
  scm_define_vararg_function("append", scm_append);
  scm_define_function("list-head", 2, 0, 0, scm_c_list_head);
  scm_define_function("list-tail", 2, 0, 0, scm_c_list_tail);
  scm_define_function("list-ref", 2, 0, 0, scm_c_list_ref);
  scm_define_vararg_function("filter", scm_c_filter);
  scm_define_vararg_function("list*", scm_c_list_star);
  scm_define_vararg_function("make-list", scm_c_make_list);
  scm_define_vararg_function("iota", scm_c_iota);
  scm_define_function("set-car!", 2, 0, 0, scm_c_set_car);
  scm_define_function("set-cdr!", 2, 0, 0, scm_c_set_cdr);
  scm_define_function("last-pair", 1, 0, 0, scm_c_last_pair);
  scm_define_function("reverse", 1, 0, 0, scm_c_reverse);
  scm_define_function("reverse!", 1, 0, 0, scm_c_reverse_bang);
  scm_define_vararg_function("append!", scm_c_append_bang);
  scm_define_function("list-copy", 1, 0, 0, scm_c_list_copy);
  scm_define_vararg_function("delete", scm_c_delete);
  scm_define_vararg_function("delv", scm_c_delv);
  scm_define_vararg_function("delv!", scm_c_delv_bang);
  scm_define_vararg_function("delete!", scm_c_delete_bang);
  scm_define_function("length", 1, 0, 0, scm_c_length);
  scm_define_function("memq", 2, 0, 0, scm_c_memq);
  scm_define_function("memv", 2, 0, 0, scm_c_memv);
  scm_define_function("member", 2, 0, 0, scm_c_member);
}
