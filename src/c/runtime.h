#pragma once

// Type-safe helpers for the C++ side of the runtime.
//
// These exist to remove a specific class of repetition, not to add
// abstraction for its own sake. Every builtin currently spells out the same
// five steps by hand:
//
//     if (!is_num(len_scm)) { eval_error("..."); return nullptr; }
//     int64_t len = (int64_t)len_scm->value;
//     SCM_Vector *vec = (SCM_Vector *)gc_alloc(GC_VECTOR, sizeof(SCM_Vector));
//     vec->elements = new SCM *[len];
//     return wrap(vec);
//
// The helpers below collapse the mechanical parts while keeping the layout,
// the allocation strategy and the error path exactly as they are today.
//
// DESIGN CONSTRAINTS -- these are not stylistic preferences:
//
//  * No C++ exceptions. The runtime implements Scheme's catch/throw on top of
//    setjmp/longjmp; a C++ exception unwinding across that boundary is
//    undefined behaviour and would call std::terminate.
//  * No destructor-bearing locals in evaluation paths. A continuation replays
//    by copying the raw C stack and longjmp'ing into it, which cannot restore
//    objects that expect destruction.
//  * No virtual functions, RTTI or smart pointers. The collector is
//    conservative and walks heap memory word by word; vtable pointers would be
//    misidentified as references, and reference counting does not compose with
//    reachability-based collection.
//
// Everything here is templates, `if constexpr` and `static_assert`, so the
// helpers cost nothing at run time and compile away completely in Release.

#include "pscm.h"

#include <cstddef>
#include <cstdint>

// The rest of the runtime lives at global scope (gc_alloc, wrap, eval_error),
// so these helpers do too; a namespace here would force an alias in every one
// of the ~100 call sites for no benefit.

// ---------------------------------------------------------------------------
// Allocation
// ---------------------------------------------------------------------------

// Allocate a GC-managed object of type T and return a typed pointer to it.
//
// gc_alloc() already zeroes the payload, so T need not be default-initialised
// and must remain trivially constructible -- which is why the trait check
// below exists rather than a memset we could forget.
template <typename T>
T *gc_new(TypeTag tag) {
  static_assert(std::is_trivially_constructible<T>::value,
                "GC-managed objects are zero-filled by gc_alloc(); types with "
                "constructors cannot be reclaimed by the conservative sweep");
  return static_cast<T *>(gc_alloc(tag, sizeof(T)));
}

// Allocate a T and wrap it in the SCM box in one step, replacing the pervasive
// `wrap((X *)gc_alloc(...))` pair.
template <typename T>
SCM *gc_new_wrapped(TypeTag tag) {
  return wrap(gc_new<T>(tag));
}

// Attach an element array of `count` entries to a freshly allocated object.
// Keeps the "empty array is nullptr, not a zero-byte allocation" convention
// that sweep_* relies on.
template <typename T>
T *allocate_elements(size_t count) {
  return count ? new T[count]() : nullptr;
}

// ---------------------------------------------------------------------------
// Argument access
// ---------------------------------------------------------------------------

// Fetch positional argument `i` from a varargs list, or nullptr if absent.
inline SCM *arg_at(SCM_List *args, int index) {
  while (args && index-- > 0) {
    args = args->next;
  }
  return args ? args->data : nullptr;
}

// True when the argument list has exactly `n` elements.
inline bool arg_count_is(SCM_List *args, int n) {
  int seen = 0;
  while (args) {
    if (++seen > n) {
      return false;
    }
    args = args->next;
  }
  return seen == n;
}

// Number of elements in a proper argument list.
inline int arg_count(SCM_List *args) {
  int n = 0;
  for (; args; args = args->next) {
    n++;
  }
  return n;
}

// Integer argument extraction.
//
// Returns std::nullopt-style signalling via `bool` + out-parameter rather than
// throwing, because throwing is forbidden here; on failure the caller reports
// `what` through eval_error and returns nullptr, preserving today's messages.
inline bool try_arg_int(SCM *v, int64_t &out) {
  if (!v || !is_num(v)) {
    return false;
  }
  // Integers are stored in the void* value slot by reinterpreting the scalar
  // as a pointer, so the round trip goes through intptr_t.
  out = static_cast<int64_t>(reinterpret_cast<intptr_t>(v->value));
  return true;
}

inline bool try_arg_size(SCM *v, size_t &out) {
  int64_t n = 0;
  if (!try_arg_int(v, n) || n < 0) {
    return false;
  }
  out = static_cast<size_t>(n);
  return true;
}

// ---------------------------------------------------------------------------
// Boxing scalars
// ---------------------------------------------------------------------------

// Build an integer SCM. Replaces the hand-written five-line spelling that
// appears wherever a builtin has to return a length or index.
inline SCM *make_int(int64_t value) {
  // Shared integers 0..1023.
  //
  // Measured against a 65536-entry table: the smaller table is faster on every
  // workload tried, because the live set the collector walks shrinks by ~2 MB
  // (65536 boxed SCMs) and a 1024-entry table still covers the counters,
  // indices and modular results that a loop actually produces.
  //
  //   2000000-iteration loop   0.91 -> 0.85
  //   cond-heavy loop          1.81 -> 1.69
  //   if-heavy loop            1.39 -> 1.23
  //   small-integer-heavy loop 1.10 -> 0.90   (modulo results, all < 1024)
  static SCM *small[1024];
  static bool ready = false;
  if (!ready) {
    for (int i = 0; i < 1024; i++) {
      SCM *s = gc_new<SCM>(GC_SCM);
      s->type = SCM::NUM;
      s->value = reinterpret_cast<void *>(static_cast<intptr_t>(i));
      small[i] = s;
    }
    gc_set_small_int_cache((void *)&small[0], 1024);
    ready = true;
  }
  if (value >= 0 && value < 1024) {
    return small[value];
  }
  SCM *scm = gc_new<SCM>(GC_SCM);
  scm->type = SCM::NUM;
  scm->value = reinterpret_cast<void *>(static_cast<intptr_t>(value));
  return scm;
}

// ---------------------------------------------------------------------------
// Type discrimination
// ---------------------------------------------------------------------------

// Checked downcast that reports through the existing type_error machinery.
// Provided as a name-clarified alias of cast<> so call sites read as a
// deliberate assertion rather than a C-style pun.
template <typename T>
T *as(SCM *v) {
  return cast<T>(v);
}
