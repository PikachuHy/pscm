#pragma once

#include <stddef.h>
#include <stdint.h>
#include <vector>

struct SCM;

// GC block header - sits directly before the object data in memory.
// In C++ bitfield order (LSB first on little-endian platforms):
//   bit 0:       mark (1 bit)
//   bits 1-2:    age  (2 bits)
//   bits 3-10:   type_tag (8 bits)
//   bits 11-42:  size (32 bits)  -- size of the object DATA (not including header)
//   bits 43-63:  gc_magic (21 bits) -- validation magic
struct GCBlock {
  uint64_t mark : 1;
  uint64_t age : 2;
  uint64_t type_tag : 8;
  uint64_t size : 32;
  uint64_t gc_magic : 21;
  GCBlock *next_free;
};
static_assert(sizeof(GCBlock) == 16, "GCBlock must be exactly 16 bytes");

// Type tags for GC-managed objects
enum TypeTag : uint8_t {
  GC_SCM,      // struct SCM
  GC_LIST,     // struct SCM_List
  GC_PROC,     // struct SCM_Procedure
  GC_FUNC,     // struct SCM_Function
  GC_CONT,     // struct SCM_Continuation
  GC_MODULE,   // struct SCM_Module
  GC_PORT,     // struct SCM_Port
  GC_VECTOR,   // struct SCM_Vector
  GC_HASH,     // struct SCM_HashTable
  GC_ENV,      // struct SCM_Environment
  GC_STRING,   // struct SCM_String
  GC_SYMBOL,   // struct SCM_Symbol
  GC_NUMBER,   // struct SCM_Rational
  GC_PROMISE,  // struct SCM_Promise
  GC_MACRO,    // struct SCM_Macro
  GC_VARIABLE, // struct SCM_Variable
  GC_SMOB,     // struct SCM_Smob
  GC_ENV_NODE, // struct SCM_Environment::List -- one binding
  GC_TYPE_COUNT
};

// Mark stack type
using MarkStack = std::vector<GCBlock *>;

// Trace function pointer type.
// Given a live GCBlock and a MarkStack, the function should find all SCM*
// fields inside the object and call push_if_unmarked for each point that
// points to another GC-managed block.
using TraceFn = void (*)(GCBlock *, MarkStack *);

// Sweep function pointer type.
// Called when a block is about to be freed.  Frees any external resources
// (C++ heap allocations, mmap'd data, etc.) that the block owns.
using SweepFn = void (*)(GCBlock *);

// Array of trace/sweep functions indexed by TypeTag.
extern TraceFn trace_fns[GC_TYPE_COUNT];
extern SweepFn sweep_fns[GC_TYPE_COUNT];

// Magic constant written into every GCBlock header for conservative
// scan validation.  21 bits wide.
static const uint32_t GC_MAGIC = 0x1A3F5B;

// Size of the GCBlock header in bytes.
#define GC_HEADER_SIZE 16

// Convert a GCBlock pointer to the object data pointer right after it.
#define block_to_obj(b) ((void *)((char *)(b) + GC_HEADER_SIZE))

// Convert an object data pointer back to its GCBlock.
#define obj_to_block(p) ((GCBlock *)((char *)(p) - GC_HEADER_SIZE))

// Heap bounds globals are defined in gc.cc.
extern char *g_heap_start;
extern char *g_heap_end;

// Validate that a pointer looks like a real GCBlock inside the managed
// heap (range check, alignment check, magic check).
inline bool is_valid_block(const void *p) {
  return (const char *)p >= g_heap_start &&
         (const char *)p + sizeof(GCBlock) <= g_heap_end &&
         ((uintptr_t)p & (sizeof(GCBlock) - 1)) == 0 &&
         ((const GCBlock *)p)->gc_magic == GC_MAGIC;
}

// Validate an *object* pointer (the payload address, e.g. an SCM*), i.e. the
// pointer that block_to_obj() would have produced. This is the check to use
// before dereferencing a pointer that came out of a lookup and might be
// stale: environment variables can legitimately hold a null value, and a
// freed object's memory may since have been reused for something else.
//
// Note that this can only prove a pointer is *plausible*. It catches nulls,
// wild addresses, and pointers outside the heap, which is the common failure
// mode; it cannot detect a poisoned pointer that happens to land in a live
// block.
inline bool gc_is_heap_object(const void *obj) {
  if (!obj) {
    return false;
  }
  return is_valid_block((const char *)obj - GC_HEADER_SIZE);
}

// ---------------------------------------------------------------------------
// Root registration
// ---------------------------------------------------------------------------

struct RootRegistration {
  SCM **ptr;         // Pointer to a location that holds an SCM*
  const char *name;  // Human-readable name for debugging
};

// Maximum number of registered roots (static array to avoid heap dependency).
static const int MAX_ROOTS = 8192;

extern RootRegistration g_root_registry[MAX_ROOTS];
extern int g_num_roots;

// Register a root pointer that the GC must trace.
void gc_register_root(SCM **ptr, const char *name);

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

// Set the high-water mark for conservative C stack scanning.
// Call this from main() with the address of a local variable.
void gc_set_stack_top(void *marker);

// The symbol intern table keeps symbols alive independently of whether any
// Scheme object refers to them. It is reported to the collector explicitly
// rather than through gc_register_root(), because that registry marks only the
// single object at *ptr and stores a raw array address that would go stale
// when the table is resized.
void gc_set_symbol_intern(void *table, size_t capacity);
void gc_set_small_int_cache(void *table, size_t count);

// Initialise the GC subsystem (mmap initial heap, set threshold).
void gc_init();

// Allocate SIZE bytes of zero-initialised memory tagged with TAG.
// Returns a pointer to the object data area (after the GCBlock header).
void *gc_alloc(TypeTag tag, size_t size);

// Run a full mark-sweep cycle.
void run_gc();

// Scheme-callable (gc) function.  Returns scm_nil().
SCM *scm_gc();

// Push BLOCK onto STACK if it is not yet marked (also sets the mark bit).
// Called from trace functions and root scanning.
void push_if_unmarked(GCBlock *block, MarkStack *stack);
