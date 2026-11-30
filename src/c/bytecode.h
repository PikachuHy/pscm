#pragma once

// Bytecode compiler and virtual machine.
//
// Why this exists: the interpreter re-derives the same information on every
// evaluation -- which special form a list head names, where a variable lives,
// what shape a call has. Measured on a minimal counting loop, pscm spends
// ~394ns per iteration against Guile's 66ns, and every targeted optimisation
// inside the interpreter (allocation, GC, tracing, dispatch order, environment
// lookup) came out at zero. A prototype VM for the same loop ran it in 0.125s
// per 5M iterations against the interpreter's 1.97s, so compiling the shape of
// the code is where the remaining factor lives.
//
// Design constraints imposed by the rest of the runtime:
//
//  * `call/cc` snapshots the C stack with memcpy and replays it with longjmp
//    (see continuation.cc). The VM therefore keeps no interpreter state in C
//    locals across a call: frames live in an explicit array, and the VM loop
//    is a switch over an instruction pointer. A continuation capture inside
//    compiled code still works, because the C stack at that moment contains
//    only the VM loop.
//  * No C++ exceptions, and no destructor-bearing locals: same rule as the
//    interpreter (tools/check_cpp_subset.sh).
//  * Values stay `SCM*`. Boxing is not what this stage is trying to remove.
//
// This first stage compiles only the subset that can be verified in isolation:
// constants, local variable reads, `if`, `begin`, and the arithmetic
// comparison and addition/subtraction builtins. Anything else is *rejected*
// by the compiler rather than mis-compiled, and the caller falls back to the
// interpreter for that expression. That keeps the change safe to land: the VM
// only ever runs code the compiler has explicitly vouched for.

#include "pscm.h"

// Result of trying to compile a procedure body.
enum class BytecodeStatus {
  Ok,       // `code` holds a compiled program
  Unsupported,  // body uses something the compiler does not handle yet
  Failed,   // actually broke; treat as a runtime error
};

struct BytecodeFunction;

// Compile the body of `proc` (a lambda) to bytecode.
// Returns Ok and sets *out on success. On Unsupported, *out is null and the
// caller must fall back to interpreting the body.
BytecodeStatus bytecode_compile_procedure(SCM_Procedure *proc, BytecodeFunction **out);

// Compile a procedure if it is not compiled yet. Never fails loudly: a body
// the compiler cannot handle simply stays interpreted.
void pscm_try_compile(SCM_Procedure *proc);

// Execute a compiled function with its environment already bound (the caller
// has created and populated the frame, so argument binding stays in one place).
//
// Returns kBytecodeTooDeep when the call would exceed the VM's frame limit. The
// caller must then run the procedure through the interpreter instead: the
// interpreter copes with far deeper recursion, and limiting compiled code to
// shallower programs than interpreted ones would be a regression.
extern SCM *const kBytecodeTooDeep;
// PROC_ENV: the environment of the procedure being run, which a shared
// BytecodeFunction cannot name for itself.
SCM *bytecode_run(BytecodeFunction *fn, SCM_Environment *env, SCM_Environment *proc_env);

SCM_Environment *bytecode_proc_env_override(SCM_Procedure *proc);

// Print a compiled function to stderr. Test/debug aid.
void bytecode_dump(BytecodeFunction *fn);

// Statistics for tests/debugging.
struct BytecodeStats {
  long functions_compiled;
  long functions_rejected;
};
void bytecode_get_stats(BytecodeStats *out);
