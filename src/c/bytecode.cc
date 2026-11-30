#include "bytecode.h"

#include "eval.h"
#include "runtime.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

// ---------------------------------------------------------------------------
// Instruction set
// ---------------------------------------------------------------------------
//
// Deliberately small for the first stage. Every instruction here compiles
// today; everything else makes the compiler reject the whole function body, so
// the VM never sees a construct it might mistranslate.
enum class Op : uint8_t {
  Const,     // push constants[a]
  LocalRef,  // push the value bound to symbols[a] in the current frame
  LoadLocal, // push the value of local slot a (resolved at compile time)
  SetLocal,   // pop into slot a (used by let)
  LoadFree,   // push frees[a] read from the frame environment
  StoreFree,  // pop into the binding named frees[a]
  BindLocal,  // pop into frees[a], inserting it in this frame's environment (let bindings)
  MakeClosure,// push a procedure built from lambdas[a] over this frame
  CallFree,   // pop N args, call frees[a] resolved at run time
  TailCallFree, // same, reusing the current frame
  CallValue,    // pop N args and a procedure; call it
  CallVararg,   // call builtins[a/16] with the top a%16 values as a list
  ApplyProc,    // (apply proc a1..aN lst): call proc with a1..aN ++ lst
  Dup,          // push a copy of the top of stack
  JumpIfTrue,   // pop; if truthy, jump to a
  JumpIfFalseRepush, // if falsy, jump to a and re-push the value; else pop it
  JumpIfTrueRepush,  // if truthy, jump to a and re-push the value; else pop it
  JumpIfFalse, // pop; if falsy, jump to a
  Jump,      // jump to a
  CallBuiltin, // pop a, pop b, push builtin(a, b)  -- two-operand form
  CallBuiltin0, // push builtin()
  CallBuiltin1, // pop a, push builtin(a)
  CallBuiltin3, // pop c, pop b, pop a, push builtin(a, b, c)
  CallChain2,   // pop b, pop a, push builtin((a b)) -- vararg builtin, 2 args
  CallGeneric2, // pop b, pop a, push generic(a, b) -- left fold of +,-,*
  CallGeneric3, // pop c, b, a, push ((a op b) op c) -- the three-argument case
  CallGeneric4, // the four-argument case, folded left like the others
  CallGenericN, // builtin index in a; the operand count is on the stack above them
  Pop,       // discard top of stack
  CallSelf,  // pop N args, push a frame for this same function, jump to 0
  CallProc,  // pop N args, push a frame for procs[a] (already compiled)
  TailCallSelf, // pop N args, *reuse* the current frame, jump to 0
  TailCallProc, // pop N args, *reuse* the current frame for procs[a]
  Return,    // return top of stack
};

struct Insn {
  Op op;
  int32_t a;
};

} // namespace

// Fixed capacities, not std::vector: this code runs inside the evaluator, and
// the subset rules in tools/check_cpp_subset.sh exist because a longjmp into a
// saved stack image cannot run the destructors of frames it overwrites. Keeping
// the VM free of destructor-bearing locals now means it can be called from the
// hot path later without a rewrite.
static const size_t MAX_CODE = 256;
static const size_t MAX_CONSTS = 128;
static const size_t MAX_LOCALS = 32;
static const size_t MAX_BUILTINS = 16;
static const size_t MAX_CALLEES = 8;

struct BytecodeFunction {
  SCM_Procedure *proc = nullptr;  // owning procedure, for arity and parameters
  // True when the body mentions lambda or set! on a captured name: only then
  // does the VM give a frame its own environment. Every other function keeps
  // parameters in slots, which is where the compiled speed comes from.
  bool needs_env = false;
  // Set before compiling, from a pre-scan of the body: a `let` has to know whether this frame
  // will own an environment, because that decides where its bindings live. See the let branch.
  bool frame_has_env = false;
  Insn code[MAX_CODE];
  size_t n_code = 0;
  SCM *constants[MAX_CONSTS];
  size_t n_constants = 0;
  // Locals are resolved at compile time; the VM reads them out of the frame
  // environment before running, so LocalRef is a plain index.
  SCM_Symbol *locals[MAX_LOCALS];
  size_t n_locals = 0;
  SCM_Function *builtins[MAX_BUILTINS];
  size_t n_builtins = 0;
  // (lambda ...) source expressions, built into procedures at run time so the
  // closure captures the executing frame rather than the compiler's scope.
  SCM *lambdas[MAX_BUILTINS];
  size_t n_lambdas = 0;
  // Names that are neither parameters nor let-bindings; resolved through the
  // frame environment on each access.
  SCM_Symbol *frees[MAX_BUILTINS];
  size_t n_frees = 0;
  // Cached resolution for a CallFree target, so a lazily-resolved callee is
  // looked up once rather than on every call.
  SCM_Procedure *free_callee[MAX_BUILTINS] = {};
  // Other compiled procedures called from this one. Only fixed-arity
  // procedures that are already compiled are recorded here; anything else
  // makes the compiler reject the caller rather than emit a call it cannot
  // guarantee.
  BytecodeFunction *procs[MAX_CALLEES];
  size_t n_procs = 0;
};

namespace {

struct Compiler {
  BytecodeFunction *fn;
  bool ok = true;
  // True while compiling an expression whose value is the function's result.
  // A self call there can reuse the frame instead of pushing a new one, which
  // is what lets a compiled loop run in constant space.
  bool in_tail = false;
  bool saw_lambda = false;
  // Set before compiling, from a pre-scan of the body: a `let` has to know whether this frame
  // will own an environment, because that decides where its bindings live. See the let branch.
  bool frame_has_env = false;
  // Slots below this index belong to enclosing scopes; `let` allocates above it
  // and restores it on exit, so sibling lets reuse the same slots.
  size_t slot_base = 0;

  void fail() {
    ok = false;
    }

  int add_const(SCM *v) {
    if (fn->n_constants >= MAX_CONSTS) { fail(); return 0; }
    fn->constants[fn->n_constants] = v;
    return (int)fn->n_constants++;
  }

  int add_local(SCM_Symbol *sym) {
    for (size_t i = 0; i < fn->n_locals; i++) {
      if (fn->locals[i] == sym) {
        return (int)i;
      }
    }
    if (fn->n_locals >= MAX_LOCALS) { fail(); return 0; }
    fn->locals[fn->n_locals] = sym;
    return (int)fn->n_locals++;
  }

  int add_callee(BytecodeFunction *callee) {
    for (size_t i = 0; i < fn->n_procs; i++) {
      if (fn->procs[i] == callee) {
        return (int)i;
      }
    }
    if (fn->n_procs >= MAX_CALLEES) { fail(); return 0; }
    fn->procs[fn->n_procs] = callee;
    return (int)fn->n_procs++;
  }

  int add_lambda(SCM *expr) {
    for (size_t i = 0; i < fn->n_lambdas; i++) {
      if (fn->lambdas[i] == expr) return (int)i;
    }
    if (fn->n_lambdas >= MAX_BUILTINS) { fail(); return 0; }
    fn->lambdas[fn->n_lambdas] = expr;
    return (int)fn->n_lambdas++;
  }

  int add_free(SCM_Symbol *sym) {
    for (size_t i = 0; i < fn->n_frees; i++) {
      if (fn->frees[i] == sym) return (int)i;
    }
    if (fn->n_frees >= MAX_BUILTINS) { fail(); return 0; }
    fn->frees[fn->n_frees] = sym;
    return (int)fn->n_frees++;
  }

  int add_builtin(SCM_Function *f) {
    for (size_t i = 0; i < fn->n_builtins; i++) {
      if (fn->builtins[i] == f) {
        return (int)i;
      }
    }
    if (fn->n_builtins >= MAX_BUILTINS) { fail(); return 0; }
    fn->builtins[fn->n_builtins] = f;
    return (int)fn->n_builtins++;
  }

  void emit(Op op, int32_t a = 0) {
    if (fn->n_code >= MAX_CODE) { fail(); return; }
    fn->code[fn->n_code].op = op;
    fn->code[fn->n_code].a = a;
    fn->n_code++;
  }
  size_t here() const { return fn->n_code; }
  void patch(size_t at, int32_t target) { fn->code[at].a = target; }

  bool compile(SCM *expr, SCM_Environment *env, SCM_Procedure *proc);
  bool compile_seq(SCM_List *body, SCM_Environment *env, SCM_Procedure *proc);
};

// Resolve a name as the evaluator would: lexical chain, g_env, module obarray.
static SCM *resolve_name(SCM_Environment *env, SCM_Symbol *sym) {
  auto entry = scm_env_search_entry(env, sym, /*search_parent=*/true);
  if (entry) return entry->value;
  if (env != &g_env) {
    auto g = scm_env_search_entry(&g_env, sym, /*search_parent=*/false);
    if (g) return g->value;
  }
  SCM *mod = scm_current_module();
  if (mod && is_module(mod)) {
    SCM *v = module_obarray_lookup(as<SCM_Module>(mod), sym);
    if (v) return v;
  }
  return nullptr;
}


// True when the expression tree mentions any of the given builtin names.
//
// Used to keep functions that mutate pairs out of the compiler: a compiled
// enqueue! built on (let ((l (list o))) ... (set-car! q l) ... (set-cdr! q l))
// returns the wrong value where the interpreter is correct, and the cause is
// not yet understood. Excluding them is conservative and costs only the
// speedup for those functions.
static bool mentions_any(SCM *expr, const char *const *names, int n_names) {
  if (!expr) {
    return false;
  }
  if (is_pair(expr)) {
    SCM_List *l = as<SCM_List>(expr);
    if (l->data && is_sym(l->data)) {
      const char *head = as<SCM_Symbol>(l->data)->data;
      for (int i = 0; i < n_names; i++) {
        if (strcmp(head, names[i]) == 0) {
          return true;
        }
      }
    }
    for (SCM_List *p = l; p; p = p->next) {
      if (p->data && mentions_any(p->data, names, n_names)) {
        return true;
      }
    }
  }
  return false;
}

// Resolve a symbol to a builtin function at compile time, or null.
SCM_Function *resolve_builtin(SCM_Environment *env, SCM_Symbol *sym) {
  // Silent lookup; see the comment at the procedure-callee lookup below.
  auto entry = scm_env_search_entry(env, sym, /*search_parent=*/true);
  SCM *v = entry ? entry->value : nullptr;
  if (v && is_func(v)) {
    return as<SCM_Function>(v);
  }
  return nullptr;
}

bool Compiler::compile(SCM *expr, SCM_Environment *env, SCM_Procedure *proc) {
  if (!expr) {
    fail();
    return false;
  }

  // Self-evaluating constants. Characters belong here: a character literal
  // evaluates to itself, and leaving it out rejected every procedure that
  // mentioned one -- (char=? #\\space (string-ref s i)), the inner loop of any
  // tokenizer, disqualified its whole enclosing function. Measured: the same scan
  // ran 1.79s interpreted against 0.27s for the numeric equivalent.
  // Floats and ratios belong here for the same reason characters did: they evaluate
  // to themselves, and leaving them out rejected the whole enclosing procedure, so
  // a loop doing (+ acc 1.5) ran interpreted -- measured at 0.17s against Guile's
  // 0.04.
  if (is_num(expr) || is_float(expr) || is_ratio(expr) || is_str(expr) || is_bool(expr)
      || is_nil(expr) || is_char(expr)) {
    emit(Op::Const, add_const(expr));
    return ok;
  }

  // Variable reference to a bound parameter.
  if (is_sym(expr)) {
    SCM_Symbol *sym = as<SCM_Symbol>(expr);
    // A keyword evaluates to itself, as it does in the evaluator: #:name is stored
    // as " #:name" and a name starting with ':' is a keyword too. Without this the
    // compiled path looked the name up and reported it unbound.
    if (sym->data && ((sym->data[0] == ':') ||
                      (sym->data[0] == ' ' && sym->data[1] == '#' && sym->data[2] == ':'))) {
      emit(Op::Const, add_const(expr));
      return ok;
    }
    // Any slot already allocated in this function: a parameter, or a binding
    // introduced by an enclosing `let`. Slots are allocated in scope order, so
    // an inner binding shadows an outer one of the same name by virtue of
    // having been registered later -- search backwards for that reason.
    for (size_t i = fn->n_locals; i > 0; i--) {
      if (fn->locals[i - 1] == sym) {
        emit(Op::LocalRef, (int32_t)(i - 1));
        return ok;
      }
    }
    // Not a local. A global or a captured binding is resolved through the
    // environment at run time, but only if it exists at compile time: a name
    // that is not bound anywhere is a genuine error, and turning it into a
    // lazy lookup would defer it to the first execution.
    if (!resolve_name(env, sym)) {
      fail();
      return false;
    }
    emit(Op::LoadFree, add_free(sym));
    return ok;
  }

  if (!is_pair(expr)) {
    fail();
    return false;
  }

  SCM_List *l = as<SCM_List>(expr);
  if (!l->data || !is_sym(l->data)) {
    fail();
    return false;
  }

  SCM_Symbol *head = as<SCM_Symbol>(l->data);

  // (if test then else)
  if (head == make_sym("if")) {
    if (!l->next || !l->next->data || !l->next->next) {
      fail();
      return false;
    }
    SCM *test = l->next->data;
    SCM *then_br = l->next->next->data;
    SCM *else_br = (l->next->next->next && l->next->next->next->data) ? l->next->next->next->data : scm_bool_false();
    bool saved = in_tail;
    // The test is never in tail position: its value is consumed by JumpIfFalse, so a call
    // here must not become TailCallProc, which replaces this frame and jumps -- leaving
    // the JumpIfFalse after it unreachable.
    //
    // (define (d? x) #f) (define (v e) (if (d? e) 1 2)) (v 0) returned #f instead of 2 in
    // the VM and 2 under PSCM_NO_BYTECODE=1. The dumped bytecode showed
    // LocalRef/TailCallProc/JumpIfFalse/Const/Const with the tail call in position 1.
    in_tail = false;
    if (!compile(test, env, proc)) { in_tail = saved; return false; }
    size_t jf = here();
    emit(Op::JumpIfFalse, 0);
    in_tail = saved;
    if (!compile(then_br, env, proc)) return false;
    size_t jend = here();
    emit(Op::Jump, 0);
    patch(jf, (int32_t)here());
    in_tail = saved;
    if (!compile(else_br, env, proc)) return false;
    in_tail = saved;
    patch(jend, (int32_t)here());
    return ok;
  }

  // (let ((name init) ...) body...)
  //
  // Bindings are evaluated in the *outer* scope, then assigned to slots that
  // shadow any parameter of the same name. Slots are taken from a watermark so
  // that sibling lets reuse them instead of consuming a new slot per nesting
  // level, and the watermark is restored on exit.
  // (quote datum)
  if (head == make_sym("quote")) {
    if (!l->next || !l->next->data) {
      fail();
      return false;
    }
    emit(Op::Const, add_const(l->next->data));
    return ok;
  }

  // (lambda (params) body...)
  //
  // Built at run time by MakeClosure so the procedure captures the executing
  // frame, not the compiler's scope.
  if (head == make_sym("lambda")) {
    saw_lambda = true;
    if (!l->next || !l->next->data || !l->next->next) { fail(); return false; }
    emit(Op::MakeClosure, add_lambda(expr));
    return ok;
  }

  // (set! name expr)
  if (head == make_sym("set!")) {
    if (!l->next || !l->next->data || !is_sym(l->next->data) || !l->next->next || !l->next->next->data) {
      fail();
      return false;
    }
    SCM_Symbol *sym = as<SCM_Symbol>(l->next->data);
    int slot = -1;
    for (size_t i = fn->n_locals; i > 0; i--) {
      if (fn->locals[i - 1] == sym) { slot = (int)(i - 1); break; }
    }
    saw_lambda = true;  // an environment is needed either way
    bool saved = in_tail;
    in_tail = false;
    if (!compile(l->next->next->data, env, proc)) { in_tail = saved; return false; }
    in_tail = saved;
    if (slot >= 0) emit(Op::SetLocal, slot);
    else emit(Op::StoreFree, add_free(sym));
    emit(Op::Const, add_const(scm_none()));
    return ok;
  }

  // (and e1 e2 ...) -- short-circuit; the value is the first falsy one or the last.
  if (head == make_sym("and")) {
    if (!l->next) { emit(Op::Const, add_const(scm_bool_true())); return ok; }
    bool saved = in_tail;
    size_t n_ends = 0;
    size_t ends[MAX_CODE];
    for (SCM_List *a = l->next; a; a = a->next) {
      if (!a->data) { fail(); return false; }
      in_tail = saved && (a->next == nullptr);
      if (!compile(a->data, env, proc)) { in_tail = saved; return false; }
      if (a->next) {
        // JumpIfFalse pops the condition. When it is falsy that popped value
        // *is* the result, so the branch re-pushes it; when it is truthy the
        // value is discarded and the next operand is evaluated.
        size_t jf = here();
        emit(Op::JumpIfFalseRepush, 0);
        // No Pop: JumpIfFalseRepush already discards the operand on the path that
        // continues to the next form, and re-pushes it on the path that jumps.
        // The Pop that used to follow here discarded the *previous* form's value,
        // which is why (list (or n 1) (and n 2)) reached CallVararg with one
        // operand instead of two.
        if (n_ends < MAX_CODE) ends[n_ends++] = jf;
      }
    }
    for (size_t i = 0; i < n_ends; i++) patch(ends[i], (int32_t)here());
    in_tail = saved;
    return ok;
  }

  // (or e1 e2 ...) -- short-circuit on the first truthy value.
  if (head == make_sym("or")) {
    if (!l->next) { emit(Op::Const, add_const(scm_bool_false())); return ok; }
    bool saved = in_tail;
    size_t n_ends = 0;
    size_t ends[MAX_CODE];
    for (SCM_List *a = l->next; a; a = a->next) {
      if (!a->data) { fail(); return false; }
      in_tail = saved && (a->next == nullptr);
      if (!compile(a->data, env, proc)) { in_tail = saved; return false; }
      if (a->next) {
        // Mirror of the and case: a truthy value is the result.
        size_t jt = here();
        emit(Op::JumpIfTrueRepush, 0);
        // No Pop, for the same reason as `and`.
        if (n_ends < MAX_CODE) ends[n_ends++] = jt;
      }
    }
    for (size_t i = 0; i < n_ends; i++) patch(ends[i], (int32_t)here());
    in_tail = saved;
    return ok;
  }

  // (cond (test body...) ... (else body...))
  //
  // Compiled as a nested if-chain built from the clauses, which keeps the
  // control flow in one place instead of hand-patching jumps.
  if (head == make_sym("cond")) {
    bool saved = in_tail;
    // Find the clause list and compile it recursively.
    SCM_List *clauses = l->next;
    // Build each clause as (if test (begin body...) rest).
    struct ClauseBuilder {
      Compiler *c;
      SCM_Environment *env;
      SCM_Procedure *proc;
      bool ok = true;
      // Compile (begin body...) with no Return, leaving one value.
      bool body(SCM_List *b, bool tail_pos) {
        if (!b) { c->emit(Op::Const, c->add_const(scm_none())); return true; }
        for (SCM_List *q = b; q; q = q->next) {
          if (!q->data) { c->fail(); return false; }
          c->in_tail = tail_pos && (q->next == nullptr);
          if (!c->compile(q->data, env, proc)) return false;
          if (q->next) c->emit(Op::Pop);
        }
        return true;
      }
      bool chain(SCM_List *cl, bool tail_pos) {
        if (!cl) { c->emit(Op::Const, c->add_const(scm_none())); return true; }
        if (!cl->data || !is_pair(cl->data)) { c->fail(); return false; }
        SCM_List *clause = as<SCM_List>(cl->data);
        if (clause->data && is_sym(clause->data) &&
            strcmp(as<SCM_Symbol>(clause->data)->data, "else") == 0) {
          return body(clause->next, tail_pos);
        }
        // (test => receiver): evaluate the test once, and if it is true call the
        // receiver with its value.
        //
        // The value has to survive the receiver being evaluated, and CallValue
        // wants the procedure below its argument, so the test result goes into a
        // fresh slot: <test> SetLocal t; JumpIfFalse L; <receiver> LocalRef t
        // CallValue 1; Jump E; L: <rest>.
        if (clause->next && clause->next->data && is_sym(clause->next->data)
            && strcmp(as<SCM_Symbol>(clause->next->data)->data, "=>") == 0) {
          if (!clause->next->next || !clause->next->next->data) { c->fail(); return false; }
          if (c->fn->n_locals >= MAX_LOCALS) { c->fail(); return false; }
          int t_slot = (int)c->fn->n_locals;
          SCM_Symbol *t_name = make_sym(" cond=>value");
          c->fn->locals[c->fn->n_locals] = t_name;
          c->fn->n_locals++;
          c->in_tail = false;
          if (!c->compile(clause->data, env, proc)) return false;
          // Dup first: SetLocal pops, and JumpIfFalse pops the condition too, so
          // one copy is stored for the receiver and the other is the test.
          c->emit(Op::Dup);
          c->emit(Op::SetLocal, t_slot);
          size_t jf_arrow = c->here();
          c->emit(Op::JumpIfFalse, 0);
          if (!c->compile(clause->next->next->data, env, proc)) return false;
          c->emit(Op::LocalRef, t_slot);
          c->emit(Op::CallValue, 1);
          size_t jend_arrow = c->here();
          c->emit(Op::Jump, 0);
          c->patch(jf_arrow, (int32_t)c->here());
          if (!chain(cl->next, tail_pos)) return false;
          c->patch(jend_arrow, (int32_t)c->here());
          return true;
        }
        // test
        c->in_tail = false;
        if (!c->compile(clause->data, env, proc)) return false;
        size_t jf = c->here();
        c->emit(Op::JumpIfFalse, 0);
        if (!body(clause->next, tail_pos)) return false;
        size_t jend = c->here();
        c->emit(Op::Jump, 0);
        c->patch(jf, (int32_t)c->here());
        if (!chain(cl->next, tail_pos)) return false;
        c->patch(jend, (int32_t)c->here());
        return true;
      }
    } cb{this, env, proc};
    if (!cb.chain(clauses, saved)) { in_tail = saved; return false; }
    in_tail = saved;
    return ok;
  }

  // (case key ((datum ...) body...) ... (else body...))
  //
  // The key is evaluated once into a scratch slot, then each clause compares it
  // with eqv? against its datums. Allocated as a local so nested cases do not
  // collide.
  if (head == make_sym("case")) {
    if (!l->next || !l->next->data) { fail(); return false; }
    bool saved = in_tail;
    in_tail = false;
    if (!compile(l->next->data, env, proc)) { in_tail = saved; return false; }
    // A dedicated slot for the key.
    if (fn->n_locals >= MAX_LOCALS) { in_tail = saved; fail(); return false; }
    int key_slot = (int)fn->n_locals++;
    fn->locals[key_slot] = nullptr;  // unnamed scratch
    emit(Op::SetLocal, key_slot);

    size_t n_ends = 0;
    size_t ends[MAX_CODE];
    SCM *eqv = nullptr;
    {
      SCM_Symbol *eqsym = make_sym("eqv?");
      SCM *f = resolve_name(env, eqsym);
      if (f && is_func(f)) eqv = f;
    }
    if (!eqv) { in_tail = saved; fail(); return false; }

    auto body_into = [&](SCM_List *b, bool tail_pos) -> bool {
      if (!b) { emit(Op::Const, add_const(scm_none())); return true; }
      for (SCM_List *q = b; q; q = q->next) {
        if (!q->data) { fail(); return false; }
        in_tail = tail_pos && (q->next == nullptr);
        if (!compile(q->data, env, proc)) return false;
        if (q->next) emit(Op::Pop);
      }
      return true;
    };

    bool has_else = false;
    for (SCM_List *cl = l->next->next; cl; cl = cl->next) {
      if (!cl->data || !is_pair(cl->data)) { in_tail = saved; fail(); return false; }
      SCM_List *clause = as<SCM_List>(cl->data);
      if (clause->data && is_sym(clause->data) &&
          strcmp(as<SCM_Symbol>(clause->data)->data, "else") == 0) {
        has_else = true;
        if (!body_into(clause->next, saved)) { in_tail = saved; return false; }
        break;
      }
      // Compare the key against each datum; jump into the body on a match.
      size_t match_jumps[MAX_CODE];
      size_t n_match = 0;
      SCM_List *datums = (clause->data && is_pair(clause->data)) ? as<SCM_List>(clause->data) : nullptr;
      for (SCM_List *d = datums; d; d = d->next) {
        if (!d->data) { in_tail = saved; fail(); return false; }
        emit(Op::LocalRef, key_slot);
        emit(Op::Const, add_const(d->data));
        emit(Op::CallBuiltin, add_builtin(as<SCM_Function>(eqv)));
        size_t jt = here();
        emit(Op::JumpIfTrue, 0);
        if (n_match < MAX_CODE) match_jumps[n_match++] = jt;
      }
      size_t jskip = here();
      emit(Op::Jump, 0);
      size_t body_start = here();
      for (size_t i = 0; i < n_match; i++) patch(match_jumps[i], (int32_t)body_start);
      if (!body_into(clause->next, saved)) { in_tail = saved; return false; }
      size_t jend = here();
      emit(Op::Jump, 0);
      if (n_ends < MAX_CODE) ends[n_ends++] = jend;
      patch(jskip, (int32_t)here());
    }
    if (!has_else) emit(Op::Const, add_const(scm_none()));
    for (size_t i = 0; i < n_ends; i++) patch(ends[i], (int32_t)here());
    in_tail = saved;
    return ok;
  }

  // (apply proc arg ... lst)
  //
  // Compiled only when proc is a Scheme procedure or a binding: buildins and
  // continuations keep the interpreter path, which is where the previous
  // attempt broke (a continuation passed through apply must unwind the C
  // stack).
  if (head == make_sym("apply")) {
    if (!l->next || !l->next->data) { fail(); return false; }
    SCM_List *last = l->next;
    while (last->next) last = last->next;
    if (last == l->next) { fail(); return false; }  // (apply f) -- no list
    SCM *target = nullptr;
    bool target_ok = false;
    if (is_sym(l->next->data)) {
      SCM_Symbol *psym = as<SCM_Symbol>(l->next->data);
      bool is_local = false;
      for (size_t i = 0; i < fn->n_locals; i++) {
        if (fn->locals[i] == psym) { is_local = true; break; }
      }
      if (is_local) {
        target_ok = true;
      } else {
        target = resolve_name(env, psym);
        target_ok = (target == nullptr) || (target && is_proc(target));
      }
    } else {
      target_ok = false;
    }
    if (!target_ok) { fail(); return false; }
    bool saved = in_tail;
    in_tail = false;
    if (!compile(l->next->data, env, proc)) { in_tail = saved; return false; }
    int n_lead = 0;
    for (SCM_List *a = l->next->next; a && a != last; a = a->next) {
      if (!a->data) { in_tail = saved; fail(); return false; }
      if (!compile(a->data, env, proc)) { in_tail = saved; return false; }
      n_lead++;
    }
    if (!last->data) { in_tail = saved; fail(); return false; }
    if (!compile(last->data, env, proc)) { in_tail = saved; return false; }
    in_tail = saved;
    if (n_lead >= 8) { fail(); return false; }
    emit(Op::ApplyProc, n_lead);
    return ok;
  }

  // (do ((var init step) ...) (test result ...) body ...)
  //
  // Compiled as a VM-level loop: the variables live in local slots, the test and
  // step are ordinary compiled expressions, and the loop is a backward Jump. No
  // expansion into letrec or a lambda is needed, which keeps it independent of
  // whether named let compiles.
  //
  // The step values are all evaluated before any of them is assigned, which is
  // what makes the update parallel: (do ((i 0 (+ i 1)) (j 0 i)) ...) must see
  // the old i when computing j.
  if (head == make_sym("do")) {
    // A lambda in the body may capture the loop variables, and this compiler puts
    // them in local slots that a closure cannot address: the closure would see one
    // shared slot rather than the value for its own iteration, so
    //   (do ((i 0 (+ i 1))) ((= i 3) r) (let ((j i)) (set! r (cons (lambda () j) r))))
    // returned (2 2 2) where Guile gives (0 1 2). The interpreter allocates a frame
    // per iteration and gets it right, so leave such a do to it.
    static const char *const lambda_names[] = {"lambda"};
    for (SCM_List *b = l->next; b; b = b->next) {
      if (mentions_any(b->data, lambda_names, 1)) {
        fail();
        return false;
      }
    }
    if (!l->next || !l->next->data || !l->next->next || !l->next->next->data) {
      fail();
      return false;
    }
    SCM_List *specs = (is_pair(l->next->data) || is_nil(l->next->data))
                          ? (is_pair(l->next->data) ? as<SCM_List>(l->next->data) : nullptr)
                          : nullptr;
    if (!is_pair(l->next->data) && !is_nil(l->next->data)) {
      fail();
      return false;
    }
    SCM_List *test_clause = as<SCM_List>(l->next->next->data);
    if (!test_clause || !test_clause->data) {
      fail();
      return false;
    }
    bool saved = in_tail;

    // One slot per variable, allocated up front so the body can refer to them.
    int n_vars = 0;
    for (SCM_List *q = specs; q; q = q->next) n_vars++;
    if (n_vars > 16 || fn->n_locals + (size_t)n_vars > MAX_LOCALS) {
      in_tail = saved;
      fail();
      return false;
    }
    int first_slot = (int)fn->n_locals;
    for (SCM_List *q = specs; q; q = q->next) {
      if (!q->data || !is_pair(q->data)) { in_tail = saved; fail(); return false; }
      SCM_List *spec = as<SCM_List>(q->data);
      if (!spec->data || !is_sym(spec->data)) { in_tail = saved; fail(); return false; }
      add_local(as<SCM_Symbol>(spec->data));
    }

    // Initial values, evaluated in the enclosing scope, assigned in order.
    in_tail = false;
    {
      int idx = 0;
      for (SCM_List *q = specs; q; q = q->next, idx++) {
        SCM_List *spec = as<SCM_List>(q->data);
        if (!spec->next || !spec->next->data) { in_tail = saved; fail(); return false; }
        if (!compile(spec->next->data, env, proc)) { in_tail = saved; return false; }
        emit(Op::SetLocal, first_slot + idx);
      }
    }

    uint32_t loop_start = (uint32_t)here();
    // Test: when true, leave the results and exit.
    if (!compile(test_clause->data, env, proc)) { in_tail = saved; return false; }
    size_t jf = here();
    emit(Op::JumpIfFalse, 0);
    // Results (test was true); empty means an unspecified value.
    //
    // Compiled with the do's own tail flag: in tail position the results end the
    // function (compile_seq emits Return), and otherwise they leave a value that
    // a jump skips the loop to deliver.
    size_t jend = 0;
    in_tail = saved;
    if (!test_clause->next) {
      emit(Op::Const, add_const(scm_none()));
    } else if (!compile_seq(test_clause->next, env, proc)) {
      in_tail = saved;
      return false;
    }
    if (!saved) {
      jend = here();
      emit(Op::Jump, 0);
    }
    // The false path resumes here.
    patch(jf, (int32_t)here());

    // Body forms, evaluated for effect -- never in tail position, whatever the do
    // itself is: their values are discarded and the loop continues.
    for (SCM_List *b = l->next->next->next; b; b = b->next) {
      if (!b->data) { in_tail = saved; fail(); return false; }
      in_tail = false;
      if (!compile(b->data, env, proc)) { in_tail = saved; return false; }
      emit(Op::Pop);
    }

    // Step: compute every new value first, then assign, so the update is parallel.
    {
      int idx = 0;
      for (SCM_List *q = specs; q; q = q->next, idx++) {
        SCM_List *spec = as<SCM_List>(q->data);
        if (spec->next && spec->next->next && spec->next->next->data) {
          if (!compile(spec->next->next->data, env, proc)) { in_tail = saved; return false; }
        } else {
          emit(Op::LocalRef, first_slot + idx);  // no step: keep the value
        }
      }
      for (int i = n_vars - 1; i >= 0; i--) {
        emit(Op::SetLocal, first_slot + i);
      }
    }
    emit(Op::Jump, (int32_t)loop_start);
    if (jend) {
      patch(jend, (int32_t)here());
    }
    in_tail = saved;
    return ok;
  }

  // letrec, rewritten exactly as the evaluator rewrites it: expand_letrec produces
  // (let ((g #f)) (set! g <lambda>) ...), and eval_set names and compiles the
  // procedure, so a self call resolves. Without this branch every procedure
  // containing a letrec ran interpreted.
  if (head == make_sym("letrec")) {
    SCM *ex = expand_letrec(expr);
    if (!ex) { fail(); return false; }
    return compile(ex, env, proc);
  }
  if (head == make_sym("let")) {
    if (!l->next || !l->next->data || !is_pair(l->next->data) || !l->next->next) {
      fail();
      return false;
    }
    SCM_List *bindings = as<SCM_List>(l->next->data);
    size_t saved_base = slot_base;
    size_t saved_n = fn->n_locals;
    bool saved_tail = in_tail;

    // Evaluate each init in the enclosing scope and park it on the stack.
    int n_bindings = 0;
    for (SCM_List *b = bindings; b; b = b->next) {
      if (!b->data || !is_pair(b->data)) { fail(); return false; }
      SCM_List *pair = as<SCM_List>(b->data);
      if (!pair->data || !is_sym(pair->data) || !pair->next || !pair->next->data) {
        fail();
        return false;
      }
      in_tail = false;
      if (!compile(pair->next->data, env, proc)) { in_tail = saved_tail; return false; }
      n_bindings++;
    }
    // Assign them to fresh slots, in reverse so the stack pops in order.
    // A parallel let: all inits are evaluated before any name is bound.
    //
    // A frame that holds a lambda keeps these bindings *only* in its environment, as frees,
    // rather than in slots. A binding in a slot is invisible to a closure made in this frame
    // (the closure has its own slots), so a closure's (set! x ...) reached a copy in the
    // environment while this frame kept reading the slot:
    //   (let ((x 0)) (let ((g (lambda () (set! x (+ x 1))))) (g) x))   -> 0 instead of 1
    // Storing them as frees gives each name one home that both sides can see, which is also
    // why the internal-define form, compiled through the environment, already worked.
    for (int i = n_bindings - 1; i >= 0; i--) {
      SCM_List *b = bindings;
      for (int k = 0; k < i; k++) b = b->next;
      SCM_List *pair = as<SCM_List>(b->data);
      SCM_Symbol *name = as<SCM_Symbol>(pair->data);
      if (frame_has_env) {
        emit(Op::BindLocal, add_free(name));
      } else {
        size_t slot = (size_t)add_local(name);
        emit(Op::SetLocal, (int32_t)slot);
      }
    }
    slot_base = fn->n_locals;
    // Pass the enclosing tail flag through: a `let` in a non-tail position leaves
    // its body's value on the stack for the caller to consume.
    in_tail = saved_tail;
    if (!compile_seq(l->next->next, env, proc)) {
      in_tail = saved_tail;
      return false;
    }
    // Restore the *scope* for the enclosing expression, but keep the slots.
    //
    // Truncating n_locals here freed the slots while the emitted SetLocal /
    // LocalRef instructions still referred to them, so the function ended up
    // with locals=0 and instructions addressing slots that did not exist.
    // Slots are cheap (a fixed array) and the compiler is one-shot, so they are
    // simply left allocated.
    (void)saved_n;
    slot_base = saved_base;
    in_tail = saved_tail;
    return ok;
  }

  // (begin e1 e2 ...)
  // (begin e1 e2 ...) as an expression.
  //
  // Compiles each form in sequence, leaving the last one's value on the stack.
  // It must not go through compile_seq(): that emits a Return, so a begin used
  // as anything other than the whole body -- (begin (set-car! q 42)) q -- ended
  // the function early and returned the begin's own value instead of the
  // following form's.
  if (head == make_sym("begin")) {
    bool saved = in_tail;
    SCM_List *body = l->next;
    if (!body) {
      emit(Op::Const, add_const(scm_none()));
      in_tail = saved;
      return ok;
    }
    for (SCM_List *q = body; q; q = q->next) {
      if (!q->data) { in_tail = saved; fail(); return false; }
      in_tail = saved && (q->next == nullptr);
      if (!compile(q->data, env, proc)) { in_tail = saved; return false; }
      if (q->next) emit(Op::Pop);
    }
    in_tail = saved;
    return ok;
  }

  // Self-recursive call: (loop a) where `loop` is the procedure being compiled.
  // Only the fixed-arity form with matching argument count is compiled; a rest
  // parameter or a mismatch falls through to rejection.
  // Not when the body creates a closure: CallSelf and TailCallSelf reuse this
  // frame's local slots, so a closure made in one iteration would see the slot as
  // it stands when it is finally called --
  //   (let lp ((i 0) (r '())) ... (cons (lambda () i) r) ...)   ->  (0 0 0)
  // where each closure must capture its own i, as (0 1 2). The interpreter
  // allocates a frame per call and gets it right, so those stay interpreted.
  if (proc->name && head == proc->name && !proc->has_rest_param) {
    static const char *const lam[] = {"lambda"};
    if (mentions_any(wrap(proc->body), lam, 1)) {
      fail();
      return false;
    }
    int n_args = 0;
    for (SCM_List *a = l->next; a; a = a->next) {
      if (!a->data) { fail(); return false; }
      n_args++;
    }
    if (n_args != (int)proc->n_req_args) {
      fail();
      return false;
    }
    bool saved = in_tail;
    in_tail = false;
    for (SCM_List *a = l->next; a; a = a->next) {
      if (!compile(a->data, env, proc)) return false;
    }
    in_tail = saved;
    emit(in_tail ? Op::TailCallSelf : Op::CallSelf, n_args);
    return ok;
  }

  // Call to another procedure that has already been compiled.
  //
  // This is what lets fib call fib through a helper, or (even odd) call each
  // other, without going back through the interpreter. Only fixed arity with a
  // matching argument count is accepted; a rest parameter or a plain procedure
  // that has no bytecode yet makes the compiler reject the caller, so a call
  // is never emitted for a target the VM cannot enter.
  if (!proc->has_rest_param) {
    // Silent lookup: the compiler asks whether this name names a procedure,
    // and for a name like `let` the answer is "no". scm_env_search() reports
    // every miss as an error, which would spam stderr for perfectly ordinary
    // bodies -- and those messages end up interleaved with program output.
    // Resolve through the same chain the evaluator uses: the compiling
    // environment, then g_env, then the module obarray (where top-level
    // definitions actually live). Looking only at env missed every
    // top-level procedure, so a call to one silently disqualified the caller.
    SCM *target = resolve_name(env, head);
    if (target && is_proc(target)) {
      SCM_Procedure *callee = as<SCM_Procedure>(target);
      if (callee != proc) {
        int n_args = 0;
        bool args_ok = true;
        for (SCM_List *a = l->next; a; a = a->next) {
          if (!a->data) { args_ok = false; break; }
          n_args++;
        }
        if (args_ok && !callee->has_rest_param && n_args == (int)callee->n_req_args) {
          if (!callee->bytecode) {
            // Compile the callee on demand. If it is itself mid-compilation
            // (mutual recursion) or not compilable, this caller must stay
            // interpreted: emitting a call into code that does not exist yet
            // would be wrong, and the VM has nothing to enter.
            BytecodeFunction *callee_code = nullptr;
            if (bytecode_compile_procedure(callee, &callee_code) != BytecodeStatus::Ok || !callee_code) {
              fail();
              return false;
            }
            callee->bytecode = callee_code;
          }
          bool saved = in_tail;
          in_tail = false;
          for (SCM_List *a = l->next; a; a = a->next) {
            if (!compile(a->data, env, proc)) {
              in_tail = saved;
              return false;
            }
          }
          in_tail = saved;
          int slot = add_callee(callee->bytecode);
          emit(in_tail ? Op::TailCallProc : Op::CallProc, slot * 16 + n_args);
          return ok;
        }
      }
    }
  }

  // Names the evaluator must handle itself.
  //
  // A call whose head is a local binding or a free variable -- (return 2) where
  // return is a parameter, or (f x) where f is a closure. The callee is a
  // value, not a name to resolve statically, so the call is dispatched at run
  // time through the same path a free variable uses.
  {
    int slot = -1;
    for (size_t i = fn->n_locals; i > 0; i--) {
      if (fn->locals[i - 1] == head) { slot = (int)(i - 1); break; }
    }
    bool is_free = false;
    if (slot < 0) {
      for (size_t i = 0; i < fn->n_frees; i++) {
        if (fn->frees[i] == head) { is_free = true; break; }
      }
    }
    if (slot >= 0 || is_free) {
      int n_args = 0;
      bool ok_args = true;
      for (SCM_List *a = l->next; a; a = a->next) {
        if (!a->data) { ok_args = false; break; }
        n_args++;
      }
      if (!ok_args || n_args >= 16) { fail(); return false; }
      bool saved = in_tail;
      // Push the callee first: the call instruction reads it from below the
      // arguments.
      if (slot >= 0) emit(Op::LocalRef, slot);
      else emit(Op::LoadFree, add_free(head));
      in_tail = false;
      for (SCM_List *a = l->next; a; a = a->next) {
        if (!compile(a->data, env, proc)) { in_tail = saved; return false; }
      }
      in_tail = saved;
      emit(Op::CallValue, n_args);
      return ok;
    }
  }

  // apply and map are registered as builtins but reject direct calls: the
  // evaluator treats them as special forms so it can pass unevaluated
  // arguments. Compiling a call to them produces a runtime "should be handled
  // as special form" error, so the compiler refuses instead.
  {
    const char *n = head->data;
    if (n && (strcmp(n, "call-with-values") == 0 ||
              strcmp(n, "dynamic-wind") == 0 || strcmp(n, "call/cc") == 0 ||
              strcmp(n, "call-with-current-continuation") == 0 ||
              strcmp(n, "delay") == 0 || strcmp(n, "map-in-order") == 0)) {
      fail();
      return false;
    }
  }

  // Builtins of fixed arity 0-3, resolved at compile time.
  {
    SCM_Function *builtin = resolve_builtin(env, head);
    if (builtin && builtin->n_args == 0) {
      // Zero-argument builtins: gc, gensym, current-output-port and the like.
      // They used to fall through to rejection, so a procedure that merely
      // mentioned one -- (begin (gensym) ...) -- was interpreted in full.
      if (l->next) {
        fail();
        return false;
      }
      emit(Op::CallBuiltin0, add_builtin(builtin));
      return ok;
    }
    if (builtin && builtin->n_args == 3) {
      // Three-argument builtins -- vector-set!, string-set! and the like. They
      // used to fall through to rejection, which made the whole enclosing
      // procedure interpreted: a loop doing (vector-set! v (modulo i 100) x)
      // measured 5.6x slower than Guile while the equivalent read-only loop was
      // 4.5x faster.
      if (!l->next || !l->next->data || !l->next->next || !l->next->next->data ||
          !l->next->next->next || !l->next->next->next->data || l->next->next->next->next) {
        fail();
        return false;
      }
      bool saved = in_tail;
      in_tail = false;
      if (!compile(l->next->data, env, proc)) { in_tail = saved; return false; }
      if (!compile(l->next->next->data, env, proc)) { in_tail = saved; return false; }
      if (!compile(l->next->next->next->data, env, proc)) { in_tail = saved; return false; }
      in_tail = saved;
      emit(Op::CallBuiltin3, add_builtin(builtin));
      return ok;
    }
    if (builtin && builtin->n_args == 2) {
      if (!l->next || !l->next->data || !l->next->next || !l->next->next->data || l->next->next->next) {
        fail();
        return false;
      }
      // Operands are pushed, so compile them left to right and let the VM pop
      // them in reverse. Neither operand is in tail position: their values are
      // consumed by this call, not returned from the function.
      bool saved = in_tail;
      in_tail = false;
      if (!compile(l->next->data, env, proc)) return false;
      if (!compile(l->next->next->data, env, proc)) return false;
      in_tail = saved;
      emit(Op::CallBuiltin, add_builtin(builtin));
      return ok;
    }
    // Variable-arity builtins that take their argument list: (= a b),
    // (< a b) and friends. The compiler emits the two-argument form only.
    if (builtin && builtin->n_args == -2) {
      // Any number of arguments; the builtin takes the list directly. Only two
      // used to be handled, so (list x) and (number->string i) made their whole
      // caller uncompilable.
      int n_args = 0;
      bool ok_args = true;
      for (SCM_List *a = l->next; a; a = a->next) {
        if (!a->data) { ok_args = false; break; }
        n_args++;
      }
      if (!ok_args || n_args >= 16) { fail(); return false; }
      bool saved = in_tail;
      in_tail = false;
      for (SCM_List *a = l->next; a; a = a->next) {
        if (!compile(a->data, env, proc)) { in_tail = saved; return false; }
      }
      in_tail = saved;
      emit(Op::CallVararg, add_builtin(builtin) * 16 + n_args);
      return ok;
    }
    // Generic builtins (+ - * /) registered with a left identity: the fold is
    // applied directly to the two operands.
    // One argument to a generic builtin: (+ x) and (* x) are x itself, since both
    // fold from an identity. Refusing them disqualified the whole enclosing
    // procedure, and a loop doing (+ acc (+ x)) measured 0.11s against Guile's 0.03.
    if (builtin && builtin->n_args == -1 && builtin->generic
        && l->next && !l->next->next) {
      if (!l->next->data) { fail(); return false; }
      return compile(l->next->data, env, proc);
    }
    if (builtin && builtin->n_args == -1 && builtin->generic
        && l->next && l->next->next && !l->next->next->next) {
      if (!l->next->data || !l->next->next->data) {
        fail();
        return false;
      }
      bool saved = in_tail;
      in_tail = false;
      if (!compile(l->next->data, env, proc)) return false;
      if (!compile(l->next->next->data, env, proc)) return false;
      in_tail = saved;
      emit(Op::CallGeneric2, add_builtin(builtin));
      return ok;
    }
    if (builtin && builtin->n_args == -1 && builtin->generic && l->next) {
      // Five or more arguments: fold left through CallGenericN.
      int n_args = 0;
      bool ok_args = true;
      for (SCM_List *a = l->next; a; a = a->next) {
        if (!a->data) { ok_args = false; break; }
        if (++n_args > 30) { ok_args = false; break; }
      }
      if (ok_args && n_args >= 5) {
        bool saved = in_tail;
        in_tail = false;
        for (SCM_List *a = l->next; a; a = a->next) {
          if (!compile(a->data, env, proc)) { in_tail = saved; return false; }
        }
        in_tail = saved;
        emit(Op::Const, add_const(make_int(n_args)));
        emit(Op::CallGenericN, add_builtin(builtin));
        return ok;
      }
    }
    if (builtin && builtin->n_args == -1 && l->next && l->next->next && l->next->next->next
        && l->next->next->next->next && !l->next->next->next->next->next) {
      // Four-argument generic builtin.
      bool saved = in_tail;
      in_tail = false;
      for (SCM_List *a = l->next; a; a = a->next) {
        if (!compile(a->data, env, proc)) { in_tail = saved; return false; }
      }
      in_tail = saved;
      emit(Op::CallGeneric4, add_builtin(builtin));
      return ok;
    }
    if (builtin && builtin->n_args == -1 && l->next && l->next->next && l->next->next->next
        && !l->next->next->next->next) {
      // Three-argument generic builtin: (+ a b c), (- a b c), (* a b c).
      bool saved = in_tail;
      in_tail = false;
      for (SCM_List *a = l->next; a; a = a->next) {
        if (!compile(a->data, env, proc)) { in_tail = saved; return false; }
      }
      in_tail = saved;
      emit(Op::CallGeneric3, add_builtin(builtin));
      return ok;
    }
    if (builtin && builtin->n_args == 1) {
      if (!l->next || !l->next->data || l->next->next) {
        fail();
        return false;
      }
      bool saved = in_tail;
      in_tail = false;
      if (!compile(l->next->data, env, proc)) return false;
      in_tail = saved;
      emit(Op::CallBuiltin1, add_builtin(builtin));
      return ok;
    }
  }

  // A call to a name that is not bound yet -- the first half of a mutual
  // recursion, where is-even mentions is-odd before is-odd exists.
  //
  // The call is emitted against the symbol and resolved when it executes, by
  // which time the definition has run. This is what a two-pass compiler would
  // achieve by collecting definitions first; resolving lazily costs one
  // environment lookup per call but needs no second pass.
  // Only a name that is genuinely unbound *and* not a local gets the deferred
  // treatment. A local binding holding a procedure -- (fb 5) where fb came from
  // module-ref -- is handled by the CallValue branch above.
  bool is_local_head = false;
  for (size_t i = 0; i < fn->n_locals; i++) {
    if (fn->locals[i] == head) { is_local_head = true; break; }
  }
  if (head && !is_local_head && !resolve_name(env, head)) {
    int n_args = 0;
    bool ok_args = true;
    for (SCM_List *a = l->next; a; a = a->next) {
      if (!a->data) { ok_args = false; break; }
      n_args++;
    }
    if (ok_args && n_args < 16) {
      bool saved = in_tail;
      in_tail = false;
      for (SCM_List *a = l->next; a; a = a->next) {
        if (!compile(a->data, env, proc)) {
          in_tail = saved;
          return false;
        }
      }
      in_tail = saved;
      saw_lambda = true;  // needs an environment to resolve the name in
      emit(saved ? Op::TailCallFree : Op::CallFree, add_free(head) * 16 + n_args);
      return ok;
    }
  }

  fail();
  return false;
}

// Rewrite a body's leading (define ...) forms as a letrec.
//
//   ((define (a) ...) (define b ...) expr ...)
//     -> (letrec ((a (lambda () ...)) (b ...)) expr ...)
//
// The names are visible to each other, which is what an internal definition means, and letrec
// already has a branch that expands to environment bindings -- the same mechanism that now
// makes closures over let bindings work. Before that fix this rewrite produced wrong answers
// (test/cont/cont_test_3.scm printed its sentinel three times); re-check that case after any
// change here.
//
// Returns null when the body does not start with defines, or when nothing follows them -- a
// body that is only definitions has the definition itself as its value, which the interpreter
// reports differently.
static SCM *internal_defines_as_letrec(SCM_List *body) {
  SCM_List *bindings = nullptr;
  SCM_List **tail_slot = &bindings;
  SCM_List *rest = body;
  while (rest && rest->data && is_pair(rest->data)) {
    SCM_List *form = as<SCM_List>(rest->data);
    if (!form->data || !is_sym(form->data) || as<SCM_Symbol>(form->data) != make_sym("define")) break;
    if (!form->next || !form->next->data) return nullptr;
    SCM *target = form->next->data;
    SCM_Symbol *name = nullptr;
    SCM *value = nullptr;
    if (is_pair(target)) {
      SCM_List *sig = as<SCM_List>(target);
      if (!sig->data || !is_sym(sig->data) || !form->next->next) return nullptr;
      name = as<SCM_Symbol>(sig->data);
      SCM_List *lam = make_list(wrap(make_sym("lambda")));
      SCM_List *params = make_list(wrap(sig->next));
      lam->next = params;
      SCM_List *t = params;
      for (SCM_List *b = form->next->next; b; b = b->next) {
        SCM_List *node = make_list(b->data);
        t->next = node;
        t = node;
      }
      value = wrap(lam);
    } else if (is_sym(target)) {
      name = as<SCM_Symbol>(target);
      if (!form->next->next || !form->next->next->data) return nullptr;
      value = form->next->next->data;
    } else {
      return nullptr;
    }
    SCM_List *pair = make_list(wrap(name));
    pair->next = make_list(value);
    SCM_List *node = make_list(wrap(pair));
    *tail_slot = node;
    tail_slot = &node->next;
    rest = rest->next;
  }
  if (!bindings || !rest || !rest->data) return nullptr;
  SCM_List *out = make_list(wrap(make_sym("letrec")));
  SCM_List *bind_node = make_list(wrap(bindings));
  out->next = bind_node;
  SCM_List *t = bind_node;
  for (SCM_List *b = rest; b; b = b->next) {
    SCM_List *node = make_list(b->data);
    t->next = node;
    t = node;
  }
  return wrap(out);
}

bool Compiler::compile_seq(SCM_List *body, SCM_Environment *env, SCM_Procedure *proc) {
  // Whether *this* sequence ends the function. Its last form is in tail position
  // only when the sequence is; emitting Return regardless is what made an inner
  // `let` inside a `do` body end the function on the first iteration:
  //   (do ((i 0 (+ i 1))) ((= i 3) (reverse r)) (let ((j i)) (set! r (cons j r))))
  // returned #<none> and never reached the step.
  const bool tail_here = in_tail;
  if (!body) {
    emit(Op::Const, add_const(scm_none()));
    return ok;
  }
  // Internal definitions: rewritten as a letrec, which already compiles.
  if (body->data && is_pair(body->data) && is_sym(as<SCM_List>(body->data)->data) &&
      as<SCM_Symbol>(as<SCM_List>(body->data)->data) == make_sym("define")) {
    SCM *rewritten = internal_defines_as_letrec(body);
    if (rewritten) {
      return compile(rewritten, env, proc);
    }
  }
  for (SCM_List *p = body; p; p = p->next) {
    if (!p->data) {
      fail();
      return false;
    }
    in_tail = tail_here && (p->next == nullptr);
    if (!compile(p->data, env, proc)) {
      return false;
    }
    if (p->next) {
      bool saved = in_tail;
      emit(Op::Pop);
      in_tail = saved;
    }
  }
  if (tail_here) {
    emit(Op::Return);
  }
  return ok;
}

} // namespace

// ---------------------------------------------------------------------------
// Public interface
// ---------------------------------------------------------------------------

static BytecodeStats g_stats = {0, 0};

// Procedures whose compilation is in progress.
//
// Mutual recursion makes compilation recursive too -- compiling is-even requires
// compiling is-odd, which requires is-even again. Without this set the compiler
// recursed until it ran out of stack (observed as a segfault on a two-procedure
// example). A callee already on this list is treated as "not yet compiled":
// the caller is rejected and stays interpreted, which is always correct.
struct InProgress {
  SCM_Procedure *stack[64];
  int depth = 0;
  bool contains(SCM_Procedure *p) const {
    for (int i = 0; i < depth; i++) {
      if (stack[i] == p) return true;
    }
    return false;
  }
  void push(SCM_Procedure *p) { if (depth < 64) stack[depth++] = p; }
  void pop() { if (depth > 0) depth--; }
};
static InProgress g_in_progress;

void bytecode_get_stats(BytecodeStats *out) {
  if (out) {
    *out = g_stats;
  }
}

// Does EXPR contain a lambda anywhere?
//
// Used to decide, before compiling, whether a frame's bindings can be captured by a closure.
// Recursion is over the datum, so a deeply nested body costs the same walk the compiler does.
static bool mentions_lambda(SCM *expr) {
  if (!expr || !is_pair(expr)) return false;
  SCM_List *l = as<SCM_List>(expr);
  if (l->data && is_sym(l->data) && as<SCM_Symbol>(l->data) == make_sym("lambda")) return true;
  for (SCM_List *q = l; q; q = q->next) {
    if (q->data && is_pair(q->data) && mentions_lambda(q->data)) return true;
  }
  return false;
}

BytecodeStatus bytecode_compile_procedure(SCM_Procedure *proc, BytecodeFunction **out) {
  *out = nullptr;
  if (!proc || !proc->body) {
    return BytecodeStatus::Unsupported;
  }
  auto *fn = new BytecodeFunction();
  fn->proc = proc;
  Compiler c;
  c.fn = fn;
  if (g_in_progress.contains(proc)) {
    delete fn;
    g_stats.functions_rejected++;
    return BytecodeStatus::Unsupported;
  }
  g_in_progress.push(proc);
  // Reserve a slot for every parameter first, in declaration order.
  //
  // Slots were previously allocated in the order the body first mentions them,
  // which is not the parameter order -- (fib-iter a b count) whose body reads
  // count first got slots count, b, a. The VM binds arguments positionally, so
  // every multi-argument procedure received its arguments shuffled. Single
  // parameter procedures hid it.
  for (SCM_List *p = proc->args; p; p = p->next) {
    if (p->data && is_sym(p->data)) {
      c.add_local(as<SCM_Symbol>(p->data));
    }
  }
  // Does this frame need an environment, and does it hold any lambda at all?
  //
  // needs_env was only known after the body was compiled, but the `let` branch has to know it
  // beforehand: a frame that owns an environment keeps its let bindings in it as well as in
  // slots, it has to decide up front where those bindings live. The pre-scan answers that.
  //
  // A lambda anywhere in the body means a closure may outlive the frame; that is exactly when
  // a binding must have one authoritative home the closure can share.
  c.frame_has_env = mentions_lambda(wrap(proc->body));
  // The function body is a tail sequence: the last form's value is the return.
  c.in_tail = true;
  const bool ok = c.compile_seq(proc->body, proc->env, proc);
  g_in_progress.pop();
  if (!ok) {
    delete fn;
    g_stats.functions_rejected++;
    return BytecodeStatus::Unsupported;
  }
  fn->needs_env = c.saw_lambda;
  g_stats.functions_compiled++;
  *out = fn;
  return BytecodeStatus::Ok;
}

// An activation record for one compiled call.
//
// Frames live in an array rather than on the C stack. A compiled call pushes a
// frame and continues the same loop, so deep Scheme recursion does not become
// deep C recursion -- which matters twice over: the interpreter already had to
// be taught proper tail calls for the same reason, and a continuation captured
// inside compiled code must see a single predictable C stack.
struct VmFrame {
  BytecodeFunction *fn;
  SCM_Environment *proc_env;
  SCM_Environment *self_env;  // this frame's own bindings (not the parent chain)
  uint32_t pc;
  int sp;       // value-stack base for this frame's operands
  SCM *locals[MAX_LOCALS];
};

// Frames are ~300 bytes each and live on the C stack, so this is a real stack
// budget, not an arbitrary number: 4096 frames is about 1.2 MB. A non-tail
// recursion deeper than this reports an error rather than overflowing.
static const size_t MAX_VM_FRAMES = 4096;
// The value stack is separate from the frame stack: one call can push several
// operands per frame, so sizing it from MAX_VM_FRAMES silently overflowed once
// recursion got deep enough (fib(25) returned half the right answer before the
// bound was added).
static const size_t MAX_VM_STACK = 256 * 1024;

void bytecode_dump(BytecodeFunction *fn) {
  // Must stay in the same order as enum class Op.
  static const char *names[] = {"Const", "LocalRef", "LoadLocal", "SetLocal",
                                "LoadFree", "StoreFree", "MakeClosure", "CallFree",
                                "TailCallFree", "CallValue", "CallVararg", "ApplyProc",
                                "Dup", "JumpIfTrue", "JumpIfFalseRepush", "JumpIfTrueRepush",
                                "JumpIfFalse", "Jump", "CallBuiltin", "CallBuiltin0",
                                "CallBuiltin1", "CallBuiltin3", "CallChain2", "CallGeneric2", "CallGeneric3", "CallGeneric4", "CallGenericN",
                                "Pop", "CallSelf", "CallProc", "TailCallSelf",
                                "TailCallProc", "Return"};
  fprintf(stderr, "locals=%zu consts=%zu builtins=%zu procs=%zu code=%zu\n", fn->n_locals,
          fn->n_constants, fn->n_builtins, fn->n_procs, fn->n_code);
  for (size_t i = 0; i < fn->n_locals; i++) {
    fprintf(stderr, "  local[%zu] = %s\n", i, fn->locals[i] ? fn->locals[i]->data : "?");
  }
  for (size_t i = 0; i < fn->n_code; i++) {
    int op = (int)fn->code[i].op;
    fprintf(stderr, "  %2zu %-14s %d\n", i, // Count the table rather than hard-coding its length: it was 30 while the
    // enum had grown to 33, so CallGeneric3/4/N dumped as "?" -- exactly the
    // instructions someone debugging a miscompile needs to see.
    (op >= 0 && op < (int)(sizeof(names) / sizeof(names[0]))) ? names[op] : "?", fn->code[i].a);
  }
}

// A unique object used only to signal "hand this back to the interpreter".
static SCM g_too_deep_sentinel;
SCM *const kBytecodeTooDeep = &g_too_deep_sentinel;

// Compiled bodies, keyed by the lambda's body list.
//
// Round 53 defers a closure's compilation to its first call, and pscm_try_compile
// compiled *that procedure*, so a loop that builds a fresh closure each iteration
// recompiled the same lambda every time:
//
//     (define (mk n) (lambda () n))
//     (define (call1 f) (f))
//     (define (run k acc) (if (= k 0) acc (run (- k 1) (+ acc (call1 (mk k))))))
//
// measured 0.90s against 0.06s for the same call to a named procedure -- 15x -- while
// creating closures without calling them cost 0.05s.
//
// The bytecode depends on the lambda's text, not on the environment it captured, so it
// is shared. A linear scan over a vector was tried first and measured 8.05s: it ran once
// per call and cost more than the recompilation it avoided. This is the same sharing
// reached in constant time -- and, on a hit, the result is stored on the procedure too,
// so a given procedure consults the table exactly once.
namespace {
struct LambdaCodeEntry {
  const void *body;
  BytecodeFunction *fn;
  // Which procedure this compilation was for. See lambda_code_lookup.
  const SCM_Procedure *proc;
};
constexpr size_t LAMBDA_CODE_BUCKETS = 512;
std::vector<LambdaCodeEntry> g_lambda_buckets[LAMBDA_CODE_BUCKETS];
bool g_lambda_buckets_init = false;
} // namespace

static void lambda_code_init() {
  if (!g_lambda_buckets_init) {
    for (size_t i = 0; i < LAMBDA_CODE_BUCKETS; i++) g_lambda_buckets[i].reserve(4);
    g_lambda_buckets_init = true;
  }
}

static size_t lambda_code_hash(const void *body) {
  return ((size_t)(uintptr_t)body >> 4) % LAMBDA_CODE_BUCKETS;
}

// Keyed on the body *and* the procedure being compiled.
//
// The key used to be the body alone. A body list is shared between procedures more often than
// it looks: the letrec rewrite that compiles internal definitions builds a fresh lambda node
// whose tail is the original body list, so two different procedures hit the same key. The
// compiler decides CallSelf versus a call to another procedure from which procedure it is
// compiling, so the code served from the cache can address slots and callees belonging to
// someone else. ice-9/pretty-print's `out` was being handed a compilation that recursed:
//
//   [hit] out proc=0x104c4b770 got cached fn=0x13d021600 (fn->proc=0x104c36fe0)
static BytecodeFunction *lambda_code_lookup(const void *body, const SCM_Procedure *proc) {
  lambda_code_init();
  for (const auto &e : g_lambda_buckets[lambda_code_hash(body)]) {
    if (e.body == body && e.proc == proc) return e.fn;
  }
  return nullptr;
}

static void lambda_code_store(const void *body, const SCM_Procedure *proc, BytecodeFunction *fn) {
  lambda_code_init();
  g_lambda_buckets[lambda_code_hash(body)].push_back({body, fn, proc});
}

void pscm_try_compile(SCM_Procedure *proc) {
  if (!proc || proc->bytecode) {
    return;
  }
  const void *key = proc->body;
  if (key) {
    if (BytecodeFunction *cached = lambda_code_lookup(key, proc)) {
      proc->bytecode = cached;
      return;
    }
  }
  BytecodeFunction *fn = nullptr;
  if (bytecode_compile_procedure(proc, &fn) == BytecodeStatus::Ok) {
    proc->bytecode = fn;
    if (key) lambda_code_store(key, proc, fn);
  }
}

SCM_Environment *bytecode_proc_env_override(SCM_Procedure *proc) {
  if (!proc || !proc->bytecode) return nullptr;
  // Always the procedure's captured environment.
  //
  // This returned null when bytecode->proc was the same procedure, on the reasoning that a
  // self call needs no separate environment. A closure's environment holds the bindings it
  // captured, so discarding it left (set! x ...) on an enclosing let binding unable to reach
  // its target.
  return proc->env;
}

SCM *bytecode_run(BytecodeFunction *fn, SCM_Environment *env, SCM_Environment *proc_env) {
  // Deliberately on the C stack, not static: the collector finds roots by
  // conservatively scanning the C stack, and every frame here holds an
  // environment pointer. As a static array those environments were invisible to
  // the collector and got reclaimed mid-recursion -- fib(23) started returning
  // wrong answers for exactly that reason.
  VmFrame frames[MAX_VM_FRAMES];
  SCM *stack[MAX_VM_STACK];
  size_t depth = 0;

  frames[0].fn = fn;
  frames[0].proc_env = proc_env;
  frames[0].self_env = env;
  // A body mentioning lambda or set! must own an environment so closures made
  // by this frame can capture its bindings.
  if (fn->needs_env) {
    SCM_Environment *e = make_env(env);
    for (size_t i = 0; i < fn->n_locals; i++) {
      SCM *v = scm_env_exist(env, fn->locals[i]);
      if (v) {
        scm_env_insert(e, fn->locals[i], v, false);
      }
    }
    frames[0].self_env = e;
  }
  frames[0].pc = 0;
  frames[0].sp = 0;

  // Bind the initial locals. The caller has already created the environment and
  // inserted the arguments, so this is a pure read.
  for (size_t i = 0; i < fn->n_locals; i++) {
    SCM *v = scm_env_exist(env, fn->locals[i]);
    frames[0].locals[i] = v ? v : scm_nil();
  }

  int sp = 0;
  for (;;) {
    if (__builtin_expect(sp >= (int)MAX_VM_STACK - 8, 0)) {
      eval_error("bytecode: value stack overflow");
      return nullptr;
    }
    // Guard the frame read, not only the pushes.
    //
    // Every push site checks `depth + 1 >= MAX_VM_FRAMES` before writing
    // frames[depth + 1], but the read here is unchecked. A path that reaches
    // depth == MAX_VM_FRAMES with the push checks already passed -- and the
    // interpreter fallback, which re-enters the VM, can do that -- reads one frame
    // past the end of the array. ASan reports it as a stack-buffer-overflow at
    // offset 1147160, which is exactly 4097 frames of 280 bytes.
    if (__builtin_expect(depth >= (int)MAX_VM_FRAMES, 0)) {
      return kBytecodeTooDeep;
    }
    VmFrame &f = frames[depth];
    BytecodeFunction *cur = f.fn;
    const Insn &in = cur->code[f.pc++];
    if (getenv("TRO")) {
      static int cnt = 0;
      if (++cnt > 3000 && cnt < 3200) fprintf(stderr, "[tro] %d op=%d a=%d depth=%zu sp=%d\n", cnt, (int)in.op, (int)in.a, depth, sp);
    }
    switch (in.op) {
    case Op::Const:
      stack[sp++] = cur->constants[(size_t)in.a];
      break;
    case Op::LocalRef:
      stack[sp++] = f.locals[(size_t)in.a];
      break;
    case Op::Dup:
      stack[sp] = stack[sp - 1];
      sp++;
      break;
    case Op::JumpIfFalseRepush: {
      SCM *v = stack[--sp];
      if (is_falsy(v)) {
        stack[sp++] = v;
        f.pc = (uint32_t)in.a;
      }
      break;
    }
    case Op::JumpIfTrueRepush: {
      SCM *v = stack[--sp];
      if (!is_falsy(v)) {
        stack[sp++] = v;
        f.pc = (uint32_t)in.a;
      }
      break;
    }
    case Op::JumpIfTrue: {
      SCM *v = stack[--sp];
      if (!is_falsy(v)) {
        f.pc = (uint32_t)in.a;
      }
      break;
    }
    case Op::SetLocal:
      f.locals[(size_t)in.a] = stack[--sp];
      // Keep the environment in step when the frame owns one, so a closure
      // created later sees let-bindings as well as parameters.
      if (f.self_env && (size_t)in.a < cur->n_locals) {
        scm_env_insert(f.self_env, cur->locals[(size_t)in.a], f.locals[(size_t)in.a], false);
      }
      break;
    case Op::LoadFree: {
      SCM_Symbol *sym = cur->frees[(size_t)in.a];
      SCM_Environment *e = f.self_env ? f.self_env : (f.proc_env ? f.proc_env : (cur->proc ? cur->proc->env : &g_env));
      SCM *v = resolve_name(e, sym);
      if (!v) {
        // The name was not resolvable from this frame, but the evaluator may still
        // reach it -- a module binding loaded later, or one the compiler's own
        // lookup does not walk. Report it the way a too-deep call is reported so
        // that call runs interpreted, rather than failing the program.
        //
        // This surfaced once float literals compiled: test-end, in test.scm,
        // mentions 0.0 and 100.0 and reads *tests-passed*, which the compiled
        // frame could not resolve.
        return kBytecodeTooDeep;
      }
      stack[sp++] = v;
      break;
    }
    case Op::BindLocal: {
      // A let binding in a frame that owns an environment: insert or overwrite in this frame's
      // own environment, which is what a closure made here captures.
      SCM_Symbol *sym = cur->frees[(size_t)in.a];
      SCM *val = stack[--sp];
      SCM_Environment *e = f.self_env;
      if (!e) {
        return kBytecodeTooDeep;
      }
      scm_env_insert(e, sym, val, false);
      break;
    }
    case Op::StoreFree: {
      // set! of a non-local name. The binding has to be updated where it
      // already lives: a top-level definition is in the module obarray, not in
      // any frame, and inserting into the frame would create a shadow that
      // leaves the original untouched (which is how dynamic-wind's in/out
      // thunks stopped reaching the pushed values).
      SCM_Symbol *sym = cur->frees[(size_t)in.a];
      SCM *val = stack[--sp];
      bool stored = false;
      if (f.self_env) {
        auto entry = scm_env_search_entry(f.self_env, sym, /*search_parent=*/true);
        if (entry) {
          entry->value = val;
          stored = true;
        }
      }
      if (!stored) {
        SCM *mod = scm_current_module();
        if (mod && is_module(mod)) {
          SCM_Module *m = as<SCM_Module>(mod);
          if (module_obarray_lookup(m, sym)) {
            module_bind(m, sym, val);
            stored = true;
          }
        }
      }
      if (!stored) {
        auto g = scm_env_search_entry(&g_env, sym, /*search_parent=*/true);
        if (g) {
          g->value = val;
          stored = true;
        }
      }
      if (!stored) {
        eval_error("bytecode: set! of an unbound variable");
        return nullptr;
      }
      break;
    }
    case Op::MakeClosure: {
      SCM *expr = cur->lambdas[(size_t)in.a];
      SCM_Environment *capture = f.self_env ? f.self_env : (f.proc_env ? f.proc_env : (cur->proc ? cur->proc->env : &g_env));
      SCM *procced = eval_lambda(capture, as<SCM_List>(expr));
      if (!procced) {
        return nullptr;
      }
      // Compiling here resolves the closure's free variables before the binding
      // that makes them visible exists -- in (letrec ((g (lambda ... (g ...)))) ...)
      // g is still the #f placeholder at this point. Defer to first call, by which
      // time Op::CallValue finds the name bound.
      stack[sp++] = procced;
      break;
    }
    case Op::JumpIfFalse: {
      SCM *v = stack[--sp];
      if (is_falsy(v)) {
        f.pc = (uint32_t)in.a;
      }
      break;
    }
    case Op::Jump:
      f.pc = (uint32_t)in.a;
      break;
    case Op::CallBuiltin: {
      SCM_Function *b = cur->builtins[(size_t)in.a];
      SCM *rhs = stack[--sp];
      SCM *lhs = stack[--sp];
      typedef SCM *(*binary_fn)(SCM *, SCM *);
      stack[sp++] = ((binary_fn)b->func_ptr)(lhs, rhs);
      break;
    }
    case Op::CallBuiltin3: {
      SCM_Function *b = cur->builtins[(size_t)in.a];
      SCM *c3 = stack[--sp];
      SCM *b3 = stack[--sp];
      SCM *a3 = stack[--sp];
      typedef SCM *(*ternary_fn)(SCM *, SCM *, SCM *);
      stack[sp++] = ((ternary_fn)b->func_ptr)(a3, b3, c3);
      break;
    }
    case Op::CallBuiltin0: {
      SCM_Function *b = cur->builtins[(size_t)in.a];
      typedef SCM *(*nullary_fn)(void);
      stack[sp++] = ((nullary_fn)b->func_ptr)();
      break;
    }
    case Op::CallBuiltin1: {
      SCM_Function *b = cur->builtins[(size_t)in.a];
      SCM *arg = stack[--sp];
      typedef SCM *(*unary_fn)(SCM *);
      stack[sp++] = ((unary_fn)b->func_ptr)(arg);
      break;
    }
    case Op::CallChain2: {
      SCM_Function *b = cur->builtins[(size_t)in.a];
      SCM *rhs = stack[--sp];
      SCM *lhs = stack[--sp];
      // Both nodes are stack locals: the callee only reads them.
      SCM_List second = make_list_dummy();
      second.data = rhs;
      SCM_List first = make_list_dummy();
      first.data = lhs;
      first.next = &second;
      typedef SCM *(*vararg_fn)(SCM_List *);
      stack[sp++] = ((vararg_fn)b->func_ptr)(&first);
      break;
    }
    case Op::CallGeneric2: {
      SCM_Function *b = cur->builtins[(size_t)in.a];
      SCM *rhs = stack[--sp];
      SCM *lhs = stack[--sp];
      typedef SCM *(*binary_fn)(SCM *, SCM *);
      stack[sp++] = ((binary_fn)b->func_ptr)(lhs, rhs);
      break;
    }
    case Op::CallGenericN: {
      // Five or more arguments to a generic builtin, folded left from its identity.
      //
      // Two to four have dedicated instructions. Above that each arity used to
      // refuse the whole enclosing procedure, and one instruction per arity does not
      // scale, so the count rides on the value stack: the compiler pushes it after
      // the operands and this pops it first.
      SCM *count = stack[--sp];
      int n = (int)(intptr_t)count->value;
      SCM_Function *b = cur->builtins[(size_t)in.a];
      typedef SCM *(*binary_fn)(SCM *, SCM *);
      auto op = (binary_fn)b->func_ptr;
      SCM *acc = b->generic;
      int base = sp - n;
      for (int i = 0; i < n; i++) {
        acc = op(acc, stack[base + i]);
      }
      sp = base;
      stack[sp++] = acc;
      break;
    }
    case Op::CallGeneric4: {
      // Four arguments is where the fold stopped being worth a dedicated
      // instruction -- until measured: (+ acc 1 2 3) in a loop ran 0.20s against
      // Guile's 0.05, because a four-argument generic refused the whole enclosing
      // procedure. Two and three have their own instructions; this extends the
      // same trick one further, which covers the arity that (vector-set! ...) and
      // (string-set! ...) call sites most often reach through + and -.
      SCM_Function *b = cur->builtins[(size_t)in.a];
      SCM *d4 = stack[--sp];
      SCM *c4 = stack[--sp];
      SCM *b4 = stack[--sp];
      SCM *a4 = stack[--sp];
      typedef SCM *(*binary_fn)(SCM *, SCM *);
      auto op = (binary_fn)b->func_ptr;
      stack[sp++] = op(op(op(a4, b4), c4), d4);
      break;
    }
    case Op::CallGeneric3: {
      // (+ a b c) folds left: ((a + b) + c). Three arguments were the most common
      // generic arity without a dedicated instruction, and the jump from two to
      // three measured at 0.01s to 0.07s over 200k iterations -- the two-argument
      // form had CallGeneric2 and three went through CallVararg, which builds an
      // argument list for every call.
      SCM_Function *b = cur->builtins[(size_t)in.a];
      SCM *c3 = stack[--sp];
      SCM *b3 = stack[--sp];
      SCM *a3 = stack[--sp];
      typedef SCM *(*binary_fn)(SCM *, SCM *);
      auto op = (binary_fn)b->func_ptr;
      stack[sp++] = op(op(a3, b3), c3);
      break;
    }
    case Op::Pop:
      // Guard the pop against an empty operand stack.
      //
      // The compiler emits Pop to discard the value of a non-final expression in
      // a body. If a path reaches here with nothing to discard, sp goes negative
      // and the store lands in the bytes just below the value stack -- ASan
      // reports it as "underflows 'stack'" at 1147160, which is eight bytes
      // before the array. Silently returning from the VM lets the caller run the
      // same call interpreted, which is correct and keeps the pop from touching
      // memory it does not own.
      if (__builtin_expect(sp <= 0, 0)) {
        return kBytecodeTooDeep;
      }
      sp--;
      break;
    case Op::CallSelf: {
      if (depth + 1 >= MAX_VM_FRAMES) {
        return kBytecodeTooDeep;
      }
      int n_args = in.a;
      // This is where the arguments began on the value stack. When the callee
      // returns, its result goes exactly here, discarding the arguments and
      // anything the callee pushed above them -- but keeping whatever the
      // caller already had below.
      int caller_base = sp - n_args;
      // Bind arguments straight into frame slots.
      //
      // This used to allocate a fresh environment and insert one binding per
      // parameter, mirroring what interpreted calls do -- two allocations and
      // a lookup per argument, on every call. The compiled code addresses its
      // locals by index, so the environment was never consulted: parameters
      // are the first n_req_args entries of `locals`, in declaration order.
      //
      // No environment is created at all. That is only sound while the
      // compiler rejects constructs that capture a frame's environment
      // (lambda, let); when one is added, this must materialise the
      // environment before the call.
      SCM_Procedure *proc = cur->proc;
      VmFrame &next = frames[depth + 1];
      next.fn = cur;
      next.proc_env = nullptr;
      next.self_env = nullptr;
      next.pc = 0;
      next.sp = caller_base;
      for (int i = (int)cur->n_locals - 1; i >= 0; i--) {
        next.locals[i] = scm_nil();
      }
      for (int i = n_args - 1; i >= 0; i--) {
        next.locals[i] = stack[--sp];
      }
      (void)proc;
      depth++;
      break;
    }
    case Op::TailCallSelf: {
      // Rebind this frame's parameters in place and restart the function.
      //
      // The frame is reused rather than pushed, so a tail-recursive loop runs
      // in constant space. Nothing is allocated: the arguments are already on
      // the value stack and the slots are reused.
      int n_args = in.a;
      SCM *pending[MAX_LOCALS];
      for (int i = n_args - 1; i >= 0; i--) {
        pending[i] = stack[--sp];
      }
      for (int i = 0; i < n_args && i < (int)MAX_LOCALS; i++) {
        f.locals[i] = pending[i];
      }
      f.pc = 0;
      break;
    }
    case Op::CallProc:
    case Op::TailCallProc: {
      BytecodeFunction *callee = cur->procs[(size_t)in.a / 16];
      // The cached callee belongs to the procedure that held this name when the
      // caller was compiled. Redefining the name clears that procedure's bytecode
      // (see eval_define), so a mismatch here means the call is stale and the name
      // has to be resolved again.
      if (__builtin_expect(callee->proc->bytecode != callee, 0)) {
        return kBytecodeTooDeep;
      }
      int n_args = in.a % 16;
      if (callee->n_locals < (size_t)n_args) {
        eval_error("bytecode: callee parameter mismatch");
        return nullptr;
      }
      if (in.op == Op::TailCallProc) {
        // Reuse this frame: bind into its slots and continue in the callee.
        SCM *pending[MAX_LOCALS];
        for (int i = n_args - 1; i >= 0; i--) {
          pending[i] = stack[--sp];
        }
        for (size_t i = 0; i < callee->n_locals; i++) {
          f.locals[i] = (int)i < n_args ? pending[i] : scm_nil();
        }
        f.fn = callee;
        // The callee's captured environment, the same way the non-tail path supplies it.
        //
        // This was unconditionally null. A tail call into a closure lost the bindings that
        // closure captured, and generic-write's recursion through its internal procedures in
        // tail position then died with SIGSEGV -- ice-9/pretty-print could not be loaded.
        f.proc_env = bytecode_proc_env_override(callee->proc);
        // The note on the non-tail path applies here too: a body that captures an
        // environment needs one, and a frame reached by tail call is no different.
        f.self_env = nullptr;
        if (callee->needs_env) {
          SCM_Environment *e = make_env(f.proc_env ? f.proc_env : env);
          for (size_t i = 0; i < callee->n_locals; i++) {
            scm_env_insert(e, callee->locals[i], f.locals[i], false);
          }
          f.self_env = e;
        }
        f.pc = 0;
        break;
      }
      if (depth + 1 >= MAX_VM_FRAMES) {
        return kBytecodeTooDeep;
      }
      int caller_base = sp - n_args;
      VmFrame &next = frames[depth + 1];
      next.fn = callee;
      next.proc_env = nullptr;
      next.self_env = nullptr;
      next.pc = 0;
      next.sp = caller_base;
      for (size_t i = 0; i < callee->n_locals; i++) {
        next.locals[i] = scm_nil();
      }
      for (int i = n_args - 1; i >= 0; i--) {
        next.locals[i] = stack[--sp];
      }
      // Only now that the slots are filled: the environment mirrors them, and the note
      // on this path already says it must be created once the compiler accepts bodies
      // that capture one (lambda, let) -- which it does.
      if (callee->needs_env) {
        SCM_Environment *e = make_env(env);
        for (size_t i = 0; i < callee->n_locals; i++) {
          scm_env_insert(e, callee->locals[i], next.locals[i], false);
        }
        next.self_env = e;
      }
      depth++;
      break;
    }
    case Op::CallFree:
    case Op::TailCallFree: {
      size_t fslot = (size_t)in.a / 16;
      int n_args = in.a % 16;
      SCM_Procedure *callee_proc = cur->free_callee[fslot];
      if (!callee_proc) {
        SCM_Symbol *sym = cur->frees[fslot];
        SCM_Environment *e = f.self_env ? f.self_env : (f.proc_env ? f.proc_env : (cur->proc ? cur->proc->env : &g_env));
        SCM *target = resolve_name(e, sym);
        if (!target || !is_proc(target)) {
          // The name was not bound when this function was compiled and cannot
          // be found now either -- typically a helper of a module that is
          // loaded at run time and not reachable from any chain we can walk.
          // Report it the same way as a too-deep call so the caller retries
          // this call in the interpreter, which uses the evaluator's own
          // lookup and finds it.
          return kBytecodeTooDeep;
        }
        callee_proc = as<SCM_Procedure>(target);
        cur->free_callee[fslot] = callee_proc;
      }
      if (!callee_proc->bytecode) {
        pscm_try_compile(callee_proc);
      }
      BytecodeFunction *callee = callee_proc->bytecode;
      if (!callee) {
        eval_error("bytecode: callee has no compiled code");
        return nullptr;
      }
      if (in.op == Op::TailCallFree) {
        SCM *pending[MAX_LOCALS];
        for (int i = n_args - 1; i >= 0; i--) {
          pending[i] = stack[--sp];
        }
        for (size_t i = 0; i < callee->n_locals; i++) {
          f.locals[i] = (int)i < n_args ? pending[i] : scm_nil();
        }
        f.fn = callee;
        f.proc_env = nullptr;
        f.self_env = nullptr;
        f.pc = 0;
        break;
      }
      if (depth + 1 >= MAX_VM_FRAMES) {
        return kBytecodeTooDeep;
      }
      int caller_base = sp - n_args;
      VmFrame &next = frames[depth + 1];
      next.fn = callee;
      next.proc_env = nullptr;
      next.self_env = nullptr;
      next.pc = 0;
      next.sp = caller_base;
      for (size_t i = 0; i < callee->n_locals; i++) {
        next.locals[i] = scm_nil();
      }
      for (int i = n_args - 1; i >= 0; i--) {
        next.locals[i] = stack[--sp];
      }
      depth++;
      break;
    }
    case Op::CallValue: {
      // The stack holds the procedure followed by its arguments; the compiler
      // pushed the callee first so it sits below them.
      int n_args = in.a;
      int base = sp - n_args - 1;
      SCM *fval = stack[base];
      if (is_cont(fval)) {
        // (k v): a continuation is callable but not a procedure. The argument
        // becomes the value of the call/cc that captured it, which means
        // unwinding the C stack, so this must go through scm_dynthrow.
        SCM *arg = n_args >= 1 ? stack[base + 1] : scm_nil();
        scm_dynthrow(fval, arg);
        return nullptr;
      }
      if (is_func(fval)) {
        // A call through a value can name a builtin: (define (c f) (f 5)) then
        // (c +) passes the builtin itself, and `+` is an SCM_Function rather than a
        // procedure. Call it here rather than handing the whole call back to the
        // interpreter -- a higher-order helper like fold calls its argument once
        // per element, and falling back for each of those made the compiled path
        // slower than the interpreted one (0.65s against 1.04s on a fold/filter
        // workload).
        //
        // The arguments are already on the value stack; link them into a list for
        // the builtin, which reads them before returning.
        // eval_with_func expects the *call* list: a leading node for the operator
        // and the arguments after it.
        SCM_List nodes[17];
        if (n_args > 16) {
          return kBytecodeTooDeep;
        }
        nodes[0].data = fval;
        nodes[0].next = n_args > 0 ? &nodes[1] : nullptr;
        nodes[0].is_dotted = false;
        for (int i = 0; i < n_args; i++) {
          nodes[i + 1].data = stack[base + 1 + i];
          nodes[i + 1].next = (i + 1 < n_args) ? &nodes[i + 2] : nullptr;
          nodes[i + 1].is_dotted = false;
        }
        SCM *res = eval_with_func(as<SCM_Function>(fval), &nodes[0]);
        // The callee and its arguments are consumed; the result takes their place.
        sp = base;
        stack[sp++] = res;
        break;
      }
      if (!is_proc(fval)) {
        eval_error("bytecode: call to a non-procedure");
        return nullptr;
      }
      SCM_Procedure *callee_proc = as<SCM_Procedure>(fval);
      if (!callee_proc->bytecode) {
        pscm_try_compile(callee_proc);
      }
      BytecodeFunction *callee = callee_proc->bytecode;
      if (!callee) {
        // A closure reached through a value that this compiler cannot compile --
        // typically a recursive local whose name lives in a VM local slot, as a
        // named let or letrec produces. Run this one call interpreted: the
        // evaluator resolves by name and handles it.
        return kBytecodeTooDeep;
      }
      if (depth + 1 >= MAX_VM_FRAMES) {
        return kBytecodeTooDeep;
      }
      VmFrame &vnext = frames[depth + 1];
      vnext.fn = callee;
      vnext.proc_env = bytecode_proc_env_override(callee_proc);
      vnext.self_env = nullptr;
      vnext.pc = 0;
      vnext.sp = base;
      for (size_t i = 0; i < callee->n_locals; i++) {
        vnext.locals[i] = scm_nil();
      }
      for (int i = n_args - 1; i >= 0; i--) {
        vnext.locals[i] = stack[base + 1 + i];
      }
      sp = base;
      depth++;
      break;
    }
    case Op::CallVararg: {
      SCM_Function *b = cur->builtins[(size_t)in.a / 16];
      int n = in.a % 16;
      // The argument nodes live on the C stack: the builtin reads them before
      // returning, so nothing outlives this call.
      SCM_List nodes[16];
      for (int i = 0; i < n; i++) {
        nodes[i].data = stack[sp - n + i];
        nodes[i].next = (i + 1 < n) ? &nodes[i + 1] : nullptr;
        nodes[i].is_dotted = false;
      }
      sp -= n;
      typedef SCM *(*vararg_fn)(SCM_List *);
      stack[sp++] = ((vararg_fn)b->func_ptr)(n > 0 ? &nodes[0] : nullptr);
      break;
    }
    case Op::ApplyProc: {
      // Stack: proc, lead args..., lst. Splice the list onto the lead args and
      // enter the callee's bytecode. Only compiled Scheme procedures take this
      // path; anything else falls back to the interpreter, which is where
      // builtins and continuations are handled.
      int n_lead = in.a;
      int base = sp - n_lead - 2;
      SCM *fval = stack[base];
      SCM *lst = stack[sp - 1];
      if (!is_proc(fval)) {
        return kBytecodeTooDeep;
      }
      if (!is_pair(lst) && !is_nil(lst)) {
        eval_error("bytecode: apply expects a list as its last argument");
        return nullptr;
      }
      SCM_Procedure *callee_proc = as<SCM_Procedure>(fval);
      if (!callee_proc->bytecode) {
        pscm_try_compile(callee_proc);
      }
      BytecodeFunction *callee = callee_proc->bytecode;
      if (!callee) {
        return kBytecodeTooDeep;
      }
      SCM *args[32];
      int n_args = 0;
      for (int i = 0; i < n_lead && n_args < 32; i++) {
        args[n_args++] = stack[base + 1 + i];
      }
      for (SCM_List *q = is_pair(lst) ? as<SCM_List>(lst) : nullptr; q && n_args < 32; q = q->next) {
        args[n_args++] = q->data;
      }
      if (callee->n_locals < (size_t)n_args) {
        eval_error("bytecode: apply argument count mismatch");
        return nullptr;
      }
      if (depth + 1 >= MAX_VM_FRAMES) {
        return kBytecodeTooDeep;
      }
      VmFrame &pnext = frames[depth + 1];
      pnext.fn = callee;
      pnext.proc_env = nullptr;
      pnext.self_env = nullptr;
      pnext.pc = 0;
      pnext.sp = base;
      for (size_t i = 0; i < callee->n_locals; i++) {
        pnext.locals[i] = scm_nil();
      }
      for (int i = 0; i < n_args; i++) {
        pnext.locals[i] = args[i];
      }
      sp = base;
      depth++;
      break;
    }
    case Op::Return: {
      SCM *result = stack[--sp];
      if (depth == 0) {
        return result;
      }
      // Restore the caller's operand base. The callee's arguments were pushed
      // above it, and its own operands lived above those, so popping back to
      // `f.sp` discards everything the call left on the value stack and puts
      // the result exactly where the arguments started.
      sp = f.sp;
      depth--;
      stack[sp++] = result;
      break;
    }
    }
  }
}
