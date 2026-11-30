#include "pscm.h"
#include "runtime.h"
#include "eval.h"
#include <type_traits>
#include <cmath>

// Forward declaration
SCM *scm_make_ratio(int64_t numerator, int64_t denominator);
SCM *scm_c_floor(SCM *arg);
SCM *scm_c_ceiling(SCM *arg);
SCM *scm_c_truncate(SCM *arg);
SCM *scm_c_round(SCM *arg);
SCM *scm_c_exact_to_inexact(SCM *arg);
SCM *scm_c_inexact_to_exact(SCM *arg);

SCM *scm_c_is_negative(SCM *arg) {
  if (!is_num(arg) && !is_float(arg)) {
    eval_error("negative?: expected number");
    return nullptr;
  }
  double val = scm_to_double(arg);
  if (val < 0) {
    return scm_bool_true();
  }
  return scm_bool_false();
}

SCM *scm_c_is_positive(SCM *arg) {
  if (!is_num(arg) && !is_float(arg)) {
    eval_error("positive?: expected number");
    return nullptr;
  }
  double val = scm_to_double(arg);
  if (val > 0) {
    return scm_bool_true();
  }
  return scm_bool_false();
}

SCM *scm_c_is_odd(SCM *arg) {
  if (!is_num(arg) && !is_float(arg)) {
    eval_error("odd?: expected number");
    return nullptr;
  }
  double val = scm_to_double(arg);
  // Check if it's an integer
  if (val != (double)(int64_t)val) {
    eval_error("odd?: expected integer");
    return nullptr;
  }
  int64_t n = (int64_t)val;
  if (n % 2 != 0) {
    return scm_bool_true();
  }
  return scm_bool_false();
}

SCM *scm_c_is_even(SCM *arg) {
  if (!is_num(arg) && !is_float(arg)) {
    eval_error("even?: expected number");
    return nullptr;
  }
  double val = scm_to_double(arg);
  // Check if it's an integer
  if (val != (double)(int64_t)val) {
    eval_error("even?: expected integer");
    return nullptr;
  }
  int64_t n = (int64_t)val;
  if (n % 2 == 0) {
    return scm_bool_true();
  }
  return scm_bool_false();
}

SCM *scm_c_is_zero(SCM *arg) {
  if (!is_num(arg) && !is_float(arg) && !is_ratio(arg)) {
    eval_error("zero?: expected number");
    return nullptr;
  }
  double val = scm_to_double(arg);
  if (val == 0.0) {
    return scm_bool_true();
  }
  return scm_bool_false();
}

// Type promotion: if either operand is float, promote both to float
static bool needs_float_promotion(SCM *lhs, SCM *rhs) {
  return is_float(lhs) || is_float(rhs);
}

template <typename Op>
struct BinaryOperator {
  static SCM *run(SCM *lhs, SCM *rhs) {
    // Check if we need float promotion
    if (needs_float_promotion(lhs, rhs)) {
      // Float operation: convert both to double and use double arithmetic
      double d_lhs = scm_to_double(lhs);
      double d_rhs = scm_to_double(rhs);
      // For floating point operations, we need to use double arithmetic
      // Create a double version of the operation by calling the template with double types
      // Since Op is templated, we can instantiate it with double
      using DoubleRet = decltype(Op::run(0.0, 0.0));
      auto ret = Op::run(d_lhs, d_rhs);
      if constexpr (std::is_same_v<DoubleRet, bool>) {
        return ret ? scm_bool_true() : scm_bool_false();
      } else {
        return scm_from_double(ret);
      }
    } else {
      // Integer operation.
      //
      // These were `assert`s, which release builds compile out -- so (+ 1 "x") and
      // (+ 1 'a) read the type tag as an integer and returned garbage (4375554865,
      // 4341525393) where Guile reports a type error. The check costs one tag
      // comparison per operand on the arithmetic path.
      if (__builtin_expect(!is_num(lhs) || !is_num(rhs), 0)) {
        type_error(!is_num(lhs) ? lhs : rhs, "number");
        return nullptr;
      }
      int64_t n_lhs = (int64_t)lhs->value;
      int64_t n_rhs = (int64_t)rhs->value;
      auto ret = Op::run(n_lhs, n_rhs);
      if constexpr (std::is_same_v<decltype(ret), bool>) {
        return ret ? scm_bool_true() : scm_bool_false();
      } else {
        return make_int(static_cast<int64_t>(ret));
      }
    }
  }
};

template <typename Ret, typename T>
struct AddOp {
  static Ret run(T lhs, T rhs) {
    return lhs + rhs;
  }
};

// Specialization for double to ensure proper floating-point arithmetic
template <>
struct AddOp<double, double> {
  static double run(double lhs, double rhs) {
    return lhs + rhs;
  }
};

template <typename Ret, typename T>
struct MinusOp {
  static Ret run(T lhs, T rhs) {
    return lhs - rhs;
  }
};

template <>
struct MinusOp<double, double> {
  static double run(double lhs, double rhs) {
    return lhs - rhs;
  }
};

template <typename Ret, typename T>
struct MulOp {
  static Ret run(T lhs, T rhs) {
    return lhs * rhs;
  }
};

template <>
struct MulOp<double, double> {
  static double run(double lhs, double rhs) {
    return lhs * rhs;
  }
};

template <typename Ret, typename T>
struct LtEqOp {
  static Ret run(T lhs, T rhs) {
    return lhs <= rhs;
  }
};

template <typename Ret, typename T>
struct GtEqOp {
  static Ret run(T lhs, T rhs) {
    return lhs >= rhs;
  }
};

template <typename Ret, typename T>
struct GtOp {
  static Ret run(T lhs, T rhs) {
    return lhs > rhs;
  }
};

template <typename Ret, typename T>
struct LtOp {
  static Ret run(T lhs, T rhs) {
    return lhs < rhs;
  }
};

template <typename Ret, typename T>
struct EqOp {
  static Ret run(T lhs, T rhs) {
    return lhs == rhs;
  }
};

SCM *scm_c_eq_number(SCM *lhs, SCM *rhs) {
  // Use double comparison for mixed types
  if (needs_float_promotion(lhs, rhs)) {
    double d_lhs = scm_to_double(lhs);
    double d_rhs = scm_to_double(rhs);
    return (d_lhs == d_rhs) ? scm_bool_true() : scm_bool_false();
  }
  return BinaryOperator<EqOp<bool, int64_t>>::run(lhs, rhs);
}

SCM *scm_c_add_number(SCM *lhs, SCM *rhs) {
  // Handle float promotion directly
  if (needs_float_promotion(lhs, rhs)) {
    double d_lhs = scm_to_double(lhs);
    double d_rhs = scm_to_double(rhs);
    return scm_from_double(d_lhs + d_rhs);
  }
  return BinaryOperator<AddOp<int64_t, int64_t>>::run(lhs, rhs);
}

SCM *scm_c_minus_number(SCM *lhs, SCM *rhs) {
  // Handle float promotion directly
  if (needs_float_promotion(lhs, rhs)) {
    double d_lhs = scm_to_double(lhs);
    double d_rhs = scm_to_double(rhs);
    return scm_from_double(d_lhs - d_rhs);
  }
  return BinaryOperator<MinusOp<int64_t, int64_t>>::run(lhs, rhs);
}

// Unary minus: negate a number (supports both int and float)
SCM *scm_c_negate_number(SCM *arg) {
  if (is_float(arg)) {
    double val = ptr_to_double(arg->value);
    return scm_from_double(-val);
  } else if (is_num(arg)) {
    int64_t val = (int64_t)arg->value;
    return make_int(static_cast<int64_t>(-val));
  }
  eval_error("negate: expected number");
  return nullptr;
}

// Wrapper for - that handles both unary and binary cases
SCM *scm_c_minus_wrapper(SCM_List *args) {
  // args is already the argument list (without function name)
  // For (- 1), args points to the list node containing 1
  // args can be nullptr if no arguments provided
  if (!args) {
    eval_error("-: requires at least one argument");
    return nullptr;
  }
  
  // Count arguments
  int count = 0;
  SCM_List *current = args;
  while (current) {
    count++;
    current = current->next;
  }
  
  if (count == 0) {
    eval_error("-: requires at least one argument");
    return nullptr;
  }
  
  if (count == 1) {
    // Unary: negate
    if (!args->data) {
      eval_error("-: invalid argument");
      return nullptr;
    }
    // Check if argument is a number
    if (!is_num(args->data) && !is_float(args->data)) {
      eval_error("-: expected number");
      return nullptr;
    }
    return scm_c_negate_number(args->data);
  } else {
    // Binary or more: subtract from first
    SCM *result = args->data;
    current = args->next;
    while (current) {
      result = scm_c_minus_number(result, current->data);
      current = current->next;
    }
    return result;
  }
}

SCM *scm_c_mul_number(SCM *lhs, SCM *rhs) {
  // Handle ratio (rational number) multiplication
  if (is_ratio(lhs) || is_ratio(rhs)) {
    // Convert both to numerator/denominator form
    int64_t num1, den1, num2, den2;
    
    if (is_num(lhs)) {
      num1 = (int64_t)lhs->value;
      den1 = 1;
    } else if (is_ratio(lhs)) {
      SCM_Rational *rat = as<SCM_Rational>(lhs);
      num1 = rat->numerator;
      den1 = rat->denominator;
    } else {
      // For floats, use float arithmetic
      double d_lhs = scm_to_double(lhs);
      double d_rhs = scm_to_double(rhs);
      return scm_from_double(d_lhs * d_rhs);
    }
    
    if (is_num(rhs)) {
      num2 = (int64_t)rhs->value;
      den2 = 1;
    } else if (is_ratio(rhs)) {
      SCM_Rational *rat = as<SCM_Rational>(rhs);
      num2 = rat->numerator;
      den2 = rat->denominator;
    } else {
      // For floats, use float arithmetic
      double d_lhs = scm_to_double(lhs);
      double d_rhs = scm_to_double(rhs);
      return scm_from_double(d_lhs * d_rhs);
    }
    
    // Multiply: (a/b) * (c/d) = (a*c)/(b*d)
    return scm_make_ratio(num1 * num2, den1 * den2);
  }
  
  // Handle float promotion directly
  if (needs_float_promotion(lhs, rhs)) {
    double d_lhs = scm_to_double(lhs);
    double d_rhs = scm_to_double(rhs);
    return scm_from_double(d_lhs * d_rhs);
  }
  return BinaryOperator<MulOp<int64_t, int64_t>>::run(lhs, rhs);
}

SCM *scm_c_lt_eq_number(SCM *lhs, SCM *rhs) {
  if (needs_float_promotion(lhs, rhs)) {
    double d_lhs = scm_to_double(lhs);
    double d_rhs = scm_to_double(rhs);
    return (d_lhs <= d_rhs) ? scm_bool_true() : scm_bool_false();
  }
  return BinaryOperator<LtEqOp<bool, int64_t>>::run(lhs, rhs);
}

SCM *scm_c_gt_eq_number(SCM *lhs, SCM *rhs) {
  if (needs_float_promotion(lhs, rhs)) {
    double d_lhs = scm_to_double(lhs);
    double d_rhs = scm_to_double(rhs);
    return (d_lhs >= d_rhs) ? scm_bool_true() : scm_bool_false();
  }
  return BinaryOperator<GtEqOp<bool, int64_t>>::run(lhs, rhs);
}

SCM *scm_c_lt_number(SCM *lhs, SCM *rhs) {
  if (needs_float_promotion(lhs, rhs)) {
    double d_lhs = scm_to_double(lhs);
    double d_rhs = scm_to_double(rhs);
    return (d_lhs < d_rhs) ? scm_bool_true() : scm_bool_false();
  }
  return BinaryOperator<LtOp<bool, int64_t>>::run(lhs, rhs);
}

SCM *scm_c_gt_number(SCM *lhs, SCM *rhs) {
  if (needs_float_promotion(lhs, rhs)) {
    double d_lhs = scm_to_double(lhs);
    double d_rhs = scm_to_double(rhs);
    return (d_lhs > d_rhs) ? scm_bool_true() : scm_bool_false();
  }
  return BinaryOperator<GtOp<bool, int64_t>>::run(lhs, rhs);
}

// Multi-argument comparison functions (chain comparisons)
SCM *scm_c_eq_chain(SCM_List *args) {
  if (!args || !args->next) {
    return scm_bool_true();  // (=) returns #t
  }
  if (!args->next->next) {
    // For 2 arguments: (= a b) means a = b
    return scm_c_eq_number(args->data, args->next->data);
  }
  
  // For 3 or more arguments, chain the comparisons
  SCM_List *current = args;
  while (current->next) {
    SCM *lhs = current->data;
    SCM *rhs = current->next->data;
    SCM *result = scm_c_eq_number(lhs, rhs);
    if (!is_true(result)) {
      return scm_bool_false();
    }
    current = current->next;
  }
  return scm_bool_true();
}

SCM *scm_c_lt_chain(SCM_List *args) {
  if (!args || !args->next) {
    return scm_bool_true();  // (<) returns #t
  }
  if (!args->next->next) {
    // For 2 arguments: (< a b) means a < b
    return scm_c_lt_number(args->data, args->next->data);
  }
  
  // For 3 or more arguments, chain the comparisons
  SCM_List *current = args;
  while (current->next) {
    SCM *lhs = current->data;
    SCM *rhs = current->next->data;
    SCM *result = scm_c_lt_number(lhs, rhs);
    if (!is_true(result)) {
      return scm_bool_false();
    }
    current = current->next;
  }
  return scm_bool_true();
}

SCM *scm_c_gt_chain(SCM_List *args) {
  if (!args || !args->next) {
    return scm_bool_true();  // (>) returns #t
  }
  if (!args->next->next) {
    // For 2 arguments: (> a b) means a > b
    return scm_c_gt_number(args->data, args->next->data);
  }
  
  // For 3 or more arguments, chain the comparisons
  // Check each pair: (a b c) means a > b and b > c
  SCM_List *current = args;
  while (current->next) {
    SCM *lhs = current->data;
    SCM *rhs = current->next->data;
    SCM *result = scm_c_gt_number(lhs, rhs);
    if (!is_true(result)) {
      return scm_bool_false();
    }
    current = current->next;
  }
  return scm_bool_true();
}

SCM *scm_c_le_chain(SCM_List *args) {
  if (!args || !args->next) {
    return scm_bool_true();  // (<=) returns #t
  }
  if (!args->next->next) {
    // For 2 arguments: (<= a b) means a <= b
    return scm_c_lt_eq_number(args->data, args->next->data);
  }
  
  // For 3 or more arguments, chain the comparisons
  SCM_List *current = args;
  while (current->next) {
    SCM *lhs = current->data;
    SCM *rhs = current->next->data;
    SCM *result = scm_c_lt_eq_number(lhs, rhs);
    if (!is_true(result)) {
      return scm_bool_false();
    }
    current = current->next;
  }
  return scm_bool_true();
}

SCM *scm_c_ge_chain(SCM_List *args) {
  if (!args || !args->next) {
    return scm_bool_true();  // (>=) returns #t
  }
  if (!args->next->next) {
    // For 2 arguments: (>= a b) means a >= b
    return scm_c_gt_eq_number(args->data, args->next->data);
  }
  
  // For 3 or more arguments, chain the comparisons
  SCM_List *current = args;
  while (current->next) {
    SCM *lhs = current->data;
    SCM *rhs = current->next->data;
    SCM *result = scm_c_gt_eq_number(lhs, rhs);
    if (!is_true(result)) {
      return scm_bool_false();
    }
    current = current->next;
  }
  return scm_bool_true();
}

SCM *scm_c_abs(SCM *arg) {
  assert(is_num(arg));
  int64_t val = (int64_t)arg->value;
  int64_t abs_val = val < 0 ? -val : val;
  return make_int(static_cast<int64_t>(abs_val));
}


// The elementary transcendental functions.
//
// None of these existed: (sin 0), (log 1), (exp 0) and the rest all raised "symbol not
// found", so a program doing any real numerical work could not run at all.
static SCM *math_unary(SCM *arg, const char *name, double (*fn)(double)) {
  if (!is_num(arg) && !is_float(arg) && !is_ratio(arg)) {
    eval_error("%s: expected number", name);
    return nullptr;
  }
  return scm_from_double(fn(scm_to_double(arg)));
}

SCM *scm_c_exp(SCM *arg) { return math_unary(arg, "exp", std::exp); }
SCM *scm_c_log(SCM *arg) {
  if (!is_num(arg) && !is_float(arg) && !is_ratio(arg)) {
    eval_error("log: expected number");
    return nullptr;
  }
  double v = scm_to_double(arg);
  if (v <= 0) {
    eval_error("log: argument must be positive");
    return nullptr;
  }
  return scm_from_double(std::log(v));
}
SCM *scm_c_sin(SCM *arg) { return math_unary(arg, "sin", std::sin); }
SCM *scm_c_cos(SCM *arg) { return math_unary(arg, "cos", std::cos); }
SCM *scm_c_tan(SCM *arg) { return math_unary(arg, "tan", std::tan); }
SCM *scm_c_asin(SCM *arg) { return math_unary(arg, "asin", std::asin); }
SCM *scm_c_acos(SCM *arg) { return math_unary(arg, "acos", std::acos); }

// (atan x) and (atan y x), the two-argument form being atan2.
SCM *scm_c_atan(SCM_List *args) {
  if (!args || !args->data) {
    eval_error("atan: requires at least 1 argument");
    return nullptr;
  }
  if (!is_num(args->data) && !is_float(args->data) && !is_ratio(args->data)) {
    eval_error("atan: expected number");
    return nullptr;
  }
  if (!args->next) {
    return scm_from_double(std::atan(scm_to_double(args->data)));
  }
  SCM *second = args->next->data;
  if (!is_num(second) && !is_float(second) && !is_ratio(second)) {
    eval_error("atan: expected number");
    return nullptr;
  }
  return scm_from_double(std::atan2(scm_to_double(args->data), scm_to_double(second)));
}

SCM *scm_c_sqrt(SCM *arg) {
  if (!is_num(arg) && !is_float(arg) && !is_ratio(arg)) {
    eval_error("sqrt: expected number");
    return nullptr;
  }
  double val = scm_to_double(arg);
  if (val < 0) {
    eval_error("sqrt: negative argument");
    return nullptr;
  }
  double result = std::sqrt(val);
  return scm_from_double(result);
}

// --- Rounding and exactness (Guile 1.8 compatible) -------------------------
//
// Guile 1.8 returns an inexact result for these when the argument is inexact,
// and an exact one when it is exact: (floor 2.7) => 2.0 but (floor 7/2) => 3.
// pscm has no bignum, so an exact rational is floored as a ratio.

static SCM *round_with(SCM *arg, const char *name, double (*fn)(double)) {
  if (is_float(arg)) {
    return scm_from_double(fn(ptr_to_double(arg->value)));
  }
  if (is_num(arg)) {
    return make_int(static_cast<int64_t>(reinterpret_cast<intptr_t>(arg->value)));
  }
  if (is_ratio(arg)) {
    SCM_Rational *r = (SCM_Rational *)arg->value;
    int64_t q = r->numerator / r->denominator;
    // Truncation toward zero; adjust to the requested direction.
    int64_t rem = r->numerator % r->denominator;
    if (rem != 0) {
      bool neg = (r->numerator < 0) != (r->denominator < 0);
      double exact = (double)r->numerator / (double)r->denominator;
      double rounded = fn(exact);
      return make_int(static_cast<int64_t>(rounded));
    }
    return make_int(q);
  }
  eval_error("%s: expected number", name);
  return nullptr;
}

static double fn_floor(double v) { return std::floor(v); }
static double fn_ceiling(double v) { return std::ceil(v); }
static double fn_truncate(double v) { return std::trunc(v); }
static double fn_round(double v) {
  // Scheme rounds half to even; C's round() rounds half away from zero.
  double fl = std::floor(v);
  double diff = v - fl;
  if (diff > 0.5) return fl + 1;
  if (diff < 0.5) return fl;
  return (std::fmod(fl, 2.0) == 0.0) ? fl : fl + 1;
}

SCM *scm_c_floor(SCM *arg) { return round_with(arg, "floor", fn_floor); }
SCM *scm_c_ceiling(SCM *arg) { return round_with(arg, "ceiling", fn_ceiling); }
SCM *scm_c_truncate(SCM *arg) { return round_with(arg, "truncate", fn_truncate); }
SCM *scm_c_round(SCM *arg) { return round_with(arg, "round", fn_round); }

SCM *scm_c_exact_to_inexact(SCM *arg) {
  if (!is_num(arg) && !is_float(arg) && !is_ratio(arg)) {
    eval_error("exact->inexact: expected number");
    return nullptr;
  }
  if (is_float(arg)) {
    return arg;
  }
  return scm_from_double(scm_to_double(arg));
}

SCM *scm_c_inexact_to_exact(SCM *arg) {
  if (!is_float(arg)) {
    if (is_num(arg) || is_ratio(arg)) {
      return arg;
    }
    eval_error("inexact->exact: expected number");
    return nullptr;
  }
  double v = ptr_to_double(arg->value);
  if (v == std::floor(v) && std::abs(v) < 9.2e18) {
    return make_int(static_cast<int64_t>(v));
  }
  // Approximate the fraction as n/d using a bounded continued fraction, which
  // is what Guile reports for values like 0.1 => 1/10.
  int64_t n = 0, d = 1;
  int64_t h1 = 1, h2 = 0, k1 = 0, k2 = 1;
  double x = v;
  for (int i = 0; i < 32; i++) {
    int64_t a = static_cast<int64_t>(std::floor(x));
    n = a * h1 + h2;
    d = a * k1 + k2;
    if (d != 0 && std::abs(v - (double)n / (double)d) < 1e-12) {
      break;
    }
    h2 = h1; h1 = n;
    k2 = k1; k1 = d;
    double frac = x - (double)a;
    if (frac == 0.0) {
      break;
    }
    x = 1.0 / frac;
    if (std::abs(x) > 1e15) {
      break;
    }
  }
  if (d <= 0) {
    return make_int(static_cast<int64_t>(v));
  }
  return scm_make_ratio(n, d);
}

bool _number_eq(SCM *lhs, SCM *rhs) {
  if (needs_float_promotion(lhs, rhs)) {
    double d_lhs = scm_to_double(lhs);
    double d_rhs = scm_to_double(rhs);
    return d_lhs == d_rhs;
  }
  auto ret = BinaryOperator<EqOp<bool, int64_t>>::run(lhs, rhs);
  return is_true(ret);
}

SCM *_create_num(int64_t val) {
  return make_int(static_cast<int64_t>(val));
}

// Helper function to compute GCD
static int64_t gcd(int64_t a, int64_t b) {
  a = a < 0 ? -a : a;
  b = b < 0 ? -b : b;
  while (b != 0) {
    int64_t temp = b;
    b = a % b;
    a = temp;
  }
  return a;
}

// gcd: Return the greatest common divisor of the arguments
// R5RS: (gcd n1 ...) -> integer
SCM *scm_c_gcd(SCM_List *args) {
  if (!args || !args->data) {
    // gcd with no arguments returns 0 (R5RS)
    return _create_num(0);
  }
  
  SCM *first = args->data;
  if (!is_num(first)) {
    eval_error("gcd: expected integer");
    return nullptr;
  }
  
  int64_t result = (int64_t)first->value;
  result = result < 0 ? -result : result;  // abs
  
  SCM_List *current = args->next;
  while (current) {
    SCM *arg = current->data;
    if (!is_num(arg)) {
      eval_error("gcd: expected integer");
      return nullptr;
    }
    int64_t val = (int64_t)arg->value;
    result = gcd(result, val);
    current = current->next;
  }
  
  return _create_num(result);
}

// lcm: Return the least common multiple of the arguments
// R5RS: (lcm n1 ...) -> integer
// lcm(a,b) = |a*b| / gcd(a,b)
SCM *scm_c_lcm(SCM_List *args) {
  if (!args || !args->data) {
    // lcm with no arguments returns 1 (R5RS)
    return _create_num(1);
  }
  
  SCM *first = args->data;
  if (!is_num(first)) {
    eval_error("lcm: expected integer");
    return nullptr;
  }
  
  int64_t result = (int64_t)first->value;
  result = result < 0 ? -result : result;  // abs
  
  SCM_List *current = args->next;
  while (current) {
    SCM *arg = current->data;
    if (!is_num(arg)) {
      eval_error("lcm: expected integer");
      return nullptr;
    }
    int64_t val = (int64_t)arg->value;
    val = val < 0 ? -val : val;  // abs
    
    // lcm(a,b) = |a*b| / gcd(a,b)
    // But we need to avoid overflow, so compute as: (a / gcd(a,b)) * b
    int64_t g = gcd(result, val);
    if (g == 0) {
      return _create_num(0);
    }
    result = (result / g) * val;
    current = current->next;
  }
  
  return _create_num(result);
}

// Create a rational number (fraction)
// numerator / denominator: the parts of a rational, or the number itself over 1.
SCM *scm_c_numerator(SCM *v) {
  if (is_ratio(v)) {
    return _create_num(as<SCM_Rational>(v)->numerator);
  }
  if (is_num(v)) {
    return v;
  }
  eval_error("numerator: expected a rational number");
  return nullptr;
}

SCM *scm_c_denominator(SCM *v) {
  if (is_ratio(v)) {
    return _create_num(as<SCM_Rational>(v)->denominator);
  }
  if (is_num(v)) {
    return _create_num(1);
  }
  eval_error("denominator: expected a rational number");
  return nullptr;
}

SCM *scm_make_ratio(int64_t numerator, int64_t denominator) {
  if (denominator == 0) {
    eval_error("make-ratio: division by zero");
    return nullptr;
  }
  
  // Handle special cases
  if (numerator == 0) {
    return _create_num(0);
  }
  
  // Normalize sign: denominator should be positive
  if (denominator < 0) {
    numerator = -numerator;
    denominator = -denominator;
  }
  
  // Simplify the fraction using GCD
  int64_t g = gcd(numerator, denominator);
  numerator /= g;
  denominator /= g;
  
  // If denominator is 1, return an integer
  if (denominator == 1) {
    return _create_num(numerator);
  }
  
  // Create rational number
  SCM_Rational *rat = gc_new<SCM_Rational>(GC_NUMBER);
  rat->numerator = numerator;
  rat->denominator = denominator;
  
  SCM *data = wrap((SCM_Rational *)rat);
  return data;
}

// max: Return the maximum of the arguments
SCM *scm_c_max(SCM_List *args) {
  if (!args || !args->data) {
    eval_error("max: requires at least 1 argument");
    return nullptr;
  }
  
  SCM *first = args->data;
  if (!is_num(first) && !is_float(first) && !is_ratio(first)) {
    eval_error("max: expected number");
    return nullptr;
  }
  
  double max_val = scm_to_double(first);
  bool all_int = is_num(first);
  
  SCM_List *current = args->next;
  while (current) {
    SCM *arg = current->data;
    if (!is_num(arg) && !is_float(arg) && !is_ratio(arg)) {
      eval_error("max: expected number");
      return nullptr;
    }
    if (!is_num(arg)) {
      all_int = false;
    }
    double val = scm_to_double(arg);
    if (val > max_val) {
      max_val = val;
    }
    if (!current->next || is_nil(wrap(current->next))) {
      break;
    }
    current = current->next;
  }
  
  if (all_int && max_val == (double)(int64_t)max_val) {
    return _create_num((int64_t)max_val);
  }
  return scm_from_double(max_val);
}

// min: Return the minimum of the arguments
SCM *scm_c_min(SCM_List *args) {
  if (!args || !args->data) {
    eval_error("min: requires at least 1 argument");
    return nullptr;
  }
  
  SCM *first = args->data;
  if (!is_num(first) && !is_float(first) && !is_ratio(first)) {
    eval_error("min: expected number");
    return nullptr;
  }
  
  double min_val = scm_to_double(first);
  bool all_int = is_num(first);
  
  SCM_List *current = args->next;
  while (current) {
    SCM *arg = current->data;
    if (!is_num(arg) && !is_float(arg) && !is_ratio(arg)) {
      eval_error("min: expected number");
      return nullptr;
    }
    if (!is_num(arg)) {
      all_int = false;
    }
    double val = scm_to_double(arg);
    if (val < min_val) {
      min_val = val;
    }
    if (!current->next || is_nil(wrap(current->next))) {
      break;
    }
    current = current->next;
  }
  
  if (all_int && min_val == (double)(int64_t)min_val) {
    return _create_num((int64_t)min_val);
  }
  return scm_from_double(min_val);
}

SCM *scm_c_expt(SCM *base, SCM *exp) {
  if (!is_num(base) && !is_float(base) && !is_ratio(base)) {
    type_error(base, "number");
    return nullptr;
  }
  if (!is_num(exp) && !is_float(exp) && !is_ratio(exp)) {
    type_error(exp, "number");
    return nullptr;
  }

  // Floats go through libm.
  //
  // This read `base->value` and `exp->value` as int64 unconditionally, which for a
  // float is its *bit pattern*: (expt 2.0 0.5) turned 0.5 into 4602678819172646912
  // and spun in the multiply loop until it was killed. Any float exponent did that.
  if (is_float(base) || is_float(exp)) {
    double b = is_float(base) ? ptr_to_double(base->value) : (double)(int64_t)base->value;
    double e = is_float(exp) ? ptr_to_double(exp->value) : (double)(int64_t)exp->value;
    return scm_from_double(pow(b, e));
  }

  bool base_is_ratio = is_ratio(base);
  bool exp_is_ratio = is_ratio(exp);
  if (exp_is_ratio) {
    // A fractional exponent only has a float answer here.
    double b = base_is_ratio
                   ? (double)as<SCM_Rational>(base)->numerator / (double)as<SCM_Rational>(base)->denominator
                   : (double)(int64_t)base->value;
    double e = (double)as<SCM_Rational>(exp)->numerator / (double)as<SCM_Rational>(exp)->denominator;
    return scm_from_double(pow(b, e));
  }

  int64_t n2 = (int64_t)exp->value;
  int64_t num = base_is_ratio ? (int64_t)as<SCM_Rational>(base)->numerator : (int64_t)base->value;
  int64_t den = base_is_ratio ? (int64_t)as<SCM_Rational>(base)->denominator : 1;

  bool is_negative = n2 < 0;
  uint64_t power = is_negative ? (uint64_t)(-(n2 + 1)) + 1 : (uint64_t)n2;

  // Exact integer power by squaring, on numerator and denominator separately.
  int64_t rnum = 1, rden = 1;
  int64_t bnum = num, bden = den;
  for (uint64_t p = power; p > 0; p >>= 1) {
    if (p & 1) {
      rnum *= bnum;
      rden *= bden;
    }
    if (p > 1) {
      bnum *= bnum;
      bden *= bden;
    }
  }
  if (is_negative) {
    if (rnum == 0) {
      // Guile 1.8 answers (expt 0 -1) with 0 rather than raising, even though
      // (/ 1 0) is an error there and here. Matched deliberately: the goal is to
      // be a replacement for it, quirks included.
      return _create_num(0);
    }
    // x^-n = (den/num)^n: invert, then normalise, so (expt 2 -1) is 1/2.
    std::swap(rnum, rden);
    return scm_make_ratio(rnum, rden);
  }
  return scm_make_ratio(rnum, rden);
}

SCM *scm_c_div(SCM_List *args) {
  // (/) -> 1
  if (!args || !args->data) {
    return _create_num(1);
  }
  
  SCM *first = args->data;
  if (!is_num(first) && !is_float(first) && !is_ratio(first)) {
    eval_error("/: expected number");
    return nullptr;
  }
  
  // Single argument: (/ n) -> 1/n
  if (!args->next) {
    if (is_num(first)) {
      int64_t n = (int64_t)first->value;
      if (n == 0) {
        eval_error("/: division by zero");
        return nullptr;
      }
      // (/ 2) = 1/2, so return scm_make_ratio(1, 2)
      return scm_make_ratio(1, n);
    } else if (is_ratio(first)) {
      SCM_Rational *rat = as<SCM_Rational>(first);
      if (rat->numerator == 0) {
        eval_error("/: division by zero");
        return nullptr;
      }
      // (/ a/b) = 1/(a/b) = b/a
      return scm_make_ratio(rat->denominator, rat->numerator);
    } else {
      double val = scm_to_double(first);
      if (val == 0.0) {
        eval_error("/: division by zero");
        return nullptr;
      }
      return scm_from_double(1.0 / val);
    }
  }
  
  // Multiple arguments: (/ n1 n2 n3 ...) -> n1 / n2 / n3 / ...
  // Start with the first argument as the result
  int64_t result_num, result_den;
  if (is_num(first)) {
    result_num = (int64_t)first->value;
    result_den = 1;
  } else if (is_ratio(first)) {
    SCM_Rational *rat = as<SCM_Rational>(first);
    result_num = rat->numerator;
    result_den = rat->denominator;
  } else {
    // For floats, use float arithmetic throughout
    double result = scm_to_double(first);
    SCM_List *current = args->next;
    while (current) {
      SCM *arg = current->data;
      if (!is_num(arg) && !is_float(arg) && !is_ratio(arg)) {
        eval_error("/: expected number");
        return nullptr;
      }
      double divisor = scm_to_double(arg);
      if (divisor == 0.0) {
        eval_error("/: division by zero");
        return nullptr;
      }
      result /= divisor;
      current = current->next;
    }
    return scm_from_double(result);
  }
  
  // Process remaining arguments: divide result by each
  SCM_List *current = args->next;
  while (current) {
    SCM *arg = current->data;
    if (!is_num(arg) && !is_float(arg) && !is_ratio(arg)) {
      eval_error("/: expected number");
      return nullptr;
    }
    
    int64_t div_num, div_den;
    if (is_num(arg)) {
      div_num = (int64_t)arg->value;
      div_den = 1;
    } else if (is_ratio(arg)) {
      SCM_Rational *rat = as<SCM_Rational>(arg);
      div_num = rat->numerator;
      div_den = rat->denominator;
    } else {
      // For floats, switch to float arithmetic
      double result = (double)result_num / (double)result_den;
      while (current) {
        result /= scm_to_double(current->data);
        current = current->next;
      }
      return scm_from_double(result);
    }
    
    if (div_num == 0) {
      eval_error("/: division by zero");
      return nullptr;
    }
    
    // (result_num/result_den) / (div_num/div_den) = (result_num * div_den) / (result_den * div_num)
    result_num = result_num * div_den;
    result_den = result_den * div_num;
    
    current = current->next;
  }
  
  return scm_make_ratio(result_num, result_den);
}

SCM *scm_c_quotient(SCM *n1, SCM *n2) {
  if (!is_num(n1)) {
    eval_error("quotient: expected integer");
    return nullptr;
  }
  if (!is_num(n2)) {
    eval_error("quotient: expected integer");
    return nullptr;
  }
  
  int64_t num1 = (int64_t)n1->value;
  int64_t num2 = (int64_t)n2->value;
  
  if (num2 == 0) {
    eval_error("quotient: division by zero");
    return nullptr;
  }
  
  return _create_num(num1 / num2);
}

SCM *scm_c_modulo(SCM *n1, SCM *n2) {
  if (!is_num(n1)) {
    eval_error("modulo: expected integer");
    return nullptr;
  }
  if (!is_num(n2)) {
    eval_error("modulo: expected integer");
    return nullptr;
  }
  
  int64_t num1 = (int64_t)n1->value;
  int64_t num2 = (int64_t)n2->value;
  
  if (num2 == 0) {
    eval_error("modulo: division by zero");
    return nullptr;
  }
  
  int64_t m = num1 / num2;
  int64_t ret = num1 - num2 * m;
  
  // Adjust sign according to Scheme's modulo semantics
  if (ret > 0 && num2 < 0) {
    ret += num2;
  } else if (ret < 0 && num2 > 0) {
    ret += num2;
  }
  
  return _create_num(ret);
}

SCM *scm_c_remainder(SCM *n1, SCM *n2) {
  if (!is_num(n1)) {
    eval_error("remainder: expected integer");
    return nullptr;
  }
  if (!is_num(n2)) {
    eval_error("remainder: expected integer");
    return nullptr;
  }
  
  int64_t num1 = (int64_t)n1->value;
  int64_t num2 = (int64_t)n2->value;
  
  if (num2 == 0) {
    eval_error("remainder: division by zero");
    return nullptr;
  }
  
  int64_t m = num1 / num2;
  return _create_num(num1 - num2 * m);
}

// (provided? feature) -- does this implementation provide FEATURE?
//
// Guile answers from a feature list. Only a handful are meaningful here, and the ones that
// matter are the numeric ones: ice-9/format.scm asks (provided? 'inexact) before using
// flonums and (provided? 'complex) before complex numbers, so answering honestly keeps it on
// the code paths pscm can run.
SCM *scm_c_is_provided(SCM *feature) {
  if (!is_sym(feature)) return scm_bool_false();
  const char *name = as<SCM_Symbol>(feature)->data;
  if (!name) return scm_bool_false();
  static const char *provided[] = {
    "inexact", "exact-closed", "exact-complex", "rationalize", "srfi-4", "srfi-6",
    "srfi-13", "srfi-14", "srfi-17", "full-continuations", "small-integers",
    "char-ready?", "guile", nullptr
  };
  for (int i = 0; provided[i]; i++) {
    if (strcmp(name, provided[i]) == 0) return scm_bool_true();
  }
  // Not provided: 'complex (no complex numbers), 'threads, 'regexp, 'posix -- and anything
  // else, so a library falls back to the portable path.
  return scm_bool_false();
}

// Bitwise operations: logior, logand, logxor, lognot, logtest, ash, bitwise-*.
//
// Guile has these in libguile/numbers.c and ice-9/poe.scm mixes hash values with logior, so a
// program using any of them failed to load. The arguments are integers here; Guile also
// accepts inexact integers and does bignum arithmetic, neither of which these need.
static bool int_arg(SCM *x, long long *out) {
  if (!x || !is_num(x)) return false;
  *out = (long long)(intptr_t)x->value;
  return true;
}

SCM *scm_c_logior(SCM_List *args) {
  long long acc = 0, v;
  for (SCM_List *l = args; l && l->data; l = l->next) {
    if (!int_arg(l->data, &v)) { eval_error("logior: expected an integer"); return nullptr; }
    acc |= v;
  }
  return make_int(acc);
}

SCM *scm_c_logand(SCM_List *args) {
  long long acc = -1, v;
  for (SCM_List *l = args; l && l->data; l = l->next) {
    if (!int_arg(l->data, &v)) { eval_error("logand: expected an integer"); return nullptr; }
    acc &= v;
  }
  return make_int(acc);
}

SCM *scm_c_logxor(SCM_List *args) {
  long long acc = 0, v;
  for (SCM_List *l = args; l && l->data; l = l->next) {
    if (!int_arg(l->data, &v)) { eval_error("logxor: expected an integer"); return nullptr; }
    acc ^= v;
  }
  return make_int(acc);
}

SCM *scm_c_lognot(SCM *x) {
  long long v;
  if (!int_arg(x, &v)) { eval_error("lognot: expected an integer"); return nullptr; }
  return make_int(~v);
}

SCM *scm_c_logtest(SCM *a, SCM *b) {
  long long x, y;
  if (!int_arg(a, &x) || !int_arg(b, &y)) return scm_bool_false();
  return (x & y) ? scm_bool_true() : scm_bool_false();
}

// (ash n count) -- arithmetic shift, negative counts shifting right.
SCM *scm_c_ash(SCM *n_arg, SCM *count_arg) {
  long long n, count;
  if (!int_arg(n_arg, &n) || !int_arg(count_arg, &count)) {
    eval_error("ash: expected integers");
    return nullptr;
  }
  if (count < 0) return make_int(n >> (-count));
  return make_int(n << count);
}

// (hashq obj [size]) -- a hash of OBJ, for use with hashq-ref and friends.
//
// pscm had the hashq-* table operations but not the function that produces the hash they are
// keyed on, so (ice-9 poe), which mixes hash values with logior, could not load. eq? semantics:
// interned symbols hash by name, numbers by value, anything else by address.
static unsigned long hash_mix(unsigned long h, unsigned long v) {
  h ^= v + 0x9e3779b9UL + (h << 6) + (h >> 2);
  return h;
}

SCM *scm_c_hashq(SCM_List *args) {
  if (!args || !args->data) {
    eval_error("hashq: expected an object");
    return nullptr;
  }
  SCM *obj = args->data;
  unsigned long h = 0;
  if (is_sym(obj)) {
    const char *n = as<SCM_Symbol>(obj)->data;
    while (n && *n) h = hash_mix(h, (unsigned char)*n++);
  } else if (is_num(obj)) {
    h = hash_mix(0, (unsigned long)(intptr_t)obj->value);
  } else if (is_str(obj)) {
    const char *n = as<SCM_String>(obj)->data;
    while (n && *n) h = hash_mix(h, (unsigned char)*n++);
  } else {
    h = hash_mix(0, (unsigned long)(uintptr_t)obj);
  }
  long long size = 0;
  if (args->next && args->next->data && is_num(args->next->data)) {
    size = (long long)(intptr_t)args->next->data->value;
  }
  if (size > 0) h = h % (unsigned long)size;
  return make_int((int64_t)(h & 0x7fffffff));
}

void init_number() {
  scm_define_function("provided?", 1, 0, 0, scm_c_is_provided);
  scm_define_function("positive?", 1, 0, 0, scm_c_is_positive);
  scm_define_function("negative?", 1, 0, 0, scm_c_is_negative);
  scm_define_function("zero?", 1, 0, 0, scm_c_is_zero);
  scm_define_function("odd?", 1, 0, 0, scm_c_is_odd);
  scm_define_function("even?", 1, 0, 0, scm_c_is_even);
  scm_define_generic_function("+", scm_c_add_number, _create_num(0));
  scm_define_function("numerator", 1, 0, 0, scm_c_numerator);
  scm_define_function("denominator", 1, 0, 0, scm_c_denominator);
  scm_define_vararg_function("=", scm_c_eq_chain);
  scm_define_vararg_function("-", scm_c_minus_wrapper);
  scm_define_generic_function("*", scm_c_mul_number, _create_num(1));
  scm_define_vararg_function("/", scm_c_div);
  scm_define_vararg_function("<=", scm_c_le_chain);
  scm_define_vararg_function(">=", scm_c_ge_chain);
  scm_define_vararg_function("<", scm_c_lt_chain);
  scm_define_vararg_function(">", scm_c_gt_chain);
  scm_define_function("abs", 1, 0, 0, scm_c_abs);
  scm_define_function("floor", 1, 0, 0, scm_c_floor);
  scm_define_function("ceiling", 1, 0, 0, scm_c_ceiling);
  scm_define_function("truncate", 1, 0, 0, scm_c_truncate);
  scm_define_function("round", 1, 0, 0, scm_c_round);
  scm_define_function("exact->inexact", 1, 0, 0, scm_c_exact_to_inexact);
  scm_define_function("inexact->exact", 1, 0, 0, scm_c_inexact_to_exact);
  scm_define_function("sqrt", 1, 0, 0, scm_c_sqrt);
  scm_define_function("exp", 1, 0, 0, scm_c_exp);
  scm_define_function("log", 1, 0, 0, scm_c_log);
  scm_define_function("sin", 1, 0, 0, scm_c_sin);
  scm_define_function("cos", 1, 0, 0, scm_c_cos);
  scm_define_function("tan", 1, 0, 0, scm_c_tan);
  scm_define_function("asin", 1, 0, 0, scm_c_asin);
  scm_define_function("acos", 1, 0, 0, scm_c_acos);
  scm_define_function("atan", -2, 0, 0, scm_c_atan);
  scm_define_function("expt", 2, 0, 0, scm_c_expt);
  scm_define_vararg_function("logior", scm_c_logior);
  scm_define_vararg_function("logand", scm_c_logand);
  scm_define_vararg_function("logxor", scm_c_logxor);
  scm_define_function("lognot", 1, 0, 0, scm_c_lognot);
  scm_define_function("logtest", 2, 0, 0, scm_c_logtest);
  scm_define_function("ash", 2, 0, 0, scm_c_ash);
  scm_define_vararg_function("hashq", scm_c_hashq);
  scm_define_vararg_function("hashv", scm_c_hashq);
  scm_define_vararg_function("hash", scm_c_hashq);
  scm_define_vararg_function("max", scm_c_max);
  scm_define_vararg_function("min", scm_c_min);
  scm_define_function("quotient", 2, 0, 0, scm_c_quotient);
  scm_define_function("modulo", 2, 0, 0, scm_c_modulo);
  scm_define_function("remainder", 2, 0, 0, scm_c_remainder);
  scm_define_vararg_function("gcd", scm_c_gcd);
  scm_define_vararg_function("lcm", scm_c_lcm);
}