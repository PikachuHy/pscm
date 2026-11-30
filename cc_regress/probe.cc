#include "pscm_api.h"
#include <cstdio>
#include <cstdlib>
SCM *eval(SCM *ast) { return pscm_eval(ast); }
int main(){
  pscm_init();
  pscm_eval_string("(define (make) (let ((v (list 1 2 3))) (lambda () v)))");
  pscm_eval_string("(define c (make))");
  // 检查 c 是不是 procedure，env 是否非空
  SCM* r = pscm_eval_string("(c)");
  printf("before gc: %s\n", r ? "nonnull" : "NULL");
  pscm_eval_string("(gc)");
  r = pscm_eval_string("(c)");
  printf("after  gc: %s\n", r ? "nonnull" : "NULL");
  if (r) { print_ast(r, true); printf("\n"); }
  return 0;
}
