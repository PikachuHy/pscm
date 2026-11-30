#include "pscm_api.h"
#include <cstdio>
SCM *eval(SCM *ast) { return pscm_eval(ast); }
int main(){
  pscm_init();
  SCM* c = pscm_eval_string("(begin (define (make) (let ((v (list 1 2 3))) (lambda () v))) (make))");
  printf("c on stack at %p\n", (void*)&c);
  pscm_eval_string("(gc)");
  return 0;
}
