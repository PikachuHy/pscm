#include "pscm_api.h"
#include <cstdio>
SCM *eval(SCM *ast) { return pscm_eval(ast); }
int main(){
  pscm_init();
  SCM* c = pscm_eval_string("(begin (define (make) (let ((v (list 1 2 3))) (lambda () v))) (make))");
  auto pr = cast<SCM_Procedure>(c);
  fprintf(stderr, "TARGET env=%p\\n", (void*)pr->env);
  pscm_eval_string("(gc)");
  return 0;
}
