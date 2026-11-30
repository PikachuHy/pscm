#include "pscm_api.h"
#include <cstdio>
SCM *eval(SCM *ast) { return pscm_eval(ast); }
int main(){
  pscm_init();
  SCM* c = pscm_eval_string("(begin (define (make) (let ((v (list 1 2 3))) (lambda () v))) (make))");
  auto pr = cast<SCM_Procedure>(c);
  fprintf(stderr, "c=%p env=%p\n", (void*)c, (void*)pr->env);
  for (auto l = pr->env->dummy.next; l; l=l->next) fprintf(stderr,"  pre %s\n", l->data->key);
  pscm_eval_string("(gc)");
  int n=0; for (auto l = pr->env->dummy.next; l; l=l->next) n++;
  fprintf(stderr, "after gc: entries=%d\n", n);
  return 0;
}
