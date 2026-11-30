#include "pscm_api.h"
#include "gc.h"
#include <cstdio>
SCM *eval(SCM *ast) { return pscm_eval(ast); }
int main(){
  pscm_init();
  SCM* c = pscm_eval_string("(begin (define (make) (let ((v (list 1 2 3))) (lambda () v))) (define c (make)) c)");
  auto pr = cast<SCM_Procedure>(c);
  printf("c=%p env=%p\n", (void*)c, (void*)pr->env);
  auto e = pr->env;
  for (auto l = e->dummy.next; l; l = l->next) {
    printf("  entry key=%s value=%p magic_ok=%d\n", l->data->key, (void*)l->data->value,
      is_valid_block((char*)l->data->value - GC_HEADER_SIZE));
  }
  printf("--- gc ---\n");
  pscm_eval_string("(gc)");
  printf("c=%p env=%p\n", (void*)c, (void*)pr->env);
  e = pr->env;
  for (auto l = e->dummy.next; l; l = l->next) {
    printf("  entry key=%s value=%p magic_ok=%d\n", l->data->key, (void*)l->data->value,
      is_valid_block((char*)l->data->value - GC_HEADER_SIZE));
  }
  return 0;
}
