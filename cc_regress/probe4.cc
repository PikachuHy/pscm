#include "pscm_api.h"
#include "gc.h"
#include <cstdio>
#include <cstring>
SCM *eval(SCM *ast) { return pscm_eval(ast); }
// 模拟 --test 模式：在栈上持有 c，然后 gc
int main(){
  pscm_init();
  SCM* c = pscm_eval_string("(begin (define (make) (let ((v (list 1 2 3))) (lambda () v))) (make))");
  printf("c=%p\n", (void*)c);
  pscm_eval_string("(gc)");
  auto pr = cast<SCM_Procedure>(c);
  printf("after gc: env=%p\n", (void*)pr->env);
  for (auto l = pr->env->dummy.next; l; l = l->next)
    printf("  %s -> %p magic=%d\n", l->data->key, (void*)l->data->value,
      is_valid_block((char*)l->data->value - GC_HEADER_SIZE));
  return 0;
}
