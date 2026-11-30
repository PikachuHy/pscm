#include "pscm_api.h"
#include <cstdio>
SCM *eval(SCM *ast) { return pscm_eval(ast); }
static void show(const char* label, const char* code){
  SCM* r = pscm_eval_string(code);
  printf("%s => ", label);
  if (r) { print_ast(r, true); printf("\n"); }
  else { printf("NULL/%s\n", pscm_get_last_error_message()); }
}
int main(){
  pscm_init();
  pscm_eval_string("(define (make) (let ((v (list 1 2 3))) (lambda () v)))");
  pscm_eval_string("(define c (make))");
  show("before", "(c)");
  pscm_eval_string("(gc)");
  show("after ", "(c)");
  return 0;
}
