#include "pscm_api.h"
#include "gc.h"
#include <cstdio>
SCM *eval(SCM *ast) { return pscm_eval(ast); }
int main(){
  printf("sizeof(SCM_Environment)=%zu  sizeof(GCBlock)=%zu GC_HEADER_SIZE=%zu\n",
         sizeof(SCM_Environment), sizeof(GCBlock), (size_t)GC_HEADER_SIZE);
  printf("sizeof(SCM_Procedure)=%zu sizeof(SCM)=%zu sizeof(SCM_List)=%zu\n",
         sizeof(SCM_Procedure), sizeof(SCM), sizeof(SCM_List));
  return 0;
}
