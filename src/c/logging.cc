#include <stdio.h>
#include <string.h>

void print_basename(const char *path) {
  auto len = strlen(path);
  int i = len;
  while (i > 0) {
    if (path[i] == '/') {
      i++;
      break;
    }
    i--;
  }
  // stderr, like every other diagnostic: see the note on SCM_LOGGING in pscm.h.
  for (int idx = i; idx <= len; idx++) {
    fputs((char[2]){path[idx], 0}, stderr);
  }
}
