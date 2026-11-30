#include "pscm.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Helper function to set source location
void set_source_location(SCM *scm, const char *filename, int line, int column) {
  if (!scm) return;
  if (!scm->source_loc) {
    scm->source_loc = new SCM_SourceLocation();
    scm->source_loc->filename = nullptr;
  }
  // strdup: the caller may free the filename later (e.g. module.cc scm_resolve_module
  // frees the path after scm_c_primitive_load), so we must hold our own copy.
  //
  // The same pointer check also covers re-setting the location with the very
  // string we already hold. Compare first, copy, then release -- freeing
  // before strdup would read freed memory whenever the caller passes back the
  // buffer we returned from get_source_location_str().
  if (filename && scm->source_loc->filename != filename) {
    char *fn_copy = strdup(filename);
    if (scm->source_loc->filename) {
      free((void *)scm->source_loc->filename);
    }
    scm->source_loc->filename = fn_copy;
  }
  scm->source_loc->line = line;
  scm->source_loc->column = column;
}

// Helper function to copy source location from one node to another
void copy_source_location(SCM *dest, SCM *src) {
  if (!dest || !src || !src->source_loc) return;

  // A macro expansion can hand us the same node twice -- the recursive walk
  // below aligns dest and src child by child, and the two trees share nodes
  // often enough that dest == src does happen in practice (observed while
  // expanding mix_tests2.scm). Copying onto itself is a no-op, but the code
  // below would otherwise free the filename and then strdup() the very same
  // pointer: a heap-use-after-free that ASan reports at strdup.
  if (dest == src) return;
  if (!dest->source_loc) {
    dest->source_loc = new SCM_SourceLocation();
  }

  // Take the copy before releasing the old one. Even with the dest == src
  // guard above, dest and src can still alias the same filename pointer (two
  // nodes pointing at one strdup'd string), and freeing first would leave
  // strdup reading freed memory.
  char *fn_copy = src->source_loc->filename ? strdup(src->source_loc->filename) : nullptr;

  if (dest->source_loc->filename) {
    free((void *)dest->source_loc->filename);
  }
  dest->source_loc->filename = fn_copy;
  dest->source_loc->line = src->source_loc->line;
  dest->source_loc->column = src->source_loc->column;
}

// Helper function to recursively copy source location to all nodes in a tree
void copy_source_location_recursive(SCM *dest, SCM *src) {
  if (!dest || !src || !src->source_loc) return;
  if (dest == src) return;

  // Copy to current node
  copy_source_location(dest, src);

  // If both are lists, recursively copy to children
  if (is_pair(dest) && is_pair(src)) {
    SCM_List *dest_list = (SCM_List *)dest->value;
    SCM_List *src_list = (SCM_List *)src->value;
    SCM_List *dest_current = dest_list;
    SCM_List *src_current = src_list;

    while (dest_current && src_current) {
      // The per-node guard lives in copy_source_location(), but checking here
      // as well keeps the walk from re-descending into a shared subtree.
      if (dest_current->data && src_current->data && dest_current->data != src_current->data) {
        copy_source_location_recursive(dest_current->data, src_current->data);
      }
      dest_current = dest_current->next;
      src_current = src_current->next;
    }
  }
}

// Helper function to get source location string
const char *get_source_location_str(SCM *scm) {
  if (!scm || !scm->source_loc) {
    return nullptr;
  }
  static char buffer[512];
  const char *filename = scm->source_loc->filename ? scm->source_loc->filename : "<unknown>";
  snprintf(buffer, sizeof(buffer), "%s:%d:%d", 
           filename,
           scm->source_loc->line,
           scm->source_loc->column);
  return buffer;
}

