/* uwout.h: files written loudly. uw_new: open for writing or stop; uw_end: close a written file, and stop if any byte of it did not get there (a full disk shows in ferror or in the last flush, and only there) */
#pragma once
#include <stdio.h>
#include <stdlib.h>
static inline FILE *uw_new(const char *p, const char *mode)
{
    FILE *f = fopen(p, mode);
    if (!f) fprintf(stderr, "uw: cannot write %s\n", p), exit(1);
    return f;
}
static inline void uw_end(FILE *f, const char *p)
{
    const int bad = !f || ferror(f);
    if ((f && fclose(f)) || bad) fprintf(stderr, "uw: cannot write all of %s (is the disk full?)\n", p), exit(1);
}
