/* uwalong.h: a slab for uw_along (uwalong.c): windings x 65536 (INT32_MIN: not read), bytes to work in (0 before, 7 after where the sheet said it), v3's phase or null, papyrus as one or two sets of planes, a bit a cell */
#pragma once
#include <stdint.h>
typedef struct { int32_t *w; uint8_t *k; const int8_t *phase; int64_t n[3]; double o[3]; const uint8_t *pap[2]; int64_t at[2][3], pn[2][3]; float sense; int rounds, steps; void (*axis)(double z, double *y, double *x); } uwalong;
enum { HELD = 6 };   /* inside uw fill only: held to the slab before */
void uw_along(uwalong *a);
