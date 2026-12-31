/* uwgiven.h: known good patches read from tifxyz folders (uwgiven.c) for uw given (uwvol.c) */
#pragma once
#include <stdint.h>
typedef struct { float p[3], th; int part, m, c, r; } gnode;   /* voxels of the strip's level, angle about the centre line, whose, whole turns against its part's named point, column and row */
typedef struct { char name[200], group[64]; int patch, part, parts, how, num; int64_t a, b, at; float dev, out; } gpart;   /* one connected piece of a patch. how: 0 no number, 1 absolute, 2 within its group; nodes a .. b - 1; at: the node the number belongs to; dev: how far the patch's own points lie from the nodes' squares; out: share of its squares that face outwards */
typedef struct { char name[200], why[300]; int part, parts; int64_t nodes; float at[3]; } gaway;   /* a piece that cannot be used, and why (part -1: the whole patch) */
/* dir: folders with x.tif, y.tif, z.tif, on the disk or inside its *.zip files; table: lines NAME [abs N | rel GROUP K] [z y x], or "-"; map: z y x of the strip's level from the patches', 3 lines of 4 numbers; zlo, zhi: only what lies in these planes; listed: only patches that the table names;
   thin: how far off a point may lie when a fine patch is thinned; aside: what cannot be used goes on the list away and does not stop the run */
typedef struct { const char *dir, *table; double map[12]; int sense, hand, col0; bool aside, listed; float zlo, zhi, thin; void (*axis)(double, double *, double *); } gask;
/* nodes lie by column, then row, columns of different patches apart by two or more; bad: patches that do not close (said already; 0 with aside) */
int64_t uw_patches(const gask *H, gnode **nodes, gpart **parts, int *np, int *bad, gaway **away, int *naway);
float *uw_tiff(const char *path, int64_t *h, int64_t *w);   /* one channel, float32 or 8, 16, 32 bits whole numbers; plain, LZW or deflate; strips or tiles; null: not there */
