/* uwgiven.h: known good patches read from tifxyz folders (uwgiven.c) for uw given (uwvol.c) */
#pragma once
#include <stdint.h>
typedef struct { float p[3], th; int part, m, c, r; } gnode;   /* voxels of the strip's level, angle about the centre line, whose, whole turns against its part's named point, column and row */
typedef struct { char name[200], group[64]; int patch, part, parts, how, num; int64_t a, b, at; float dev, out; } gpart;   /* one connected piece of a patch. how: 0 no number, 1 absolute, 2 within its group; nodes a .. b - 1; at: the node the number belongs to; dev: how far the patch's own points lie from the nodes' squares; out: share of its squares that face outwards */
/* every folder of dir with x.tif, y.tif, z.tif; table: lines NAME [abs N | rel GROUP K] [z y x], or "-". Nodes lie by column, then row, columns of different patches apart by two or more; the number of nodes that make no square with others in *lone; bad: patches that do not close (said already) */
int64_t uw_patches(const char *dir, const char *table, double scale, int sense, int hand, void (*axis)(double, double *, double *), int col0, gnode **nodes, gpart **parts, int *np, int *bad);
float *uw_tiff(const char *path, int64_t *h, int64_t *w);   /* one channel, float32 or 8, 16, 32 bits whole numbers; plain, LZW or deflate; strips or tiles; null: not there */
