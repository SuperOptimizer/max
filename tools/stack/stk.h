/* stk.h: a stack of layers: WSM's tiles as uw keep stores them, the CT's sheet directions (uw norms), threads. A layer number S grows by one a sheet along +y; no centre line anywhere. */
#pragma once
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "../uw/uwio.h"
#include "../uw/uwpar.h"
#include "../uw/volcomp.h"
enum { H = 96, C = 4, CV = 8, VC = 128, SZ_ = 3, SY = 23, NCH = SZ_ * SY * SY };   /* a tile's half-resolution cells; those in a grid cell; its voxels; uw keep's shards */
typedef struct { int g[3]; int64_t o[3]; int8_t s; float *phi; uint8_t *b, *fg; float *cm; } tile;   /* o: voxels; s: the sign that makes the phase grow along +y */
typedef struct { const char *dir; tile *T; int n, no[3], *at; } tset;
static inline double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec; }
static inline void *xa(size_t n) { void *p = calloc(n ? n : 1, 1); if (!p) fprintf(stderr, "stk: no memory for %.2f GB\n", (double)n / 1e9), exit(1); return p; }
static inline _Noreturn void die(const char *m, const char *a) { fprintf(stderr, "stk: %s %s\n", m, a ? a : ""); exit(1); }
static inline float wrf(float a) { return a - rintf(a); }

static int by_g(const void *a, const void *b) { const tile *x = a, *y = b; for (int k = 0; k < 3; k++) if (x->g[k] != y->g[k]) return x->g[k] < y->g[k] ? -1 : 1; return 0; }
/* the tiles of a kept zarr whose z meets [z0, z1) */
static tset set_open(const char *dir, int64_t z0, int64_t z1)
{
    tset F = {.dir = dir};
    int cap = 4096;
    F.T = xa(sizeof *F.T * (size_t)cap);
    char p[1300], l[600];
    for (int za = 0; za < 3000; za += SZ_) for (int zb = za + SZ_; zb > za; zb--) {
        snprintf(p, sizeof p, "%s/tiles/z%03d-%03d.tsv", dir, za, zb);
        FILE *f = fopen(p, "r");
        if (!f) continue;
        while (fgets(l, sizeof l, f)) {
            long long q[7];
            if (*l == '#' || sscanf(l, "%lld %lld %lld %lld %lld %lld %lld", q, q + 1, q + 2, q + 3, q + 4, q + 5, q + 6) != 7 || q[4] + 2 * H <= z0 || q[4] >= z1) continue;
            if (F.n == cap) F.T = realloc(F.T, sizeof *F.T * (size_t)(cap *= 2));
            F.T[F.n++] = (tile){.g = {(int)q[1], (int)q[2], (int)q[3]}, .o = {q[4], q[5], q[6]}, .s = 1};
        }
        fclose(f);
        break;
    }
    if (!F.n) die("no tiles in", dir);
    qsort(F.T, (size_t)F.n, sizeof *F.T, by_g);
    for (int i = 0; i < F.n; i++) for (int a = 0; a < 3; a++) if (F.T[i].g[a] >= F.no[a]) F.no[a] = F.T[i].g[a] + 1;
    F.at = xa(sizeof *F.at * (size_t)F.no[0] * (size_t)F.no[1] * (size_t)F.no[2]);
    for (int i = 0; i < F.n; i++) F.at[((int64_t)F.T[i].g[0] * F.no[1] + F.T[i].g[1]) * F.no[2] + F.T[i].g[2]] = i + 1;
    return F;
}
static void tile_load(const tset *F, tile *t)
{
    static const char *const VN[3] = {"phase", "band", "mask"};
    const int c = (t->g[0] % SZ_ * SY + t->g[1] % SY) * SY + t->g[2] % SY;
    const size_t H3 = (size_t)H * H * H, V3 = (size_t)VC * VC * VC;
    int16_t *Q = xa(2 * V3);
    uint8_t *B = xa(V3);
    t->phi = xa(4 * H3), t->b = xa(H3), t->fg = xa(H3);
    for (int k = 0; k < 3; k++) {
        char p[1300];
        snprintf(p, sizeof p, "%s/%s/c/%d/%d/%d", F->dir, VN[k], t->g[0] / SZ_, t->g[1] / SY, t->g[2] / SY);
        FILE *f = fopen(p, "rb");
        uint64_t ix[2];
        if (!f || fseeko(f, -(off_t)(16 * NCH + 4) + 16 * c, SEEK_END) || fread(ix, 16, 1, f) != 1 || ix[1] > (1u << 26) || fseeko(f, (off_t)ix[0], SEEK_SET)) die("cannot read", p);
        uint8_t *e = xa(ix[1]);
        if (fread(e, 1, ix[1], f) != ix[1] || (k ? volcomp_decode(e, ix[1], B, V3) : volcomp_decode_typed(e, ix[1], Q, 2 * V3, VOLCOMP_DTYPE_I16))) die("a broken tile in", p);
        fclose(f), free(e);
        for (int z = 0; z < H; z++) for (int y = 0; y < H; y++) for (int x = 0; x < H; x++) {
            const int o = (z * VC + y) * VC + x, i = (z * H + y) * H + x;
            if (!k) t->phi[i] = (float)Q[o] / 2048; else if (k == 1) t->b[i] = B[o]; else t->fg[i] = B[o] != 0;
        }
    }
    free(Q), free(B);
}
static void tile_free(tile *t) { free(t->phi), free(t->b), free(t->fg), free(t->cm), t->phi = t->cm = nullptr, t->b = t->fg = nullptr; }
/* a tile's whole grid cells: the first one a (in scan cells) and how many */
static void cells(const tile *t, int64_t a[3], int n[3]) { for (int k = 0; k < 3; k++) { const int64_t o = t->o[k] / 2; a[k] = (o + C - 1) / C, n[k] = (int)((o + H) / C - a[k]); } }
static float taper(double m) { if (m >= 19) return 1; const double s = sin(M_PI / 2 * (m + .5) / 19.5); return (float)(s * s) + .01f; }
static void dec_n(const uint8_t a, const uint8_t b, float n[3])   /* uw norms' bytes, turned so that n_y >= 0 */
{
    const float p = ((float)a - 1) / 127 - 1, m = ((float)b - 1) / 127 - 1, y = (p + m) / 2, x = (p - m) / 2, z = 1 - fabsf(y) - fabsf(x), l = 1 / sqrtf(z * z + y * y + x * x + 1e-12f), s = y < 0 ? -l : l;
    n[0] = z * s, n[1] = y * s, n[2] = x * s;
}
