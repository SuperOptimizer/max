/* uw pack SLAB OUT.wv --org Z,Y,X --dim NZ,NY,NX [--tail FILE] [--last 1]
   a dense slab (uw fill's SLAB.w.i32, SLAB.k.u8) added to the winding volume of a whole scroll. --tail: the last planes of the slab before, kept there between the calls; where two slabs share planes the one goes over into the other, evenly:
   both rise outwards, so what lies between does. The slabs come in order; their boxes may differ in y and x by whole chunks (128 voxels). How far two slabs were apart is said. OUT.wv.d/zZZZZZ: a file a layer of 64 planes.
   uw slab: a slab from the strip to here in one go (at the end of this file).
   uw unpack OUT.wv OUT --org Z,Y,X --dim NZ,NY,NX: a window of it again, OUT.w.i32 and OUT.k.u8 as uw fill's.
   uw beyond OUT.wv LINE VOTES [--list FILE] [--scan ZARR] [--core CELLS]: the marks +128 and +8 set anew in a volume that is there (uw slab and uw dense set them themselves); VOTES: DIR with slabs.tsv and each slab's pap.zst, - without papyrus.
   --list: the chunks of 128 cells that have a mark +8, z y x a line; with LINE - nothing else is done (VOTES - too). --scan: the scan at the cells' own size (its level 1; those chunks are enough: tools/vcbox.py ZARR 1 --list FILE OUT): the film a scroll is wrapped in becomes kind 6, not papyrus, and so does what is bright outside it. --core: within so many cells of the centre line kind 7 becomes 4 (uw fill does it within 100; `uw walk` says whether that is enough).
   uw at OUT.wv POINTS OUT: the winding at points (float32 z, y, x in voxels): 8 bytes a point: float32 winding (the cell's own; nan: outside), uint8 kind, 3 empty.
   A layer: 8 int64 (first plane, planes, NY, NX, chunk side 64, 256 steps a turn, first voxel y, x), the chunks' ends (int64 each), then the chunks: zstd over [the first value, int32; values less their neighbours' (z, y, x, one after the other), int16, low bytes and
   then high bytes; kinds, uint8]. Values: winding x 256, cells of 2 voxels. Kinds: 0 given, a patch known to be good (uw given; at points outside the volume `uw at` says 0 too, but no winding), 1 read from the strip, 7 not read, but carried on from read papyrus along its own sheet (--along 1; not within 100 cells of the centre line, where it is kind 4), 4 by v3's phase, 2 filled (on papyrus neither knows its whole turn for sure), 3 read but overruled, 5 outside the scroll (no winding: INT32_MIN, nan), 6 not papyrus: the film round the scroll (uw beyond --scan; its winding means nothing); +16 eased, +32 falls outwards, +64 flat,
   +128 beyond the outermost read cell of its direction from the centre line, where the winding is a guess, and +8 besides if that cell is papyrus: the kind alone is value & 7. A chunk wholly outside has no bytes; each layer has the box of its own slab. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/sysinfo.h>
#include <unistd.h>
#include <time.h>
#include <zstd.h>
#include "uwout.h"
#include "uwpar.h"
#include "uwzarr.h"
#include "uwalong.h"
extern const uint8_t *uw_sheet[2]; extern int64_t uw_sheeto[2][3], uw_sheetn[2][3];
enum { S = 64 };
#define CELLGB 14e-9   /* what a slab takes at its peak, GB a cell: 36.9 GB for 216 x 3200 x 3712 on PHerc0175A */
static int64_t O[3], D[3], NC, CY, CX; static int32_t **W; static uint8_t **K;   /* plane by plane, wherever they lie */
extern bool uw_hand; extern int32_t *uw_w; extern uint8_t *uw_k;
 static uint8_t **Z; static size_t *ZN; static const char *DIRN;
static _Noreturn void die(const char *a, const char *b) { fprintf(stderr, "uw pack: %s %s\n", a, b), exit(1); }
static void *xm(size_t n) { void *p = calloc(n ? n : 1, 1); if (!p) die("no memory", ""); return uw_got(p, n); }
static void three(const char *s, int64_t *v) { long long a, b, c; if (sscanf(s, "%lld,%lld,%lld", &a, &b, &c) != 3) die("three numbers, not", s); v[0] = a, v[1] = b, v[2] = c; }
static FILE *in(const char *a, const char *b) { char p[900]; snprintf(p, sizeof p, "%s%s", a, b); FILE *f = fopen(p, "rb"); if (!f) die("cannot read", p); return f; }
static inline int32_t q8(int32_t w) { return (w + 128) >> 8; }   /* turns x 65536 -> x 256 */
/* the first planes of W and K, one layer, as chunks */
static void chunk_(int64_t c, void *v)
{
    const int64_t nz = *(int64_t *)v, y0 = c / CX * S, x0 = c % CX * S; static _Thread_local int32_t *a; static _Thread_local uint8_t *b; static _Thread_local ZSTD_CCtx *zc; const size_t M = S * S * S; if (!a) a = xm(4 * M), b = xm(3 * M + 4), zc = ZSTD_createCCtx();
    for (int64_t z = 0; z < S; z++) for (int64_t y = 0; y < S; y++) for (int64_t x = 0; x < S; x++) {   /* (over the rim the last value again) */
        const int64_t zz = z < nz ? z : nz - 1, i = (y0 + y < D[1] ? y0 + y : D[1] - 1) * D[2] + (x0 + x < D[2] ? x0 + x : D[2] - 1), o = (z * S + y) * S + x; a[o] = q8(W[zz][i]), b[4 + 2 * M + (size_t)o] = K[zz][i];
    }
    int64_t fi = 0; while (fi < (int64_t)M && b[4 + 2 * M + (size_t)fi] == 5) fi++; if (fi == (int64_t)M) { Z[c] = nullptr, ZN[c] = 0; return; }
    if (b[4 + 2 * M] == 5) a[0] = a[fi]; for (int64_t o = 1; o < (int64_t)M; o++) if (b[4 + 2 * M + (size_t)o] == 5) a[o] = o % S ? a[o - 1] : o / S % S ? a[o - S] : a[o - S * S];   /* outside: the neighbour's, which costs nothing */
    memcpy(b, a, 4);
    for (int64_t o = S * S * S - 1; o >= 0; o--) { const int64_t x = o % S, y = o / S % S; const int32_t e = x ? a[o - 1] : y ? a[o - S] : o ? a[o - S * S] : a[0]; const int32_t d = a[o] - e; if (d > 32767 || d < -32768) die("a jump of over 128 turns between neighbours", ""); b[4 + o] = (uint8_t)d, b[4 + (int64_t)M + o] = (uint8_t)((uint32_t)d >> 8); }
    const size_t cap = ZSTD_compressBound(3 * M + 4); Z[c] = xm(cap); ZN[c] = ZSTD_compressCCtx(zc, Z[c], cap, b, 3 * M + 4, 3); if (ZSTD_isError(ZN[c])) die("zstd:", ZSTD_getErrorName(ZN[c]));
}
static int64_t layer(int64_t plane, int64_t nz)
{
    Z = xm(sizeof *Z * (size_t)NC), ZN = xm(sizeof *ZN * (size_t)NC); uw_par_for(NC, chunk_, &nz); char p[900]; snprintf(p, sizeof p, "%s.d/z%05lld", DIRN, (long long)plane);
    FILE *f = uw_new(p, "wb"); const int64_t h[8] = {plane, nz, D[1], D[2], S, 256, O[1], O[2]}; fwrite(h, 8, 8, f); int64_t e = 0; for (int64_t c = 0; c < NC; c++) e += (int64_t)ZN[c], fwrite(&e, 8, 1, f); for (int64_t c = 0; c < NC; c++) fwrite(Z[c], 1, ZN[c], f), free(Z[c]); uw_end(f, p); free(Z), free(ZN); return e;
}
typedef int64_t eight[16]; static eight *BL; static int64_t BLs; static const int32_t *BLw; static const uint8_t *BLk;
static uint8_t *uw_pap; static int64_t uw_papo[3], uw_papn[3]; uint8_t *uw_papyrus(const char *dir, const int64_t o[3], int64_t at[3], int64_t dim[3]);   /* a slab's papyrus, a bit a cell */
static inline bool onpap(int64_t z, int64_t y, int64_t x) { z -= uw_papo[0], y -= uw_papo[1], x -= uw_papo[2]; if (z < 0 || z >= uw_papn[0] || y < 0 || y >= uw_papn[1] || x < 0 || x >= uw_papn[2]) return false; return uw_pap[(z * uw_papn[1] + y) * ((uw_papn[2] + 7) / 8) + (x >> 3)] >> (7 - (x & 7)) & 1; }
static void blend_(int64_t z, void *v)   /* a shared plane: from the slab before over into this one */
{
    (void)v; const int64_t P = D[1] * D[2]; int32_t *w = W[z]; uint8_t *k = K[z]; const int32_t *a = BLw + z * P; const uint8_t *b = BLk + z * P; int64_t m[16] = {0}; const double u = ((double)z + .5) / (double)BLs;
    for (int64_t i = 0; i < P; i++) {
        const int p = k[i] & 15, q = b[i] & 15; if (q == 5) { if (p == HELD) k[i] = 2; continue; } if (p == 5) { w[i] = a[i], k[i] = b[i]; continue; } if (!p) continue; if (!q) { w[i] = a[i], k[i] = b[i]; continue; }   /* given ground is the same in both, to the last bit where both have it */
        const int64_t d = llabs((int64_t)w[i] - a[i]); const int r = (p == 2 || p == HELD || q == 2 ? 4 : 0) + (uw_pap && onpap(z, i / D[2], i % D[2]) ? 0 : 8); m[r]++, m[r + 1] += d > 6554, m[r + 2] += d > 16384, m[r + 3] += d > 32768; w[i] = (int32_t)llrint(a[i] + u * ((double)w[i] - a[i])); if (!(u > .5)) k[i] = b[i]; else if (p == HELD) k[i] = 2;
    }
    memcpy(BL[z], m, sizeof m);
}
static _Atomic int64_t KP[2][9];   /* on papyrus and in the scroll at all: cells of each kind; 0: falls, 6: all, 8: kind 0, given */
static void kinds_(int64_t z, void *v)
{
    (void)v; int64_t n[2][9] = {0}; const uint8_t *k = K[z]; for (int64_t y = 0; y < D[1]; y++) for (int64_t x = 0; x < D[2]; x++) { const int q = k[y * D[2] + x], p = q & 7 ? q & 7 : 8; const bool on = uw_pap && onpap(z, y, x); if (p == 5 && !on) continue; for (int a = !on; a < 2; a++) n[a][p]++, n[a][6]++, n[a][0] += (q & 32) > 0; }
    for (int a = 0; a < 2; a++) for (int i = 0; i < 9; i++) atomic_fetch_add(&KP[a][i], n[a][i]);
}
/* The marks beyond the strip. A plane's directions from the centre line, 720 of them, each with its outermost read cell (the middle one of five neighbours): what lies further out is air and loose ground the strip says nothing of */
enum { DIRS = 720 }; static double (*UL)[3]; static int UN; static _Atomic int64_t BC[6]; typedef struct { uint8_t **k; int64_t z, ny, nx, oy, ox, zp; uint8_t **g, **c; } beyonds;   /* planes; the first one, cells a plane, the box's first voxel; that plane in the papyrus; the scan's planes or null */
/* The film round a scroll: a band some five cells thick whose grey is even, where papyrus is a weave. Of the bright cells with only bright ones about them: the grey's spread over 7 x 7 x 7 cells under 11 (papyrus: mostly 14 and more) on more than .55 of 15 x 15,
   in patches of 100 cells and more; two cells wider in the end, on what is bright. g: the scan's plane, three planes before and three after it there too; to: the film's patch, from 1; 0: none. Returns the number of patches */
enum { BRIGHT = 85, EVEN = 11, PATCH = 100, DEEP = 60 };
static void box_(int32_t *a, int32_t *b, int64_t ny, int64_t nx, int r)   /* sums over (2 r + 1)^2 cells, in place; b: a row of sums */
{
    int32_t *row = xm(4 * (size_t)((2 * r + 1) * nx)); const int d = 2 * r + 1; memset(b, 0, 4 * (size_t)nx);
    for (int64_t y = 0; y < ny; y++) { int32_t *q = a + y * nx; int32_t s = 0; int32_t *c = row + (size_t)(r * nx); for (int64_t x = 0; x < r && x < nx; x++) s += q[x]; for (int64_t x = 0; x < nx; x++) { if (x + r < nx) s += q[x + r]; if (x > r) s -= q[x - r - 1]; c[x] = s; } memcpy(q, c, 4 * (size_t)nx); }
    memset(row, 0, 4 * (size_t)(d * nx)); for (int64_t y = 0; y < r && y < ny; y++) for (int64_t x = 0; x < nx; x++) b[x] += a[y * nx + x];
    for (int64_t y = 0; y < ny; y++) {   /* row: the rows above that were overwritten */
        int32_t *q = a + y * nx, *old = row + (y % d) * nx; if (y + r < ny) for (int64_t x = 0; x < nx; x++) b[x] += q[r * nx + x]; if (y > r) { const int32_t *o = row + ((y - r - 1) % d) * nx; for (int64_t x = 0; x < nx; x++) b[x] -= o[x]; }
        memcpy(old, q, 4 * (size_t)nx), memcpy(q, b, 4 * (size_t)nx);
    }
    free(row);
}
static inline bool core_(const uint8_t *g, int64_t nx) { for (int a = -1; a < 2; a++) for (int b = -1; b < 2; b++) if (g[a * nx + b] < BRIGHT) return false; return true; }
typedef struct { uint8_t **g, **c; int64_t ny, nx; } cores;
static void coreof(int64_t z, void *v)   /* c: the grey of a cell that has only bright ones about it in its plane; else 0 */
{
    const cores *b = v; const int64_t nx = b->nx; for (int64_t y = 1; y + 1 < b->ny; y++) { const uint8_t *g = b->g[z] + y * nx; uint8_t *c = b->c[z] + y * nx; for (int64_t x = 1; x + 1 < nx; x++) c[x] = g[x] >= BRIGHT && core_(g + x, nx) ? g[x] : 0; }
}
static int32_t film(uint8_t *const *g, uint8_t *const *o, int64_t ny, int64_t nx, int32_t *to)
{
    enum { T = 128, R = 10, N = T + 2 * R }; const int64_t P = ny * nx; int32_t *n = xm(4 * N * N), *s = xm(4 * N * N), *q = xm(4 * N * N), *b = xm(4 * N); uint8_t *m = xm((size_t)P); int32_t all = 0; int64_t some = 0;
    for (int64_t ty = 0; ty < ny; ty += T) for (int64_t tx = 0; tx < nx; tx += T) {   /* tiles with ten cells about them: all that a cell's two sums reach. Most tiles are empty */
        const int64_t e1 = ty + T < ny ? ty + T : ny, f1 = tx + T < nx ? tx + T : nx, y0 = ty > R ? ty - R : 0, x0 = tx > R ? tx - R : 0, y1 = e1 + R < ny ? e1 + R : ny, x1 = f1 + R < nx ? f1 + R : nx, h = y1 - y0, w = x1 - x0; bool any = false;
        for (int64_t y = ty; y < e1 && !any; y++) for (int64_t x = tx; x < f1; x++) any |= o[0][y * nx + x] > 0;
        if (!any) continue; memset(n, 0, 4 * (size_t)(h * w)), memset(s, 0, 4 * (size_t)(h * w)), memset(q, 0, 4 * (size_t)(h * w));
        for (int a = -3; a < 4; a++) for (int64_t y = 0; y < h; y++) { const uint8_t *e = o[a] + (y0 + y) * nx + x0; int32_t *u = n + y * w, *v = s + y * w, *z = q + y * w; for (int64_t x = 0; x < w; x++) { const int32_t c = e[x]; u[x] += c > 0, v[x] += c, z[x] += c * c; } }
        box_(n, b, h, w, 3), box_(s, b, h, w, 3), box_(q, b, h, w, 3);
        for (int64_t y = 0; y < h; y++) for (int64_t x = 0; x < w; x++) { const int64_t i = y * w + x; const bool c = o[0][(y0 + y) * nx + x0 + x] > 0; const double e = n[i], v = e > 50 ? q[i] / e - (s[i] / e) * (s[i] / e) : 1e9; s[i] = c && v < EVEN * EVEN, n[i] = c; }
        box_(n, b, h, w, 7), box_(s, b, h, w, 7); for (int64_t y = ty; y < e1; y++) for (int64_t x = tx; x < f1; x++) { const int64_t i = (y - y0) * w + x - x0; if (o[0][y * nx + x] && n[i] > 8 && s[i] > .55 * n[i]) m[y * nx + x] = 1, some++; }
    }
    free(n), free(s), free(q), free(b); q = xm(4 * (size_t)some);
    for (int64_t i = 0; i < P; i++) if (m[i] == 1) {   /* patches; cells two apart hold together. 2: looked at, 3: of a patch large enough */
        int64_t e = 0, w = 0; q[e++] = (int32_t)i, m[i] = 2; while (w < e) { const int64_t j = q[w++], y = j / nx, x = j % nx; for (int64_t u = y - 2; u < y + 3; u++) for (int64_t v = x - 2; v < x + 3; v++) if (u >= 0 && u < ny && v >= 0 && v < nx && m[u * nx + v] == 1) m[u * nx + v] = 2, q[e++] = (int32_t)(u * nx + v); }
        if (e < PATCH) continue; all++; for (int64_t j = 0; j < e; j++) m[q[j]] = 3, to[q[j]] = all;
    }
    for (int64_t i = 0; i < P; i++) if (m[i] == 3) { const int64_t y = i / nx, x = i % nx; for (int64_t u = y - 2; u < y + 3; u++) for (int64_t v = x - 2; v < x + 3; v++) if (u >= 0 && u < ny && v >= 0 && v < nx && g[0][u * nx + v] >= BRIGHT && !to[u * nx + v]) to[u * nx + v] = to[i]; }
    free(q), free(m); return all;
}
static void theline(const char *p) { FILE *f = fopen(p, "r"); if (!f) die("cannot read", p); UL = xm(24 * 100000), UN = 0; while (UN < 100000 && fscanf(f, "%lf %lf %lf", UL[UN], UL[UN] + 1, UL[UN] + 2) == 3) UN++; fclose(f); if (!UN) die("no centre line in", p); }
static inline int dirof(float y, float x) { const int d = (int)((atan2f(y, x) * .159154943f + .5f) * DIRS); return d < 0 ? 0 : d >= DIRS ? DIRS - 1 : d; }
static int byf(const void *a, const void *b) { const float x = *(const float *)a, y = *(const float *)b; return (x > y) - (x < y); }
static float UCORE; static _Atomic int64_t UCN;
static void beyond_(int64_t z, void *v)
{
    const beyonds *b = v; uint8_t *k = b->k[z]; const double h = 2 * (double)(b->z + z) + .5; int i = 0; while (i + 1 < UN && UL[i + 1][0] < h) i++; const int j = i + 1 < UN ? i + 1 : i; const double t = j == i ? 0 : fmin(1, fmax(0, (h - UL[i][0]) / (UL[j][0] - UL[i][0])));
    const float cy = (float)(UL[i][1] + t * (UL[j][1] - UL[i][1]) - (double)b->oy - .5), cx = (float)(UL[i][2] + t * (UL[j][2] - UL[i][2]) - (double)b->ox - .5); float top[DIRS] = {0}, far[DIRS], skin[DIRS] = {0}; int64_t n[6] = {0}; int32_t *m = b->g ? xm(4 * (size_t)(b->ny * b->nx)) : nullptr; const int32_t np = m ? film(b->g + z, b->c + z, b->ny, b->nx, m) : 0;
    for (int64_t i = 0; i < b->ny * b->nx; i++) k[i] &= 0x77;
    int32_t *deep = m ? xm(8 * (size_t)(np + 1)) : nullptr;
    for (int go = 0; go < 2; go++) {   /* the outermost read cells; with the scan once for the film, then again without what it took away */
        memset(top, 0, sizeof top); for (int64_t y = 0; y < b->ny; y++) for (int64_t x = 0; x < b->nx; x++) { if ((k[y * b->nx + x] & 7) > 1 || (!go && m && m[y * b->nx + x])) continue; const float dy = 2 * (float)y - cy, dx = 2 * (float)x - cx, r = dy * dy + dx * dx; const int d = dirof(dy, dx); if (r > top[d]) top[d] = r; }
        for (int d = 0; d < DIRS; d++) { float q[5]; for (int a = 0; a < 5; a++) q[a] = top[(d + a - 2 + DIRS) % DIRS]; qsort(q, 5, 4, byf); far[d] = q[2]; }
        if (!m || go) break;
        for (int w = 0; w < 3; w++) for (int64_t y = 0; y < b->ny; y++) for (int64_t x = 0; x < b->nx; x++) {   /* a film lies about the scroll: a patch most of which is deep in it is none; then what is bright outside the film */
            const int32_t a = m[y * b->nx + x]; uint8_t *q = k + y * b->nx + x; if ((*q & 7) == 5 || !(*q & 7) || (w < 2 ? !a : !(uw_pap && onpap(b->zp + z, y, x)))) continue; const float dy = 2 * (float)y - cy, dx = 2 * (float)x - cx, r = sqrtf(dy * dy + dx * dx); const int d = dirof(dy, dx);
            if (!w) deep[2 * a]++, deep[2 * a + 1] += r < sqrtf(far[d]) - DEEP; else if (w == 2) { if (skin[d] > 0 && r > skin[d]) *q = (*q & 0x70) | 6; } else if (2 * deep[2 * a + 1] > deep[2 * a]) n[5]++; else { *q = (*q & 0x70) | 6; if (r > skin[d]) skin[d] = r; }
        }
    }
    for (int64_t y = 0; y < b->ny; y++) for (int64_t x = 0; x < b->nx; x++) {
        uint8_t *q = k + y * b->nx + x; if (*q == 5) continue; const bool on = uw_pap && onpap(b->zp + z, y, x), pap = on && (*q & 7) != 6; n[0] += pap, n[4] += on && !pap, n[2]++; if ((*q & 7) < 2) continue;
        const float dy = 2 * (float)y - cy, dx = 2 * (float)x - cx; if ((*q & 7) == 7 && dy * dy + dx * dx < 4 * UCORE * UCORE) *q = (uint8_t)((*q & 0xf8) | 4), atomic_fetch_add_explicit(&UCN, 1, memory_order_relaxed); if (dy * dy + dx * dx > far[dirof(dy, dx)]) *q |= pap ? 136 : 128, n[1] += pap, n[3]++;
    }
    for (int a = 0; a < 6; a++) atomic_fetch_add(&BC[a], n[a]);
    free(m), free(deep);
}
static void saybeyond(void) { printf("uw pack: beyond the outermost read cell of their direction: of the papyrus %.4f, of the whole scroll %.4f\n", (double)BC[1] / ((double)BC[0] + 1e-9), (double)BC[3] / ((double)BC[2] + 1e-9)); if (BC[4] || BC[5]) printf("uw pack: bright, but not papyrus (kind 6): %lld cells, %.4f of what is bright; even patches deep in the scroll, left as they are: %lld\n", (long long)BC[4], (double)BC[4] / (double)(BC[0] + BC[4]), (long long)BC[5]); }
/* The slab before's last planes: some settled, waiting for a full layer, then the ones shared with this slab. Kept in memory (OLD) and, beside the work, in a file, from which another run can go on; taken into this slab's box (TW, TK) */
const int32_t *uw_tw; const uint8_t *uw_tk; int64_t uw_tn; static int64_t TH[8]; static int32_t *TW; static uint8_t *TK;
typedef struct { int64_t h[8]; int32_t *w; uint8_t *k; const char *f; pthread_t t; bool on; } tail; static tail OLD;
static void *save_(void *v) { const tail *t = v; const size_t n = (size_t)(t->h[1] * t->h[2] * t->h[3]); FILE *o = uw_new(t->f, "wb"); fwrite(t->h, 8, 8, o), fwrite(t->w, 4, n, o), fwrite(t->k, 1, n, o), uw_end(o, t->f); return nullptr; }
static void tailend(void) { if (OLD.on) pthread_join(OLD.t, nullptr), OLD.on = false; }
static bool tailfile(const char *tn) { FILE *t = tn ? fopen(tn, "rb") : nullptr; if (!t) return false; if (fread(OLD.h, 8, 8, t) != 8) die("short:", tn); const size_t n = (size_t)(OLD.h[1] * OLD.h[2] * OLD.h[3]); OLD.w = xm(4 * n), OLD.k = xm(n); if (fread(OLD.w, 4, n, t) != n || fread(OLD.k, 1, n, t) != n) die("short:", tn); fclose(t); return true; }
static _Atomic int64_t LOST; static void rebox_(int64_t z, void *v)
{
    (void)v; const int64_t P = D[1] * D[2], ny = OLD.h[2], nx = OLD.h[3], dy = (OLD.h[4] - O[1]) / 2, dx = (OLD.h[5] - O[2]) / 2, a = dx < 0 ? -dx : 0, b = nx + dx > D[2] ? D[2] - dx : nx; int64_t lost = 0; int32_t *w = TW + z * P; uint8_t *k = TK + z * P; for (int64_t i = 0; i < P; i++) w[i] = INT32_MIN, k[i] = 5;
    for (int64_t y = 0; y < ny; y++) { const int32_t *r = OLD.w + (z * ny + y) * nx; const uint8_t *q = OLD.k + (z * ny + y) * nx; const bool in = y + dy >= 0 && y + dy < D[1] && b > a; if (in) memcpy(w + (y + dy) * D[2] + a + dx, r + a, 4 * (size_t)(b - a)), memcpy(k + (y + dy) * D[2] + a + dx, q + a, (size_t)(b - a)); for (int64_t x = 0; x < nx; x++) if (!in || x < a || x >= b) lost += r[x] != INT32_MIN; } atomic_fetch_add(&LOST, lost);
}
static void tailin(void)
{
    uw_tw = nullptr, uw_tn = 0; if (!OLD.w) return; if ((OLD.h[4] - O[1]) % (2 * S) || (OLD.h[5] - O[2]) % (2 * S)) die("the tail's box lies on other chunks", ""); memcpy(TH, OLD.h, sizeof TH); const int64_t h = TH[1], P = D[1] * D[2], lead = O[0] / 2 - TH[0]; if (lead < 0 || lead > h) die("planes are missing between two slabs", "");
    TW = xm(4 * (size_t)(h * P)), TK = xm((size_t)(h * P)), LOST = 0, uw_par_for(h, rebox_, nullptr); if (LOST) die("cells of the slab before lie outside this one's box", ""); tailend(), free(OLD.w), free(OLD.k), OLD.w = nullptr; uw_tw = TW + lead * P, uw_tk = TK + lead * P, uw_tn = h - lead;
}
static int32_t **W0; static uint8_t **K0; static void keep_(int64_t z, void *v) { const int64_t at = *(int64_t *)v, P = D[1] * D[2]; memcpy(OLD.w + z * P, W0[at + z], 4 * (size_t)P), memcpy(OLD.k + z * P, K0[at + z], (size_t)P); }
/* this slab (O, D: cells) behind the slab before (TW): the shared planes brought together, whole layers written, the rest kept */
static void packit(int32_t *sw, uint8_t *sk, const char *tn, bool last)
{
    char p[900]; snprintf(p, sizeof p, "%s.d", DIRN); mkdir(p, 0775); CY = (D[1] + S - 1) / S, CX = (D[2] + S - 1) / S, NC = CY * CX; const int64_t P = D[1] * D[2], z0 = O[0] / 2; int64_t have = 0, lead = 0; if (TW) have = TH[1], lead = z0 - TH[0]; else TH[0] = z0;
    const int64_t n = lead + D[0], sh = have - lead; W0 = xm(sizeof *W0 * (size_t)n), K0 = xm(sizeof *K0 * (size_t)n); for (int64_t z = 0; z < n; z++) if (z < lead) W0[z] = TW + z * P, K0[z] = TK + z * P; else W0[z] = sw + (z - lead) * P, K0[z] = sk + (z - lead) * P;
    BL = xm(sizeof *BL * (size_t)(sh > 0 ? sh : 1)), BLw = TW + lead * P, BLk = TK + lead * P, BLs = sh; W = W0 + lead, K = K0 + lead; if (sh > 0) uw_par_for(sh, blend_, nullptr); int64_t m[4][4] = {0}; for (int64_t z = 0; z < sh; z++) for (int r = 0; r < 16; r++) m[r / 4][r % 4] += BL[z][r]; free(BL);
    if (sh > 0) { static const char *Q[4] = {"on papyrus, read", "on papyrus, filled", "elsewhere in the scroll, read", "elsewhere, filled"}; printf("uw pack: %lld planes shared with the slab before; apart by over .1 turn, .25, .5:\n", (long long)sh); for (int r = uw_pap ? 0 : 2; r < 4; r++) printf("uw pack:   %-30s %11lld cells: %.5f %.5f %.5f\n", Q[r], (long long)m[r][0], (double)m[r][1] / (double)(m[r][0] + 1), (double)m[r][2] / (double)(m[r][0] + 1), (double)m[r][3] / (double)(m[r][0] + 1)); }
    if (uw_pap) { for (int a = 0; a < 2; a++) for (int i = 0; i < 9; i++) KP[a][i] = 0; { const int64_t e = uw_papo[0] + uw_papn[0], own = D[0] - 64; uw_par_for(e < own ? e : own, kinds_, nullptr); } for (int a = 0; a < 2; a++) { const double q = (double)KP[a][6] + 1e-9; printf("uw pack: %-15s %12lld cells: read %.4f, by its sheet %.4f, by v3's phase %.4f, filled %.4f, overruled %.5f, outside %.6f; falls %.6f\n", a ? "the whole scroll" : "papyrus", (long long)KP[a][6], (double)KP[a][1] / q, (double)KP[a][7] / q, (double)KP[a][4] / q, (double)KP[a][2] / q, (double)KP[a][3] / q, (double)KP[a][5] / q, (double)KP[a][0] / q); if (KP[a][8]) printf("uw pack: %-15s given %.5f\n", "", (double)KP[a][8] / q); } }
    const int64_t keep = last ? 0 : 64; int64_t at = 0, bytes = 0, layers = 0;   /* 64 planes: what the next slab shares */
    if (UL) { beyonds b = {K0 + lead, z0, D[1], D[2], O[1], O[2], 0, nullptr, nullptr}; for (int a = 0; a < 6; a++) BC[a] = 0; uw_par_for(D[0] - keep, beyond_, &b), saybeyond(); }
    while (n - at > keep && (n - at - keep >= S || last)) { const int64_t c = n - at < S ? n - at : S; W = W0 + at, K = K0 + at; bytes += layer(TH[0] + at, c), layers++, at += c; }
    if (!last) { OLD = (tail){.h = {TH[0] + at, n - at, D[1], D[2], O[1], O[2], 0, 0}, .w = xm(4 * (size_t)((n - at) * P)), .k = xm((size_t)((n - at) * P)), .f = tn}; uw_par_for(n - at, keep_, &at); if (tn) OLD.on = !pthread_create(&OLD.t, nullptr, save_, &OLD); }
    printf("uw pack: planes %lld to %lld, %lld layers, %.1f MB, %.3f bits a cell\n", (long long)TH[0], (long long)(TH[0] + at), (long long)layers, (double)bytes / 1e6, at ? 8. * (double)bytes / (double)(at * P) : 0.), fflush(stdout); free(W0), free(K0), free(TW), free(TK), TW = nullptr, TK = nullptr;
}
int cmd_pack(int argc, char **argv);
int cmd_pack(int argc, char **argv)
{
    const char *tn = nullptr; bool last = false; if (argc < 4) return fprintf(stderr, "usage: the head of uwdense.c\n"), 2; DIRN = argv[3];
    for (int i = 4; i + 1 < argc; i += 2) if (!strcmp(argv[i], "--org")) three(argv[i + 1], O); else if (!strcmp(argv[i], "--dim")) three(argv[i + 1], D); else if (!strcmp(argv[i], "--tail")) tn = argv[i + 1]; else if (!strcmp(argv[i], "--last")) last = atoi(argv[i + 1]) != 0; else die("what is", argv[i]);
    for (int a = 0; a < 3; a++) D[a] /= 2; if (D[0] < 1 || O[0] % 2) die("--org (even) and --dim are needed", ""); const int64_t M = D[0] * D[1] * D[2];
    int32_t *w = xm(4 * (size_t)M); uint8_t *k = xm((size_t)M); FILE *f = in(argv[2], ".w.i32"), *g = in(argv[2], ".k.u8"); if (fread(w, 4, (size_t)M, f) != (size_t)M || fread(k, 1, (size_t)M, g) != (size_t)M) die("too short:", argv[2]); fclose(f), fclose(g);
    tailfile(tn), tailin(), packit(w, k, tn, last), tailend(); return 0;
}
int cmd_unpack(int argc, char **argv);
int cmd_unpack(int argc, char **argv)
{
    if (argc < 8) return fprintf(stderr, "usage: the head of uwdense.c\n"), 2; for (int i = 4; i + 1 < argc; i += 2) if (!strcmp(argv[i], "--org")) three(argv[i + 1], O); else if (!strcmp(argv[i], "--dim")) three(argv[i + 1], D); else die("what is", argv[i]);
    const size_t M = S * S * S; uint8_t *b = xm(3 * M + 4); int32_t *a = xm(4 * M); for (int k = 0; k < 3; k++) D[k] /= 2; const int64_t n = D[0] * D[1] * D[2]; int32_t *W = xm(4 * (size_t)n); uint8_t *K = xm((size_t)n); for (int64_t i = 0; i < n; i++) W[i] = INT32_MIN, K[i] = 5;
    int64_t z = O[0] / 2, first = -1; const int64_t z1 = z + D[0];
    while (z < z1) {
        FILE *f = nullptr; char p[900]; int64_t h[8]; for (int64_t q = first < 0 ? z : first; q > z - S && q >= 0 && !f; q--) { snprintf(p, sizeof p, "%s.d/z%05lld", argv[2], (long long)q); f = fopen(p, "rb"); } if (!f) die("no layer holds a plane asked for of", argv[2]);
        if (fread(h, 8, 8, f) != 8) die("short:", p); if (h[0] + h[1] <= z) die("no layer holds a plane asked for of", argv[2]); const int64_t cy = (h[2] + S - 1) / S, cx = (h[3] + S - 1) / S, y0 = (O[1] - h[6]) / 2, x0 = (O[2] - h[7]) / 2; int64_t *e = xm(8 * (size_t)(cy * cx + 1)); if (fread(e + 1, 8, (size_t)(cy * cx), f) != (size_t)(cy * cx)) die("short:", p); const int64_t base = 64 + 8 * cy * cx;
        for (int64_t c = 0; c < cy * cx; c++) {
            const int64_t y = c / cx * S - y0, x = c % cx * S - x0; if (y >= D[1] || x >= D[2] || y + S <= 0 || x + S <= 0) continue; const size_t s = (size_t)(e[c + 1] - e[c]); if (!s) continue; uint8_t *zb = xm(s); fseeko(f, base + e[c], SEEK_SET); if (fread(zb, 1, s, f) != s || ZSTD_decompress(b, 3 * M + 4, zb, s) != 3 * M + 4) die("does not unpack:", p); free(zb);
            memcpy(a, b, 4); for (int64_t o = 0; o < (int64_t)M; o++) { const int64_t xx = o % S, yy = o / S % S; const int32_t v = xx ? a[o - 1] : yy ? a[o - S] : o ? a[o - S * S] : a[0]; a[o] = v + (int16_t)(b[4 + o] | b[4 + (int64_t)M + o] << 8); }
            for (int64_t q = 0; q < h[1]; q++) for (int64_t r = 0; r < S; r++) for (int64_t t = 0; t < S; t++) { const int64_t g = h[0] + q - O[0] / 2, u = y + r, v = x + t; if (g < 0 || g >= D[0] || u < 0 || u >= D[1] || v < 0 || v >= D[2] || u + y0 >= h[2] || v + x0 >= h[3]) continue; const int64_t i = (g * D[1] + u) * D[2] + v, o = (q * S + r) * S + t; K[i] = b[4 + 2 * (int64_t)M + o], W[i] = K[i] == 5 ? INT32_MIN : a[o] * 256; }
        }
        z = first = h[0] + h[1]; fclose(f), free(e);
    }
    char p[900]; snprintf(p, sizeof p, "%s.w.i32", argv[3]); FILE *o = uw_new(p, "wb"); fwrite(W, 4, (size_t)n, o), uw_end(o, p); snprintf(p, sizeof p, "%s.k.u8", argv[3]); o = uw_new(p, "wb"), fwrite(K, 1, (size_t)n, o), uw_end(o, p); return 0;
}
/* ---- the marks beyond the strip, in a volume that is there: each layer unpacked, marked and packed again; the windings stay as they are ---- */
static uint8_t *LZ; static int64_t *LB, LH_[8];
static uint8_t *chunkof(int64_t c) { static _Thread_local uint8_t *b; const size_t M = S * S * S; if (!b) b = xm(3 * M + 4); if (ZSTD_decompress(b, 3 * M + 4, LZ + LB[c], (size_t)(LB[c + 1] - LB[c])) != 3 * M + 4) die("a chunk does not unpack", ""); return b; }
static void kout_(int64_t c, void *v)
{
    const int64_t nz = *(int64_t *)v, y0 = c / CX * S, x0 = c % CX * S; const bool none = LB[c + 1] == LB[c]; const uint8_t *b = none ? nullptr : chunkof(c) + 4 + 2 * S * S * S;
    for (int64_t z = 0; z < nz; z++) for (int64_t y = 0; y < S && y0 + y < D[1]; y++) { const int64_t w = D[2] - x0 < S ? D[2] - x0 : S; uint8_t *k = K[z] + (y0 + y) * D[2] + x0; if (none) memset(k, 5, (size_t)w); else memcpy(k, b + (z * S + y) * S, (size_t)w); }
}
static void kin_(int64_t c, void *v)
{
    const int64_t nz = *(int64_t *)v, y0 = c / CX * S, x0 = c % CX * S; if (LB[c + 1] == LB[c]) { Z[c] = nullptr, ZN[c] = 0; return; } uint8_t *b = chunkof(c), *q = b + 4 + 2 * S * S * S, d = 0; static _Thread_local ZSTD_CCtx *zc; if (!zc) zc = ZSTD_createCCtx();
    for (int64_t z = 0; z < S; z++) for (int64_t y = 0; y < S; y++) for (int64_t x = 0; x < S; x++, q++) { const uint8_t v = K[z < nz ? z : nz - 1][(y0 + y < D[1] ? y0 + y : D[1] - 1) * D[2] + (x0 + x < D[2] ? x0 + x : D[2] - 1)]; d |= v ^ *q, *q = v; }
    if (!d) { ZN[c] = (size_t)(LB[c + 1] - LB[c]), Z[c] = xm(ZN[c]); memcpy(Z[c], LZ + LB[c], ZN[c]); return; }   /* as it was */
    const size_t n = 3 * S * S * S + 4, cap = ZSTD_compressBound(n); Z[c] = xm(cap), ZN[c] = ZSTD_compressCCtx(zc, Z[c], cap, b, n, 3); if (ZSTD_isError(ZN[c])) die("zstd:", ZSTD_getErrorName(ZN[c]));
}
int cmd_beyond(int argc, char **argv);
int cmd_beyond(int argc, char **argv)
{
    const char *list = nullptr, *scan = nullptr; for (int i = 5; i + 1 < argc; i += 2) if (!strcmp(argv[i], "--list")) list = argv[i + 1]; else if (!strcmp(argv[i], "--scan")) scan = argv[i + 1]; else if (!strcmp(argv[i], "--core")) UCORE = strtof(argv[i + 1], nullptr); else die("no such option:", argv[i]);
    if (argc < 5 || argc % 2 == 0) return fprintf(stderr, "usage: the head of uwdense.c\n"), 2; const bool mark = strcmp(argv[3], "-") != 0; if (!mark && (!list || scan)) die("without a line only --list", ""); if (mark) theline(argv[3]); zarr *Y = scan ? zarr_open(scan) : nullptr; if (scan && !Y) die("cannot open", scan); FILE *L = list ? fopen(list, "wb") : nullptr; if (list && !L) die("cannot write", list); int64_t lz = -1; uint8_t *lc = xm(1 << 16); const char *vd = strcmp(argv[4], "-") ? argv[4] : nullptr; int64_t zs[4097], ns = 0, got = 0, was = 0, now = 0;
    if (vd) { char p[900], l[512]; long long z; snprintf(p, sizeof p, "%s/slabs.tsv", vd); FILE *f = fopen(p, "r"); if (!f) die("cannot read", p); while (ns < 4096 && fgets(l, sizeof l, f)) if (sscanf(l, "%*s %lld", &z) == 1) zs[ns++] = z / 2; fclose(f); }
    for (int64_t pl = 0; pl < 100000;) {
        char p[900], q[920]; snprintf(p, sizeof p, "%s.d/z%05lld", argv[2], (long long)pl); FILE *f = fopen(p, "rb"); int64_t h[8]; if (!f) { pl++; continue; } if (fread(h, 8, 8, f) != 8) die("short:", p);
        O[1] = h[6], O[2] = h[7], D[1] = h[2], D[2] = h[3], CY = (D[1] + S - 1) / S, CX = (D[2] + S - 1) / S, NC = CY * CX; LB = xm(8 * (size_t)(NC + 1)); if (fread(LB + 1, 8, (size_t)NC, f) != (size_t)NC) die("short:", p); LZ = xm((size_t)LB[NC]); if (fread(LZ, 1, (size_t)LB[NC], f) != (size_t)LB[NC]) die("short:", p); fclose(f);
        const int64_t nz = h[1], P = D[1] * D[2]; uint8_t *k = xm((size_t)(nz * P)); K = xm(sizeof *K * (size_t)nz); for (int64_t z = 0; z < nz; z++) K[z] = k + z * P; int64_t nn = nz; uw_par_for(NC, kout_, &nn);
        uint8_t *g = nullptr, **G = nullptr, *cg = nullptr, **C = nullptr; if (Y) { g = xm((size_t)((nz + 6) * P)), cg = xm((size_t)((nz + 6) * P)), G = xm(sizeof *G * (size_t)(nz + 6)), C = xm(sizeof *C * (size_t)(nz + 6)); for (int64_t z = 0; z < nz + 6; z++) G[z] = g + z * P, C[z] = cg + z * P; if (zarr_read(Y, (int64_t[]){h[0] - 3, O[1] / 2, O[2] / 2}, (int64_t[]){nz + 6, D[1], D[2]}, g)) die("cannot read", scan); cores q = {G, C, D[1], D[2]}; uw_par_for(nz + 6, coreof, &q); }
        for (int64_t z = 0; mark && z < nz;) {   /* the planes of one slab of the votes after the other: each has its own papyrus */
            int s = -1; int64_t e = nz; while (s + 1 < ns && zs[s + 1] <= h[0] + z) s++; if (s + 1 < ns && zs[s + 1] < h[0] + nz) e = zs[s + 1] - h[0];
            free(uw_pap), uw_pap = nullptr; if (s >= 0) { const int64_t o[3] = {2 * zs[s], O[1], O[2]}; uw_pap = uw_papyrus(vd, o, uw_papo, uw_papn); if (!uw_pap) die("no papyrus in a slab of", vd); }
            beyonds b = {K + z, h[0] + z, D[1], D[2], O[1], O[2], s >= 0 ? h[0] + z - zs[s] : 0, G ? G + 3 + z : nullptr, G ? C + 3 + z : nullptr}; uw_par_for(e - z, beyond_, &b); z = e;
        }
        if (L) for (int64_t z = 0; z < nz; z++) {   /* 128 of the scan's chunks a side at the most: 256 */
            const int64_t c = (h[0] + z) / 128; if (c != lz) { for (int i = 0; lz >= 0 && i < 1 << 16; i++) if (lc[i]) fprintf(L, "%lld %d %d\n", (long long)lz, i >> 8, i & 255); memset(lc, 0, 1 << 16), lz = c; }
            for (int64_t y = 0; y < D[1]; y++) for (int64_t x = 0; x < D[2]; x++) if ((K[z][y * D[2] + x] & 15) > 8 && (K[z][y * D[2] + x] & 7) != 5) lc[(O[1] / 2 + y) / 128 << 8 | (O[2] / 2 + x) / 128] = 1;
        }
        free(g), free(G), free(cg), free(C); if (!mark) { got++, pl = h[0] + nz, was += LB[NC], now += LB[NC]; free(K), free(k), free(LB), free(LZ); continue; }
        Z = xm(sizeof *Z * (size_t)NC), ZN = xm(sizeof *ZN * (size_t)NC), uw_par_for(NC, kin_, &nn); snprintf(q, sizeof q, "%s.new", p); f = uw_new(q, "wb"); fwrite(h, 8, 8, f); int64_t e = 0; for (int64_t c = 0; c < NC; c++) e += (int64_t)ZN[c], fwrite(&e, 8, 1, f); for (int64_t c = 0; c < NC; c++) fwrite(Z[c], 1, ZN[c], f), free(Z[c]); uw_end(f, q);
        if (rename(q, p)) die("cannot put in place:", q); was += LB[NC], now += e, got++, pl = h[0] + nz; free(Z), free(ZN), free(K), free(k), free(LB), free(LZ);
    }
    if (L) { for (int i = 0; lz >= 0 && i < 1 << 16; i++) if (lc[i]) fprintf(L, "%lld %d %d\n", (long long)lz, i >> 8, i & 255); fclose(L); }
    free(lc); if (!got) die("no layers of", argv[2]); if (mark) saybeyond(); if (UCORE > 0) printf("uw beyond: %lld cells by their sheet within %.0f of the centre line: not sure, kind 4\n", (long long)UCN, (double)UCORE); printf("uw beyond: %lld layers, %.1f MB, %.1f before\n", (long long)got, (double)now / 1e6, (double)was / 1e6); return 0;
}
/* ---- a volume layer by layer, for others: from plane *pl (cells) on the next one there is; h: its head. 0: there is none ---- */
static void wout_(int64_t c, void *v)
{
    int32_t *w = v; const int64_t nz = LH_[1], y0 = c / CX * S, x0 = c % CX * S; static _Thread_local int32_t *a; if (!a) a = xm(4 * S * S * S); const bool none = LB[c + 1] == LB[c]; const uint8_t *b = none ? nullptr : chunkof(c); const size_t M = S * S * S;
    if (!none) { memcpy(a, b, 4); for (int64_t o = 0; o < (int64_t)M; o++) { const int64_t x = o % S, y = o / S % S; a[o] = (x ? a[o - 1] : y ? a[o - S] : o ? a[o - S * S] : a[0]) + (int16_t)(b[4 + o] | b[4 + (int64_t)M + o] << 8); } }
    for (int64_t z = 0; z < nz; z++) for (int64_t y = 0; y < S && y0 + y < D[1]; y++) for (int64_t x = 0; x < S && x0 + x < D[2]; x++) { const int64_t o = (z * S + y) * S + x; w[(z * D[1] + y0 + y) * D[2] + x0 + x] = none || b[4 + 2 * M + (size_t)o] == 5 ? INT32_MIN : a[o] * 256; }
}
int64_t uw_layer(const char *vol, int64_t *pl, int64_t h[8], int32_t **w, uint8_t **k);
int64_t uw_layer(const char *vol, int64_t *pl, int64_t h[8], int32_t **w, uint8_t **k)
{
    char p[900]; FILE *f = nullptr; for (int64_t q = *pl, e = q ? q + 512 : 30000; q < e && !f; q++) snprintf(p, sizeof p, "%s.d/z%05lld", vol, (long long)q), f = fopen(p, "rb"); if (!f) { if (!*pl) die("no layers of", vol); return 0; } if (fread(h, 8, 8, f) != 8) die("short:", p); memcpy(LH_, h, sizeof LH_); *pl = h[0] + h[1];
    O[1] = h[6], O[2] = h[7], D[1] = h[2], D[2] = h[3], CY = (D[1] + S - 1) / S, CX = (D[2] + S - 1) / S, NC = CY * CX; LB = xm(8 * (size_t)(NC + 1)); if (fread(LB + 1, 8, (size_t)NC, f) != (size_t)NC) die("short:", p); LZ = xm((size_t)LB[NC]); if (fread(LZ, 1, (size_t)LB[NC], f) != (size_t)LB[NC]) die("short:", p); fclose(f);
    const int64_t P = D[1] * D[2]; int64_t nn = h[1]; *k = xm((size_t)(nn * P)), *w = xm(4 * (size_t)(nn * P)); K = xm(sizeof *K * (size_t)nn); for (int64_t z = 0; z < nn; z++) K[z] = *k + z * P; uw_par_for(NC, kout_, &nn), uw_par_for(NC, wout_, *w); free(K), K = nullptr, free(LB), free(LZ); return nn;
}
/* ---- at points ---- */
typedef struct { int64_t key, i; } atk; typedef struct { float w; uint8_t k, e[3]; } ato;
static int byk(const void *a, const void *b) { const atk *x = a, *y = b; return x->key != y->key ? (x->key > y->key) - (x->key < y->key) : (x->i > y->i) - (x->i < y->i); }
static atk *AK; static ato *AO; static float (*AP)[3]; static int64_t *AS; static char LF[900]; static int64_t LH[8], *LE;
static void at_(int64_t c, void *v)   /* the points of one chunk */
{
    (void)v; const int64_t a = AS[c], b = AS[c + 1]; if (a == b) return; static _Thread_local uint8_t *u; static _Thread_local int32_t *q; const size_t M = S * S * S; if (!u) u = xm(3 * M + 4), q = xm(4 * M);
    const int64_t cx = (LH[3] + S - 1) / S, cy = (LH[2] + S - 1) / S; const size_t s = (size_t)(LE[c + 1] - LE[c]); if (!s) { for (int64_t j = a; j < b; j++) AO[AK[j].i].k = 5; return; } uint8_t *zb = xm(s); FILE *f = fopen(LF, "rb"); fseeko(f, 64 + 8 * cy * cx + LE[c], SEEK_SET); if (fread(zb, 1, s, f) != s || ZSTD_decompress(u, 3 * M + 4, zb, s) != 3 * M + 4) die("does not unpack:", LF); fclose(f), free(zb);
    memcpy(q, u, 4); for (int64_t o = 0; o < (int64_t)M; o++) { const int64_t x = o % S, y = o / S % S; q[o] = (x ? q[o - 1] : y ? q[o - S] : o ? q[o - S * S] : q[0]) + (int16_t)(u[4 + o] | u[4 + (int64_t)M + o] << 8); }
    for (int64_t j = a; j < b; j++) { const float *p = AP[AK[j].i]; int64_t w[3]; for (int k = 0; k < 3; k++) w[k] = (int64_t)floorf((p[k] + .5f) / 2) - (k ? LH[5 + k] / 2 : LH[0]); const int64_t o = (w[0] * S + w[1] % S) * S + w[2] % S; const uint8_t kd = u[4 + 2 * M + (size_t)o]; AO[AK[j].i].w = kd == 5 ? NAN : (float)q[o] / 256, AO[AK[j].i].k = kd; }
}
int cmd_at(int argc, char **argv);
int cmd_at(int argc, char **argv)
{
    if (argc != 5) return fprintf(stderr, "usage: the head of uwdense.c\n"), 2; FILE *f = in(argv[3], ""); fseeko(f, 0, SEEK_END); const int64_t n = ftello(f) / 12; rewind(f); AP = xm(12 * (size_t)n); if (fread(AP, 12, (size_t)n, f) != (size_t)n) die("short:", argv[3]); fclose(f);
    AK = xm(sizeof *AK * (size_t)n), AO = xm(sizeof *AO * (size_t)n); for (int64_t i = 0; i < n; i++) AO[i].w = NAN; int64_t got = 0;
    for (int64_t pl = 0; pl < 100000;) {   /* layer by layer */
        snprintf(LF, sizeof LF, "%s.d/z%05lld", argv[2], (long long)pl); if (!(f = fopen(LF, "rb"))) { pl++; continue; } if (fread(LH, 8, 8, f) != 8) die("short:", LF); const int64_t cy = (LH[2] + S - 1) / S, cx = (LH[3] + S - 1) / S; NC = cy * cx; LE = xm(8 * (size_t)(NC + 1)); if (fread(LE + 1, 8, (size_t)NC, f) != (size_t)NC) die("short:", LF); fclose(f);
        int64_t m = 0; for (int64_t i = 0; i < n; i++) { int64_t w[3]; for (int k = 0; k < 3; k++) w[k] = (int64_t)floorf((AP[i][k] + .5f) / 2) - (k ? LH[5 + k] / 2 : LH[0]); if (w[0] >= 0 && w[0] < LH[1] && w[1] >= 0 && w[1] < LH[2] && w[2] >= 0 && w[2] < LH[3]) AK[m++] = (atk){w[1] / S * cx + w[2] / S, i}; }
        qsort(AK, (size_t)m, sizeof *AK, byk); AS = xm(8 * (size_t)(NC + 2)); for (int64_t c = 0, j = 0; c <= NC; c++) { while (j < m && AK[j].key < c) j++; AS[c] = j; } uw_par_for(NC, at_, nullptr); got += m; pl = LH[0] + LH[1]; free(AS), free(LE);
    }
    f = uw_new(argv[4], "wb"); fwrite(AO, sizeof *AO, (size_t)n, f), uw_end(f, argv[4]); printf("uw at: %lld of %lld points lie in the volume\n", (long long)got, (long long)n); return 0;
}
/* uw slab NODES NUMBERS OUT.wv --org Z,Y,X --dim NZ,NY,NX --umb FILE --phase DIR --coarse F.f32 --rise N --tail FILE [--sense -1] [--last 1] [--mask FILE] [--hold 32]
   uw pair, uw fill and uw pack of one slab in one go: nothing between them goes over the disk, and v3's phase is unpacked meanwhile.
   --mask: the scroll's mask (blocks of 32 voxels): the slab takes the part of the box in which the mask lies, and nothing outside gets a winding. --hold: where the strip says nothing, the first N planes keep what the slab before says (v3's phase too), so that both go through the same values.
   --along 1: papyrus the strip did not read, by its own sheet before anything is filled (uwalong.c, kind 7).
   uw dense: the same with --all DIR: every slab of DIR/slabs.tsv, one after the other, Z and NZ from there; the next slab's strip is laid while this one is filled, where memory allows (--ahead 0: never, 1: always; two slabs of 744 x 5376 x 5888 voxels take 57 GB, one 39).
   --half 1: each slab in two, of 432 and 440 planes that share 128 as whole ones do, for a scroll too wide for the memory. --parts N: in N pieces (1 to 4; 2 is --half 1), with 3 some .77 of the memory of 2. It goes on where --tail ends, with other parts than before if need be. */
void uw_watch(void); int cmd_pair(int argc, char **argv), cmd_fill(int argc, char **argv), cmd_slab(int argc, char **argv); int8_t *uw_phase(const char *dir, const int64_t o[3], const int64_t n[3]); extern int8_t *uw_p; extern int32_t *uw_laid; extern int64_t *uw_given, uw_givens, *uw_gfill, uw_gfills;
void uw_mask(const char *p); bool uw_maskbox(int64_t z0, int64_t z1, int64_t lo[2], int64_t hi[2]);
typedef struct { int64_t o[3], n[3], pa[3], pn[3]; char bo[2][90]; int32_t *w; int64_t *g, gn; int8_t *p; uint8_t *pap, *pap2; int64_t pa2[3], pn2[3]; const char *phase; pthread_t t, ph; char *a[40]; int na; } slab;   /* o: voxels, n: cells */
static void *phase_(void *v) { slab *s = v; s->p = uw_phase(s->phase, s->o, s->n), s->pap = uw_papyrus(s->phase, s->o, s->pa, s->pn); s->pap2 = nullptr; const int64_t e = s->pa[0] + s->pn[0]; if (s->pap && e < s->n[0]) { const int64_t o[3] = {s->o[0] + 2 * e, s->o[1], s->o[2]}; s->pap2 = uw_papyrus(s->phase, o, s->pa2, s->pn2); s->pa2[0] += e; } return nullptr; }   /* the slab's last planes have theirs in the next one's file */
static void *lay_ahead(void *v) { slab *s = v; const bool on = s->phase && !pthread_create(&s->ph, nullptr, phase_, s); if (cmd_pair(s->na, s->a)) die("uw pair", "failed"); s->w = uw_laid, s->g = uw_given, s->gn = uw_givens, uw_given = nullptr, uw_givens = 0; if (on) pthread_join(s->ph, nullptr); return nullptr; }
/* GB that the machine can still promise: what is free and the swap (on Windows the two together are what is left of its commit limit, and a touch beyond it ends the program); total: all it has. 1e9 where nobody says */
static double promised(double *total)
{
    double a = 0, sw = 0, t = 0, st = 0; char l[256]; FILE *f = fopen("/proc/meminfo", "r"); *total = 1e9; if (!f) return 1e9;
    while (fgets(l, sizeof l, f)) { double v; if (sscanf(l, "MemAvailable: %lf", &v) == 1) a = v; else if (sscanf(l, "SwapFree: %lf", &v) == 1) sw = v; else if (sscanf(l, "MemTotal: %lf", &v) == 1) t = v; else if (sscanf(l, "SwapTotal: %lf", &v) == 1) st = v; }
    fclose(f); if (t <= 0) return 1e9; *total = (t + st) * 1.024e-6; return (a + sw) * 1.024e-6;
}
/* GB this program holds already (the tail, what the allocator keeps): the next slab takes them again */
static double held(void)
{
    double v, rss = 0, sw = 0; char l[256]; FILE *f = fopen("/proc/self/status", "r"); if (!f) return 0;
    while (fgets(l, sizeof l, f)) if (sscanf(l, "VmRSS: %lf", &v) == 1) rss = v; else if (sscanf(l, "VmSwap: %lf", &v) == 1) sw = v;
    fclose(f); return (rss + sw) * 1.024e-6;
}
/* a slab begins only when there is room for it and UW_SPARE GB more (1): others on the machine (a training, a browser) take theirs and give it back */
static void room(const int64_t n[3])
{
    double total; const double need = CELLGB * (double)n[0] * (double)n[1] * (double)n[2] + 1, spare = getenv("UW_SPARE") ? atof(getenv("UW_SPARE")) : 1; for (int k = 0;; k++) {
        const double have = promised(&total) + held(); if (have >= need + spare) return; if (total < need + spare) { printf("uw dense: this slab takes some %.0f GB, the machine has %.0f in all: tried all the same\n", need, total), fflush(stdout); return; }
        if (k % 30 == 0) printf("uw dense: waits for memory: this slab takes some %.0f GB, %.0f are free or ours, %.0f stay for others\n", need, have, spare), fflush(stdout); sleep(10);
    }
}
int cmd_slab(int argc, char **argv)
{
    char *fi[48] = {argv[0], argv[1], "-", "-"}; int nf = 4; if (argc < 7) return fprintf(stderr, "usage: the tail of uwdense.c\n"), 2; DIRN = argv[4];
    const char *um = nullptr, *ma = nullptr, *tl = nullptr, *ph = nullptr; const char *all = nullptr; bool last = false; int ahead = -1; int parts = 1; int64_t bx[3] = {0}, bd[3] = {0}, zs[4096], hs[4096], nz = 0; char *pa[8]; int np = 0;
    for (int i = 5; i + 1 < argc; i += 2) { char *k = argv[i], *v = argv[i + 1]; if (!strcmp(k, "--org")) three(v, bx); else if (!strcmp(k, "--dim")) three(v, bd); else if (!strcmp(k, "--tail")) tl = v; else if (!strcmp(k, "--last")) last = atoi(v) != 0; else if (!strcmp(k, "--all")) all = v; else if (!strcmp(k, "--ahead")) ahead = atoi(v); else if (!strcmp(k, "--half")) parts = atoi(v) ? 2 : 1; else if (!strcmp(k, "--parts")) { parts = atoi(v); if (parts < 1 || parts > 4) die("--parts: 1 to 4, not", v); } else { if (nf > 40) die("too many words", ""); fi[nf++] = k, fi[nf++] = v; if (!strcmp(k, "--phase")) ph = v; if (!strcmp(k, "--mask")) ma = v; if (!strcmp(k, "--umb")) um = v; if (!strcmp(k, "--umb") || !strcmp(k, "--sense")) pa[np++] = k, pa[np++] = v; } }
    if (um) theline(um); if (ma) uw_mask(ma); uw_hand = true, uw_watch(); tailfile(tl);
    if (all) { char p[900], l[512]; long long z; snprintf(p, sizeof p, "%s/slabs.tsv", all); FILE *f = fopen(p, "r"); if (!f) die("cannot read", p); const int64_t next = OLD.w ? 2 * (OLD.h[0] + OLD.h[1] - 64) : -1; while (nz < 4090 && fgets(l, sizeof l, f)) if (sscanf(l, "%*s %lld", &z) == 1) {
        const int64_t e = z + 616, a = next > z && next < e ? next : z; const int n = a > z ? (int)((e - a + 616 / parts - 1 - 8) / (616 / parts)) : parts;   /* begun again in the middle of a slab, maybe with other parts than before: what is left of it is cut */
        for (int q = 0, m = n > 0 ? n : 1; q < m; q++) { const int64_t t = a + (e - a) * q / m / 8 * 8, u = q + 1 < m ? a + (e - a) * (q + 1) / m / 8 * 8 : e; zs[nz] = t, hs[nz++] = u - t + 128; }
    } fclose(f); } else zs[nz] = bx[0], hs[nz++] = bd[0];
    int64_t k0 = 0; if (all && OLD.w) while (k0 < nz && zs[k0] / 2 != OLD.h[0] + OLD.h[1] - 64) k0++; if (k0 == nz) die("no slab begins where the tail ends:", tl); slab J[2] = {0}; struct timespec T0; clock_gettime(CLOCK_MONOTONIC, &T0); const int fn = nf; bool on = false;
    for (int64_t k = k0; k < nz; k++) {
        for (int64_t q = k; q <= k + 1 && q < nz; q++) {   /* this slab's strip, if it is not there yet, and the next one's meanwhile */
            slab *s = J + q % 2; if ((q == k && on) || (q > k && !ahead)) continue; if (q == k + 1) on = false; *s = (slab){.o = {zs[q], bx[1], bx[2]}, .n = {hs[q] / 2, bd[1] / 2, bd[2] / 2}, .phase = ph};
            if (ma) {   /* its own box, on the same cubes of 256 voxels; with what the tail still holds of the planes before */
                int64_t lo[2], hi[2]; if (!uw_maskbox(s->o[0] - 128, s->o[0] + hs[q], lo, hi)) die("nothing of the scroll in this slab", ""); for (int i = 0; i < 2; i++) { const int64_t a = lo[i] <= bx[1 + i] ? 0 : (lo[i] - bx[1 + i]) / 256 * 256; int64_t b = (hi[i] - bx[1 + i] + 255) / 256 * 256; if (b > bd[1 + i]) b = bd[1 + i]; s->o[1 + i] += a, s->n[1 + i] = (b - a) / 2; }
            }
            if (q > k && ahead < 0) {   /* this slab's fill and the next one's strip take some 14 bytes a cell from here on; 8 GB stay for others */
                struct sysinfo m = {0}; const double need = 14e-9 * (double)s->n[0] * (double)s->n[1] * (double)s->n[2] + 8, have = sysinfo(&m) ? 1e9 : (double)(m.freeram + m.bufferram) * m.mem_unit / 1e9; if (have < need) { printf("uw dense: the next slab waits for this one: side by side they need %.0f GB, %.0f are free\n", need, have), fflush(stdout); continue; }
            }
            snprintf(s->bo[0], sizeof s->bo[0], "%lld,%lld,%lld", (long long)s->o[0], (long long)s->o[1], (long long)s->o[2]), snprintf(s->bo[1], sizeof s->bo[1], "%lld,%lld,%lld", (long long)(2 * s->n[0]), (long long)(2 * s->n[1]), (long long)(2 * s->n[2]));
            s->a[0] = argv[0], s->a[1] = argv[1], s->a[2] = argv[2], s->a[3] = argv[3], s->a[4] = "-", s->a[5] = "--org", s->a[6] = s->bo[0], s->a[7] = "--dim", s->a[8] = s->bo[1], s->na = 9; for (int i = 0; i < np; i++) s->a[s->na++] = pa[i];
            if (q == k) room(s->n), lay_ahead(s); else { if (pthread_create(&s->t, nullptr, lay_ahead, s)) die("no thread", ""); on = true; }
        }
        slab *s = J + k % 2; printf("uw slab: box %s + %s\n", s->bo[0], s->bo[1]), fflush(stdout); memcpy(O, s->o, sizeof O), memcpy(D, s->n, sizeof D), tailin(); uw_w = s->w, uw_gfill = s->g, uw_gfills = s->gn, uw_p = s->p, uw_pap = s->pap, memcpy(uw_papo, s->pa, sizeof uw_papo), memcpy(uw_papn, s->pn, sizeof uw_papn); uw_sheet[0] = s->pap, uw_sheet[1] = s->pap2, memcpy(uw_sheeto[0], s->pa, 24), memcpy(uw_sheetn[0], s->pn, 24), memcpy(uw_sheeto[1], s->pa2, 24), memcpy(uw_sheetn[1], s->pn2, 24);
        nf = fn; fi[nf++] = "--org", fi[nf++] = s->bo[0], fi[nf++] = "--dim", fi[nf++] = s->bo[1]; if (cmd_fill(nf, fi)) return 1; packit(uw_w, uw_k, tl, all ? k + 1 == nz : last); free(uw_w), free(uw_k), free(s->g), s->g = nullptr, free(uw_pap), free(s->pap2), uw_pap = nullptr, s->pap2 = nullptr;
        if (k + 1 < nz && on) pthread_join(J[(k + 1) % 2].t, nullptr); if (all) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); printf("uw dense: slab %lld of %lld (from %lld) done; %.1f s since the start\n", (long long)k, (long long)nz, (long long)zs[k], (double)(t.tv_sec - T0.tv_sec) + 1e-9 * (double)(t.tv_nsec - T0.tv_nsec)), fflush(stdout); }
    }
    tailend(); return 0;
}
