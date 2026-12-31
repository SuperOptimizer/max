/* uw lay TURNS OUT [--turns A:B] [--every 2] [--step 8] [--hold 23000] [--apart 1] [--more 1] [--most 400] [--tol 1e-3]
   the turns of a solved scroll (uw cut's folders wNNN, core to outside) laid flat in both directions as one strip, as rigidly as the surface allows, with all of its ground.

   Rows of the turns are heights of the scan. A sheet that leans, or whose ends spread, crosses them at a slant, so a picture made row by row waves once a turn and is squeezed where the sheet leans.
   Here every cell of the surface (--every points wide) is laid into the plane by a turn of its own (its rotation is the one nearest to the map), and the cells are fitted together by least squares, by turns
   (as rigid as possible, Sorkine and Alexa 2007), from coarse cells to fine ones. The strip is one piece: no chunks and no seams.
     a cell whose sides are far from their usual length or angle (a step of the surface across a crack, a hole) counts a thousandth, so nothing is cut out and nothing blown up; holes are carried over.
     --hold L: the height of the whole is held weakly at the scan's height, over lengths longer than about L voxels (some two turns): a strip of 10 m would else bend away. The wave of a turn is far shorter.
     --more F: F times as many rounds (5 on the finest cells, up to 100 on the coarsest); --most, --tol: steps a round at most, and where it stops. Cracks stay soft: how wide they lie is only loosely known, about 1 in 100 of the length.
   --turns A:B  only these folders; --apart 1: the last column of a turn is the first of the next (uw cut) and is taken once; 0: it is not.
   OUT/map.npy (2, H, W) float32: for a flat point every --step voxels its column in the joined strip and its row; it goes on over holes and beyond the edges, so whoever samples looks whether there is a surface.
   OUT/lay.json: its size, and the figures: s1/s2 (how much longer a small circle comes out one way than the other) and |ln s1 s2| (how much larger or smaller), middle and 95 in 100 of the trusted cells;
   the same for rows laid as heights and columns by their middle distance, which is where it starts from. */
#include "uwout.h"
#include "uwpar.h"
#include <dirent.h>
#include <math.h>
#include <stdint.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
float *tiff_read_f32(const char *path, int *w, int *h);   /* uwflat.c */
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec; }
static const char *opt(int c, char **v, const char *k, const char *d) { for (int i = 4; i + 1 < c; i++) if (!strcmp(v[i], k)) return v[i + 1]; return d; }
static int cmpf(const void *a, const void *b) { const float x = *(const float *)a, y = *(const float *)b; return (x > y) - (x < y); }
static float *room(size_t n) { float *p = malloc((n ? n : 1) * sizeof *p); if (!p) fprintf(stderr, "uw lay: no memory for %.1f GB\n", 4e-9 * (double)n), exit(1); return p; }
static float middle(float *v, int n) { if (n < 1) return NAN; qsort(v, (size_t)n, sizeof *v, cmpf); return v[n / 2]; }

typedef struct {
    int R, C; float *P[3];              /* the strip: rows, columns, places z y x (NaN: none) */
    int k, r, c;                        /* this level: a node every k points, rows, columns */
    float *Q[3];                        /* its nodes' places */
    float *la, *bx, *by;                /* a cell's sides in a plane of its own: right (la, 0), down (bx, by) */
    float *wr, *wd;                     /* how much its right and its down side count (0: there is none) */
    float *x[2], *b[2], *p[2], *q[2], *dg;
    float *w1; double *U;               /* a column's usual step to the next, and their sums: x[0] is what a node lies off its column's U (a float cannot hold a strip of 10^6 voxels to a hundredth) */
    float hold, st, z0;                 /* the hold, voxels a row, the first row's height */
    double *sum, al, be; int *seg;      /* a row's part of a sum; the step */
    int nh; float *cg[2]; double *cm[2];   /* the long waves (below) */
} lay;
#define ROWS(L) (((L)->r + 7) / 8)
#define EACH(L, i, b) for (int i = (int)(b) * 8, i##_e = i + 8 < (L)->r ? i + 8 : (L)->r; i < i##_e; i++)
static void on(lay *L, void (*f)(int64_t, void *)) { const int64_t n = (int64_t)L->r * L->c; uw_par_on(n < 40000 ? 1 : n < 400000 ? 4 : uw_threads(), ROWS(L), f, L); }
static double total(const lay *L) { double s = 0; for (int i = 0; i < ROWS(L); i++) s += L->sum[i]; return s; }

static void k_nodes(int64_t bl, void *v)   /* a node: the middle of what is known round it */
{
    lay *L = v; const int h = L->k / 2;
    EACH(L, i, bl) for (int j = 0; j < L->c; j++) {
        double s[3] = {0}; int n = 0; const int r0 = i * L->k, c0 = j * L->k;
        for (int r = r0 - h < 0 ? 0 : r0 - h; r <= r0 + h && r < L->R; r++) for (int c = c0 - h < 0 ? 0 : c0 - h; c <= c0 + h && c < L->C; c++) {
            const size_t g = (size_t)r * (size_t)L->C + (size_t)c; if (isfinite(L->P[0][g])) { for (int d = 0; d < 3; d++) s[d] += L->P[d][g]; n++; }
        }
        const size_t o = (size_t)i * (size_t)L->c + (size_t)j; const int ok = 5 * n >= 3 * (2 * h + 1) * (2 * h + 1); for (int d = 0; d < 3; d++) L->Q[d][o] = ok ? (float)(s[d] / n) : NAN;
    }
}
static void k_col(int64_t j, void *v)   /* a column's usual step to the next, for a start in la of the first row */
{
    lay *L = v; if (j + 1 >= L->c) return; float *d = malloc((size_t)L->r * sizeof *d); int n = 0;
    for (int i = 0; i < L->r; i++) { const size_t o = (size_t)i * (size_t)L->c + (size_t)j; double s = 0; for (int e = 0; e < 3; e++) s += (double)(L->Q[e][o + 1] - L->Q[e][o]) * (L->Q[e][o + 1] - L->Q[e][o]); if (isfinite(s)) d[n++] = (float)sqrt(s); }
    L->la[j] = n >= 5 || (n && n >= L->r / 4) ? middle(d, n) : NAN; free(d);
}
static void k_cells(int64_t bl, void *v)
{
    lay *L = v; const float T = L->st * (float)L->k;
    EACH(L, i, bl) for (int j = 0; j < L->c; j++) {
        const size_t o = (size_t)i * (size_t)L->c + (size_t)j; const int R = j + 1 < L->c, D = i + 1 < L->r; float a[3], b[3], la = 0, lb = 0, d = 0; const float m = L->w1[j];
        for (int e = 0; e < 3; e++) a[e] = R ? L->Q[e][o + 1] - L->Q[e][o] : NAN, b[e] = D ? L->Q[e][o + (size_t)L->c] - L->Q[e][o] : NAN, la += a[e] * a[e], lb += b[e] * b[e], d += a[e] * b[e];
        la = sqrtf(la), lb = sqrtf(lb); const int ga = la < 1.8f * m + 2 && la > .3f * m, gb = lb < 2.2f * T && lb > .9f * T; float cs = ga && gb ? d / (la * lb) : 0;
        const int ok = ga && gb && fabsf(cs) < .85f; if (!ga) la = m; if (!gb) lb = 1.1f * T; float sn = sqrtf(fmaxf(.05f, 1 - cs * cs));
        L->la[o] = la, L->bx[o] = lb * cs, L->by[o] = lb * sn, L->wr[o] = R ? ok ? 1 : 1e-3f : 0, L->wd[o] = D ? ok ? 1 : 1e-3f : 0;
    }
}
static inline void jac(const lay *L, int i, int j, float *e, float *h, float *f, float *g)   /* the map of a cell: its even part (a turn and a size) and its odd one */
{
    if (j + 1 >= L->c) j--; if (i + 1 >= L->r) i--;
    const size_t o = (size_t)i * (size_t)L->c + (size_t)j, n = o + (size_t)L->c; const float *u = L->x[0], *v = L->x[1], ia = 1 / L->la[o], ib = 1 / L->by[o], bx = L->bx[o];
    const float a = (u[o + 1] - u[o] + L->w1[j]) * ia, c = (v[o + 1] - v[o]) * ia, b = (u[n] - u[o] - a * bx) * ib, d = (v[n] - v[o] - c * bx) * ib; *e = (a + d) / 2, *h = (c - b) / 2, *f = (a - d) / 2, *g = (c + b) / 2;
}
static void k_aim(int64_t bl, void *v)   /* what the cells ask of the nodes, each turned as it lies now: q holds the sides as asked for */
{
    lay *L = v;
    EACH(L, i, bl) for (int j = 0; j < L->c; j++) {
        const size_t o = (size_t)i * (size_t)L->c + (size_t)j; float e, h, f, g; jac(L, i, j, &e, &h, &f, &g); const float n = sqrtf(e * e + h * h), c = n > 1e-6f ? e / n : 1, s = n > 1e-6f ? h / n : 0;
        L->p[0][o] = L->wr[o] * c * L->la[o], L->p[1][o] = L->wr[o] * s * L->la[o], L->q[0][o] = L->wd[o] * (c * L->bx[o] - s * L->by[o]), L->q[1][o] = L->wd[o] * (s * L->bx[o] + c * L->by[o]);
    }
}
static void k_ask(int64_t bl, void *v)   /* b = what is asked - A x, the hold on the heights with it */
{
    lay *L = v; const int C = L->c;
    EACH(L, i, bl) for (int d = 0; d < 2; d++) { const float *x = L->x[d]; for (int j = 0; j < C; j++) {
        const size_t o = (size_t)i * (size_t)C + (size_t)j; float s = L->wr[o] || 1 ? -L->p[d][o] - L->q[d][o] : 0, a = 0;
        if (j) s += L->p[d][o - 1], a += L->wr[o - 1] * (x[o] - x[o - 1] + (d ? 0 : L->w1[j - 1])); if (i) s += L->q[d][o - (size_t)C], a += L->wd[o - (size_t)C] * (x[o] - x[o - (size_t)C]);
        if (j + 1 < C) a += L->wr[o] * (x[o] - x[o + 1] - (d ? 0 : L->w1[j])); if (i + 1 < L->r) a += L->wd[o] * (x[o] - x[o + (size_t)C]);
        if (d) a += L->hold * (x[o] - L->st * (float)L->k * (float)i); L->b[d][o] = s - a;
    } }
}
static void k_first(int64_t bl, void *v)   /* p = z = b / the diagonal */
{
    lay *L = v; double s = 0; const int C = L->c;
    EACH(L, i, bl) for (int j = 0; j < C; j++) {
        const size_t o = (size_t)i * (size_t)C + (size_t)j; L->dg[o] = L->wr[o] + L->wd[o] + (j ? L->wr[o - 1] : 0) + (i ? L->wd[o - (size_t)C] : 0);
        for (int d = 0; d < 2; d++) { const float z = L->b[d][o] / (L->dg[o] + (d ? L->hold : 0)); L->p[d][o] = z, s += (double)z * L->b[d][o]; }
    }
    L->sum[bl] = s;
}
static void k_mul(int64_t bl, void *v)
{
    lay *L = v; double s = 0; const int C = L->c, R = L->r;
    EACH(L, i, bl) for (int d = 0; d < 2; d++) {
        /* by differences, and the step's energy as a sum of squares: a long wave is large beside its slope */
        const size_t o = (size_t)i * (size_t)C; const float *p = L->p[d] + o, *u = i ? p - C : p, *n = i + 1 < R ? p + C : p, *w = L->wr + o, *D = L->wd + o, *U = i ? D - C : D; float *q = L->q[d] + o; const float h = d ? L->hold : 0; double t = 0;
        for (int j = 0; j < C; j++) q[j] = h * p[j] + U[j] * (p[j] - u[j]) + D[j] * (p[j] - n[j]);
        for (int j = 1; j < C; j++) q[j] += w[j - 1] * (p[j] - p[j - 1]); for (int j = 0; j + 1 < C; j++) q[j] += w[j] * (p[j] - p[j + 1]);
        for (int j = 0; j < C; j++) t += (double)(h * p[j] * p[j] + D[j] * (p[j] - n[j]) * (p[j] - n[j])); for (int j = 0; j + 1 < C; j++) t += (double)(w[j] * (p[j + 1] - p[j]) * (p[j + 1] - p[j])); s += t;
    }
    L->sum[bl] = s;
}
/* The long waves. A strip is hundreds of times as long as it is high, and conjugate gradients carry word one cell a step: a coarse level, smoothed, comes out some per cent short, and the finer one would never have it
   lengthened as a whole. So the preconditioner solves, beside the diagonal, for whole columns moved and leant (1 and the row, times a hat every HAT columns): two unknowns a hat, a block tridiagonal system. */
enum { HAT = 16 };
static inline float lean(const lay *L, int i) { return L->r > 1 ? 2.f * (float)i / (float)(L->r - 1) - 1 : 0; }
static void k_cols(int64_t s, void *v)   /* a stretch of columns: what each asks for, moved and leant */
{
    lay *L = v; const int a = (int)s * 512, e = a + 512 < L->c ? a + 512 : L->c; for (int d = 0; d < 2; d++) { float *g = L->cg[d]; double t[1024] = {0};
        for (int i = 0; i < L->r; i++) { const float *b = L->b[d] + (size_t)i * (size_t)L->c, y = lean(L, i); for (int j = a; j < e; j++) t[2 * (j - a)] += (double)b[j], t[2 * (j - a) + 1] += (double)(y * b[j]); }
        for (int j = a; j < e; j++) g[2 * j] = (float)t[2 * (j - a)], g[2 * j + 1] = (float)t[2 * (j - a) + 1]; }
}
static double *QC;   /* a column's sums: right sides x 1, y, yy; down sides x the lean's step squared */
static void k_sums(int64_t s, void *v)
{
    lay *L = v; const int a = (int)s * 512, e = a + 512 < L->c ? a + 512 : L->c; for (int i = 0; i < L->r; i++) { const double y = (double)lean(L, i), q = i + 1 < L->r ? (double)lean(L, i + 1) - y : 0; for (int j = a; j < e; j++) { const size_t o = (size_t)i * (size_t)L->c + (size_t)j; const double w = (double)L->wr[o]; double *Q = QC + 4 * j; Q[0] += w, Q[1] += w * y, Q[2] += w * y * y, Q[3] += (double)L->wd[o] * q * q; } }
}
static void add2(double *m, double w, const double k[3]) { m[0] += w * k[0], m[1] += w * k[1], m[2] += w * k[1], m[3] += w * k[2]; }
static void long_make(lay *L)   /* the system and its factors: diagonal blocks inverted, and what couples a hat to the one before */
{
    const int n = L->nh = (L->c - 1) / HAT + 2; QC = calloc((size_t)L->c * 4, sizeof *QC); uw_par_for((L->c + 511) / 512, k_sums, L); double yy = 0; for (int i = 0; i < L->r; i++) yy += (double)(lean(L, i) * lean(L, i));
    for (int d = 0; d < 2; d++) {
        double *M = calloc((size_t)n * 8, sizeof *M); L->cm[d] = M; L->cg[d] = room((size_t)L->c * 2);
        for (int j = 0; j < L->c; j++) { const int a = j / HAT; const double f = (double)(j % HAT) / HAT, h = 1. / HAT, *Q = QC + 4 * j, dn[3] = {0, 0, Q[3]}, ho[3] = {(double)L->hold * L->r, 0, (double)L->hold * yy}; double *A = M + 8 * a, *B = A + 8;
            if (j + 1 < L->c) add2(A, h * h, Q), add2(B, h * h, Q), add2(B + 4, -h * h, Q);   /* (B + 4: hat a + 1 with hat a) */
            add2(A, (1 - f) * (1 - f), dn), add2(B, f * f, dn), add2(B + 4, f * (1 - f), dn); if (d) add2(A, (1 - f) * (1 - f), ho), add2(B, f * f, ho), add2(B + 4, f * (1 - f), ho); }
        for (int a = 0; a < n; a++) { double *A = M + 8 * a, *O = A + 4; A[0] += 1e-7 * A[0] + 1e-9, A[3] += 1e-7 * A[3] + 1e-9;
            if (a) { const double *I = A - 8, K[4] = {O[0] * I[0] + O[1] * I[2], O[0] * I[1] + O[1] * I[3], O[2] * I[0] + O[3] * I[2], O[2] * I[1] + O[3] * I[3]}; A[0] -= K[0] * O[0] + K[1] * O[1], A[1] -= K[0] * O[2] + K[1] * O[3], A[2] -= K[2] * O[0] + K[3] * O[1], A[3] -= K[2] * O[2] + K[3] * O[3]; memcpy(O, K, sizeof K); }
            const double t = A[0] * A[3] - A[1] * A[2], q[4] = {A[3] / t, -A[1] / t, -A[2] / t, A[0] / t}; memcpy(A, q, sizeof q); }
    }
    free(QC);
}
static void level_(double *y, int n) { double m = 0; for (int a = 0; a < n; a++) m += y[2 * a] / n; for (int a = 0; a < n; a++) y[2 * a] -= m; }
static double long_solve(lay *L)   /* cg: the columns' share of the step to take; returns what it adds to b M b */
{
    uw_par_on(L->c < 4096 ? 1 : 8, (L->c + 511) / 512, k_cols, L); double all = 0; const int n = L->nh; double *y = calloc((size_t)n * 4, sizeof *y), *g = y + 2 * n;
    for (int d = 0; d < 2; d++) {
        const double *M = L->cm[d]; float *G = L->cg[d]; memset(y, 0, (size_t)n * 4 * sizeof *y); for (int j = 0; j < L->c; j++) { const int a = j / HAT; const double f = (double)(j % HAT) / HAT; for (int e = 0; e < 2; e++) g[2 * a + e] += (1 - f) * (double)G[2 * j + e], g[2 * a + 2 + e] += f * (double)G[2 * j + e]; }
        if (!d) level_(g, n);   /* (nothing holds the strip as a whole along its length) */
        memcpy(y, g, (size_t)n * 2 * sizeof *y); for (int a = 1; a < n; a++) { const double *K = M + 8 * a + 4; y[2 * a] -= K[0] * y[2 * a - 2] + K[1] * y[2 * a - 1], y[2 * a + 1] -= K[2] * y[2 * a - 2] + K[3] * y[2 * a - 1]; }
        for (int a = n - 1; a >= 0; a--) { const double *I = M + 8 * a, u = I[0] * y[2 * a] + I[1] * y[2 * a + 1], w = I[2] * y[2 * a] + I[3] * y[2 * a + 1]; y[2 * a] = u, y[2 * a + 1] = w; if (a + 1 < n) { const double *K = I + 12; y[2 * a] -= K[0] * y[2 * a + 2] + K[2] * y[2 * a + 3], y[2 * a + 1] -= K[1] * y[2 * a + 2] + K[3] * y[2 * a + 3]; } }
        if (!d) level_(y, n); for (int a = 0; a < 2 * n; a++) all += y[a] * g[a]; for (int j = 0; j < L->c; j++) { const int a = j / HAT; const double f = (double)(j % HAT) / HAT; for (int e = 0; e < 2; e++) G[2 * j + e] = (float)((1 - f) * y[2 * a + e] + f * y[2 * a + 2 + e]); }
    }
    free(y); return all;
}
static void k_step(int64_t bl, void *v)
{
    lay *L = v; double s = 0; const float a = (float)L->al;
    EACH(L, i, bl) for (int d = 0; d < 2; d++) {
        const size_t o = (size_t)i * (size_t)L->c; float *x = L->x[d] + o, *b = L->b[d] + o; const float *p = L->p[d] + o, *q = L->q[d] + o, *g = L->dg + o, h = d ? L->hold : 0; double t = 0;
        for (int j = 0; j < L->c; j++) x[j] += a * p[j], b[j] -= a * q[j], t += (double)(b[j] * b[j] / (g[j] + h)); s += t;
    }
    L->sum[bl] = s;
}
static void k_dir(int64_t bl, void *v)
{
    lay *L = v; const float e = (float)L->be;
    EACH(L, i, bl) for (int d = 0; d < 2; d++) { const size_t o = (size_t)i * (size_t)L->c; float *p = L->p[d] + o; const float *b = L->b[d] + o, *g = L->dg + o, h = d ? L->hold : 0; const float *c = L->cg[d], y = lean(L, i); for (int j = 0; j < L->c; j++) p[j] = b[j] / (g[j] + h) + c[2 * j] + y * c[2 * j + 1] + e * p[j]; }
}
static int solve(lay *L, int most, double tol)
{
    on(L, k_aim), on(L, k_ask), on(L, k_first); long_make(L); double rz = total(L) + long_solve(L), r0 = rz; int i = 0; L->be = 0, on(L, k_dir);
    for (; i < most && rz > 0; i++) {
        on(L, k_mul); const double pq = total(L); if (!(pq > 0)) break; L->al = rz / pq; on(L, k_step); const double n = total(L) + long_solve(L); L->be = n / rz, rz = n; if (rz < tol * tol * r0) { i++; break; } on(L, k_dir);
    }
    for (int d = 0; d < 2; d++) free(L->cg[d]), free(L->cm[d]);
    return i;
}
static void k_stretch(int64_t bl, void *v)
{
    lay *L = v; EACH(L, i, bl) for (int j = 0; j < L->c; j++) { const size_t o = (size_t)i * (size_t)L->c + (size_t)j; float e, h, f, g; jac(L, i, j, &e, &h, &f, &g); const float a = sqrtf(e * e + h * h), b = sqrtf(f * f + g * g); L->q[0][o] = a + b, L->q[1][o] = a - b; }
}
static void figures(lay *L, double out[5])   /* s1/s2 and |ln s1 s2|, middle and 95 in 100, and the share folded over; of at most some 4 million cells */
{
    on(L, k_stretch); const size_t N = (size_t)L->r * (size_t)L->c, by = N / 4000000 + 1; float *a = room(N / by + 1), *b = room(N / by + 1); int n = 0; long f = 0, t = 0;
    for (size_t o = 0; o < N; o += by) if (L->wr[o] > .5f) { t++; const float s = L->q[0][o], q = L->q[1][o]; if (q <= 0) { f++; continue; } a[n] = s / q, b[n++] = fabsf(logf(s * q)); }
    qsort(a, (size_t)n, sizeof *a, cmpf), qsort(b, (size_t)n, sizeof *b, cmpf); out[0] = n ? a[n / 2] : NAN, out[1] = n ? a[(size_t)n * 95 / 100] : NAN, out[2] = n ? b[n / 2] : NAN, out[3] = n ? b[(size_t)n * 95 / 100] : NAN, out[4] = t ? (double)f / (double)t : 0; free(a), free(b);
}
static float *GX; static double *GU; static int GR, GC;   /* the coarser level's places, carried to this one */
static void k_finer(int64_t bl, void *v)
{
    lay *L = v; const int d = L->seg[0];
    EACH(L, i, bl) { int a = i / 2; if (a > GR - 2) a = GR - 2; if (a < 0) a = 0; const float y = (float)i / 2 - (float)a;
        for (int j = 0; j < L->c; j++) { int c = j / 2; if (c > GC - 2) c = GC - 2; const float x = (float)j / 2 - (float)c, *g = GX + (size_t)a * (size_t)GC + (size_t)c, *n = g + GC; L->x[d][(size_t)i * (size_t)L->c + (size_t)j] = (1 - y) * ((1 - x) * g[0] + x * g[1]) + y * ((1 - x) * n[0] + x * n[1]) + (d ? 0 : (float)((double)(1 - x) * GU[c] + (double)x * GU[c + 1] - L->U[j])); } }
}
/* ---- the flat points' places in the strip ---- */
typedef struct { const lay *L; float *g[2]; long ow, oh; double u0, v0, st; const float *lo, *hi; } ras;
static void k_ras(int64_t s, void *v)   /* a band of columns of the picture: every cell that touches it, the doubtful ones first */
{
    const ras *A = v; const lay *L = A->L; const long x0 = s * 256, x1 = x0 + 256 < A->ow ? x0 + 256 : A->ow; const float *X = L->x[0], *Y = L->x[1];
    for (int good = 0; good < 2; good++) for (int j = 0; j + 1 < L->c; j++) {
        if ((A->hi[j] - A->u0) / A->st < (double)x0 || (A->lo[j] - A->u0) / A->st > (double)x1) continue;
        for (int i = 0; i + 1 < L->r; i++) {
            const size_t o = (size_t)i * (size_t)L->c + (size_t)j; if ((L->wr[o] > .5f) != good) continue;
            const size_t q[4] = {o, o + 1, o + (size_t)L->c, o + (size_t)L->c + 1}; double x[4], y[4]; for (int e = 0; e < 4; e++) x[e] = (L->U[j + (e & 1)] + (double)X[q[e]] - A->u0) / A->st, y[e] = (Y[q[e]] - A->v0) / A->st;
            static const int T[2][3] = {{0, 1, 3}, {0, 3, 2}}; static const float GCx[4] = {0, 1, 0, 1}, GRy[4] = {0, 0, 1, 1};
            for (int t = 0; t < 2; t++) {
                const int a = T[t][0], b = T[t][1], c = T[t][2]; const double de = (x[b] - x[a]) * (y[c] - y[a]) - (x[c] - x[a]) * (y[b] - y[a]); if (fabs(de) < 1e-9) continue;
                const double xa = fmin(x[a], fmin(x[b], x[c])), xb = fmax(x[a], fmax(x[b], x[c])), ya = fmin(y[a], fmin(y[b], y[c])), yb = fmax(y[a], fmax(y[b], y[c])); if (xb < (double)x0 || xa >= (double)x1 || yb < 0 || ya > (double)(A->oh - 1)) continue;
                const long px = (long)fmax((double)x0, ceil(xa)), pe = (long)fmin((double)x1 - 1, floor(xb)), py = (long)fmax(0, ceil(ya)), qe = (long)fmin((double)A->oh - 1, floor(yb));
                for (long r = py; r <= qe; r++) for (long m = px; m <= pe; m++) {
                    const double f = (((double)m - x[a]) * (y[c] - y[a]) - (x[c] - x[a]) * ((double)r - y[a])) / de, g = ((x[b] - x[a]) * ((double)r - y[a]) - ((double)m - x[a]) * (y[b] - y[a])) / de, h = 1 - f - g; if (f < -1e-9 || g < -1e-9 || h < -1e-9) continue;
                    const size_t w = (size_t)r * (size_t)A->ow + (size_t)m; A->g[0][w] = (float)(((double)j + h * GCx[a] + f * GCx[b] + g * GCx[c]) * L->k), A->g[1][w] = (float)(((double)i + h * GRy[a] + f * GRy[b] + g * GRy[c]) * L->k);
                }
            }
        }
    }
}
static int cmpi(const void *a, const void *b) { return *(const int *)a - *(const int *)b; }
static double spread(const lay *L)   /* the middle of the rows' lengths */
{
    float *v = room((size_t)L->r); int n = 0; for (int i = 0; i < L->r; i++) v[n++] = (float)L->U[L->c - 1] + L->x[0][(size_t)(i + 1) * (size_t)L->c - 1] - L->x[0][(size_t)i * (size_t)L->c]; const double m = middle(v, n); free(v); return m;
}
int cmd_lay(int argc, char **argv)
{
    if (argc < 4) return fprintf(stderr, "usage: uw lay TURNS OUT [--turns A:B] [--every 2] [--step 8] [--hold 23000] [--apart 1] [--more 1] [--most 400] [--tol 1e-3]   (uwlay.c)\n"), 2;
    const double t0 = now(); const char *in = argv[2], *out = argv[3]; const int D = atoi(opt(argc, argv, "--every", "2")), apart = atoi(opt(argc, argv, "--apart", "1")); const double step = atof(opt(argc, argv, "--step", "8")), hold = atof(opt(argc, argv, "--hold", "23000")), more = atof(opt(argc, argv, "--more", "1")), tol = atof(opt(argc, argv, "--tol", "1e-3")); const int most = atoi(opt(argc, argv, "--most", "400"));
    int A = 0, B = 999999; sscanf(opt(argc, argv, "--turns", "0:999999"), "%d:%d", &A, &B); if (D < 1 || !(step > 0) || !(hold > 0)) return fprintf(stderr, "uw lay: --every, --step and --hold must be above 0\n"), 2;
    DIR *dp = opendir(in); if (!dp) return fprintf(stderr, "uw lay: no folder %s\n", in), 1; int *no = nullptr, n = 0;
    for (struct dirent *e; (e = readdir(dp));) { int k; char x; if (sscanf(e->d_name, "w%d%c", &k, &x) == 1 && strlen(e->d_name) == 4 && k >= A && k <= B) no = realloc(no, sizeof *no * (size_t)(n + 1)), no[n++] = k; }
    closedir(dp); if (!n) return fprintf(stderr, "uw lay: no turns wNNN in %s\n", in), 1; qsort(no, (size_t)n, sizeof *no, cmpi);
    lay *L = calloc(1, sizeof *L); float **T = calloc((size_t)n * 3, sizeof *T); int *wd = calloc((size_t)n, sizeof *wd), *at = calloc((size_t)n + 1, sizeof *at);
    for (int i = 0; i < n; i++) { for (int d = 0; d < 3; d++) {
            char p[1200]; int w, h; snprintf(p, sizeof p, "%s/w%03d/%c.tif", in, no[i], "zyx"[d]); if (!(T[3 * i + d] = tiff_read_f32(p, &w, &h))) return fprintf(stderr, "uw lay: cannot read %s (float32, not packed)\n", p), 1;
            if (d ? w != wd[i] : 0 || (i && h != L->R) || (d && h != L->R)) return fprintf(stderr, "uw lay: %s is %d x %d, not like the others\n", p, w, h), 1; wd[i] = w, L->R = h; }
        at[i + 1] = at[i] + wd[i] - (apart && i + 1 < n); }
    L->C = at[n]; for (int d = 0; d < 3; d++) { L->P[d] = room((size_t)L->R * (size_t)L->C);
        for (int i = 0; i < n; i++) { const float *z = T[3 * i], *s = T[3 * i + d]; for (int r = 0; r < L->R; r++) for (int c = 0; c < at[i + 1] - at[i]; c++) { const size_t g = (size_t)r * (size_t)wd[i] + (size_t)c; L->P[d][(size_t)r * (size_t)L->C + (size_t)(at[i] + c)] = z[g] >= 0 ? s[g] : NAN; } } }
    for (int i = 0; i < 3 * n; i++) free(T[i]); free(T);
    {   /* voxels a row, and the first row's height */
        float *v = room(200000); int m = 0; const size_t N = (size_t)(L->R - 1) * (size_t)L->C, by = N / 190000 + 1; for (size_t g = 0; g < N; g += by) { const float q = L->P[0][g + (size_t)L->C] - L->P[0][g]; if (isfinite(q)) v[m++] = q; } L->st = middle(v, m); free(v); if (!(L->st > 0)) return fprintf(stderr, "uw lay: rows are not heights\n"), 1; }
    printf("uw lay: %d turns w%03d to w%03d, %d rows of %.2f voxels, %d columns; %.0f s\n", n, no[0], no[n - 1], L->R, L->st, L->C, now() - t0), fflush(stdout);
    int top = D; while ((L->R - 1) / (2 * top) + 1 >= 24 && (L->C - 1) / (2 * top) + 1 >= 8) top *= 2;
    double f0[5] = {0}, f1[5] = {0}; static const int rounds[] = {5, 8, 15, 30, 60, 100}; int lv = 0; for (int k = D; k < top; k *= 2) lv++;
    for (int k = top; k >= D; k /= 2, lv--) {
        L->k = k, L->r = (L->R - 1) / k + 1, L->c = (L->C - 1) / k + 1; const size_t N = (size_t)L->r * (size_t)L->c; L->hold = (float)((double)k * L->st / hold * ((double)k * L->st / hold)); L->sum = calloc((size_t)ROWS(L) + 1, sizeof(double));
        for (int d = 0; d < 3; d++) L->Q[d] = room(N); on(L, k_nodes); L->la = room(N), L->bx = room(N), L->by = room(N), L->wr = room(N), L->wd = room(N), L->w1 = room((size_t)L->c), L->U = calloc((size_t)L->c + 1, sizeof(double));
        uw_par_for(L->c, k_col, L); L->la[L->c - 1] = NAN; { float *v = room((size_t)L->c); int m = 0; for (int j = 0; j < L->c; j++) if (isfinite(L->la[j])) v[m++] = L->la[j]; const float g = middle(v, m); free(v); for (int j = 0; j < L->c; j++) L->w1[j] = isfinite(L->la[j]) ? L->la[j] : g; for (int j = 0; j + 1 < L->c; j++) L->U[j + 1] = L->U[j] + (double)L->w1[j]; }
        on(L, k_cells); for (int d = 0; d < 3; d++) free(L->Q[d]);
        if (k == top || k == D) {   /* rows as heights, columns by their usual step: the start, and what the result is held against */
            float *o[2] = {L->x[0], L->x[1]}; L->q[0] = room(N), L->q[1] = room(N); L->x[0] = room(N), L->x[1] = room(N); for (int j = 0; j < L->c; j++) { for (int i = 0; i < L->r; i++) L->x[0][(size_t)i * (size_t)L->c + (size_t)j] = 0, L->x[1][(size_t)i * (size_t)L->c + (size_t)j] = L->st * (float)k * (float)i; }
            if (k == D) figures(L, f0); if (k != top) free(L->x[0]), free(L->x[1]), L->x[0] = o[0], L->x[1] = o[1]; free(L->q[0]), free(L->q[1]);
        }
        if (k != top) for (int d = 0; d < 2; d++) { GX = L->x[d], L->x[d] = room(N), L->seg = &d, on(L, k_finer), free(GX); } if (k != top) free(GU);
        for (int d = 0; d < 2; d++) L->b[d] = room(N), L->p[d] = room(N), L->q[d] = room(N); L->dg = room(N); int it = 0; const int ro = (int)(more * rounds[lv > 5 ? 5 : lv]); for (int i = 0; i < ro; i++) it += solve(L, k > 2 * D ? most : most * 3 / 10, tol);
        figures(L, f1); printf("uw lay: cells of %d: %d x %d, %d rounds, %d steps, length %.0f; s1/s2 %.3f, 95 in 100 %.3f; |ln s1 s2| %.3f, %.3f; folded %.5f; %.0f s\n", k, L->r, L->c, ro, it, spread(L), f1[0], f1[1], f1[2], f1[3], f1[4], now() - t0), fflush(stdout);
        for (int d = 0; d < 2; d++) free(L->b[d]), free(L->p[d]), free(L->q[d]); free(L->dg), free(L->sum), free(L->w1), GU = L->U, GR = L->r, GC = L->c;
        if (k > D) free(L->la), free(L->bx), free(L->by), free(L->wr), free(L->wd);
    }
    /* the picture's frame: what is trusted */
    double u0 = INFINITY, u1 = -INFINITY, v0 = INFINITY, v1 = -INFINITY; float *lo = room((size_t)L->c), *hi = room((size_t)L->c);
    for (int j = 0; j < L->c; j++) lo[j] = INFINITY, hi[j] = -INFINITY;
    for (int i = 0; i < L->r; i++) for (int j = 0; j < L->c; j++) { const size_t o = (size_t)i * (size_t)L->c + (size_t)j; const float u = (float)L->U[j] + L->x[0][o], v = L->x[1][o]; for (int e = j ? j - 1 : 0; e <= j; e++) lo[e] = fminf(lo[e], u), hi[e] = fmaxf(hi[e], u); if (L->wr[o] > .5f) u0 = fmin(u0, u), u1 = fmax(u1, u), v0 = fmin(v0, v), v1 = fmax(v1, v); }
    if (!(u1 > u0)) return fprintf(stderr, "uw lay: no surface\n"), 1; u0 -= 2 * D * L->st, v0 -= 2 * D * L->st, u1 += 2 * D * L->st, v1 += 2 * D * L->st;
    ras Z = {L, {nullptr, nullptr}, (long)((u1 - u0) / step) + 1, (long)((v1 - v0) / step) + 1, u0, v0, step, lo, hi}; const size_t N = (size_t)Z.ow * (size_t)Z.oh; for (int d = 0; d < 2; d++) { Z.g[d] = room(N); for (size_t i = 0; i < N; i++) Z.g[d][i] = NAN; }
    uw_par_for((Z.ow + 255) / 256, k_ras, &Z); mkdir(out, 0755); char p[1300], h[256]; snprintf(p, sizeof p, "%s/map.npy", out); FILE *f = uw_new(p, "wb"); int hl = snprintf(h, sizeof h, "{'descr': '<f4', 'fortran_order': False, 'shape': (2, %ld, %ld), }", Z.oh, Z.ow); while ((10 + hl + 1) % 64) h[hl++] = ' '; h[hl++] = '\n';
    const uint8_t hd[10] = {0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0, (uint8_t)(hl & 255), (uint8_t)(hl >> 8)}; fwrite(hd, 1, 10, f), fwrite(h, 1, (size_t)hl, f); for (int d = 0; d < 2; d++) fwrite(Z.g[d], 4, N, f); uw_end(f, p);
    snprintf(p, sizeof p, "%s/lay.json", out); f = uw_new(p, "w"); fprintf(f, "{\"turns\": ["); for (int i = 0; i < n; i++) fprintf(f, "%s\"w%03d\"", i ? ", " : "", no[i]); fprintf(f, "],\n \"first\": ["); for (int i = 0; i <= n; i++) fprintf(f, "%s%d", i ? ", " : "", at[i]);
    fprintf(f, "],\n \"rows\": %d, \"columns\": %d, \"every\": %d, \"hold\": %g,\n \"step\": %g, \"u0\": %.4f, \"v0\": %.4f, \"width\": %ld, \"height\": %ld,\n", L->R, L->C, D, hold, step, u0, v0, Z.ow, Z.oh);
    fprintf(f, " \"before\": {\"s1_s2\": [%.4f, %.4f], \"ln_s1s2\": [%.4f, %.4f]},\n \"laid\": {\"s1_s2\": [%.4f, %.4f], \"ln_s1s2\": [%.4f, %.4f], \"folded\": %.6f},\n \"seconds\": %.0f}\n", f0[0], f0[1], f0[2], f0[3], f1[0], f1[1], f1[2], f1[3], f1[4], now() - t0); uw_end(f, p);
    printf("uw lay: %ld x %ld points, one every %g voxels, %.0f voxels long and %.0f high; rows as heights: s1/s2 %.3f, %.3f, laid %.3f, %.3f; %.0f s\n", Z.ow, Z.oh, step, u1 - u0, v1 - v0, f0[0], f0[1], f1[0], f1[1], now() - t0); return 0;
}
