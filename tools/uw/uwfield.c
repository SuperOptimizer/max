/* uw field TILEDIR SYNC.tsv OUT.npy --umb FILE [--sense -1] [--iters 12] [--cg 40] [--tz Z0,Z1] [--lock .3] [--air .2] [--across 0] [--eps .1] [--hard 4] [--rim 19] [--more DIR,SYNC.tsv]... [--grid FILE.f32]
   one winding field S for a whole scroll, that may break anywhere: also inside a tile.
   S = phase + sense x angle / 2 pi round the centre line (--umb: z y x, level voxels, straight between lines) has one value at a place and grows by one a turn. Unknown: S on a grid of 8 voxels.
   What a tile says of two neighbouring cells is its own phase's step between them (with its sign from SYNC.tsv, uw sync's; its offset is not used but to start from): inside a tile the phase
   is continuous, so nothing is wrapped. Where tiles say different things an edge keeps the two weightiest answers. The robust sum over all edges is made small by reweighted least
   squares (conjugate gradients, multigrid): first an L1 (--eps, turns), for the last --hard rounds a cost that stops growing, so what cannot be made to agree is cut in few places, at the
   least weight. --lock: a cell is also drawn to the nearest whole number of turns from what its tiles say a sheet's middle is. --air: the weight of a cell without a ridge near it.
   --across A: a step of d turns weighs 1 / (1 + (A d)^2): steps across the sheets are trusted less than steps along them. --more: further tiles of the same scroll (another grid, other flips).
   OUT.npy: S [973][1024][601] on the published field's polar grid (tools/wsmfull.py; another: UW_GRID, uwgrid.h), read with the tiles' own phase between the grid's cells. --iters 0: the plain sync, each place from its
   heaviest tile. --grid: S on the grid as well.
   --inward W (1): a tile's cells weigh W where its phase runs inwards over 32 voxels, against its own sign.
   --split NEAR,FAR[,W[,SIDE]] (off): with --more, tiles shown to the net magnified (their side under SIDE, 192): a magnified tile's cell weighs W (.1) unless its own phase has its sheets closer than NEAR voxels,
   (NEAR is for x 1.5; at x M: NEAR 1.5 / M), a plain one's unless further apart than FAR, a fifth of a ramp to each side; the field is then read out from all sets by these weights.
   --own 1: the sets after the first take each tile's sign from the tile itself, outwards from the centre line where that is clear (tiles in islands: a sync has a sign an island).
   --snap 1: the part of a turn from the tiles' vote (as uw sync --circ blends), only the whole turn from the solve.
   --fine FILE.f32: instead of OUT.npy, a box's phase at half resolution, as uw sync writes it (tools/wsmscore.py). */
#include <dirent.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "uwout.h"
#include "uwgrid.h"
#include "uwpar.h"
#include "uwalong.h"
enum { C = 4 };   /* half-resolution cells a grid cell */
typedef struct { long long id; int g[3]; int64_t o[3]; int s, used; float off; const char *dir; float *phi; uint8_t *b, *fg; float *cm, *vm; } ftile;
typedef struct { ftile *T; int n, S, H; int no[3]; int *at; int64_t *oy, *ox; } fset;
static double (*UM)[3];
static int NU, IT = 12, NCG = 40, HARD = 4, RIM = 19, SNAP = 0;
static double SENSE = -1;
static int OWN = 0;
static float INW = 1, VNEAR = 0, VHI = 0, VW = .1f, VSIDE = 192;
static _Atomic int64_t NIN, NALL;
static float LOCK = .3f, AIR = .2f, ACROSS = 0, EPS = .1f;
static int64_t N[3], LO[3], NC;   /* the grid, its first cell in whole-scan cells */
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec; }
static void *xa(size_t n) { void *p = calloc(n ? n : 1, 1); if (!p) fprintf(stderr, "uw field: no memory for %.2f GB\n", (double)n / 1e9), exit(1); return uw_got(p, n); }
static void axis(double z, double *y, double *x)
{
    int k = 0;
    while (k + 2 < NU && UM[k + 1][0] < z) k++;
    const double f = NU > 1 ? fmin(fmax((z - UM[k][0]) / (UM[k + 1][0] - UM[k][0]), 0), 1) : 0;
    *y = UM[k][1] + (NU > 1 ? f * (UM[k + 1][1] - UM[k][1]) : 0), *x = UM[k][2] + (NU > 1 ? f * (UM[k + 1][2] - UM[k][2]) : 0);
}
static double wr(double a) { return a - rint(a); }
/* turns of angle (0 .. 1) at a level voxel */
static double ang(double z, double y, double x) { double cy, cx; axis(z, &cy, &cx); const double a = atan2(y - cy, x - cx) / (2 * M_PI); return a - floor(a); }
static int by_g(const void *a, const void *b) { const ftile *x = a, *y = b; for (int k = 0; k < 3; k++) if (x->g[k] != y->g[k]) return x->g[k] < y->g[k] ? -1 : 1; return 0; }
static fset read_set(const char *dir, const char *sync, int64_t z0, int64_t z1)
{
    fset F = {0};
    int cap = 1024;
    char p[1300], l[512];
    F.T = xa(sizeof *F.T * (size_t)cap);
    DIR *d = opendir(dir);
    if (!d) fprintf(stderr, "uw field: no %s\n", dir), exit(1);
    for (struct dirent *e; (e = readdir(d));) {
        if (strncmp(e->d_name, "tiles", 5) || !strstr(e->d_name, ".tsv")) continue;
        snprintf(p, sizeof p, "%s/%s", dir, e->d_name);
        FILE *f = fopen(p, "r");
        while (f && fgets(l, sizeof l, f)) {
            long long q[7], S;
            if (*l == '#') { if (sscanf(l, "# idx gz gy gx oz oy ox (side %lld", &S) == 1) F.S = (int)S; continue; }
            if (sscanf(l, "%lld %lld %lld %lld %lld %lld %lld", q, q + 1, q + 2, q + 3, q + 4, q + 5, q + 6) != 7 || q[4] + F.S <= z0 || q[4] >= z1) continue;
            if (F.n == cap) F.T = realloc(F.T, sizeof *F.T * (size_t)(cap *= 2));
            F.T[F.n++] = (ftile){.id = q[0], .g = {(int)q[1], (int)q[2], (int)q[3]}, .o = {q[4], q[5], q[6]}, .dir = dir};
        }
        if (f) fclose(f);
    }
    closedir(d), F.H = F.S / 2;
    qsort(F.T, (size_t)F.n, sizeof *F.T, by_g);
    int k = 0;
    for (int i = 0; i < F.n; i++) if (!k || by_g(F.T + i, F.T + k - 1)) F.T[k++] = F.T[i];
    F.n = k;
    long long mx = 0;
    for (int i = 0; i < F.n; i++) { if (F.T[i].id > mx) mx = F.T[i].id; for (int a = 0; a < 3; a++) if (F.T[i].g[a] >= F.no[a]) F.no[a] = F.T[i].g[a] + 1; }
    int *by = xa(sizeof *by * (size_t)(mx + 2)), got = 0;
    for (int i = 0; i < F.n; i++) by[F.T[i].id] = i + 1;
    FILE *f = fopen(sync, "r");
    if (!f) fprintf(stderr, "uw field: no %s\n", sync), exit(1);
    long long id; int s; float o;
    while (fscanf(f, "%lld %d %f", &id, &s, &o) == 3) if (id <= mx && by[id]) F.T[by[id] - 1].s = s, F.T[by[id] - 1].off = o, got++;
    fclose(f), free(by);
    F.at = xa(sizeof *F.at * (size_t)F.no[0] * (size_t)F.no[1] * (size_t)F.no[2]);
    for (int i = 0; i < F.n; i++) F.at[((int64_t)F.T[i].g[0] * F.no[1] + F.T[i].g[1]) * F.no[2] + F.T[i].g[2]] = i + 1;
    printf("uw field: %s: %d tiles of side %d, %d with a sign\n", dir, F.n, F.S, got);
    return F;
}
static int load(ftile *t, int H)
{
    const size_t H3 = (size_t)H * (size_t)H * (size_t)H;
    char p[1300];
    snprintf(p, sizeof p, "%s/t%07lld.bin", t->dir, t->id);
    FILE *f = fopen(p, "rb");
    int16_t *q = xa(2 * H3);
    t->phi = xa(4 * H3), t->b = xa(H3), t->fg = xa(H3);
    if (!f || fread(q, 2, H3, f) != H3 || fread(t->b, 1, H3, f) != H3 || fread(t->fg, 1, H3, f) != H3) fprintf(stderr, "uw field: cannot read %s\n", p), exit(1);
    fclose(f);
    for (size_t i = 0; i < H3; i++) t->phi[i] = (float)q[i] / 2048;
    free(q);
    return 0;
}
static void unload(ftile *t) { free(t->phi), free(t->b), free(t->fg), free(t->cm), free(t->vm), t->phi = t->cm = t->vm = nullptr, t->b = t->fg = nullptr; }
/* a tile's cells: the first whole one a (in scan cells) and how many */
static void cells(const ftile *t, int H, int64_t a[3], int n[3]) { for (int k = 0; k < 3; k++) { const int64_t o = t->o[k] / 2; a[k] = (o + C - 1) / C, n[k] = (int)((o + H) / C - a[k]); } }
static float taper(double m, double rim) { if (m >= rim) return 1; const double s = sin(M_PI / 2 * (m + .5) / (rim + .5)); return (float)(s * s) + .01f; }

/* what the tiles say: two answers an edge, and a cell's phasor */
static int16_t *D1[3], *D2[3];
static uint8_t *W1[3], *W2[3];
static float *PC, *PS, *X, *WB;
enum { DQ = 2048 };
static const float WQ = 40;
static void tell(int a, int64_t i, float d, float w)
{
    int16_t *d1 = D1[a] + i, *d2 = D2[a] + i;
    uint8_t *w1 = W1[a] + i, *w2 = W2[a] + i;
    const float v1 = (float)*w1 / WQ, v2 = (float)*w2 / WQ;
    d = fminf(fmaxf(d, -15.9f), 15.9f);
    const float e1 = (float)*d1 / DQ, e2 = (float)*d2 / DQ;
    if (!*w1 || fabsf(d - e1) < .12f) { const float s = v1 + w; *d1 = (int16_t)lrintf((v1 * e1 + w * d) / s * DQ), *w1 = (uint8_t)fminf(255, ceilf(s * WQ)); }
    else if (!*w2 || fabsf(d - e2) < .12f) { const float s = v2 + w; *d2 = (int16_t)lrintf((v2 * e2 + w * d) / s * DQ), *w2 = (uint8_t)fminf(255, ceilf(s * WQ)); }
    else if (w > fminf(v1, v2)) { if (v1 < v2) *d1 = (int16_t)lrintf(d * DQ), *w1 = (uint8_t)fminf(255, ceilf(w * WQ)); else *d2 = (int16_t)lrintf(d * DQ), *w2 = (uint8_t)fminf(255, ceilf(w * WQ)); }
}
static void means(const ftile *t, int H, const int64_t a[3], const int n[3], float *m, float *r, float *fg)
{
    for (int z = 0; z < n[0]; z++) for (int y = 0; y < n[1]; y++) for (int x = 0; x < n[2]; x++) {
        float s = 0;
        int f = 0, b = 0;
        const int64_t o[3] = {(a[0] + z) * C - t->o[0] / 2, (a[1] + y) * C - t->o[1] / 2, (a[2] + x) * C - t->o[2] / 2};
        for (int64_t i = 0; i < C; i++) for (int64_t j = 0; j < C; j++) for (int64_t k = 0; k < C; k++) {
            const int64_t v = ((o[0] + i) * H + o[1] + j) * H + o[2] + k;
            s += t->phi[v], f += t->fg[v] != 0;
            if (t->b[v] > b) b = t->b[v];
        }
        const int q = (z * n[1] + y) * n[2] + x;
        m[q] = s / (C * C * C);
        if (r) r[q] = (float)b / 255, fg[q] = (float)f / (C * C * C);
    }
}
/* --split: from the phase's steepness, over 3 cells, the distance between sheets this tile sees, and from that what a cell weighs */
static void view(const float *c, const int n[3], int H, float *f)
{
    const int plain = 2 * H >= (int)VSIDE;
    const float near = VNEAR * 1.5f * 2 * (float)H / VSIDE;
    const int st[3] = {n[1] * n[2], n[2], 1};
    for (int z = 0; z < n[0]; z++) for (int y = 0; y < n[1]; y++) for (int x = 0; x < n[2]; x++) {
        const int i = (z * n[1] + y) * n[2] + x, p[3] = {z, y, x};
        float g2 = 0;
        for (int k = 0; k < 3; k++) { const int u = p[k] ? 1 : 0, o = p[k] + 1 < n[k] ? 1 : 0; const float d = u + o ? (c[i + o * st[k]] - c[i - u * st[k]]) / (float)((u + o) * 2 * C) : 0; g2 += d * d; }
        const float q = 1 / fmaxf(sqrtf(g2), 1e-4f), a = plain ? fminf(fmaxf((q / VHI - .8f) / .4f, 0), 1) : fminf(fmaxf((1.2f - q / near) / .4f, 0), 1);
        f[i] = VW + (1 - VW) * a;
    }
}
typedef struct { fset *F; const int *L; int first; } ajob;
static void gather(int64_t q, void *v)
{
    ajob *J = v;
    ftile *t = J->F->T + J->L[q];
    const int H = J->F->H;
    if (!t->s) return;
    load(t, H);
    int64_t a[3];
    int n[3];
    cells(t, H, a, n);
    const int m = n[0] * n[1] * n[2];
    float *c = xa(4 * (size_t)m), *r = xa(4 * (size_t)m), *fg = xa(4 * (size_t)m), *w = xa(4 * (size_t)m);
    double *an = xa(8 * (size_t)m);
    means(t, H, a, n, c, r, fg);
    const double rim = VHI > 0 ? RIM * 2. * H / VSIDE : RIM;
    const double a0 = ang((double)t->o[0] + H, (double)t->o[1] + H, (double)t->o[2] + H);
    for (int z = 0; z < n[0]; z++) for (int y = 0; y < n[1]; y++) for (int x = 0; x < n[2]; x++) {
        const int i = (z * n[1] + y) * n[2] + x;
        double e = 1e9;
        const int p[3] = {z, y, x};
        for (int k = 0; k < 3; k++) { const double u = (double)(a[k] + p[k]) * C + .5 * C - (double)t->o[k] / 2; e = fmin(e, fmin(u, H - u)); }
        w[i] = fg[i] < .5f ? 0 : taper(e, rim) * (AIR + (1 - AIR) * fminf(1, r[i] / .4f));
        an[i] = a0 + wr(ang((double)(a[0] + z) * 2 * C + C, (double)(a[1] + y) * 2 * C + C, (double)(a[2] + x) * 2 * C + C) - a0);
    }
    const int st[3] = {n[1] * n[2], n[2], 1};
    if (VHI > 0) {
        float *f = xa(4 * (size_t)m);
        view(c, n, H, f);
        for (int i = 0; i < m; i++) w[i] *= f[i];
        free(f);
    }
    if (INW < 1) {   /* a tile whose phase runs inwards here, over 32 voxels, while its sign says outwards: it has turned over inside */
        uint8_t *in = xa((size_t)m);
        int64_t na = 0, ni = 0;
        for (int z = 0; z < n[0]; z++) {
            double cy, cx;
            axis((double)(a[0] + z) * 2 * C + C, &cy, &cx);
            for (int y = 0; y < n[1]; y++) for (int x = 0; x < n[2]; x++) {
                const int i = (z * n[1] + y) * n[2] + x, y0 = y > 1 ? y - 2 : 0, y1 = y + 2 < n[1] ? y + 2 : n[1] - 1, x0 = x > 1 ? x - 2 : 0, x1 = x + 2 < n[2] ? x + 2 : n[2] - 1;
                if (!(w[i] > 0)) continue;
                const double ry = (double)(a[1] + y) * 2 * C + C - cy, rx = (double)(a[2] + x) * 2 * C + C - cx;
                const double gy = (c[i + (y1 - y) * n[2]] - c[i - (y - y0) * n[2]]) / (y1 > y0 ? y1 - y0 : 1), gx = (c[i + x1 - x] - c[i - (x - x0)]) / (x1 > x0 ? x1 - x0 : 1);
                in[i] = t->s * (gy * ry + gx * rx) < 0, na++, ni += in[i];
            }
        }
        for (int i = 0; i < m; i++) if (in[i]) w[i] *= INW;
        NIN += ni, NALL += na, free(in);
    }
    for (int z = 0; z < n[0]; z++) for (int y = 0; y < n[1]; y++) for (int x = 0; x < n[2]; x++) {
        const int i = (z * n[1] + y) * n[2] + x, p[3] = {z, y, x};
        const int64_t g[3] = {a[0] + z - LO[0], a[1] + y - LO[1], a[2] + x - LO[2]};
        if (g[0] < 0 || g[1] < 0 || g[2] < 0 || g[0] >= N[0] || g[1] >= N[1] || g[2] >= N[2] || !(w[i] > 0)) continue;
        const int64_t o = (g[0] * N[1] + g[1]) * N[2] + g[2];
        const double f = t->s * c[i];
        if (J->first && w[i] > WB[o]) WB[o] = w[i], X[o] = (float)(f + t->off + SENSE * an[i]);
        PC[o] += w[i] * (float)cos(2 * M_PI * f), PS[o] += w[i] * (float)sin(2 * M_PI * f);
        for (int k = 0; k < 3; k++) {
            if (p[k] + 1 >= n[k] || g[k] + 1 >= N[k] || !(w[i + st[k]] > 0)) continue;
            const float d = (float)(t->s * (c[i + st[k]] - c[i])), ww = fminf(w[i], w[i + st[k]]);
            tell(k, o, d + (float)(SENSE * wr(an[i + st[k]] - an[i])), ww / (1 + ACROSS * ACROSS * d * d));
        }
    }
    free(c), free(r), free(fg), free(w), free(an), unload(t);
}

/* a pool of threads kept for the solve: its loops are many and short */
static struct { pthread_mutex_t m; pthread_cond_t go, end; void (*fn)(int64_t, void *); void *arg; int64_t n; _Atomic int64_t next; int run, busy, nt; } PL = {.m = PTHREAD_MUTEX_INITIALIZER, .go = PTHREAD_COND_INITIALIZER, .end = PTHREAD_COND_INITIALIZER};
static void *pool_main(void *v)
{
    (void)v;
    for (int seen = 0;;) {
        pthread_mutex_lock(&PL.m);
        while (PL.run == seen) pthread_cond_wait(&PL.go, &PL.m);
        seen = PL.run;
        pthread_mutex_unlock(&PL.m);
        for (int64_t i; (i = atomic_fetch_add(&PL.next, 1)) < PL.n;) PL.fn(i, PL.arg);
        pthread_mutex_lock(&PL.m);
        if (!--PL.busy) pthread_cond_signal(&PL.end);
        pthread_mutex_unlock(&PL.m);
    }
    return nullptr;
}
static void pf(int64_t n, int64_t work, void (*fn)(int64_t, void *), void *arg)
{
    if (work < 40000 || n < 2) { for (int64_t i = 0; i < n; i++) fn(i, arg); return; }
    if (!PL.nt) {
        const char *e = getenv("UW_THREADS");
        PL.nt = e && atoi(e) > 0 ? atoi(e) : 16;
        for (int t = 0; t < PL.nt; t++) { pthread_t h; pthread_create(&h, nullptr, pool_main, nullptr), pthread_detach(h); }
    }
    pthread_mutex_lock(&PL.m);
    PL.fn = fn, PL.arg = arg, PL.n = n, PL.next = 0, PL.busy = PL.nt, PL.run++;
    pthread_cond_broadcast(&PL.go);
    while (PL.busy) pthread_cond_wait(&PL.end, &PL.m);
    pthread_mutex_unlock(&PL.m);
}
/* ---- multigrid ---- */
typedef struct { int64_t n[3], m; float *w[3], *u, *di, *x, *b, *r; } lev;
static lev G[12]; static bool WSAME;   /* the links' weights stand since the solve before, and are neither made nor sent anew */
static int NG, PER;   /* PER: axis 1 closes on itself (uw polar) */
typedef struct { lev *l; const float *x; float *y; const float *b; float om; _Atomic int64_t dummy; double *s; } vjob;
/* y = b - A x (b null: A x) on slice z */
static void apply_z(int64_t z, void *v)
{
    vjob *J = v;
    const lev *l = J->l;
    const int64_t ny = l->n[1], nx = l->n[2], P = ny * nx;
    const float *x = J->x;
    double s = 0;
    for (int64_t y = 0; y < ny; y++) {   /* a neighbour that is not there is the cell itself: nothing flows */
        const int64_t i = (z * ny + y) * nx, up = z + 1 < l->n[0] ? P : 0, dn = z ? P : 0, ri = y + 1 < ny ? nx : PER ? -(ny - 1) * nx : 0, le = y ? -nx : PER ? (ny - 1) * nx : 0;
        const float *restrict xc = x + i, *restrict xu = xc + up, *restrict xd = xc - dn, *restrict xr = xc + ri, *restrict xl = xc + le, *restrict u = l->u + i, *restrict wu = l->w[0] + i, *restrict wd = l->w[0] + i - dn, *restrict wr = l->w[1] + i, *restrict wl = l->w[1] + i + le, *restrict wx = l->w[2] + i; float *restrict o = J->y + i;
        for (int64_t c = 0; c < nx; c++) o[c] = u[c] * xc[c] + wu[c] * (xc[c] - xu[c]) + wd[c] * (xc[c] - xd[c]) + wr[c] * (xc[c] - xr[c]) + wl[c] * (xc[c] - xl[c]);
        for (int64_t c = 0; c + 1 < nx; c++) o[c] += wx[c] * (xc[c] - xc[c + 1]);
        for (int64_t c = 1; c < nx; c++) o[c] += wx[c - 1] * (xc[c] - xc[c - 1]);
        if (J->b) { const float *restrict bb = J->b + i; for (int64_t c = 0; c < nx; c++) o[c] = bb[c] - o[c]; }
        if (J->s) for (int64_t c = 0; c < nx; c++) s += (double)o[c] * xc[c];
    }
    if (J->s) J->s[z] = s;
}
static void apply(lev *l, const float *x, const float *b, float *y, double *s) { vjob J = {.l = l, .x = x, .y = y, .b = b, .s = s}; pf(l->n[0], l->m, apply_z, &J); }
static void smooth_z(int64_t z, void *v) { vjob *J = v; const int64_t P = J->l->n[1] * J->l->n[2]; for (int64_t i = z * P; i < (z + 1) * P; i++) J->y[i] += J->om * J->l->di[i] * J->x[i]; }
static void restrict_z(int64_t z, void *v)
{
    lev *f = v, *c = f + 1;
    const int64_t P = c->n[1] * c->n[2];
    memset(c->b + z * P, 0, sizeof *c->b * (size_t)P);
    for (int64_t q = 2 * z; q < 2 * z + 2 && q < f->n[0]; q++) for (int64_t y = 0; y < f->n[1]; y++) for (int64_t x = 0; x < f->n[2]; x++) c->b[(z * c->n[1] + y / 2) * c->n[2] + x / 2] += f->r[(q * f->n[1] + y) * f->n[2] + x];
}
static void prolong_z(int64_t z, void *v)
{
    lev *f = v, *c = f + 1;
    for (int64_t y = 0; y < f->n[1]; y++) for (int64_t x = 0; x < f->n[2]; x++) { const int64_t i = (z * f->n[1] + y) * f->n[2] + x; if (f->di[i] > 0) f->x[i] += c->x[(z / 2 * c->n[1] + y / 2) * c->n[2] + x / 2]; }
}
static void cycle(int k)
{
    lev *l = G + k;
    memset(l->x, 0, sizeof *l->x * (size_t)l->m);
    const int last = k == NG - 1, ns = last ? 40 : 2;
    for (int i = 0; i < ns; i++) { if (i) apply(l, l->x, l->b, l->r, nullptr); else memcpy(l->r, l->b, sizeof *l->r * (size_t)l->m); vjob J = {.l = l, .x = l->r, .y = l->x, .om = .7f}; pf(l->n[0], l->m, smooth_z, &J); }
    if (last) return;
    apply(l, l->x, l->b, l->r, nullptr);
    pf(l[1].n[0], l->m, restrict_z, l);
    cycle(k + 1);
    pf(l->n[0], l->m, prolong_z, l);
    for (int i = 0; i < 2; i++) { apply(l, l->x, l->b, l->r, nullptr); vjob J = {.l = l, .x = l->r, .y = l->x, .om = .7f}; pf(l->n[0], l->m, smooth_z, &J); }
}
static void diag_z(int64_t z, void *v)
{
    lev *l = v;
    const int64_t ny = l->n[1], nx = l->n[2], P = ny * nx;
    for (int64_t y = 0; y < ny; y++) for (int64_t c = 0; c < nx; c++) {
        const int64_t i = (z * ny + y) * nx + c;
        const float d = l->u[i] + l->w[0][i] + l->w[1][i] + l->w[2][i] + (z ? l->w[0][i - P] : 0) + (y ? l->w[1][i - nx] : PER ? l->w[1][i + (ny - 1) * nx] : 0) + (c ? l->w[2][i - 1] : 0);
        l->di[i] = d > 1e-12f ? 1 / d : 0;
    }
}
static void coarse_z(int64_t z, void *v)   /* the next level's weights: what crosses between its cells, halved for their double width; the unary terms summed */
{
    lev *f = v, *c = f + 1;
    const int64_t P = c->n[1] * c->n[2];
    if (!WSAME) for (int k = 0; k < 3; k++) memset(c->w[k] + z * P, 0, sizeof(float) * (size_t)P);
    memset(c->u + z * P, 0, sizeof(float) * (size_t)P);
    for (int64_t q = 2 * z; q < 2 * z + 2 && q < f->n[0]; q++) for (int64_t y = 0; y < f->n[1]; y++) for (int64_t x = 0; x < f->n[2]; x++) {
        const int64_t i = (q * f->n[1] + y) * f->n[2] + x, o = (z * c->n[1] + y / 2) * c->n[2] + x / 2;
        c->u[o] += f->u[i]; if (WSAME) continue;
        if (q & 1) c->w[0][o] += .5f * f->w[0][i];
        if (y & 1) c->w[1][o] += .5f * f->w[1][i];
        if (x & 1) c->w[2][o] += .5f * f->w[2][i];
    }
}
/* ---- reweighting ---- */
static float *RH;
static int HRD;
static double *EC, *EN;
static float rho(float r) { return HRD ? .2f / (r * r + .04f) : 1 / sqrtf(r * r + EPS * EPS); }

static void weigh_z(int64_t z, void *v)
{
    (void)v;
    const int64_t st[3] = {N[1] * N[2], N[2], 1};
    double c = 0, n = 0;
    for (int64_t y = 0; y < N[1]; y++) for (int64_t x = 0; x < N[2]; x++) {
        const int64_t i = (z * N[1] + y) * N[2] + x, p[3] = {z, y, x};
        for (int k = 0; k < 3; k++) {
            float A = 0, B = 0;
            if (p[k] + 1 < N[k] && W1[k][i]) {
                const float e = X[i + st[k]] - X[i], d1 = (float)D1[k][i] / DQ, d2 = (float)D2[k][i] / DQ, r1 = e - d1, r2 = e - d2, w1 = (float)W1[k][i] / WQ, w2 = (float)W2[k][i] / WQ, a1 = w1 * rho(r1), a2 = w2 * rho(r2);
                A = a1 + a2, B = a1 * d1 + a2 * d2;
                const float best = fabsf(r2) < fabsf(r1) && w2 > 0 ? r2 : r1;
                n += w1 + w2, c += (w1 + w2) * (fabsf(best) > .25f);
            }
            G[0].w[k][i] = A, G[0].x[i] = 0;
            /* the right side B (x[b] - x[a] = B / A) is kept in the solve's own arrays */
            (k == 0 ? G[0].b : k == 1 ? G[0].r : G[0].di)[i] = B;
        }
        G[0].u[i] = 0;
    }
    EC[z] = c, EN[z] = n;
}
static void rhs_z(int64_t z, void *v)
{
    (void)v;
    const int64_t st[3] = {N[1] * N[2], N[2], 1};
    for (int64_t y = 0; y < N[1]; y++) for (int64_t x = 0; x < N[2]; x++) {
        const int64_t i = (z * N[1] + y) * N[2] + x;
        float s = -(G[0].b[i] + G[0].r[i] + G[0].di[i]);
        if (z) s += G[0].b[i - st[0]];
        if (y) s += G[0].r[i - st[1]];
        if (x) s += G[0].di[i - 1];
        const float w = sqrtf(PC[i] * PC[i] + PS[i] * PS[i]);
        if (w > 0) {
            const double z_ = (double)(z + LO[0]) * 2 * C + C, y_ = (double)(y + LO[1]) * 2 * C + C, x_ = (double)(x + LO[2]) * 2 * C + C;
            const float t = (float)(atan2(PS[i], PC[i]) / (2 * M_PI) + SENSE * ang(z_, y_, x_)), q = X[i] - t, u = q - rintf(q), a = LOCK * w * (HRD ? 1 : .3f) + 1e-6f;
            G[0].u[i] = a, s += a * (X[i] - u);
        }
        RH[i] = s;
    }
}
static double *SZ;
static double sum(int64_t n) { double s = 0; for (int64_t i = 0; i < n; i++) s += SZ[i]; return s; }
typedef struct { float *a; const float *b; float k; const float *c; float *d; float k2; int op; } ljob;
static void lin_z(int64_t z, void *v)
{
    ljob *J = v;
    const int64_t P = N[1] * N[2];
    double s = 0;
    if (J->op == 0) for (int64_t i = z * P; i < (z + 1) * P; i++) s += (double)J->a[i] * J->b[i];
    if (J->op == 1) for (int64_t i = z * P; i < (z + 1) * P; i++) J->a[i] += J->k * J->b[i], J->d[i] += J->k2 * J->c[i];
    if (J->op == 2) for (int64_t i = z * P; i < (z + 1) * P; i++) J->a[i] = J->b[i] + J->k * J->a[i];
    SZ[z] = s;
}
static double dotp(float *a, const float *b) { ljob J = {.a = a, .b = b}; pf(N[0], NC, lin_z, &J); return sum(N[0]); }

/* ---- the field read out on the polar grid ---- */
#define PZ GNZ
#define PT GNT
#define PR GNR
typedef struct { fset *F; float *out; int solved, ns; } ojob;   /* (ns sets from F on: with --split all of them, each by its trust; without only the first) */
enum { MS = 9 };
static int rows_at(const fset *F, double hz, int gz[8])
{
    int nz = 0;
    for (int g = 0; g < F->no[0] && nz < 8; g++) {
        int64_t oz = -1;
        for (int i = 0; i < F->no[1] * F->no[2] && oz < 0; i++) { const int k = F->at[(int64_t)g * F->no[1] * F->no[2] + i]; if (k) oz = F->T[k - 1].o[0] / 2; }
        if (oz >= 0 && hz >= (double)oz && hz <= (double)(oz + F->H - 1)) gz[nz++] = g;
    }
    return nz;
}
/* S at p (half-resolution cells), th its angle in turns; nan: no tile */
static float field_at(ojob *J, int (*gzs)[8], const int *nzs, const double p[3], double th)
{
    const double hy = p[1], hx = p[2];
    double S = 0, W = 0, vc = 0, vs = 0;
    for (int si = 0; si < J->ns; si++) {
    fset *F = J->F + si;
    const int H = F->H, *gz = gzs[si], nz = nzs[si];
    const double rim = VHI > 0 ? RIM * 2. * H / VSIDE : RIM;
    const int64_t *uwf_oy = F->oy, *uwf_ox = F->ox;
    for (int q = 0; q < nz; q++) for (int gy = 0; gy < F->no[1]; gy++) {
        if (uwf_oy[gy] < 0 || hy < (double)uwf_oy[gy]) { if (uwf_oy[gy] >= 0) break; continue; }
        if (hy > (double)(uwf_oy[gy] + H - 1)) continue;
        for (int gx = 0; gx < F->no[2]; gx++) {
            if (uwf_ox[gx] < 0) continue;
            if (hx < (double)uwf_ox[gx]) break;
            if (hx > (double)(uwf_ox[gx] + H - 1)) continue;
            const int k = F->at[((int64_t)gz[q] * F->no[1] + gy) * F->no[2] + gx];
            if (!k) continue;
            ftile *t = F->T + k - 1;
            if (!t->phi) continue;
            int i[3];
            double f[3], e = 1e9;
            for (int a = 0; a < 3; a++) { const double u = p[a] - (double)(t->o[a] / 2); i[a] = (int)u, i[a] = i[a] > H - 2 ? H - 2 : i[a], f[a] = u - i[a], e = fmin(e, fmin(u + .5, H - .5 - u)); }
            const int64_t v0 = ((int64_t)i[0] * H + i[1]) * H + i[2];
            if (!t->fg[v0]) continue;
            double a = 0;
            for (int c = 0; c < 8; c++) a += (c & 4 ? f[0] : 1 - f[0]) * (c & 2 ? f[1] : 1 - f[1]) * (c & 1 ? f[2] : 1 - f[2]) * (double)t->phi[v0 + (c >> 2) * H * H + (c >> 1 & 1) * H + (c & 1)];
            double val = t->s * a + SENSE * th, w = taper(e, rim);
            if (!J->solved) {
                const double a0 = ang((double)t->o[0] + H, (double)t->o[1] + H, (double)t->o[2] + H);
                val = t->s * a + t->off + SENSE * (a0 + wr(th - a0));
                if (w > W) S = val * w, W = w;
                continue;
            }
            /* the solved level less the tile's own, between the grid's cells */
            int64_t ca[3];
            int n[3], b[3];
            double g[3], K = 0, kw = 0;
            cells(t, H, ca, n);
            for (int c = 0; c < 3; c++) { double u = (p[c] + .5) / C - .5 - (double)ca[c]; u = fmin(fmax(u, 0), n[c] - 1.001), b[c] = (int)u, g[c] = u - b[c]; }
            for (int c = 0; c < 8; c++) {
                const int q3[3] = {b[0] + (c >> 2), b[1] + (c >> 1 & 1), b[2] + (c & 1)};
                const int64_t l[3] = {ca[0] + q3[0] - LO[0], ca[1] + q3[1] - LO[1], ca[2] + q3[2] - LO[2]};
                if (l[0] < 0 || l[1] < 0 || l[2] < 0 || l[0] >= N[0] || l[1] >= N[1] || l[2] >= N[2]) continue;
                const int64_t x = (l[0] * N[1] + l[1]) * N[2] + l[2];
                if (!(WB[x] > 0)) continue;
                const double ww = (c & 4 ? g[0] : 1 - g[0]) * (c & 2 ? g[1] : 1 - g[1]) * (c & 1 ? g[2] : 1 - g[2]) + 1e-6;
                const double an = ang((double)(ca[0] + q3[0]) * 2 * C + C, (double)(ca[1] + q3[1]) * 2 * C + C, (double)(ca[2] + q3[2]) * 2 * C + C);
                K += ww * ((double)X[x] - t->s * (double)t->cm[(q3[0] * n[1] + q3[1]) * n[2] + q3[2]] - SENSE * (th + wr(an - th))), kw += ww;
            }
            if (t->vm) { const int q3[3] = {b[0] + (g[0] > .5), b[1] + (g[1] > .5), b[2] + (g[2] > .5)}; w *= t->vm[(q3[0] * n[1] + q3[1]) * n[2] + q3[2]]; }
            if (kw > 0) S += w * (val + K / kw), W += w, vc += w * cos(2 * M_PI * t->s * a), vs += w * sin(2 * M_PI * t->s * a);
        }
    }
    }
    if (SNAP && J->solved && W > 0) { const double q = S / W - SENSE * th, u = atan2(vs, vc) / (2 * M_PI); return (float)(u + rint(q - u) + SENSE * th); }
    return W > 0 ? (float)(S / W) : NAN;
}
static void out_row(int64_t iz, void *v)
{
    ojob *J = v;
    const double z = GZ0 + 8. * (double)iz;
    double cy, cx;
    axis(z, &cy, &cx);
    int gz[MS][8], nz[MS];
    for (int s = 0; s < J->ns; s++) nz[s] = rows_at(J->F + s, z / 2 - .25, gz[s]);
    for (int j = 0; j < PT; j++) for (int r = 0; r < PR; r++) {
        const double th = (double)j / PT;
        J->out[(iz * PT + j) * PR + r] = field_at(J, gz, nz, (double[]){z / 2 - .25, (cy + 3. * r * sin(2 * M_PI * th)) / 2 - .25, (cx + 3. * r * cos(2 * M_PI * th)) / 2 - .25}, th);
    }
}
/* --fine: a box's phase, S less the angle, at half resolution; the angle's own step lies half a turn round from the ray to +x */
static int64_t FN[3];
static void fine_row(int64_t z, void *v)
{
    ojob *J = v;
    int gz[MS][8], nz[MS];
    for (int s = 0; s < J->ns; s++) nz[s] = rows_at(J->F + s, (double)z, gz[s]);
    for (int64_t y = 0; y < FN[1]; y++) for (int64_t x = 0; x < FN[2]; x++) {
        const double th = ang(2. * (double)z + .5, 2. * (double)y + .5, 2. * (double)x + .5);
        J->out[(z * FN[1] + y) * FN[2] + x] = (float)(field_at(J, gz, nz, (double[]){(double)z, (double)y, (double)x}, th) - SENSE * wr(th));
    }
}
static void load_q(int64_t q, void *v)
{
    ajob *J = v;
    ftile *t = J->F->T + J->L[q];
    if (!t->s) return;
    load(t, J->F->H);
    int64_t a[3];
    int n[3];
    cells(t, J->F->H, a, n), t->cm = xa(4 * (size_t)(n[0] * n[1] * n[2])), means(t, J->F->H, a, n, t->cm, nullptr, nullptr);
    if (VHI > 0) t->vm = xa(4 * (size_t)(n[0] * n[1] * n[2])), view(t->cm, n, J->F->H, t->vm);
    free(t->b), t->b = nullptr;
}
int cmd_field(int argc, char **argv);
int cmd_field(int argc, char **argv)
{
    if (argc < 5) return fprintf(stderr, "usage: uw field TILEDIR SYNC.tsv OUT.npy --umb FILE [options]: the head of uwfield.c\n"), 2;
    if (!uw_grid()) return 2;
    const char *umb = nullptr, *gridf = nullptr, *fine = nullptr, *more[8][2];
    int nm = 0;
    long long z0 = 0, z1 = 1ll << 40;
    static char mb[8][1024];
    for (int i = 5; i + 1 < argc; i += 2) {
        const char *a = argv[i], *v = argv[i + 1];
        if (!strcmp(a, "--umb")) umb = v;
        else if (!strcmp(a, "--sense")) SENSE = atof(v);
        else if (!strcmp(a, "--iters")) IT = atoi(v);
        else if (!strcmp(a, "--cg")) NCG = atoi(v);
        else if (!strcmp(a, "--hard")) HARD = atoi(v);
        else if (!strcmp(a, "--split")) sscanf(v, "%f,%f,%f,%f", &VNEAR, &VHI, &VW, &VSIDE);
        else if (!strcmp(a, "--own")) OWN = atoi(v);
        else if (!strcmp(a, "--rim")) RIM = atoi(v);
        else if (!strcmp(a, "--snap")) SNAP = atoi(v);
        else if (!strcmp(a, "--inward")) INW = (float)atof(v);
        else if (!strcmp(a, "--lock")) LOCK = (float)atof(v);
        else if (!strcmp(a, "--air")) AIR = (float)atof(v);
        else if (!strcmp(a, "--across")) ACROSS = (float)atof(v);
        else if (!strcmp(a, "--eps")) EPS = (float)atof(v);
        else if (!strcmp(a, "--grid")) gridf = v;
        else if (!strcmp(a, "--fine")) fine = v;
        else if (!strcmp(a, "--tz") && sscanf(v, "%lld,%lld", &z0, &z1) == 2) ;
        else if (!strcmp(a, "--more") && nm < 8 && strchr(v, ',')) { snprintf(mb[nm], sizeof mb[nm], "%s", v); char *c = strchr(mb[nm], ','); *c = 0, more[nm][0] = mb[nm], more[nm++][1] = c + 1; }
        else return fprintf(stderr, "uw field: option %s\n", a), 2;
    }
    FILE *f = umb ? fopen(umb, "r") : nullptr;
    if (!f) return fprintf(stderr, "uw field: --umb FILE\n"), 2;
    UM = xa(sizeof *UM * 100000);
    while (NU < 100000 && fscanf(f, "%lf %lf %lf", UM[NU], UM[NU] + 1, UM[NU] + 2) == 3) NU++;
    fclose(f);
    double t0 = now(), t1;
    fset Q[9];
    Q[0] = read_set(argv[2], argv[3], z0, z1);
    for (int i = 0; i < nm; i++) Q[i + 1] = read_set(more[i][0], more[i][1], z0, z1);
    if (!Q[0].n) return fprintf(stderr, "uw field: no tiles\n"), 1;
    int64_t hi[3] = {0, 0, 0};
    LO[0] = LO[1] = LO[2] = 1ll << 40;
    for (int s = 0; s <= nm; s++) for (int i = 0; i < Q[s].n; i++) for (int a = 0; a < 3; a++) {
        const int64_t l = Q[s].T[i].o[a] / 2 / C, h = (Q[s].T[i].o[a] / 2 + Q[s].H) / C + 1;
        if (l < LO[a]) LO[a] = l;
        if (h > hi[a]) hi[a] = h;
    }
    /* phases grow outwards: the sync's common sign turned if they do not */
    for (int s = 0; s <= nm; s++) {
        double g = 0;
        for (int i = 0; i < Q[s].n; i += 1 + Q[s].n / 200) {
            ftile *t = Q[s].T + i;
            const int H = Q[s].H;
            if (!t->s) continue;
            load(t, H);
            double cy, cx;
            axis((double)t->o[0] + H, &cy, &cx);
            const double dy = (double)t->o[1] + H - cy, dx = (double)t->o[2] + H - cx, r = hypot(dy, dx);
            if (r > 250) for (int64_t v = 0; v < (int64_t)H * H * H; v += 97) {
                const int64_t y = v / H % H, x = v % H;
                if (y && x && y < H - 1 && x < H - 1 && t->fg[v]) g += t->s * (dy * (double)(t->phi[v + H] - t->phi[v - H]) + dx * (double)(t->phi[v + 1] - t->phi[v - 1])) / r;
            }
            unload(t);
        }
        printf("uw field: set %d: phases grow %s\n", s, g > 0 ? "outwards" : "inwards: all signs turned");
        if (g < 0) for (int i = 0; i < Q[s].n; i++) Q[s].T[i].s = -Q[s].T[i].s, Q[s].T[i].off = -Q[s].T[i].off;
    }
    if (OWN) for (int k = 1; k <= nm; k++) {
        ojob J = {.F = Q + k};
        extern void uwf_own(int64_t, void *);
        uw_par_for(Q[k].n, uwf_own, &J);
        int fl = 0, un = 0, all = 0;
        for (int i = 0; i < Q[k].n; i++) { ftile *t = Q[k].T + i; if (!t->s) continue; all++; if (t->used == 2) t->s = -t->s, t->off = -t->off, fl++; un += t->used == 0; t->used = 0; }
        printf("uw field: set %d: %d of %d tiles turned over by their own phase, %d unclear\n", k, fl, all, un);
    }
    double tg = 0, ts = 0;
    if (IT > 0) {
        for (int a = 0; a < 3; a++) N[a] = hi[a] - LO[a];
        NC = N[0] * N[1] * N[2];
        for (int k = 0; k < 3; k++) D1[k] = xa(2 * (size_t)NC), D2[k] = xa(2 * (size_t)NC), W1[k] = xa((size_t)NC), W2[k] = xa((size_t)NC);
        PC = xa(4 * (size_t)NC), PS = xa(4 * (size_t)NC), X = xa(4 * (size_t)NC), WB = xa(4 * (size_t)NC);
        t1 = now();
        for (int s = 0; s <= nm; s++) for (int c = 0; c < 8; c++) {   /* tiles two apart do not touch: eight rounds, no locks */
            int *L = xa(sizeof *L * (size_t)(Q[s].n + 1)), n = 0;
            for (int i = 0; i < Q[s].n; i++) { const int *g = Q[s].T[i].g; if (((g[0] & 1) << 2 | (g[1] & 1) << 1 | (g[2] & 1)) == c) L[n++] = i; }
            ajob J = {Q + s, L, s == 0};
            uw_par_for(n, gather, &J), free(L);
        }
        tg = now() - t1;
        int64_t act = 0, two = 0, e1 = 0;
        for (int64_t i = 0; i < NC; i++) { act += WB[i] > 0; for (int k = 0; k < 3; k++) e1 += W1[k][i] > 0, two += W2[k][i] > 0; }
        if (INW < 1) printf("uw field: %.2f %% of the tiles' cells run inwards\n", 100. * (double)NIN / (double)(NALL + 1));
        printf("uw field: grid %lld x %lld x %lld, %.1f M cells in use; %.1f M edges, %.2f %% with two answers; gathered in %.1f s\n", (long long)N[0], (long long)N[1], (long long)N[2], (double)act / 1e6, (double)e1 / 1e6, 100. * (double)two / (double)(e1 + 1), tg);
        int64_t n[3] = {N[0], N[1], N[2]};
        for (NG = 0; NG < 12; NG++) {
            lev *l = G + NG;
            l->m = n[0] * n[1] * n[2];
            for (int a = 0; a < 3; a++) l->n[a] = n[a], l->w[a] = xa(4 * (size_t)l->m);
            l->u = xa(4 * (size_t)l->m), l->di = xa(4 * (size_t)l->m), l->x = xa(4 * (size_t)l->m), l->b = xa(4 * (size_t)l->m), l->r = xa(4 * (size_t)l->m);
            if (n[0] <= 4 && n[1] <= 4 && n[2] <= 4) { NG++; break; }
            for (int a = 0; a < 3; a++) n[a] = (n[a] + 1) / 2;
        }
        RH = xa(4 * (size_t)NC);
        float *R = xa(4 * (size_t)NC), *P = xa(4 * (size_t)NC), *AP = xa(4 * (size_t)NC);
        SZ = xa(8 * (size_t)N[0]), EC = xa(8 * (size_t)N[0]), EN = xa(8 * (size_t)N[0]);
        t1 = now();
        for (int it = 0; it < IT; it++) {
            HRD = it >= IT - HARD;
            const double ti = now();
            pf(N[0], NC, weigh_z, nullptr);
            double c = 0, e = 0;
            for (int64_t z = 0; z < N[0]; z++) c += EC[z], e += EN[z];
            pf(N[0], NC, rhs_z, nullptr);
            for (int k = 0; k < NG; k++) { pf(G[k].n[0], G[k].m, diag_z, G + k); if (k + 1 < NG) pf(G[k + 1].n[0], G[k].m, coarse_z, G + k); }
            apply(G, X, RH, R, nullptr);
            /* preconditioned conjugate gradients from X */
            double rz = 0, r0 = 0, rn = 0;
            int j = 0;
            for (; j < NCG; j++) {
                memcpy(G[0].b, R, 4 * (size_t)NC);
                cycle(0);
                const double q = dotp(G[0].x, R);
                if (!j) r0 = q;
                rn = q;
                if (!(q > 0) || q < 1e-6 * r0) break;
                ljob Lp = {.a = P, .b = G[0].x, .k = j ? (float)(q / rz) : 0, .op = 2};
                pf(N[0], NC, lin_z, &Lp), rz = q;
                apply(G, P, nullptr, AP, SZ);
                const double pap = sum(N[0]);
                if (!(pap > 0)) break;
                ljob Lx = {.a = X, .b = P, .k = (float)(q / pap), .c = AP, .d = R, .k2 = -(float)(q / pap), .op = 1};
                pf(N[0], NC, lin_z, &Lx);
            }
            printf("uw field: round %d%s: before it %.3f %% of the edges' weight off by over a quarter turn; %d steps, energy %.1e, %.1f s\n", it, HRD ? " (hard)" : "", 100 * c / (e + 1e-9), j, rn / (r0 + 1e-300), now() - ti), fflush(stdout);
        }
        ts = now() - t1;
        for (int k = 0; k < NG; k++) { for (int a = 0; a < 3; a++) free(G[k].w[a]); free(G[k].u), free(G[k].di), free(G[k].x), free(G[k].b), free(G[k].r); }
        free(R), free(P), free(AP), free(RH);
        if (gridf) f = uw_new(gridf, "wb"), fwrite(X, 4, (size_t)NC, f), uw_end(f, gridf), printf("uw field: %s: %lld x %lld x %lld from cell %lld %lld %lld, 8 voxels each\n", gridf, (long long)N[0], (long long)N[1], (long long)N[2], (long long)LO[0], (long long)LO[1], (long long)LO[2]);
    }
    /* read out, row of tiles by row of tiles */
    t1 = now();
    fset *F = Q;
    const int ns = VHI > 0 ? nm + 1 : 1;
    for (int k = 0; k < ns; k++) {   /* rows of tiles are regular: where each starts (half resolution), -1: no tile seen in it */
        fset *q = Q + k;
        q->oy = xa(8 * (size_t)q->no[1]), q->ox = xa(8 * (size_t)q->no[2]);
        for (int i = 0; i < q->no[1]; i++) q->oy[i] = -1;
        for (int i = 0; i < q->no[2]; i++) q->ox[i] = -1;
        for (int i = 0; i < q->n; i++) q->oy[q->T[i].g[1]] = q->T[i].o[1] / 2, q->ox[q->T[i].g[2]] = q->T[i].o[2] / 2;
    }
    if (fine) {   /* the whole box, all tiles in memory */
        int *L = xa(sizeof *L * (size_t)(F->n + 1));
        for (int i = 0; i < F->n; i++) { L[i] = i; for (int a = 0; a < 3; a++) if (F->T[i].o[a] / 2 + F->H > FN[a]) FN[a] = F->T[i].o[a] / 2 + F->H; }
        ajob J = {F, L, 0};
        uw_par_for(F->n, load_q, &J), free(L);
        ojob Oj = {F, xa(4 * (size_t)(FN[0] * FN[1] * FN[2])), IT > 0, 1};
        uw_par_for(FN[0], fine_row, &Oj);
        if (!(f = fopen(fine, "wb")) || fwrite(Oj.out, 4, (size_t)(FN[0] * FN[1] * FN[2]), f) != (size_t)(FN[0] * FN[1] * FN[2]) || fclose(f)) return fprintf(stderr, "uw field: cannot write %s\n", fine), 1;
        printf("uw field: %s: phase %lld x %lld x %lld, half resolution; gathered %.1f s, solved %.1f s, read out %.1f s\n", fine, (long long)FN[0], (long long)FN[1], (long long)FN[2], tg, ts, now() - t1);
        return 0;
    }
    if (!(f = fopen(argv[4], "wb"))) return fprintf(stderr, "uw field: cannot write %s\n", argv[4]), 1;
    char hd[128] = "\x93NUMPY\x01\x00v\x00";
    const int hl = snprintf(hd + 10, 118, "{'descr': '<f4', 'fortran_order': False, 'shape': (%d, %d, %d), }", PZ, PT, PR);
    memset(hd + 10 + hl, ' ', (size_t)(118 - hl)), hd[127] = '\n';
    fwrite(hd, 1, 128, f);
    enum { BZ = 12 };
    float *B = xa(4ull * BZ * (size_t)PT * (size_t)PR);
    for (int b = 0; b < PZ; b += BZ) {
        const int e = b + BZ < PZ ? b + BZ : PZ;
        const double za = GZ0 + 8. * b, zb = GZ0 + 8. * (e - 1);
        for (int k = 0; k < ns; k++) {
            fset *q = Q + k;
            int *L = xa(sizeof *L * (size_t)(q->n + 1)), n = 0;
            for (int i = 0; i < q->n; i++) {
                ftile *t = q->T + i;
                const int in = (double)(t->o[0] + q->S) > za - 2 && (double)t->o[0] < zb + 2;
                if (in && !t->phi) L[n++] = i;
                if (!in && t->phi) unload(t);
            }
            ajob J = {q, L, 0};
            uw_par_for(n, load_q, &J), free(L);
        }
        for (int i = 0; i < BZ * PT * PR; i++) B[i] = NAN;
        ojob Oj = {F, B - (int64_t)b * PT * PR, IT > 0, ns};
        extern void uwf_rows(int, int, ojob *);
        uwf_rows(b, e, &Oj);
        fwrite(B, 4ull * (size_t)PT * (size_t)PR, (size_t)(e - b), f);
    }
    uw_end(f, argv[4]);
    printf("uw field: %s: gathered %.1f s, solved %.1f s, read out %.1f s, %.1f s in all\n", argv[4], tg, ts, now() - t1, now() - t0);
    return 0;
}
/* a tile's own direction: used 1 its sign is outwards, 2 inwards, 0 not clear (the radial steepness summed is under .3 of the summed steepness along the ray) */
void uwf_own(int64_t i, void *v);
void uwf_own(int64_t i, void *v)
{
    fset *F = ((ojob *)v)->F;
    ftile *t = F->T + i;
    const int H = F->H;
    if (!t->s) return;
    load(t, H);
    double cy, cx, g = 0, n = 0;
    axis((double)t->o[0] + H, &cy, &cx);
    for (int z = 2; z < H; z += 5) for (int y = 4; y < H - 4; y += 3) for (int x = 4; x < H - 4; x += 3) {
        const int64_t q = ((int64_t)z * H + y) * H + x;
        if (!t->fg[q]) continue;
        const double ry = (double)t->o[1] + 2. * y - cy, rx = (double)t->o[2] + 2. * x - cx, h = fmax(hypot(ry, rx), 1), d = (ry * (double)(t->phi[q + 4 * H] - t->phi[q - 4 * H]) + rx * (double)(t->phi[q + 4] - t->phi[q - 4])) / h;
        g += d, n += fabs(d);
    }
    g *= t->s, unload(t), t->used = fabs(g) < .3 * n ? 0 : g > 0 ? 1 : 2;
}
typedef struct { int b; ojob *J; } rjob;
static void row1(int64_t i, void *v) { rjob *r = v; out_row(r->b + i, r->J); }
void uwf_rows(int b, int e, ojob *J);
void uwf_rows(int b, int e, ojob *J) { rjob r = {b, J}; uw_par_for(e - b, row1, &r); }

/* uw polar PHASE.i16 NZ NY NX OUT.npy ZA ZB --umb FILE [--sense -1] [--norm FILE.f32] [--wn 12] [--kt .05] [--wts .05] [--wp .05] [--rounds 4] [--cg 400] [--tol 1e-3]
   tools/unroll/phisolve.py's equations without its fibre rows, matrix-free, on the grid z ZA .. ZB by 8, 1024 angles, 601 radii of 3 voxels: S's steps are the sync phase's wrapped steps
   (across the sheets weight 1; along them KT max(1 - c, WTS)), S stays the same (+ SENSE / 1024) along the CT's sheet directions (--norm: ctnormals.py's dt, dz, c, [n][1024][601] each,
   weight WN c), and a weak even spiral (WP). Squared weights, L1 by reweighting (eps .05 turn, the prior .1), as there. S is set to the sync's by the median. */
enum { QT = 1024, QR = 601 };
static float *Pt[3], *Pw[3], *Pb[3], *Nw[2], *Nd[2], *Nc, *PX;
static float WN = 12, KT = .05f, WTS = .05f, WPR = .05f, GR;
static int64_t QZ;
static void nrow_(int64_t z, int k, int64_t t, int64_t c, int64_t *i, int64_t *j, float *f)   /* a direction's row: node i, and between j and j + 1 */
{
    *i = (z * QT + t) * QR + c;
    const float q = (float)c + Nd[k][*i] / 3, u = floorf(q);
    *f = q - u, *j = ((k ? z + 1 : z) * QT + (k ? t : (t + 1) % QT)) * QR + (int64_t)u;
}
typedef struct { const float *x; float *y; int k, par, rhs; double *s; } pjob;
static void pgrid_z(int64_t z, void *v)   /* y = the grid edges' share of A x, or of the right side */
{
    pjob *J = v;
    const float *x = J->x;
    const int64_t P = QT * QR;
    for (int64_t t = 0; t < QT; t++) for (int64_t c = 0; c < QR; c++) {
        const int64_t i = (z * QT + t) * QR + c, up = z * P + ((t + 1) % QT) * QR + c, dn = z * P + ((t + QT - 1) % QT) * QR + c;
        float a = 0;
        if (J->rhs) {
            a -= Pb[1][i], a += Pb[1][dn];
            if (z + 1 < QZ) a -= Pb[0][i];
            if (z) a += Pb[0][i - P];
            if (c + 1 < QR) a -= Pb[2][i];
            if (c) a += Pb[2][i - 1];
        } else {
            a += Pw[1][i] * (x[i] - x[up]) + Pw[1][dn] * (x[i] - x[dn]);
            if (z + 1 < QZ) a += Pw[0][i] * (x[i] - x[i + P]);
            if (z) a += Pw[0][i - P] * (x[i] - x[i - P]);
            if (c + 1 < QR) a += Pw[2][i] * (x[i] - x[i + 1]);
            if (c) a += Pw[2][i - 1] * (x[i] - x[i - 1]);
        }
        J->y[i] = a;
    }
}
static void pnorm_z(int64_t z, void *v)
{
    pjob *J = v;
    if (J->k && ((z & 1) != J->par || z + 1 >= QZ)) return;
    for (int64_t t = 0; t < QT; t++) for (int64_t c = 3; c < QR; c++) {
        const float w = Nw[J->k][(z * QT + t) * QR + c];
        if (!(w > 0)) continue;
        int64_t i, j;
        float f;
        nrow_(z, J->k, t, c, &i, &j, &f);
        const float e = w * (J->rhs ? (J->k ? 0 : (float)SENSE / QT) : (1 - f) * J->x[j] + f * J->x[j + 1] - J->x[i]);
        J->y[j] += e * (1 - f), J->y[j + 1] += e * f, J->y[i] -= e;
    }
}
static void papply(const float *x, float *y, int rhs)
{
    pjob J = {.x = x, .y = y, .rhs = rhs};
    pf(QZ, NC, pgrid_z, &J);
    if (!Nc) return;
    pf(QZ, NC, pnorm_z, &J), J.k = 1, pf(QZ, NC, pnorm_z, &J), J.par = 1, pf(QZ, NC, pnorm_z, &J);
}
static int PFIRST;
static float irl(float r, float eps) { return PFIRST ? 1 : eps / fmaxf(fabsf(r), eps); }
static void pweigh_z(int64_t z, void *v)
{
    (void)v;
    const int64_t P = QT * QR;
    double off = 0, n = 0;
    for (int64_t t = 0; t < QT; t++) for (int64_t c = 0; c < QR; c++) {
        const int64_t i = (z * QT + t) * QR + c, to[3] = {i + P, z * P + ((t + 1) % QT) * QR + c, i + 1};
        const float cn = Nc ? Nc[i] : 0;
        float pre[2] = {0, 0};
        for (int k = 0; k < 2; k++) if (Nc) {
            const float q = floorf((float)c + Nd[k][i] / 3);
            Nw[k][i] = 0;
            if (cn > .1f && c > 2 && q >= 0 && q < QR - 1 && (!k || z + 1 < QZ)) {
                int64_t a, b;
                float f;
                nrow_(z, k, t, c, &a, &b, &f);
                Nw[k][i] = WN * cn * WN * cn * irl((1 - f) * X[b] + f * X[b + 1] - X[i] - (k ? 0 : (float)SENSE / QT), .05f);
                const float h = Nd[k][i] / 3;
                pre[k] = Nw[k][i] / (1 + h * h);
            }
        }
        for (int a = 0; a < 3; a++) {
            const int in = a == 0 ? z + 1 < QZ : a == 2 ? c + 1 < QR : 1;
            float w = 0, b = 0;
            if (in) {
                const float d = X[to[a]] - X[i], tp = a == 0 ? 0 : a == 1 ? (float)SENSE / QT : GR, wp = WPR * WPR * irl(d - tp, .1f);
                w = wp, b = wp * tp;
                if (Pt[a][i] == Pt[a][i]) {
                    const float k = a == 2 || !Nc ? 1 : KT * fmaxf(1 - cn, WTS), e = d - Pt[a][i], ws = k * k * irl(e, .05f);
                    w += ws, b += ws * Pt[a][i], n++, off += fabsf(e) > .25f;
                }
            }
            Pw[a][i] = w, Pb[a][i] = b, G[0].w[a][i] = w + (a == 0 ? pre[1] : a == 1 ? pre[0] : 0);
        }
        G[0].u[i] = 1e-7f;
    }
    EC[z] = off, EN[z] = n;
}
static const int16_t *PH_;
static void psample_z(int64_t z, void *v)
{
    const int64_t *q = v;   /* ny nx za */
    const double zz = (double)q[2] + 8. * (double)z;
    double cy, cx;
    axis(zz, &cy, &cx);
    for (int64_t t = 0; t < QT; t++) for (int64_t c = 0; c < QR; c++) {
        const double a = 2 * M_PI * (double)t / QT;
        const int64_t y = llrint((cy + 3. * (double)c * sin(a)) / 2), x = llrint((cx + 3. * (double)c * cos(a)) / 2);
        const int16_t p = y >= 0 && x >= 0 && y < q[0] && x < q[1] ? PH_[(z * q[0] + y) * q[1] + x] : INT16_MIN;
        PX[(z * QT + t) * QR + c] = p == INT16_MIN ? NAN : (float)p / 128;
    }
}
static int fcmp(const void *a, const void *b) { const float x = *(const float *)a, y = *(const float *)b; return (x > y) - (x < y); }
int cmd_polar(int argc, char **argv);
int cmd_polar(int argc, char **argv)
{
    if (argc < 9) return fprintf(stderr, "usage: uw polar PHASE.i16 NZ NY NX OUT.npy ZA ZB --umb FILE [options]: in uwfield.c\n"), 2;
    const int64_t nz = atoll(argv[3]), ny = atoll(argv[4]), nx = atoll(argv[5]), za = atoll(argv[7]), zb = atoll(argv[8]);
    const char *umb = nullptr, *norm = nullptr;
    int rounds = 4, ncg = 400;
    double tol = 1e-3;
    for (int i = 9; i + 1 < argc; i += 2) {
        const char *a = argv[i], *v = argv[i + 1];
        if (!strcmp(a, "--umb")) umb = v;
        else if (!strcmp(a, "--norm")) norm = v;
        else if (!strcmp(a, "--sense")) SENSE = atof(v);
        else if (!strcmp(a, "--wn")) WN = (float)atof(v);
        else if (!strcmp(a, "--kt")) KT = (float)atof(v);
        else if (!strcmp(a, "--wts")) WTS = (float)atof(v);
        else if (!strcmp(a, "--wp")) WPR = (float)atof(v);
        else if (!strcmp(a, "--rounds")) rounds = atoi(v);
        else if (!strcmp(a, "--cg")) ncg = atoi(v);
        else if (!strcmp(a, "--tol")) tol = atof(v);
        else return fprintf(stderr, "uw polar: option %s\n", a), 2;
    }
    FILE *f = umb ? fopen(umb, "r") : nullptr;
    if (!f) return fprintf(stderr, "uw polar: --umb FILE\n"), 2;
    UM = xa(sizeof *UM * 100000);
    while (NU < 100000 && fscanf(f, "%lf %lf %lf", UM[NU], UM[NU] + 1, UM[NU] + 2) == 3) NU++;
    fclose(f);
    const double t0 = now();
    QZ = (zb - za) / 8 + 1, N[0] = QZ, N[1] = QT, N[2] = QR, NC = QZ * QT * QR, PER = 1;
    int16_t *ph = xa(2 * (size_t)(QZ * ny * nx));
    if (!(f = fopen(argv[2], "rb"))) return fprintf(stderr, "uw polar: no %s\n", argv[2]), 1;
    for (int64_t z = 0; z < QZ; z++) {
        const int64_t k = llrint((double)(za + 8 * z) / 2);
        if (k < 0 || k >= nz || fseeko(f, k * ny * nx * 2, SEEK_SET) || fread(ph + z * ny * nx, 2, (size_t)(ny * nx), f) != (size_t)(ny * nx)) return fprintf(stderr, "uw polar: cannot read slice %lld\n", (long long)k), 1;
    }
    fclose(f);
    PH_ = ph, PX = xa(4 * (size_t)NC), X = xa(4 * (size_t)NC);
    int64_t q[3] = {ny, nx, za};
    pf(QZ, NC, psample_z, q), free(ph);
    if (norm) {
        Nc = xa(4 * (size_t)NC);
        for (int k = 0; k < 2; k++) Nd[k] = xa(4 * (size_t)NC), Nw[k] = xa(4 * (size_t)NC);
        if (!(f = fopen(norm, "rb")) || fread(Nd[0], 4, (size_t)NC, f) != (size_t)NC || fread(Nd[1], 4, (size_t)NC, f) != (size_t)NC || fread(Nc, 4, (size_t)NC, f) != (size_t)NC) return fprintf(stderr, "uw polar: %s does not hold 3 x %lld floats\n", norm, (long long)NC), 1;
        fclose(f);
    }
    for (int a = 0; a < 3; a++) Pt[a] = xa(4 * (size_t)NC), Pw[a] = xa(4 * (size_t)NC), Pb[a] = xa(4 * (size_t)NC);
    float *sm = xa(4 * 1000001);
    int64_t ns = 0;
    for (int64_t z = 0; z < QZ; z++) for (int64_t t = 0; t < QT; t++) for (int64_t c = 0; c < QR; c++) {
        const int64_t i = (z * QT + t) * QR + c;
        const float p = PX[i], d0 = z + 1 < QZ ? PX[i + QT * QR] - p : NAN, d1 = PX[(z * QT + (t + 1) % QT) * QR + c] - p, d2 = c + 1 < QR ? PX[i + 1] - p : NAN;
        Pt[0][i] = d0 - rintf(d0), Pt[1][i] = d1 - rintf(d1) + (float)SENSE / QT, Pt[2][i] = d2 - rintf(d2);
        if (d2 == d2 && ns < 1000000 && !((i * 2654435761u >> 7) & 63)) sm[ns++] = Pt[2][i];
    }
    qsort(sm, (size_t)ns, 4, fcmp), GR = ns ? sm[ns / 2] : .117f;
    /* the start: the sync's S along each ray, straight across what has no value */
    for (int64_t z = 0; z < QZ; z++) for (int64_t t = 0; t < QT; t++) {
        float *x = X + (z * QT + t) * QR, *p = PX + (z * QT + t) * QR;
        int64_t l = -1;
        const float a = (float)(SENSE * (double)t / QT);
        for (int64_t c = 0; c < QR; c++) if (p[c] == p[c]) {
            x[c] = p[c] + a;
            if (l < 0) for (int64_t k = 0; k < c; k++) x[k] = x[c] - GR * (float)(c - k);
            else for (int64_t k = l + 1; k < c; k++) x[k] = x[l] + (x[c] - x[l]) * (float)(k - l) / (float)(c - l);
            l = c;
        }
        if (l < 0) for (int64_t c = 0; c < QR; c++) x[c] = GR * (float)c + a;
        else for (int64_t k = l + 1; k < QR; k++) x[k] = x[l] + GR * (float)(k - l);
    }
    printf("uw polar: %lld unknowns, radial slope %.4f turn a node (sheets %.1f voxels apart), read in %.1f s\n", (long long)NC, GR, 3 / GR, now() - t0), fflush(stdout);
    int64_t n[3] = {N[0], N[1], N[2]};
    for (NG = 0; NG < 12; NG++) {
        lev *l = G + NG;
        l->m = n[0] * n[1] * n[2];
        for (int a = 0; a < 3; a++) l->n[a] = n[a], l->w[a] = xa(4 * (size_t)l->m);
        l->u = xa(4 * (size_t)l->m), l->di = xa(4 * (size_t)l->m), l->x = xa(4 * (size_t)l->m), l->b = xa(4 * (size_t)l->m), l->r = xa(4 * (size_t)l->m);
        if (n[1] <= 4) { NG++; break; }
        for (int a = 0; a < 3; a++) n[a] = (n[a] + 1) / 2;
    }
    float *R = xa(4 * (size_t)NC), *P = xa(4 * (size_t)NC), *AP = xa(4 * (size_t)NC);
    SZ = xa(8 * (size_t)QZ), EC = xa(8 * (size_t)QZ), EN = xa(8 * (size_t)QZ);
    for (int it = 0; it < rounds; it++) {
        const double ti = now();
        PFIRST = !it, pf(QZ, NC, pweigh_z, nullptr);
        double off = 0, all = 0;
        for (int64_t z = 0; z < QZ; z++) off += EC[z], all += EN[z];
        for (int k = 0; k < NG; k++) { pf(G[k].n[0], G[k].m, diag_z, G + k); if (k + 1 < NG) pf(G[k + 1].n[0], G[k].m, coarse_z, G + k); }
        papply(nullptr, R, 1);
        const double b0 = sqrt(dotp(R, R));
        papply(X, AP, 0);
        for (int64_t i = 0; i < NC; i++) R[i] -= AP[i];
        double rz = 0, rn = 1;
        int j = 0;
        for (; j < ncg; j++) {
            rn = sqrt(dotp(R, R)) / b0;
            if (getenv("UW_TRACE") && j % 10 == 0) printf("  step %d: %.2e, %.1f s\n", j, rn, now() - ti), fflush(stdout);
            if (rn < tol) break;
            memcpy(G[0].b, R, 4 * (size_t)NC), cycle(0);
            const double zr = dotp(G[0].x, R);
            ljob Lp = {.a = P, .b = G[0].x, .k = j ? (float)(zr / rz) : 0, .op = 2};
            pf(QZ, NC, lin_z, &Lp), rz = zr;
            papply(P, AP, 0);
            const double pap = dotp(P, AP);
            if (!(pap > 0) || !(zr > 0)) { printf("uw polar: conjugate gradients broke down\n"); break; }
            ljob Lx = {.a = X, .b = P, .k = (float)(zr / pap), .c = AP, .d = R, .k2 = -(float)(zr / pap), .op = 1};
            pf(QZ, NC, lin_z, &Lx);
        }
        printf("uw polar: round %d: before it %.3f %% of the sync's steps off by over a quarter turn; %d steps to %.1e, %.1f s\n", it, 100 * off / (all + 1e-9), j, rn, now() - ti), fflush(stdout);
    }
    int64_t nd = 0;
    for (int64_t i = 0; i < NC && nd < 1000000; i += 1 + NC / 1000000) if (PX[i] == PX[i]) sm[nd++] = X[i] - PX[i] - (float)(SENSE * (double)(i / QR % QT) / QT);
    qsort(sm, (size_t)nd, 4, fcmp);
    const float g0 = nd ? rintf(sm[nd / 2]) : 0;
    for (int64_t i = 0; i < NC; i++) X[i] -= g0;
    if (!(f = fopen(argv[6], "wb"))) return fprintf(stderr, "uw polar: cannot write %s\n", argv[6]), 1;
    char hd[128] = "\x93NUMPY\x01\x00v\x00";
    const int hl = snprintf(hd + 10, 118, "{'descr': '<f4', 'fortran_order': False, 'shape': (%lld, %d, %d), }", (long long)QZ, QT, QR);
    memset(hd + 10 + hl, ' ', (size_t)(118 - hl)), hd[127] = '\n';
    fwrite(hd, 1, 128, f), fwrite(X, 4, (size_t)NC, f), uw_end(f, argv[6]);
    printf("uw polar: %s: %.1f s in all\n", argv[6], now() - t0);
    return 0;
}

/* ---- uw fill: a dense winding with holes made whole ----
   uw fill A.w.i32 OUT --org Z,Y,X --dim NZ,NY,NX --umb FILE [--smooth 1] [--rounds 5] [--hard 2] [--cg 30] [--hide R,COUNT[,SEED]]
      [--phase FILE.i8] [--sense -1] [--coarse C.f32] [--rise ROUNDS] [--along 1]
   --phase: v3's phase on the same cells (uw unvote; or a folder of slabs as for uw pair --slabs): where the strip has nothing and the field knows the whole turn, the sheet is laid where the phase has it, twice over. --coarse: uw coarse's field, a weak hold in blocks without a reading.
   --rise: eased until it rises outwards, by the slopes the sheets have. OUT.k.u8: 0 given (uw given; A.giv, uw pair's, says which cells: nothing here moves them), 1 read, 2 filled, 3 read but over half a turn off, 4 by phase; +16 eased, +32 falls outwards all the same, +64 all but flat.
   A: uw paint's, cells of 2 voxels, turns x 65536, INT32_MIN: none. The winding is one smooth field that grows outwards, so a hole is filled as a spline is: on blocks of 4 cells the field's slope (in the frame turned with the angle
   about the centre line) is carried through the holes as a membrane, then the field whose steps come nearest to these slopes is laid through what was read, robustly: what cannot be right (a patch a turn off) is overruled by its surroundings.
   At full size the field takes up what was read as it stands, where that lies within half a turn; what is left of the difference fades into the holes. OUT.w.i32: a value in every cell. OUT.k.u8: 1 read, 2 filled, 3 read otherwise (over half a turn away).
   --along 1 (needs a folder of slabs as --phase): papyrus the strip did not read first takes its winding from the read papyrus it hangs together with (uwalong.c): kind 7; air and what is torn are filled after it, from both.
   --hide: COUNT balls of R cells of what was read are kept back and foretold: how good the filling is. */
static int32_t *FW; static uint8_t *FK; static int64_t FD[3]; static double FO[3]; static float *FT_, *FA, *FG[3], *FU, LAM = 1; static int FREE1, FBV = 2 * C; static _Atomic int64_t FC[8];
enum { GIV = 8 }; static const float GHOLD = 32;   /* a cell of a given patch (uw given), while uw fill works; kind 0 when it is done. GHOLD: how fast its block is held, a block read all through 1 */
int64_t *uw_gfill, uw_gfills;   /* which cells: uw pair's list (uwvol.c), handed over slab by slab, or A.giv */
static uint8_t *MB; static int64_t (*BR)[2];   /* blocks within the scroll's mask; null: all. Nothing crosses its edge, nothing is solved outside. BR: a row's first such block and the one past its last */
#define IN(i) (!MB || MB[i])
static void frame(int64_t z, int64_t y, int64_t x, double e[2])   /* outwards at a block's middle */
{
    double cy, cx; axis(FO[0] + FBV * ((double)z + .5) - .5, &cy, &cx); const double a = FO[1] + FBV * ((double)y + .5) - .5 - cy, b = FO[2] + FBV * ((double)x + .5) - .5 - cx, r = sqrt(a * a + b * b) + 1e-9; e[0] = a / r, e[1] = b / r;
}
/* qsort's order for a block's values, which lie close together: into 128 buckets, then each put right by insertion */
static void fsort(float *a, int n)
{
    enum { NB = 128 }; float lo = a[0], hi = a[0], t[C * C * C]; for (int i = 1; i < n; i++) lo = a[i] < lo ? a[i] : lo, hi = a[i] > hi ? a[i] : hi; if (!(hi > lo)) return;
    const float s = (NB - 1) / (hi - lo); int at[NB + 1] = {0}; uint8_t k[C * C * C]; for (int i = 0; i < n; i++) { const int q = (int)((a[i] - lo) * s); k[i] = (uint8_t)(q < 0 ? 0 : q >= NB ? NB - 1 : q), at[k[i] + 1]++; } for (int i = 0; i < NB; i++) at[i + 1] += at[i];
    for (int i = 0; i < n; i++) t[at[k[i]]++] = a[i]; for (int i = 1; i < n; i++) { const float x = t[i]; int j = i; for (; j && t[j - 1] > x; j--) t[j] = t[j - 1]; t[j] = x; } memcpy(a, t, 4 * (size_t)n);
}
static void fblock_z(int64_t z, void *v)
{
    (void)v; const int64_t st[3] = {FD[1] * FD[2], FD[2], 1};
    for (int64_t y = 0; y < N[1]; y++) for (int64_t x = 0; x < N[2]; x++) {
        const int64_t b = (z * N[1] + y) * N[2] + x, o[3] = {z * C, y * C, x * C}; double g[3] = {0}; int np[3] = {0}, n = 0; float val[C * C * C]; double p[C * C * C][3]; int64_t first = 0; int ng = 0; uint8_t gv[C * C * C]; if (!IN(b)) { FA[b] = FU[b] = FT_[b] = 0; for (int a = 0; a < 3; a++) FG[a][b] = 0; continue; }
        for (int64_t i = o[0]; i < o[0] + C && i < FD[0]; i++) for (int64_t j = o[1]; j < o[1] + C && j < FD[1]; j++) for (int64_t k = o[2]; k < o[2] + C && k < FD[2]; k++) {
            const int64_t q = i * st[0] + j * st[1] + k, c[3] = {i, j, k}; if (FW[q] == INT32_MIN) continue;
            if (!n) first = FW[q];
            for (int a = 0; a < 3; a++) { p[n][a] = (double)(c[a] - o[a]) - (C - 1) / 2.; if (c[a] + 1 < FD[a] && FW[q + st[a]] != INT32_MIN) { const int64_t d = (int64_t)FW[q + st[a]] - FW[q]; if (d < 32768 && d > -32768) g[a] += (double)d, np[a]++; } }
            ng += gv[n] = FK[q] == GIV; val[n++] = (float)((double)(FW[q] - first) / 65536);
        }
        FA[b] = FU[b] = FT_[b] = 0; for (int a = 0; a < 3; a++) FG[a][b] = 0;
        if (!n) continue;
        const int m = np[0] < np[1] ? np[0] < np[2] ? np[0] : np[2] : np[1] < np[2] ? np[1] : np[2];
        for (int a = 0; a < 3; a++) g[a] = np[a] ? g[a] / np[a] / 65536 : 0;
        for (int i = 0; i < n; i++) for (int a = 0; a < 3; a++) val[i] -= (float)(g[a] * p[i][a]);
        if (ng) { double s = 0; for (int i = 0; i < n; i++) if (gv[i]) s += val[i]; FT_[b] = (float)((double)first / 65536 + s / ng), FA[b] = GHOLD; if (m >= 6) { double e[2]; frame(z, y, x, e); FU[b] = (float)m / (C * C * C), FG[0][b] = (float)(C * g[0]), FG[1][b] = (float)(C * (g[1] * e[0] + g[2] * e[1])), FG[2][b] = (float)(C * (g[2] * e[0] - g[1] * e[1])); } continue; }
        fsort(val, n); int best = 0, at = 0; for (int i = 0, j = 0; i < n; i++) { while (j < n && val[j] - val[i] <= .5f) j++; if (j - i > best) best = j - i, at = i; }
        double s = 0; for (int i = at; i < at + best; i++) s += val[i];
        FT_[b] = (float)((double)first / 65536 + s / best), FA[b] = (float)best / (C * C * C);
        if (m >= 6) { double e[2]; frame(z, y, x, e); FU[b] = (float)m / (C * C * C), FG[0][b] = (float)(C * g[0]), FG[1][b] = (float)(C * (g[1] * e[0] + g[2] * e[1])), FG[2][b] = (float)(C * (g[2] * e[0] - g[1] * e[1])); }
    }
}
static void fturn_z(int64_t z, void *v)   /* the slopes back from the turned frame to y and x */
{
    (void)v; for (int64_t y = 0; y < N[1]; y++) for (int64_t x = 0; x < N[2]; x++) { const int64_t b = (z * N[1] + y) * N[2] + x; double e[2]; frame(z, y, x, e); const double r = FG[1][b], t = FG[2][b]; FG[1][b] = (float)(r * e[0] - t * e[1]), FG[2][b] = (float)(r * e[1] + t * e[0]); }
}
static void fsys_z(int64_t z, void *v)   /* v: a slope to carry on, or null: the field itself */
{
    const float *s = v; const int64_t st[3] = {N[1] * N[2], N[2], 1}; double off = 0, all = 0;
    for (int64_t y = 0; y < N[1]; y++) for (int64_t x = 0; x < N[2]; x++) {
        const int64_t i = (z * N[1] + y) * N[2] + x, p[3] = {z, y, x}; double r = 0; if (!IN(i)) continue;   /* (all is 0 there, from the start) */
        for (int k = 0; k < 3; k++) {
            const bool up = p[k] + 1 < N[k] && IN(i + st[k]), dn = p[k] && IN(i - st[k]); if (!WSAME) G[0].w[k][i] = up ? s ? 1 : LAM : 0;
            if (!s) { if (up) r -= LAM * .5 * (FG[k][i] + FG[k][i + st[k]]); if (dn) r += LAM * .5 * (FG[k][i] + FG[k][i - st[k]]); }
        }
        if (s) G[0].u[i] = 4 * FU[i] + 1e-7f, r = 4 * FU[i] * s[i];
        else { const float d = X[i] - FT_[i]; const bool gv = FA[i] >= GHOLD; G[0].u[i] = FA[i] > 0 ? FA[i] * (FREE1 || gv ? 1 : rho(d)) : 0; r += (double)G[0].u[i] * FT_[i]; if (!gv) all += FA[i], off += FA[i] * (fabsf(d) > .5f); }
        RH[i] = (float)r;
    }
    EC[z] = off, EN[z] = all;
}
static double FTOL = 1e-8;
int uwgpu_solve(int nl, const long long (*n)[3], float *const (*w)[5], float *X, const float *RH, int ncg, double tol, double *left, int same);   /* uwgpu.cu; -1: not on this machine */
static int fsolve(float *R, float *P, float *AP, double *left)
{
    for (int k = 0; k < NG; k++) { pf(G[k].n[0], G[k].m, diag_z, G + k); if (k + 1 < NG) pf(G[k + 1].n[0], G[k].m, coarse_z, G + k); }
    const bool same = WSAME; WSAME = LAM == 1; { long long n[12][3]; float *w[12][5]; for (int k = 0; k < NG; k++) { for (int a = 0; a < 3; a++) n[k][a] = G[k].n[a], w[k][a] = G[k].w[a]; w[k][3] = G[k].u, w[k][4] = G[k].di; } const int j = uwgpu_solve(NG, (const long long (*)[3])n, (float *const (*)[5])w, X, RH, NCG, FTOL, left, same); if (j >= 0) return j; }
    apply(G, X, RH, R, nullptr); double rz = 0, r0 = 0, q = 0; int j = 0;
    for (; j < NCG; j++) {
        memcpy(G[0].b, R, 4 * (size_t)NC), cycle(0), q = dotp(G[0].x, R); if (!j) r0 = q; if (!(q > 0) || q < FTOL * r0) break;
        ljob Lp = {.a = P, .b = G[0].x, .k = j ? (float)(q / rz) : 0, .op = 2}; pf(N[0], NC, lin_z, &Lp), rz = q;
        apply(G, P, nullptr, AP, SZ); const double pap = sum(N[0]); if (!(pap > 0)) break;
        ljob Lx = {.a = X, .b = P, .k = (float)(q / pap), .c = AP, .d = R, .k2 = -(float)(q / pap), .op = 1}; pf(N[0], NC, lin_z, &Lx);
    }
    *left = q / (r0 + 1e-300); return j;
}
static inline float fbase(int64_t z, int64_t y, int64_t x)
{
    const int64_t c[3] = {z, y, x}; int64_t a[3], b[3]; float f[3], s = 0;
    for (int k = 0; k < 3; k++) { float t = ((float)c[k] + .5f) / C - .5f; a[k] = (int64_t)floorf(t); if (a[k] < 0) a[k] = 0; if (a[k] > N[k] - 2) a[k] = N[k] > 1 ? N[k] - 2 : 0; b[k] = N[k] > 1 ? a[k] + 1 : a[k], f[k] = t - (float)a[k]; }   /* (at the rim the line goes on) */
    for (int q = 0; q < 8; q++) s += X[((q & 4 ? b[0] : a[0]) * N[1] + (q & 2 ? b[1] : a[1])) * N[2] + (q & 1 ? b[2] : a[2])] * (q & 4 ? f[0] : 1 - f[0]) * (q & 2 ? f[1] : 1 - f[1]) * (q & 1 ? f[2] : 1 - f[2]);
    return s;
}
/* the field on a whole line of cells: fbase's sum, term by term as there (the same bytes), what stays the same along eight cells taken once */
static void fline(int64_t z, int64_t y, float *o)
{
    const int64_t *br = BR[z / C * N[1] + y / C];
    const int64_t c[2] = {z, y}; int64_t a[2], b[2]; float f[2];
    for (int k = 0; k < 2; k++) { const float t = ((float)c[k] + .5f) / C - .5f; a[k] = (int64_t)floorf(t); if (a[k] < 0) a[k] = 0; if (a[k] > N[k] - 2) a[k] = N[k] > 1 ? N[k] - 2 : 0; b[k] = N[k] > 1 ? a[k] + 1 : a[k], f[k] = t - (float)a[k]; }
    for (int64_t j = br[0] - 1; j < br[1]; j++) {
        int64_t l = j < 0 ? 0 : j; if (l > N[2] - 2) l = N[2] > 1 ? N[2] - 2 : 0; const int64_t h = N[2] > 1 ? l + 1 : l; float t[8];
        for (int q = 0; q < 8; q++) t[q] = X[((q & 4 ? b[0] : a[0]) * N[1] + (q & 2 ? b[1] : a[1])) * N[2] + (q & 1 ? h : l)] * (q & 4 ? f[0] : 1 - f[0]) * (q & 2 ? f[1] : 1 - f[1]);
        for (int64_t x = j < 0 ? 0 : j * C + C / 2; x < j * C + C + C / 2 && x < FD[2]; x++) { const float u = ((float)x + .5f) / C - .5f - (float)l; float r = 0; for (int q = 0; q < 8; q++) r += t[q] * (q & 1 ? u : 1 - u); o[x] = r; }
    }
}
static uint8_t *FR; static int64_t FRX;   /* lines of 64 cells about which something is left over: all else stays 0 while it fades */
static void fnear_z(int64_t z, void *v) { (void)v; for (int64_t y = 0; y < FD[1]; y++) for (int64_t x = 0; x < FRX; x++) { uint8_t *r = FR + (z * FD[1] + y) * FRX + x; const int32_t *w = FW + (z * FD[1] + y) * FD[2]; for (int64_t i = x * 64; i < x * 64 + 64 && i < FD[2]; i++) if (w[i]) { *r = 1; break; } } }
static void fnear(void)   /* 16 passes carry it no further than 16 cells */
{
    FRX = (FD[2] + 63) / 64; const int64_t P = FD[1] * FRX; FR = xa((size_t)(FD[0] * P)); pf(FD[0], FD[0] * FD[1] * FD[2], fnear_z, nullptr); uint8_t *t = xa((size_t)(FD[0] * P)); int32_t *h = xa(4 * (size_t)(P + FD[1] + FD[2]));
    for (int64_t z = 0; z < FD[0]; z++) for (int64_t y = 0; y < FD[1]; y++) for (int64_t x = 0; x < FRX; x++) { const uint8_t *r = FR + (z * FD[1] + y) * FRX + x; t[(z * FD[1] + y) * FRX + x] = *r | (x ? r[-1] : 0) | (x + 1 < FRX ? r[1] : 0); }
    memset(FR, 0, (size_t)(FD[0] * P)); for (int64_t z = 0; z < FD[0]; z++) for (int64_t x = 0; x < FRX; x++) { int64_t last = -100; for (int64_t y = 0; y < FD[1]; y++) { if (t[(z * FD[1] + y) * FRX + x]) last = y; if (y - last <= 16) FR[(z * FD[1] + y) * FRX + x] = 1; } last = FD[1] + 100; for (int64_t y = FD[1] - 1; y >= 0; y--) { if (t[(z * FD[1] + y) * FRX + x]) last = y; if (last - y <= 16) FR[(z * FD[1] + y) * FRX + x] = 1; } }
    memcpy(t, FR, (size_t)(FD[0] * P)); for (int64_t i = 0; i < P; i++) h[i] = -100; for (int64_t z = 0; z < FD[0]; z++) for (int64_t i = 0; i < P; i++) { if (t[z * P + i]) h[i] = (int32_t)z; if (z - h[i] <= 16) FR[z * P + i] = 1; }
    for (int64_t i = 0; i < P; i++) h[i] = 1 << 20; for (int64_t z = FD[0] - 1; z >= 0; z--) for (int64_t i = 0; i < P; i++) { if (t[z * P + i]) h[i] = (int32_t)z; if (h[i] - z <= 16) FR[z * P + i] = 1; }
    free(t), free(h);
}
static void frest_z(int64_t z, void *v)
{
    (void)v; int64_t n[4] = {0}; float *l = xa(4 * (size_t)FD[2]);
    for (int64_t y = 0; y < FD[1]; y++) { fline(z, y, l); for (int64_t x = 0; x < FD[2]; x++) {
        const int64_t i = (z * FD[1] + y) * FD[2] + x; const bool ph = FK[i] == 4; if (MB && !MB[(z / C * N[1] + y / C) * N[2] + x / C]) { FW[i] = 0, FK[i] = 5, n[0]++; continue; } if (FW[i] == INT32_MIN) { FW[i] = 0, FK[i] = 2, n[2]++; continue; }
        const int64_t d = FW[i] - llrint(65536. * l[x]); if ((d < 32768 && d > -32768) || FK[i] == GIV) FW[i] = (int32_t)d, FK[i] = FK[i] >= HELD ? FK[i] : ph ? 4 : 1, n[1]++; else FW[i] = 0, FK[i] = 3, n[3]++;
    } }
    free(l);
    for (int k = 0; k < 4; k++) atomic_fetch_add(&FC[k], n[k]);
}
static void ffade_z(int64_t z, void *v)
{
    const int col = *(int *)v; const int64_t st[3] = {FD[1] * FD[2], FD[2], 1};
    for (int64_t y = 0; y < FD[1]; y++) for (int64_t sx = 0; sx < FRX; sx++) if (FR[(z * FD[1] + y) * FRX + sx]) for (int64_t x = sx * 64 + ((z + y + col) & 1); x < sx * 64 + 64 && x < FD[2]; x += 2) {
        const int64_t i = (z * FD[1] + y) * FD[2] + x, p[3] = {z, y, x}; if (FK[i] != 2 && FK[i] != 3) continue;
        int64_t s = 0; if (z && y && x && z + 1 < FD[0] && y + 1 < FD[1] && x + 1 < FD[2]) s = (int64_t)FW[i - st[0]] + FW[i + st[0]] + FW[i - st[1]] + FW[i + st[1]] + FW[i - 1] + FW[i + 1]; else for (int k = 0; k < 3; k++) { if (p[k]) s += FW[i - st[k]]; if (p[k] + 1 < FD[k]) s += FW[i + st[k]]; }
        if (s) FW[i] = (int32_t)(s / 6); else if (FW[i]) FW[i] = 0;
    }
}
static void fsum_z(int64_t z, void *v) { (void)v; float *l = xa(4 * (size_t)FD[2]); for (int64_t y = 0; y < FD[1]; y++) { fline(z, y, l); int32_t *w = FW + (z * FD[1] + y) * FD[2]; const uint8_t *k = FK + (z * FD[1] + y) * FD[2]; for (int64_t x = 0; x < FD[2]; x++) if (k[x] == 5) w[x] = INT32_MIN; else w[x] += (int32_t)lrint(65536. * l[x]); } free(l); }
static void fback_z(int64_t z, void *v)   /* does it grow outwards everywhere? */
{
    (void)v; int64_t n[4] = {0}; if (z + 1 >= FD[0]) return;
    for (int64_t y = 0; y + 1 < FD[1]; y++) for (int64_t x = 0; x + 1 < FD[2]; x++) {
        const int64_t i = (z * FD[1] + y) * FD[2] + x; if (FK[i] == 5 || FK[i + 1] == 5 || FK[i + FD[2]] == 5) continue; double e[2]; frame(z / C, y / C, x / C, e);
        const double s = e[0] * ((double)FW[i + FD[2]] - FW[i]) + e[1] * ((double)FW[i + 1] - FW[i]); const int k = FK[i] == 1 ? 0 : 2; n[k]++, n[k + 1] += s <= 0;
    }
    for (int k = 0; k < 4; k++) atomic_fetch_add(&FC[4 + k], n[k]);
}
/* v3's phase as a witness of where a sheet lies that the strip lacks: the whole turn is the field's, so nothing is counted by it. Only where the field is near enough to say which */
int8_t *uw_phase(const char *dir, const int64_t o[3], const int64_t n[3]); uint8_t *uw_papyrus(const char *dir, const int64_t o[3], int64_t at[3], int64_t dim[3]);
static int8_t *FP; static int FSN = -1; static float FSNAP = .3f;
static void fsnap_z(int64_t z, void *v)
{
    (void)v; int64_t n[2] = {0}; double cy, cx; axis(FO[0] + 2. * (double)z + .5, &cy, &cx);
    for (int64_t y = 0; y < FD[1]; y++) for (int64_t x = 0; x < FD[2]; x++) {
        const int64_t i = (z * FD[1] + y) * FD[2] + x; if (FK[i] == 4) FW[i] = INT32_MIN, FK[i] = 0; if (!FP[i] || FW[i] != INT32_MIN || (MB && !MB[(z / C * N[1] + y / C) * N[2] + x / C])) continue;
        const double a = FSN * atan2(FO[1] + 2. * (double)y + .5 - cy, FO[2] + 2. * (double)x + .5 - cx) / (2 * M_PI) + FP[i] / 254., t = fbase(z, y, x) - a, k = rint(t); n[0]++;
        if (fabs(t - k) < FSNAP) FW[i] = (int32_t)lrint(65536 * (k + a)), FK[i] = 4, n[1]++;
    }
    for (int k = 0; k < 2; k++) atomic_fetch_add(&FC[k ? 3 : 0], n[k]);
}
/* the winding made to rise outwards everywhere: where it does not (by the slope that the sheets about it have), it is eased, there and round about, until it does */
static _Atomic int64_t FQ[4]; static float RISE = .1f; static uint8_t *FS; static int64_t FSX; static bool FALL_;   /* FS: a byte for every 64 cells along x in which something is marked; all else rises already and stays as it is */
static inline void fmark(uint8_t *p, uint8_t m) { if ((atomic_load_explicit((_Atomic uint8_t *)p, memory_order_relaxed) & m) != m) atomic_fetch_or_explicit((_Atomic uint8_t *)p, m, memory_order_relaxed); }   /* (looked at first: most are marked already, and a write takes the line from the others) */
static inline void fflag(int64_t z, int64_t y, int64_t x) { fmark(FS + (z * FD[1] + y) * FSX + x / 64, 1); }
static void frise_z(int64_t z, void *v)   /* v: mark; null: count */
{
    if (z + 1 >= FD[0]) return; const int64_t st[3] = {FD[1] * FD[2], FD[2], 1}; int64_t n[3] = {0};
    for (int64_t y = 0; y + 1 < FD[1]; y++) for (int64_t sx = 0; sx < FSX; sx++) { if (!FALL_ && !FS[(z * FD[1] + y) * FSX + sx]) continue; for (int64_t x = sx * 64; x < sx * 64 + 64 && x + 1 < FD[2]; x++) {
        if (x % C == 0 && x + C < FD[2]) {   /* do all eight rise as they should? Then there is nothing to be done here */
            const int64_t i = z * st[0] + y * st[1] + x, b = (z / C * N[1] + y / C) * N[2] + x / C; const float g0 = FG[0][b] / C, g1 = FG[1][b] / C, g2 = FG[2][b] / C, least = RISE * 65536 * (g0 * g0 + g1 * g1 + g2 * g2) * 1.0001f; const int32_t *w = FW + i, *wz = w + st[0], *wy = w + st[1]; uint64_t k[4]; memcpy(k, FK + i, 8), memcpy(k + 1, FK + i + 1, 8), memcpy(k + 2, FK + i + st[1], 8), memcpy(k + 3, FK + i + st[0], 8);
            bool out = false; for (int q = 0; q < 4; q++) { const uint64_t e = (k[q] & 0x0f0f0f0f0f0f0f0full) ^ 0x0505050505050505ull; out |= ((e - 0x0101010101010101ull) & ~e & 0x8080808080808080ull) != 0; }
            if (!out) { int low = 0; for (int j = 0; j < C; j++) { const float d = g0 * (float)(wz[j] - w[j]) + g1 * (float)(wy[j] - w[j]) + g2 * (float)(w[j + 1] - w[j]); low += d < least || d <= 0; } if (!low) { n[0] += C, x += C - 1; continue; } }
        }
        const int64_t i = z * st[0] + y * st[1] + x; if ((FK[i] & 15) == 5 || (FK[i + 1] & 15) == 5 || (FK[i + st[1]] & 15) == 5 || (FK[i + st[0]] & 15) == 5) continue; const int64_t b = (z / C * N[1] + y / C) * N[2] + x / C; float g2 = 0, d = 0; for (int k = 0; k < 3; k++) { const float g = FG[k][b] / C; g2 += g * g, d += g * (float)((int64_t)FW[i + st[k]] - FW[i]); }
        n[0]++, n[1] += d <= 0; if (d >= RISE * 65536 * g2) continue; n[2]++; if (!v) { atomic_fetch_or_explicit((_Atomic uint8_t *)FK + i, d <= 0 ? 32 : 64, memory_order_relaxed); continue; }
        for (int64_t c = -2; c <= 2; c++) for (int64_t e = -2; e <= 2; e++) if (llabs(c) + llabs(e) <= 2 && z + c >= 0 && z + c < FD[0] && y + e >= 0 && y + e < FD[1]) { if (x >= 2) fflag(z + c, y + e, x - 2); else fflag(z + c, y + e, 0); fflag(z + c, y + e, x + 2 < FD[2] ? x + 2 : FD[2] - 1); }   /* (what is eased lies one cell about, and is looked at from one further) */
        for (int k = 0; k < 3; k++) { fmark(FK + i + st[k], 16); if ((k ? k == 1 ? y : x : z) && (FK[i - st[k]] & 15) != 5) fmark(FK + i - st[k], 16); } fmark(FK + i, 16);
    } }
    for (int k = 0; k < 3; k++) atomic_fetch_add(&FQ[k], n[k]);
}
static int64_t *FEN; static uint32_t *FEL;   /* the marked cells of each row, one colour after the other: the three low bits say along which axes both neighbours lie in the scroll, the rest where in the row it is. Neither changes while one round eases */
static void felist_z(int64_t z, void *v)   /* v: write; null: count */
{
    const int64_t st[3] = {FD[1] * FD[2], FD[2], 1};
    for (int64_t y = 0; y < FD[1]; y++) {
        int64_t *e = FEN + 2 * (z * FD[1] + y), n[2] = {0}; uint32_t *l[2] = {v ? FEL + e[0] : nullptr, v ? FEL + e[1] : nullptr};
        for (int64_t sx = 0; sx < FSX; sx++) if (FS[(z * FD[1] + y) * FSX + sx]) for (int64_t x = sx * 64; x < sx * 64 + 64 && x < FD[2]; x++) {
            const int64_t i = z * st[0] + y * st[1] + x, p[3] = {z, y, x}; if (!(x % 8) && x + 8 <= FD[2]) { uint64_t m; memcpy(&m, FK + i, 8); if (!(m & 0x1010101010101010ull)) { x += 7; continue; } } if (!(FK[i] & 16) || (FK[i] & 15) == GIV) continue; const int c = (int)((z + y + x) & 1);
            if (!v) { n[c]++; continue; } uint32_t o = 0; for (int k = 0; k < 3; k++) if (p[k] && p[k] + 1 < FD[k] && (FK[i - st[k]] & 15) != 5 && (FK[i + st[k]] & 15) != 5) o |= 1u << k; l[c][n[c]++] = (uint32_t)x << 3 | o;
        }
        if (!v) e[0] = n[0], e[1] = n[1];
    }
}
static void ferow(int64_t z, int64_t y, int c)
{
    const int64_t P = FD[1] * FD[2], X = FD[2], *e = FEN + 2 * (z * FD[1] + y) + c; int32_t *w = FW + z * P + y * X;
    for (const uint32_t *l = FEL + e[0], *end = FEL + e[1]; l < end; l++) {   /* (at the rim along the rim; halves are rounded away from 0) */
        const int64_t i = *l >> 3; const uint32_t o = *l & 7; int64_t s = 0; if (o == 7) { s = (int64_t)w[i - P] + w[i + P] + w[i - X] + w[i + X] + w[i - 1] + w[i + 1]; w[i] = (int32_t)(s < 0 ? (2 * s - 6) / 12 : (2 * s + 6) / 12); continue; }
        int m = 0; if (o & 1) s += (int64_t)w[i - P] + w[i + P], m += 2; if (o & 2) s += (int64_t)w[i - X] + w[i + X], m += 2; if (o & 4) s += (int64_t)w[i - 1] + w[i + 1], m += 2; if (m) w[i] = (int32_t)(s < 0 ? (2 * s - m) / (2 * m) : (2 * s + m) / (2 * m));
    }
}
/* eight passes, one colour after the other, a tile of 8 planes by 32 rows at a time, so that it stays in the cache: a tile lies one plane and one row further back with every pass, so each cell finds its neighbours just as pass after pass over the whole would leave them.
   A line of tiles along y is one thread's; it stays behind the line before it. */
enum { PASS = 8, TZ = 8, TY = 32 }; static int64_t *FGO; static pthread_mutex_t FGM = PTHREAD_MUTEX_INITIALIZER; static pthread_cond_t FGC = PTHREAD_COND_INITIALIZER;
static void fease_t(int64_t a, void *v)
{
    (void)v; const int64_t n = (FD[1] + PASS - 1 + TY - 1) / TY;
    for (int64_t b = 0; b < n; b++) {
        if (a) { pthread_mutex_lock(&FGM); while (FGO[a - 1] <= b) pthread_cond_wait(&FGC, &FGM); pthread_mutex_unlock(&FGM); }
        for (int q = 0; q < PASS; q++) for (int64_t z = a * TZ - q; z < (a + 1) * TZ - q; z++) if (z >= 0 && z < FD[0]) for (int64_t y = b * TY - q; y < (b + 1) * TY - q; y++) if (y >= 0 && y < FD[1]) ferow(z, y, q & 1);
        pthread_mutex_lock(&FGM); FGO[a] = b + 1; pthread_cond_broadcast(&FGC); pthread_mutex_unlock(&FGM);
    }
}
static void fease(int64_t M)
{
    int one = 1; const int64_t R = 2 * FD[0] * FD[1], T = (FD[0] + PASS - 1 + TZ - 1) / TZ; FEN = xa(8 * (size_t)(R + 1)); pf(FD[0], M, felist_z, nullptr); int64_t s = 0; for (int64_t r = 0; r <= R; r++) { const int64_t n = FEN[r]; FEN[r] = s, s += n; }
    FEL = xa(4 * (size_t)(s + 1)); pf(FD[0], M, felist_z, &one); FGO = xa(8 * (size_t)T); pf(T, M, fease_t, nullptr); free(FGO), free(FEL), free(FEN);
}
static void frise(double t0, int rounds)
{
    const int64_t M = FD[0] * FD[1] * FD[2]; int one = 1; int64_t was = 0; double tm = 0, te = 0; FSX = (FD[2] + 63) / 64, FS = xa((size_t)(FD[0] * FD[1] * FSX));
    for (int it = 0; it <= rounds; it++) {
        const double t = now(); for (int k = 0; k < 4; k++) FQ[k] = 0; FALL_ = !it; pf(FD[0], M, frise_z, it < rounds ? &one : nullptr); tm += now() - t; if (!it) was = FQ[1];
        if (!FQ[2] || it == rounds || it % 10 == 0) printf("uw fill: eased %d times: falls outwards %lld cells (%.6f, %.6f before), too flat %lld; %.1f s\n", it, (long long)FQ[1], (double)FQ[1] / (double)(M - FC[0]), (double)was / (double)(M - FC[0]), (long long)FQ[2], now() - t0), fflush(stdout);
        if (!FQ[2] || it == rounds) break; const double e = now(); fease(M); te += now() - e;
    }
    if (te > 0) printf("uw fill: looked where it falls: %.1f s, eased: %.1f s\n", tm, te);
}
static float *FCO; static int64_t FCH[8];
static float fcoarse(int64_t z, int64_t y, int64_t x)   /* the whole scroll's field (uw coarse) at a block's middle */
{
    const int64_t c[3] = {z, y, x}; int64_t a[3]; double f[3], s = 0; for (int k = 0; k < 3; k++) { const double t = (FO[k] + 2 * C * ((double)c[k] + .5) - (double)FCH[1 + k]) / (double)FCH[0] - .5; a[k] = (int64_t)floor(t); if (a[k] < 0) a[k] = 0; if (a[k] > FCH[4 + k] - 2) a[k] = FCH[4 + k] - 2; f[k] = t - (double)a[k]; }
    for (int q = 0; q < 8; q++) s += FCO[((a[0] + (q >> 2)) * FCH[5] + a[1] + (q >> 1 & 1)) * FCH[6] + a[2] + (q & 1)] * (q & 4 ? f[0] : 1 - f[0]) * (q & 2 ? f[1] : 1 - f[1]) * (q & 1 ? f[2] : 1 - f[2]); return (float)s;
}
static void fcoarse_z(int64_t z, void *v) { (void)v; for (int64_t y = 0; y < N[1]; y++) for (int64_t x = 0; x < N[2]; x++) { const int64_t b = (z * N[1] + y) * N[2] + x; if (FA[b] <= 0 && IN(b)) FT_[b] = fcoarse(z, y, x), FA[b] = .02f; } }
/* slopes carried through the holes, then the field; mean: their sums over what was read, weighed wm in all */
void uw_gpubeat(const char *s); void uw_gpubeat(const char *s) { atomic_store(&uw_at, s); atomic_fetch_add(&uw_beat, 1); }
static void fcore(double t0, const double mean[3], double wm)
{
    uw_gpubeat("field: levels");
    const size_t nb = 4 * (size_t)NC; float *R = xa(nb), *Pp = xa(nb), *AP = xa(nb);
    int64_t n[3] = {N[0], N[1], N[2]};
    for (NG = 0; NG < 12; NG++) {
        lev *l = G + NG; l->m = n[0] * n[1] * n[2]; const size_t s = 4 * (size_t)l->m; for (int k = 0; k < 3; k++) l->n[k] = n[k], l->w[k] = xa(s);
        l->u = xa(s), l->di = xa(s), l->x = xa(s), l->b = xa(s), l->r = xa(s); if (n[0] <= 4 && n[1] <= 4 && n[2] <= 4) { NG++; break; }
        for (int k = 0; k < 3; k++) n[k] = (n[k] + 1) / 2;
    }
    double left; WSAME = false;
    for (int k = 0; k < 3; k++) { const float m = (float)(mean[k] / wm); for (int64_t i = 0; i < NC; i++) X[i] = FU[i] > 0 ? FG[k][i] : IN(i) ? m : 0; pf(N[0], NC, fsys_z, FG[k]); const int j = fsolve(R, Pp, AP, &left); memcpy(FG[k], X, nb); printf("uw fill: slope %d carried on: %d steps to %.1e; %.1f s\n", k, j, left, now() - t0), fflush(stdout); }
    pf(N[0], NC, fturn_z, nullptr); { double s = 0, w = 0; for (int64_t i = 0; i < NC; i++) s += FA[i] * FT_[i], w += FA[i]; for (int64_t i = 0; i < NC; i++) X[i] = FA[i] > 0 ? FT_[i] : IN(i) ? (float)(s / w) : 0; }
    for (int it = 0; it < IT; it++) {
        FREE1 = !it, HRD = it >= IT - HARD, FTOL = it + 1 < IT ? 1e-4 : 1e-8; pf(N[0], NC, fsys_z, nullptr); double o = 0, e = 0; for (int64_t z = 0; z < N[0]; z++) o += EC[z], e += EN[z];
        const int j = fsolve(R, Pp, AP, &left); printf("uw fill: round %d%s: before it %.3f %% of the readings over half a turn away; %d steps to %.1e; %.1f s\n", it, HRD ? " (hard)" : "", 100 * o / e, j, left, now() - t0), fflush(stdout);
    }
    for (int k = 0; k < NG; k++) { for (int q = 0; q < 3; q++) free(G[k].w[q]); free(G[k].u), free(G[k].di), free(G[k].x), free(G[k].b), free(G[k].r); }
    free(R), free(Pp), free(AP);
}
/* the scroll's mask (DIR/mask32: 64 bytes, then a byte a block of 32 voxels, from the scan's first voxel on), asked for at a voxel */
static uint8_t *MA; static int64_t MH[8];
void uw_mask(const char *p); void uw_mask(const char *p)
{
    FILE *f = fopen(p, "rb"); if (!f || fread(MH, 8, 8, f) != 8) fprintf(stderr, "uw: no mask %s\n", p), exit(1); const size_t n = (size_t)(MH[4] * MH[5] * MH[6]); MA = xa(n); if (fread(MA, 1, n, f) != n) fprintf(stderr, "uw: %s is short\n", p), exit(1); fclose(f);
}
/* where the mask lies between two heights: first and last voxel of y and x; false: nowhere */
bool uw_maskbox(int64_t z0, int64_t z1, int64_t lo[2], int64_t hi[2]); bool uw_maskbox(int64_t z0, int64_t z1, int64_t lo[2], int64_t hi[2])
{
    lo[0] = lo[1] = INT64_MAX, hi[0] = hi[1] = 0; for (int64_t z = z0 < 0 ? 0 : z0 / MH[0]; z < MH[4] && z * MH[0] < z1; z++) for (int64_t y = 0; y < MH[5]; y++) for (int64_t x = 0; x < MH[6]; x++) if (MA[(z * MH[5] + y) * MH[6] + x]) { const int64_t p[2] = {y * MH[0], x * MH[0]}; for (int k = 0; k < 2; k++) { if (p[k] < lo[k]) lo[k] = p[k]; if (p[k] + MH[0] > hi[k]) hi[k] = p[k] + MH[0]; } } return hi[0] > 0;
}
static bool inmask(double z, double y, double x) { const int64_t a = (int64_t)floor(z / (double)MH[0]), b = (int64_t)floor(y / (double)MH[0]), c = (int64_t)floor(x / (double)MH[0]); return a >= 0 && a < MH[4] && b >= 0 && b < MH[5] && c >= 0 && c < MH[6] && MA[(a * MH[5] + b) * MH[6] + c]; }
static void brow_z(int64_t z, void *v) { (void)v; for (int64_t y = 0; y < N[1]; y++) { int64_t *r = BR[z * N[1] + y]; const int64_t b = (z * N[1] + y) * N[2]; r[0] = 0, r[1] = N[2]; if (!MB) continue; while (r[1] > 0 && !MB[b + r[1] - 1]) r[1]--; while (r[0] < r[1] && !MB[b + r[0]]) r[0]++; } }
static void mblock_z(int64_t z, void *v) { (void)v; for (int64_t y = 0; y < N[1]; y++) for (int64_t x = 0; x < N[2]; x++) { const int64_t b = (z * N[1] + y) * N[2] + x; MB[b] = FA[b] > 0 || inmask(FO[0] + FBV * ((double)z + .5), FO[1] + FBV * ((double)y + .5), FO[2] + FBV * ((double)x + .5)); } }
/* 3 blocks beyond the mask the field runs on as the mean of its neighbours, so that whoever reads it between blocks near the edge finds something */
static uint8_t *MO; static void medge_z(int64_t z, void *v)
{
    float *t = v; const int64_t st[3] = {N[1] * N[2], N[2], 1}; for (int64_t y = 0; y < N[1]; y++) for (int64_t x = 0; x < N[2]; x++) { const int64_t i = (z * N[1] + y) * N[2] + x, p[3] = {z, y, x}; if (MO[i]) continue; float s = 0; int n = 0; for (int k = 0; k < 3; k++) { if (p[k] && MO[i - st[k]]) s += X[i - st[k]], n++; if (p[k] + 1 < N[k] && MO[i + st[k]]) s += X[i + st[k]], n++; } if (n) t[i] = s / (float)n; }
}
static void medge(void)
{
    if (!MB) return; MO = xa((size_t)NC); memcpy(MO, MB, (size_t)NC); float *t = xa(4 * (size_t)NC); for (int r = 0; r < 3; r++) { for (int64_t i = 0; i < NC; i++) t[i] = -1e30f; pf(N[0], NC, medge_z, t); for (int64_t i = 0; i < NC; i++) if (t[i] != -1e30f) X[i] = t[i], MO[i] = 1; } free(t), free(MO);
}
/* uw loop's coarse field, in memory: BK as uw pair sums it (six doubles a block); the field, good until the next call */
static void bfill_z(int64_t z, void *v)
{
    const double *BK = v; const float full = (float)(FBV * FBV) / 64.f * (float)FBV / 14.f;
    for (int64_t i = z * N[1] * N[2]; i < (z + 1) * N[1] * N[2]; i++) { const double *B = BK + 6 * i; if (!(B[0] > .25)) { if (FA[i] != 0) FA[i] = FU[i] = FT_[i] = 0; for (int k = 0; k < 3; k++) if (FG[k][i] != 0) FG[k][i] = 0; continue; } const double m = B[1] / B[0]; const float s = (float)sqrt(fmax(B[2] / B[0] - m * m, 0)), w = fminf((float)B[0] / full, 1); FT_[i] = (float)m, FA[i] = w / (1 + 16 * s * s), FU[i] = w * .5f; for (int k = 0; k < 3; k++) FG[k][i] = (float)(FBV * B[3 + k] / B[0]); }
}
const float *uw_coarse_mem(const char *um, int bv, const int64_t bo[3], const int64_t bn[3], double *BK, float smooth); const float *uw_coarse_mem(const char *um, int bv, const int64_t bo[3], const int64_t bn[3], double *BK, float smooth)
{
    const double t0 = now(); IT = 6, HARD = 2, NCG = 40, LAM = smooth;
    if (!UM) {
        FILE *f = fopen(um, "r"); if (!f) fprintf(stderr, "uw loop: no %s\n", um), exit(1); UM = xa(24 * 100000); while (NU < 100000 && fscanf(f, "%lf %lf %lf", UM[NU], UM[NU] + 1, UM[NU] + 2) == 3) NU++; fclose(f);
        FBV = bv; for (int k = 0; k < 3; k++) FO[k] = (double)bo[k], N[k] = bn[k]; NC = N[0] * N[1] * N[2], SZ = xa(8 * (size_t)N[0]), EC = xa(8 * (size_t)N[0]), EN = xa(8 * (size_t)N[0]);
    }
    const size_t nb = 4 * (size_t)NC; free(X), FT_ = xa(nb), FA = xa(nb), FU = xa(nb), X = xa(nb), RH = xa(nb); for (int k = 0; k < 3; k++) FG[k] = xa(nb);   /* (all but the field itself goes again at the end: the strip's nodes need the room) */
    pf(N[0], NC, bfill_z, BK); if (MA) { if (!MB) MB = xa((size_t)NC); pf(N[0], NC, mblock_z, nullptr); } double mean[3] = {0}, wm = 0; int64_t in = 0, has = 0; for (int64_t i = 0; i < NC; i++) { in += IN(i), has += FA[i] > 0; for (int k = 0; k < 3; k++) mean[k] += (double)FU[i] * FG[k][i]; wm += FU[i]; }
    fcore(t0, mean, wm); double off[4] = {0}; for (int64_t i = 0; i < NC; i++) if (FA[i] > 0) { const float d = fabsf(X[i] - FT_[i]); off[0] += FA[i], off[1] += FA[i] * (d > .1f), off[2] += FA[i] * (d > .25f), off[3] += FA[i] * (d > .5f); } medge();
    printf("uw loop: field of %lld blocks, %.4f of them in the scroll, %.4f of those with a reading; the reading over .1 turn away on %.4f, .25 on %.4f, .5 on %.4f; %.1f s\n", (long long)NC, (double)in / (double)NC, (double)has / (double)in, off[1] / off[0], off[2] / off[0], off[3] / off[0], now() - t0), fflush(stdout); free(FT_), free(FA), free(FU), free(RH); for (int k = 0; k < 3; k++) free(FG[k]); return X;
}
int cmd_coarse(int argc, char **argv);
/* uw coarse A.blk OUT --umb FILE [--smooth 1] [--rounds 5] [--hard 2] [--cg 30]: a whole scroll's winding on blocks (uw pair --blocks), holes made whole; OUT.f32 with A's 64 bytes before it: turns at the blocks' middles */
int cmd_coarse(int argc, char **argv)
{
    const char *um = nullptr; IT = 6, HARD = 2, NCG = 40;
    for (int i = 4; i + 1 < argc; i += 2) { const char *k = argv[i], *v = argv[i + 1]; if (!strcmp(k, "--umb")) um = v; else if (!strcmp(k, "--smooth")) LAM = (float)atof(v); else if (!strcmp(k, "--rounds")) IT = atoi(v); else if (!strcmp(k, "--hard")) HARD = atoi(v); else if (!strcmp(k, "--cg")) NCG = atoi(v); else if (!strcmp(k, "--mask")) uw_mask(v); else return fprintf(stderr, "uw coarse: what is %s\n", k), 2; }
    FILE *f; if (argc < 4 || !um || !(f = fopen(um, "r"))) return fprintf(stderr, "usage: uw coarse A.blk OUT --umb FILE ... (uwfield.c)\n"), 2;
    UM = xa(24 * 100000); while (NU < 100000 && fscanf(f, "%lf %lf %lf", UM[NU], UM[NU] + 1, UM[NU] + 2) == 3) NU++; fclose(f); const double t0 = now(); int64_t h[8]; if (!(f = fopen(argv[2], "rb")) || fread(h, 8, 8, f) != 8) return fprintf(stderr, "uw coarse: cannot read %s\n", argv[2]), 1;
    FBV = (int)h[0]; for (int k = 0; k < 3; k++) FO[k] = (double)h[1 + k], N[k] = h[4 + k]; NC = N[0] * N[1] * N[2]; const size_t nb = 4 * (size_t)NC; FT_ = xa(nb), FA = xa(nb), FU = xa(nb), X = xa(nb), RH = xa(nb); for (int k = 0; k < 3; k++) FG[k] = xa(nb); SZ = xa(8 * (size_t)N[0]), EC = xa(8 * (size_t)N[0]), EN = xa(8 * (size_t)N[0]);
    double mean[3] = {0}, wm = 0, torn = 0, all = 0; const float full = (float)(FBV * FBV) / 64.f * (float)FBV / 14.f; float *q = xa(24 * (size_t)N[2]);   /* what a block full of sheets 14 voxels apart holds */
    for (int64_t i = 0; i < NC; i += N[2]) { if (fread(q, 24, (size_t)N[2], f) != (size_t)N[2]) return fprintf(stderr, "uw coarse: %s is short\n", argv[2]), 1; for (int64_t x = 0; x < N[2]; x++) { const float *b = q + 6 * x; if (b[0] <= 0) continue; const int64_t j = i + x; const float w = fminf(b[0] / full, 1), sure = 1 / (1 + 16 * b[2] * b[2]); all += w, torn += w * (b[2] > .5f); FT_[j] = b[1], FA[j] = w * sure, FU[j] = w * .5f; for (int k = 0; k < 3; k++) FG[k][j] = b[3 + k], mean[k] += FU[j] * b[3 + k]; wm += FU[j]; } }
    fclose(f), free(q); printf("uw coarse: %lld x %lld x %lld blocks of %d voxels; in %.4f of the reading a block does not agree with itself (over half a turn)\n", (long long)N[0], (long long)N[1], (long long)N[2], FBV, torn / all), fflush(stdout);
    if (MA) MB = xa((size_t)NC), pf(N[0], NC, mblock_z, nullptr);
    fcore(t0, mean, wm); double off[4] = {0}; for (int64_t i = 0; i < NC; i++) if (FA[i] > 0) { const float d = fabsf(X[i] - FT_[i]); off[0] += FA[i], off[1] += FA[i] * (d > .1f), off[2] += FA[i] * (d > .25f), off[3] += FA[i] * (d > .5f); } medge();
    char p[900]; snprintf(p, sizeof p, "%s.f32", argv[3]); f = uw_new(p, "wb"); fwrite(h, 8, 8, f); for (int64_t z = 0; z < N[0]; z++) fwrite(X + z * N[1] * N[2], 4, (size_t)(N[1] * N[2]), f); uw_end(f, p);
    printf("uw coarse: %s: the reading over .1 turn away on %.4f, .25 on %.4f, .5 on %.4f; %.1f s in all\n", p, off[1] / off[0], off[2] / off[0], off[3] / off[0], now() - t0); return 0;
}
int cmd_fill(int argc, char **argv);
/* the last planes of the slab before, in this one's box (uwdense.c), and how many of the first planes are held to them where the strip says nothing: kind HELD until uw pack gives them their own again */
extern const int32_t *uw_tw; extern const uint8_t *uw_tk; extern int64_t uw_tn; static int HOLD;
static void fhold_z(int64_t z, void *v) { (void)v; if (z >= HOLD || z >= uw_tn) return; const int64_t P = FD[1] * FD[2]; int32_t *w = FW + z * P; uint8_t *k = FK + z * P; int64_t n = 0; for (int64_t i = 0; i < P; i++) if (w[i] == INT32_MIN && uw_tw[z * P + i] != INT32_MIN) w[i] = uw_tw[z * P + i], k[i] = HELD, n++; atomic_fetch_add(&FC[6], n); }
/* what the slab before says by the sheet itself holds here too, and is as good as read for the rest of that sheet */
static void fsheet_z(int64_t z, void *v) { (void)v; if (z >= HOLD || z >= uw_tn) return; const int64_t P = FD[1] * FD[2]; int64_t n = 0; for (int64_t i = 0; i < P; i++) if (FW[z * P + i] == INT32_MIN && (uw_tk[z * P + i] & 15) == 7) FW[z * P + i] = uw_tw[z * P + i], n++; atomic_fetch_add(&FC[6], n); }
static void fseven_z(int64_t z, void *v) { (void)v; if (z >= HOLD || z >= uw_tn) return; const int64_t P = FD[1] * FD[2]; for (int64_t i = 0; i < P; i++) if (!FK[z * P + i] && (uw_tk[z * P + i] & 15) == 7 && FW[z * P + i] == uw_tw[z * P + i]) FK[z * P + i] = 7; }
/* at the very core the sheets are knotted, and what they say of one another is not sure (PHerc0139: beside agreeing ends a tenth is off there, elsewhere a fiftieth): the winding stays, but as kind 4 */
enum { CORE = 100 };   /* cells */
static void fcore_z(int64_t z, void *v)
{
    (void)v; double cy, cx; axis(FO[0] + 2. * (double)z + .5, &cy, &cx); cy = (cy - FO[1] - .5) / 2, cx = (cx - FO[2] - .5) / 2; int64_t n = 0; for (int64_t y = (int64_t)fmax(0, cy - CORE); y < FD[1] && (double)y < cy + CORE; y++) for (int64_t x = (int64_t)fmax(0, cx - CORE); x < FD[2] && (double)x < cx + CORE; x++) { uint8_t *k = FK + (z * FD[1] + y) * FD[2] + x; if ((*k & 15) == 7 && hypot((double)y - cy, (double)x - cx) < CORE) *k = (uint8_t)((*k & 0xf0) | 4), n++; }
    atomic_fetch_add(&FQ[3], n);
}
extern bool uw_hand; extern int32_t *uw_w; extern uint8_t *uw_k; extern int8_t *uw_p; const uint8_t *uw_sheet[2]; int64_t uw_sheeto[2][3], uw_sheetn[2][3];   /* a slab's papyrus, for uw_along */
int cmd_fill(int argc, char **argv)
{
    long long a, b, c, hr = 0, hn = 0, hs = 1; const char *um = nullptr, *ph = nullptr, *co = nullptr; int rise = 0, along = 0; IT = 5, HARD = 2, NCG = 30;
    for (int i = 4; i + 1 < argc; i += 2) {
        const char *k = argv[i], *v = argv[i + 1];
        if (!strcmp(k, "--org") && sscanf(v, "%lld,%lld,%lld", &a, &b, &c) == 3) FO[0] = (double)a, FO[1] = (double)b, FO[2] = (double)c;
        else if (!strcmp(k, "--dim") && sscanf(v, "%lld,%lld,%lld", &a, &b, &c) == 3) FD[0] = a / 2, FD[1] = b / 2, FD[2] = c / 2;
        else if (!strcmp(k, "--phase")) ph = v; else if (!strcmp(k, "--sense")) FSN = atoi(v); else if (!strcmp(k, "--coarse")) co = v; else if (!strcmp(k, "--rise")) rise = atoi(v); else if (!strcmp(k, "--along")) along = atoi(v); else if (!strcmp(k, "--mask")) { if (!MA) uw_mask(v); } else if (!strcmp(k, "--hold")) HOLD = atoi(v);
        else if (!strcmp(k, "--umb")) um = v; else if (!strcmp(k, "--smooth")) LAM = (float)atof(v); else if (!strcmp(k, "--rounds")) IT = atoi(v); else if (!strcmp(k, "--hard")) HARD = atoi(v); else if (!strcmp(k, "--cg")) NCG = atoi(v);
        else if (!strcmp(k, "--hide") && sscanf(v, "%lld,%lld,%lld", &hr, &hn, &hs) >= 2) ; else return fprintf(stderr, "uw fill: what is %s %s\n", k, v), 2;
    }
    FILE *f; if (argc < 4 || !um || FD[0] < 1 || !(f = fopen(um, "r"))) return fprintf(stderr, "usage: uw fill A.w.i32 OUT --org Z,Y,X --dim NZ,NY,NX --umb FILE ... (uwfield.c)\n"), 2;
    free(UM), UM = xa(24 * 100000), NU = 0; while (NU < 100000 && fscanf(f, "%lf %lf %lf", UM[NU], UM[NU] + 1, UM[NU] + 2) == 3) NU++; fclose(f); for (int i = 0; i < 8; i++) FC[i] = 0;
    double t0 = now(); const int64_t P = FD[1] * FD[2], M = FD[0] * P; FW = uw_hand ? uw_w : xa(4 * (size_t)M), FK = xa((size_t)M);
    if (uw_hand) goto there; if (!(f = fopen(argv[2], "rb"))) return fprintf(stderr, "uw fill: no %s\n", argv[2]), 1;
    for (int64_t z = 0; z < FD[0]; z++) if (fread(FW + z * P, 4, (size_t)P, f) != (size_t)P) return fprintf(stderr, "uw fill: %s is too short\n", argv[2]), 1;
    fclose(f); { char p[900]; snprintf(p, sizeof p, "%s", argv[2]); char *e = strstr(p, ".w.i32"); if (e) { memcpy(e, ".giv", 5); if ((f = fopen(p, "rb"))) { fseeko(f, 0, SEEK_END), uw_gfills = ftello(f) / 8, rewind(f); uw_gfill = xa(8 * (size_t)uw_gfills); if (fread(uw_gfill, 8, (size_t)uw_gfills, f) != (size_t)uw_gfills) return fprintf(stderr, "uw fill: %s is short\n", p), 1; fclose(f); for (int64_t i = 0; i < uw_gfills; i++) if (uw_gfill[i] < 0 || uw_gfill[i] >= M) return fprintf(stderr, "uw fill: %s belongs to another box\n", p), 1; } } }
there:
    if (uw_hand && ph) FP = uw_p; else if (ph && !strstr(ph, ".i8")) { const int64_t o[3] = {(int64_t)FO[0], (int64_t)FO[1], (int64_t)FO[2]}; FP = uw_phase(ph, o, FD); if (along) uw_sheet[0] = uw_papyrus(ph, o, uw_sheeto[0], uw_sheetn[0]); }
    else if (ph) { FP = xa((size_t)M); if (!(f = fopen(ph, "rb"))) return fprintf(stderr, "uw fill: no %s\n", ph), 1; for (int64_t z = 0; z < FD[0]; z++) if (fread(FP + z * P, 1, (size_t)P, f) != (size_t)P) return fprintf(stderr, "uw fill: %s is too short\n", ph), 1; fclose(f); }
    if (co && !FCO) { if (!(f = fopen(co, "rb")) || fread(FCH, 8, 8, f) != 8) return fprintf(stderr, "uw fill: no %s\n", co), 1; const size_t m = (size_t)(FCH[5] * FCH[6]); FCO = xa(4 * m * (size_t)FCH[4]); for (int64_t z = 0; z < FCH[4]; z++) if (fread(FCO + (size_t)z * m, 4, m, f) != m) return fprintf(stderr, "uw fill: %s is too short\n", co), 1; fclose(f); }
    /* what is kept back */
    const int64_t S = 2 * hr + 1; int32_t *H = xa(4 * (size_t)(hn * S * S * S) + 4); int64_t (*hc)[3] = xa(24 * (size_t)hn + 24); uint64_t rs = 0x9e3779b97f4a7c15ull * (uint64_t)(hs + 1);
    for (int64_t h = 0; h < hn; h++) for (int tries = 0; tries < 1000000; tries++) {
        int64_t *q = hc[h]; for (int k = 0; k < 3; k++) { rs ^= rs << 13, rs ^= rs >> 7, rs ^= rs << 17; q[k] = FD[k] > S ? hr + (int64_t)(rs % (uint64_t)(FD[k] - S + 1)) : 0; }
        if (FW[(q[0] * FD[1] + q[1]) * FD[2] + q[2]] != INT32_MIN) break;
    }
    #define BALL(...) for (int64_t h = 0; h < hn; h++) for (int64_t z = -hr; z <= hr; z++) for (int64_t y = -hr; y <= hr; y++) for (int64_t x = -hr; x <= hr; x++) if (z * z + y * y + x * x <= hr * hr) { int32_t *t = H + (((h * S) + z + hr) * S + y + hr) * S + x + hr, *w = FW + ((hc[h][0] + z) * FD[1] + hc[h][1] + y) * FD[2] + hc[h][2] + x; __VA_ARGS__; }
    BALL(*t = *w) BALL(*w = INT32_MIN)
    for (int k = 0; k < 3; k++) N[k] = (FD[k] + C - 1) / C;
    NC = N[0] * N[1] * N[2]; const size_t nb = 4 * (size_t)NC; FT_ = xa(nb), FA = xa(nb), FU = xa(nb), X = xa(nb), RH = xa(nb); for (int k = 0; k < 3; k++) FG[k] = xa(nb);
    SZ = xa(8 * (size_t)N[0]), EC = xa(8 * (size_t)N[0]), EN = xa(8 * (size_t)N[0]);
    if (along) {   /* papyrus between and beside read cells: by its own sheet, before anything is filled */
        if (HOLD && uw_tw) pf(FD[0], M, fsheet_z, nullptr), FC[6] = 0; uwalong a = {.w = FW, .k = FK, .phase = FP, .sense = (float)FSN, .rounds = along > 1 ? along : 6, .steps = 40, .axis = axis}; for (int k = 0; k < 3; k++) a.n[k] = FD[k], a.o[k] = FO[k]; bool any = false; for (int q = 0; q < 2; q++) { a.pap[q] = uw_sheet[q]; any |= uw_sheet[q] != nullptr; for (int k = 0; k < 3; k++) a.at[q][k] = uw_sheeto[q][k], a.pn[q][k] = uw_sheetn[q][k]; }
        if (!any) return fprintf(stderr, "uw fill: --along needs a slab's papyrus (--phase DIR)\n"), 1; uw_along(&a); if (HOLD && uw_tw) pf(FD[0], M, fseven_z, nullptr);
    }
    if (MA) MB = xa((size_t)NC), pf(N[0], NC, mblock_z, nullptr); for (int64_t i = 0; i < uw_gfills; i++) { const int64_t c = uw_gfill[i], z = c / P, y = c / FD[2] % FD[1], x = c % FD[2]; if (FW[c] == INT32_MIN) continue; FK[c] = GIV; if (MB) MB[(z / C * N[1] + y / C) * N[2] + x / C] = 1; } BR = xa(sizeof *BR * (size_t)(N[0] * N[1])), pf(N[0], NC, brow_z, nullptr); if (HOLD && uw_tw) pf(FD[0], M, fhold_z, nullptr), printf("uw fill: %lld cells of the first %d planes held to the slab before\n", (long long)FC[6], HOLD), FC[6] = 0;
    for (int pass = 0; pass < (ph ? 3 : 1); pass++) {
        if (pass) { FC[0] = FC[3] = 0; pf(FD[0], M, fsnap_z, nullptr); printf("uw fill: v3's phase on %.4f of all cells, open to it and in the scroll, taken on %.4f of those; %.1f s\n", (double)FC[0] / (double)M, (double)FC[3] / (double)(FC[0] + 1), now() - t0); FC[0] = FC[3] = 0; }
        pf(N[0], NC, fblock_z, nullptr); int64_t has = 0; double mean[3] = {0}, wm = 0; for (int64_t i = 0; i < NC; i++) { has += FA[i] > 0, wm += FU[i]; for (int k = 0; k < 3; k++) mean[k] += (double)FU[i] * FG[k][i]; }
        printf("uw fill: %lld x %lld x %lld blocks of 8 voxels, %.4f with a reading; a block outwards %.3f turns, round %.3f, up %.3f; %.1f s\n", (long long)N[0], (long long)N[1], (long long)N[2], (double)has / (double)NC, mean[1] / wm, mean[2] / wm, mean[0] / wm, now() - t0), fflush(stdout);
        if (co) pf(N[0], NC, fcoarse_z, nullptr);
        fcore(t0, mean, wm), medge();
    }
    #define TICK(s) do { if (getenv("UW_TIME")) printf("uw fill: %s: %.1f s\n", s, now() - t0), fflush(stdout); } while (0)
    TICK("solved"); pf(FD[0], M, frest_z, nullptr); TICK("what is left over"); fnear(); TICK("where"); for (int s = 0; s < 16; s++) { int col = s & 1; pf(FD[0], M, ffade_z, &col); } TICK("faded"); free(FR); pf(FD[0], M, fsum_z, nullptr); if (!rise) pf(FD[0], M, fback_z, nullptr);
    const double Mi = (double)(M - FC[0]); printf("uw fill: %.4f of the box in the scroll; of those cells %.4f read, %.4f filled, %.5f read otherwise; %.1f s\n", Mi / (double)M, (double)FC[1] / Mi, (double)FC[2] / Mi, (double)FC[3] / Mi, now() - t0); if (!rise) printf("uw fill: falls outwards: %.5f of the read, %.5f of the filled\n", (double)FC[5] / (double)(FC[4] + 1), (double)FC[7] / (double)(FC[6] + 1));
    if (rise) frise(t0, rise);
    if (along) FQ[3] = 0, pf(FD[0], M, fcore_z, nullptr), printf("uw fill: %lld cells by their sheet within %d of the centre line: not sure, kind 4\n", (long long)FQ[3], CORE);
    int64_t gf = 0; for (int64_t i = 0; i < uw_gfills; i++) { uint8_t *k = FK + uw_gfill[i]; if ((*k & 15) == GIV) *k &= 0x60, gf += (*k & 32) > 0; } if (uw_gfills) printf("uw fill: %lld cells of given patches, as they were given; about %.5f of them the winding falls outwards all the same\n", (long long)uw_gfills, (double)gf / (double)uw_gfills);
    if (hn) {
        int64_t k[4] = {0}, ks[4] = {0}, bad = 0, h0 = -1, in = 0, out = 0; const int lim[3] = {6554, 16384, 32768};
        #define ENDB if (h0 >= 0 && 2 * out > in) bad++;
        BALL(if (h != h0) { ENDB h0 = h, in = out = 0; } if (*t != INT32_MIN) { const int64_t d = llabs((int64_t)*w - *t); k[3]++, in++, out += d > 32768; const bool sh = (FK[w - FW] & 15) == 7; ks[3] += sh; for (int q = 0; q < 3; q++) k[q] += d < lim[q], ks[q] += sh && d < lim[q]; }) ENDB
        printf("uw fill: kept back, %lld balls %lld voxels across: %lld cells, %.4f foretold within .1 turn, %.4f within .25, %.4f within .5; %lld balls mostly over half a turn off\n", hn, 4 * hr, (long long)k[3], (double)k[0] / (double)k[3], (double)k[1] / (double)k[3], (double)k[2] / (double)k[3], (long long)bad);
        if (ks[3]) printf("uw fill: of these by their sheet %lld cells, %.4f within .1 turn, %.4f within .25, %.4f within .5\n", (long long)ks[3], (double)ks[0] / (double)ks[3], (double)ks[1] / (double)ks[3], (double)ks[2] / (double)ks[3]);
    }
    if (uw_hand) { uw_k = FK; free(MB), MB = nullptr, free(BR), free(FP), free(FS), free(FT_), free(FA), free(FU), free(X), X = nullptr, free(RH), free(SZ), free(EC), free(EN), free(H), free(hc); for (int k = 0; k < 3; k++) free(FG[k]); printf("uw fill: %.1f s in all\n", now() - t0); return 0; }
    if ((f = fopen(argv[2], "rb"))) {   /* how far that moved what was read */
        int32_t *q = xa(4 * (size_t)P); int64_t n[4] = {0}; for (int64_t z = 0; z < FD[0] && fread(q, 4, (size_t)P, f) == (size_t)P; z++) for (int64_t i = 0; i < P; i++) if (q[i] != INT32_MIN) { const int64_t d = llabs((int64_t)q[i] - FW[z * P + i]); n[0]++, n[1] += d > 6554, n[2] += d > 16384, n[3] += d > 32768; } fclose(f), free(q);
        printf("uw fill: what the strip said is over .1 turn away on %.4f, .25 on %.4f, .5 on %.4f\n", (double)n[1] / (double)n[0], (double)n[2] / (double)n[0], (double)n[3] / (double)n[0]);
    }
    char p[900]; snprintf(p, sizeof p, "%s.w.i32", argv[3]); f = uw_new(p, "wb"); for (int64_t z = 0; z < FD[0]; z++) fwrite(FW + z * P, 4, (size_t)P, f); uw_end(f, p);
    snprintf(p, sizeof p, "%s.k.u8", argv[3]); f = uw_new(p, "wb"); for (int64_t z = 0; z < FD[0]; z++) fwrite(FK + z * P, 1, (size_t)P, f); uw_end(f, p); printf("uw fill: %s: %.1f s in all\n", argv[3], now() - t0); return 0;
}
