/* uw vote OUTPREFIX NZ NY NX PASS... [--org Z,Y,X] [--umb FILE --sense -1] [--lam .2] [--vote .1] [--wmin .4] [--sweeps 3] [--chunk 128] [--sect 128,32,8 [--all 1]] [--keep 1|2] [--ct RAW.u8 --evid 1] [--hold FILE,W]
   one winding field from the tiles of several passes: docs/wsm.md, "Eight passes and a vote" (tools/bench/vvote.py is the same method for a small box).
   NZ NY NX: the box, scan voxels, at --org of the scan. PASS: DIR,SIDE,STEP,Z,Y,X: `wsm tiles` DIR with tiles of SIDE voxels of STEP scan voxels each; the pass's own box begins at Z,Y,X (scan voxels, in this box's frame).
   1. On every 4th cell: signs along the surest links of the first pass, then all tiles, sign, offset and worth, against the others' common phase (--sweeps).
   2. In chunks: the common phase on all cells of 2 voxels, patches of sheet (one block of 16 cells, one unbroken count), links between neighbours, and what number each tile gives each patch.
   3. The least cut (uw solve) over patches and tiles: --lam: a link to the next sheet against one along a sheet; --vote / passes: a cell of a tile's count.
   --keep 1: the graph, the first and the solved numbers and the cells' patches stay (PRE.g, .s, .n, .lab.u8, .labt), for another solve without the tiles (tools/bench/p3/repaint.py).
   --sect: a slab is too large for one cut on one core: first sectors of angle about the centre line, solved in parallel (uw solve), then all at once unless --all 0. Not with --hold.
   --hold FILE,W: one more voter, one number for the whole box: another field's whole numbers on the cells (int16, INT16_MIN none; tools/bench/holdfile.py), W a cell. What leaves them
   pays by its size and gains by its border, so only large parts are held.
   --umb: the box holds whole turns: the count is cut open behind the centre line (z y x a line, scan voxels; at the angle pi) and grows by --sense across the cut, so going round closes.
   OUTPREFIX.num.i16 (INT16_MIN: none), .phi.i8 (turns x 254), .coh.u8, .conf.u8 (the share of the votes a cell's number has): the field is num + phi. OUTPREFIX.tsv: a tile's pass, idx, sign, offset, worth, kept. */
#include <dirent.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "uwout.h"
#include "uwpar.h"
#include "../../src/wsmtile.h"

int cmd_solve(int argc, char **argv);
int cmd_vote(int argc, char **argv);
typedef struct { char f[600]; double q[3], r, off, worth, out, zb; int h, pass, g[3], a[3], n, sg, keep, across; long long id; float *P, *W; int l[3], m[3]; } vt;   /* q, a, n: in cells of 2 voxels; P, W: the phase and the weight on every 4th cell, l the first of these, m how many */
typedef struct { int32_t a, b, k; float w; } lnk;
typedef struct { lnk *l, *v; int64_t nl, nv, cl, cv; int np; uint8_t *f[3]; int8_t *s[3]; } chk;
static vt *T;
static int NT_, NP_, N[3], CH, SENSE, NC[3], HASU;
static double ORG[3], (*UMB)[3];
static int NU;
static const char *CTF;   /* --ct: the box's scan, raw u8, for --evid */
static float EVID = 1;
enum { NXT = 32 };
static float LAM, VOTE, WMIN;
static double MED[64];
static int8_t *PHI;
static uint8_t *COH;
static int32_t *LAB;
static chk *C;
static int64_t *BASE;
static void *xa(size_t n) { void *p = calloc(n ? n : 1, 1); if (!p) fprintf(stderr, "uw vote: no memory for %.2f GB\n", (double)n / 1e9), exit(1); return uw_got(p, n); }
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec; }
static double wr(double d) { return d - rint(d); }
static void centre(double z, double *cy, double *cx)   /* in cells of the box */
{
    const double s = z * 2 + ORG[0];
    int i = 0;
    while (i + 2 < NU && UMB[i + 1][0] < s) i++;
    const double e = fmin(fmax((s - UMB[i][0]) / (UMB[i + 1][0] - UMB[i][0]), 0), 1);
    *cy = (UMB[i][1] + e * (UMB[i + 1][1] - UMB[i][1]) - ORG[1]) / 2, *cx = (UMB[i][2] + e * (UMB[i + 1][2] - UMB[i][2]) - ORG[2]) / 2;
}
/* a cell's place round the centre line, 4096 a turn, by its middle, as the cut goes: 2048 and over above it (y < cy), under 2048 below, whatever the rounding */
static int place(int z, int y, int x)
{
    double cy, cx;
    centre(z + .5, &cy, &cx);
    const double a = atan2(y + .5 - cy, x + .5 - cx) / (2 * M_PI);
    const int p = (int)((a - floor(a)) * 4096) & 4095;
    return x + .5 >= cx ? p : y + .5 < cy ? (p < 2048 ? 2048 : p) : p > 2047 ? 2047 : p;
}
/* a tile on the box's own cells: turns, band, papyrus */
static void load(const vt *t, float *p, uint8_t *b, uint8_t *m)
{
    const size_t H = (size_t)t->h, H3 = H * H * H, n = (size_t)t->n;
    int16_t *q = xa(2 * H3);
    uint8_t *u = xa(2 * H3);
    if (wt_read(t->f, H, q, u, u + H3)) fprintf(stderr, "uw vote: cannot read %s\n", t->f), exit(1);
    if (n == H) { for (size_t i = 0; i < H3; i++) p[i] = (float)q[i] / 2048, m[i] = u[H3 + i] > 0; if (b) memcpy(b, u, H3); }
    else {
        int *i0 = xa(3 * n * 4), *in = xa(3 * n * 4);
        float *e = xa(3 * n * 4);
        for (size_t c = 0; c < 3; c++) for (size_t i = 0; i < n; i++) {
            const double g = ((double)i + t->a[c] + .5 - t->q[c]) / t->r - .5;
            const int k = (int)fmin(fmax(floor(g), 0), (double)H - 2);
            i0[c * n + i] = k, e[c * n + i] = (float)fmin(fmax(g - k, 0), 1), in[c * n + i] = (int)fmin(fmax(rint(g), 0), (double)H - 1);
        }
        for (size_t z = 0, i = 0; z < n; z++) for (size_t y = 0; y < n; y++) for (size_t x = 0; x < n; x++, i++) {
            const size_t j = ((size_t)i0[z] * H + (size_t)i0[n + y]) * H + (size_t)i0[2 * n + x], k = ((size_t)in[z] * H + (size_t)in[n + y]) * H + (size_t)in[2 * n + x];
            const float ez = e[z], ey = e[n + y], ex = e[2 * n + x];
            float s = 0;
            for (size_t c = 0; c < 8; c++) s += (float)q[j + (c >> 2) * H * H + (c >> 1 & 1) * H + (c & 1)] * (c >> 2 ? ez : 1 - ez) * (c >> 1 & 1 ? ey : 1 - ey) * (c & 1 ? ex : 1 - ex);
            p[i] = s / 2048, m[i] = u[H3 + k] > 0;
            if (b) b[i] = u[k];
        }
        free(i0), free(in), free(e);
    }
    free(q), free(u);
}
static float *window(int n)
{
    float *w = xa(4 * (size_t)n);
    for (int i = 0; i < n; i++) w[i] = fminf(fminf((float)i + .5f, (float)(n - i) - .5f) / (.2f * (float)n), 1);
    return w;
}
/* its band's place on the turn, how plainly its phase rises outwards, and every 4th cell */
static void look(int64_t k, void *a)
{
    vt *t = T + k;
    (void)a;
    const size_t n = (size_t)t->n, n3 = n * n * n;
    float *p = xa(4 * n3), *w = window(t->n);
    uint8_t *b = xa(n3), *m = xa(n3);
    load(t, p, b, m);
    double zr = 0, zi = 0, g[3] = {0}, ga = 0;
    for (size_t i = 0; i < n3; i++) if (m[i] && b[i]) { const double e = 2 * M_PI * p[i]; zr += b[i] * cos(e), zi += b[i] * sin(e); }
    const size_t st[3] = {4 * n * n, 4 * n, 4};
    for (size_t z = 0; z < n; z += 4) for (size_t y = 0; y < n; y += 4) for (size_t x = 0; x < n; x += 4) {
        const size_t c[3] = {z, y, x}, i = (z * n + y) * n + x;
        for (int d = 0; d < 3; d++) if (c[d] + 4 < n) { const double e = wr(p[i + st[d]] - p[i]); g[d] += e, ga += fabs(e); }
    }
    double cy, cx;
    centre(t->q[0] + t->h * t->r / 2, &cy, &cx);
    const double uy = t->q[1] + t->h * t->r / 2 - cy, ux = t->q[2] + t->h * t->r / 2 - cx, L = sqrt(uy * uy + ux * ux) + 1e-9;
    t->zb = -atan2(zi, zr) / (2 * M_PI), t->out = (g[1] * uy + g[2] * ux) / L / (ga + 1e-9);
    t->across = HASU && t->a[2] < cx && t->a[1] < cy + 1 && t->a[1] + t->n > cy - 1 ? t->a[2] + t->n > cx ? 2 : 1 : 0;
    for (int d = 0; d < 3; d++) { const int lo = t->a[d] > 0 ? t->a[d] : 0, hi = t->a[d] + t->n < N[d] ? t->a[d] + t->n : N[d]; t->l[d] = (lo + 2) / 4, t->m[d] = 0; while ((t->l[d] + t->m[d]) * 4 + 1 < hi) t->m[d]++; if ((t->l[d]) * 4 + 1 < lo) t->l[d]++, t->m[d]--; if (t->m[d] < 0) t->m[d] = 0; }
    const size_t mm = (size_t)t->m[0] * (size_t)t->m[1] * (size_t)t->m[2];
    t->P = xa(4 * mm), t->W = xa(4 * mm);
    for (int z = 0, i = 0; z < t->m[0]; z++) for (int y = 0; y < t->m[1]; y++) for (int x = 0; x < t->m[2]; x++, i++) {
        const int c[3] = {(t->l[0] + z) * 4 + 1 - t->a[0], (t->l[1] + y) * 4 + 1 - t->a[1], (t->l[2] + x) * 4 + 1 - t->a[2]};
        const size_t j = ((size_t)c[0] * n + (size_t)c[1]) * n + (size_t)c[2];
        t->P[i] = p[j], t->W[i] = m[j] ? w[c[0]] * w[c[1]] * w[c[2]] + 1e-3f : 0;
    }
    free(p), free(w), free(b), free(m);
}
static int M4[3];
static float (*PSI)[2];
#define EACH(t) for (int z_ = 0, i = 0; z_ < (t)->m[0]; z_++) for (int y_ = 0; y_ < (t)->m[1]; y_++) for (int64_t x_ = 0, j = (((int64_t)(t)->l[0] + z_) * M4[1] + (t)->l[1] + y_) * M4[2] + (t)->l[2]; x_ < (t)->m[2]; x_++, i++, j++)
static void put(const vt *t, double w) { EACH(t) if (t->W[i] > 0) { const double e = 2 * M_PI * (t->sg * (double)t->P[i] + t->off); PSI[j][0] += (float)(w * t->W[i] * cos(e)), PSI[j][1] += (float)(w * t->W[i] * sin(e)); } }
/* two tiles on their common cells: same sign or opposite */
static double pairw(const vt *a, const vt *b, int *s)
{
    int lo[3], hi[3];
    for (int d = 0; d < 3; d++) { lo[d] = a->l[d] > b->l[d] ? a->l[d] : b->l[d], hi[d] = a->l[d] + a->m[d] < b->l[d] + b->m[d] ? a->l[d] + a->m[d] : b->l[d] + b->m[d]; if (hi[d] <= lo[d]) return 0; }
    double S[2] = {0}, D[2] = {0}, n = 0;
    for (int z = lo[0]; z < hi[0]; z++) for (int y = lo[1]; y < hi[1]; y++) for (int x = lo[2]; x < hi[2]; x++) {
        const int i = ((z - a->l[0]) * a->m[1] + y - a->l[1]) * a->m[2] + x - a->l[2], j = ((z - b->l[0]) * b->m[1] + y - b->l[1]) * b->m[2] + x - b->l[2];
        if (!(a->W[i] > 0 && b->W[j] > 0)) continue;
        const double e = 2 * M_PI * (a->P[i] - b->P[j]), f = 2 * M_PI * (a->P[i] + b->P[j]);
        S[0] += cos(e), S[1] += sin(e), D[0] += cos(f), D[1] += sin(f), n++;
    }
    if (n < 25) return 0;
    const double u = hypot(S[0], S[1]) / n, v = hypot(D[0], D[1]) / n;
    *s = u > v ? 1 : -1;
    return fabs(u - v) * sqrt(8 * n) + 1e-9;
}
static int bylnk(const void *a, const void *b) { const lnk *x = a, *y = b; return x->a != y->a ? (x->a < y->a ? -1 : 1) : x->b != y->b ? (x->b < y->b ? -1 : 1) : (x->k > y->k) - (x->k < y->k); }
static int heavy(const void *a, const void *b) { const float x = ((const lnk *)a)->w, y = ((const lnk *)b)->w; return (x < y) - (x > y); }
static int64_t merge(lnk *l, int64_t n)
{
    qsort(l, (size_t)n, sizeof *l, bylnk);
    int64_t m = 0;
    for (int64_t i = 0; i < n; i++) if (m && !bylnk(&l[m - 1], &l[i])) l[m - 1].w += l[i].w; else l[m++] = l[i];
    return m;
}
static void add(lnk **l, int64_t *n, int64_t *cap, lnk e) { if (*n == *cap) { *cap = *cap ? 2 * *cap : 4096; if (!(*l = realloc(*l, (size_t)*cap * sizeof e))) fprintf(stderr, "uw vote: no memory\n"), exit(1); } (*l)[(*n)++] = e; }
/* a list that is done gives back what it no longer needs: before its merging it is hundreds of times as long, and 1,300 chunks of a large slab held 16 GB so (PHerc0800, 28 December 2026: killed at 64 GB) */
static void fit(lnk **l, int64_t n, int64_t *cap) { if (*cap <= n) return; lnk *p = xa(sizeof *p * (size_t)n); if (n) memcpy(p, *l, sizeof *p * (size_t)n); free(*l), *l = p, *cap = n; }
/* a spanning forest over the heaviest links: x[b] = x[a] + k along it (mul: x[b] = x[a] * k); comp: the parts */
static void forest(int n, lnk *l, int64_t m, int *x, int *comp, int mul)
{
    qsort(l, (size_t)m, sizeof *l, heavy);
    int *up = xa(4 * (size_t)n), *head = xa(4 * (size_t)n), *nx = xa(8 * (size_t)n), *to = xa(8 * (size_t)n), *kk = xa(8 * (size_t)n), *st = xa(4 * (size_t)n), e = 0;
    for (int i = 0; i < n; i++) up[i] = i, head[i] = -1, comp[i] = -1;
    for (int64_t i = 0; i < m; i++) {
        int a = l[i].a, b = l[i].b;
        while (up[a] != a) a = up[a] = up[up[a]];
        while (up[b] != b) b = up[b] = up[up[b]];
        if (a == b) continue;
        up[a] = b;
        to[e] = l[i].b, kk[e] = l[i].k, nx[e] = head[l[i].a], head[l[i].a] = e++, to[e] = l[i].a, kk[e] = mul ? l[i].k : -l[i].k, nx[e] = head[l[i].b], head[l[i].b] = e++;
    }
    for (int r = 0; r < n; r++) if (comp[r] < 0) {
        int s = 0;
        st[s++] = r, comp[r] = r, x[r] = mul;
        while (s) { const int a = st[--s]; for (int i = head[a]; i >= 0; i = nx[i]) if (comp[to[i]] < 0) comp[to[i]] = r, x[to[i]] = mul ? x[a] * kk[i] : x[a] + kk[i], st[s++] = to[i]; }
    }
    free(up), free(head), free(nx), free(to), free(kk), free(st);
}
static int find(int *u, int i) { while (u[i] != i) i = u[i] = u[u[i]]; return i; }
static void chunk(int64_t q, void *arg)
{
    (void)arg;
    chk *c = C + q;
    const int o[3] = {(int)(q / NC[2] / NC[1]) * CH, (int)(q / NC[2] % NC[1]) * CH, (int)(q % NC[2]) * CH};
    int n[3], e[3];
    for (int d = 0; d < 3; d++) n[d] = N[d] - o[d] < CH ? N[d] - o[d] : CH, e[d] = o[d] + n[d] < N[d] ? n[d] + 1 : n[d];   /* one cell more, for the links */
    const size_t E3 = (size_t)e[0] * (size_t)e[1] * (size_t)e[2];
    const int64_t sd[3] = {(int64_t)e[1] * e[2], e[2], 1};
    float *R = xa(8 * E3), *wt = xa(4 * E3), *st = xa(12 * E3);
    int any = 0;
    for (int k = 0; k < NT_; k++) {
        const vt *t = T + k;
        int lo[3], hi[3], in = t->keep;
        for (int d = 0; d < 3; d++) lo[d] = t->a[d] > o[d] ? t->a[d] : o[d], hi[d] = t->a[d] + t->n < o[d] + e[d] ? t->a[d] + t->n : o[d] + e[d], in = in && hi[d] > lo[d];
        if (!in) continue;
        const size_t H = (size_t)t->n;
        const int64_t td[3] = {(int64_t)H * (int64_t)H, (int64_t)H, 1};
        float *p = xa(4 * H * H * H), *w = window(t->n);
        uint8_t *m = xa(H * H * H);
        load(t, p, nullptr, m), any = 1;
        const float ww = (float)(t->worth * t->worth);
        for (int z = lo[0]; z < hi[0]; z++) for (int y = lo[1]; y < hi[1]; y++) for (int x = lo[2]; x < hi[2]; x++) {
            const int g[3] = {z - t->a[0], y - t->a[1], x - t->a[2]};
            const int64_t j = g[0] * td[0] + g[1] * td[1] + g[2], i = (z - o[0]) * sd[0] + (y - o[1]) * sd[1] + x - o[2];
            if (!m[j]) continue;
            const float v = ww * (w[g[0]] * w[g[1]] * w[g[2]] + 1e-3f), a = 6.2831853f * (float)wr(t->sg * (double)p[j] + t->off);
            R[2 * i] += v * cosf(a), R[2 * i + 1] += v * sinf(a), wt[i] += v;
            for (int d = 0; d < 3; d++) if (g[d] + 1 < t->n) st[3 * i + d] += v * (float)t->sg * (p[j + td[d]] - p[j]);
        }
        free(p), free(w), free(m);
    }
    for (int d = 0; d < 3; d++) if (e[d] > n[d]) c->f[d] = xa((size_t)(n[d ? 0 : 1] * n[d == 2 ? 1 : 2])), c->s[d] = xa((size_t)(n[d ? 0 : 1] * n[d == 2 ? 1 : 2]));
    if (!any) { free(R), free(wt), free(st); goto none; }
    float *phi = xa(4 * E3), *coh = xa(4 * E3);
    for (size_t i = 0; i < E3; i++) { const float l = hypotf(R[2 * i], R[2 * i + 1]); phi[i] = atan2f(R[2 * i + 1], R[2 * i]) / 6.2831853f, coh[i] = wt[i] > 1e-4f ? l / wt[i] : 0; if (coh[i] <= .15f) coh[i] = 0; for (int d = 0; d < 3; d++) st[3 * i + d] /= fmaxf(wt[i], 1e-6f); }
    free(R), free(wt);
    /* links between neighbouring cells: S on (the step of the number), W their weight */
    int8_t *S = xa(3 * E3);   /* the step, and + NXT where the phase itself goes over to the next sheet: only those are cheap (LAM). At the cut behind the centre line the count steps along an unbroken sheet too */
    float *W = xa(12 * E3);
    for (int z = 0; z < n[0]; z++) {
        double cy = 0, cx = 0;
        if (HASU) centre(z + o[0] + .5, &cy, &cx);
        for (int y = 0; y < n[1]; y++) for (int x = 0; x < n[2]; x++) {
            const int g[3] = {z, y, x};
            const int64_t i = z * sd[0] + y * sd[1] + x;
            if (!(coh[i] > 0)) continue;
            for (int d = 0; d < 3; d++) if (g[d] + 1 < e[d] && coh[i + sd[d]] > 0) {
                const float v = phi[i + sd[d]] - phi[i] - st[3 * i + d], s = rintf(v), l = fminf(coh[i], coh[i + sd[d]]);
                if (fabsf(s) > 1) continue;
                int k = -(int)s;
                if (HASU && d != 2 && x + o[2] + .5 < cx) {   /* across the cut: above it (y < cy) the angle is near -pi, and the number has grown by the sense */
                    double c2y = cy, c2x;
                    if (!d) centre(z + 1 + o[0] + .5, &c2y, &c2x);
                    const int u = y + o[1] + .5 < cy, v2 = (d == 1) + y + o[1] + .5 < c2y;
                    k += (v2 - u) * SENSE;
                }
                S[3 * i + d] = (int8_t)(k + (s != 0 ? NXT : 0)), W[3 * i + d] = l * l * fmaxf(1 - 2 * fabsf(v - s), .02f);
            }
        }
    }
    free(st);
    int *u = xa(4 * E3), *cn = xa(4 * E3);
    for (size_t i = 0; i < E3; i++) u[i] = (int)i;
    for (int z = 0; z < n[0]; z++) for (int y = 0; y < n[1]; y++) for (int x = 0; x < n[2]; x++) {
        const int g[3] = {z, y, x};
        const int64_t i = z * sd[0] + y * sd[1] + x;
        for (int d = 0; d < 3; d++) if (g[d] + 1 < n[d] && (g[d] & 15) != 15 && !S[3 * i + d] && W[3 * i + d] > .1f) { const int a = find(u, (int)i), b = find(u, (int)(i + sd[d])); if (a != b) u[a > b ? a : b] = a > b ? b : a; }
    }
    if (CTF) {   /* a link through air weighs EVID of one through papyrus (the scan's mean on a cell: nothing at 60, all at 95) */
        FILE *f = fopen(CTF, "rb");
        float *ev = xa(4 * E3);
        const size_t rw = 2 * (size_t)e[2];
        uint8_t *b = xa(rw);
        if (!f) fprintf(stderr, "uw vote: cannot read %s\n", CTF), exit(1);
        for (int z = 0; z < 2 * e[0]; z++) for (int y = 0; y < 2 * e[1]; y++) {
            if (fseeko(f, (off_t)(((int64_t)(2 * o[0] + z) * 2 * N[1] + 2 * o[1] + y) * 2 * N[2] + 2 * o[2]), SEEK_SET) || fread(b, 1, rw, f) != rw) fprintf(stderr, "uw vote: %s is short\n", CTF), exit(1);
            float *q = ev + (z / 2) * sd[0] + (y / 2) * sd[1];
            for (size_t x = 0; x < rw; x++) q[x / 2] += b[x];
        }
        fclose(f), free(b);
        for (size_t i = 0; i < E3; i++) ev[i] = EVID + (1 - EVID) * fminf(fmaxf((ev[i] / 8 - 60) / 35, 0), 1);
        for (int z = 0; z < n[0]; z++) for (int y = 0; y < n[1]; y++) for (int x = 0; x < n[2]; x++) {
            const int g[3] = {z, y, x};
            const int64_t i = z * sd[0] + y * sd[1] + x;
            for (int d = 0; d < 3; d++) if (g[d] + 1 < e[d]) W[3 * i + d] *= fminf(ev[i], ev[i + sd[d]]);
        }
        free(ev);
    }
#define CELLS for (int z = 0; z < n[0]; z++) for (int y = 0; y < n[1]; y++) for (int64_t x = 0, i = z * sd[0] + y * sd[1], G = (((int64_t)o[0] + z) * N[1] + o[1] + y) * N[2] + o[2]; x < n[2]; x++, i++, G++)
    CELLS if (coh[i] > 0) cn[find(u, (int)i)]++;
    CELLS { const int r = coh[i] > 0 ? find(u, (int)i) : -1; if (r == i) cn[i] = cn[i] >= 24 ? -(++c->np) : 0; LAB[G] = r >= 0 && cn[r] < 0 ? -cn[r] - 1 : -1; PHI[G] = (int8_t)lrintf(phi[i] * 254), COH[G] = (uint8_t)(coh[i] * 255); }
    CELLS {
        const int g[3] = {z, y, (int)x};
        const int64_t gs[3] = {(int64_t)N[1] * N[2], N[2], 1};
        if (LAB[G] < 0) continue;
        for (int d = 0; d < 3; d++) if (W[3 * i + d] > 0) {
            if (g[d] + 1 < n[d]) { const int a = LAB[G], b = LAB[G + gs[d]], nx = S[3 * i + d] > NXT / 2, k = S[3 * i + d] - (nx ? NXT : 0); const float w = W[3 * i + d] * (nx ? LAM : 1); if (b >= 0 && a != b) add(&c->l, &c->nl, &c->cl, a < b ? (lnk){a, b, k, w} : (lnk){b, a, -k, w}); }
            else { const int64_t j = d == 0 ? (int64_t)y * n[2] + x : d == 1 ? (int64_t)z * n[2] + x : (int64_t)z * n[1] + y; c->f[d][j] = (uint8_t)fmaxf(1, 255 * W[3 * i + d]), c->s[d][j] = S[3 * i + d]; }
        }
    }
    c->nl = merge(c->l, c->nl), fit(&c->l, c->nl, &c->cl);
    free(u), free(cn), free(S), free(W), free(coh);
    /* the tiles' numbers for the patches */
    for (int k = 0; k < NT_; k++) {
        const vt *t = T + k;
        int lo[3], hi[3], in = t->keep;
        for (int d = 0; d < 3; d++) lo[d] = t->a[d] > o[d] ? t->a[d] : o[d], hi[d] = t->a[d] + t->n < o[d] + n[d] ? t->a[d] + t->n : o[d] + n[d], in = in && hi[d] > lo[d];
        if (!in) continue;
        const size_t H = (size_t)t->n;
        float *p = xa(4 * H * H * H), *w = window(t->n);
        uint8_t *m = xa(H * H * H);
        load(t, p, nullptr, m);
        const int64_t was = c->nv;
        for (int z = lo[0]; z < hi[0]; z++) {
            double cy = 0, cx = 0;
            if (t->across) centre(z + .5, &cy, &cx);
            for (int y = lo[1]; y < hi[1]; y++) for (int x = lo[2]; x < hi[2]; x++) {
                const int64_t G = ((int64_t)z * N[1] + y) * N[2] + x, j = ((z - t->a[0]) * (int64_t)H + y - t->a[1]) * (int64_t)H + x - t->a[2];
                if (LAB[G] < 0 || !m[j] || (t->across == 2 && x + .5 > cx)) continue;
                const double F = t->sg * (double)p[j] + t->off - phi[(z - o[0]) * sd[0] + (y - o[1]) * sd[1] + x - o[2]], r = rint(F);
                const float v = (float)(fmax(1 - 2 * fabs(F - r), 0) * t->worth * t->worth) * (w[z - t->a[0]] * w[y - t->a[1]] * w[x - t->a[2]] + 1e-3f);
                add(&c->v, &c->nv, &c->cv, (lnk){k, LAB[G], (int)r + (t->across && y + .5 < cy ? SENSE : 0), v});
            }
        }
        const int64_t g = merge(c->v + was, c->nv - was);
        c->nv = was;
        for (int64_t i = 0; i < g; i++) if (c->v[was + i].w > 1) c->v[c->nv++] = c->v[was + i];
        free(p), free(w), free(m);
    }
    fit(&c->v, c->nv, &c->cv);
    free(phi);
    return;
none:
    CELLS LAB[G] = -1;
}
static void dump(const char *pre, const char *ext, const void *p, size_t n)
{
    char f[700];
    snprintf(f, sizeof f, "%s.%s", pre, ext);
    FILE *o = uw_new(f, "wb");
    for (size_t i = 0; i < n; i += 1u << 28) fwrite((const char *)p + i, 1, n - i < 1u << 28 ? n - i : 1u << 28, o);
    uw_end(o, f);
}
static int cmpd(const void *a, const void *b) { const double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }
/* PRE.tsv: what became of each tile, so that a sign can be looked into later */
static void tellt(const char *pre)
{
    char g[700];
    snprintf(g, sizeof g, "%s.tsv", pre);
    FILE *f = uw_new(g, "w");
    fprintf(f, "# pass idx sign offset worth kept out z y x (%d x %d x %d cells; out: how plainly its phase rises outwards; z y x: its first cell)\n", N[0], N[1], N[2]);
    for (int k = 0; k < NT_; k++) fprintf(f, "%d\t%lld\t%d\t%.4f\t%.3f\t%d\t%.3f\t%d\t%d\t%d\n", T[k].pass, T[k].id, T[k].sg, T[k].off, T[k].worth, T[k].keep, T[k].out, T[k].a[0], T[k].a[1], T[k].a[2]);
    uw_end(f, g);
}
int cmd_vote(int argc, char **argv)
{
    int sweeps = 3, st = 0;
    const char *umb = nullptr, *pass[64], *hold = nullptr;
    LAM = .2f, VOTE = .1f, WMIN = .4f, SENSE = -1, CH = 128;
    const char *sect = nullptr, *allc = "1";
    int keep = 0;
    for (int i = 6; i < argc; i++) {
        const char *a = argv[i], *v = i + 1 < argc ? argv[i + 1] : "";
        if (a[0] != '-') { if (NP_ < 64) pass[NP_++] = a; continue; }
        i++;
        if (!strcmp(a, "--org")) st |= sscanf(v, "%lf,%lf,%lf", ORG, ORG + 1, ORG + 2) != 3;
        else if (!strcmp(a, "--umb")) umb = v;
        else if (!strcmp(a, "--sense")) SENSE = atoi(v);
        else if (!strcmp(a, "--sect")) sect = v;
        else if (!strcmp(a, "--keep")) keep = atoi(v);
        else if (!strcmp(a, "--ct")) CTF = v;
        else if (!strcmp(a, "--evid")) EVID = (float)atof(v);
        else if (!strcmp(a, "--all")) allc = v;
        else if (!strcmp(a, "--lam")) LAM = (float)atof(v);
        else if (!strcmp(a, "--vote")) VOTE = (float)atof(v);
        else if (!strcmp(a, "--wmin")) WMIN = (float)atof(v);
        else if (!strcmp(a, "--hold")) hold = v;
        else if (!strcmp(a, "--sweeps")) sweeps = atoi(v);
        else if (!strcmp(a, "--chunk")) CH = atoi(v) / 16 * 16;
        else st = 1;
    }
    if (st || argc < 7 || !NP_ || !umb || CH < 16) return fprintf(stderr, "usage: uw vote OUTPREFIX NZ NY NX DIR,SIDE,STEP,Z,Y,X... --umb FILE (the head of uwvote.c)\n"), 2;
    const double t0 = now();
    for (int d = 0; d < 3; d++) N[d] = atoi(argv[3 + d]) / 2, NC[d] = (N[d] + CH - 1) / CH, M4[d] = (N[d] + 3) / 4;
    FILE *f = fopen(umb, "r");
    UMB = xa(sizeof *UMB * 100000);
    while (f && NU < 100000 && fscanf(f, "%lf %lf %lf", UMB[NU], UMB[NU] + 1, UMB[NU] + 2) == 3) NU++;
    if (NU < 2) return fprintf(stderr, "uw vote: %s: no centre line\n", umb), 1;
    fclose(f);
    double cy, cx;
    centre(N[0] / 2, &cy, &cx), HASU = cy > 0 && cy < N[1] && cx > 0 && cx < N[2];
    int cap = 0;
    for (int p = 0; p < NP_; p++) {
        char dir[400], fn[600], ln[400];
        double side, step, o[3];
        const char *cm = strchr(pass[p], ',');
        if (!cm || sscanf(cm, ",%lf,%lf,%lf,%lf,%lf", &side, &step, o, o + 1, o + 2) != 5 || cm - pass[p] > 390) return fprintf(stderr, "uw vote: DIR,SIDE,STEP,Z,Y,X, not %s\n", pass[p]), 2;
        snprintf(dir, sizeof dir, "%.*s", (int)(cm - pass[p]), pass[p]);
        const int was = NT_;
        uint8_t *seen = xa(1u << 26);
        DIR *dd = opendir(dir);
        for (struct dirent *de; dd && (de = readdir(dd));) if (!strncmp(de->d_name, "tiles", 5) && strstr(de->d_name, ".tsv") && (snprintf(fn, sizeof fn, "%s/%s", dir, de->d_name), f = fopen(fn, "r"))) {
          while (fgets(ln, sizeof ln, f)) {
            long long id, g[3], q[3];
            if (sscanf(ln, "%lld %lld %lld %lld %lld %lld %lld", &id, g, g + 1, g + 2, q, q + 1, q + 2) != 7 || id < 0 || id >= 1 << 26 || seen[id]) continue;
            seen[id] = 1;
            if (NT_ == cap) { cap = cap ? 2 * cap : 4096; if (!(T = realloc(T, sizeof *T * (size_t)cap))) return 1; }
            vt *t = T + NT_;
            *t = (vt){.r = step, .h = (int)side / 2, .pass = p, .sg = 1, .id = id};
            snprintf(t->f, sizeof t->f, "%s/t%07lld.bin", dir, id);
            int in = 1, whole = step == 1;
            for (int d = 0; d < 3; d++) t->g[d] = (int)g[d], t->q[d] = ((double)q[d] * step + o[d]) / 2, t->a[d] = (int)ceil(t->q[d]), whole = whole && t->q[d] == t->a[d], in = in && t->q[d] < N[d] - 4 && t->q[d] + t->h * step > 4;
            t->n = whole ? t->h : (int)((t->h - 1) * step - 1);
            FILE *h = in ? fopen(t->f, "rb") : nullptr;
            if (h) fclose(h), NT_++;
          }
          fclose(f);
        }
        if (dd) closedir(dd);
        free(seen);
        if (NT_ == was) return fprintf(stderr, "uw vote: %s: no tiles\n", dir), 1;
    }
    uw_par_for(NT_, look, nullptr);
    printf("uw vote: %d tiles of %d passes, %d x %d x %d cells%s (%.1f s)\n", NT_, NP_, N[0], N[1], N[2], HASU ? ", whole turns" : "", now() - t0), fflush(stdout);
    /* the first pass's signs */
    lnk *l = nullptr;
    int64_t nl = 0, cl = 0;
    int n0 = 0;
    while (n0 < NT_ && !T[n0].pass) n0++;
    for (int a = 0; a < n0; a++) for (int b = a + 1; b < n0; b++) {
        int s = 0, d = 0;
        for (int k = 0; k < 3; k++) { const int e = abs(T[a].g[k] - T[b].g[k]); s += e, d = d > e ? d : e; }
        if (d > 1 || s > 2) { if (T[b].g[0] > T[a].g[0] + 1) break; continue; }
        const double w = pairw(T + a, T + b, &s);
        if (w > 0) add(&l, &nl, &cl, (lnk){a, b, s, (float)w});
    }
    int *sg = xa(4 * (size_t)NT_), *cm = xa(4 * (size_t)NT_);
    double *v = xa(8 * (size_t)NT_), bad = 0, all = 0, ag = 0;
    forest(n0, l, nl, sg, cm, 1);
    for (int i = 0; i < n0; i++) v[cm[i]] += sg[i] * T[i].out;
    for (int i = 0; i < n0; i++) T[i].sg = sg[i] * (v[cm[i]] < 0 ? -1 : 1), ag += T[i].sg * T[i].out < 0;
    for (int64_t i = 0; i < nl; i++) all += l[i].w, bad += T[l[i].a].sg * T[l[i].b].sg != l[i].k ? l[i].w : 0;
    printf("  first pass: links not met %.4f of the weight, tiles against the outward vote %.3f\n", bad / all, ag / n0);
    free(l);
    PSI = xa(8 * (size_t)M4[0] * (size_t)M4[1] * (size_t)M4[2]);
    for (int k = 0; k < NT_; k++) {
        vt *t = T + k;
        if (t->pass) { double s[2] = {0}, d[2] = {0}; EACH(t) if (t->W[i] > 0) { const double e = 2 * M_PI * t->P[i], c = cos(e), q = sin(e), a = PSI[j][0] * (double)t->W[i], b = PSI[j][1] * (double)t->W[i]; s[0] += a * c + b * q, s[1] += b * c - a * q, d[0] += a * c - b * q, d[1] += b * c + a * q; } t->sg = hypot(s[0], s[1]) >= hypot(d[0], d[1]) ? 1 : -1; }
        t->off = t->sg * t->zb, t->worth = .7, put(t, .49);
    }
    int *perm = xa(4 * (size_t)NT_);
    double *base = xa(16 * (size_t)NT_);
    for (int k = 0; k < NT_; k++) perm[k] = k, base[2 * k] = cos(2 * M_PI * T[k].off), base[2 * k + 1] = sin(2 * M_PI * T[k].off);
    uint64_t rs = 88172645463325252ull;
    for (int it = 0; it < sweeps; it++) {
        int fl = 0;
        for (int k = NT_ - 1; k > 0; k--) { rs ^= rs << 13, rs ^= rs >> 7, rs ^= rs << 17; const int j = (int)(rs % (uint64_t)(k + 1)), h = perm[k]; perm[k] = perm[j], perm[j] = h; }
        for (int q = 0; q < NT_; q++) {
            const int k = perm[q];
            vt *t = T + k;
            put(t, -t->worth * t->worth);
            double s[2] = {0}, d[2] = {0}, L = 1e-6;
            EACH(t) if (t->W[i] > 0) { const double e = 2 * M_PI * t->P[i], c = cos(e), g = sin(e), a = PSI[j][0] * (double)t->W[i], b = PSI[j][1] * (double)t->W[i]; s[0] += a * c + b * g, s[1] += b * c - a * g, d[0] += a * c - b * g, d[1] += b * c + a * g, L += hypot(a, b); }
            if (L * 64 < 1) { put(t, t->worth * t->worth); continue; }
            const double u = hypot(s[0], s[1]) / L, w = hypot(d[0], d[1]) / L;
            const int ns = fabs(u - w) < .02 ? t->sg : u > w ? 1 : -1;
            if (ns != t->sg) base[2 * k + 1] *= -1, fl++;
            const double *z = ns > 0 ? s : d;
            t->off = atan2(z[1] / L + .15 * base[2 * k + 1], z[0] / L + .15 * base[2 * k]) / (2 * M_PI), t->sg = ns, t->worth = fmax(ns > 0 ? u - w : w - u, .01), put(t, t->worth * t->worth);
        }
        printf("  sweep %d: signs turned %.4f\n", it, (double)fl / NT_);
        if (it && fl < .002 * NT_) break;
    }
    int kept = 0;
    for (int p = 0; p < NP_; p++) { int m = 0; for (int k = 0; k < NT_; k++) if (T[k].pass == p) v[m++] = T[k].worth; qsort(v, (size_t)m, 8, cmpd), MED[p] = v[m / 2]; printf("  pass %d: %d tiles, median worth %.2f\n", p, m, MED[p]); }
    for (int k = 0; k < NT_; k++) T[k].keep = T[k].worth >= WMIN * MED[T[k].pass], kept += T[k].keep, free(T[k].P), free(T[k].W);
    free(PSI);
    printf("  tiles left out %.3f (%.1f s)\n", 1 - (double)kept / NT_, now() - t0), fflush(stdout);
    const int64_t n3 = (int64_t)N[0] * N[1] * N[2], nc = (int64_t)NC[0] * NC[1] * NC[2];
    PHI = xa((size_t)n3), COH = xa((size_t)n3), LAB = xa(4 * (size_t)n3), C = xa(sizeof *C * (size_t)nc), BASE = xa(8 * (size_t)(nc + 1));
    uw_par_for(nc, chunk, nullptr);
    int64_t P = 0, ne = 0;
    for (int64_t c = 0; c < nc; c++) BASE[c] = P, P += C[c].np;
    int64_t cells = 0, inp = 0;
    for (int64_t G = 0; G < n3; G++) { cells += COH[G] > 0; if (LAB[G] >= 0) { const int z = (int)(G / N[2] / N[1]), y = (int)(G / N[2] % N[1]), x = (int)(G % N[2]); LAB[G] += (int)BASE[((int64_t)(z / CH) * NC[1] + y / CH) * NC[2] + x / CH], inp++; } }
    printf("  %lld patches, %.3f of the cells with a phase (%.1f s)\n", (long long)P, (double)inp / (double)cells, now() - t0), fflush(stdout);
    if (P < 2 || P + NT_ > INT32_MAX / 2) return fprintf(stderr, "uw vote: %lld patches\n", (long long)P), 1;
    lnk *E = nullptr;
    int64_t cE = 0;
    for (int64_t c = 0; c < nc; c++) {
        chk *k = C + c;
        const int o[3] = {(int)(c / NC[2] / NC[1]) * CH, (int)(c / NC[2] % NC[1]) * CH, (int)(c % NC[2]) * CH};
        for (int64_t i = 0; i < k->nl; i++) { lnk e = k->l[i]; e.a += (int)BASE[c], e.b += (int)BASE[c], add(&E, &ne, &cE, e); }
        const int64_t was = ne;
        for (int d = 0; d < 3; d++) if (k->f[d]) {
            int n[3];
            for (int a = 0; a < 3; a++) n[a] = a == d ? 1 : N[a] - o[a] < CH ? N[a] - o[a] : CH;
            const int64_t gs = d == 0 ? (int64_t)N[1] * N[2] : d == 1 ? N[2] : 1;
            for (int z = 0, j = 0; z < n[0]; z++) for (int y = 0; y < n[1]; y++) for (int x = 0; x < n[2]; x++, j++) if (k->f[d][j]) {
                const int64_t G = (((int64_t)o[0] + (d == 0 ? CH - 1 : z)) * N[1] + o[1] + (d == 1 ? CH - 1 : y)) * N[2] + o[2] + (d == 2 ? CH - 1 : x);
                const int a = LAB[G], b = LAB[G + gs], nx = k->s[d][j] > NXT / 2, st = k->s[d][j] - (nx ? NXT : 0);
                const float w = (float)k->f[d][j] / 255 * (nx ? LAM : 1);
                if (a >= 0 && b >= 0) add(&E, &ne, &cE, a < b ? (lnk){a, b, st, w} : (lnk){b, a, -st, w});
            }
            free(k->f[d]), free(k->s[d]);
        }
        ne = was + merge(E + was, ne - was), free(k->l);
    }
    ne = merge(E, ne);
    int *num = xa(4 * (size_t)(P + NT_)), *comp = xa(4 * (size_t)P);
    lnk *H = xa(sizeof *H * (size_t)ne);
    memcpy(H, E, sizeof *H * (size_t)ne), forest((int)P, H, ne, num, comp, 0), free(H);
    /* the tiles as nodes; a tile's first number: the one most of its votes give */
    const int64_t links = ne;
    lnk *V = nullptr;
    int64_t nv = 0, cV = 0;
    for (int64_t c = 0; c < nc; c++) { for (int64_t i = 0; i < C[c].nv; i++) { lnk e = C[c].v[i]; e.b += (int)BASE[c], add(&V, &nv, &cV, e); } free(C[c].v); }
    lnk *Y = xa(sizeof *Y * (size_t)(nv + 1));
    for (int64_t i = 0; i < nv; i++) Y[i] = (lnk){V[i].a, 0, num[V[i].b] - V[i].k, V[i].w};
    const int64_t ny = merge(Y, nv);
    float *best = xa(4 * (size_t)NT_);
    for (int64_t i = 0; i < ny; i++) if (Y[i].w > best[Y[i].a]) best[Y[i].a] = Y[i].w, num[P + Y[i].a] = Y[i].k;
    free(Y);
    if (VOTE > 0) for (int64_t i = 0; i < nv; i++) add(&E, &ne, &cE, (lnk){(int)P + V[i].a, V[i].b, V[i].k, VOTE / (float)NP_ * V[i].w});
    printf("  %lld links, %lld votes of tiles on patches (%.1f s)\n", (long long)links, (long long)nv, now() - t0), fflush(stdout);
    int HN = 0;   /* the voter held: a node after the tiles, its links the numbers its field gives each patch */
    if (hold) {
        char fn[600];
        const char *cm = strrchr(hold, ',');
        const float wh = cm ? (float)atof(cm + 1) : 0;
        snprintf(fn, sizeof fn, "%.*s", cm ? (int)(cm - hold) : 0, hold);
        FILE *hf = fopen(fn, "rb");
        const int64_t pl = (int64_t)N[1] * N[2];
        int16_t *K = xa(2 * 16 * (size_t)pl);
        lnk *Q = nullptr;
        int64_t nq = 0, cq = 0;
        if (!hf || !(wh > 0)) return fprintf(stderr, "uw vote: --hold FILE,W: %s\n", hold), 2;
        for (int z0 = 0; z0 < N[0]; z0 += 16) {
            const int nz = N[0] - z0 < 16 ? N[0] - z0 : 16;
            if (fread(K, 2, (size_t)(nz * pl), hf) != (size_t)(nz * pl)) return fprintf(stderr, "uw vote: %s is short\n", fn), 1;
            const int64_t was = nq;
            for (int y0 = 0; y0 < N[1]; y0 += 16) for (int x0 = 0; x0 < N[2]; x0 += 16) {   /* a patch lies in one block of 16 */
                const int64_t at = nq;
                for (int z = 0; z < nz; z++) for (int y = y0; y < y0 + 16 && y < N[1]; y++) for (int x = x0; x < x0 + 16 && x < N[2]; x++) {
                    const int64_t j = z * pl + (int64_t)y * N[2] + x;
                    const int b = LAB[(int64_t)z0 * pl + j], k = K[j];
                    if (b < 0 || k == INT16_MIN) continue;
                    int64_t i = nq - 1;
                    while (i >= at && (Q[i].b != b || Q[i].k != k)) i--;
                    if (i < at) add(&Q, &nq, &cq, (lnk){(int)P + NT_, b, k, 0}), i = nq - 1;
                    Q[i].w += wh;
                }
            }
            nq = was + merge(Q + was, nq - was);
        }
        fclose(hf), free(K), nq = merge(Q, nq), HN = 1;
        double best_ = 0, all_ = 0;
        int lo = INT32_MAX, hi = INT32_MIN;
        for (int64_t i = 0; i < nq; i++) { const int d = num[Q[i].b] - Q[i].k; lo = d < lo ? d : lo, hi = d > hi ? d : hi; }
        if (!nq || !(num = realloc(num, 4 * (size_t)(P + NT_ + 1)))) return fprintf(stderr, "uw vote: nothing held\n"), 1;
        double *hs = xa(8 * (size_t)(hi - lo + 1));
        for (int64_t i = 0; i < nq; i++) { const int d = num[Q[i].b] - Q[i].k; all_ += Q[i].w; if ((hs[d - lo] += Q[i].w) > best_) best_ = hs[d - lo], num[P + NT_] = d; add(&E, &ne, &cE, Q[i]); }
        printf("  held: %lld links, %.4f of their weight met at the start\n", (long long)nq, best_ / all_), fflush(stdout), free(hs), free(Q);
    }
    char g[700], h[700];
    snprintf(g, sizeof g, "%s.g", argv[2]), snprintf(h, sizeof h, "%s.n", argv[2]);
    f = uw_new(g, "wb"), fprintf(f, "uwv1 %lld %lld\n", (long long)(P + NT_ + HN), (long long)ne), fwrite(num, 4, (size_t)(P + NT_ + HN), f), fwrite(E, sizeof *E, (size_t)ne, f), uw_end(f, g), free(E);
    char sn[16];
    snprintf(sn, sizeof sn, "%d", (int)P + NT_);
    char s[700];
    snprintf(s, sizeof s, "%s.s", argv[2]);
    if (sect && !HN) {   /* a patch's place round the centre line (its first cell's; a patch lies in one block of 16 and on one side of the cut), for the solve by sectors and for the layout, which tells the cut's sides by it */
        int *sl = xa(4 * (size_t)(P + NT_));
        uint8_t *got = xa((size_t)P);
        for (int64_t G = 0; G < n3; G++) if (LAB[G] >= 0 && !got[LAB[G]]) got[LAB[G]] = 1, sl[LAB[G]] = place((int)(G / N[2] / N[1]), (int)(G / N[2] % N[1]), (int)(G % N[2]));
        f = uw_new(s, "wb"), fwrite(sl, 4, (size_t)(P + NT_), f), uw_end(f, s), free(sl), free(got);
    }
    if (keep) {   /* --keep 1: what another solve needs, without the tiles: PRE.g, PRE.s, the cells' patches: PRE.lab.u8 (0 none, else the place in its block's list), PRE.labt: "uwl1 BZ BY BX\n", int64 first entry of a block (and the end), int32 patches */
        const int64_t bz = (N[0] + 15) / 16, by = (N[1] + 15) / 16, bx = (N[2] + 15) / 16;
        uint8_t *lb = xa((size_t)n3);
        int64_t *at = xa(8 * (size_t)(bz * by * bx + 1)), m = 0, cap = 1 << 20;
        int *tb = xa(4 * (size_t)cap);
        for (int64_t q = 0; q < bz * by * bx; q++) {
            const int o[3] = {(int)(q / bx / by) * 16, (int)(q / bx % by) * 16, (int)(q % bx) * 16};
            at[q] = m;
            if (m + 4096 > cap && !(tb = realloc(tb, 4 * (size_t)(cap *= 2)))) return 1;
            for (int z = o[0]; z < o[0] + 16 && z < N[0]; z++) for (int y = o[1]; y < o[1] + 16 && y < N[1]; y++) for (int x = o[2]; x < o[2] + 16 && x < N[2]; x++) {
                const int64_t G = ((int64_t)z * N[1] + y) * N[2] + x;
                if (LAB[G] < 0) continue;
                int64_t k = at[q];
                while (k < m && tb[k] != LAB[G]) k++;
                if (k - at[q] > 254) return fprintf(stderr, "uw vote: over 255 patches in a block\n"), 1;
                if (k == m) tb[m++] = LAB[G];
                lb[G] = (uint8_t)(k - at[q] + 1);
            }
        }
        at[bz * by * bx] = m, dump(argv[2], "lab.u8", lb, (size_t)n3);
        char t[700];
        snprintf(t, sizeof t, "%s.labt", argv[2]);
        f = uw_new(t, "wb"), fprintf(f, "uwl1 %lld %lld %lld\n", (long long)bz, (long long)by, (long long)bx), fwrite(at, 8, (size_t)(bz * by * bx + 1), f), fwrite(tb, 4, (size_t)m, f), uw_end(f, t), free(lb), free(at), free(tb);
    }
    if (keep == 2) {   /* --keep 2: nothing is solved here */
        dump(argv[2], "phi.i8", PHI, (size_t)n3), tellt(argv[2]), printf("uw vote: %s kept, %lld patches, not solved (%.1f s)\n", argv[2], (long long)P, now() - t0);
        return 0;
    }
    char *sv[] = {argv[0], (char *)"solve", g, h, (char *)"--verb", (char *)(getenv("UW_VERB") ? getenv("UW_VERB") : "0"), (char *)(HN ? "--still" : "--slot"), HN ? sn : s, (char *)"--sect", (char *)sect, (char *)"--all", (char *)allc, nullptr};
    if (cmd_solve(HN ? 8 : sect ? 12 : 6, sv)) return 1;
    if (sect && !HN && !keep) remove(s);
    if (!(f = fopen(h, "rb")) || fread(num, 4, (size_t)(P + NT_ + HN), f) != (size_t)(P + NT_ + HN)) return fprintf(stderr, "uw vote: no numbers\n"), 1;
    fclose(f);
    if (!keep) remove(g), remove(h);
    double *yes = xa(8 * (size_t)P), *al = xa(8 * (size_t)P), Y1 = 0, A1 = 0;
    for (int64_t i = 0; i < nv; i++) { const int b = V[i].b; al[b] += V[i].w, A1 += V[i].w; if (num[b] == num[P + V[i].a] + V[i].k) yes[b] += V[i].w, Y1 += V[i].w; }
    int64_t *cnt = xa(8 * (size_t)P), top = 0;
    for (int64_t G = 0; G < n3; G++) if (LAB[G] >= 0) cnt[comp[LAB[G]]]++;
    for (int64_t p = 0; p < P; p++) if (cnt[p] > cnt[top]) top = p;
    printf("  votes met %.4f; the greatest part holds %.4f of the patches' cells\n", Y1 / A1, (double)cnt[top] / (double)inp);
    int16_t *O = xa(2 * (size_t)n3);
    uint8_t *cf = (uint8_t *)xa((size_t)n3);
    int over = 0;
    const int mid = num[top];
    for (int64_t G = 0; G < n3; G++) { const int p = LAB[G]; O[G] = INT16_MIN; if (p >= 0 && comp[p] == top) { const int k = num[p] - mid; over |= abs(k) > 32000, O[G] = (int16_t)k, cf[G] = (uint8_t)lrint(255 * (al[p] > 0 ? yes[p] / al[p] : 0)); } }
    if (over) return fprintf(stderr, "uw vote: numbers over 32000\n"), 1;
    dump(argv[2], "num.i16", O, 2 * (size_t)n3), dump(argv[2], "phi.i8", PHI, (size_t)n3), dump(argv[2], "coh.u8", COH, (size_t)n3), dump(argv[2], "conf.u8", cf, (size_t)n3);
    tellt(argv[2]);
    printf("uw vote: %s (%.1f s)\n", argv[2], now() - t0);
    return 0;
}
