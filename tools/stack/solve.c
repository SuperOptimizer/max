/* stk solve OUT.fld CTDIR ZA ZB KEPT... [--wn 1] [--air .1] [--l1 8] [--hard 4] [--cg 20] [--eps .1]
   one layer number S over a stack, unknown on a grid of 8 voxels, z ZA .. ZB. It grows by one a sheet along +y. What speaks for a step between neighbouring cells:
     the tiles (KEPT: uw keep's zarrs, any number of grids of the same scan): each tile's own phase step, its sign fixed by +y along the CT's normal; an edge keeps its two weightiest answers;
     the CT (uw norms' files): S stays the same along the sheet: a step in z or x is the sheet's slope times S's own step in y there (taken from the round before), weight --wn x planeness.
   The robust sum over all edges is made small by reweighted least squares (multigrid, conjugate gradients): one round of plain squares, --l1 rounds of absolute values, --hard rounds of a
   cost that stops growing: so the field breaks where layers end or tiles count differently, along the cheapest way. A tile's cells where its phase runs against the stack count a tenth.
   OUT.fld: "stk1 z y x nz ny nx" (cells; the first cell's index in the scan), S as floats; a byte a cell: its weight; the CT's slopes n_z / n_y and n_x / n_y x 4096 (int16 each); the CT's planeness x 255.
   (gather, multigrid and reweighting: from tools/uw/uwfield.c) */
#include "stk.h"
static int64_t N[3], LO[3], NC;
static int16_t *D1[3], *D2[3], *TZ, *TX;
static uint8_t *W1[3], *W2[3], *PL;
static float *X, *WB, WN = 1, AIR = .1f, EPS = .1f;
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
/* ---- the CT's directions ---- */
typedef struct { const char *dir; int za[1000], zb[1000], n; uint8_t *e; int64_t nn; } njob;
static int nfound(char *p, size_t n, const char *dir, int za, int zb)   /* the file of za .. zb: through the zstd tool, or plain where there is none (the laptop) */
{
    for (int k = 0; k < 2; k++) {
        snprintf(p, n, "%s/z%05d-%05d.uwn%s", dir, za, zb, k ? "" : ".zst");
        FILE *f = fopen(p, "rb");
        if (f) return fclose(f), 1;
    }
    return 0;
}
static void nfile(int64_t q, void *v)
{
    njob *J = v;
    char p[1300];
    if (!nfound(p, sizeof p, J->dir, J->za[q], J->zb[q])) die("gone:", p);
    FILE *f = uw_open(p, 0);
    long long za, nz, dz, ny, nx, ys;
    if (!f || fscanf(f, "uwn1 %lld %lld %lld %lld %lld %lld", &za, &nz, &dz, &ny, &nx, &ys) != 6 || fgetc(f) != '\n' || dz != 8 || ys != 4) die("cannot read", p);
    uint8_t *b = xa((size_t)(4 * ny * nx));
    for (int64_t z = 0; z < nz; z++) {
        if (fread(b, 1, (size_t)(4 * ny * nx), f) != (size_t)(4 * ny * nx)) die("short:", p);
        const int64_t k = za / 8 + z - LO[0];
        if (k < 0 || k >= J->nn) continue;
        for (int64_t y = 0; y < N[1]; y++) for (int64_t x = 0; x < N[2]; x++) {
            const int64_t i = (2 * (y + LO[1]) + 1) * nx + 2 * (x + LO[2]) + 1;
            uint8_t *o = J->e + 3 * ((k * N[1] + y) * N[2] + x);
            if (2 * (y + LO[1]) + 1 < ny && 2 * (x + LO[2]) + 1 < nx) o[0] = b[i], o[1] = b[ny * nx + i], o[2] = b[3 * ny * nx + i] ? b[2 * ny * nx + i] : 0;
        }
    }
    free(b), uw_close(f, p);
}
static void ncomb(int64_t z, void *v)
{
    const uint8_t *e = v;
    const int64_t P = N[1] * N[2];
    for (int64_t i = z * P; i < (z + 1) * P; i++) {
        const uint8_t *a = e + 3 * i, *b = e + 3 * (i + P);
        float n[3] = {0}, m[3], w = 0;
        if (a[2]) dec_n(a[0], a[1], m), n[0] += a[2] * m[0], n[1] += a[2] * m[1], n[2] += a[2] * m[2], w += a[2];
        if (b[2]) dec_n(b[0], b[1], m), n[0] += b[2] * m[0], n[1] += b[2] * m[1], n[2] += b[2] * m[2], w += b[2];
        if (w > 0 && n[1] > .1f * w) TZ[i] = (int16_t)lrintf(fminf(fmaxf(n[0] / n[1], -7.9f), 7.9f) * 4096), TX[i] = (int16_t)lrintf(fminf(fmaxf(n[2] / n[1], -7.9f), 7.9f) * 4096), PL[i] = (uint8_t)(w / 2);
    }
}
static void normals(const char *dir)
{
    njob J = {.dir = dir, .nn = N[0] + 1};
    for (int z = 0; z < 100000 && J.n < 1000; z += 256) {
        char p[1300];
        for (int e = z + 256; e > z; e -= 8) {
            if (nfound(p, sizeof p, dir, z, e)) { if (e >= LO[0] * 8 && z <= (LO[0] + N[0]) * 8) J.za[J.n] = z, J.zb[J.n++] = e; break; }
        }
    }
    if (!J.n) die("no CT directions in", dir);
    J.e = xa(3 * (size_t)(J.nn * N[1] * N[2])), TZ = xa(2 * (size_t)NC), TX = xa(2 * (size_t)NC), PL = xa((size_t)NC);
    uw_par_for(J.n, nfile, &J), uw_par_for(N[0], ncomb, J.e), free(J.e);
}
/* ---- the tiles ---- */
typedef struct { tset *F; const int *L; } gjob;
static void gather(int64_t q, void *v)
{
    gjob *J = v;
    tile *t = J->F->T + J->L[q];
    tile_load(J->F, t);
    int64_t a[3];
    int n[3];
    cells(t, a, n);
    const int m = n[0] * n[1] * n[2], st[3] = {n[1] * n[2], n[2], 1};
    float *c = xa(4 * (size_t)m), *w = xa(4 * (size_t)m), *g = xa(4 * (size_t)m);
    double up = 0;
    for (int z = 0; z < n[0]; z++) for (int y = 0; y < n[1]; y++) for (int x = 0; x < n[2]; x++) {
        const int i = z * st[0] + y * st[1] + x, p[3] = {z, y, x};
        const int64_t o[3] = {(a[0] + z) * C - t->o[0] / 2, (a[1] + y) * C - t->o[1] / 2, (a[2] + x) * C - t->o[2] / 2};
        float s = 0;
        int f = 0, b = 0;
        for (int64_t j = 0; j < C; j++) for (int64_t k = 0; k < C; k++) for (int64_t l = 0; l < C; l++) {
            const int64_t u = ((o[0] + j) * H + o[1] + k) * H + o[2] + l;
            s += t->phi[u], f += t->fg[u];
            if (t->b[u] > b) b = t->b[u];
        }
        double e = 1e9;
        for (int k = 0; k < 3; k++) { const double u = (double)(a[k] + p[k]) * C + .5 * C - (double)t->o[k] / 2; e = fmin(e, fmin(u, H - u)); }
        c[i] = s / (C * C * C), w[i] = f < C * C * C / 2 ? 0 : taper(e) * (AIR + (1 - AIR) * fminf(1, (float)b / 255 / .4f));
    }
    for (int z = 1; z + 1 < n[0]; z++) for (int y = 1; y + 1 < n[1]; y++) for (int x = 1; x + 1 < n[2]; x++) {
        const int i = z * st[0] + y * st[1] + x;
        const int64_t G[3] = {a[0] + z - LO[0], a[1] + y - LO[1], a[2] + x - LO[2]};
        if (G[0] < 0 || G[1] < 0 || G[2] < 0 || G[0] >= N[0] || G[1] >= N[1] || G[2] >= N[2]) continue;
        const int64_t o = (G[0] * N[1] + G[1]) * N[2] + G[2];
        if (PL[o] < 40) continue;
        const float tz = (float)TZ[o] / 4096, tx = (float)TX[o] / 4096;
        g[i] = (c[i + st[1]] - c[i - st[1]] + tz * (c[i + st[0]] - c[i - st[0]]) + tx * (c[i + 1] - c[i - 1])) / (2 * sqrtf(1 + tz * tz + tx * tx)), up += w[i] * g[i];
    }
    t->s = up < 0 ? -1 : 1;
    for (int z = 0; z < n[0]; z++) for (int y = 0; y < n[1]; y++) for (int x = 0; x < n[2]; x++) {
        const int i = z * st[0] + y * st[1] + x, p[3] = {z, y, x};
        const int64_t G[3] = {a[0] + z - LO[0], a[1] + y - LO[1], a[2] + x - LO[2]};
        if (G[0] < 0 || G[1] < 0 || G[2] < 0 || G[0] >= N[0] || G[1] >= N[1] || G[2] >= N[2]) continue;
        const int64_t o = (G[0] * N[1] + G[1]) * N[2] + G[2];
        const float wi = w[i] * (t->s * g[i] < -.02f ? .1f : 1);
        if (wi > WB[o]) WB[o] = wi;
        for (int k = 0; k < 3; k++) {
            if (p[k] + 1 >= n[k] || G[k] + 1 >= N[k]) continue;
            const float ww = fminf(wi, w[i + st[k]] * (t->s * g[i + st[k]] < -.02f ? .1f : 1));
            if (ww > 0) tell(k, o, t->s * (c[i + st[k]] - c[i]), ww);
        }
    }
    free(c), free(w), free(g), tile_free(t);
}
/* ---- a pool of threads kept for the solve ---- */
static struct { pthread_mutex_t m; pthread_cond_t go, end; void (*fn)(int64_t, void *); void *arg; int64_t n; _Atomic int64_t next; int run, busy, nt; } PO = {.m = PTHREAD_MUTEX_INITIALIZER, .go = PTHREAD_COND_INITIALIZER, .end = PTHREAD_COND_INITIALIZER};
static void *pool_main(void *v)
{
    (void)v;
    for (int seen = 0;;) {
        pthread_mutex_lock(&PO.m);
        while (PO.run == seen) pthread_cond_wait(&PO.go, &PO.m);
        seen = PO.run;
        pthread_mutex_unlock(&PO.m);
        for (int64_t i; (i = atomic_fetch_add(&PO.next, 1)) < PO.n;) PO.fn(i, PO.arg);
        pthread_mutex_lock(&PO.m);
        if (!--PO.busy) pthread_cond_signal(&PO.end);
        pthread_mutex_unlock(&PO.m);
    }
    return nullptr;
}
static void pf(int64_t n, int64_t work, void (*fn)(int64_t, void *), void *arg)
{
    if (work < 40000 || n < 2) { for (int64_t i = 0; i < n; i++) fn(i, arg); return; }
    if (!PO.nt) {
        const char *e = getenv("UW_THREADS");
        PO.nt = e && atoi(e) > 0 ? atoi(e) : 16;
        for (int t = 0; t < PO.nt; t++) { pthread_t h; pthread_create(&h, nullptr, pool_main, nullptr), pthread_detach(h); }
    }
    pthread_mutex_lock(&PO.m);
    PO.fn = fn, PO.arg = arg, PO.n = n, PO.next = 0, PO.busy = PO.nt, PO.run++;
    pthread_cond_broadcast(&PO.go);
    while (PO.busy) pthread_cond_wait(&PO.end, &PO.m);
    pthread_mutex_unlock(&PO.m);
}
/* ---- multigrid ---- */
typedef struct { int64_t n[3], m; float *w[3], *u, *di, *x, *b, *r; } lev;
static lev G[12];
static int NG;
typedef struct { lev *l; const float *x, *b; float *y; float om; double *s; } vjob;
static void apply_z(int64_t z, void *v)   /* y = b - A x (b null: A x) */
{
    vjob *J = v;
    const lev *l = J->l;
    const int64_t ny = l->n[1], nx = l->n[2], P = ny * nx;
    const float *x = J->x;
    double s = 0;
    for (int64_t y = 0; y < ny; y++) for (int64_t c = 0; c < nx; c++) {
        const int64_t i = (z * ny + y) * nx + c;
        float a = l->u[i] * x[i];
        if (z + 1 < l->n[0]) a += l->w[0][i] * (x[i] - x[i + P]);
        if (z) a += l->w[0][i - P] * (x[i] - x[i - P]);
        if (y + 1 < ny) a += l->w[1][i] * (x[i] - x[i + nx]);
        if (y) a += l->w[1][i - nx] * (x[i] - x[i - nx]);
        if (c + 1 < nx) a += l->w[2][i] * (x[i] - x[i + 1]);
        if (c) a += l->w[2][i - 1] * (x[i] - x[i - 1]);
        J->y[i] = J->b ? J->b[i] - a : a;
        s += (double)J->y[i] * x[i];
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
        const float d = l->u[i] + l->w[0][i] + l->w[1][i] + l->w[2][i] + (z ? l->w[0][i - P] : 0) + (y ? l->w[1][i - nx] : 0) + (c ? l->w[2][i - 1] : 0);
        l->di[i] = d > 1e-6f ? 1 / d : 0;
    }
}
static void coarse_z(int64_t z, void *v)
{
    lev *f = v, *c = f + 1;
    const int64_t P = c->n[1] * c->n[2];
    for (int k = 0; k < 3; k++) memset(c->w[k] + z * P, 0, sizeof(float) * (size_t)P);
    memset(c->u + z * P, 0, sizeof(float) * (size_t)P);
    for (int64_t q = 2 * z; q < 2 * z + 2 && q < f->n[0]; q++) for (int64_t y = 0; y < f->n[1]; y++) for (int64_t x = 0; x < f->n[2]; x++) {
        const int64_t i = (q * f->n[1] + y) * f->n[2] + x, o = (z * c->n[1] + y / 2) * c->n[2] + x / 2;
        c->u[o] += f->u[i];
        if (q & 1) c->w[0][o] += .5f * f->w[0][i];
        if (y & 1) c->w[1][o] += .5f * f->w[1][i];
        if (x & 1) c->w[2][o] += .5f * f->w[2][i];
    }
}
/* ---- reweighting ---- */
static float *RH;
static int MODE;   /* 0 squares, 1 absolute, 2 hard */
static double (*EC)[8];
static float rho(float r) { return !MODE ? 1 : MODE == 2 ? .2f / (r * r + .04f) : 1 / sqrtf(r * r + EPS * EPS); }
static float ystep(int64_t i, int64_t y)   /* S's own step a cell along y */
{
    const int64_t a = y ? i - N[2] : i, b = y + 1 < N[1] ? i + N[2] : i;
    return fminf(fmaxf((X[b] - X[a]) / (float)((b - a) / N[2]), .15f), .9f);
}
static void weigh_z(int64_t z, void *v)
{
    (void)v;
    const int64_t st[3] = {N[1] * N[2], N[2], 1};
    double c[8] = {0};
    for (int64_t y = 0; y < N[1]; y++) for (int64_t x = 0; x < N[2]; x++) {
        const int64_t i = (z * N[1] + y) * N[2] + x, p[3] = {z, y, x};
        for (int k = 0; k < 3; k++) {
            float A = 0, B = 0;
            const int64_t j = i + st[k];
            if (p[k] + 1 < N[k] && WB[i] > 0 && WB[j] > 0) {
                const float e = X[j] - X[i];
                if (W1[k][i]) {
                    const float d1 = (float)D1[k][i] / DQ, d2 = (float)D2[k][i] / DQ, r1 = e - d1, r2 = e - d2, w1 = (float)W1[k][i] / WQ, w2 = (float)W2[k][i] / WQ, a1 = w1 * rho(r1), a2 = w2 * rho(r2);
                    A = a1 + a2, B = a1 * d1 + a2 * d2;
                    const float best = fabsf(r2) < fabsf(r1) && w2 > 0 ? r2 : r1;
                    c[2 * k] += (w1 + w2) * (fabsf(best) > .25f), c[2 * k + 1] += w1 + w2;
                }
                if (k != 1 && PL[i] > 50 && PL[j] > 50) {
                    const int16_t *T = k ? TX : TZ;
                    const float t = ((float)T[i] + (float)T[j]) / 8192, d3 = t * .5f * (ystep(i, y) + ystep(j, y)), w3 = WN * (float)(PL[i] < PL[j] ? PL[i] : PL[j]) / 255 * fminf(1, WB[i] + WB[j]) / sqrtf(1 + t * t), a3 = w3 * rho(e - d3);
                    A += a3, B += a3 * d3, c[6] += w3 * (fabsf(e - d3) > .25f), c[7] += w3;
                }
            }
            G[0].w[k][i] = A, G[0].x[i] = 0, (k == 0 ? G[0].b : k == 1 ? G[0].r : G[0].di)[i] = B;
        }
        G[0].u[i] = 1e-6f;
    }
    memcpy(EC[z], c, sizeof c);
}
static void rhs_z(int64_t z, void *v)
{
    (void)v;
    for (int64_t y = 0; y < N[1]; y++) for (int64_t x = 0; x < N[2]; x++) {
        const int64_t i = (z * N[1] + y) * N[2] + x;
        float s = -(G[0].b[i] + G[0].r[i] + G[0].di[i]) + 1e-6f * X[i];
        if (z) s += G[0].b[i - N[1] * N[2]];
        if (y) s += G[0].r[i - N[2]];
        if (x) s += G[0].di[i - 1];
        RH[i] = s;
    }
}
static double *SZ;
static double sum(void) { double s = 0; for (int64_t i = 0; i < N[0]; i++) s += SZ[i]; return s; }
typedef struct { float *a; const float *b, *c; float *d; float k, k2; int op; } ljob;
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
static void start_z(int64_t z, void *v)   /* a start: each line in y summed by the tiles' steps */
{
    (void)v;
    for (int64_t x = 0; x < N[2]; x++) for (int64_t y = 1; y < N[1]; y++) { const int64_t i = (z * N[1] + y) * N[2] + x, j = i - N[2]; X[i] = X[j] + (W1[1][j] ? (float)D1[1][j] / DQ : .4f); }
}
int cmd_solve(int argc, char **argv);
int cmd_solve(int argc, char **argv)
{
    if (argc < 7) return fprintf(stderr, "usage: stk solve OUT.fld CTDIR ZA ZB KEPT... [options]\n"), 2;
    int nk = 0, L1 = 8, HARD = 4, NCG = 20;
    const char *kept[8];
    const int64_t za = atoll(argv[4]), zb = atoll(argv[5]);
    for (int i = 6; i < argc; i++) {
        if (strncmp(argv[i], "--", 2)) { if (nk < 8) kept[nk++] = argv[i]; continue; }
        const char *a = argv[i], *v = ++i < argc ? argv[i] : "";
        if (!strcmp(a, "--wn")) WN = (float)atof(v); else if (!strcmp(a, "--air")) AIR = (float)atof(v); else if (!strcmp(a, "--l1")) L1 = atoi(v); else if (!strcmp(a, "--hard")) HARD = atoi(v);
        else if (!strcmp(a, "--cg")) NCG = atoi(v); else if (!strcmp(a, "--eps")) EPS = (float)atof(v); else die("option", a);
    }
    double t0 = now();
    tset F[8];
    int64_t hi[3] = {0};
    LO[0] = LO[1] = LO[2] = 1ll << 40;
    for (int s = 0; s < nk; s++) {
        F[s] = set_open(kept[s], za, zb);
        for (int i = 0; i < F[s].n; i++) for (int a = 0; a < 3; a++) { const int64_t l = F[s].T[i].o[a] / CV, h = (F[s].T[i].o[a] + 2 * H) / CV; if (l < LO[a]) LO[a] = l; if (h > hi[a]) hi[a] = h; }
        printf("stk solve: %s: %d tiles\n", kept[s], F[s].n);
    }
    if (LO[0] < za / CV) LO[0] = za / CV;
    if (hi[0] > (zb + CV - 1) / CV) hi[0] = (zb + CV - 1) / CV;
    for (int a = 0; a < 3; a++) N[a] = hi[a] - LO[a];
    NC = N[0] * N[1] * N[2];
    normals(argv[3]);
    for (int k = 0; k < 3; k++) D1[k] = xa(2 * (size_t)NC), D2[k] = xa(2 * (size_t)NC), W1[k] = xa((size_t)NC), W2[k] = xa((size_t)NC);
    X = xa(4 * (size_t)NC), WB = xa(4 * (size_t)NC);
    double t1 = now();
    for (int s = 0; s < nk; s++) for (int c = 0; c < 8; c++) {   /* tiles two apart do not touch (but at the scan's far rims, where the last is drawn in: three rounds each way there) */
        int *L = xa(sizeof *L * (size_t)(F[s].n + 1)), n = 0;
        for (int i = 0; i < F[s].n; i++) { const int *g = F[s].T[i].g; if (((g[0] & 1) << 2 | (g[1] & 1) << 1 | (g[2] & 1)) == c) L[n++] = i; }
        gjob J = {F + s, L};
        uw_par_for(n, gather, &J), free(L);
    }
    int64_t act = 0, e1 = 0, two = 0, neg = 0, nt = 0;
    for (int64_t i = 0; i < NC; i++) { act += WB[i] > 0; for (int k = 0; k < 3; k++) e1 += W1[k][i] > 0, two += W2[k][i] > 0; }
    for (int s = 0; s < nk; s++) for (int i = 0; i < F[s].n; i++) neg += F[s].T[i].s < 0, nt++;
    printf("stk solve: grid %lld x %lld x %lld from cell %lld %lld %lld, %.1f M cells in use, %.1f M edges, %.2f %% with two answers; %lld of %lld tiles turned round; read %.0f + %.0f s\n", (long long)N[0], (long long)N[1], (long long)N[2],
           (long long)LO[0], (long long)LO[1], (long long)LO[2], (double)act / 1e6, (double)e1 / 1e6, 100. * (double)two / (double)(e1 + 1), (long long)neg, (long long)nt, t1 - t0, now() - t1), fflush(stdout);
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
    SZ = xa(8 * (size_t)N[0]), EC = xa(64 * (size_t)N[0]);
    pf(N[0], NC, start_z, nullptr);
    for (int it = 0; it < 1 + L1 + HARD + 1; it++) {
        MODE = !it ? 0 : it <= L1 ? 1 : 2;
        const double ti = now();
        pf(N[0], NC, weigh_z, nullptr);
        double c[8] = {0};
        for (int64_t z = 0; z < N[0]; z++) for (int k = 0; k < 8; k++) c[k] += EC[z][k];
        printf("stk solve: round %d (%s): weight off by over .25: tiles z %.2f %% y %.2f %% x %.2f %%, CT %.2f %%", it, !MODE ? "squares" : MODE == 1 ? "absolute" : "hard", 100 * c[0] / c[1], 100 * c[2] / c[3], 100 * c[4] / c[5], 100 * c[6] / (c[7] + 1e-9));
        if (it == 1 + L1 + HARD) { printf("\n"); break; }
        pf(N[0], NC, rhs_z, nullptr);
        for (int k = 0; k < NG; k++) { pf(G[k].n[0], G[k].m, diag_z, G + k); if (k + 1 < NG) pf(G[k + 1].n[0], G[k].m, coarse_z, G + k); }
        apply(G, X, RH, R, nullptr);
        double rz = 0, r0 = 0, rn = 0;
        int j = 0;
        for (; j < (it ? NCG : 3 * NCG); j++) {
            memcpy(G[0].b, R, 4 * (size_t)NC), cycle(0);
            ljob Ld = {.a = G[0].x, .b = R};
            pf(N[0], NC, lin_z, &Ld);
            const double q = sum();
            if (!j) r0 = q;
            rn = q;
            if (!(q > 0) || q < 1e-6 * r0) break;
            ljob Lp = {.a = P, .b = G[0].x, .k = j ? (float)(q / rz) : 0, .op = 2};
            pf(N[0], NC, lin_z, &Lp), rz = q, apply(G, P, nullptr, AP, SZ);
            const double pap = sum();
            if (!(pap > 0)) break;
            ljob Lx = {.a = X, .b = P, .k = (float)(q / pap), .c = AP, .d = R, .k2 = -(float)(q / pap), .op = 1};
            pf(N[0], NC, lin_z, &Lx);
        }
        printf("; %d steps, energy %.1e, %.1f s\n", j, rn / (r0 + 1e-300), now() - ti), fflush(stdout);
    }
    FILE *f = fopen(argv[2], "wb");
    if (!f) die("cannot write", argv[2]);
    fprintf(f, "stk1 %lld %lld %lld %lld %lld %lld\n", (long long)LO[0], (long long)LO[1], (long long)LO[2], (long long)N[0], (long long)N[1], (long long)N[2]), fwrite(X, 4, (size_t)NC, f);
    uint8_t *wb = xa((size_t)NC);
    for (int64_t i = 0; i < NC; i++) wb[i] = (uint8_t)ceilf(255 * fminf(1, WB[i]));
    fwrite(wb, 1, (size_t)NC, f), fwrite(TZ, 2, (size_t)NC, f), fwrite(TX, 2, (size_t)NC, f);
    if (fwrite(PL, 1, (size_t)NC, f) != (size_t)NC || fclose(f)) die("cannot write", argv[2]);
    printf("stk solve: %s, %.0f s in all\n", argv[2], now() - t0);
    return 0;
}
