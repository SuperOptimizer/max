/* stk sheets CROSS.crs FIELD.fld OUT.sht [--band .3] [--dev 3] [--other .5] [--min 1] [--conf .005] [--swap .02] [--swapmax 1e9] [--rep .5] [--film 9] [--also G.fld] [--minw 2]
   whole sheets from the crossings of the lines with the layers. What joins is where a sheet goes, not its number: a crossing's neighbour on the next line (z or x) is the one nearest to where the CT's
   slope leads (each the other's nearest, within --dev voxels); --other: the weight of a link between different layer numbers of the field (a number can slip along a sheet that runs on).
     1. patches: in blocks of 8 x 8 lines, crossings of band over --band joined by links, never two on one line.
     A patch whose CT is even along its surface (deviation under --film, from CROSS.crs.ct where stk ct made it) is the packing's film, not papyrus, and is dropped.
     2. patches joined to sheets, the pair with the most weight of links between them first, the weights added up as pieces grow (greedy additive clustering); refused for good where the joined piece
        would lie twice on a line, on more than --conf of the smaller one's lines: there a layer was counted wrongly between them, and the cut falls where the links are fewest. Pairs under --minw stay.
     A line on two patches' border also counts against them (--rep), where the one's crossing and the other's are 5 to 30 voxels off the slope: two layers side by side, not one.
     3. order: papyrus keeps its order through the stack. Which sheet lies above which is counted on every line (up to four crossings apart); a join that would put a sheet above
        another one here and below it there, on more than --swap of the smaller piece's lines (8 lines at least, --swapmax at most), is refused the same way: a hop to the next layer that never lies twice on a line.
   --also G.fld: another grid's field, solved alone, as a witness (uw sheets --also's rule): a link weighs up to 1.5 times as much where that field's layer number stays the same along it, down to .2 of it from a
   step of .6 of a layer.
   OUT.sht: "sht2 z0 nz nx dz nsheets\n", a sheet: int64 n, int32 number (the field's, its commonest), then i int32, j int32, y float, band uint8, the crossing's index int64. Sheets under --min cm2 (seen along y) are left out. */
#include "stk.h"
static int64_t LO[3], N[3], z0, nz, nx, *off, bz, bx, NB;
static float *Y, DEV = 3, OTHER = .5f, REP = .5f;
static int16_t *K, *TZ, *TX;
static uint8_t *B, *PL;
static int BMIN = 77;
static int32_t *PA;   /* a crossing's patch */
static void slope(int64_t i, int64_t j, float y, float s[2])
{
    const int64_t g[3] = {(z0 + 4 * i) / CV - LO[0], (int64_t)y / CV - LO[1], 4 * j / CV - LO[2]};
    s[0] = s[1] = 0;
    if (g[0] < 0 || g[1] < 0 || g[2] < 0 || g[0] >= N[0] || g[1] >= N[1] || g[2] >= N[2]) return;
    const int64_t c = (g[0] * N[1] + g[1]) * N[2] + g[2];
    if (PL[c] > 40) s[0] = -(float)TZ[c] / 4096, s[1] = -(float)TX[c] / 4096;   /* dy = -(n_z / n_y) dz */
}
static float *AS;   /* --also: the witness's field, its cells and which are in use */
static uint8_t *AW;
static int64_t AL[3], AN[3];
static float also(int64_t i, int64_t j, float y)
{
    const float q[3] = {(float)(z0 + 4 * i) / CV - .5f - (float)AL[0], y / CV - .5f - (float)AL[1], (float)(4 * j) / CV - .5f - (float)AL[2]};
    int64_t b[3];
    float f[3], s = 0;
    for (int k = 0; k < 3; k++) { b[k] = (int64_t)floorf(q[k]), f[k] = q[k] - (float)b[k]; if (b[k] < 0 || b[k] + 1 >= AN[k]) return NAN; }
    float lo = 1e9f, hi = -1e9f;
    for (int c = 0; c < 8; c++) {
        const int64_t e = ((b[0] + (c >> 2)) * AN[1] + b[1] + (c >> 1 & 1)) * AN[2] + b[2] + (c & 1);
        if (!AW[e]) return NAN;
        s += AS[e] * (c >> 2 ? f[0] : 1 - f[0]) * (c >> 1 & 1 ? f[1] : 1 - f[1]) * (c & 1 ? f[2] : 1 - f[2]), lo = fminf(lo, AS[e]), hi = fmaxf(hi, AS[e]);
    }
    return hi - lo < 2 ? s : NAN;   /* no opinion across a break of its own */
}
static int64_t nearest(int64_t l, float y)
{
    int64_t a = off[l], b = off[l + 1], e = b, s = a;
    while (a < b) { const int64_t m = (a + b) / 2; if (Y[m] < y) a = m + 1; else b = m; }
    if (a < e && (a == s || Y[a] - y < y - Y[a - 1])) return a;
    return a > s ? a - 1 : -1;
}
/* the crossing on the next line (d 0: z, 1: x) that goes on from a, or -1; the link's weight */
static int64_t next_(int64_t i, int64_t j, int64_t a, int d, float *w)
{
    if (d ? j + 1 >= nx : i + 1 >= nz) return -1;
    const int64_t l = i * nx + j, m = d ? l + 1 : l + nx;
    float s[2], t[2];
    slope(i, j, Y[a], s);
    const int64_t b = nearest(m, Y[a] + 4 * s[d]);
    if (b < 0 || B[b] < BMIN) return -1;
    slope(d ? i : i + 1, d ? j + 1 : j, Y[b], t);
    const float q = 2 * (s[d] + t[d]), e = fabsf(Y[b] - Y[a] - q);   /* the mean slope over 4 voxels */
    if (e > DEV * sqrtf(1 + q * q / 16) || nearest(l, Y[b] - q) != a) return -1;
    *w = (1 - e / (DEV * sqrtf(1 + q * q / 16)) * .8f) * (float)(B[a] < B[b] ? B[a] : B[b]) / 255 * (K[a] == K[b] ? 1 : OTHER);
    if (AS) { const float g = fabsf(also(d ? i : i + 1, d ? j + 1 : j, Y[b]) - also(i, j, Y[a])); if (isfinite(g)) *w *= g < .25f ? 1.5f - 2 * g : g > .6f ? .2f : 1 - .8f * (g - .25f) / .35f; }
    return b;
}
static int fnd(int *u, int a) { while (u[a] != a) a = u[a] = u[u[a]]; return a; }
typedef struct { int a, b; float w; } edge;
static int by_w(const void *a, const void *b) { const float x = ((const edge *)a)->w, y = ((const edge *)b)->w; return (x < y) - (x > y); }
static int *NP;
static void patches(int64_t q, void *v)   /* patch numbers within the block first */
{
    (void)v;
    const int64_t i0 = q / bx * 8, j0 = q % bx * 8;
    int64_t st[64];
    int n = 0, base[65];
    for (int c = 0; c < 64; c++) { const int64_t i = i0 + c / 8, j = j0 + c % 8; base[c] = n; st[c] = -1; if (i < nz && j < nx) st[c] = off[i * nx + j], n += (int)(off[i * nx + j + 1] - st[c]); }
    base[64] = n;
    int *u = xa(4 * (size_t)n), *id = xa(4 * (size_t)n), ne = 0;
    uint64_t *m = xa(8 * (size_t)n);
    edge *E = xa(sizeof *E * 2 * (size_t)n);
    for (int c = 0; c < 64; c++) for (int k = base[c]; k < base[c + 1]; k++) {
        u[k] = k, m[k] = 1ull << c;
        const int64_t a = st[c] + k - base[c];
        if (B[a] < BMIN) continue;
        for (int d = 0; d < 2; d++) {
            if (d ? c % 8 == 7 : c / 8 == 7) continue;
            float w;
            const int c2 = d ? c + 1 : c + 8;
            const int64_t b = next_(i0 + c / 8, j0 + c % 8, a, d, &w);
            if (b >= 0) E[ne++] = (edge){k, base[c2] + (int)(b - st[c2]), w};
        }
    }
    qsort(E, (size_t)ne, sizeof *E, by_w);
    for (int e = 0; e < ne; e++) { const int a = fnd(u, E[e].a), b = fnd(u, E[e].b); if (a != b && !(m[a] & m[b])) u[b] = a, m[a] |= m[b]; }
    int np = 0;
    for (int k = 0; k < n; k++) id[k] = -1;
    for (int c = 0; c < 64; c++) for (int k = base[c]; k < base[c + 1]; k++) {
        const int64_t a = st[c] + k - base[c];
        const int r = fnd(u, k);
        if (B[a] < BMIN || __builtin_popcountll(m[r]) < 4) { PA[a] = -1; continue; }
        if (id[r] < 0) id[r] = np++;
        PA[a] = id[r];
    }
    NP[q] = np, free(u), free(id), free(m), free(E);
}
typedef struct { int64_t key; float w; } kw;
static int by_k(const void *a, const void *b) { const int64_t x = ((const kw *)a)->key, y = ((const kw *)b)->key; return (x > y) - (x < y); }
static kw **BE, **OE;
static int *BN, *ON;
static void border(int64_t q, void *v)   /* links from a block's patches to the next blocks', summed a pair */
{
    (void)v;
    const int64_t i0 = q / bx * 8, j0 = q % bx * 8;
    int n = 0, cap = 256;
    kw *E = xa(sizeof *E * (size_t)cap);
    for (int d = 0; d < 2; d++) for (int c = 0; c < 8; c++) {
        const int64_t i = d ? i0 + c : i0 + 7, j = d ? j0 + 7 : j0 + c;
        if (i >= nz || j >= nx) continue;
        for (int64_t a = off[i * nx + j]; a < off[i * nx + j + 1]; a++) {
            float w;
            if (PA[a] < 0) continue;
            const int64_t b = next_(i, j, a, d, &w);
            if (REP > 0) {
                const int64_t m = (d ? j + 1 < nx : i + 1 < nz) ? i * nx + j + (d ? 1 : nx) : -1;
                float s[2];
                if (m >= 0) {
                    slope(i, j, Y[a], s);
                    const float y = Y[a] + 4 * s[d];
                    const int64_t c0 = nearest(m, y);
                    for (int64_t c = c0; c >= off[m] && c0 >= 0 && y - Y[c] < 30; c--) if (y - Y[c] > 5 && PA[c] >= 0) { if (n == cap) E = realloc(E, sizeof *E * (size_t)(cap *= 2)); E[n++] = (kw){(int64_t)PA[a] << 32 | PA[c], -REP}; }
                    for (int64_t c = c0; c < off[m + 1] && c0 >= 0 && Y[c] - y < 30; c++) if (Y[c] - y > 5 && PA[c] >= 0) { if (n == cap) E = realloc(E, sizeof *E * (size_t)(cap *= 2)); E[n++] = (kw){(int64_t)PA[a] << 32 | PA[c], -REP}; }
                }
            }
            if (b < 0 || PA[b] < 0) continue;
            if (n == cap) E = realloc(E, sizeof *E * (size_t)(cap *= 2));
            E[n++] = (kw){(int64_t)PA[a] << 32 | PA[b], w};
        }
    }
    qsort(E, (size_t)n, sizeof *E, by_k);
    int m = 0;
    for (int e = 0; e < n; e++) if (m && E[m - 1].key == E[e].key) E[m - 1].w += E[e].w; else E[m++] = E[e];
    BE[q] = E, BN[q] = m;
}
static void order(int64_t q, void *v)   /* on a block's lines: patch a above patch b, counted a pair (+: a < b above, -: below) */
{
    (void)v;
    int n = 0, cap = 4096;
    kw *E = xa(sizeof *E * (size_t)cap);
    for (int c = 0; c < 64; c++) {
        const int64_t i = q / bx * 8 + c / 8, j = q % bx * 8 + c % 8;
        if (i >= nz || j >= nx) continue;
        int h[4] = {-1, -1, -1, -1};
        for (int64_t a = off[i * nx + j]; a < off[i * nx + j + 1]; a++) {
            if (PA[a] < 0) continue;
            for (int t = 0; t < 4; t++) if (h[t] >= 0 && h[t] != PA[a]) {
                if (n == cap) E = realloc(E, sizeof *E * (size_t)(cap *= 2));
                E[n++] = h[t] < PA[a] ? (kw){(int64_t)h[t] << 32 | PA[a], 1} : (kw){(int64_t)PA[a] << 32 | h[t], -1};
            }
            h[3] = h[2], h[2] = h[1], h[1] = h[0], h[0] = PA[a];
        }
    }
    qsort(E, (size_t)n, sizeof *E, by_k);
    int m = 0;
    for (int e = 0; e < n; e++) if (m && E[m - 1].key == E[e].key) E[m - 1].w += E[e].w; else E[m++] = E[e];
    OE[q] = E, ON[q] = m;
}
/* a table of (a, b) -> value, open addressing, with removal by marking */
typedef struct { uint64_t *k; uint64_t *v; size_t cap, n; } tab;
static size_t slot_(const tab *t, uint64_t k) { size_t h = (size_t)((k * 0x9e3779b97f4a7c15ull) >> 20) & (t->cap - 1); while (t->k[h] && t->k[h] != k) h = (h + 1) & (t->cap - 1); return h; }
static uint64_t *tget(tab *t, uint64_t k) { if (!t->cap) return nullptr; const size_t h = slot_(t, k); return t->k[h] ? t->v + h : nullptr; }
static uint64_t *tput(tab *t, uint64_t k)
{
    if (2 * (t->n + 1) > t->cap) {
        tab o = *t;
        t->cap = o.cap ? 2 * o.cap : 1 << 20, t->k = xa(8 * t->cap), t->v = xa(8 * t->cap);
        for (size_t i = 0; i < o.cap; i++) if (o.k[i]) { const size_t h = slot_(t, o.k[i]); t->k[h] = o.k[i], t->v[h] = o.v[i]; }
        free(o.k), free(o.v);
    }
    const size_t h = slot_(t, k);
    if (!t->k[h]) t->k[h] = k, t->v[h] = 0, t->n++;
    return t->v + h;
}
typedef struct { int b; float w; } nb;
typedef struct { nb *e; int n, cap; } adj;
static void aadd(adj *A, int b, float w)
{
    for (int i = 0; i < A->n; i++) if (A->e[i].b == b) { A->e[i].w += w; return; }
    if (A->n == A->cap) A->e = realloc(A->e, sizeof *A->e * (size_t)(A->cap = A->cap ? 2 * A->cap : 4));
    A->e[A->n++] = (nb){b, w};
}
static void adel(adj *A, int b) { for (int i = 0; i < A->n; i++) if (A->e[i].b == b) { A->e[i] = A->e[--A->n]; return; } }
/* order between sheets: OT (a + 1, b) -> net lines a above b, as int64; OL: a sheet's others (ids of joined ones go stale) */
static tab OT;
typedef struct { int *e, n, cap; } ids;
static ids *OL;
static void oadd(int a, int b, int64_t v)
{
    const uint64_t k = ((uint64_t)a + 1) << 32 | (uint64_t)b;
    if (!tget(&OT, k)) { ids *l = OL + a; if (l->n == l->cap) l->e = realloc(l->e, 4 * (size_t)(l->cap = l->cap ? 2 * l->cap : 8)); l->e[l->n++] = b; }
    uint64_t *x = tput(&OT, k);
    *x = (uint64_t)((int64_t)*x + v);
}
static int64_t oget(int a, int b) { const uint64_t *x = tget(&OT, ((uint64_t)a + 1) << 32 | (uint64_t)b); return x ? (int64_t)*x : 0; }
typedef struct { float w; int a, b; } hp;
static hp *HP;
static size_t hn, hc;
static void push(hp x) { if (hn == hc) HP = realloc(HP, sizeof *HP * (hc = hc ? 2 * hc : 1 << 20)); size_t i = hn++; while (i && HP[(i - 1) / 2].w < x.w) HP[i] = HP[(i - 1) / 2], i = (i - 1) / 2; HP[i] = x; }
static hp pop(void) { const hp r = HP[0], x = HP[--hn]; size_t i = 0; for (;;) { size_t c = 2 * i + 1; if (c >= hn) break; if (c + 1 < hn && HP[c + 1].w > HP[c].w) c++; if (HP[c].w <= x.w) break; HP[i] = HP[c], i = c; } if (hn) HP[i] = x; return r; }
int cmd_sheets(int argc, char **argv);
int cmd_sheets(int argc, char **argv)
{
    if (argc < 5) return fprintf(stderr, "usage: stk sheets CROSS.crs FIELD.fld OUT.sht [options]\n"), 2;
    const char *alsof = nullptr;
    float mincm = 1, conf = .005f, minw = 2, swap = .02f, swapmax = 1e9f, film = 9;
    for (int i = 5; i + 1 < argc; i += 2) {
        const float v = (float)atof(argv[i + 1]);
        if (!strcmp(argv[i], "--also")) alsof = argv[i + 1]; else if (!strcmp(argv[i], "--band")) BMIN = (int)(255 * v); else if (!strcmp(argv[i], "--dev")) DEV = v; else if (!strcmp(argv[i], "--other")) OTHER = v; else if (!strcmp(argv[i], "--min")) mincm = v;
        else if (!strcmp(argv[i], "--conf")) conf = v; else if (!strcmp(argv[i], "--swap")) swap = v; else if (!strcmp(argv[i], "--swapmax")) swapmax = v; else if (!strcmp(argv[i], "--rep")) REP = v; else if (!strcmp(argv[i], "--film")) film = v; else if (!strcmp(argv[i], "--minw")) minw = v; else die("option", argv[i]);
    }
    const double t0 = now();
    long long h[7];
    FILE *f = fopen(argv[3], "rb");
    if (!f || fscanf(f, "stk1 %lld %lld %lld %lld %lld %lld", h, h + 1, h + 2, h + 3, h + 4, h + 5) != 6 || fgetc(f) != '\n') die("no field in", argv[3]);
    for (int a = 0; a < 3; a++) LO[a] = h[a], N[a] = h[a + 3];
    const size_t NC = (size_t)(N[0] * N[1] * N[2]);
    TZ = xa(2 * NC), TX = xa(2 * NC), PL = xa(NC);
    if (fseeko(f, (off_t)(5 * NC), SEEK_CUR) || fread(TZ, 2, NC, f) != NC || fread(TX, 2, NC, f) != NC || fread(PL, 1, NC, f) != NC) die("short:", argv[3]);
    fclose(f);
    if (alsof) {
        if (!(f = fopen(alsof, "rb")) || fscanf(f, "stk1 %lld %lld %lld %lld %lld %lld", h, h + 1, h + 2, h + 3, h + 4, h + 5) != 6 || fgetc(f) != '\n') die("no field in", alsof);
        for (int a = 0; a < 3; a++) AL[a] = h[a], AN[a] = h[a + 3];
        const size_t na = (size_t)(AN[0] * AN[1] * AN[2]);
        AS = xa(4 * na), AW = xa(na);
        if (fread(AS, 4, na, f) != na || fread(AW, 1, na, f) != na) die("short:", alsof);
        fclose(f);
    }
    f = fopen(argv[2], "rb");
    if (!f || fscanf(f, "crs1 %lld %lld %lld 4", h, h + 1, h + 2) != 3 || fgetc(f) != '\n') die("no crossings in", argv[2]);
    z0 = h[0], nz = h[1], nx = h[2], off = xa(8 * (size_t)(nz * nx + 1));
    if (fread(off, 8, (size_t)(nz * nx + 1), f) != (size_t)(nz * nx + 1)) die("short:", argv[2]);
    const size_t n = (size_t)off[nz * nx];
    Y = xa(4 * n), K = xa(2 * n), B = xa(n), PA = xa(4 * n);
    if (fread(Y, 4, n, f) != n || fread(K, 2, n, f) != n || fread(B, 1, n, f) != n) die("short:", argv[2]);
    fclose(f);
    bz = (nz + 7) / 8, bx = (nx + 7) / 8, NB = bz * bx, NP = xa(4 * (size_t)NB), BE = xa(sizeof *BE * (size_t)NB), BN = xa(4 * (size_t)NB);
    uw_par_for(NB, patches, nullptr);
    int64_t np = 0;
    for (int64_t q = 0; q < NB; q++) {
        const int p = NP[q];
        for (int c = 0; c < 64; c++) { const int64_t i = q / bx * 8 + c / 8, j = q % bx * 8 + c % 8; if (i < nz && j < nx) for (int64_t a = off[i * nx + j]; a < off[i * nx + j + 1]; a++) if (PA[a] >= 0) PA[a] += (int)np; }
        np += p;
    }
    char pc[1300];
    snprintf(pc, sizeof pc, "%s.ct", argv[2]);
    if (film > 0 && (f = fopen(pc, "rb"))) {
        uint8_t *g = xa(n);
        double (*m)[3] = xa(sizeof *m * (size_t)np);
        int64_t hs[16] = {0}, dn = 0;
        if (fread(g, 1, n, f) != n) die("short:", pc);
        fclose(f);
        for (size_t a = 0; a < n; a++) if (PA[a] >= 0) { double *q = m[PA[a]]; q[0]++, q[1] += g[a], q[2] += (double)g[a] * g[a]; }
        for (int64_t p = 0; p < np; p++) if (m[p][0]) { const double e = m[p][1] / m[p][0]; m[p][1] = sqrt(fmax(0, m[p][2] / m[p][0] - e * e)), hs[(int)fmin(15, m[p][1] / 3)]++; }
        for (size_t a = 0; a < n; a++) if (PA[a] >= 0 && m[PA[a]][1] < film) PA[a] = -1, dn++;
        printf("stk sheets: film and packing %.2f M crossings; patches by the CT's deviation, steps of 3:", (double)dn / 1e6);
        for (int i = 0; i < 16; i++) printf(" %lld", (long long)hs[i]);
        printf("\n"), free(g), free(m);
    }
    uw_par_for(NB, border, nullptr);
    OE = xa(sizeof *OE * (size_t)NB), ON = xa(4 * (size_t)NB), OL = xa(sizeof *OL * (size_t)np);
    if (swap < 1) uw_par_for(NB, order, nullptr);
    for (int64_t q = 0; q < NB; q++) { for (int e = 0; e < ON[q]; e++) { const int a = (int)(OE[q][e].key >> 32), b = (int)(OE[q][e].key & 0xffffffff); oadd(a, b, (int64_t)OE[q][e].w), oadd(b, a, -(int64_t)OE[q][e].w); } free(OE[q]); }
    /* a patch's lines; sheets as unions of patches */
    tab T = {0};
    int *U = xa(4 * (size_t)np), *SZ = xa(4 * (size_t)np), *BL = xa(4 * (size_t)np), *NX = xa(4 * (size_t)np), *TL = xa(4 * (size_t)np);   /* SZ: lines; BL: a patch's block; members' lists */
    for (int64_t q = 0; q < NB; q++) for (int c = 0; c < 64; c++) {
        const int64_t i = q / bx * 8 + c / 8, j = q % bx * 8 + c % 8;
        if (i < nz && j < nx) for (int64_t a = off[i * nx + j]; a < off[i * nx + j + 1]; a++) if (PA[a] >= 0) *tput(&T, ((uint64_t)PA[a] + 1) << 32 | (uint64_t)q) |= 1ull << c, SZ[PA[a]]++, BL[PA[a]] = (int)q;
    }
    adj *A = xa(sizeof *A * (size_t)np);
    int64_t ne = 0;
    for (int64_t q = 0; q < NB; q++) { for (int e = 0; e < BN[q]; e++) { const int a = (int)(BE[q][e].key >> 32), b = (int)(BE[q][e].key & 0xffffffff); aadd(A + a, b, BE[q][e].w), aadd(A + b, a, BE[q][e].w); ne++; if (BE[q][e].w > 0) push((hp){BE[q][e].w, a, b}); } free(BE[q]); }
    for (int i = 0; i < np; i++) U[i] = i, NX[i] = -1, TL[i] = i;
    const double t1 = now();
    int64_t joined = 0, refused = 0, swaps = 0;
    double rw = 0;
    while (hn) {
        const hp x = pop();
        if (x.w < minw) break;
        int a = x.a, b = x.b;
        if (U[a] != a || U[b] != b) continue;
        float w = -1;
        const adj *s = A[a].n < A[b].n ? A + a : A + b;
        const int o = s == A + a ? b : a;
        for (int i = 0; i < s->n; i++) if (s->e[i].b == o) w = s->e[i].w;
        if (w != x.w) continue;   /* an old one: the pair was put in again with its new weight */
        if (SZ[a] < SZ[b]) { const int t = a; a = b, b = t; }
        /* b into a: lines held by both */
        const int lim = (int)fmaxf(3, conf * (float)SZ[b]);
        int bad = 0;
        for (int p = b; p >= 0 && bad <= lim; p = NX[p]) {   /* (a block can come up twice: its lines are then counted twice, which only refuses sooner) */
            const uint64_t *mb = tget(&T, ((uint64_t)b + 1) << 32 | (uint64_t)BL[p]), *ma = tget(&T, ((uint64_t)a + 1) << 32 | (uint64_t)BL[p]);
            if (mb && ma) bad += __builtin_popcountll(*ma & *mb);
        }
        if (bad > lim) { adel(A + a, b), adel(A + b, a), refused++, rw += w; continue; }
        int64_t sw = 0;
        const int64_t slim = (int64_t)fmaxf(8, fminf(swapmax, swap * (float)SZ[b]));
        for (int i = 0; i < OL[b].n && swap < 1; i++) {
            const int c = OL[b].e[i];
            if (U[c] != c || c == a) continue;
            const int64_t p = oget(b, c), q = oget(a, c);
            if ((p > 0 && q < 0) || (p < 0 && q > 0)) sw += llabs(p) < llabs(q) ? llabs(p) : llabs(q);
        }
        if (sw > slim) { adel(A + a, b), adel(A + b, a), swaps++, rw += w; continue; }
        for (int i = 0; i < OL[b].n; i++) { const int c = OL[b].e[i]; if (U[c] != c || c == a) continue; const int64_t p = oget(b, c); oadd(a, c, p), oadd(c, a, -p); }
        free(OL[b].e), OL[b] = (ids){0};
        for (int p = b; p >= 0; p = NX[p]) { const uint64_t *mb = tget(&T, ((uint64_t)b + 1) << 32 | (uint64_t)BL[p]); const uint64_t m = *mb; *tput(&T, ((uint64_t)a + 1) << 32 | (uint64_t)BL[p]) |= m; }
        U[b] = a, SZ[a] += SZ[b], NX[TL[a]] = b, TL[a] = TL[b], joined++;
        adel(A + a, b), adel(A + b, a);
        for (int i = 0; i < A[b].n; i++) {
            const int c = A[b].e[i].b;
            adel(A + c, b), aadd(A + a, c, A[b].e[i].w), aadd(A + c, a, A[b].e[i].w);
            for (int k = 0; k < A[c].n; k++) if (A[c].e[k].b == a) { if (A[c].e[k].w > 0) push((hp){A[c].e[k].w, a, c}); break; }
        }
        free(A[b].e), A[b] = (adj){0};
    }
    printf("stk sheets: %.1f M crossings, %lld patches, %lld links between them; %lld joins, %lld refused for lying twice, %lld for order (weight %.0f), %.0f + %.0f s\n", (double)n / 1e6, (long long)np, (long long)ne, (long long)joined, (long long)refused, (long long)swaps, rw, t1 - t0, now() - t1);
    /* out */
    const float cm2 = 16 * 8.139e-4f * 8.139e-4f;
    int ns = 0;
    int *id = xa(4 * (size_t)np);
    int64_t *cnt = xa(8 * (size_t)np);
    for (int i = 0; i < np; i++) id[i] = U[i] == i && (float)SZ[i] * cm2 >= mincm ? ns++ : -1;
    for (int i = 0; i < np; i++) { int r = i; while (U[r] != r) r = U[r]; U[i] = r; }
    int64_t *st = xa(8 * (size_t)(ns + 1)), kept = 0, all = 0, pairs = 0, tears = 0;
    int *seen = xa(4 * (size_t)ns);   /* neighbouring lines of one sheet: over 5 voxels off the slope is a tear, the mark of a hop */
    for (int64_t l = 0; l < nz * nx; l++) for (int d = 0; d < 2; d++) {
        const int64_t i = l / nx, j = l % nx;
        if (d ? j + 1 >= nx : i + 1 >= nz) continue;
        const int64_t m = l + (d ? 1 : nx);
        for (int64_t a = off[m]; a < off[m + 1]; a++) if (PA[a] >= 0 && id[U[PA[a]]] >= 0) seen[id[U[PA[a]]]] = (int)(a - off[m]) + 1;
        for (int64_t a = off[l]; a < off[l + 1]; a++) if (PA[a] >= 0 && id[U[PA[a]]] >= 0 && seen[id[U[PA[a]]]]) { float s[2]; slope(i, j, Y[a], s); const float e = fabsf(Y[off[m] + seen[id[U[PA[a]]]] - 1] - Y[a] - 4 * s[d]); pairs++, tears += e > 5 + 2 * fabsf(s[d]); }
        for (int64_t a = off[m]; a < off[m + 1]; a++) if (PA[a] >= 0 && id[U[PA[a]]] >= 0) seen[id[U[PA[a]]]] = 0;
    }
    for (size_t a = 0; a < n; a++) if (PA[a] >= 0) { const int s = id[U[PA[a]]]; all++; if (s >= 0) cnt[s]++, kept++; }
    for (int s = 0; s < ns; s++) st[s + 1] = st[s] + cnt[s];
    int32_t *I = xa(4 * (size_t)kept), *J = xa(4 * (size_t)kept);
    int64_t *w = xa(8 * (size_t)ns), *at = xa(8 * (size_t)kept);
    int (*hk)[1024] = xa(sizeof *hk * (size_t)ns);
    for (int64_t l = 0; l < nz * nx; l++) for (int64_t a = off[l]; a < off[l + 1]; a++) if (PA[a] >= 0) { const int s = id[U[PA[a]]]; if (s >= 0) { const int64_t p = st[s] + w[s]++; at[p] = a, I[p] = (int32_t)(l / nx), J[p] = (int32_t)(l % nx), hk[s][(K[a] + 512) & 1023]++; } }
    if (!(f = fopen(argv[4], "wb"))) die("cannot write", argv[4]);
    fprintf(f, "sht2 %lld %lld %lld 4 %d\n", (long long)z0, (long long)nz, (long long)nx, ns);
    double big = 0;
    for (int s = 0; s < ns; s++) {
        const int64_t m = cnt[s];
        int32_t k = 0;
        for (int i = 0; i < 1024; i++) if (hk[s][i] > hk[s][k]) k = i;
        k -= 512;
        float *y = xa(4 * (size_t)m);
        uint8_t *b = xa((size_t)m);
        for (int64_t i = 0; i < m; i++) y[i] = Y[at[st[s] + i]], b[i] = B[at[st[s] + i]];
        fwrite(&m, 8, 1, f), fwrite(&k, 4, 1, f), fwrite(I + st[s], 4, (size_t)m, f), fwrite(J + st[s], 4, (size_t)m, f), fwrite(y, 4, (size_t)m, f), fwrite(b, 1, (size_t)m, f), fwrite(at + st[s], 8, (size_t)m, f), free(y), free(b);
        big += (double)m * cm2;
    }
    if (fclose(f)) die("cannot write", argv[4]);
    printf("stk sheets: %d sheets of %.1f cm2 and more, %.0f cm2 seen along y, %.1f %% of the crossings with a band; tears %.4f %% of neighbouring lines\n", ns, mincm, big, 100. * (double)kept / (double)(all + 1), 100. * (double)tears / (double)(pairs + 1));
    return 0;
}
