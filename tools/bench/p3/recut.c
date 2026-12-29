/* recut HOME/K J/K.g NZ NY NX SZ,SY,SX LAM OUT: a packed slab's patches (compact.py) cut a second time, in blocks of 16 cells moved by SZ,SY,SX (0 .. 15) against the first, from the same votes: no card (docs/wsm.md, "A second grid").
   NZ NY NX in cells. HOME/K.lab.u8.zst .labt.zst .dphi.zst are read; J/K.g: the slab's links, turned blocks put right or not.
   A new patch: the cells of one new block that hang together, over faces inside one old patch or over faces between two old patches whose link says "one sheet, no step" (24 cells and more, as uw vote).
   Its links: every face between two new patches, by the phase and by the step the old graph gives that pair of old patches; the weight as uw vote's, 1 - 2 |v - s|, times LAM over to the next sheet, times how sure the old patch's own links were a face (uw vote also has the cubes' agreement there: not kept).
   OUT.lab.u8 (0 none, else the place in its block's list), OUT.labt ("uwl2 BZ BY BX SZ SY SX", then as uwl1), OUT.lnk (a b k w), OUT.map (old new cells) */
#include <math.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef struct { int32_t a, b, k; float w; } lnk;
static void die(const char *m) { fprintf(stderr, "recut: %s\n", m), exit(1); }
static void *xa(size_t n) { void *p = calloc(1, n ? n : 1); if (!p) die("no memory"); return p; }
static void *un(const char *pre, const char *e, size_t *n)   /* n 0: all of it */
{
    char c[900]; snprintf(c, sizeof c, "zstd -q -d -f -c '%s.%s.zst'", pre, e);
    FILE *f = popen(c, "r"); if (!f) die(c);
    size_t cap = *n ? *n : 1u << 26, m = 0; char *b = malloc(cap); if (!b) die("no memory");
    for (;;) { size_t r = fread(b + m, 1, cap - m, f); m += r; if (!r) break; if (m == cap) { if (*n) break; cap *= 2; if (!(b = realloc(b, cap))) die("no memory"); } }
    if (*n && m != *n) die("short stream"); *n = m, pclose(f); return b;
}
static int by(const void *p, const void *q) { const lnk *x = p, *y = q; return x->a != y->a ? (x->a < y->a ? -1 : 1) : x->b != y->b ? (x->b < y->b ? -1 : 1) : (x->k > y->k) - (x->k < y->k); }
static int64_t merge(lnk *l, int64_t n) { qsort(l, (size_t)n, sizeof *l, by); int64_t m = 0; for (int64_t i = 0; i < n; i++) if (m && !by(&l[m - 1], &l[i])) l[m - 1].w += l[i].w; else l[m++] = l[i]; return m; }
typedef struct { lnk *l; int64_t n, c; } list;
static void add(list *q, lnk e) { if (q->n == q->c) { q->c = q->c ? 2 * q->c : 1 << 16; if (!(q->l = realloc(q->l, (size_t)q->c * sizeof e))) die("no memory"); } q->l[q->n++] = e; }
static int N[3], S[3], B[3]; static uint8_t *L; static int8_t *P; static int64_t *AT; static int32_t *TB; static int OB[3];
static lnk *E; static int64_t ne, *HD; static float LAM, *Q;
static inline int old(int z, int y, int x, int64_t i) { return L[i] ? TB[AT[((int64_t)(z >> 4) * OB[1] + (y >> 4)) * OB[2] + (x >> 4)] + L[i] - 1] : -1; }
static inline int nb(int z, int y, int x) { return ((z + S[0]) >> 4) * B[1] * B[2] + ((y + S[1]) >> 4) * B[2] + ((x + S[2]) >> 4); }
/* the step of the number from a cell of old patch a to one of b, and the face's weight without sureness; 0: no link. HD: first link of each a (the graph holds a < b, sorted) */
static int step(int a, int b, int d, int *k, float *w)
{
    const int s = (int)lrintf((float)d / 254), as = abs(s); if (as > 1) return 0;
    *w = fmaxf(1 - 2 * fabsf((float)d / 254 - (float)s), .02f) * (s ? LAM : 1);
    if (a == b) { *k = 0; if (s) return 0; return 1; }
    const int f = a > b, p = f ? b : a, q = f ? a : b; int best = 99, got = 0; float bw = -1;
    int64_t lo = HD[p], hi = HD[p + 1]; while (lo < hi) { const int64_t m = (lo + hi) / 2; if (E[m].b < q) lo = m + 1; else hi = m; }
    for (int64_t i = lo; i < HD[p + 1] && E[i].b == q; i++) { const int c = f ? -E[i].k : E[i].k, r = c == -s ? 0 : c == s ? 1 : 2 + abs(c); if (r < best || (r == best && E[i].w > bw)) best = r, bw = E[i].w, *k = c, got = 1; }
    return got;
}
static int find(int *u, int i) { while (u[i] != i) i = u[i] = u[u[i]]; return i; }
int main(int c, char **v)
{
    if (c != 9) die("usage: recut HOME/K J/K.g NZ NY NX SZ,SY,SX LAM OUT");
    for (int d = 0; d < 3; d++) N[d] = atoi(v[3 + d]); if (sscanf(v[6], "%d,%d,%d", S, S + 1, S + 2) != 3) die("shift"); LAM = (float)atof(v[7]);
    const size_t pl = (size_t)N[1] * (size_t)N[2], n3 = pl * (size_t)N[0]; size_t n = n3, m = 0; L = un(v[1], "lab.u8", &n); n = n3; P = un(v[1], "dphi", &n); char *t = un(v[1], "labt", &m);
    int np = 0; { char *e = memchr(t, '\n', 80); if (!e || sscanf(t, "uwl1 %d %d %d", OB, OB + 1, OB + 2) != 3) die("labt"); e++; const size_t nb_ = (size_t)OB[0] * (size_t)OB[1] * (size_t)OB[2] + 1; AT = xa(8 * nb_), memcpy(AT, e, 8 * nb_); const size_t nt = (m - (size_t)(e - t) - 8 * nb_) / 4; TB = xa(4 * nt), memcpy(TB, e + 8 * nb_, 4 * nt); for (size_t i = 0; i < nt; i++) if (TB[i] >= np) np = TB[i] + 1; free(t); }
#pragma omp parallel for collapse(2)
    for (int z = 0; z < N[0]; z++) for (int y = 0; y < N[1]; y++) { int8_t *p = P + (size_t)z * pl + (size_t)y * (size_t)N[2]; for (int x = 1; x < N[2]; x++) p[x] = (int8_t)(p[x] + p[x - 1]); }
    { FILE *f = fopen(v[2], "rb"); long long a = 0, b = 0; if (!f || fscanf(f, "uwv1 %lld %lld", &a, &b) != 2 || fgetc(f) != '\n') die(v[2]); fseeko(f, 4 * a, SEEK_CUR); lnk *G = malloc(sizeof *G * (size_t)b); if (fread(G, sizeof *G, (size_t)b, f) != (size_t)b) die("short graph"); fclose(f); for (long long i = 0; i < b; i++) if (G[i].a < np && G[i].b < np) { if (G[i].a > G[i].b) G[i] = (lnk){G[i].b, G[i].a, -G[i].k, G[i].w}; G[ne++] = G[i]; } E = G; ne = merge(E, ne); HD = xa(8 * ((size_t)np + 2)); for (int64_t i = 0; i < ne; i++) HD[E[i].a + 1]++; for (int i = 0; i < np; i++) HD[i + 1] += HD[i]; }
    for (int d = 0; d < 3; d++) B[d] = (N[d] + S[d] + 15) >> 4;
    /* how sure an old patch's links are, a face: their weight over what the phase alone gives */
    Q = xa(4 * (size_t)np); double *W0 = xa(8 * (size_t)np), *W1 = xa(8 * (size_t)np); const size_t sd[3] = {pl, (size_t)N[2], 1};
#pragma omp parallel for schedule(dynamic, 4)
    for (int z = 0; z < N[0]; z++) for (int y = 0; y < N[1]; y++) for (int x = 0; x < N[2]; x++) { const size_t i = (size_t)z * pl + (size_t)y * (size_t)N[2] + (size_t)x; if (!L[i]) continue; const int g[3] = {z, y, x}, a = old(z, y, x, (int64_t)i); for (int d = 0; d < 3; d++) if (g[d] + 1 < N[d] && L[i + sd[d]]) { const int b = old(z + (d == 0), y + (d == 1), x + (d == 2), (int64_t)(i + sd[d])); int k; float w; if (a == b || !step(a, b, P[i + sd[d]] - P[i], &k, &w)) continue;
#pragma omp atomic
        W1[a] += w;
#pragma omp atomic
        W1[b] += w; } }
    double s0 = 0, s1 = 0; for (int64_t i = 0; i < ne; i++) W0[E[i].a] += E[i].w, W0[E[i].b] += E[i].w; for (int i = 0; i < np; i++) s0 += W0[i], s1 += W1[i]; const double mean = s0 / s1;
    for (int i = 0; i < np; i++) Q[i] = (float)fmin((W0[i] + 5 * mean) / (W1[i] + 5), 1.);
    printf("old: %d patches, %lld links; a face weighs %.3f of what the phase alone gives\n", np, (long long)ne, mean);
    uint8_t *M = xa(n3); const int nbl = B[0] * B[1] * B[2]; int64_t *at = xa(8 * ((size_t)nbl + 1)); size_t lost = 0, had = 0; int over = 0;
#pragma omp parallel for collapse(2) schedule(dynamic, 8) reduction(+ : lost, had, over)
    for (int bz = 0; bz < B[0]; bz++) for (int by_ = 0; by_ < B[1]; by_++) for (int bx = 0; bx < B[2]; bx++) {
        int u[4096], o[4096], cn[4096], lo[3], hi[3], bb[3] = {bz, by_, bx}, any = 0; for (int d = 0; d < 3; d++) lo[d] = bb[d] * 16 - S[d], hi[d] = lo[d] + 16 < N[d] ? lo[d] + 16 : N[d];
#define EACH for (int z = lo[0] < 0 ? 0 : lo[0]; z < hi[0]; z++) for (int y = lo[1] < 0 ? 0 : lo[1]; y < hi[1]; y++) for (int x = lo[2] < 0 ? 0 : lo[2]; x < hi[2]; x++)
#define J_ (((z - lo[0]) * 16 + y - lo[1]) * 16 + x - lo[2])
#define I_ ((size_t)z * pl + (size_t)y * (size_t)N[2] + (size_t)x)
        for (int i = 0; i < 4096; i++) u[i] = i, o[i] = -1, cn[i] = 0;
        EACH { o[J_] = old(z, y, x, (int64_t)I_), any |= o[J_] >= 0; }
        if (!any) continue;
        const int js[3] = {256, 16, 1};
        EACH if (o[J_] >= 0) { const int j = J_, g[3] = {z, y, x}; had++; for (int d = 0; d < 3; d++) if (g[d] + 1 < hi[d] && o[j + js[d]] >= 0) { const int a = o[j], b = o[j + js[d]], e = P[I_ + sd[d]] - P[I_]; int k; float w; if (a != b && (abs(e) > 127 || !step(a, b, e, &k, &w) || k || w * sqrtf(Q[a] * Q[b]) <= .1f)) continue; const int p = find(u, j), q = find(u, j + js[d]); if (p != q) u[p > q ? p : q] = p > q ? q : p; } }
        for (int i = 0; i < 4096; i++) if (o[i] >= 0) cn[find(u, i)]++;
        int r = 0; for (int i = 0; i < 4096; i++) if (o[i] >= 0 && u[i] == i) { if (cn[i] >= 24 && r < 255) cn[i] = -(++r); else lost += (size_t)cn[i], over += cn[i] >= 24, cn[i] = 0; }
        EACH if (o[J_] >= 0) { const int q = cn[find(u, J_)]; M[I_] = q < 0 ? (uint8_t)-q : 0; }
        at[bz * B[1] * B[2] + by_ * B[2] + bx + 1] = r;
    }
    for (int i = 0; i < nbl; i++) at[i + 1] += at[i]; const int64_t nn = at[nbl]; list *l = xa(sizeof *l * (size_t)N[0]), *mp = xa(sizeof *mp * (size_t)N[0]);
#pragma omp parallel for schedule(dynamic, 2)
    for (int z = 0; z < N[0]; z++) {
        for (int y = 0; y < N[1]; y++) for (int x = 0; x < N[2]; x++) { const size_t i = I_; if (!M[i]) continue; const int g[3] = {z, y, x}, a = (int)(at[nb(z, y, x)] + M[i] - 1), p = old(z, y, x, (int64_t)i); add(&mp[z], (lnk){p, a, 0, 1});
            for (int d = 0; d < 3; d++) if (g[d] + 1 < N[d] && M[i + sd[d]]) { const int y1 = y + (d == 1), x1 = x + (d == 2), z1 = z + (d == 0), b = (int)(at[nb(z1, y1, x1)] + M[i + sd[d]] - 1), q = old(z1, y1, x1, (int64_t)(i + sd[d])); int k; float w; if (a == b || !step(p, q, P[i + sd[d]] - P[i], &k, &w)) continue; w *= sqrtf(Q[p] * Q[q]); add(&l[z], a < b ? (lnk){a, b, k, w} : (lnk){b, a, -k, w}); } }
        l[z].n = merge(l[z].l, l[z].n), mp[z].n = merge(mp[z].l, mp[z].n);
    }
    char f[900]; FILE *o; int64_t tot[2] = {0};
#define OPEN(e) (snprintf(f, sizeof f, "%s.%s", v[8], e), (o = fopen(f, "wb")) ? (void)0 : die(f))
#define SHUT if (fclose(o)) die(f)
    for (int q = 0; q < 2; q++) { list *g = q ? mp : l, a = {0}; int64_t was = 0; for (int z = 0; z < N[0]; z++) { a.l = realloc(a.l, sizeof(lnk) * (size_t)(a.n + g[z].n + 1)); memcpy(a.l + a.n, g[z].l, sizeof(lnk) * (size_t)g[z].n), a.n += g[z].n, free(g[z].l); if (z % 16 == 15 || z == N[0] - 1) a.n = was + merge(a.l + was, a.n - was), was = a.n; } a.n = merge(a.l, a.n); tot[q] = a.n; OPEN(q ? "map" : "lnk"); fwrite(a.l, sizeof(lnk), (size_t)a.n, o); SHUT; free(a.l); }
    OPEN("lab.u8"); for (size_t i = 0; i < n3; i += 1u << 28) fwrite(M + i, 1, n3 - i < 1u << 28 ? n3 - i : 1u << 28, o); SHUT;
    OPEN("labt"); fprintf(o, "uwl2 %d %d %d %d %d %d\n", B[0], B[1], B[2], S[0], S[1], S[2]); fwrite(at, 8, (size_t)nbl + 1, o); int32_t *id = xa(4 * (size_t)(nn + 1)); for (int64_t i = 0; i < nn; i++) id[i] = (int32_t)i; fwrite(id, 4, (size_t)nn, o); SHUT;
    printf("new: %lld patches, %lld links, %lld pairs old and new; cells %zu, of them left out %.4f; patches over 255 in a block: %d\n", (long long)nn, (long long)tot[0], (long long)tot[1], had, (double)lost / (double)had, over); return 0;
}
