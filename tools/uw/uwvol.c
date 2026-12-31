/* uw unvote DIR VOTES --dim NZ,NY,NX
   a published slab (representations/predictions/windings/.../slabNN: *.zst) unpacked: VOTES.g, .lab.u8, .labt, .pap and .phi.i8, whose steps along x are added up.
   uw strip MAP UMB VOTES OUT --org Z,Y,X --dim NZ,NY,NX [--sense -1] [--leave BOXES.tsv]
   the whole turns of an unwrapped strip (MAP: unroll.map, tools/strips.py; UMB: lines z y x, voxels) given to the patches of a slab kept with uw vote (VOTES.g, .lab.u8, .labt, .phi.i8): OUT.g, for
   uw solve OUT.g OUT.n, whose numbers uw paint takes.
   A node of the strip has the number SENSE (A - a) / 2 pi: A its angle about the centre line carried on between neighbours that lie side by side, a the angle itself (-pi .. pi): the vote's own numbers, cut behind the centre line.
   Over a jump nothing is carried: each unbroken piece of strip, inside tiles of 64 x 64 nodes, goes into the solve as one more node with a number of its own, tied to the next tiles' by every pair of neighbours (weight 1): where turns are
   pressed a few neighbours lie on the next sheet, and a piece carried on over the whole strip took one number for several turns.
   Every node called trusted (weight 4) or likely (1), and claimed by no second place, votes for the patch it lies in, the more the nearer its phase is to a sheet's middle. The solve may overrule it. --leave: boxes (z0 z1 y0 y1 x0 x1 after three columns, flat-slips.tsv) whose nodes say nothing.
   uw quick GRAPH NUMBERS: uw solve's sum made small in seconds, not the least there is: every node goes where half the weight of its links lies on each side, then what agrees is joined and moves as one, level by level.
   With VOTES `-` the strip alone: OUT.nodes, its nodes in the slab with their pieces, for uw pair; no net's word but the strip's own.
   uw pair NODES - OUT --org --dim --umb [--sense]
   the graph of the pieces: ties along the strip, and from every node outwards the next sheet of strip, a turn on (OUT.g, for uw quick)
   uw pair NODES NUMBERS OUT --org --dim --umb [--sense]
   OUT.w.i32 as uw paint's: between a sheet and the next one out, where they are one turn apart, the winding rises evenly by one; for uw fill.
   uw paint VOTES NUMBERS OUT --org Z,Y,X --dim NZ,NY,NX --umb UMB [--sense -1] [--pap FILE]
   the dense winding: OUT.w.i32 on cells of 2 voxels, turns x 65536: number + phase + SENSE a / 2 pi, one value that runs on over the cut; INT32_MIN: none. Whole + SENSE a / 2 pi is a sheet's middle.
   --pap: a bit a cell, papyrus (compact.py's): how much of it has a value. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <zstd.h>
#include "uwout.h"
#include "uwpar.h"
typedef struct { int a, b, k; float w; } vedge;
typedef struct { float p[3], th; int comp, m, c, r; } snode;   /* a strip's node: voxels, its angle, its piece, whole turns against the piece's first; column and row */
static int64_t O[3], D[3];
static double (*U)[3];
static int nu, SN = -1;
static _Noreturn void die(const char *a, const char *b) { fprintf(stderr, "uw strip/paint: %s %s\n", a, b), exit(1); }
static void *xm(size_t n) { void *p = calloc(n ? n : 1, 1); if (!p) die("no memory", ""); return p; }
static void umb(const char *p)
{
    FILE *f = fopen(p, "r"); double a[3]; if (!f) die("cannot read", p);
    U = xm(24 * 100000);
    while (nu < 100000 && fscanf(f, "%lf %lf %lf", a, a + 1, a + 2) == 3) memcpy(U[nu++], a, 24);
    fclose(f); if (nu < 2) die("no centre line in", p);
}
static void mid(double z, double *y, double *x)
{
    int a = 0, b = nu - 1; if (z <= U[0][0]) { *y = U[0][1], *x = U[0][2]; return; } if (z >= U[b][0]) { *y = U[b][1], *x = U[b][2]; return; }
    while (b - a > 1) { const int m = (a + b) / 2; if (U[m][0] <= z) a = m; else b = m; }
    const double t = (z - U[a][0]) / (U[b][0] - U[a][0]); *y = U[a][1] + t * (U[b][1] - U[a][1]), *x = U[a][2] + t * (U[b][2] - U[a][2]);
}
static void three(const char *s, int64_t *v) { long long a, b, c; if (sscanf(s, "%lld,%lld,%lld", &a, &b, &c) != 3) die("three numbers, not", s); v[0] = a, v[1] = b, v[2] = c; }
static void *whole(const char *pre, const char *ext, size_t n, size_t *got)   /* n 0: all of it */
{
    char p[900]; snprintf(p, sizeof p, "%s%s", pre, ext); FILE *f = fopen(p, "rb"); if (!f) die("cannot read", p);
    fseeko(f, 0, SEEK_END); const size_t s = (size_t)ftello(f); fseeko(f, 0, SEEK_SET); if (n && s != n) die("another size than its slab:", p);
    char *b = xm(s); for (size_t i = 0; i < s;) { const size_t r = fread(b + i, 1, s - i < 1u << 28 ? s - i : 1u << 28, f); if (!r) die("short:", p); i += r; }
    fclose(f); if (got) *got = s; return b;
}
static const char *VD, *VO;
static void unv(int64_t i, void *v)
{
    (void)v; static const char *E[5] = {"dphi", "lab.u8", "g", "labt", "pap"}; char p[900], q[900]; snprintf(p, sizeof p, "%s/%s.zst", VD, E[i]), snprintf(q, sizeof q, "%s.%s", VO, i ? E[i] : "phi.i8");
    FILE *f = fopen(p, "rb"); if (!f) die("cannot read", p); FILE *o = uw_new(q, "wb"); const size_t ni = 1 << 20, no = 1 << 22; char *a = xm(ni), *b = xm(no); ZSTD_DStream *s = ZSTD_createDStream(); size_t r = 1, n; int64_t at = 0; int8_t sum = 0;
    while ((n = fread(a, 1, ni, f)) > 0) for (ZSTD_inBuffer I = {a, n, 0}; I.pos < I.size;) {
        ZSTD_outBuffer T = {b, no, 0}; r = ZSTD_decompressStream(s, &T, &I); if (ZSTD_isError(r)) die("does not unpack:", p);
        if (!i) for (size_t k = 0; k < T.pos; k++) { if (at++ % D[2] == 0) sum = 0; sum = (int8_t)(sum + b[k]), b[k] = sum; }
        fwrite(b, 1, T.pos, o); while (T.pos == no) { T.pos = 0, r = ZSTD_decompressStream(s, &T, &I); if (ZSTD_isError(r)) die("does not unpack:", p); if (!i) for (size_t k = 0; k < T.pos; k++) { if (at++ % D[2] == 0) sum = 0; sum = (int8_t)(sum + b[k]), b[k] = sum; } fwrite(b, 1, T.pos, o); }
    }
    if (r) die("ends too early:", p);
    if (!i && at != D[0] * D[1] * D[2]) die("another size than its slab:", p);
    ZSTD_freeDStream(s), free(a), free(b), fclose(f), uw_end(o, q);
}
int cmd_unvote(int argc, char **argv);
int cmd_unvote(int argc, char **argv)
{
    if (argc != 6 || strcmp(argv[4], "--dim")) return fprintf(stderr, "usage: uw unvote DIR VOTES --dim NZ,NY,NX\n"), 2;
    three(argv[5], D); for (int a = 0; a < 3; a++) D[a] /= 2; VD = argv[2], VO = argv[3]; uw_par_for(5, unv, nullptr); return 0;
}
static uint8_t *LB; static int8_t *PH; static int64_t *AT, BY, BX; static int *TB;
static void votes(const char *pre)
{
    const size_t n = (size_t)(D[0] * D[1] * D[2]); LB = whole(pre, ".lab.u8", n, nullptr), PH = whole(pre, ".phi.i8", n, nullptr);
    char *t = whole(pre, ".labt", 0, nullptr); long long z, y, x; int k = 0; if (sscanf(t, "uwl1 %lld %lld %lld%n", &z, &y, &x, &k) != 3 || z != (D[0] + 15) / 16 || y != (D[1] + 15) / 16 || x != (D[2] + 15) / 16) die("another slab's table:", pre);
    const int64_t m = z * y * x + 1; AT = xm(8 * (size_t)m); memcpy(AT, t + k + 1, 8 * (size_t)m); TB = xm(4 * (size_t)AT[m - 1]); memcpy(TB, t + k + 1 + 8 * m, 4 * (size_t)AT[m - 1]); free(t), BY = y, BX = x;
}
static inline int patch(int64_t z, int64_t y, int64_t x) { const int64_t i = (z * D[1] + y) * D[2] + x; return LB[i] ? TB[AT[((z >> 4) * BY + (y >> 4)) * BX + (x >> 4)] + LB[i] - 1] : -1; }

static const char *js(const char *h, const char *key) { char q[40]; snprintf(q, sizeof q, "\"%s\":", key); const char *p = strstr(h, q); if (!p) die("the map's first line has no", key); return p + strlen(q); }
static uint8_t *unz(FILE *f, int64_t n, size_t want) { void *b = xm((size_t)n); if (fread(b, 1, (size_t)n, f) != (size_t)n) die("the map is short", ""); uint8_t *o = xm(want); const size_t r = ZSTD_decompress(o, want, b, (size_t)n); if (ZSTD_isError(r) || r != want) die("the map does not unpack", ""); free(b); return o; }
static int cmpe(const void *a, const void *b) { const vedge *x = a, *y = b; return x->a != y->a ? (x->a < y->a ? -1 : 1) : x->b != y->b ? (x->b < y->b ? -1 : 1) : (x->k > y->k) - (x->k < y->k); }
static int heavy(const void *a, const void *b) { const vedge *x = a, *y = b; return x->w != y->w ? (x->w > y->w ? -1 : 1) : cmpe(a, b); }
static int down(const void *a, const void *b) { const int64_t x = *(const int64_t *)a, y = *(const int64_t *)b; return (x < y) - (x > y); }
static int *PA, *MM;   /* union-find with whole steps: MM[i] = value of i less its root's, once top(i) was asked */
static int top(int i)
{
    int r = i, s = 0; while (PA[r] != r) s += MM[r], r = PA[r];
    while (PA[i] != r && i != r) { const int n = PA[i], m = MM[i]; PA[i] = r, MM[i] = s, s -= m, i = n; }
    return r;
}
static int tie(int a, int b, int k)   /* b is k more than a; 1: they were tied before, and by another step */
{
    const int p = top(a), q = top(b), d = (p == a ? 0 : MM[a]) + k - (q == b ? 0 : MM[b]); if (p == q) return d != 0;
    if (p < q) PA[q] = p, MM[q] = d; else PA[p] = q, MM[p] = -d;
    return 0;
}
int cmd_strip(int argc, char **argv);
int cmd_strip(int argc, char **argv)
{
    if (argc < 6) return fprintf(stderr, "usage: the head of uwvol.c\n"), 2;
    double (*L)[6] = nullptr; int nl = 0;
    for (int i = 6; i + 1 < argc; i += 2) if (!strcmp(argv[i], "--org")) three(argv[i + 1], O); else if (!strcmp(argv[i], "--dim")) three(argv[i + 1], D); else if (!strcmp(argv[i], "--sense")) SN = atoi(argv[i + 1]); else if (!strcmp(argv[i], "--leave")) {
        FILE *f = fopen(argv[i + 1], "r"); char s[1000]; L = xm(48 * 10000); if (!f || !fgets(s, sizeof s, f)) die("cannot read", argv[i + 1]);
        while (nl < 10000 && fgets(s, sizeof s, f)) nl += sscanf(s, "%*s %*s %*s %lf %lf %lf %lf %lf %lf", L[nl], L[nl] + 1, L[nl] + 2, L[nl] + 3, L[nl] + 4, L[nl] + 5) == 6;
        fclose(f);
    } else die("what is", argv[i]);
    if (D[0] < 2 || SN * SN != 1) die("--org and --dim are needed", ""); for (int a = 0; a < 3; a++) { if (D[a] % 2 || O[a] % 2) die("a slab lies on whole cells", ""); D[a] /= 2; }
    umb(argv[3]); const bool alone = !strcmp(argv[4], "-"); if (!alone) votes(argv[4]);
    FILE *f = fopen(argv[2], "rb"); static char hd[1 << 16]; if (!f || !fgets(hd, sizeof hd, f)) die("cannot read", argv[2]);
    const int64_t H = atoll(js(hd, "h")), W = atoll(js(hd, "w")), B = atoll(js(hd, "block")); const float sc = strtof(js(hd, "scale"), nullptr); const int nb = (int)((W + B - 1) / B); int64_t *zl = xm(8 * (size_t)nb), sum = 0;
    { const char *p = strchr(js(hd, "xyz"), '['); for (int i = 0; i < nb; i++) { char *e; zl[i] = strtoll(p + 1, &e, 10), sum += zl[i], p = e; } }
    const off_t at = ftello(f); fseeko(f, at + sum, SEEK_SET); const char *mp = js(hd, "maps"); const int64_t gl = atoll(js(mp, "g")), tl = atoll(js(mp, "two"));   /* g and two come first */
    if (strstr(mp, "\"g\"") > strstr(mp, "\"two\"")) die("the map's layers lie in another order", "");
    uint8_t *G = unz(f, gl, (size_t)(H * W)), *T2 = unz(f, tl, (size_t)(H * W)); fseeko(f, at, SEEK_SET);
    /* pieces of strip: neighbours under NEAR voxels apart lie on one sheet, so the angle runs on between them; MM: whole turns of a node against its piece's first */
    enum { NEAR = 16, TILE = 64 }; typedef struct { int a, b, k; } step; step *J = nullptr; int64_t nj = 0, cj = 0;
    const int64_t NN_ = H * W; if (NN_ > INT32_MAX) die("a strip of over 2^31 nodes", "");
    PA = xm(4 * (size_t)NN_), MM = xm(4 * (size_t)NN_); float *th = xm(4 * (size_t)H), *lt = xm(4 * (size_t)H); double (*pt)[3] = xm(24 * (size_t)H), (*lp)[3] = xm(24 * (size_t)H); bool *ok = xm((size_t)H), *was = xm((size_t)H);
    snode *K = nullptr; int64_t nk = 0, ck = 0; typedef struct { int n, t; int16_t m; uint8_t w; } said; said *S = nullptr; int64_t ns = 0, cs = 0, in = 0, none = 0, nodes = 0, odd = 0, cutn = 0; int32_t *row = xm((size_t)(H * 12));
    for (int64_t i = 0; i < NN_; i++) PA[i] = (int)i;
    for (int b = 0; b < nb; b++) {
        const int64_t w = W - b * B < B ? W - b * B : B, n = H * w * 3; uint8_t *r = unz(f, zl[b], (size_t)(4 * n)); memset(row, 0, (size_t)(H * 12));
        for (int64_t c = 0; c < w; c++) {
            uint32_t up[3] = {0}; const int64_t cc = b * B + c;
            for (int64_t i = 0; i < H; i++) {
                for (int d = 0; d < 3; d++) { const int64_t j = (i * w + c) * 3 + d; up[d] += (uint32_t)r[j] | (uint32_t)r[n + j] << 8 | (uint32_t)r[2 * n + j] << 16 | (uint32_t)r[3 * n + j] << 24; row[3 * i + d] = (int32_t)((uint32_t)row[3 * i + d] + up[d]); }
                if (!(ok[i] = row[3 * i] || row[3 * i + 1] || row[3 * i + 2])) continue;
                for (int d = 0; d < 3; d++) pt[i][d] = 2. * row[3 * i + d] / sc - .5;
                double y, x; mid(pt[i][0], &y, &x); th[i] = (float)atan2(pt[i][1] - y, pt[i][2] - x); nodes++; const int me = (int)(cc * H + i);
                #define TIE(JOIN, pp, tt, o) do { const double e0 = pt[i][0] - (pp)[0], e1 = pt[i][1] - (pp)[1], e2 = pt[i][2] - (pp)[2]; if (e0 * e0 + e1 * e1 + e2 * e2 < NEAR * NEAR) { const int k = (int)lrintf(((tt) - th[i]) / (float)(2 * M_PI)); if (JOIN) { if (nj == cj) { cj = cj ? 2 * cj : 1 << 20; if (!(J = realloc(J, sizeof *J * (size_t)cj))) die("no memory", ""); } J[nj++] = (step){o, me, k}; } else odd += tie(o, me, k); } else cutn++; } while (0)
                if (was[i]) TIE(cc % TILE == 0, lp[i], lt[i], me - (int)H);
                if (i && ok[i - 1]) TIE(i % TILE == 0, pt[i - 1], th[i - 1], me - 1);
                const int g = G[i * W + cc]; if (g < 2 || T2[i * W + cc]) continue;
                int64_t v[3]; bool here = true; for (int d = 0; d < 3; d++) v[d] = (int64_t)floor((pt[i][d] + .5 - (double)O[d]) / 2), here = here && v[d] >= 0 && v[d] < D[d];
                for (int l = 0; l < nl && here; l++) here = !(pt[i][0] >= L[l][0] && pt[i][0] < L[l][1] && pt[i][1] >= L[l][2] && pt[i][1] < L[l][3] && pt[i][2] >= L[l][4] && pt[i][2] < L[l][5]);
                if (!here) continue;
                in++; if (alone) { if (nk == ck) { ck = ck ? 2 * ck : 1 << 22; if (!(K = realloc(K, sizeof *K * (size_t)ck))) die("no memory", ""); } K[nk++] = (snode){{(float)pt[i][0], (float)pt[i][1], (float)pt[i][2]}, th[i], me, 0, (int)cc, (int)i}; continue; } const int t = patch(v[0], v[1], v[2]); if (t < 0) { none++; continue; }
                const float ph = fabsf((float)PH[(v[0] * D[1] + v[1]) * D[2] + v[2]] / 254), we = (g > 2 ? 4.f : 1.f) * fmaxf(1 - 2 * ph, 0); if (we < .05f) continue;
                if (ns == cs) { cs = cs ? 2 * cs : 1 << 22; if (!(S = realloc(S, sizeof *S * (size_t)cs))) die("no memory", ""); }
                S[ns++] = (said){me, t, 0, (uint8_t)(we * 60)};
            }
            void *h = lp; lp = pt, pt = h, h = lt, lt = th, th = h, h = was, was = ok, ok = h;
        }
        free(r);
    }
    fclose(f); if (!ns && !nk) die("the strip says nothing of this slab", "");
    if (alone) {
        int *id = xm(4 * (size_t)NN_), nc = 0; for (int64_t i = 0; i < nk; i++) { const int me = K[i].comp, q = top(me); if (!id[q]) id[q] = ++nc; K[i].comp = id[q] - 1, K[i].m = SN * MM[me]; }
        vedge *E = xm(sizeof *E * (size_t)(nj + 1)); int64_t ne = 0, m = 0; for (int64_t i = 0; i < nj; i++) { const int a = top(J[i].a), b = top(J[i].b); if (a != b && id[a] && id[b]) E[ne++] = (vedge){id[a] - 1, id[b] - 1, SN * (MM[J[i].a] + J[i].k - MM[J[i].b]), 1}; }
        qsort(E, (size_t)ne, sizeof *E, cmpe); for (int64_t i = 0; i < ne; i++) if (m && E[m - 1].a == E[i].a && E[m - 1].b == E[i].b && E[m - 1].k == E[i].k) E[m - 1].w += E[i].w; else E[m++] = E[i];
        char p[900]; snprintf(p, sizeof p, "%s.nodes", argv[5]); FILE *o = uw_new(p, "wb"); const int64_t h4[4] = {nk, nc, m, H}; fwrite(h4, 8, 4, o), fwrite(K, sizeof *K, (size_t)nk, o), fwrite(E, sizeof *E, (size_t)m, o), uw_end(o, p);
        printf("strip alone: %lld x %lld nodes; ties that do not close %.6f a node; in the slab %lld nodes in %d pieces, %lld ties between pieces: %s\n", (long long)H, (long long)W, (double)odd / (double)nodes, (long long)nk, nc, (long long)m, p); return 0;
    }
    /* the pieces that speak here, as nodes after the vote's */
    int *id = xm(4 * (size_t)NN_), nc = 0; int64_t *size = nullptr; vedge *E = xm(sizeof *E * (size_t)(ns + nj)); size_t gs; char *g = whole(argv[4], ".g", 0, &gs); long long gn, gl2; int k = 0; if (sscanf(g, "uwv1 %lld %lld%n", &gn, &gl2, &k) != 2) die("not a graph:", argv[4]);
    for (int64_t i = 0; i < ns; i++) { const int q = top(S[i].n); if (!id[q]) id[q] = ++nc; E[i] = (vedge){(int)gn + id[q] - 1, S[i].t, SN * MM[S[i].n], (float)S[i].w / 60}; }
    size = xm(8 * (size_t)nc); for (int64_t i = 0; i < ns; i++) size[E[i].a - gn]++;
    int64_t was_ = ns; for (int64_t i = 0; i < nj; i++) { const int a = top(J[i].a), b = top(J[i].b); if (a != b && id[a] && id[b]) E[was_++] = (vedge){(int)gn + id[a] - 1, (int)gn + id[b] - 1, SN * (MM[J[i].a] + J[i].k - MM[J[i].b]), 1}; }
    int64_t big = 0, half = 0, hn = 0; for (int i = 0; i < nc; i++) big = size[i] > big ? size[i] : big;
    { int64_t *z = xm(8 * (size_t)nc); memcpy(z, size, 8 * (size_t)nc); qsort(z, (size_t)nc, 8, down); while (half < ns / 2) half += z[hn++]; free(z); }
    printf("strip: %lld x %lld nodes; ties over %d voxels long and not used %.4f a node, ties that do not close %.6f; in the slab %lld nodes followed, %.3f on no patch, in %d pieces, the largest with %.3f of them, half of them in %lld\n", (long long)H, (long long)W, NEAR, (double)cutn / (double)nodes, (double)odd / (double)nodes, (long long)in, (double)none / (double)in, nc, (double)big / (double)ns, (long long)hn);
    ns = was_; qsort(E, (size_t)ns, sizeof *E, cmpe); int64_t m = 0; for (int64_t i = 0; i < ns; i++) if (m && E[m - 1].a == E[i].a && E[m - 1].b == E[i].b && E[m - 1].k == E[i].k) E[m - 1].w += E[i].w; else E[m++] = E[i];
    double one = 0, tw = 0; for (int64_t i = 0; i < m;) { int64_t j = i; float bw = 0; for (; j < m && E[j].a == E[i].a && E[j].b == E[i].b; j++) { tw += E[j].w; if (E[j].w > bw) bw = E[j].w; } one += bw, i = j; }
    /* numbers to start from: the strip's word first, then along the strongest links (a spanning tree) */
    const int64_t all = gl2 + m, nn = gn + nc; vedge *Q = xm(sizeof *Q * (size_t)all); memcpy(Q, g + k + 1 + 4 * gn, sizeof *Q * (size_t)gl2), memcpy(Q + gl2, E, sizeof *E * (size_t)m); vedge *V = xm(sizeof *V * (size_t)all); memcpy(V, Q, sizeof *V * (size_t)all); for (int64_t i = gl2; i < all; i++) V[i].w += 1e6f; qsort(V, (size_t)all, sizeof *V, heavy);
    for (int64_t i = 0; i < nn; i++) PA[i] = (int)i, MM[i] = 0;
    for (int64_t i = 0; i < all; i++) tie(V[i].a, V[i].b, V[i].k);
    int *num = xm(4 * (size_t)nn), *cn = xm(4 * (size_t)nn), best = 0; for (int64_t i = 0; i < nn; i++) cn[top((int)i)]++, num[i] = MM[i]; for (int i = 1; i < nn; i++) if (cn[i] > cn[best]) best = i;
    double s0 = 0, s1 = 0, w0 = 0, w1 = 0, o1 = 0, sm = 0, sw = 0; for (int64_t i = 0; i < all; i++) { const int d = num[Q[i].b] - num[Q[i].a]; const double w = Q[i].w; if (i >= gl2) sw += w, sm += w * (d == Q[i].k); else if (Q[i].k) w1 += w, s1 += w * (d == Q[i].k), o1 += w * (d == -Q[i].k); else w0 += w, s0 += w * (d == 0); }
    printf("inside a patch %.4f of the strip's word is one number; to start with met: links along a sheet %.4f, to the next sheet %.4f (turned round %.4f), the strip's word %.4f; %lld of %lld nodes in one piece\n", one / tw, s0 / w0, s1 / w1, o1 / w1, sm / sw, (long long)cn[best], (long long)nn);
    char p[900]; snprintf(p, sizeof p, "%s.g", argv[5]); FILE *o = uw_new(p, "wb"); fprintf(o, "uwv1 %lld %lld\n", (long long)nn, (long long)all); fwrite(num, 4, (size_t)nn, o); fwrite(Q, sizeof *Q, (size_t)all, o); uw_end(o, p);
    snprintf(p, sizeof p, "%s.start", argv[5]); o = uw_new(p, "wb"); fwrite(num, 4, (size_t)nn, o); uw_end(o, p); return 0;
}
static int *NUM; static int64_t NN; static uint8_t *PAP; static int64_t PR; static FILE *OF; static int32_t *BUF; static int64_t Z0; static _Atomic int64_t CNT[4];
static void prow(int64_t k, void *v)
{
    (void)v; const int64_t z = Z0 + k; double cy, cx; mid((double)(O[0] + 2 * z) + .5, &cy, &cx); int64_t n[3] = {0};
    for (int64_t y = 0; y < D[1]; y++) for (int64_t x = 0; x < D[2]; x++) {
        const int t = patch(z, y, x); int32_t w = INT32_MIN;
        if (t >= 0) { if (t >= NN) die("a patch without a number", ""); const double a = atan2((double)(O[1] + 2 * y) + .5 - cy, (double)(O[2] + 2 * x) + .5 - cx) / (2 * M_PI); w = (int32_t)lrint(65536 * (NUM[t] + (double)PH[(z * D[1] + y) * D[2] + x] / 254 + SN * a)); }
        BUF[(k * D[1] + y) * D[2] + x] = w; n[2] += t >= 0; if (PAP && z < PR && PAP[z * D[1] * ((D[2] + 7) / 8) + y * ((D[2] + 7) / 8) + (x >> 3)] >> (7 - (x & 7)) & 1) n[0]++, n[1] += t >= 0;
    }
    for (int i = 0; i < 3; i++) atomic_fetch_add(&CNT[i], n[i]);
}
int cmd_paint(int argc, char **argv);
int cmd_paint(int argc, char **argv)
{
    if (argc < 5) return fprintf(stderr, "usage: the head of uwvol.c\n"), 2;
    const char *pap = nullptr;
    for (int i = 5; i + 1 < argc; i += 2) if (!strcmp(argv[i], "--org")) three(argv[i + 1], O); else if (!strcmp(argv[i], "--dim")) three(argv[i + 1], D); else if (!strcmp(argv[i], "--sense")) SN = atoi(argv[i + 1]); else if (!strcmp(argv[i], "--umb")) umb(argv[i + 1]); else if (!strcmp(argv[i], "--pap")) pap = argv[i + 1]; else die("what is", argv[i]);
    if (D[0] < 2 || !nu) die("--org, --dim and --umb are needed", ""); for (int a = 0; a < 3; a++) D[a] /= 2;
    votes(argv[2]); size_t s; NUM = whole(argv[3], "", 0, &s), NN = (int64_t)(s / 4); if (pap) PAP = whole(pap, "", 0, &s), PR = (int64_t)s / (D[1] * ((D[2] + 7) / 8));
    char p[900]; snprintf(p, sizeof p, "%s.w.i32", argv[4]); OF = uw_new(p, "wb"); BUF = xm((size_t)(32 * D[1] * D[2] * 4));
    for (Z0 = 0; Z0 < D[0]; Z0 += 32) { const int64_t n = D[0] - Z0 < 32 ? D[0] - Z0 : 32; uw_par_for(n, prow, nullptr); for (int64_t z = 0; z < n; z++) fwrite(BUF + z * D[1] * D[2], 4, (size_t)(D[1] * D[2]), OF); }
    uw_end(OF, p); printf("%s: %.4f of all cells have a winding", p, (double)CNT[2] / (double)(D[0] * D[1] * D[2])); if (CNT[0]) printf("; %.4f of the papyrus (planes 0 to %lld)", (double)CNT[1] / (double)CNT[0], (long long)PR - 1); printf("\n"); return 0;
}
/* ---- uw pair: a winding from a strip alone ---- */
enum { SUB = 5, FAR = 48, TIEW = 50 };   /* points a node's square has a side (1.6 voxels apart); how far the next sheet is looked for, voxels; what a tie along the strip weighs: they are hardly ever wrong, and the next sheet found is not the next one where that has a hole */
static snode *PN; static int64_t PK, PH_, (*PCOL); static int *OWN_, *PNUM; static _Atomic int32_t *PW; static vedge *PE; static double PSG; static int PMAXC; static _Atomic int64_t PC_[8];
static const snode *pat(int64_t c, int64_t r) { if (c > PMAXC) return nullptr; int64_t a = PCOL[c], b = PCOL[c + 1]; while (a < b) { const int64_t m = (a + b) / 2; if (PN[m].r < r) a = m + 1; else b = m; } return a < PCOL[c + 1] && PN[a].r == r ? PN + a : nullptr; }
typedef struct { const snode *q[4]; float n[3]; bool ok; } quad;
static quad square(int64_t i)
{
    quad Q = {.q = {PN + i, pat(PN[i].c, PN[i].r + 1), pat(PN[i].c + 1, PN[i].r), pat(PN[i].c + 1, PN[i].r + 1)}}; if (!Q.q[1] || !Q.q[2] || !Q.q[3]) return Q;
    float u[3], v[3]; for (int a = 0; a < 3; a++) u[a] = Q.q[2]->p[a] + Q.q[3]->p[a] - Q.q[0]->p[a] - Q.q[1]->p[a], v[a] = Q.q[1]->p[a] + Q.q[3]->p[a] - Q.q[0]->p[a] - Q.q[2]->p[a];
    const float lu = u[0] * u[0] + u[1] * u[1] + u[2] * u[2], lv = v[0] * v[0] + v[1] * v[1] + v[2] * v[2]; if (lu > 28 * 28 || lv > 28 * 28 || lu < 36 || lv < 36) return Q;   /* (twice a side: 16 voxels where it lies well) */
    Q.n[0] = u[1] * v[2] - u[2] * v[1], Q.n[1] = u[2] * v[0] - u[0] * v[2], Q.n[2] = u[0] * v[1] - u[1] * v[0]; const float l = sqrtf(Q.n[0] * Q.n[0] + Q.n[1] * Q.n[1] + Q.n[2] * Q.n[2]); if (l < 30) return Q;
    for (int a = 0; a < 3; a++) Q.n[a] *= (float)PSG / l;
    Q.ok = true; return Q;
}
static const snode *spot(const quad *Q, int s, float p[3])   /* a point of the square, and the node it belongs to */
{
    const float f = ((float)(s / SUB) + .5f) / SUB, g = ((float)(s % SUB) + .5f) / SUB; for (int a = 0; a < 3; a++) p[a] = (1 - f) * ((1 - g) * Q->q[0]->p[a] + g * Q->q[1]->p[a]) + f * ((1 - g) * Q->q[2]->p[a] + g * Q->q[3]->p[a]);
    return Q->q[(f > .5f) * 2 + (g > .5f)];
}
static int64_t cellof(const float p[3]) { int64_t v[3]; for (int a = 0; a < 3; a++) { v[a] = (int64_t)floorf((p[a] + .5f - (float)O[a]) / 2); if (v[a] < 0 || v[a] >= D[a]) return -1; } return (v[0] * D[1] + v[1]) * D[2] + v[2]; }
/* the winding at a point: its node's piece and turn, the point's own angle */
static double windat(const snode *k, const float p[3])
{
    double cy, cx; mid(p[0], &cy, &cx); const double a = atan2(p[1] - cy, p[2] - cx); int m = k->m; if (a - k->th > M_PI) m -= SN; else if (k->th - a > M_PI) m += SN;   /* over the cut since the node */
    return (PNUM ? PNUM[k->comp] : 0) + m + SN * a / (2 * M_PI);
}
static void own_(int64_t b, void *v)
{
    (void)v; int64_t n = 0, k = 0; for (int64_t i = b * 4096; i < (b + 1) * 4096 && i < PK; i++) { const quad Q = square(i); k++; if (!Q.ok) continue; n++; for (int s = 0; s < SUB * SUB; s++) { float p[3]; spot(&Q, s, p); const int64_t c = cellof(p); if (c < 0) continue; int me = (int)(i * SUB * SUB + s + 1), w = __atomic_load_n(OWN_ + c, __ATOMIC_RELAXED); while (me > w && !__atomic_compare_exchange_n(OWN_ + c, &w, me, false, __ATOMIC_RELAXED, __ATOMIC_RELAXED)); } }
    atomic_fetch_add(&PC_[0], n), atomic_fetch_add(&PC_[1], k);
}
/* the next sheet outwards from a point: its winding there and how far it is; null: none in reach */
static const snode *nextout(const quad *Q, const float p[3], double w, float *dist, double *wo)
{
    for (float t = 3; t < FAR; t += 1) {
        const float q[3] = {p[0] + t * Q->n[0], p[1] + t * Q->n[1], p[2] + t * Q->n[2]}; const int64_t c = cellof(q); if (c < 0) return nullptr; const int o = OWN_[c]; if (!o) continue;
        const quad R = square((o - 1) / (SUB * SUB)); float x[3]; const snode *k = spot(&R, (o - 1) % (SUB * SUB), x); const float al = R.n[0] * Q->n[0] + R.n[1] * Q->n[1] + R.n[2] * Q->n[2]; if (al < .5f) continue;
        const float d = (x[0] - p[0]) * Q->n[0] + (x[1] - p[1]) * Q->n[1] + (x[2] - p[2]) * Q->n[2]; if (d < 3) continue;
        *wo = windat(k, x); if (PNUM && fabs(*wo - w) < .5) continue;   /* the same sheet once more */
        *dist = d; return k;
    }
    return nullptr;
}
static void link_(int64_t b, void *v)
{
    (void)v; for (int64_t i = b * 4096; i < (b + 1) * 4096 && i < PK; i++) { const quad Q = square(i); if (!Q.ok) continue; float p[3], d; double wo; const snode *k = spot(&Q, SUB * SUB / 2, p); const double w = windat(k, p); const snode *n = nextout(&Q, p, w, &d, &wo); if (n && n->comp != k->comp) PE[i] = (vedge){k->comp, n->comp, (int)lrint(1 - (wo - w)), d < 24 ? .5f : .15f}; }
}
static void put(int64_t c, double w) { const int32_t x = (int32_t)lrint(65536 * w); int32_t o = atomic_load_explicit(PW + c, memory_order_relaxed); while ((o == INT32_MIN || x < o) && !atomic_compare_exchange_weak(PW + c, &o, x)); }
static void lay_(int64_t b, void *v)
{
    (void)v; int64_t n[5] = {0};
    for (int64_t i = b * 4096; i < (b + 1) * 4096 && i < PK; i++) { const quad Q = square(i); if (!Q.ok) continue; for (int s = 0; s < SUB * SUB; s++) {
        float p[3], d; double wo; const snode *k = spot(&Q, s, p); const double w = windat(k, p); const int64_t c = cellof(p); if (c < 0) continue; const snode *q = nextout(&Q, p, w, &d, &wo); n[0]++; if (!q) { n[1]++; continue; }
        const double st = wo - w; if (st < .5 || st > 1.5) { n[st >= 1.5 ? 2 : 3]++; continue; } n[4]++;
        for (float t = 0; t <= d; t += 1) { const float x[3] = {p[0] + t * Q.n[0], p[1] + t * Q.n[1], p[2] + t * Q.n[2]}; const int64_t e = cellof(x); if (e >= 0) put(e, w + st * t / d); }
    } }
    for (int k = 0; k < 5; k++) atomic_fetch_add(&PC_[2 + k], n[k]);
}
int cmd_pair(int argc, char **argv);
int cmd_pair(int argc, char **argv)
{
    if (argc < 5) return fprintf(stderr, "usage: the head of uwvol.c\n"), 2;
    for (int i = 5; i + 1 < argc; i += 2) if (!strcmp(argv[i], "--org")) three(argv[i + 1], O); else if (!strcmp(argv[i], "--dim")) three(argv[i + 1], D); else if (!strcmp(argv[i], "--sense")) SN = atoi(argv[i + 1]); else if (!strcmp(argv[i], "--umb")) umb(argv[i + 1]); else die("what is", argv[i]);
    if (D[0] < 2 || !nu) die("--org, --dim and --umb are needed", ""); for (int a = 0; a < 3; a++) D[a] /= 2;
    char *g = whole(argv[2], ".nodes", 0, nullptr); const int64_t *h = (int64_t *)g, nc = h[1], ne = h[2]; PK = h[0], PH_ = h[3], PN = (snode *)(g + 32); const vedge *T = (vedge *)(PN + PK);
    if (PK >= INT32_MAX / (SUB * SUB)) die("too many nodes for one slab", ""); PMAXC = PN[PK - 1].c; PCOL = xm(8 * (size_t)(PMAXC + 3)); for (int64_t i = 0; i < PK; i++) PCOL[PN[i].c + 1]++; for (int c = 0; c <= PMAXC; c++) PCOL[c + 1] += PCOL[c]; PCOL[PMAXC + 2] = PCOL[PMAXC + 1];
    /* which side is out: one answer for the whole strip, so that folds are no riddle */
    PSG = 1; double out = 0, all = 0; for (int64_t i = 0; i < PK; i += 97) { const quad Q = square(i); if (!Q.ok) continue; double cy, cx; mid(PN[i].p[0], &cy, &cx); const double a = PN[i].p[1] - cy, b = PN[i].p[2] - cx, l = sqrt(a * a + b * b) + 1e-9, e = (Q.n[1] * a + Q.n[2] * b) / l; out += e > 0, all++; } if (out < all / 2) PSG = -1, out = all - out;
    const size_t M = (size_t)(D[0] * D[1] * D[2]); OWN_ = xm(4 * M); const bool two = strcmp(argv[3], "-"); size_t s; if (two) { PNUM = whole(argv[3], "", 0, &s); if ((int64_t)(s / 4) != nc) die("not this strip's numbers:", argv[3]); }
    uw_par_for((PK + 4095) / 4096, own_, nullptr); printf("uw pair: %lld nodes, %.4f with a whole square; %.4f of them face outwards\n", (long long)PK, (double)PC_[0] / (double)PC_[1], out / all); char p[900];
    if (!two) {
        PE = xm(sizeof *PE * (size_t)(PK + ne)); uw_par_for((PK + 4095) / 4096, link_, nullptr); int64_t n = 0, m = 0; for (int64_t i = 0; i < PK; i++) if (PE[i].w > 0) { vedge e = PE[i]; PE[n++] = e.a < e.b ? e : (vedge){e.b, e.a, -e.k, e.w}; }
        const int64_t across = n; for (int64_t i = 0; i < ne; i++) { const vedge e = T[i]; const float w = e.w * TIEW; PE[n++] = e.a < e.b ? (vedge){e.a, e.b, e.k, w} : (vedge){e.b, e.a, -e.k, w}; }
        qsort(PE, (size_t)n, sizeof *PE, cmpe); for (int64_t i = 0; i < n; i++) if (m && PE[m - 1].a == PE[i].a && PE[m - 1].b == PE[i].b && PE[m - 1].k == PE[i].k) PE[m - 1].w += PE[i].w; else PE[m++] = PE[i];
        vedge *V = xm(sizeof *V * (size_t)m); memcpy(V, PE, sizeof *V * (size_t)m), qsort(V, (size_t)m, sizeof *V, heavy); PA = xm(4 * (size_t)nc), MM = xm(4 * (size_t)nc); for (int64_t i = 0; i < nc; i++) PA[i] = (int)i; for (int64_t i = 0; i < m; i++) tie(V[i].a, V[i].b, V[i].k);
        int *num = xm(4 * (size_t)nc), *cn = xm(4 * (size_t)nc), best = 0; for (int64_t i = 0; i < nc; i++) cn[top((int)i)]++, num[i] = MM[i]; for (int i = 1; i < nc; i++) if (cn[i] > cn[best]) best = i;
        snprintf(p, sizeof p, "%s.g", argv[4]); FILE *o = uw_new(p, "wb"); fprintf(o, "uwv1 %lld %lld\n", (long long)nc, (long long)m), fwrite(num, 4, (size_t)nc, o), fwrite(PE, sizeof *PE, (size_t)m, o), uw_end(o, p);
        printf("uw pair: %lld nodes see the next sheet outwards; %lld links between %lld pieces, %lld of them in one body: %s\n", (long long)across, (long long)m, (long long)nc, (long long)cn[best], p); return 0;
    }
    PW = xm(4 * M); for (size_t i = 0; i < M; i++) PW[i] = INT32_MIN;
    uw_par_for((PK + 4095) / 4096, lay_, nullptr); int64_t has = 0; for (size_t i = 0; i < M; i++) has += PW[i] != INT32_MIN;
    const double n = (double)PC_[2]; printf("uw pair: outwards of a point the next sheet is one turn on %.4f, more %.4f (a sheet between is missing), less %.4f, none in reach %.4f; %.4f of all cells have a winding\n", (double)PC_[6] / n, (double)PC_[4] / n, (double)PC_[5] / n, (double)PC_[3] / n, (double)has / (double)M);
    snprintf(p, sizeof p, "%s.w.i32", argv[4]); FILE *o = uw_new(p, "wb"); for (size_t i = 0; i < M; i += (size_t)(D[1] * D[2])) fwrite((const void *)(PW + i), 4, (size_t)(D[1] * D[2]), o); uw_end(o, p); return 0;
}
/* ---- uw quick ---- */
typedef struct { int64_t n, m; vedge *e; int64_t *at; int *to, *k; float *w; int *c, *up; } qlev;   /* up: a node's node one level up */
static qlev *QL; static int QR_; static int *QN; static _Atomic int64_t QM;
typedef struct { int v; float w; } qv;
static int byv(const void *a, const void *b) { const qv *x = a, *y = b; return (x->v > y->v) - (x->v < y->v); }
static void qnode(int64_t blk, void *v)
{
    (void)v; const qlev *l = QL; const int64_t B = 4096, e = (blk + 1) * B < l->n ? (blk + 1) * B : l->n; int64_t moved = 0; qv *q = nullptr; int64_t cap = 0;
    for (int64_t i = blk * B; i < e; i++) {
        QN[i] = l->c[i]; const int64_t d = l->at[i + 1] - l->at[i]; uint64_t h = (uint64_t)i * 0x9e3779b97f4a7c15ull + (uint64_t)QR_ * 0xbf58476d1ce4e5b9ull; h ^= h >> 29, h *= 0x94d049bb133111ebull; if (!d || h >> 63) continue;   /* half of the nodes a round, by lot: neighbours seldom jump at once, and the answer does not hang on the threads */
        double off = 0, all = 0; for (int64_t j = l->at[i]; j < l->at[i + 1]; j++) { all += l->w[j]; if (l->c[l->to[j]] - l->k[j] != l->c[i]) off += l->w[j]; } if (2 * off <= all) continue;   /* met by half: the median already */
        if (d > cap) { free(q); cap = 2 * d; q = xm(sizeof *q * (size_t)cap); }
        for (int64_t j = 0; j < d; j++) q[j] = (qv){l->c[l->to[l->at[i] + j]] - l->k[l->at[i] + j], l->w[l->at[i] + j]};
        qsort(q, (size_t)d, sizeof *q, byv); double s = 0; int64_t j = 0; while (j < d - 1 && 2 * (s + q[j].w) < all) s += q[j++].w;
        double was = 0, now = 0; for (int64_t a = 0; a < d; a++) was += q[a].w * abs(q[a].v - l->c[i]), now += q[a].w * abs(q[a].v - q[j].v); if (now < was - 1e-6 * all) QN[i] = q[j].v, moved++;
    }
    free(q); atomic_fetch_add(&QM, moved);
}
static void qlinks(qlev *l)
{
    l->at = xm(8 * (size_t)(l->n + 2)), l->to = xm(8 * (size_t)l->m + 8), l->k = xm(8 * (size_t)l->m + 8), l->w = xm(8 * (size_t)l->m + 8);
    for (int64_t i = 0; i < l->m; i++) l->at[l->e[i].a + 1]++, l->at[l->e[i].b + 1]++;
    for (int64_t i = 0; i < l->n; i++) l->at[i + 1] += l->at[i];
    int64_t *p = xm(8 * (size_t)l->n + 8); memcpy(p, l->at, 8 * (size_t)l->n);
    for (int64_t i = 0; i < l->m; i++) { const vedge *e = l->e + i; int64_t j = p[e->a]++; l->to[j] = e->b, l->k[j] = e->k, l->w[j] = e->w; j = p[e->b]++; l->to[j] = e->a, l->k[j] = -e->k, l->w[j] = e->w; }   /* (number of i = number of to - k) */
    free(p);
}
static double qcost(const qlev *l) { double s = 0; for (int64_t i = 0; i < l->m; i++) s += (double)l->e[i].w * abs(l->c[l->e[i].b] - l->c[l->e[i].a] - l->e[i].k); return s; }
static void qmoves(qlev *l, int rounds)
{
    QL = l, QN = xm(4 * (size_t)l->n + 4); int quiet = 0;
    for (QR_ = 0; QR_ < rounds && quiet < 4; QR_++) { QM = 0; uw_par_for((l->n + 4095) / 4096, qnode, nullptr); int *t = l->c; l->c = QN, QN = t; quiet = QM * 20000 < l->n ? quiet + 1 : 0; }
    free(QN);
}
/* once down and up. any: from level 1 on a group is joined to the one most of its links go to, by the step they say, whether it is met or not (turns that each hang together, all with one number, are pulled out by one
   neighbour as hard as in by the other: no single move helps) */
static double qcycle(qlev *L, bool any, const char *say, double tot)
{
    int nl = 1;
    for (int l = 0;; l++) {
        qlev *a = L + l, *b = a + 1; if (!a->at) qlinks(a); qmoves(a, 60); if (l == 23 || a->n < 3) break;
        for (int64_t i = 0; i < a->n; i++) PA[i] = (int)i, MM[i] = 0;
        int64_t joined = 0; for (int64_t i = 0; i < a->n; i++) { int64_t bj = -1; for (int64_t j = a->at[i]; j < a->at[i + 1]; j++) if (((any && l) || a->c[a->to[j]] - a->k[j] == a->c[i]) && (bj < 0 || a->w[j] > a->w[bj])) bj = j; if (bj >= 0 && top(a->to[bj]) != top((int)i)) tie((int)i, a->to[bj], a->k[bj]), joined++; }
        if (!joined || (!any && joined * 50 < a->n)) break;
        memset(b, 0, sizeof *b); a->up = xm(4 * (size_t)a->n); int *id = xm(4 * (size_t)a->n); for (int64_t i = 0; i < a->n; i++) { const int q = top((int)i); if (!id[q]) id[q] = (int)++b->n; a->up[i] = id[q] - 1; } for (int64_t i = 0; i < a->n; i++) { const int q = PA[i]; if (q != i) a->c[i] = a->c[q] + MM[i]; } free(id);
        b->c = xm(4 * (size_t)b->n), b->e = xm(sizeof(vedge) * (size_t)a->m);   /* a group's own number is 0 where it stands: links count from there */
        for (int64_t i = 0; i < a->m; i++) { const vedge *e = a->e + i; const int p = a->up[e->a], q = a->up[e->b], k = e->k - (a->c[e->b] - a->c[e->a]); if (p != q) b->e[b->m++] = p < q ? (vedge){p, q, k, e->w} : (vedge){q, p, -k, e->w}; }
        qsort(b->e, (size_t)b->m, sizeof *b->e, cmpe); int64_t u = 0; for (int64_t i = 0; i < b->m; i++) if (u && b->e[u - 1].a == b->e[i].a && b->e[u - 1].b == b->e[i].b && b->e[u - 1].k == b->e[i].k) b->e[u - 1].w += b->e[i].w; else b->e[u++] = b->e[i];
        b->m = u, nl = l + 2;
    }
    for (int l = nl - 2; l >= 0; l--) { for (int64_t i = 0; i < L[l].n; i++) L[l].c[i] += L[l + 1].c[L[l].up[i]]; qmoves(L + l, 60); }
    for (int l = 0; l < nl; l++) { free(L[l].up), L[l].up = nullptr; if (l) free(L[l].e), free(L[l].at), free(L[l].to), free(L[l].k), free(L[l].w), free(L[l].c), L[l].at = nullptr; }
    const double c = qcost(L); printf("uw quick: %s, %d levels: off by weight %.4f\n", say, nl, c / tot); return c;
}
int cmd_quick(int argc, char **argv);
int cmd_quick(int argc, char **argv)
{
    if (argc < 4) return fprintf(stderr, "usage: the head of uwvol.c\n"), 2;
    static qlev L[25]; size_t gs; long long n, m; int h = 0; char *g = whole(argv[2], "", 0, &gs); if (sscanf(g, "uwv1 %lld %lld%n", &n, &m, &h) != 2) die("not a graph:", argv[2]);
    L[0].n = n, L[0].e = xm(sizeof(vedge) * (size_t)m), L[0].c = xm(4 * (size_t)n); memcpy(L[0].c, g + h + 1, 4 * (size_t)n), memcpy(L[0].e, g + h + 1 + 4 * n, sizeof(vedge) * (size_t)m), free(g);
    for (int64_t i = 0; i < m; i++) if (L[0].e[i].w > 0 && L[0].e[i].a != L[0].e[i].b) L[0].e[L[0].m++] = L[0].e[i];
    double tot = 0; for (int64_t i = 0; i < L[0].m; i++) tot += L[0].e[i].w; const double c0 = qcost(L); double best = c0; int *keep = xm(4 * (size_t)n); memcpy(keep, L[0].c, 4 * (size_t)n);
    PA = xm(4 * (size_t)n), MM = xm(4 * (size_t)n);
    for (int r = 0, idle = 0; r < 12 && idle < 2; r++) { const double c = qcycle(L, r & 1, r & 1 ? "joined by most links" : "joined where they agree", tot); if (c < best * .999) idle = 0; else idle++; if (c < best) best = c, memcpy(keep, L[0].c, 4 * (size_t)n); else memcpy(L[0].c, keep, 4 * (size_t)n); }
    printf("uw quick: %lld patches, %lld links, off by weight %.4f -> %.4f\n", n, (long long)L[0].m, c0 / tot, best / tot);
    FILE *o = uw_new(argv[3], "wb"); fwrite(keep, 4, (size_t)n, o); uw_end(o, argv[3]); return 0;
}
