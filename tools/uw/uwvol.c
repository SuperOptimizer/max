/* uw unvote DIR VOTES --dim NZ,NY,NX
   a published slab (representations/predictions/windings/.../slabNN: *.zst) unpacked: VOTES.g, .lab.u8, .labt, .pap and .phi.i8, whose steps along x are added up.
   uw strip MAP UMB VOTES OUT --org Z,Y,X --dim NZ,NY,NX [--sense -1] [--leave BOXES.tsv] [--followed 1] [--slip FILE [--slipped OUT.tsv]]
   --slip FILE: places where the strip has run from a sheet to its neighbour, known from elsewhere (say from the columns of writing, which must run on across a cut). A line a stretch, after one of names: slip, first column, one past the last, first and last row, k, weight.
   The ground above a cut (lower rows) lies k turns further out than the strip says. The cut runs where it breaks the fewest followed pairs of neighbours, within the rows of each stretch; no piece goes across it, and each tie across it says k turns more, with that weight
   (1: as much as the strip's own). Stretches of one slip that touch share one cut. Where the numbers step back beyond its ends is the solve's business. --slipped: the cut, a line a column: slip, column, first row below it, k, broken so far (uw move takes it)
   --followed 1: nothing hangs together through ground that is only drawn (grade 1): a bridge over a crack can lead from a sheet to its neighbour
   the whole turns of an unwrapped strip (MAP: unroll.map, tools/strips.py; UMB: lines z y x, voxels) given to the patches of a slab kept with uw vote (VOTES.g, .lab.u8, .labt, .phi.i8): OUT.g, for
   uw solve OUT.g OUT.n, whose numbers uw paint takes.
   A node of the strip has the number SENSE (A - a) / 2 pi: A its angle about the centre line carried on between neighbours that lie side by side, a the angle itself (-pi .. pi): the vote's own numbers, cut behind the centre line.
   Over a jump nothing is carried: each unbroken piece of strip, inside tiles of 64 x 64 nodes, goes into the solve as one more node with a number of its own, tied to the next tiles' by every pair of neighbours (weight 1): where turns are
   pressed a few neighbours lie on the next sheet, and a piece carried on over the whole strip took one number for several turns.
   Every node called trusted (weight 4) or likely (1), and claimed by no second place, votes for the patch it lies in, the more the nearer its phase is to a sheet's middle. The solve may overrule it. --leave: boxes (z0 z1 y0 y1 x0 x1 after three columns, flat-slips.tsv) whose nodes say nothing.
   uw quick GRAPH NUMBERS (a link of weight under 0 is a rule: number b - number a is k or more): uw solve's sum made small in seconds, not the least there is: every node goes where half the weight of its links lies on each side, then what agrees is joined and moves as one, level by level.
   With VOTES `-` the strip alone: OUT.nodes, its nodes in the slab with their pieces, for uw pair; no net's word but the strip's own.
   --given NODES: numbers as the given patches' absolute ones ask for them (uw given; uw loop does it by itself).
   uw pair NODES - OUT --org --dim --umb [--sense] [--rule 2] [--cut N] [--slabs DIR]
   the graph of the pieces: ties along the strip, and from every node outwards the next sheet of strip: a turn on or more (a rule, --rule its weight), most likely as many as the sheets' spacing hereabouts puts there (OUT.g, for uw quick).
   --slabs DIR: published slabs of v3's votes (DIR/slabs.tsv, DIR/slabNN/dphi.zst), --org so that the windows begin where they do: how many turns lie between is counted by their phase, not guessed.
   --cut N: no tie crosses every Nth column of tiles; OUT.held has them, for uw quick .. --held OUT.held: how well the rest foretells the strip
   uw pair NODES NUMBERS OUT --org --dim --umb [--sense]
   OUT.w.i32 as uw paint's: between a sheet and the next one out, where they are one turn apart, the winding rises evenly by one; for uw fill.
   with --blocks 32 instead OUT.blk, for a whole scroll in one: on blocks of so many voxels the winding and its slopes; for uw coarse.
   uw fit NODES NUMBERS FIELD.f32 OUT.g --umb UMB [--sense] [--graph GRAPH] [--weight .5] [--say FILE]
   what the coarse field (uw coarse) says of every piece's number; OUT.g: GRAPH with the field as one more piece at 0, which all are tied to; for uw quick .. --drop 1, which takes it off again. FILE: four int32 a piece: turns away, nodes that say so, nodes for the next best, all.
   uw paint VOTES NUMBERS OUT --org Z,Y,X --dim NZ,NY,NX --umb UMB [--sense -1] [--pap FILE]
   the dense winding: OUT.w.i32 on cells of 2 voxels, turns x 65536: number + phase + SENSE a / 2 pi, one value that runs on over the cut; INT32_MIN: none. Whole + SENSE a / 2 pi is a sheet's middle.
   --pap: a bit a cell, papyrus (compact.py's): how much of it has a value. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <zstd.h>
#include "uwout.h"
#include "uwpar.h"
typedef struct { int a, b, k; float w; } vedge;
#define HARD 1e10f   /* a rule between given patches (uw given): it outweighs all links of a scroll together, and no weight is counted with it */
#define ISHARD(w) ((w) <= -1e9f)
typedef struct { float p[3], th; int comp, m, c, r; } snode;   /* a strip's node: voxels, its angle, its piece, whole turns against the piece's first; column and row */
static int64_t O[3], D[3];
static double (*U)[3];
static int nu, SN = -1;
static _Noreturn void die(const char *a, const char *b) { fprintf(stderr, "uw strip/paint: %s %s\n", a, b), exit(1); }
static void *xm(size_t n) { void *p = calloc(n ? n : 1, 1); if (!p) die("no memory", ""); return uw_got(p, n); }
static void umb(const char *p)
{
    FILE *f = fopen(p, "r"); double a[3]; if (!f) die("cannot read", p);
    U = xm(24 * 100000), nu = 0;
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
    FILE *f = fopen(p, "rb"); if (!f && i && i < 4) { printf("uw unvote: no %s, left out\n", p); return; } if (!f) die("cannot read", p); FILE *o = uw_new(q, "wb"); const size_t ni = 1 << 20, no = 1 << 22; char *a = xm(ni), *b = xm(no); ZSTD_DStream *s = ZSTD_createDStream(); size_t r = 1, n; int64_t at = 0; int8_t sum = 0;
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
static int cmpe(const void *a, const void *b) { const vedge *x = a, *y = b; return x->a != y->a ? (x->a < y->a ? -1 : 1) : x->b != y->b ? (x->b < y->b ? -1 : 1) : x->k != y->k ? (x->k > y->k) - (x->k < y->k) : (x->w < 0) - (y->w < 0); }
static int heavy(const void *a, const void *b) { const vedge *x = a, *y = b; return x->w != y->w ? (x->w > y->w ? -1 : 1) : cmpe(a, b); }
/* the cuts of --slip: in each column the first row below the cut, or -1 */
typedef struct { int id, c0, c1, k; float w; int *r; int64_t broken; } slipc;
static slipc SL[64]; static int nsl;
typedef struct { int id, c0, c1, r0, r1, k; float w; } stretch;
static int cmps(const void *a, const void *b) { const stretch *x = a, *y = b; return x->id != y->id ? (x->id > y->id) - (x->id < y->id) : (x->c0 > y->c0) - (x->c0 < y->c0); }
static void slips(const char *file, const char *say, const uint8_t *G, const uint8_t *T2, int64_t H, int64_t W)
{
    FILE *f = fopen(file, "r"); char s[1000]; static stretch A[20000]; int n = 0; if (!f || !fgets(s, sizeof s, f)) die("cannot read", file);
    while (n < 20000 && fgets(s, sizeof s, f)) { stretch *a = A + n; if (sscanf(s, "%d %d %d %d %d %d %f", &a->id, &a->c0, &a->c1, &a->r0, &a->r1, &a->k, &a->w) != 7) continue; if (a->c0 < 0) a->c0 = 0; if (a->c1 > W) a->c1 = (int)W; if (a->r0 < 1) a->r0 = 1; if (a->r1 > H - 1) a->r1 = (int)H - 1; if (a->c1 <= a->c0) continue; if (a->r1 < a->r0 || !a->k || !(a->w > 0)) die("--slip: a stretch without rows, turns or weight:", s); n++; }
    fclose(f); qsort(A, (size_t)n, sizeof *A, cmps); FILE *o = say ? uw_new(say, "w") : nullptr; if (o) fprintf(o, "slip\tcolumn\trow\tk\tbroken\n");
    for (int i = 0; i < n;) {
        int j = i + 1, lo = A[i].r0, hi = A[i].r1; while (j < n && A[j].id == A[i].id && A[j].c0 <= A[j - 1].c1 && A[j].k == A[i].k) { if (A[j].r0 < lo) lo = A[j].r0; if (A[j].r1 > hi) hi = A[j].r1; j++; }
        if (nsl == 64) die("--slip: over 64 cuts", ""); slipc *q = SL + nsl++; *q = (slipc){A[i].id, A[i].c0, A[j - 1].c1, A[i].k, A[i].w, xm(4 * (size_t)W), 0}; for (int64_t c = 0; c < W; c++) q->r[c] = -1;
        const int h = hi - lo + 1, m = q->c1 - q->c0; enum { BIG = 1000000 }; int *D0 = xm(4 * (size_t)h), *E0 = xm(4 * (size_t)h), *S0 = xm(4 * (size_t)h); int16_t *B = xm(2 * (size_t)h * (size_t)m);
        #define FO(r, c) (G[(int64_t)(r) * W + (c)] >= 2 && !T2[(int64_t)(r) * W + (c)])
        for (int c = 0, at = i; c < m; c++) {
            const int cc = q->c0 + c; while (at + 1 < j && cc >= A[at].c1) at++;
            if (c) { S0[0] = 0; for (int r = 1; r < h; r++) S0[r] = S0[r - 1] + (FO(lo + r - 1, cc - 1) && FO(lo + r - 1, cc));   /* pairs along the strip that a cut breaks which goes from row lo to lo + r */
                int b = 0; for (int r = 0; r < h; r++) { if (D0[r] - S0[r] < D0[b] - S0[b]) b = r; E0[r] = D0[b] - S0[b] + S0[r], B[(size_t)c * (size_t)h + (size_t)r] = (int16_t)b; }
                b = h - 1; for (int r = h - 1; r >= 0; r--) { if (D0[r] + S0[r] < D0[b] + S0[b]) b = r; const int e = D0[b] + S0[b] - S0[r]; if (e < E0[r]) E0[r] = e, B[(size_t)c * (size_t)h + (size_t)r] = (int16_t)b; } }
            for (int r = 0; r < h; r++) { const int x = lo + r, e = (c ? E0[r] : 0) + (FO(x - 1, cc) && FO(x, cc)) + (x >= A[at].r0 && x <= A[at].r1 ? 0 : BIG); D0[r] = e < 2000 * BIG ? e : 2000 * BIG; }
        }
        int b = 0; for (int r = 0; r < h; r++) if (D0[r] < D0[b]) b = r; q->broken = D0[b] % BIG; const int cost = D0[b]; for (int c = m - 1; c >= 0; c--) { q->r[q->c0 + c] = lo + b; if (c) b = B[(size_t)c * (size_t)h + (size_t)b]; }
        int64_t up = 0; for (int c = 0; c < m; c++) { const int cc = q->c0 + c, r = q->r[cc]; up += FO(r - 1, cc) && FO(r, cc); if (o) fprintf(o, "%d\t%d\t%d\t%d\t%lld\n", q->id, cc, r, q->k, (long long)up); }
        printf("slip %d: columns %d to %d, %+d turns above it, weight %g; the cut breaks %lld followed pairs across it in %d columns (%.3f) and %lld along the strip%s\n", q->id, q->c0, q->c1, q->k, q->w, (long long)up, m, (double)up / m, (long long)(cost % BIG - up), cost >= BIG ? "; it leaves the rows it was given in places" : "");
        #undef FO
        free(D0), free(E0), free(S0), free(B); i = j;
    }
    if (o) uw_end(o, say);
}
static inline int slipped(int ra, int ca, int rb, int cb, float *w)   /* how many turns more than the strip says lie from node a to its neighbour b */
{
    int k = 0; for (int i = 0; i < nsl; i++) { const int a = SL[i].r[ca], b = SL[i].r[cb]; if (a < 0 || b < 0) continue; const int d = SL[i].k * ((rb < b) - (ra < a)); if (d) { *w = !k || SL[i].w < *w ? SL[i].w : *w; k += d; } } return k;
}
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
    double (*L)[6] = nullptr; int nl = 0; bool onlyf = false; int64_t bridged = 0, slid = 0; const char *slipf = nullptr, *slipo = nullptr;
    for (int i = 6; i + 1 < argc; i += 2) if (!strcmp(argv[i], "--org")) three(argv[i + 1], O); else if (!strcmp(argv[i], "--dim")) three(argv[i + 1], D); else if (!strcmp(argv[i], "--sense")) SN = atoi(argv[i + 1]); else if (!strcmp(argv[i], "--followed")) onlyf = atoi(argv[i + 1]) != 0; else if (!strcmp(argv[i], "--leave")) {
        FILE *f = fopen(argv[i + 1], "r"); char s[1000]; L = xm(48 * 10000); if (!f || !fgets(s, sizeof s, f)) die("cannot read", argv[i + 1]);
        while (nl < 10000 && fgets(s, sizeof s, f)) nl += sscanf(s, "%*s %*s %*s %lf %lf %lf %lf %lf %lf", L[nl], L[nl] + 1, L[nl] + 2, L[nl] + 3, L[nl] + 4, L[nl] + 5) == 6;
        fclose(f);
    } else if (!strcmp(argv[i], "--slip")) slipf = argv[i + 1]; else if (!strcmp(argv[i], "--slipped")) slipo = argv[i + 1]; else die("what is", argv[i]);
    if (D[0] < 2 || SN * SN != 1) die("--org and --dim are needed", ""); for (int a = 0; a < 3; a++) { if (D[a] % 2 || O[a] % 2) die("a slab lies on whole cells", ""); D[a] /= 2; }
    umb(argv[3]); const bool alone = !strcmp(argv[4], "-"); if (!alone) votes(argv[4]);
    FILE *f = fopen(argv[2], "rb"); static char hd[1 << 16]; if (!f || !fgets(hd, sizeof hd, f)) die("cannot read", argv[2]);
    const int64_t H = atoll(js(hd, "h")), W = atoll(js(hd, "w")), B = atoll(js(hd, "block")); const float sc = strtof(js(hd, "scale"), nullptr); const int nb = (int)((W + B - 1) / B); int64_t *zl = xm(8 * (size_t)nb), sum = 0;
    { const char *p = strchr(js(hd, "xyz"), '['); for (int i = 0; i < nb; i++) { char *e; zl[i] = strtoll(p + 1, &e, 10), sum += zl[i], p = e; } }
    const off_t at = ftello(f); fseeko(f, at + sum, SEEK_SET); const char *mp = js(hd, "maps"); const int64_t gl = atoll(js(mp, "g")), tl = atoll(js(mp, "two"));   /* g and two come first */
    if (strstr(mp, "\"g\"") > strstr(mp, "\"two\"")) die("the map's layers lie in another order", "");
    uint8_t *G = unz(f, gl, (size_t)(H * W)), *T2 = unz(f, tl, (size_t)(H * W)); fseeko(f, at, SEEK_SET); if (slipf) slips(slipf, slipo, G, T2, H, W);
    /* pieces of strip: neighbours under NEAR voxels apart lie on one sheet, so the angle runs on between them; MM: whole turns of a node against its piece's first */
    enum { NEAR = 16, TILE = 64 }; typedef struct { int a, b, k; float w; } step; step *J = nullptr; int64_t nj = 0, cj = 0;
    const int64_t NN_ = H * W; if (NN_ > INT32_MAX) die("a strip of over 2^31 nodes", "");
    PA = xm(4 * (size_t)NN_), MM = xm(4 * (size_t)NN_); float *th = xm(4 * (size_t)H), *lt = xm(4 * (size_t)H); double (*pt)[3] = xm(24 * (size_t)H), (*lp)[3] = xm(24 * (size_t)H); bool *ok = xm((size_t)H), *was = xm((size_t)H), *fol = xm((size_t)H), *wfol = xm((size_t)H);   /* there; followed: in this column and the one before */
    enum { KB = 1 << 20 }; snode *K = alone ? xm(sizeof *K * KB) : nullptr; int64_t nk = 0; char np[900]; snprintf(np, sizeof np, "%s.nodes", argv[5]); FILE *no = alone ? fopen(np, "wb+") : nullptr; if (alone && !no) die("cannot write", np); if (alone) fwrite((int64_t[4]){0}, 8, 4, no); typedef struct { int n, t; int16_t m; uint8_t w; } said; said *S = nullptr; int64_t ns = 0, cs = 0, in = 0, none = 0, nodes = 0, odd = 0, cutn = 0; int32_t *row = xm((size_t)(H * 12));
    for (int64_t i = 0; i < NN_; i++) PA[i] = (int)i;
    for (int b = 0; b < nb; b++) {
        const int64_t w = W - b * B < B ? W - b * B : B, n = H * w * 3; uint8_t *r = unz(f, zl[b], (size_t)(4 * n)); memset(row, 0, (size_t)(H * 12));
        for (int64_t c = 0; c < w; c++) {
            uint32_t up[3] = {0}; const int64_t cc = b * B + c;
            for (int64_t i = 0; i < H; i++) {
                for (int d = 0; d < 3; d++) { const int64_t j = (i * w + c) * 3 + d; up[d] += (uint32_t)r[j] | (uint32_t)r[n + j] << 8 | (uint32_t)r[2 * n + j] << 16 | (uint32_t)r[3 * n + j] << 24; row[3 * i + d] = (int32_t)((uint32_t)row[3 * i + d] + up[d]); }
                fol[i] = false; if (!(ok[i] = row[3 * i] || row[3 * i + 1] || row[3 * i + 2])) continue;
                const int g = G[i * W + cc]; fol[i] = g >= 2 && !T2[i * W + cc];
                for (int d = 0; d < 3; d++) pt[i][d] = 2. * row[3 * i + d] / sc - .5;
                double y, x; mid(pt[i][0], &y, &x); th[i] = (float)atan2(pt[i][1] - y, pt[i][2] - x); nodes++; const int me = (int)(cc * H + i);
                #define TIE(JOIN, pp, tt, o) do { const double e0 = pt[i][0] - (pp)[0], e1 = pt[i][1] - (pp)[1], e2 = pt[i][2] - (pp)[2]; if (e0 * e0 + e1 * e1 + e2 * e2 < NEAR * NEAR) { int k = (int)lrintf(((tt) - th[i]) / (float)(2 * M_PI)); float w_ = 1; const int s_ = nsl ? slipped((int)((o) % H), (int)((o) / H), (int)i, (int)cc, &w_) : 0; k += SN * s_, slid += s_ != 0; if ((JOIN) || s_) { if (nj == cj) { cj = cj ? 2 * cj : 1 << 20; if (!(J = realloc(J, sizeof *J * (size_t)cj))) die("no memory", ""); } J[nj++] = (step){o, me, k, w_}; } else odd += tie(o, me, k); } else cutn++; } while (0)
                if (was[i] && !(fol[i] && wfol[i])) bridged++; if (i && ok[i - 1] && !(fol[i] && fol[i - 1])) bridged++;
                if (was[i] && (!onlyf || (fol[i] && wfol[i]))) TIE(cc % TILE == 0, lp[i], lt[i], me - (int)H);
                if (i && ok[i - 1] && (!onlyf || (fol[i] && fol[i - 1]))) TIE(i % TILE == 0, pt[i - 1], th[i - 1], me - 1);
                if (!fol[i]) continue;
                int64_t v[3]; bool here = true; for (int d = 0; d < 3; d++) v[d] = (int64_t)floor((pt[i][d] + .5 - (double)O[d]) / 2), here = here && v[d] >= 0 && v[d] < D[d];
                for (int l = 0; l < nl && here; l++) here = !(pt[i][0] >= L[l][0] && pt[i][0] < L[l][1] && pt[i][1] >= L[l][2] && pt[i][1] < L[l][3] && pt[i][2] >= L[l][4] && pt[i][2] < L[l][5]);
                if (!here) continue;
                in++; if (alone) { if (nk && nk % KB == 0 && fwrite(K, sizeof *K, KB, no) != KB) die("disk full?", np); K[nk++ % KB] = (snode){{(float)pt[i][0], (float)pt[i][1], (float)pt[i][2]}, th[i], me, 0, (int)cc, (int)i}; continue; } const int t = patch(v[0], v[1], v[2]); if (t < 0) { none++; continue; }
                const float ph = fabsf((float)PH[(v[0] * D[1] + v[1]) * D[2] + v[2]] / 254), we = (g > 2 ? 4.f : 1.f) * fmaxf(1 - 2 * ph, 0); if (we < .05f) continue;
                if (ns == cs) { cs = cs ? 2 * cs : 1 << 22; if (!(S = realloc(S, sizeof *S * (size_t)cs))) die("no memory", ""); }
                S[ns++] = (said){me, t, 0, (uint8_t)(we * 60)};
            }
            void *h = lp; lp = pt, pt = h, h = lt, lt = th, th = h, h = was, was = ok, ok = h, h = wfol, wfol = fol, fol = h;
        }
        free(r);
    }
    fclose(f); if (!ns && !nk) die("the strip says nothing of this slab", "");
    if (nsl) printf("slips: %lld ties across their cuts\n", (long long)slid);
    if (alone) {
        const size_t rest = nk % KB || !nk ? (size_t)(nk % KB) : KB; if (fwrite(K, sizeof *K, rest, no) != rest) die("disk full?", np);
        int *id = xm(4 * (size_t)NN_), nc = 0; for (int64_t at_ = 0; at_ < nk; at_ += KB) {   /* the pieces are whole only now */
            const size_t n = (size_t)(nk - at_ < KB ? nk - at_ : KB); const int64_t o = 32 + at_ * (int64_t)sizeof *K; fseeko(no, o, SEEK_SET); if (fread(K, sizeof *K, n, no) != n) die("cannot read back", np);
            for (size_t i = 0; i < n; i++) { const int me = K[i].comp, q = top(me); if (!id[q]) id[q] = ++nc; K[i].comp = id[q] - 1, K[i].m = SN * MM[me]; }
            fseeko(no, o, SEEK_SET); if (fwrite(K, sizeof *K, n, no) != n) die("disk full?", np);
        }
        vedge *E = xm(sizeof *E * (size_t)(nj + 1)); int64_t ne = 0, m = 0; for (int64_t i = 0; i < nj; i++) { const int a = top(J[i].a), b = top(J[i].b); if (a != b && id[a] && id[b]) E[ne++] = (vedge){id[a] - 1, id[b] - 1, SN * (MM[J[i].a] + J[i].k - MM[J[i].b]), J[i].w}; }
        qsort(E, (size_t)ne, sizeof *E, cmpe); for (int64_t i = 0; i < ne; i++) if (m && E[m - 1].a == E[i].a && E[m - 1].b == E[i].b && E[m - 1].k == E[i].k) E[m - 1].w += E[i].w; else E[m++] = E[i];
        const int64_t h4[4] = {nk, nc, m, H}; fseeko(no, 32 + nk * (int64_t)sizeof *K, SEEK_SET); fwrite(E, sizeof *E, (size_t)m, no); fseeko(no, 0, SEEK_SET); fwrite(h4, 8, 4, no); if (fclose(no)) die("disk full?", np);
        printf("strip: pairs of neighbours of which one or both are drawn, not followed: %.4f a node%s\n", (double)bridged / (double)nodes, onlyf ? ", none of them a tie" : ""); printf("strip alone: %lld x %lld nodes; ties that do not close %.6f a node; in the slab %lld nodes in %d pieces, %lld ties between pieces: %s\n", (long long)H, (long long)W, (double)odd / (double)nodes, (long long)nk, nc, (long long)m, np); return 0;
    }
    /* the pieces that speak here, as nodes after the vote's */
    int *id = xm(4 * (size_t)NN_), nc = 0; int64_t *size = nullptr; vedge *E = xm(sizeof *E * (size_t)(ns + nj)); size_t gs; char *g = whole(argv[4], ".g", 0, &gs); long long gn, gl2; int k = 0; if (sscanf(g, "uwv1 %lld %lld%n", &gn, &gl2, &k) != 2) die("not a graph:", argv[4]);
    for (int64_t i = 0; i < ns; i++) { const int q = top(S[i].n); if (!id[q]) id[q] = ++nc; E[i] = (vedge){(int)gn + id[q] - 1, S[i].t, SN * MM[S[i].n], (float)S[i].w / 60}; }
    size = xm(8 * (size_t)nc); for (int64_t i = 0; i < ns; i++) size[E[i].a - gn]++;
    int64_t was_ = ns; for (int64_t i = 0; i < nj; i++) { const int a = top(J[i].a), b = top(J[i].b); if (a != b && id[a] && id[b]) E[was_++] = (vedge){(int)gn + id[a] - 1, (int)gn + id[b] - 1, SN * (MM[J[i].a] + J[i].k - MM[J[i].b]), J[i].w}; }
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
/* v3's phase of a published slab (dphi.zst), as a witness: turns counted along a way from sheet to sheet. The slab after the one in use is unpacked beside the work */
typedef struct { int8_t *p; int64_t o[3], n[3]; char f[900]; } ground;
static ground GR; static struct { ground *g; pthread_t t; bool on; } RG[3];   /* the slab in use, and two ahead */
static void sums_(int64_t z, void *v) { const ground *g = v; const int64_t P = g->n[1] * g->n[2]; for (int64_t i = z * P; i < (z + 1) * P; i += g->n[2]) { int8_t a = 0; for (int64_t x = 0; x < g->n[2]; x++) a = (int8_t)(a + g->p[i + x]), g->p[i + x] = a; } }
static void *unpack_(void *v)
{
    ground *g = v; const int64_t M = g->n[0] * g->n[1] * g->n[2]; g->p = xm((size_t)M); size_t s; char *z = whole(g->f, "", 0, &s); ZSTD_DStream *d = ZSTD_createDStream(); ZSTD_inBuffer I = {z, s, 0}; ZSTD_outBuffer T = {g->p, (size_t)M, 0}; size_t r = 1;
    while (I.pos < s && T.pos < T.size) { r = ZSTD_decompressStream(d, &T, &I); if (ZSTD_isError(r)) die("does not unpack:", g->f); } if (T.pos != (size_t)M) die("another size than its slab:", g->f); ZSTD_freeDStream(d), free(z);
    uw_par_on(4, g->n[0], sums_, g); return nullptr;
}
static bool slabat(const char *dir, int64_t z, ground *g, int64_t *in)   /* DIR/slabs.tsv: folder, first voxel, size; the slab that begins at z; in: or the last one that begins before, and how many cells before */
{
    char p[900], l[512], a[256]; snprintf(p, sizeof p, "%s/slabs.tsv", dir); FILE *f = fopen(p, "r"); if (!f) die("cannot read", p); long long v[6]; bool ok = false, any = false;
    while (!ok && fgets(l, sizeof l, f)) if (sscanf(l, "%255s %lld %lld %lld %lld %lld %lld", a, v, v + 1, v + 2, v + 3, v + 4, v + 5) == 7 && (v[0] == z || (in && v[0] <= z && z < v[0] + v[3] && (z - v[0]) % 2 == 0))) { ok = !in; any = true; if (in) *in = (z - v[0]) / 2; for (int k = 0; k < 3; k++) g->o[k] = v[k], g->n[k] = v[3 + k] / 2; snprintf(g->f, sizeof g->f, "%s/%s/dphi.zst", dir, a); }
    fclose(f); return any;
}
/* a slab's papyrus (DIR/slabNN/pap.zst: a bit a cell, its first 308 planes: the scan's mean 85 and over), for counting only */
uint8_t *uw_papyrus(const char *dir, const int64_t o[3], int64_t at[3], int64_t dim[3]);   /* at: its first cell in the box asked for; dim: planes, rows, cells a row */
uint8_t *uw_papyrus(const char *dir, const int64_t o[3], int64_t at[3], int64_t dim[3])
{
    ground g = {0}; int64_t dz = 0; if (!slabat(dir, o[0], &g, &dz)) return nullptr; char *e = strstr(g.f, "dphi.zst"); snprintf(e, 9, "pap.zst"); size_t s; FILE *f = fopen(g.f, "rb"); if (!f) return nullptr; fclose(f); char *z = whole(g.f, "", 0, &s); const int64_t B = (g.n[2] + 7) / 8, M = (g.n[0] - 64) * g.n[1] * B; uint8_t *p = xm((size_t)M);
    ZSTD_DStream *d = ZSTD_createDStream(); ZSTD_inBuffer I = {z, s, 0}; ZSTD_outBuffer T = {p, (size_t)M, 0}; while (I.pos < s && T.pos < T.size) { const size_t r = ZSTD_decompressStream(d, &T, &I); if (ZSTD_isError(r)) die("does not unpack:", g.f); } if (T.pos != (size_t)M) die("another size than its slab:", g.f); ZSTD_freeDStream(d), free(z);
    at[0] = -dz, dim[0] = g.n[0] - 64; for (int k = 1; k < 3; k++) at[k] = (g.o[k] - o[k]) / 2, dim[k] = g.n[k]; return p;
}
/* the phase on a box of cells, wherever its slab lies: 0 outside */
int8_t *uw_phase(const char *dir, const int64_t o[3], const int64_t n[3]);
int8_t *uw_phase(const char *dir, const int64_t o[3], const int64_t n[3])
{
    ground g = {0}; int64_t dz = 0; if (!slabat(dir, o[0], &g, &dz)) die("no slab of the votes holds the box's first plane:", dir); const int64_t P = g.n[1] * g.n[2], dy = (g.o[1] - o[1]) / 2, dx = (g.o[2] - o[2]) / 2, z1 = dz + n[0] < g.n[0] ? dz + n[0] : g.n[0], a = dx < 0 ? -dx : 0, b = g.n[2] + dx > n[2] ? n[2] - dx : g.n[2];
    if ((g.o[1] - o[1]) % 2 || (g.o[2] - o[2]) % 2) die("the box and the slab do not lie on the same cells", ""); int8_t *q = xm((size_t)(n[0] * n[1] * n[2])); enum { LOT = 16 }; g.p = xm((size_t)(LOT * P)); size_t s; char *zb = whole(g.f, "", 0, &s); ZSTD_DStream *d = ZSTD_createDStream(); ZSTD_inBuffer I = {zb, s, 0};
    for (int64_t z = 0; z < z1; z += LOT) {   /* sixteen planes at a time, to the last one asked for */
        const int64_t m = g.n[0] - z < LOT ? g.n[0] - z : LOT; ZSTD_outBuffer T = {g.p, (size_t)(m * P), 0}; while (T.pos < T.size) { const size_t had = T.pos, at = I.pos, r = ZSTD_decompressStream(d, &T, &I); if (ZSTD_isError(r)) die("does not unpack:", g.f); if (T.pos == had && I.pos == at) die("another size than its slab:", g.f); }
        if (z + m <= dz) continue; uw_par_on(4, m, sums_, &g); for (int64_t k = 0; k < m; k++) if (z + k >= dz && z + k < z1) for (int64_t y = 0; y < g.n[1]; y++) if (y + dy >= 0 && y + dy < n[1] && b > a) memcpy(q + ((z + k - dz) * n[1] + y + dy) * n[2] + a + dx, g.p + (k * g.n[1] + y) * g.n[2] + a, (size_t)(b - a));
    }
    ZSTD_freeDStream(d), free(zb), free(g.p); return q;
}
/* turns between two points, outwards; how far every step is from a clear one (0 good, 1 none) in *bad */
static double turns_(const float a[3], const float b[3], float *bad)
{
    const float L = sqrtf((b[0] - a[0]) * (b[0] - a[0]) + (b[1] - a[1]) * (b[1] - a[1]) + (b[2] - a[2]) * (b[2] - a[2])); const int n = (int)ceilf(L); double t = 0; int none = 0, odd = 0, last = 0; bool had = false;
    for (int i = 0; i <= n; i++) {
        int64_t v[3]; bool in = true; for (int k = 0; k < 3; k++) { v[k] = (int64_t)floorf((a[k] + (b[k] - a[k]) * (float)i / (float)n + .5f - (float)GR.o[k]) / 2); in = in && v[k] >= 0 && v[k] < GR.n[k]; } const int h = in ? GR.p[(v[0] * GR.n[1] + v[1]) * GR.n[2] + v[2]] : 0;
        if (!h) { none++; continue; } if (had) { int d = h - last; if (d > 127) d -= 254; if (d < -127) d += 254; t += d / 254.; odd += abs(d) > 76; } else t += h / 254.; had = true, last = h;   /* (from the first point's own place, taken as its sheet's middle) */
    }
    *bad = !had ? 1 : (float)(none > 3 ? none - 3 : 0) / (float)(n + 1) + .5f * (float)odd; return had ? t - last / 254. : 0;
}
enum { SUB = 5, FAR = 48, TIEW = 50 };   /* points a node's square has a side (1.6 voxels apart); how far the next sheet is looked for, voxels; what a tie along the strip weighs: they are hardly ever wrong, and the next sheet found is not the next one where that has a hole */
static snode *PN; static int64_t PK, PH_, (*PCOL); static int *OWN_, *PNUM; static _Atomic int32_t *PW; static vedge *PE; static double PSG; static float CORE[2], RULEW = 2; static int *CTILE; static int PMAXC; static _Atomic int64_t PC_[8];
static int GIV0 = -1; static bool GABS;   /* the first unknown that belongs to given patches (-1: none); is it the absolute zero? */
static void heads(const int64_t h[4]) { PH_ = h[3] & 0xffffffff, GIV0 = (int)(h[3] >> 32 & 0x3fffffff) - 1, GABS = h[3] >> 62 & 1; }
#define GIVEN(k) (GIV0 >= 0 && (k)->comp >= GIV0)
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
static bool *CHG; static int *POLD; static double BSG = 1; static _Thread_local bool MET;   /* uw loop: pieces whose number changed; does a way meet one? */
/* the next sheet outwards from a point: its winding there and how far it is; null: none in reach */
static const snode *nextout(const quad *Q, const float p[3], double w, float *dist, double *wo)
{
    for (float t = 3; t < FAR; t += 1) {
        const float q[3] = {p[0] + t * Q->n[0], p[1] + t * Q->n[1], p[2] + t * Q->n[2]}; const int64_t c = cellof(q); if (c < 0) return nullptr; const int o = OWN_[c]; if (!o) continue;
        const quad R = square((o - 1) / (SUB * SUB)); float x[3]; const snode *k = spot(&R, (o - 1) % (SUB * SUB), x); const float al = R.n[0] * Q->n[0] + R.n[1] * Q->n[1] + R.n[2] * Q->n[2]; if (al < .5f) continue;
        const float d = (x[0] - p[0]) * Q->n[0] + (x[1] - p[1]) * Q->n[1] + (x[2] - p[2]) * Q->n[2]; if (d < 3) continue;
        if (CHG && CHG[k->comp]) MET = true;
        *wo = windat(k, x); if (PNUM && fabs(*wo - w) < .5) continue;   /* the same sheet once more */
        *dist = d; return k;
    }
    return nullptr;
}
/* how far apart sheets lie hereabouts, by cubes of 256 voxels: the ways at two fifths from the shortest to the next sheet of strip, for the longer ones have a sheet missing on them. So many turns a way most likely is */
enum { CUBE = 256 };
static float *GAP; static _Atomic int (*GH)[FAR + 1]; static int64_t GN_[3];
static int64_t cube_(const float p[3]) { int64_t j = 0; for (int a = 0; a < 3; a++) { const int64_t c = (int64_t)floorf((p[a] - (float)O[a]) / CUBE) + 1; if (c < 0 || c >= GN_[a]) return -1; j = j * GN_[a] + c; } return j; }
static _Atomic int64_t GC[3]; static float PCT = .4f;
static void guess_(int64_t b, void *v)
{
    (void)v; for (int64_t i = b * 4096; i < (b + 1) * 4096 && i < PK; i++) {
        if (GAP[i] <= 0) continue; const int64_t j = cube_(PN[i].p); if (j < 0) continue; int64_t all = 0, n = 0; int k = 0; for (int q = 0; q <= FAR; q++) all += GH[j][q]; if (all < 40) continue;
        while (k < FAR && (float)(n + GH[j][k]) < PCT * (float)all) n += GH[j][k++]; const float sp = (float)k + (PCT * (float)all - (float)n) / (float)(GH[j][k] + 1), t = GAP[i] / sp; const int u = t < 1 ? 1 : (int)lrintf(t);
        vedge *e = PE + 2 * i + 1; e->k += u - 1, e->w = fabsf(t - (float)u) < .3f || t < 1 ? .5f / (float)u : .1f / (float)u; atomic_fetch_add(&GC[u == 1 ? 0 : u == 2 ? 1 : 2], 1);
    }
}
static void link_(int64_t b, void *v)
{
    (void)v; for (int64_t i = b * 4096; i < (b + 1) * 4096 && i < PK; i++) { if (PN[i].p[0] < CORE[0] || PN[i].p[0] >= CORE[1]) continue; const quad Q = square(i); if (!Q.ok) continue; float p[3], d; double wo; const snode *k = spot(&Q, SUB * SUB / 2, p); const double w = windat(k, p); const snode *n = nextout(&Q, p, w, &d, &wo); if (n) CTILE[n->comp] = n->c / 64, CTILE[k->comp] = k->c / 64; if (n && n->comp != k->comp && d >= 5) { const int kk = (int)lrint(1 - (wo - w)); PE[2 * i] = (vedge){k->comp, n->comp, kk, -RULEW}, PE[2 * i + 1] = (vedge){k->comp, n->comp, kk, d < 24 ? .5f : .1f}, GAP[i] = d; const int64_t j = cube_(PN[i].p); if (j >= 0) atomic_fetch_add_explicit(&GH[j][(int)d], 1, memory_order_relaxed);
        if (GR.p) { float bad; const float x[3] = {p[0] + d * Q.n[0], p[1] + d * Q.n[1], p[2] + d * Q.n[2]}; const int t = (int)lrint(turns_(p, x, &bad)); if (bad < .2f && t > 0 && t < 8) { atomic_fetch_add(&PC_[t == 1 ? 2 : 3], 1); PE[2 * i + 1] = (vedge){k->comp, n->comp, kk + t - 1, 1}, GAP[i] = 0; } else atomic_fetch_add(&PC_[4], 1); } } }   /* (nearer than half a sheet: the same sheet laid twice) */
}
static void put(int64_t c, double w) { const int32_t x = (int32_t)lrint(65536 * w); int32_t o = atomic_load_explicit(PW + c, memory_order_relaxed); while ((o == INT32_MIN || x < o) && !atomic_compare_exchange_weak(PW + c, &o, x)); }
/* the coarse picture: every point that has a next sheet says what the winding is at its block's middle and how it slopes there; six sums a block: weight, value, its square, slope up / outwards / round */
static double *BK; static int BV; static int64_t BN[3], BO[3]; static pthread_mutex_t BM[256];
static void block_(int64_t b, void *v)
{
    (void)v; for (int64_t i = b * 4096; i < (b + 1) * 4096 && i < PK; i++) {
        if (PN[i].p[0] < CORE[0] || PN[i].p[0] >= CORE[1]) continue; const quad Q = square(i); if (!Q.ok) continue; float p[3], d; double wo; const snode *k = spot(&Q, SUB * SUB / 2, p); const double w = windat(k, p); MET = CHG && CHG[k->comp]; const snode *q = nextout(&Q, p, w, &d, &wo); if (!q || (CHG && !MET)) continue; const double st = wo - w; if (st < .5 || st > 6.5) continue;
        double cy, cx; mid(p[0], &cy, &cx); const double y = p[1] - cy, x = p[2] - cx, r2 = y * y + x * x + 1, ta[3] = {0, SN * x / r2 / (2 * M_PI), -SN * y / r2 / (2 * M_PI)}, tn = ta[1] * Q.n[1] + ta[2] * Q.n[2]; double g[3], c[3]; int64_t o = 0; bool in = true;
        for (int a = 0; a < 3; a++) g[a] = (st / d - tn) * Q.n[a] + ta[a];   /* a turn in d along the normal, and along the sheet the angle's own rise */
        /* at half the way to the next sheet, where the slope was measured */
        double e[3], dv = 0; for (int a = 0; a < 3; a++) { e[a] = p[a] + .5 * d * Q.n[a]; const int64_t m = (int64_t)floor((e[a] + .5 - (double)BO[a]) / BV); in = in && m >= 0 && m < BN[a]; o = o * BN[a] + m; c[a] = (double)(BO[a] + m * BV) + .5 * BV - .5; dv += g[a] * (c[a] - e[a]); } if (!in) continue;
        const double val = w + .5 * st + dv, l = sqrt(r2), u = BSG * (d < 24 ? 1 : .5) * (GIVEN(k) ? 64 : 1); pthread_mutex_lock(&BM[o & 255]); double *B = BK + 6 * o; B[0] += u, B[1] += u * val, B[2] += u * val * val, B[3] += u * g[0], B[4] += u * (g[1] * y + g[2] * x) / l, B[5] += u * (g[2] * y - g[1] * x) / l; pthread_mutex_unlock(&BM[o & 255]);
    }
}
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
/* given ground (uw given): the cells within some two of a patch take the winding from it alone: its number and angle, and the distance from it by the sheets' spacing there, so that a surface cut from the volume at the patch's own winding runs through the patch.
   Which cells: uw_given, for uw fill, which leaves them as they are */
int64_t *uw_given, uw_givens; typedef struct { int64_t c; int32_t w; float d; } gcell; static gcell *GC_; static int64_t GCN, GCC; static float *GSP, GMID; static pthread_mutex_t GCM = PTHREAD_MUTEX_INITIALIZER;
static int bycell(const void *a, const void *b) { const gcell *x = a, *y = b; return x->c != y->c ? (x->c < y->c ? -1 : 1) : x->d != y->d ? (x->d < y->d ? -1 : 1) : (x->w > y->w) - (x->w < y->w); }
static void gspace_(int64_t b, void *v) { (void)v; for (int64_t i = b * 4096; i < (b + 1) * 4096 && i < PK; i++) { if (!GIVEN(PN + i)) continue; const quad Q = square(i); if (!Q.ok) continue; float p[3], d; double wo; const snode *k = spot(&Q, SUB * SUB / 2, p); const double w = windat(k, p); GSP[i] = nextout(&Q, p, w, &d, &wo) && wo - w > .5 && wo - w < 1.5 ? d : 0; } }
static void gcells_(int64_t b, void *v)
{
    (void)v; gcell *S = nullptr; int64_t n = 0, cap = 0; for (int64_t i = b * 256; i < (b + 1) * 256 && i < PK; i++) {
        if (!GIVEN(PN + i)) continue; const quad Q = square(i); if (!Q.ok) continue; const float *q[4] = {Q.q[0]->p, Q.q[1]->p, Q.q[2]->p, Q.q[3]->p}; const float sp = GSP[i] > .4f * GMID && GSP[i] < 2.5f * GMID ? GSP[i] : GMID, band = fminf(3.5f, .45f * (GSP[i] > 0 ? GSP[i] : GMID)); int64_t lo[3], hi[3];
        for (int a = 0; a < 3; a++) { const float l = fminf(fminf(q[0][a], q[1][a]), fminf(q[2][a], q[3][a])) - band - 3, h = fmaxf(fmaxf(q[0][a], q[1][a]), fmaxf(q[2][a], q[3][a])) + band + 3; lo[a] = (int64_t)floorf((l + .5f - (float)O[a]) / 2), hi[a] = (int64_t)floorf((h + .5f - (float)O[a]) / 2); if (lo[a] < 0) lo[a] = 0; if (hi[a] >= D[a]) hi[a] = D[a] - 1; }
        for (int64_t z = lo[0]; z <= hi[0]; z++) for (int64_t y = lo[1]; y <= hi[1]; y++) for (int64_t x = lo[2]; x <= hi[2]; x++) {
            const float c[3] = {(float)(O[0] + 2 * z) + .5f, (float)(O[1] + 2 * y) + .5f, (float)(O[2] + 2 * x) + .5f}; float f = .5f, g = .5f, su[3], sv[3], e[3];
            for (int it = 0; it < 5; it++) {   /* the foot of the cell's middle on the square's own surface */
                float uu = 0, uv = 0, vv = 0, ue = 0, ve = 0; for (int a = 0; a < 3; a++) { su[a] = (1 - g) * (q[2][a] - q[0][a]) + g * (q[3][a] - q[1][a]), sv[a] = (1 - f) * (q[1][a] - q[0][a]) + f * (q[3][a] - q[2][a]), e[a] = c[a] - ((1 - f) * ((1 - g) * q[0][a] + g * q[1][a]) + f * ((1 - g) * q[2][a] + g * q[3][a])); uu += su[a] * su[a], uv += su[a] * sv[a], vv += sv[a] * sv[a], ue += su[a] * e[a], ve += sv[a] * e[a]; }
                const float det = uu * vv - uv * uv; if (it == 4 || !(det > 1e-6f)) break; f += (ue * vv - ve * uv) / det, g += (ve * uu - ue * uv) / det; if (fabsf(f - .5f) > 3 || fabsf(g - .5f) > 3) break;
            }
            const float lu = sqrtf(su[0] * su[0] + su[1] * su[1] + su[2] * su[2]) + 1e-6f, lv = sqrtf(sv[0] * sv[0] + sv[1] * sv[1] + sv[2] * sv[2]) + 1e-6f, by = fmaxf(fmaxf(-f, f - 1) * lu, fmaxf(-g, g - 1) * lv); if (by > 3) continue;   /* up to 3 voxels past its edge, so that a point on the edge has given cells all round */
            float m[3] = {su[1] * sv[2] - su[2] * sv[1], su[2] * sv[0] - su[0] * sv[2], su[0] * sv[1] - su[1] * sv[0]}; const float l = sqrtf(m[0] * m[0] + m[1] * m[1] + m[2] * m[2]) + 1e-9f, d = (float)PSG * (m[0] * e[0] + m[1] * e[1] + m[2] * e[2]) / l; if (fabsf(d) > band) continue;
            if (n == cap && !(S = realloc(S, sizeof *S * (size_t)(cap = cap ? 2 * cap : 4096)))) die("no memory", ""); S[n++] = (gcell){(z * D[1] + y) * D[2] + x, (int32_t)lrint(65536 * (windat(Q.q[(f > .5f) * 2 + (g > .5f)], c) + d / sp)), fabsf(d) + (by > .02f ? 100 : 0)};
        }
    }
    if (n) { pthread_mutex_lock(&GCM); if (GCN + n > GCC) { GCC = 2 * (GCN + n); if (!(GC_ = realloc(GC_, sizeof *GC_ * (size_t)GCC))) die("no memory", ""); } memcpy(GC_ + GCN, S, sizeof *S * (size_t)n), GCN += n; pthread_mutex_unlock(&GCM); } free(S);
}
static int64_t *GAT; static gcell *GS_; static void gsort_(int64_t z, void *v) { (void)v; qsort(GS_ + GAT[z], (size_t)(GAT[z + 1] - GAT[z]), sizeof *GS_, bycell); }
static void gstamp(void)   /* into PW, after the strip was laid */
{
    uw_given = nullptr, uw_givens = 0; if (GIV0 < 0) return; GSP = xm(4 * (size_t)PK + 4), GC_ = nullptr, GCN = GCC = 0; uw_par_for((PK + 4095) / 4096, gspace_, nullptr); int64_t h[4 * FAR + 1] = {0}, n = 0, s = 0; for (int64_t i = 0; i < PK; i++) if (GSP[i] > 0) h[(int)fminf(4 * FAR, 4 * GSP[i])]++, n++; int k = 0; while (k < 4 * FAR && s + h[k] < (n + 1) / 2) s += h[k++]; GMID = n > 100 ? (float)k / 4 + .125f : 14;
    uw_par_for((PK + 255) / 256, gcells_, nullptr); free(GSP); if (!GCN) { free(GC_); return; } const int64_t P = D[1] * D[2]; GAT = xm(8 * (size_t)(D[0] + 2)), GS_ = xm(sizeof *GS_ * (size_t)GCN); for (int64_t i = 0; i < GCN; i++) GAT[GC_[i].c / P + 2]++; for (int64_t z = 2; z < D[0] + 2; z++) GAT[z] += GAT[z - 1]; for (int64_t i = 0; i < GCN; i++) GS_[GAT[GC_[i].c / P + 1]++] = GC_[i]; free(GC_); uw_par_for(D[0], gsort_, nullptr);
    uw_given = xm(8 * (size_t)GCN); for (int64_t i = 0; i < GCN; i++) if (!i || GS_[i].c != GS_[i - 1].c) uw_given[uw_givens++] = GS_[i].c, PW[GS_[i].c] = GS_[i].w; free(GS_), free(GAT); printf("uw pair: %lld cells are given ground, sheets %.1f voxels apart about it\n", (long long)uw_givens, GMID);
}
static char NF[900]; static int CUT; static const char *SLABS; static int64_t PALL;
/* the nodes of the window that O and D name, with 16 voxels round it, out of the file, in its order: columns, then rows */
static snode *ALLN; enum { PB = 1 << 18 };
int cmd_quick(int argc, char **argv);
static double sec_(void) { static struct timespec a; static bool on; struct timespec b; clock_gettime(CLOCK_MONOTONIC, &b); if (!on) a = b, on = true; return (double)(b.tv_sec - a.tv_sec) + 1e-9 * (double)(b.tv_nsec - a.tv_nsec); }
/* uw slab: one process for a slab, what uw pair makes goes on to uw fill and that to uw pack in memory */
bool uw_hand; int32_t *uw_w, *uw_laid; uint8_t *uw_k; int8_t *uw_p; 
static snode **SB; static int64_t *SBN; enum { SBJ = 64 };
static void some_(int64_t j, void *v)   /* of the strip's nodes only those of the window, read side by side: all of a large scroll's take 12 GB */
{
    (void)v; const float lo = (float)O[0] - 16, hi = (float)(O[0] + 2 * D[0]) + 16; int64_t a = PALL * j / SBJ, n = 0, cap = 1 << 16; const int64_t b = PALL * (j + 1) / SBJ; enum { Q = 1 << 15 }; snode *B = xm(sizeof *B * Q), *S = xm(sizeof *S * (size_t)cap);
    FILE *f = fopen(NF, "rb"); if (!f) die("cannot read", NF); fseeko(f, 32 + a * (int64_t)sizeof(snode), SEEK_SET);
    for (; a < b; a += Q) { const size_t m = (size_t)(b - a < Q ? b - a : Q); if (fread(B, sizeof *B, m, f) != m) die("short:", NF); for (size_t i = 0; i < m; i++) if (B[i].p[0] >= lo && B[i].p[0] < hi) { if (n == cap && !(S = realloc(S, sizeof *S * (size_t)(cap *= 2)))) die("no memory", ""); S[n++] = B[i]; } }
    fclose(f), free(B); SB[j] = S, SBN[j] = n;
}
static void none_(int64_t z, void *v) { int32_t *w = (int32_t *)v + z * D[1] * D[2]; for (int64_t i = 0; i < D[1] * D[2]; i++) w[i] = INT32_MIN; }
static void all_(void)   /* all of the strip's nodes, for uw fit */
{
    FILE *f = fopen(NF, "rb"); if (!f) die("cannot read", NF); fseeko(f, 32, SEEK_SET); ALLN = xm(sizeof *ALLN * (size_t)PALL);
    for (int64_t i = 0; i < PALL; i += PB) { const size_t n = (size_t)(PALL - i < PB ? PALL - i : PB); if (fread(ALLN + i, sizeof *ALLN, n, f) != n) die("short:", NF); } fclose(f);
}
static int64_t OCAP;   /* the cells OWN_ has room for: from window to window it is wiped side by side, not given back (12 GB of pages took a second to give back) */
static void wipe_(int64_t z, void *v) { (void)v; memset(OWN_ + z * D[1] * D[2], 0, 4 * (size_t)(D[1] * D[2])); }
static bool BOXED; static int64_t OB[3], DB[3];   /* many windows: each has the box of its own nodes, on the same cubes of 256 voxels as the whole */
static void pick(void)
{
    free(PN), SB = xm(sizeof *SB * SBJ), SBN = xm(8 * SBJ); uw_par_for(SBJ, some_, nullptr); PK = 0; for (int j = 0; j < SBJ; j++) PK += SBN[j];
    PN = xm(sizeof *PN * (size_t)(PK + 1)); int64_t at = 0; for (int j = 0; j < SBJ; j++) memcpy(PN + at, SB[j], sizeof *PN * (size_t)SBN[j]), at += SBN[j], free(SB[j]); free(SB), free(SBN);
    free(PCOL), PCOL = nullptr, PMAXC = -1; if (!PK) return; if (PK >= INT32_MAX / (SUB * SUB)) die("too many nodes in one window", "");
    PMAXC = PN[PK - 1].c; PCOL = xm(8 * (size_t)(PMAXC + 3)); for (int64_t i = 0; i < PK; i++) PCOL[PN[i].c + 1]++; for (int c = 0; c <= PMAXC; c++) PCOL[c + 1] += PCOL[c]; PCOL[PMAXC + 2] = PCOL[PMAXC + 1];
}
/* which side is out: one answer for the whole strip, so that folds are no riddle */
static void box_(void)
{
    float lo[3] = {0, 1e9f, 1e9f}, hi[3] = {0, -1e9f, -1e9f}; for (int64_t i = 0; i < PK; i++) for (int a = 1; a < 3; a++) { const float x = PN[i].p[a]; if (x < lo[a]) lo[a] = x; if (x > hi[a]) hi[a] = x; }
    for (int a = 1; a < 3; a++) { int64_t l = PK ? (int64_t)floorf((lo[a] - 16 - (float)OB[a]) / CUBE) * CUBE : 0, h = PK ? (int64_t)ceilf((hi[a] + 16 - (float)OB[a]) / CUBE) * CUBE : 2; if (l < 0) l = 0; if (h > 2 * DB[a]) h = 2 * DB[a]; O[a] = OB[a] + l, D[a] = (h - l) / 2; }
    const int64_t m = D[0] * D[1] * D[2]; if (OWN_ && m <= OCAP) uw_par_for(D[0], wipe_, nullptr); else free(OWN_), OWN_ = xm(4 * (size_t)m), OCAP = m;
}
static void look(void) { pick(); if (BOXED) box_(); }
static void out_(void)
{
    PSG = 1; double out = 0, all = 0; for (int64_t i = 0; i < PK; i += 97) { const quad Q = square(i); if (!Q.ok) continue; double cy, cx; mid(PN[i].p[0], &cy, &cx); const double a = PN[i].p[1] - cy, b = PN[i].p[2] - cx, l = sqrt(a * a + b * b) + 1e-9, e = (Q.n[1] * a + Q.n[2] * b) / l; out += e > 0, all++; }
    if (out < all / 2) PSG = -1, out = all - out; printf("uw pair: %lld nodes to begin with, %.4f of them face outwards\n", (long long)PK, out / all);
}
/* the strip's readings summed on blocks (BK), window by window. hit: only these windows; with CHG only ways that meet a piece that changed, times BSG */
static void gather(int64_t o0, int64_t allz, int first, const bool *hit)
{
    if (first) { int64_t nb = 1; for (int a = 0; a < 3; a++) BO[a] = a ? OB[a] : o0, BN[a] = (2 * (a ? DB[a] : allz) + BV - 1) / BV, nb *= BN[a]; free(BK), BK = xm(48 * (size_t)nb); static bool on; for (int i = 0; i < 256 && !on; i++) pthread_mutex_init(BM + i, nullptr); on = true; }
    for (int64_t z = 0, k = 0;; z += 372 - 64, k++) {
        if (!hit || hit[k]) {
            if (O[0] != o0 + 2 * z || hit || !PK || !OWN_) O[0] = o0 + 2 * z, look();
            if (PK) { CORE[0] = z ? (float)O[0] + 64 : -1e9f, CORE[1] = z + 372 < allz ? (float)(O[0] + 744 - 64) : 1e9f; uw_par_for((PK + 4095) / 4096, own_, nullptr); int *now = PNUM; if (CHG) PNUM = POLD, BSG = -1, uw_par_for((PK + 4095) / 4096, block_, nullptr), PNUM = now, BSG = 1; uw_par_for((PK + 4095) / 4096, block_, nullptr); }
            if (getenv("UW_TIME")) printf("uw pair: blocks from %lld: %.1f s\n", (long long)O[0], sec_()), fflush(stdout);
        }
        if (z + 372 >= allz) break;
    }
    if (BOXED) free(OWN_), OWN_ = nullptr, OCAP = 0;
}
int cmd_pair(int argc, char **argv);
int cmd_pair(int argc, char **argv)
{
    sec_();
    if (argc < 5) return fprintf(stderr, "usage: the head of uwvol.c\n"), 2;
    for (int i = 5; i + 1 < argc; i += 2) if (!strcmp(argv[i], "--org")) three(argv[i + 1], O); else if (!strcmp(argv[i], "--dim")) three(argv[i + 1], D); else if (!strcmp(argv[i], "--sense")) SN = atoi(argv[i + 1]); else if (!strcmp(argv[i], "--umb")) umb(argv[i + 1]); else if (!strcmp(argv[i], "--cut")) CUT = atoi(argv[i + 1]); else if (!strcmp(argv[i], "--pct")) PCT = strtof(argv[i + 1], nullptr); else if (!strcmp(argv[i], "--rule")) RULEW = strtof(argv[i + 1], nullptr); else if (!strcmp(argv[i], "--blocks")) BV = atoi(argv[i + 1]); else if (!strcmp(argv[i], "--slabs")) SLABS = argv[i + 1]; else die("what is", argv[i]);
    if (D[0] < 2 || !nu) die("--org, --dim and --umb are needed", ""); for (int a = 0; a < 3; a++) D[a] /= 2;
    snprintf(NF, sizeof NF, "%s.nodes", argv[2]); FILE *nf = fopen(NF, "rb"); int64_t h[4]; if (!nf || fread(h, 8, 4, nf) != 4) die("cannot read", NF); const int64_t nc = h[1], ne = h[2]; PALL = h[0], heads(h);
    vedge *T = xm(sizeof *T * (size_t)(ne + 1)); fseeko(nf, 32 + PALL * (int64_t)sizeof(snode), SEEK_SET); if (fread(T, sizeof *T, (size_t)ne, nf) != (size_t)ne) die("short:", NF); fclose(nf);
    const bool two = strcmp(argv[3], "-"); size_t s; if (two) { PNUM = whole(argv[3], "", 0, &s); if ((int64_t)(s / 4) != nc) die("not this strip's numbers:", argv[3]); }
    CTILE = xm(4 * (size_t)nc + 4); memset(CTILE, 255, 4 * (size_t)nc); const int64_t allz = D[0], o0 = O[0]; if ((!two || BV) && D[0] > 372) D[0] = 372;   /* one solve of a whole scroll: its links are looked for in windows of 744 voxels, 64 of them shared with the next on each side */
    BOXED = !two || BV; memcpy(OB, O, sizeof OB), memcpy(DB, D, sizeof DB); if (D[0] < allz) O[0] = o0 + allz; look(); if (!PK) die("no node of the strip lies in the middle of the box", ""); out_(); if (O[0] != o0) O[0] = o0, look();
    const size_t M = (size_t)(D[0] * D[1] * D[2]); if (!BOXED) OWN_ = xm(4 * M); char p[900];
    if (two && BV) {
        gather(o0, allz, 1, nullptr); int64_t nb = 1; for (int a = 0; a < 3; a++) nb *= BN[a];
        snprintf(p, sizeof p, "%s.blk", argv[4]); FILE *o = uw_new(p, "wb"); const int64_t h8[8] = {BV, BO[0], BO[1], BO[2], BN[0], BN[1], BN[2], 0}; fwrite(h8, 8, 8, o); int64_t has = 0;
        for (int64_t i = 0; i < nb; i++) { const double *B = BK + 6 * i; float q[6] = {0}; if (B[0] > 0) { const double m = B[1] / B[0]; q[0] = (float)B[0], q[1] = (float)m, q[2] = (float)sqrt(fmax(B[2] / B[0] - m * m, 0)); for (int k = 3; k < 6; k++) q[k] = (float)(BV * B[k] / B[0]); has++; } fwrite(q, 4, 6, o); }
        uw_end(o, p); printf("uw pair: %lld x %lld x %lld blocks of %d voxels, %.4f with a reading: %s\n", (long long)BN[0], (long long)BN[1], (long long)BN[2], BV, (double)has / (double)nb, p); return 0;
    }
    if (!two) {
        int64_t n = 0, m = 0, across = 0, cap = 1 << 22; vedge *Q = xm(sizeof *Q * (size_t)cap);
        for (int64_t z = 0;; z += 372 - 64) {   /* (cells) */
            O[0] = o0 + 2 * z; if (z) look();
            if (SLABS) {
                if (z) { if (RG[0].g) free(RG[0].g->p), free(RG[0].g); RG[0] = RG[1], RG[1] = RG[2], RG[2].g = nullptr, RG[2].on = false; }
                for (int a = 0; a < 3; a++) if (!RG[a].g) { ground *g = xm(sizeof *g); if (slabat(SLABS, O[0] + a * 2 * (372 - 64), g, nullptr)) RG[a].g = g, RG[a].on = !pthread_create(&RG[a].t, nullptr, unpack_, g); else free(g); }
                if (RG[0].on) pthread_join(RG[0].t, nullptr), RG[0].on = false; if (RG[0].g) GR = *RG[0].g; else GR.p = nullptr;
            }
            if (PK) {
                CORE[0] = z ? (float)O[0] + 64 : -1e9f, CORE[1] = z + 372 < allz ? (float)(O[0] + 744 - 64) : 1e9f; PE = xm(sizeof *PE * (size_t)(2 * PK)), GAP = xm(4 * (size_t)PK); int64_t nq = 1; for (int a = 0; a < 3; a++) GN_[a] = 2 * D[a] / CUBE + 3, nq *= GN_[a]; GH = xm(sizeof *GH * (size_t)nq); uw_par_for((PK + 4095) / 4096, own_, nullptr), uw_par_for((PK + 4095) / 4096, link_, nullptr), uw_par_for((PK + 4095) / 4096, guess_, nullptr); free(GAP), free(GH);
                int64_t k = 0, u = 0; for (int64_t i = 0; i < 2 * PK; i++) if (PE[i].w != 0) { const vedge e = PE[i]; PE[k++] = e.a < e.b || e.w < 0 ? e : (vedge){e.b, e.a, -e.k, e.w}; }
                across += k / 2; qsort(PE, (size_t)k, sizeof *PE, cmpe); for (int64_t i = 0; i < k; i++) if (u && PE[u - 1].a == PE[i].a && PE[u - 1].b == PE[i].b && PE[u - 1].k == PE[i].k && (PE[u - 1].w < 0) == (PE[i].w < 0)) PE[u - 1].w += PE[i].w; else PE[u++] = PE[i];
                if (n + u + ne > cap) { cap = 2 * (n + u + ne); if (!(Q = realloc(Q, sizeof *Q * (size_t)cap))) die("no memory", ""); } memcpy(Q + n, PE, sizeof *Q * (size_t)u), n += u, free(PE);
            }
            if (allz > 372) printf("uw pair: from %lld: %lld nodes, %lld links so far; %.1f s\n", (long long)O[0], (long long)PK, (long long)n, sec_()), fflush(stdout);
            if (z + 372 >= allz) break;
        }
        PE = Q; const double gc = (double)(GC[0] + GC[1] + GC[2]) + 1; printf("uw pair: by the spacing hereabouts the next sheet is one turn on %.4f, two %.4f, more %.4f\n", (double)GC[0] / gc, (double)GC[1] / gc, (double)GC[2] / gc); if (SLABS) printf("uw pair: the phase counts one turn to the next sheet on %.4f, more on %.4f, is unclear on %.4f\n", (double)PC_[2] / (double)(PC_[2] + PC_[3] + PC_[4]), (double)PC_[3] / (double)(PC_[2] + PC_[3] + PC_[4]), (double)PC_[4] / (double)(PC_[2] + PC_[3] + PC_[4]));
        FILE *hf = nullptr; int64_t nh = 0; if (CUT) { snprintf(p, sizeof p, "%s.held", argv[4]); hf = uw_new(p, "wb"); }
        for (int64_t i = 0; i < ne; i++) { const vedge e = T[i]; if (e.w < 0) { PE[n++] = e; continue; } if (CUT) { const int ca = CTILE[e.a], cb = CTILE[e.b]; if (ca != cb && ca >= 0 && cb >= 0 && (ca > cb ? ca : cb) % CUT == 0) { fwrite(&e, sizeof e, 1, hf), nh++; continue; } } const float w = e.w * TIEW; PE[n++] = e.a < e.b ? (vedge){e.a, e.b, e.k, w} : (vedge){e.b, e.a, -e.k, w}; }
        if (CUT) uw_end(hf, p), printf("uw pair: %lld ties along the strip kept back, all that cross every %dth column of tiles: %s\n", (long long)nh, CUT, p);
        qsort(PE, (size_t)n, sizeof *PE, cmpe); for (int64_t i = 0; i < n; i++) if (m && PE[m - 1].a == PE[i].a && PE[m - 1].b == PE[i].b && PE[m - 1].k == PE[i].k && (PE[m - 1].w < 0) == (PE[i].w < 0)) PE[m - 1].w += PE[i].w; else PE[m++] = PE[i];
        vedge *V = xm(sizeof *V * (size_t)m); memcpy(V, PE, sizeof *V * (size_t)m), qsort(V, (size_t)m, sizeof *V, heavy); PA = xm(4 * (size_t)nc), MM = xm(4 * (size_t)nc); for (int64_t i = 0; i < nc; i++) PA[i] = (int)i; for (int64_t i = 0; i < m; i++) if (V[i].w > 0) tie(V[i].a, V[i].b, V[i].k);
        int *num = xm(4 * (size_t)nc), *cn = xm(4 * (size_t)nc), best = 0; for (int64_t i = 0; i < nc; i++) cn[top((int)i)]++, num[i] = MM[i]; for (int i = 1; i < nc; i++) if (cn[i] > cn[best]) best = i;
        snprintf(p, sizeof p, "%s.g", argv[4]); FILE *o = uw_new(p, "wb"); fprintf(o, "uwv1 %lld %lld\n", (long long)nc, (long long)m), fwrite(num, 4, (size_t)nc, o), fwrite(PE, sizeof *PE, (size_t)m, o), uw_end(o, p);
        printf("uw pair: %lld nodes see the next sheet outwards; %lld links between %lld pieces, %lld of them in one body: %s\n", (long long)across, (long long)m, (long long)nc, (long long)cn[best], p); return 0;
    }
    if (getenv("UW_TIME")) printf("uw pair: nodes there: %.1f s\n", sec_()), fflush(stdout);
    PW = xm(4 * M); uw_par_for(D[0], none_, PW);
    uw_par_for((PK + 4095) / 4096, own_, nullptr); if (getenv("UW_TIME")) printf("uw pair: whose cell: %.1f s\n", sec_()), fflush(stdout); uw_par_for((PK + 4095) / 4096, lay_, nullptr); gstamp(); if (getenv("UW_TIME")) printf("uw pair: laid: %.1f s\n", sec_()), fflush(stdout); int64_t has = 0; for (size_t i = 0; i < M; i += 101) has += PW[i] != INT32_MIN; has *= 101;
    const double n = (double)PC_[2]; printf("uw pair: outwards of a point the next sheet is one turn on %.4f, more %.4f (a sheet between is missing), less %.4f, none in reach %.4f; %.4f of all cells have a winding\n", (double)PC_[6] / n, (double)PC_[4] / n, (double)PC_[5] / n, (double)PC_[3] / n, (double)has / (double)M);
    if (uw_hand) { uw_laid = (int32_t *)PW; free(OWN_), free(PN), free(PCOL), free(T), free(CTILE), free(PNUM), OWN_ = nullptr, PN = nullptr, PCOL = nullptr, PNUM = nullptr; for (int i = 0; i < 8; i++) PC_[i] = 0; return 0; }   /* (called again for the next slab) */
    snprintf(p, sizeof p, "%s.giv", argv[4]); remove(p); if (uw_givens) { FILE *g = uw_new(p, "wb"); fwrite(uw_given, 8, (size_t)uw_givens, g), uw_end(g, p); }
    snprintf(p, sizeof p, "%s.w.i32", argv[4]); FILE *o = uw_new(p, "wb"); for (size_t i = 0; i < M; i += (size_t)(D[1] * D[2])) fwrite((const void *)(PW + i), 4, (size_t)(D[1] * D[2]), o); uw_end(o, p); return 0;
}
/* ---- uw given: known good patches as ground that nothing may move ----
   uw given NODES DIR TABLE OUT --umb FILE [--sense -1] [--scale 1 | --map FILE] [--slack 5] [--room 3] [--places 4] [--firm 0] [--soft 0 [--seam 50]] [--thin .5] [--aside 1] [--listed 1] [--z A,B]
   between uw strip (.. - OUT) and uw pair (.. - OUT). NODES: the strip alone (NODES.nodes), - for no strip at all. DIR: patches, a tifxyz folder each, on the disk or in DIR's zip files. TABLE (- for none): a line a patch: NAME, then `abs N`, or `rel GROUP K`, or nothing, then maybe z y x: the point the number belongs to (else the patch's
   first point, row by row). N is the winding's whole number there: winding = N + SENSE a / 2 pi, a the angle about the centre line (-pi .. pi, cut behind it); K: as far the patches of a group lie apart. Along a patch the number runs on by itself. --scale: voxels of the strip's level per voxel of the patches';
   --map: 12 numbers, 3 lines of 4: z, y, x of the strip's level from z, y, x of the patches' (patches drawn on another scan). --thin: a patch finer than 8 voxels is thinned to that as long as none of its points then lies further off, voxels. --listed 1: only the patches that TABLE names. --z: only what lies in the planes A .. B - 1.
   Exact by the way it is put, not by weight: all patches with an absolute number are ONE unknown of the solve (the number 0, taken off at the end), each group is one, each patch without a number one. What the patches say of one another is a rule no weight can break (HARD): under --slack voxels apart two of them
   may be the same sheet, further apart the outer one has the higher number, and for every turn between them there must be --room voxels; --places: so many points (25 a square of 8 voxels, one a square for the next patch outwards) must say so, --firm: and on so many squares (20 with --aside). Rules that cannot all be met, in one patch, between two or round a chain of them, stop the run, with names and places.
   --aside 1, for many patches that a program made, whose faults are small and many. Two patches go by what most of their places say of each other (area, not number of places). Where up to a fifth of it says otherwise (sheets pressed together, a rim that jumps), those squares and two rows round them are CUT OUT of the smaller patch; it is looked again, up to four times.
   Set aside whole: what contradicts itself; of patches that contradict one another over more than that, the smallest area that leaves no such pair (as near as a greedy choice comes); what lost over .3 of its squares; with --soft 0 at last, the largest first, each patch for which no number fits all that stand (one with a number of its own goes before all without).
   --soft W (1 with --aside): what patches without known numbers say of one another is no rule that must hold but evidence, W a square, as the strip's ties are, one a node: among thousands of patches a few dozen wrong rules that must hold push all that lies outside them a turn too far each. Each such patch is cut into tiles of 64 x 64 nodes,
   tied by --seam a node of their border: the solve may let it jump a turn where all round it says so. After uw pair, quick and loop: uw given NODES OUT - OUT2 --numbers OUT_L.n (OUT: what this one wrote) puts the patches together again with the numbers found, each of them absolute, cuts one that jumps in two at the seam,
   and cuts out or sets aside what does not fit; then pair, quick --given OUT2, loop once more.
   OUT.aside: a line each, with the reason and the place; and a line for each patch that something was cut out of.
   Of the strip, the nodes that lie on a patch (within .35 of the sheets' distance, 2 to 6 voxels) are taken out: the patch lies there now. What they said of the turn stays as a tie, one a node, and may be overruled.
   OUT.nodes: strip and patches, for uw pair, uw quick, uw loop, uw slab as before (its first line's fourth number holds, over the rows, where the patches' unknowns begin); OUT.given: a line a part, for uw cut's report; OUT.on: what the strip said on each: int32 part, piece, number asked for, nodes. */
#include "uwgiven.h"
typedef struct { int a, b, v, n; uint8_t hi, room; float d, q; float p[3]; } says;   /* parts a < b: number of b less that of a is v or more (hi 0), v or less (1); n: places that say so (q squares), d apart, one of them p */
static int GS; static _Atomic int *OWNG; static int GBASE; static float SLACK = 5, ROOM = 3; static says *SY; static int64_t SYN, SYC; static pthread_mutex_t SYM = PTHREAD_MUTEX_INITIALIZER; static _Atomic uint64_t *ONP; static _Atomic int64_t FARD[FAR + 1];
static int saysby(const void *x, const void *y) { const says *a = x, *b = y; if (a->a != b->a) return a->a < b->a ? -1 : 1; if (a->b != b->b) return a->b < b->b ? -1 : 1; if (a->hi != b->hi) return a->hi < b->hi ? -1 : 1; if (a->v != b->v) return a->v < b->v ? -1 : 1; if (a->room != b->room) return a->room - b->room; for (int k = 0; k < 3; k++) if (a->p[k] != b->p[k]) return a->p[k] < b->p[k] ? -1 : 1; return (a->d > b->d) - (a->d < b->d); }
static void say(const says *s, int64_t n) { if (!n) return; pthread_mutex_lock(&SYM); if (SYN + n > SYC) { SYC = 2 * (SYN + n); if (!(SY = realloc(SY, sizeof *SY * (size_t)SYC))) die("no memory", ""); } memcpy(SY + SYN, s, sizeof *s * (size_t)n), SYN += n; pthread_mutex_unlock(&SYM); }
static void squash(void) { qsort(SY, (size_t)SYN, sizeof *SY, saysby); int64_t u = 0; for (int64_t i = 0; i < SYN; i++) { says *t = u ? SY + u - 1 : nullptr; if (t && t->a == SY[i].a && t->b == SY[i].b && t->hi == SY[i].hi && t->v == SY[i].v && t->room == SY[i].room) t->n += SY[i].n, t->q += SY[i].q; else SY[u++] = SY[i]; } SYN = u; }
typedef struct { says s[1024]; uint16_t at[2048]; int n; } sack;   /* one block's: the same thing said at many places is one line */
static void put_(sack *K, says x)
{
    uint32_t h = (uint32_t)x.a * 0x9E3779B1u ^ (uint32_t)x.b * 0x85EBCA77u ^ (uint32_t)x.v * 0xC2B2AE3Du ^ (uint32_t)(2 * x.hi + x.room) * 0x27D4EB2Fu; h ^= h >> 15;
    for (uint32_t i = h & 2047;; i = (i + 1) & 2047) { if (K->at[i]) { says *t = K->s + K->at[i] - 1; if (t->a == x.a && t->b == x.b && t->v == x.v && t->hi == x.hi && t->room == x.room) { t->n++, t->q += x.q; return; } continue; } if (K->n == 1024) { say(K->s, K->n), memset(K->at, 0, sizeof K->at), K->n = 0; i = (h - 1) & 2047; continue; } K->s[K->n] = x, K->at[i] = (uint16_t)++K->n; return; }
}
static void cols_(void) { free(PCOL), PMAXC = PK ? PN[PK - 1].c : -1, PCOL = xm(8 * (size_t)(PMAXC + 3)); for (int64_t i = 0; i < PK; i++) PCOL[PN[i].c + 1]++; for (int c = 0; c <= PMAXC; c++) PCOL[c + 1] += PCOL[c]; PCOL[PMAXC + 2] = PCOL[PMAXC + 1]; }
static void gown_(int64_t b, void *v)
{
    (void)v; for (int64_t i = b * 4096; i < (b + 1) * 4096 && i < PK; i++) { _Atomic int *g = i < GS ? (_Atomic int *)OWN_ : OWNG; if (!g) continue; const quad Q = square(i); if (!Q.ok) continue; for (int s = 0; s < SUB * SUB; s++) { float p[3]; spot(&Q, s, p); const int64_t c = cellof(p); if (c < 0) continue; const int me = (int)(i * SUB * SUB + s + 1); int w = atomic_load_explicit(g + c, memory_order_relaxed); while (me > w && !atomic_compare_exchange_weak_explicit(g + c, &w, me, memory_order_relaxed, memory_order_relaxed)); } }
}
static inline int partof(int64_t i) { return PN[i].comp - GBASE; }   /* (while patches are looked at, a node's piece is its part) */
/* what one patch says of another place of a patch at x, d voxels outwards of p: parts and windings (their unknown numbers left out) */
static says two(int a, double wa, int b, double wb, float d, const float p[3], bool hi)
{
    if (d < 0) { const int t = a; a = b, b = t; const double w = wa; wa = wb, wb = w; d = -d; }   /* b lies further out */
    const bool room = hi; const int s = (int)lrint(wb - wa); int v = hi ? (int)floorf(d / ROOM) - s : (d > SLACK) - s; if (a > b) { const int t = a; a = b, b = t; v = -v, hi = !hi; } return (says){a, b, v, 1, hi, room, d, 1, {p[0], p[1], p[2]}};
}
/* bounds: what two parts say of one another once all places are counted */
typedef struct { int a, b, lo, hi, e, n, kl, kh; const says *l, *h, *t; uint8_t not; bool trim; } bound;   /* not: 1 they cross, 2 their numbers are known and do not fit (t: where, by e), 3 no two numbers fit; n: places that are against it; trim: most places say kl .. kh, the others are cut out */
static bound *BD; static int64_t NBD; static int bdby(const void *x, const void *y) { const bound *a = x, *b = y; return a->a != b->a ? (a->a < b->a ? -1 : 1) : (a->b > b->b) - (a->b < b->b); }
static bool CUTS; static double *COST; static _Atomic uint8_t *CUTN; static int64_t *GI;   /* the second look: what stands against k is marked, two nodes round, in the part that weighs less; GI: a node of the window among all */
static void judge(sack *K, says x, float q, const snode *a, const snode *k)
{
    x.q = q; if (!CUTS) { put_(K, x); return; } const bound y = {.a = x.a, .b = x.b}, *b = bsearch(&y, BD, (size_t)NBD, sizeof y, bdby); if (!b || !b->trim || !(x.v == INT32_MIN || (x.hi ? x.v < b->kl : x.v > b->kh))) return;
    const int less = COST[x.a] < COST[x.b] || (COST[x.a] == COST[x.b] && x.a > x.b) ? x.a : x.b; for (int s = 0; s < 2; s++) { const snode *o = s ? k : a; if (partof(o - PN) != less) continue; for (int c = -2; c <= 2; c++) for (int r = -2; r <= 2; r++) { const snode *m = o->c + c < 0 ? nullptr : pat(o->c + c, o->r + r); if (m && partof(m - PN) == less) { const int64_t g = GI[m - PN]; atomic_fetch_or_explicit(CUTN + (g >> 3), (uint8_t)(1 << (g & 7)), memory_order_relaxed); } } }
}
static void meet_(int64_t b, void *v)   /* patches among themselves */
{
    (void)v; sack *K = xm(sizeof *K);
    #define FARG(k) (partof(k - PN) != partof(i) || abs((k)->c - PN[i].c) + abs((k)->r - PN[i].r) > 2)
    for (int64_t i = b * 256; i < (b + 1) * 256 && i < PK; i++) {
        if (PN[i].p[0] < CORE[0] || PN[i].p[0] >= CORE[1]) continue; const quad Q = square(i); if (!Q.ok) continue; const int me = partof(i); float p[3]; bool same = false;
        for (int s = 0; s < SUB * SUB; s++) {   /* places shared with another patch */
            const snode *a = spot(&Q, s, p); const int64_t c = cellof(p); if (c < 0) continue; const int g = OWNG[c]; const int64_t j = (g - 1) / (SUB * SUB); if (!g || j == i) continue; const quad R = square(j); float x[3]; const snode *k = spot(&R, (g - 1) % (SUB * SUB), x); if (!FARG(k)) continue; const float al = R.n[0] * Q.n[0] + R.n[1] * Q.n[1] + R.n[2] * Q.n[2], d = (x[0] - p[0]) * Q.n[0] + (x[1] - p[1]) * Q.n[1] + (x[2] - p[2]) * Q.n[2];
            if (fabsf(al) < .5f) { const int t = partof(k - PN); judge(K, (says){me < t ? me : t, me < t ? t : me, INT32_MIN, 1, 0, 0, d, 0, {p[0], p[1], p[2]}}, 1.f / (SUB * SUB), a, k); continue; } if (al < 0) continue; const double wa = windat(a, p), wb = windat(k, x); judge(K, two(me, wa, partof(k - PN), wb, d, p, true), 1.f / (SUB * SUB), a, k), judge(K, two(me, wa, partof(k - PN), wb, d, p, false), 1.f / (SUB * SUB), a, k); same |= s == SUB * SUB / 2 && partof(k - PN) != me;
        }
        if (same) atomic_fetch_add_explicit(FARD, 1, memory_order_relaxed); const snode *o = spot(&Q, SUB * SUB / 2, p); const double w0 = windat(o, p); for (float t = 1; t < FAR; t += 1) {   /* the next patch outwards */
            const float q[3] = {p[0] + t * Q.n[0], p[1] + t * Q.n[1], p[2] + t * Q.n[2]}; const int64_t c = cellof(q); if (c < 0) break; const int g = OWNG[c]; if (!g) continue; const quad R = square((g - 1) / (SUB * SUB)); float x[3]; const snode *k = spot(&R, (g - 1) % (SUB * SUB), x); if (!FARG(k) || R.n[0] * Q.n[0] + R.n[1] * Q.n[1] + R.n[2] * Q.n[2] < .5f) continue;
            const float d = (x[0] - p[0]) * Q.n[0] + (x[1] - p[1]) * Q.n[1] + (x[2] - p[2]) * Q.n[2]; if (d < 1) continue; const double wb = windat(k, x); judge(K, two(me, w0, partof(k - PN), wb, d, p, true), 1, o, k), judge(K, two(me, w0, partof(k - PN), wb, d, p, false), 1, o, k); if (!same && partof(k - PN) != me) atomic_fetch_add_explicit(FARD + (int)fminf(d, FAR), 1, memory_order_relaxed); break;
        }
    }
    say(K->s, K->n), free(K);
}
static void lies_(int64_t b, void *v)   /* the strip on the patches */
{
    (void)v; for (int64_t i = b * 256; i < (b + 1) * 256 && i < PK; i++) {
        if (i < GS) continue; const quad Q = square(i); if (!Q.ok) continue; const int me = partof(i); float p[3]; float hit[2 * FAR]; int nh = 0;   /* how far apart the strip's sheets lie here */
        spot(&Q, SUB * SUB / 2, p); for (float t = -FAR + 1; t < FAR; t += 1) { const float q[3] = {p[0] + t * Q.n[0], p[1] + t * Q.n[1], p[2] + t * Q.n[2]}; const int64_t c = cellof(q); const int g = c < 0 ? 0 : OWN_[c]; if (!g) continue; const quad R = square((g - 1) / (SUB * SUB)); float x[3]; spot(&R, (g - 1) % (SUB * SUB), x); if (R.n[0] * Q.n[0] + R.n[1] * Q.n[1] + R.n[2] * Q.n[2] < .5f) continue; const float d = (x[0] - p[0]) * Q.n[0] + (x[1] - p[1]) * Q.n[1] + (x[2] - p[2]) * Q.n[2]; if (!nh || d > hit[nh - 1] + 3) hit[nh++] = d; }
        int near = 0; for (int k = 1; k < nh; k++) if (fabsf(hit[k]) < fabsf(hit[near])) near = k; float gap = 1e9f; if (nh && near) gap = hit[near] - hit[near - 1]; if (nh && near + 1 < nh && hit[near + 1] - hit[near] < gap) gap = hit[near + 1] - hit[near]; const float on = gap > 1e8f ? 4 : fminf(6, fmaxf(2, .35f * gap));
        for (int s = 0; s < SUB * SUB && nh; s++) { const snode *a = spot(&Q, s, p); const double wa = windat(a, p); int last = 0; for (float t = -7; t <= 7; t += 1) {
            const float q[3] = {p[0] + t * Q.n[0], p[1] + t * Q.n[1], p[2] + t * Q.n[2]}; const int64_t c = cellof(q); const int g = c < 0 ? 0 : OWN_[c]; if (!g || g == last) continue; last = g; const quad R = square((g - 1) / (SUB * SUB)); float x[3]; const snode *k = spot(&R, (g - 1) % (SUB * SUB), x); const float al = R.n[0] * Q.n[0] + R.n[1] * Q.n[1] + R.n[2] * Q.n[2], d = (x[0] - p[0]) * Q.n[0] + (x[1] - p[1]) * Q.n[1] + (x[2] - p[2]) * Q.n[2]; if (fabsf(d) > (al < .5f ? 2 : on)) continue;
            const int ask = al < .5f ? -(1 << 17) : (int)lrint(windat(k, x) - wa); uint64_t m = (uint64_t)(fabsf(d) * 1000) << 48 | (uint64_t)me << 18 | (uint64_t)(ask + (1 << 17)), was = atomic_load_explicit(ONP + (k - PN), memory_order_relaxed); while (m < was && !atomic_compare_exchange_weak_explicit(ONP + (k - PN), &was, m, memory_order_relaxed, memory_order_relaxed)); } }
    }
}
typedef struct { int part, comp, k, n; } onsay; static int byon(const void *x, const void *y) { const onsay *a = x, *b = y; return a->part != b->part ? (a->part < b->part ? -1 : 1) : a->comp != b->comp ? (a->comp < b->comp ? -1 : 1) : (a->k > b->k) - (a->k < b->k); }
static const char *pname(const gpart *g, char *s) { if (g->parts > 1) snprintf(s, 260, "%s (part %d)", g->name, g->part + 1); else snprintf(s, 260, "%s", g->name); return s; }
/* the window of planes from z on: the patches' nodes in it (and the strip's), and the box they need */
static gnode *GNO; static gpart *GQ; static int GNP; typedef struct { int64_t a, b; float lo[3], hi[3]; } span; static span *SPN; static int nspan; static bool *GONE;   /* a span: one patch's nodes; GONE: parts set aside */
#define STANDS(i) (!(GONE && GONE[GNO[i].part]) && !(CUTN && CUTN[(i) >> 3] >> ((i) & 7) & 1))
static void gspan_(int64_t k, void *v) { (void)v; span *s = SPN + k; for (int a = 0; a < 3; a++) s->lo[a] = 1e30f, s->hi[a] = -1e30f; for (int64_t i = s->a; i < s->b; i++) for (int a = 0; a < 3; a++) s->lo[a] = fminf(s->lo[a], GNO[i].p[a]), s->hi[a] = fmaxf(s->hi[a], GNO[i].p[a]); }
static void spans(void) { free(SPN), SPN = xm(sizeof *SPN * (size_t)(GNP + 1)), nspan = 0; for (int i = 0; i < GNP; i++) if (!i || GQ[i].a != GQ[i - 1].a) SPN[nspan++] = (span){.a = GQ[i].a, .b = GQ[i].b}; uw_par_for(nspan, gspan_, nullptr); }
static bool window(int64_t z, bool strip)
{
    const float a = (float)z, e = (float)(z + 2 * D[0]); O[0] = z; float lo[2] = {1e30f, 1e30f}, hi[2] = {-1e30f, -1e30f}; int64_t m = 0; for (int s = 0; s < nspan; s++) { const span *S = SPN + s; if (S->hi[0] < a || S->lo[0] >= e) continue; m += S->b - S->a; for (int k = 0; k < 2; k++) lo[k] = fminf(lo[k], S->lo[1 + k]), hi[k] = fmaxf(hi[k], S->hi[1 + k]); } if (!m) return false;
    for (int k = 0; k < 2; k++) O[1 + k] = (int64_t)floorf(lo[k] / 2) * 2 - 64, D[1 + k] = ((int64_t)ceilf(hi[k]) + 66 - O[1 + k]) / 2;
    if (strip) { pick(); int64_t k = 0; for (int64_t i = 0; i < PK; i++) if (PN[i].p[1] >= (float)O[1] && PN[i].p[1] < (float)(O[1] + 2 * D[1]) && PN[i].p[2] >= (float)O[2] && PN[i].p[2] < (float)(O[2] + 2 * D[2])) PN[k++] = PN[i]; PK = k; } else free(PN), PN = nullptr, PK = 0;
    if (PK + m >= INT32_MAX) die("too many nodes in one window", ""); if (!(PN = realloc(PN, sizeof *PN * (size_t)(PK + m + 1)))) die("no memory", ""); GS = (int)PK; free(GI), GI = strip ? nullptr : xm(8 * (size_t)(m + 1));
    for (int s = 0; s < nspan; s++) { const span *S = SPN + s; if (S->hi[0] < a || S->lo[0] >= e) continue; for (int64_t i = S->a; i < S->b; i++) { const gnode *g = GNO + i; if (g->p[0] >= a && g->p[0] < e && STANDS(i)) { if (GI) GI[PK] = i; PN[PK++] = (snode){{g->p[0], g->p[1], g->p[2]}, g->th, GBASE + g->part, g->m, g->c, g->r}; } } } if (PK >= INT32_MAX / (SUB * SUB)) die("too many nodes in one window", ""); cols_(); return true;
}
static void against(const bound *b, bool first, char *o, size_t n)   /* first: told of part a, else of b */
{
    char s1[260], s2[260]; const gpart *x = GQ + (first ? b->a : b->b), *y = GQ + (first ? b->b : b->a); pname(x, s1), pname(y, s2); const says *t = b->t; const bool self = b->a == b->b; char w[200];
    if (b->not == 1) { snprintf(o, n, "%s %s%s at z y x %.1f %.1f %.1f (%d places)", s1, self ? "crosses itself" : "crosses ", self ? "" : s2, t->p[0], t->p[1], t->p[2], t->n); return; }
    if (b->not == 3) { snprintf(o, n, "%s and %s cross or lie on different sheets of each other: no two numbers fit both z y x %.1f %.1f %.1f (%.1f voxels apart, %d places) and %.1f %.1f %.1f (%.1f voxels apart, %d places)", s1, s2, b->l->p[0], b->l->p[1], b->l->p[2], b->l->d, b->l->n, b->h->p[0], b->h->p[1], b->h->p[2], b->h->d, b->h->n); return; }
    if (t->room ? t->d < ROOM : t->d < ROOM && t->d <= SLACK) snprintf(w, sizeof w, "two numbers at one place, %d apart", b->e); else if (t->room) snprintf(w, sizeof w, "no room for the turns between them: %.1f voxels, and %d turns more than %.1f voxels each allow", t->d, b->e, ROOM);
    else if (t->d > SLACK && b->e == 1) snprintf(w, sizeof w, "one number for two sheets %.1f voxels apart", t->d); else snprintf(w, sizeof w, "%.1f voxels apart, and the inner sheet has the higher number, by %d", t->d, t->d > SLACK ? b->e - 1 : b->e);
    snprintf(o, n, "%s%s%s: %s, at z y x %.1f %.1f %.1f (%d places)", s1, self ? " with itself" : " and ", self ? "" : s2, w, t->p[0], t->p[1], t->p[2], t->n);
}
static int *BODY, *BOFF;
static int bodies(bool *abs_)   /* the unknowns of the solve: all parts with an absolute number are one, each group one, each other part one; BOFF: a part's number less its body's */
{
    int nb = 0; *abs_ = false; free(BODY), free(BOFF), BODY = xm(4 * (size_t)(GNP + 1)), BOFF = xm(4 * (size_t)(GNP + 1)); for (int i = 0; i < GNP; i++) *abs_ |= GQ[i].how == 1; nb = *abs_; int *g = xm(4 * (size_t)(GNP + 1)), ng = 0;   /* g: the first part of each group */
    for (int i = 0; i < GNP; i++) { if (GQ[i].how == 1) { BODY[i] = 0, BOFF[i] = GQ[i].num; continue; } BODY[i] = -1; if (GQ[i].how == 2) { BOFF[i] = GQ[i].num; for (int j = 0; j < ng; j++) if (!strcmp(GQ[g[j]].group, GQ[i].group)) { BODY[i] = BODY[g[j]]; break; } if (BODY[i] < 0) g[ng++] = i; } if (BODY[i] < 0) BODY[i] = nb++; } free(g); return nb;
}
static int bycost(const void *x, const void *y) { const int a = *(const int *)x, b = *(const int *)y; return COST[a] != COST[b] ? (COST[a] < COST[b] ? 1 : -1) : (a > b) - (a < b); }   /* dearest first */
/* bound e (an end each: 2 i, number of b no less than ..; 2 i + 1, number of a no less than ..) as: body y less body x is k or more */
typedef struct { int x, y, k; } rule; static rule ruleof(const bound *B, int64_t e) { const bound *b = B + e / 2; const int A = BODY[b->a], C = BODY[b->b], d = BOFF[b->a] - BOFF[b->b]; return e & 1 ? (rule){C, A, -b->hi - d} : (rule){A, C, b->lo + d}; }
/* --soft: each part without a number becomes tiles of TILEG x TILEG nodes, each with a number of its own, tied to the next ones by --seam a node of their border: the solve may let a patch jump a turn where all round it says so. Ties: parts for now */
enum { TILEG = 64 };
static vedge *tiles(int64_t n, float seam, int64_t *nt)
{
    int m = 0, cap = GNP + 1024; gpart *T = xm(sizeof *T * (size_t)cap); int64_t ne = 0, ce = 1 << 16; vedge *E = xm(sizeof *E * (size_t)ce);
    for (int i = 0; i < GNP;) {   /* patch by patch */
        int j = i; while (j < GNP && GQ[j].a == GQ[i].a) j++; const int64_t a = GQ[i].a, e = GQ[i].b; int c0 = INT32_MAX, c1 = 0, r0 = INT32_MAX, r1 = 0; for (int64_t x = a; x < e; x++) { const gnode *g = GNO + x; if (g->c < c0) c0 = g->c; if (g->c > c1) c1 = g->c; if (g->r < r0) r0 = g->r; if (g->r > r1) r1 = g->r; }
        const int nr = (r1 - r0) / TILEG + 1, nc = (c1 - c0) / TILEG + 1, H = r1 - r0 + 1, first = m; int *id = xm(4 * (size_t)((int64_t)nr * nc * (j - i))), *old = xm(4 * (size_t)((int64_t)nr * nc * (j - i) + 1)), *up = xm(4 * (size_t)H), *now = xm(4 * (size_t)H), lc = -9;   /* up, now: the column before and this one, a node's place + 1 */
        for (int64_t x = a; x < e; x++) {
            gnode *g = GNO + x; const int q = g->part - i, k = GQ[g->part].how ? 0 : (g->c - c0) / TILEG * nr + (g->r - r0) / TILEG, s = q * nr * nc + k; if (!id[s]) { if (m == cap && !(T = realloc(T, sizeof *T * (size_t)(cap *= 2)))) die("no memory", ""); id[s] = ++m; T[m - 1] = GQ[g->part]; T[m - 1].at = x; old[m - 1 - first] = GQ[g->part].how ? 0 : g->m; } g->part = id[s] - 1;
            if (g->c != lc) { if (g->c == lc + 1) { int *t = up; up = now, now = t; } else memset(up, 0, 4 * (size_t)H); memset(now, 0, 4 * (size_t)H), lc = g->c; } const int r = g->r - r0; now[r] = (int)(x - a) + 1;
            for (int s2 = 0; s2 < 2; s2++) { const int o = s2 ? up[r] : r ? now[r - 1] : 0; if (!o) continue; const int p = GNO[a + o - 1].part; if (p == g->part) continue; const float *u = GNO[a + o - 1].p; float d = 0; for (int c = 0; c < 3; c++) d += (u[c] - g->p[c]) * (u[c] - g->p[c]); if (d >= 256 || strcmp(T[p].name, T[g->part].name) || T[p].part != T[g->part].part) continue; if (ne == ce && !(E = realloc(E, sizeof *E * (size_t)(ce *= 2)))) die("no memory", ""); E[ne++] = (vedge){p, g->part, old[g->part - first] - old[p - first], seam}; }
        }
        for (int64_t x = a; x < e; x++) GNO[x].m -= old[GNO[x].part - first]; for (int q = first; q < m; q++) T[q].part = q - first, T[q].parts = m - first, T[q].a = a, T[q].b = e; for (int q = first; q < m; q++) if (T[q].how) for (int p = i; p < j; p++) if (GQ[p].how) T[q].at = GQ[p].at; free(id), free(old), free(up), free(now); i = j;
    }
    qsort(E, (size_t)ne, sizeof *E, cmpe); int64_t u = 0; for (int64_t i = 0; i < ne; i++) if (u && E[u - 1].a == E[i].a && E[u - 1].b == E[i].b && E[u - 1].k == E[i].k) E[u - 1].w += E[i].w; else E[u++] = E[i]; free(GQ), GQ = T, GNP = m, *nt = u; (void)n; return E;
}
/* --numbers: DIR is what uw given wrote before (its tiles), FILE the numbers found for it. Each patch is put together again with them, and where they jump inside it, it is cut in two: two nodes on each side of the seam go, what is left hangs together with one number each */
static int64_t numbered(const char *pre, const char *file, int col0, gaway **away, int *naway)
{
    char p[900], l[2000]; size_t s; int *N = whole(file, "", 0, &s); const int64_t nn = (int64_t)(s / 4); snprintf(p, sizeof p, "%s.nodes", pre); FILE *f = fopen(p, "rb"); int64_t h[4]; if (!f || fread(h, 8, 4, f) != 4 || !(h[3] >> 32)) die("not what uw given wrote:", p); if (h[1] != nn) die("not these nodes' numbers:", file); snprintf(p, sizeof p, "%s.given", pre);
    FILE *t = fopen(p, "r"); if (!t || !fgets(l, sizeof l, t)) die("cannot read", p); int cap = 1024, np = 0; gpart *Q = xm(sizeof *Q * (size_t)cap); int *unk = xm(4 * (size_t)cap), *off = xm(4 * (size_t)cap); int64_t lo = INT64_MAX;
    while (fgets(l, sizeof l, t)) { if (np == cap) { cap *= 2; if (!(Q = realloc(Q, sizeof *Q * (size_t)cap)) || !(unk = realloc(unk, 4 * (size_t)cap)) || !(off = realloc(off, 4 * (size_t)cap))) die("no memory", ""); } gpart *q = Q + np; memset(q, 0, sizeof *q); int id; long long a, b, st; float at[3]; char how[8]; if (sscanf(l, "%d %199s %d %d %7s %63s %d %d %d %f %f %f %lld %lld %f %f %lld", &id, q->name, &q->part, &q->parts, how, q->group, &q->num, unk + np, off + np, at, at + 1, at + 2, &a, &b, &q->dev, &q->out, &st) != 17 || id != np || unk[np] < 0 || unk[np] >= nn) die("not uw given's:", p); q->a = a, q->b = b; if (a < lo) lo = a; np++; } fclose(t);
    const int64_t n = h[0] - lo; snode *K = xm(sizeof *K * (size_t)(n + 1)); fseeko(f, 32 + lo * (int64_t)sizeof *K, SEEK_SET); if (fread(K, sizeof *K, (size_t)n, f) != (size_t)n) die("short:", p); fclose(f); GNO = xm(sizeof *GNO * (size_t)(n + 1)); int64_t w = 0; int m = 0, mc = 1024, na = 0, ca = 1024; GQ = xm(sizeof *GQ * (size_t)mc); gaway *V = xm(sizeof *V * (size_t)ca); int shift = 0; if (n) shift = col0 - K[0].c;
    int64_t jumps = 0, seams = 0, bits = 0; int whole_ = 0; for (int i = 0; i < np; whole_++) {
        int j = i; while (j < np && Q[j].a == Q[i].a) j++; const int64_t a = Q[i].a - lo, e = Q[i].b - lo, M = e - a; int r0 = INT32_MAX, r1 = 0, c0 = K[a].c, c1 = K[e - 1].c; for (int64_t x = a; x < e; x++) { if (K[x].r < r0) r0 = K[x].r; if (K[x].r > r1) r1 = K[x].r; } const int64_t H = r1 - r0 + 1, W = c1 - c0 + 1; if (H * W > INT32_MAX) die("too large a patch:", Q[i].name);
        int *G = xm(4 * (size_t)(H * W)), *P = xm(4 * (size_t)M), *num = xm(4 * (size_t)M); bool *out = xm((size_t)M); for (int64_t x = 0; x < M; x++) { const snode *k = K + a + x; G[(k->c - c0) * H + k->r - r0] = (int)x + 1, num[x] = N[k->comp] + k->m, P[x] = (int)x; }   /* num: the winding's whole number at the node */
        #define NEAR_(x, y) (abs(K[a + (x)].c - K[a + (y)].c) + abs(K[a + (x)].r - K[a + (y)].r) == 1 && (K[a + (x)].p[0] - K[a + (y)].p[0]) * (K[a + (x)].p[0] - K[a + (y)].p[0]) + (K[a + (x)].p[1] - K[a + (y)].p[1]) * (K[a + (x)].p[1] - K[a + (y)].p[1]) + (K[a + (x)].p[2] - K[a + (y)].p[2]) * (K[a + (x)].p[2] - K[a + (y)].p[2]) < 256)
        #define GOES(x, y) (num[y] - num[x] == SN * (int)lrintf((K[a + (x)].th - K[a + (y)].th) / (float)(2 * M_PI)))   /* does the number run on from x to y? */
        int64_t seam = 0, where = -1; int step = 0; for (int64_t x = 0; x < M; x++) for (int s2 = 0; s2 < 2; s2++) { const snode *k = K + a + x; const int64_t c = k->c - c0 - s2, r = k->r - r0 - !s2; if (c < 0 || r < 0) continue; const int y = G[c * H + r] - 1; if (y < 0 || !NEAR_(x, y) || GOES(y, x)) continue; seam++; if (where < 0) where = x, step = num[x] - num[y] - SN * (int)lrintf((K[a + y].th - k->th) / (float)(2 * M_PI));
            for (int64_t cc = c - 1; cc <= k->c - c0 + 1; cc++) for (int64_t rr = r - 1; rr <= k->r - r0 + 1; rr++) if (cc >= 0 && cc < W && rr >= 0 && rr < H && G[cc * H + rr]) out[G[cc * H + rr] - 1] = true; }
        for (int64_t x = 0; x < M; x++) if (!out[x]) for (int s2 = 0; s2 < 2; s2++) { const snode *k = K + a + x; const int64_t c = k->c - c0 - s2, r = k->r - r0 - !s2; if (c < 0 || r < 0) continue; const int y = G[c * H + r] - 1; if (y < 0 || out[y] || !NEAR_(x, y)) continue; int u = (int)x, v = y; while (P[u] != u) u = P[u] = P[P[u]]; while (P[v] != v) v = P[v] = P[P[v]]; if (u != v) { if (u < v) P[v] = u; else P[u] = v; } }
        int *id = xm(4 * (size_t)M), *cnt = xm(4 * (size_t)M); for (int64_t x = 0; x < M; x++) { int u = (int)x; while (P[u] != u) u = P[u] = P[P[u]]; if (!out[x]) cnt[u]++; } const int first = m; const int64_t w0 = w;
        for (int64_t x = 0; x < M; x++) { if (out[x]) continue; const int u = P[x] == x ? (int)x : P[x]; int v = u; while (P[v] != v) v = P[v]; if (cnt[v] < 40 && seam) { bits++; continue; } if (!id[v]) { if (m == mc && !(GQ = realloc(GQ, sizeof *GQ * (size_t)(mc *= 2)))) die("no memory", ""); id[v] = ++m; gpart *q = GQ + m - 1; *q = Q[i]; q->how = 1, q->num = num[x], q->at = w, q->patch = i; }
            const snode *k = K + a + x; const int q = id[v] - 1; GNO[w++] = (gnode){{k->p[0], k->p[1], k->p[2]}, k->th, q, num[x] - GQ[q].num, k->c + shift, k->r}; }
        for (int q = first; q < m; q++) GQ[q].part = q - first, GQ[q].parts = m - first, GQ[q].a = w0, GQ[q].b = w, *GQ[q].group = 0;
        if (seam) { jumps++, seams += seam; if (na == ca && !(V = realloc(V, sizeof *V * (size_t)(ca *= 2)))) die("no memory", ""); gaway *g = V + na++; memset(g, 0, sizeof *g), memcpy(g->name, Q[i].name, sizeof g->name); g->part = -2, g->parts = m - first, g->nodes = M; memcpy(g->at, K[a + where].p, 12); snprintf(g->why, sizeof g->why, "stands in %d pieces: the solve lets it jump %+d turn there (%lld places of seam, cut out)", m - first, step, (long long)seam); }
        free(G), free(P), free(num), free(out), free(id), free(cnt); i = j;
    }
    printf("uw given: %d patches with the numbers found; %lld of them jump somewhere (%lld places of seam in all); %d parts, %lld nodes\n", whole_, (long long)jumps, (long long)seams, m, (long long)w); if (bits) printf("uw given: %lld points of them left out: pieces of under 40 between seams\n", (long long)bits);
    free(K), free(Q), free(unk), free(off), free(N); GNP = m; *away = V, *naway = na; return w;
}
int cmd_given(int argc, char **argv);
int cmd_given(int argc, char **argv)
{
    const char *um = nullptr, *mf = nullptr; double scale = 1; int PL = 4; float FIRM = -1, SOFT = -1, SEAM = TIEW; const char *nf = nullptr; gask A = {.zlo = -1e30f, .zhi = 1e30f, .thin = .5f}; for (int i = 6; i + 1 < argc; i += 2) { const char *k = argv[i], *w = argv[i + 1]; if (!strcmp(k, "--umb")) umb(w), um = w; else if (!strcmp(k, "--sense")) SN = atoi(w); else if (!strcmp(k, "--scale")) scale = atof(w); else if (!strcmp(k, "--map")) mf = w; else if (!strcmp(k, "--slack")) SLACK = strtof(w, nullptr); else if (!strcmp(k, "--room")) ROOM = strtof(w, nullptr);
        else if (!strcmp(k, "--places")) PL = atoi(w); else if (!strcmp(k, "--firm")) FIRM = strtof(w, nullptr); else if (!strcmp(k, "--soft")) SOFT = strtof(w, nullptr); else if (!strcmp(k, "--seam")) SEAM = strtof(w, nullptr); else if (!strcmp(k, "--numbers")) nf = w, A.aside = true; else if (!strcmp(k, "--thin")) A.thin = strtof(w, nullptr); else if (!strcmp(k, "--aside")) A.aside = atoi(w) != 0; else if (!strcmp(k, "--listed")) A.listed = atoi(w) != 0; else if (!strcmp(k, "--z")) { if (sscanf(w, "%f,%f", &A.zlo, &A.zhi) != 2 || !(A.zhi > A.zlo)) die("--z A,B, not", w); } else die("what is", k); }
    if (argc < 6 || argc % 2 || !um || !(scale > 0) || !(ROOM > 0) || PL < 1 || SN * SN != 1) return fprintf(stderr, "usage: uw given NODES|- DIR TABLE|- OUT --umb FILE [--sense -1] [--scale 1 | --map FILE] [--slack 5] [--room 3] [--places 4] [--firm 0] [--soft 0 [--seam 50]] [--thin .5] [--aside 1] [--listed 1] [--z A,B] (uwvol.c)\n"), 2;
    if (FIRM < 0) FIRM = A.aside ? 20 : 0; if (SOFT < 0) SOFT = A.aside; for (int a = 0; a < 3; a++) A.map[5 * a] = scale, A.map[4 * a + 3] = .5 * scale - .5; if (mf) { FILE *f = fopen(mf, "r"); if (!f) die("cannot read", mf); for (int i = 0; i < 12; i++) if (fscanf(f, "%lf", A.map + i) != 1) die("12 numbers are needed in", mf); fclose(f); }
    int64_t h[4] = {0}; vedge *T = nullptr; const bool strip = strcmp(argv[2], "-"); int maxc = -1;
    if (strip) { snprintf(NF, sizeof NF, "%s.nodes", argv[2]); FILE *f = fopen(NF, "rb"); if (!f || fread(h, 8, 4, f) != 4) die("cannot read", NF); if (h[3] >> 32) die("holds given patches already:", NF); T = xm(sizeof *T * (size_t)(h[2] + 1)); fseeko(f, 32 + h[0] * (int64_t)sizeof(snode), SEEK_SET); if (fread(T, sizeof *T, (size_t)h[2], f) != (size_t)h[2]) die("short:", NF); snode l; fseeko(f, 32 + (h[0] - 1) * (int64_t)sizeof(snode), SEEK_SET); if (fread(&l, sizeof l, 1, f) != 1) die("short:", NF); maxc = l.c; fclose(f); }
    PALL = h[0]; const int nc = (int)h[1]; GBASE = nc; PSG = 1; if (strip) { FILE *f = fopen(NF, "rb"); snode k; fseeko(f, 32 + h[0] / 2 * (int64_t)sizeof k, SEEK_SET); if (!f || fread(&k, sizeof k, 1, f) != 1) die("short:", NF); fclose(f); D[0] = 372, O[0] = (int64_t)k.p[0] - 372; pick(), out_(); }   /* which side of the strip's squares is out: the patches are laid the same way round */
    int bad, nw; gaway *V; A.dir = argv[3], A.table = argv[4], A.sense = SN, A.hand = (int)PSG, A.col0 = maxc + 3, A.axis = mid; int64_t n = 0; if (nf) bad = 0, n = numbered(argv[3], nf, maxc + 3, &V, &nw); else n = uw_patches(&A, &GNO, &GQ, &GNP, &bad, &V, &nw); if (GNP >= 1 << 30) die("too many patches", ""); if (!GNP) die("no patch is left", ""); spans();
    float lo[3] = {1e30f, 1e30f, 1e30f}, hi[3] = {-1e30f, -1e30f, -1e30f}; for (int s = 0; s < nspan; s++) for (int a = 0; a < 3; a++) lo[a] = fminf(lo[a], SPN[s].lo[a]), hi[a] = fmaxf(hi[a], SPN[s].hi[a]);
    /* windows of planes, 128 of them shared, as deep as UW_GB (8) GB of cells allow */
    const char *gb = getenv("UW_GB"); const double cells = (gb && atof(gb) > 0 ? atof(gb) : 8) * .25e9, sq = ((double)hi[1] - (double)lo[1] + 132) * ((double)hi[2] - (double)lo[2] + 132) / 4; const int64_t deep = (int64_t)fmax(96, fmin(372, floor(cells / sq / 2) * 2)), step = 2 * deep - 128, z0 = (int64_t)floorf(lo[0] / 2) * 2 - 64;
    #define WINDOWS(st) for (int64_t z = z0; z < (int64_t)hi[0] + 1; z += step) if (D[0] = deep, window(z, st))
    #define CORES() (CORE[0] = z == z0 ? -1e9f : (float)(z + 64), CORE[1] = (float)(z + 64 + step))
    bool abs_; int nb = bodies(&abs_); char s1[260], s3[260], l1[900]; int64_t few = 0, against_ = 0; double cutq = 0;
    int64_t *size = xm(8 * (size_t)(GNP + 1)), *left = xm(8 * (size_t)(GNP + 1)); for (int64_t i = 0; i < n; i++) size[GNO[i].part]++; COST = xm(8 * (size_t)(GNP + 1)), GONE = xm((size_t)GNP + 1), CUTN = xm((size_t)(n / 8 + 1)); for (int i = 0; i < GNP; i++) COST[i] = (double)size[i] * (GQ[i].how ? 1e6 : 1);   /* (a number somebody gave weighs more than any area) */
    char **why = xm(sizeof *why * (size_t)(GNP + 1)); { int q = 0; for (int i = 0; i < nw; i++) if (V[i].part >= 0) { while (q < GNP && (strcmp(GQ[q].name, V[i].name) || GQ[q].part)) q++; if (q < GNP) GONE[q + V[i].part] = true, why[q + V[i].part] = V[i].why; } }
    int nself = 0, npair = 0, nchain = 0, nopen = 0, nworn = 0; for (int i = 0; i < GNP; i++) nopen += GONE[i]; int *order = xm(4 * (size_t)(GNP + 1)); for (int i = 0; i < GNP; i++) order[i] = i; qsort(order, (size_t)GNP, 4, bycost); int64_t *ad = nullptr, *al = nullptr, nB = 0; bound *B = nullptr;
    #define EACHOF(p, ...) for (int64_t q_ = ad[p]; q_ < ad[(p) + 1]; q_++) { const int64_t i_ = al[q_]; const bound *b = B + i_; const int o = b->a == (p) ? b->b : b->a; __VA_ARGS__ }
    enum { ROUNDS = 5 }; for (int round = 0; round < ROUNDS; round++) {
        const bool last = !A.aside || round == ROUNDS - 1; SYN = 0; for (int k = 0; k <= FAR; k++) FARD[k] = 0;
        WINDOWS(false) { OWNG = xm(4 * (size_t)(D[0] * D[1] * D[2])), CORES(); uw_par_for((PK + 4095) / 4096, gown_, nullptr), uw_par_for((PK + 255) / 256, meet_, nullptr); free((void *)OWNG), OWNG = nullptr; if (SYN > 1 << 24) squash(); } squash();
        if (!round) { int64_t all = 0, at = 0; for (int k = 0; k <= FAR; k++) all += FARD[k]; if (all) { printf("uw given: from a patch's square outwards to the next patch, voxels: 0-1 %.3f", (double)FARD[0] / (double)all); for (int k = 1; k < FAR; k += 2) at = FARD[k] + (k + 1 < FAR ? FARD[k + 1] : 0), printf(", %d-%d %.3f", k, k + 2, (double)at / (double)all); printf(" of %lld (--slack %g parts one sheet from the next)\n", (long long)all, SLACK); } }
        /* the bounds that PL places or more stand behind */
        free(B), B = xm(sizeof *B * (size_t)(SYN + 1)), nB = 0, few = 0; int64_t ntrim = 0; double qtrim = 0;
        for (int64_t i = 0; i < SYN;) {
            int64_t j = i; while (j < SYN && SY[j].a == SY[i].a && SY[j].b == SY[i].b) j++; bound b = {.a = SY[i].a, .b = SY[i].b, .lo = INT32_MIN, .hi = INT32_MAX}; int sum = 0; float sq_ = 0;
            for (int64_t k = j - 1; k >= i; k--) if (!SY[k].hi && SY[k].v != INT32_MIN) { sum += SY[k].n, sq_ += SY[k].q; if (sum >= PL && sq_ >= FIRM) { b.lo = SY[k].v, b.l = SY + k; break; } } sum = 0, sq_ = 0; for (int64_t k = i; k < j; k++) if (SY[k].hi) { sum += SY[k].n, sq_ += SY[k].q; if (sum >= PL && sq_ >= FIRM) { b.hi = SY[k].v, b.h = SY + k; break; } }
            for (int64_t k = i; k < j; k++) if (SY[k].v != INT32_MIN && (SY[k].hi ? SY[k].v < b.hi : SY[k].v > b.lo)) few += SY[k].n;
            if (SY[i].v == INT32_MIN && SY[i].n >= PL && SY[i].q >= FIRM) b.not = 1, b.t = SY + i, b.n = SY[i].n;
            else if (BODY[b.a] == BODY[b.b]) { const int d = BOFF[b.b] - BOFF[b.a]; for (int s = 0; s < 2; s++) { const says *t = s ? b.h : b.l; const int e = !t ? 0 : s ? d - b.hi : b.lo - d; if (e > 0 && (!b.not || t->n > b.n)) b.not = 2, b.e = e, b.t = t, b.n = t->n; } if (!b.not) { i = j; continue; } }   /* (e: turns too few or too many between the inner and the outer sheet) */
            else if (b.l && b.h && b.lo > b.hi) b.not = 3, b.t = b.l->n < b.h->n ? b.l : b.h, b.n = b.t->n; else if (!b.l && !b.h) { i = j; continue; }
            if (A.aside && !b.not && !last) { b.kl = b.lo, b.kh = b.hi; double x = 0; for (int64_t g = i; g < j; g++) if (SY[g].v == INT32_MIN || (SY[g].hi ? SY[g].v < b.kl : SY[g].v > b.kh)) x += SY[g].q; if (x > 0) b.trim = true, ntrim++, qtrim += x; }   /* what is no more than noise against what is firm */
            if (b.not && !last) {   /* what most of it says, and how much says otherwise */
                double all = 0, off = 1e300; for (int64_t k = i; k < j; k++) all += SY[k].q; const bool known = BODY[b.a] == BODY[b.b]; const int d = BOFF[b.b] - BOFF[b.a];
                for (int64_t c = i; c < j; c++) { const int k = known ? d : SY[c].v; if (k == INT32_MIN && j - i > 1) continue; double x = 0; for (int64_t g = i; g < j; g++) if (SY[g].v == INT32_MIN || (SY[g].hi ? SY[g].v < k : SY[g].v > k)) x += SY[g].q; if (x < off) off = x, b.kl = b.kh = k; if (known) break; }
                if (off <= .2 * all || off <= .02 * fmin((double)size[b.a], (double)size[b.b])) b.trim = true, b.not = 0, ntrim++, qtrim += off;
            }
            B[nB++] = b; i = j;
        }
        if (!A.aside) for (int64_t i = 0; i < nB; i++) if (B[i].not) bad++, against(B + i, true, l1, sizeof l1), fprintf(stderr, "uw given: CONTRADICTION: %s\n", l1);
        free(ad), free(al), ad = xm(8 * (size_t)(GNP + 2)), al = xm(8 * (size_t)(2 * nB + 1)); for (int64_t i = 0; i < nB; i++) { ad[B[i].a + 2]++; if (B[i].a != B[i].b) ad[B[i].b + 2]++; } for (int i = 0; i < GNP; i++) ad[i + 2] += ad[i + 1]; for (int64_t i = 0; i < nB; i++) { al[ad[B[i].a + 1]++] = i; if (B[i].a != B[i].b) al[ad[B[i].b + 1]++] = i; }   /* a part's bounds */
        if (!A.aside) break;
        const int was = nself + npair; for (int64_t i = 0; i < nB; i++) if (B[i].not && B[i].a == B[i].b && !GONE[B[i].a]) { GONE[B[i].a] = true, nself++; against(B + i, true, l1, sizeof l1), why[B[i].a] = strdup(l1); }
        /* pairs: always the part that takes away the most contradictions for its area, each counted as the smaller one's area; a heap, whose entries are made anew when a neighbour goes */
        typedef struct { double r; int p; } top_; int64_t nh = 0, ch = 2 * nB + GNP + 8; top_ *hp = xm(sizeof *hp * (size_t)ch); double *gain = xm(8 * (size_t)(GNP + 1)); bool *pick_ = xm((size_t)GNP + 1);
        #define PUSH(P) do { if (gain[P] > 0) { top_ x_ = {gain[P] / (COST[P] + 1), P}; if (nh == ch && !(hp = realloc(hp, sizeof *hp * (size_t)(ch *= 2)))) die("no memory", ""); int64_t k_ = nh++; while (k_ && hp[(k_ - 1) / 2].r < x_.r) hp[k_] = hp[(k_ - 1) / 2], k_ = (k_ - 1) / 2; hp[k_] = x_; } } while (0)
        for (int p = 0; p < GNP; p++) if (!GONE[p]) { EACHOF(p, if (b->not && o != p && !GONE[o]) gain[p] += fmin(COST[p], COST[o]);) PUSH(p); }
        while (nh) {
            const top_ t = hp[0], x = hp[--nh]; int64_t k = 0; for (;;) { int64_t c = 2 * k + 1; if (c >= nh) break; if (c + 1 < nh && hp[c + 1].r > hp[c].r) c++; if (hp[c].r <= x.r) break; hp[k] = hp[c], k = c; } if (nh) hp[k] = x;
            const int p = t.p; if (GONE[p] || gain[p] <= 0 || t.r != gain[p] / (COST[p] + 1)) continue; GONE[p] = pick_[p] = true; EACHOF(p, if (b->not && o != p && !GONE[o]) { gain[o] -= fmin(COST[p], COST[o]); if (gain[o] < .5) gain[o] = 0; PUSH(o); })
        }
        for (int k = 0; k < GNP; k++) { const int p = order[k]; if (!pick_[p]) continue; const bound *w = nullptr; EACHOF(p, if (b->not && o != p && !GONE[o] && (!w || b->n > w->n)) w = b;) if (!w) { GONE[p] = false; continue; } npair++, against(w, w->a == p, l1, sizeof l1), why[p] = strdup(l1); }   /* (one whose partners all went stands again) */
        free(hp), free(gain), free(pick_);
        if (ntrim) {   /* the places that stand against the rest are cut out, and what is worn too thin by it goes */
            BD = B, NBD = nB, CUTS = true; WINDOWS(false) { OWNG = xm(4 * (size_t)(D[0] * D[1] * D[2])), CORES(); uw_par_for((PK + 4095) / 4096, gown_, nullptr), uw_par_for((PK + 255) / 256, meet_, nullptr); free((void *)OWNG), OWNG = nullptr; } CUTS = false; if (!round) against_ = ntrim, cutq = qtrim;
            memset(left, 0, 8 * (size_t)GNP); for (int64_t i = 0; i < n; i++) left[GNO[i].part] += !(CUTN[i >> 3] >> (i & 7) & 1); for (int i = 0; i < GNP; i++) if (!GONE[i] && (double)left[i] < .7 * (double)size[i]) { GONE[i] = true, nworn++; snprintf(l1, sizeof l1, "%.2f of it stands against larger ones, a bit against each", 1 - (double)left[i] / (double)size[i]), why[i] = strdup(l1); }
        }
        if (!ntrim && nself + npair == was) break;
    }
    if (few) printf("uw given: %lld places say more than these bounds, but fewer than %d of a kind, or on fewer than %g squares: rims and noise, not counted\n", (long long)few, PL, FIRM);
    /* chains: one part after the other, the dearest first, with numbers that meet every bound among those that stand: a number too low is raised, and what hangs on it; if that comes round to raise the first again, no numbers fit */
    if (!bad && !(SOFT > 0)) {
        int64_t *pb = xm(8 * (size_t)(nb + 2)); int *pl = xm(4 * (size_t)(GNP + 1)), *num = xm(4 * (size_t)(nb + 1)); int64_t *from = xm(8 * (size_t)(nb + 1)); for (int i = 0; i < GNP; i++) pb[BODY[i] + 2]++; for (int i = 0; i < nb; i++) pb[i + 2] += pb[i + 1]; for (int i = 0; i < GNP; i++) pl[pb[BODY[i] + 1]++] = i;   /* a body's parts */
        bool *in = xm((size_t)GNP + 1), *qd = xm((size_t)nb + 1); typedef struct { int b, num; int64_t from; } was; was *tr = nullptr; int64_t nt = 0, ct = 0; int *fifo = xm(4 * (size_t)(nb + 1)); for (int i = 0; i < nb; i++) from[i] = -1;
        #define RAISE(Y, N, E) do { if (nt == ct && !(tr = realloc(tr, sizeof *tr * (size_t)(ct = ct ? 2 * ct : 4096)))) die("no memory", ""); tr[nt++] = (was){Y, num[Y], from[Y]}, num[Y] = (N), from[Y] = (E); if (!qd[Y]) { qd[Y] = true, fifo[(fh + fn++) % nb] = (Y); } } while (0)
        for (int k = 0; k < GNP && !bad; k++) {
            const int p = order[k]; if (GONE[p]) continue; in[p] = true; nt = 0; int64_t loop = -1, last = -1;
            EACHOF(p, if (b->not || !in[o] || o == p) continue; for (int s = 0; s < 2 && loop < 0; s++) { if (s ? !b->h : !b->l) continue; const rule r = ruleof(B, 2 * i_ + s); if (num[r.y] >= num[r.x] + r.k) continue; int64_t fh = 0, fn = 0; RAISE(r.y, num[r.x] + r.k, 2 * i_ + s);
                while (fn && loop < 0) { const int u = fifo[fh]; fh = (fh + 1) % nb, fn--, qd[u] = false; for (int64_t c = pb[u]; c < pb[u + 1] && loop < 0; c++) { const int q = pl[c]; if (!in[q]) continue; for (int64_t e_ = ad[q]; e_ < ad[q + 1] && loop < 0; e_++) { const bound *g = B + al[e_]; const int g2 = g->a == q ? g->b : g->a; if (g->not || !in[g2] || g2 == q) continue; const int s2 = g->a == q ? 0 : 1; if (s2 ? !g->h : !g->l) continue; const rule t = ruleof(B, 2 * al[e_] + s2); if (num[t.y] >= num[u] + t.k) continue; if (t.y == r.x) { loop = 2 * i_ + s, last = 2 * al[e_] + s2; break; } RAISE(t.y, num[u] + t.k, 2 * al[e_] + s2); } } }
                while (fn) qd[fifo[fh]] = false, fh = (fh + 1) % nb, fn--; })
            if (loop < 0) continue;
            /* the chain: from the new bound's far end back along what raised what */
            int len = 1; char l2[900]; int64_t e = last; const int stop = ruleof(B, loop).y; const bound *w = B + loop / 2; const says *t = loop & 1 ? w->h : w->l; snprintf(l2, sizeof l2, "%s and %s, %.1f voxels apart at z y x %.1f %.1f %.1f (%d places)", pname(GQ + w->a, s1), pname(GQ + w->b, s3), t->d, t->p[0], t->p[1], t->p[2], t->n);
            if (!A.aside) fprintf(stderr, "uw given: CONTRADICTION round a chain of patches, no numbers fit all of it:\nuw given:   %s\n", l2);
            for (int g = 0; g <= nb; g++) { w = B + e / 2, t = e & 1 ? w->h : w->l; len++; if (!A.aside) fprintf(stderr, "uw given:   %s and %s, %.1f voxels apart at z y x %.1f %.1f %.1f (%d places)\n", pname(GQ + w->a, s1), pname(GQ + w->b, s3), t->d, t->p[0], t->p[1], t->p[2], t->n); else if (len == 2) snprintf(l1, sizeof l1, "%s and %s, %.1f voxels apart at z y x %.1f %.1f %.1f (%d places)", pname(GQ + w->a, s1), pname(GQ + w->b, s3), t->d, t->p[0], t->p[1], t->p[2], t->n); const int x = ruleof(B, e).x; if (x == stop || from[x] < 0) break; e = from[x]; }
            if (!A.aside) { bad++; break; } char l3[2000]; snprintf(l3, sizeof l3, "no number fits all that stands round it, by a chain of %d: %s; %s", len, l2, l1); why[p] = strdup(l3), GONE[p] = true, in[p] = false, nchain++; while (nt) nt--, num[tr[nt].b] = tr[nt].num, from[tr[nt].b] = tr[nt].from;
        }
        free(pb), free(pl), free(num), free(from), free(in), free(qd), free(tr), free(fifo);
    }
    if (bad) { fprintf(stderr, "uw given: %d contradictions among the given patches; nothing was solved, nothing written\n", bad); return 1; }
    char p[900]; vedge *SE = nullptr; int64_t nse = 0;
    if (A.aside) {   /* the list, and the patches without what is on it */
        int64_t area = 0, lost = 0, cut = 0; int ncut = 0, nk_ = 0; snprintf(p, sizeof p, "%s.aside", argv[5]); FILE *o = uw_new(p, "wb"); fprintf(o, "name\tpiece\tpieces\tnodes\tcut_out\tz\ty\tx\twhy\n"); for (int i = 0; i < nw; i++) if (V[i].part == -1) fprintf(o, "%s\t0\t0\t0\t1\t-\t-\t-\t%s\n", V[i].name, V[i].why), nk_++; else if (V[i].part == -2) fprintf(o, "%s\t0\t%d\t%lld\t0\t%.1f\t%.1f\t%.1f\t%s\n", V[i].name, V[i].parts, (long long)V[i].nodes, V[i].at[0], V[i].at[1], V[i].at[2], V[i].why);
        memset(left, 0, 8 * (size_t)GNP); for (int64_t i = 0; i < n; i++) left[GNO[i].part] += STANDS(i);
        for (int k = 0; k < GNP; k++) { const int i = order[k]; area += size[i]; if (GONE[i]) lost += size[i]; else if (left[i] < size[i]) cut += size[i] - left[i], ncut++; else continue; const float *x = GNO[GQ[i].at].p; fprintf(o, "%s\t%d\t%d\t%lld\t%.4f\t%.1f\t%.1f\t%.1f\t%s\n", GQ[i].name, GQ[i].part + 1, GQ[i].parts, (long long)size[i], 1 - (double)left[i] / (double)size[i], x[0], x[1], x[2], GONE[i] ? why[i] : "stands: only the places that contradict larger ones, or that touch them, are cut out"); } uw_end(o, p);
        printf("uw given: of %d parts %d are set aside, %.4f of the area: %d do not close, %d contradict themselves, %d another one, %d are worn too thin, for %d no number fits all others; %d patches cannot be read as such\n", GNP, nopen + nself + npair + nworn + nchain, (double)lost / (double)area, nopen, nself, npair, nworn, nchain, nk_);
        printf("uw given: small contradictions between %lld pairs (%.0f squares of 8 voxels): %.4f of the area cut out of %d parts that stand: %s\n", (long long)against_, cutq, (double)cut / (double)area, ncut, p);
        int *to = xm(4 * (size_t)(GNP + 1)), *mo = xm(4 * (size_t)(GNP + 1)), m = 0; int64_t w = 0; for (int i = 0; i < GNP; i++) to[i] = GONE[i] || !left[i] ? -1 : m++; if (!m) die("no patch is left", "");
        for (int i = 0; i < GNP;) {   /* patch by patch: its parts share a range of nodes */
            int j = i; while (j < GNP && GQ[j].a == GQ[i].a) j++; const int64_t a = GQ[i].a, e = GQ[i].b, w0 = w; bool *had = xm((size_t)(j - i)); for (int q = i; q < j; q++) if (to[q] >= 0 && STANDS(GQ[q].at)) had[q - i] = true;
            for (int64_t x = a; x < e; x++) { const int q = GNO[x].part; if (to[q] < 0 || !STANDS(x)) continue; if (!had[q - i]) had[q - i] = true, mo[q] = GNO[x].m, GQ[q].num += GQ[q].how ? GNO[x].m : 0, GQ[q].at = x; if (GQ[q].at == x) GQ[q].at = -2 - w; GNO[x].m -= mo[q]; GNO[w] = GNO[x], GNO[w++].part = q; }   /* (the point a number belonged to is cut out: the number goes on to the first that is left) */
            for (int q = i; q < j; q++) if (to[q] >= 0) GQ[q].a = w0, GQ[q].b = w, GQ[q].at = -2 - GQ[q].at; free(had); i = j;
        }
        for (int64_t i = 0; i < w; i++) GNO[i].part = to[GNO[i].part]; for (int i = 0; i < GNP; i++) if (to[i] >= 0 && to[i] != i) GQ[to[i]] = GQ[i]; int64_t u = 0; for (int64_t i = 0; i < nB; i++) { bound b = B[i]; if (b.not || to[b.a] < 0 || to[b.b] < 0) continue; const int d = mo[b.b] - mo[b.a]; if (b.l) b.lo += d; if (b.h) b.hi += d; b.a = to[b.a], b.b = to[b.b], B[u++] = b; }
                nB = u, n = w, GNP = m, free(to), free(mo), free(GONE), GONE = nullptr, free((void *)CUTN), CUTN = nullptr; nb = bodies(&abs_), spans();
    }
    if (SOFT > 0 && !nf) {   /* evidence, not rules: tiles, their ties, and what each says of the next */
        int64_t nt; vedge *E = tiles(n, SEAM, &nt); nb = bodies(&abs_), spans(); SYN = 0; WINDOWS(false) { OWNG = xm(4 * (size_t)(D[0] * D[1] * D[2])), CORES(); uw_par_for((PK + 4095) / 4096, gown_, nullptr), uw_par_for((PK + 255) / 256, meet_, nullptr); free((void *)OWNG), OWNG = nullptr; if (SYN > 1 << 24) squash(); } squash();
        SE = xm(sizeof *SE * (size_t)(SYN + nt + 1)); for (int64_t i = 0; i < nt; i++) SE[nse++] = E[i]; free(E); for (int64_t i = 0; i < SYN; i++) { const says *t = SY + i; if (t->v != INT32_MIN) SE[nse++] = t->hi ? (vedge){t->b, t->a, -t->v, -SOFT * t->q} : (vedge){t->a, t->b, t->v, -SOFT * t->q}; }
    }
    /* the strip on the patches that stand */
    const int64_t rows = strip ? h[3] : 0; uint8_t *gone = xm(strip ? (size_t)((int64_t)(maxc + 1) * rows / 8 + 1) : 1); onsay *S = nullptr; int64_t na = 0, ca = 0, took = 0;
    if (strip) WINDOWS(true) {
        free(OWN_), OWN_ = xm(4 * (size_t)(D[0] * D[1] * D[2])), ONP = xm(8 * (size_t)GS + 8); for (int i = 0; i < GS; i++) ONP[i] = UINT64_MAX; CORES();
        uw_par_for((GS + 4095) / 4096, gown_, nullptr), uw_par_for((PK + 255) / 256, lies_, nullptr);
        for (int i = 0; i < GS; i++) if (ONP[i] != UINT64_MAX && PN[i].p[0] >= CORE[0] && PN[i].p[0] < CORE[1]) { const int64_t b = (int64_t)PN[i].c * rows + PN[i].r; gone[b >> 3] |= (uint8_t)(1 << (b & 7)), took++; const int ask = (int)(ONP[i] & ((1 << 18) - 1)) - (1 << 17); if (ask == -(1 << 17)) continue; if (na == ca && !(S = realloc(S, sizeof *S * (size_t)(ca = ca ? 2 * ca : 1 << 16)))) die("no memory", ""); S[na++] = (onsay){(int)(ONP[i] >> 18 & ((1 << 30) - 1)), PN[i].comp, ask, 1}; }
        free((void *)ONP), ONP = nullptr, free(OWN_), OWN_ = nullptr; qsort(S, (size_t)na, sizeof *S, byon); int64_t u = 0; for (int64_t i = 0; i < na; i++) if (u && !byon(S + u - 1, S + i)) S[u - 1].n += S[i].n; else S[u++] = S[i]; na = u;
    }
    /* the file: the strip less what lies on patches, the patches, all ties */
    snprintf(p, sizeof p, "%s.nodes", argv[5]); if (strip && !strcmp(p, NF)) die("would overwrite the strip:", p); FILE *o = uw_new(p, "wb"); fwrite((int64_t[4]){0}, 8, 4, o); int64_t nk = 0;
    if (strip) { FILE *f = fopen(NF, "rb"); if (!f) die("cannot read", NF); fseeko(f, 32, SEEK_SET); snode *K = xm(sizeof *K * PB); for (int64_t i = 0; i < PALL; i += PB) { const size_t m = (size_t)(PALL - i < PB ? PALL - i : PB); if (fread(K, sizeof *K, m, f) != m) die("short:", NF); size_t k = 0; for (size_t j = 0; j < m; j++) { const int64_t b = (int64_t)K[j].c * rows + K[j].r; if (!(gone[b >> 3] >> (b & 7) & 1)) K[k++] = K[j]; } fwrite(K, sizeof *K, k, o), nk += (int64_t)k; } fclose(f), free(K); }
    int maxr = (int)rows; { snode *K = xm(sizeof *K * PB); size_t k = 0; for (int64_t i = 0; i < n; i++) { const gnode *g = GNO + i; if (g->r >= maxr) maxr = g->r + 1; K[k++] = (snode){{g->p[0], g->p[1], g->p[2]}, g->th, nc + BODY[g->part], g->m + BOFF[g->part], g->c, g->r}; if (k == PB || i + 1 == n) fwrite(K, sizeof *K, k, o), k = 0; } free(K); }
    int64_t m = 0; if (h[2]) fwrite(T, sizeof *T, (size_t)h[2], o), m = h[2]; for (int64_t i = 0; i < na; i++) { const vedge e = {S[i].comp, nc + BODY[S[i].part], S[i].k - BOFF[S[i].part], (float)S[i].n}; fwrite(&e, sizeof e, 1, o), m++; }
    int64_t nrule = 0; for (int64_t i = 0; i < nse; i++) { vedge q = SE[i]; q.k += BOFF[q.a] - BOFF[q.b], q.a = nc + BODY[q.a], q.b = nc + BODY[q.b]; if (q.a == q.b) continue; fwrite(&q, sizeof q, 1, o), m++, nrule++; } if (!nse) for (int64_t e = 0; e < 2 * nB; e++) { if (e & 1 ? !B[e / 2].h : !B[e / 2].l) continue; const rule r = ruleof(B, e); if (r.x == r.y) continue; const vedge q = {nc + r.x, nc + r.y, r.k, -HARD}; fwrite(&q, sizeof q, 1, o), m++, nrule++; }
    const int64_t h4[4] = {nk + n, nc + nb, m, (int64_t)maxr | (int64_t)(nc + 1) << 32 | (abs_ ? (int64_t)1 << 62 : 0)}; fseeko(o, 0, SEEK_SET), fwrite(h4, 8, 4, o), uw_end(o, p);
    snprintf(p, sizeof p, "%s.on", argv[5]), o = uw_new(p, "wb"), fwrite(S, sizeof *S, (size_t)na, o), uw_end(o, p);
    int64_t *onn = xm(8 * (size_t)(GNP + 1)); for (int64_t i = 0; i < na; i++) onn[S[i].part] += S[i].n; snprintf(p, sizeof p, "%s.given", argv[5]), o = uw_new(p, "wb"); fprintf(o, "part\tname\tpiece\tpieces\tnumber\tgroup\tasked\tunknown\toffset\tz\ty\tx\tfirst\tpast\toff_own_points\toutwards\tstrip_nodes\n"); int fold = 0;
    for (int i = 0; i < GNP; i++) { const gpart *g = GQ + i; const float *q = GNO[g->at].p; static const char *W3[3] = {"none", "abs", "rel"}; fprintf(o, "%d\t%s\t%d\t%d\t%s\t%s\t%d\t%d\t%d\t%.2f\t%.2f\t%.2f\t%lld\t%lld\t%.3f\t%.3f\t%lld\n", i, g->name, g->part + 1, g->parts, W3[g->how], g->how == 2 ? g->group : "-", g->num, nc + BODY[i], BOFF[i], q[0], q[1], q[2], (long long)(nk + g->a), (long long)(nk + g->b), g->dev, g->out, (long long)onn[i]); if (g->out < .7f && !g->part && fold++ < 20) printf("uw given: %s: only %.2f of its squares face outwards: folded, or near the centre line\n", pname(g, s1), g->out); }
    if (fold > 20) printf("uw given: and %d more of which under .7 of the squares face outwards\n", fold - 20); uw_end(o, p); printf("uw given: %d unknown numbers for the patches%s; %lld nodes of the strip lie on them and are taken out (%.5f of all), %lld rules between patches%s: %s.nodes\n", nb, abs_ ? ", the first the absolute zero" : "", (long long)took, strip ? (double)took / (double)PALL : 0., (long long)nrule, SOFT > 0 ? ", none of which must hold" : "", argv[5]); return 0;
}
/* ---- uw quick ---- */
typedef struct { int64_t n, m; vedge *e; int64_t *at; int *to, *k; float *w; uint8_t *side; int *c, *up; } qlev;   /* up: a node's node one level up */
static qlev *QL; static int QR_; static int *QN; static _Atomic int64_t QM;
typedef struct { int v; float d; } qv;   /* where a node's cost bends, and by how much its slope grows there */
/* what a link costs that asks for k and has d: both ways, or (w < 0: at least k) only what is missing */
static inline double lcost(float w, int k, int d) { return w >= 0 ? (double)w * abs(d - k) : d < k ? -(double)w * (k - d) : 0; }
static int byv(const void *a, const void *b) { const qv *x = a, *y = b; return (x->v > y->v) - (x->v < y->v); }
static void qnode(int64_t blk, void *v)
{
    (void)v; const qlev *l = QL; const int64_t B = 4096, e = (blk + 1) * B < l->n ? (blk + 1) * B : l->n; int64_t moved = 0; qv *q = nullptr; int64_t cap = 0;
    for (int64_t i = blk * B; i < e; i++) {
        QN[i] = l->c[i]; const int64_t d = l->at[i + 1] - l->at[i]; uint64_t h = (uint64_t)i * 0x9e3779b97f4a7c15ull + (uint64_t)QR_ * 0xbf58476d1ce4e5b9ull; h ^= h >> 29, h *= 0x94d049bb133111ebull; if (!d || h >> 63) continue;   /* half of the nodes a round, by lot: neighbours seldom jump at once, and the answer does not hang on the threads */
        /* a link seen from its other end carries at = 2 (this node must not lie over the place) instead of 1 (not under it), 0: both ways */
        double all = 0, was = 0; for (int64_t j = l->at[i]; j < l->at[i + 1]; j++) { const int e = l->c[l->to[j]] - l->k[j] - l->c[i]; if (l->w[j] < 1e9f) all += l->w[j]; if (l->side[j] == 0 ? e != 0 : l->side[j] == 1 ? e > 0 : e < 0) was += (double)l->w[j] * abs(e); } if (was <= 0) continue;
        if (d > cap) { free(q); cap = 2 * d; q = xm(sizeof *q * (size_t)cap); }
        double sl = 0; for (int64_t j = 0; j < d; j++) { const int64_t x = l->at[i] + j; const float w = l->w[x]; q[j] = (qv){l->c[l->to[x]] - l->k[x], l->side[x] ? w : 2 * w}; if (l->side[x] != 2) sl -= w; }
        qsort(q, (size_t)d, sizeof *q, byv); int64_t j = 0; for (; j < d; j++) { sl += q[j].d; if (sl >= -1e-9 * all) break; } if (j == d) j = d - 1;
        int to = q[j].v; if (sl <= 1e-9 * all && l->c[i] > to) { int hi = l->c[i]; for (int64_t x = j + 1; x < d; x++) if (q[x].v > to) { hi = q[x].v; break; } to = l->c[i] < hi ? l->c[i] : hi; }   /* a flat floor: the nearest place on it */
        double now = 0; for (int64_t x = l->at[i]; x < l->at[i + 1]; x++) { const int e = l->c[l->to[x]] - l->k[x] - to; if (l->side[x] == 0 ? e != 0 : l->side[x] == 1 ? e > 0 : e < 0) now += (double)l->w[x] * abs(e); } if (to != l->c[i] && now < was - 1e-6 * all) QN[i] = to, moved++;
    }
    free(q); atomic_fetch_add(&QM, moved);
}
static void qlinks(qlev *l)
{
    l->at = xm(8 * (size_t)(l->n + 2)), l->to = xm(8 * (size_t)l->m + 8), l->k = xm(8 * (size_t)l->m + 8), l->w = xm(8 * (size_t)l->m + 8), l->side = xm(2 * (size_t)l->m + 2);
    for (int64_t i = 0; i < l->m; i++) l->at[l->e[i].a + 1]++, l->at[l->e[i].b + 1]++;
    for (int64_t i = 0; i < l->n; i++) l->at[i + 1] += l->at[i];
    int64_t *p = xm(8 * (size_t)l->n + 8); memcpy(p, l->at, 8 * (size_t)l->n);
    for (int64_t i = 0; i < l->m; i++) { const vedge *e = l->e + i; int64_t j = p[e->a]++; l->to[j] = e->b, l->k[j] = e->k, l->w[j] = fabsf(e->w), l->side[j] = e->w < 0 ? 2 : 0; j = p[e->b]++; l->to[j] = e->a, l->k[j] = -e->k, l->w[j] = fabsf(e->w), l->side[j] = e->w < 0 ? 1 : 0; }   /* (number of i = number of to - k) */
    free(p);
}
static double qcost(const qlev *l) { double s = 0; for (int64_t i = 0; i < l->m; i++) s += lcost(l->e[i].w, l->e[i].k, l->c[l->e[i].b] - l->c[l->e[i].a]); return s; }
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
        int64_t joined = 0; for (int64_t i = 0; i < a->n; i++) { int64_t bj = -1; for (int64_t j = a->at[i]; j < a->at[i + 1]; j++) if ((a->side[j] ? !any && a->c[a->to[j]] - a->k[j] == a->c[i] : (any && l) || a->c[a->to[j]] - a->k[j] == a->c[i]) && (bj < 0 || a->w[j] > a->w[bj])) bj = j; if (bj >= 0 && top(a->to[bj]) != top((int)i)) tie((int)i, a->to[bj], a->k[bj]), joined++; }
        if (!joined || (!any && joined * 50 < a->n)) break;
        memset(b, 0, sizeof *b); a->up = xm(4 * (size_t)a->n); int *id = xm(4 * (size_t)a->n); for (int64_t i = 0; i < a->n; i++) { const int q = top((int)i); if (!id[q]) id[q] = (int)++b->n; a->up[i] = id[q] - 1; } for (int64_t i = 0; i < a->n; i++) { const int q = PA[i]; if (q != i) a->c[i] = a->c[q] + MM[i]; } free(id);
        b->c = xm(4 * (size_t)b->n), b->e = xm(sizeof(vedge) * (size_t)a->m);   /* a group's own number is 0 where it stands: links count from there */
        for (int64_t i = 0; i < a->m; i++) { const vedge *e = a->e + i; const int p = a->up[e->a], q = a->up[e->b], k = e->k - (a->c[e->b] - a->c[e->a]); if (p != q) b->e[b->m++] = p < q || e->w < 0 ? (vedge){p, q, k, e->w} : (vedge){q, p, -k, e->w}; }
        qsort(b->e, (size_t)b->m, sizeof *b->e, cmpe); int64_t u = 0; for (int64_t i = 0; i < b->m; i++) if (u && b->e[u - 1].a == b->e[i].a && b->e[u - 1].b == b->e[i].b && b->e[u - 1].k == b->e[i].k && (b->e[u - 1].w < 0) == (b->e[i].w < 0)) b->e[u - 1].w += b->e[i].w; else b->e[u++] = b->e[i];
        b->m = u, nl = l + 2;
    }
    for (int l = nl - 2; l >= 0; l--) { for (int64_t i = 0; i < L[l].n; i++) L[l].c[i] += L[l + 1].c[L[l].up[i]]; qmoves(L + l, 60); }
    for (int l = 0; l < nl; l++) { free(L[l].up), L[l].up = nullptr; if (l) free(L[l].e), free(L[l].at), free(L[l].to), free(L[l].k), free(L[l].w), free(L[l].side), free(L[l].c), L[l].at = nullptr; }
    const double c = qcost(L); printf("uw quick: %s, %d levels: off by weight %.4f\n", say, nl, c / tot); return c;
}
/* ---- the best answer there is ----
   What a link costs is convex in the difference of its two numbers. So "which pieces should go s turns up together" is a smallest cut (Boykov and Kolmogorov's search trees, in whole numbers), and an answer that neither s = 1 nor s = -1 betters is the best of all, not only of those near it (Murota).
   The merging above comes close in little time; what it cannot leave is a wrong step of many pieces that hold on to one another */
static int64_t *FC_, FQN, FQC, *FU, *CA_; static int *FP, *FD_, *FTS, *FQ_, *CT_, *CR_, CN_; static uint8_t *FT; static int FTIME;   /* arcs' room, parents (an arc of its own; -1 none, -2 the terminal), how far from the root, when that was known, the queue; tree: 1 up, 2 stays; what a terminal still gives or takes; the graph of the cut: where a node's arcs begin, where they go, the arc back */
#define CB_(j) ((int64_t)CR_[j])
static void fpush(int i) { if (FT[i] & 4) return; FT[i] |= 4; FQ_[(FQC + FQN++) % (CN_ + 1)] = i; }
typedef struct { int a, b; int64_t ab, ba; } carc;   /* ab: what it costs when a goes and b stays */
/* links between the same two in one, a < b */
static int64_t cmerge(int n, carc **E, int64_t m)
{
    int64_t *at = xm(8 * (size_t)n + 16); carc *e = *E, *t = xm(sizeof *t * (size_t)m + 16); int64_t *mk = xm(8 * (size_t)n + 8), u = 0; for (int64_t i = 0; i < m; i++) { if (e[i].a > e[i].b) e[i] = (carc){e[i].b, e[i].a, e[i].ba, e[i].ab}; at[e[i].a + 1]++; }
    for (int i = 0; i < n; i++) at[i + 1] += at[i]; for (int64_t i = 0; i < m; i++) t[at[e[i].a]++] = e[i]; for (int i = 0; i < n; i++) mk[i] = -1;
    for (int64_t i = 0, first = 0; i < m; i++) { if (!i || t[i].a != t[i - 1].a) first = u; const int64_t k = mk[t[i].b]; if (k >= first && e[k].a == t[i].a) e[k].ab += t[i].ab, e[k].ba += t[i].ba; else mk[t[i].b] = u, e[u++] = t[i]; }
    free(at), free(t), free(mk); return u;
}
static void cgraph(int n, const carc *E, int64_t m)
{
    CN_ = n, CA_ = xm(8 * (size_t)n + 16), CT_ = xm(8 * (size_t)m + 8), CR_ = xm(8 * (size_t)m + 8), FC_ = xm(16 * (size_t)m + 8); for (int64_t i = 0; i < m; i++) CA_[E[i].a + 1]++, CA_[E[i].b + 1]++; for (int i = 0; i < n; i++) CA_[i + 1] += CA_[i];
    int64_t *p = xm(8 * (size_t)n + 8); memcpy(p, CA_, 8 * (size_t)n); for (int64_t i = 0; i < m; i++) { const int64_t j = p[E[i].a]++, r = p[E[i].b]++; CT_[j] = E[i].b, CT_[r] = E[i].a, CR_[j] = (int)r, CR_[r] = (int)j, FC_[j] = E[i].ab, FC_[r] = E[i].ba; } free(p);
}
/* Moves the best set of pieces by s; the cost it saves. fix never goes (a set with it that goes up is the rest going down, and both ways are tried): its links are a price on each of the others and no arcs.
   Before the cut the graph is made small, and nothing is lost by it: a piece whose own price outweighs all its arcs is decided; one that an arc holds to a neighbour, both ways, at least as hard as all its other arcs and its price together goes with that neighbour, and the two are one from there on. */
static double fbest(qlev *l, int s, int fix)
{
    const double U = 1024; int n = (int)l->n; int64_t m = 0, sure = 0, base = 0, flow = 0; carc *E = xm(sizeof *E * (size_t)l->m + 16); FU = xm(8 * (size_t)n + 8); int *up[200], nl = 0, sz[200];
    for (int64_t i = 0; i < l->m; i++) {   /* p: only b goes, q: only a */
        const vedge *e = l->e + i; const int a = e->a, b = e->b, d = l->c[b] - l->c[a]; const double f = lcost(e->w, e->k, d); int64_t p = llrint(U * (lcost(e->w, e->k, d + s) - f)), q = llrint(U * (lcost(e->w, e->k, d - s) - f));
        if (a == fix) { FU[b] -= p; continue; } if (b == fix) { FU[a] -= q; continue; } if (p < 0) FU[b] -= p, FU[a] += p, q += p, p = 0; else if (q < 0) FU[a] -= q, FU[b] += q, p += q, q = 0; if (p > 0 || q > 0) E[m++] = (carc){a, b, q > 0 ? q : 0, p > 0 ? p : 0};
    }
    for (;;) {
        m = cmerge(n, &E, m), cgraph(n, E, m); if (!n) break; atomic_store(&uw_at, "quick: the smallest cut"), atomic_fetch_add(&uw_beat, 1);
        int64_t *in = xm(8 * (size_t)n), *out = xm(8 * (size_t)n); uint8_t *st = xm((size_t)n), *wq = xm((size_t)n); int *Q = xm(4 * (size_t)n + 4); int64_t qn = n, qc = 0; for (int i = 0; i < n; i++) { Q[i] = i, wq[i] = 1; for (int64_t j = CA_[i]; j < CA_[i + 1]; j++) out[i] += FC_[j], in[i] += FC_[CR_[j]]; }
        while (qn) {   /* st: 1 stays, 2 goes */
            const int i = Q[qc]; qc = qc + 1 == n ? 0 : qc + 1, qn--, wq[i] = 0; if (st[i]) continue; const int t = FU[i] > out[i] ? 2 : -FU[i] >= in[i] ? 1 : 0; if (!t) continue; st[i] = (uint8_t)t; if (t == 2) sure += FU[i] - out[i];
            for (int64_t j = CA_[i]; j < CA_[i + 1]; j++) { const int x = CT_[j]; if (st[x]) continue; const int64_t to = FC_[j], from = FC_[CR_[j]]; FU[x] += t == 2 ? to : -from, in[x] -= to, out[x] -= from; if (!wq[x]) { int64_t e = qc + qn; Q[e >= n ? e - n : e] = x, qn++, wq[x] = 1; } }
        }
        int *u = xm(4 * (size_t)n), n2 = 0; memset(wq, 0, (size_t)n);   /* wq: 1 goes with u, 2 has others that go with it */
        for (int i = 0; i < n; i++) { if (st[i] || wq[i]) continue; const int64_t have = FU[i] > 0 ? FU[i] : 0, want = FU[i] < 0 ? -FU[i] : 0; for (int64_t j = CA_[i]; j < CA_[i + 1]; j++) { const int x = CT_[j]; const int64_t to = FC_[j], from = FC_[CR_[j]]; if (!st[x] && wq[x] != 1 && to >= in[i] - from + have && from >= out[i] - to + want) { u[i] = x, wq[i] = 1, wq[x] = 2; break; } } }
        for (int i = 0; i < n; i++) if (!st[i] && wq[i] != 1) Q[i] = n2++; for (int i = 0; i < n; i++) u[i] = st[i] ? -st[i] : wq[i] == 1 ? Q[u[i]] : Q[i];
        int64_t *w = xm(8 * (size_t)n2 + 8), k = 0; for (int i = 0; i < n; i++) if (u[i] >= 0) w[u[i]] += FU[i]; for (int64_t i = 0; i < m; i++) { const int a = u[E[i].a], b = u[E[i].b]; if (a >= 0 && b >= 0 && a != b) E[k++] = (carc){a, b, E[i].ab, E[i].ba}; }
        free(FU), FU = w, m = k; free(in), free(out), free(st), free(wq), free(Q), free(CA_), free(CT_), free(CR_), free(FC_); sz[nl] = n, up[nl++] = u; const bool more = n2 < .98 * n && nl < 199; n = n2; if (!more) { m = cmerge(n, &E, m), cgraph(n, E, m); break; }
    }
    free(E); FP = xm(4 * (size_t)n + 4), FD_ = xm(4 * (size_t)n + 4), FTS = xm(4 * (size_t)n + 4), FQ_ = xm(4 * (size_t)n + 8), FT = xm((size_t)n + 1); FQN = FQC = 0, FTIME = 0; for (int i = 0; i < n; i++) FP[i] = -1; if (getenv("UW_CUTS")) printf("uw quick: a cut of %lld pieces and %lld links is one of %d and %lld after %d rounds\n", (long long)l->n, (long long)l->m, n, (long long)m, nl), fflush(stdout);
    for (int64_t i = 0; i < n; i++) if (FU[i]) { FT[i] = FU[i] > 0 ? 1 : 2, FP[i] = -2, FD_[i] = 1, fpush((int)i); if (FU[i] > 0) base += FU[i]; }
    int *orph = xm(4 * (size_t)n + 4); int64_t no = 0, turns = 0; while (FQN) {
        if (!(++turns & 1023)) atomic_store(&uw_at, "quick: the smallest cut"), atomic_fetch_add(&uw_beat, 1);   /* one thread, for minutes with many pieces: the watch is to know that it works */
        const int i = FQ_[FQC]; if (FP[i] == -1) { FT[i] &= 3, FQC = (FQC + 1) % (n + 1), FQN--; continue; } const int t = FT[i] & 3; int64_t mid = -1;
        for (int64_t j = CA_[i]; j < CA_[i + 1]; j++) {
            const int64_t r = CB_(j); if ((t == 1 ? FC_[j] : FC_[r]) <= 0) continue; const int b = CT_[j]; if (FP[b] == -1) FT[b] = (uint8_t)((FT[b] & 4) | t), FP[b] = (int)(r - CA_[b]), FTS[b] = FTS[i], FD_[b] = FD_[i] + 1, fpush(b); else if ((FT[b] & 3) != t) { mid = t == 1 ? j : r; break; } else if (FTS[b] <= FTS[i] && FD_[b] > FD_[i] + 1 && FP[b] >= 0) FP[b] = (int)(r - CA_[b]), FTS[b] = FTS[i], FD_[b] = FD_[i] + 1;
        }
        if (mid < 0) { FT[i] &= 3, FQC = (FQC + 1) % (n + 1), FQN--; continue; }
        FTIME++; const int b = CT_[mid], a = CT_[CB_(mid)]; int64_t f = FC_[mid]; int x = a; for (; FP[x] != -2; x = CT_[CA_[x] + FP[x]]) { const int64_t r = CB_(CA_[x] + FP[x]); if (FC_[r] < f) f = FC_[r]; } if (FU[x] < f) f = FU[x]; for (x = b; FP[x] != -2; x = CT_[CA_[x] + FP[x]]) if (FC_[CA_[x] + FP[x]] < f) f = FC_[CA_[x] + FP[x]]; if (-FU[x] < f) f = -FU[x];
        FC_[mid] -= f, FC_[CB_(mid)] += f, flow += f; no = 0; for (x = a; FP[x] != -2;) { const int64_t j = CA_[x] + FP[x], r = CB_(j); const int up = CT_[j]; FC_[r] -= f, FC_[j] += f; if (!FC_[r]) FP[x] = -3, orph[no++] = x; x = up; } FU[x] -= f; if (!FU[x]) FP[x] = -3, orph[no++] = x;
        for (x = b; FP[x] != -2;) { const int64_t j = CA_[x] + FP[x], r = CB_(j); const int up = CT_[j]; FC_[j] -= f, FC_[r] += f; if (!FC_[j]) FP[x] = -3, orph[no++] = x; x = up; } FU[x] += f; if (!FU[x]) FP[x] = -3, orph[no++] = x;
        while (no) {   /* pieces cut off from their root look for another way to it; without one they are free, and those that hung on them look in turn */
            x = orph[--no]; const int tx = FT[x] & 3; int64_t bj = -1; int bd = INT32_MAX; for (int64_t j = CA_[x]; j < CA_[x + 1]; j++) { const int y = CT_[j]; if (FP[y] == -1 || (FT[y] & 3) != tx || (tx == 1 ? FC_[CB_(j)] : FC_[j]) <= 0) continue; int d = 0, z = y; bool root = true; for (;; z = CT_[CA_[z] + FP[z]]) { if (FTS[z] == FTIME) { d += FD_[z]; break; } if (FP[z] < 0) { root = FP[z] == -2; if (root) FTS[z] = FTIME, FD_[z] = 1, d++; break; } d++; } if (!root) continue; if (d < bd) bd = d, bj = j; for (z = y; FTS[z] != FTIME; z = CT_[CA_[z] + FP[z]]) FTS[z] = FTIME, FD_[z] = d--; }
            if (bj >= 0) { FP[x] = (int)(bj - CA_[x]), FTS[x] = FTIME, FD_[x] = bd + 1; continue; }
            for (int64_t j = CA_[x]; j < CA_[x + 1]; j++) { const int y = CT_[j]; if (FP[y] == -1 || (FT[y] & 3) != tx) continue; if ((tx == 1 ? FC_[CB_(j)] : FC_[j]) > 0) fpush(y); if (FP[y] >= 0 && CT_[CA_[y] + FP[y]] == x) FP[y] = -3, orph[no++] = y; } FP[x] = -1, FT[x] &= 4;
        }
    }
    free(orph); const int64_t won = sure + base - flow; uint8_t *go = xm((size_t)n + 1); for (int i = 0; i < n; i++) go[i] = FP[i] != -1 && (FT[i] & 3) == 1;
    while (nl--) { uint8_t *g = xm((size_t)sz[nl] + 1); for (int i = 0; i < sz[nl]; i++) g[i] = up[nl][i] >= 0 ? go[up[nl][i]] : up[nl][i] == -2; free(go), free(up[nl]), go = g; }
    if (won > 0) for (int64_t i = 0; i < l->n; i++) if (go[i]) l->c[i] += s; free(go), free(FP), free(FD_), free(FTS), free(FQ_), free(FT), free(FU), free(CA_), free(CT_), free(CR_), free(FC_); return (double)won / U;
}
static double qbest(qlev *l, double tot)
{
    struct timespec a, b; clock_gettime(CLOCK_MONOTONIC, &a); const size_t n = (size_t)l->n; int *g = xm(4 * n + 4), hub = 0; for (int64_t i = 0; i < l->m; i++) g[l->e[i].a]++, g[l->e[i].b]++; for (size_t i = 1; i < n; i++) if (g[i] > g[hub]) hub = (int)i; free(g);
    const double c0 = qcost(l); int *was = xm(4 * n); memcpy(was, l->c, 4 * n); int r = 0, still = 0; for (int s = 1; r < 200 && still < 2; r++) { const double w = fbest(l, s, hub); if (w > 0) { still = 0; continue; } still++, s = -s; }
    const double c1 = qcost(l); int64_t hs[65] = {0}, top_ = 0; for (size_t i = 0; i < n; i++) { const int d = l->c[i] - was[i]; hs[d < -32 ? 0 : d > 32 ? 64 : d + 32]++; } for (int i = 0; i < 65; i++) if (hs[i] > top_) top_ = hs[i]; const int64_t mv = (int64_t)n - top_;   /* (against the rest: all by one number is no change) */ clock_gettime(CLOCK_MONOTONIC, &b); printf("uw quick: whole sets at once, %d cuts: off by weight %.4f -> %.4f, %lld patches moved%s; %.1f s\n", r, c0 / tot, c1 / tot, (long long)mv, still < 2 ? " (NOT the best yet)" : ", the best there is", (double)(b.tv_sec - a.tv_sec) + 1e-9 * (double)(b.tv_nsec - a.tv_nsec));
    free(was); return c1;
}
/* the field's word on every piece: how many turns it stands away from its number */
static float *CF; static int64_t CH[8]; static _Atomic int32_t (*FV)[18];
static void fit1(const snode *k)
{
        int64_t a[3]; double f[3], w = 0; bool in = true; for (int q = 0; q < 3; q++) { const double t = (k->p[q] + .5 - (double)CH[1 + q]) / (double)CH[0] - .5; a[q] = (int64_t)floor(t), f[q] = t - (double)a[q]; in = in && a[q] >= 0 && a[q] + 1 < CH[4 + q]; } if (!in) return;
        for (int q = 0; q < 8; q++) w += CF[((a[0] + (q >> 2)) * CH[5] + a[1] + (q >> 1 & 1)) * CH[6] + a[2] + (q & 1)] * (q & 4 ? f[0] : 1 - f[0]) * (q & 2 ? f[1] : 1 - f[1]) * (q & 1 ? f[2] : 1 - f[2]);
        const double d = w - windat(k, k->p); const long n = lrint(d); atomic_fetch_add_explicit(&FV[k->comp][fabs(d - (double)n) > .35 || n < -8 || n > 8 ? 17 : n + 8], 1, memory_order_relaxed);   /* (17: unclear) */
}
static void fit_(int64_t b, void *v) { (void)v; for (int64_t i = b * PB; i < (b + 1) * PB && i < PALL; i++) fit1(ALLN + i); }
/* a link of every piece to the field (node nc, at 0) */
static void fitsum(int64_t nc, double lam, vedge *A, int64_t *pm, int (*sy)[4])
{
    int64_t m = 0, moved = 0, big = 0; double all = 0, at[3] = {0}, un = 0;
    for (int64_t i = 0; i < nc; i++) {
        int b = 8, t = 0; for (int k = 0; k < 17; k++) { t += FV[i][k]; if (FV[i][k] > FV[i][b]) b = k; } int o = 0; for (int k = 0; k < 17; k++) if (k != b && FV[i][k] > o) o = FV[i][k];
        if (sy) sy[i][0] = b - 8, sy[i][1] = FV[i][b], sy[i][2] = o, sy[i][3] = t + FV[i][17]; all += t + FV[i][17], un += FV[i][17]; for (int k = 0; k < 17; k++) at[k == 8 ? 0 : k == 7 || k == 9 ? 1 : 2] += FV[i][k]; if (b != 8) moved++, big += t; if (FV[i][b] > o) A[m++] = (vedge){(int)i, (int)nc, -(PNUM[i] + b - 8), (float)(lam * (FV[i][b] - o))};
    }
    printf("uw fit: of all nodes the field stands on their own turn on %.4f, a turn away %.4f, more %.4f, between turns %.4f; %lld of %lld pieces (%.4f of the nodes) belong elsewhere by it\n", at[0] / all, at[1] / all, at[2] / all, un / all, (long long)moved, (long long)nc, (double)big / all);
    *pm = m;
}
int cmd_fit(int argc, char **argv);
/* uw fit NODES NUMBERS FIELD.f32 OUT --umb FILE [--sense -1] [--graph A.g] [--weight .5] */
int cmd_fit(int argc, char **argv)
{
    const char *gn = nullptr, *say = nullptr; double lam = .5; for (int i = 6; i + 1 < argc; i += 2) if (!strcmp(argv[i], "--umb")) umb(argv[i + 1]); else if (!strcmp(argv[i], "--sense")) SN = atoi(argv[i + 1]); else if (!strcmp(argv[i], "--graph")) gn = argv[i + 1]; else if (!strcmp(argv[i], "--say")) say = argv[i + 1]; else if (!strcmp(argv[i], "--weight")) lam = atof(argv[i + 1]); else die("what is", argv[i]);
    if (argc < 6 || !nu) return fprintf(stderr, "usage: the head of uwvol.c\n"), 2;
    snprintf(NF, sizeof NF, "%s.nodes", argv[2]); FILE *f = fopen(NF, "rb"); int64_t h[4]; if (!f || fread(h, 8, 4, f) != 4) die("cannot read", NF); fclose(f); PALL = h[0]; const int64_t nc = h[1]; size_t s; PNUM = whole(argv[3], "", 0, &s); if ((int64_t)(s / 4) != nc) die("not this strip's numbers:", argv[3]);
    char *c = whole(argv[4], "", 0, &s); memcpy(CH, c, 64); if (s != 64 + 4 * (size_t)(CH[4] * CH[5] * CH[6])) die("not a field:", argv[4]); CF = (float *)(void *)(c + 64); all_(); FV = xm(72 * (size_t)nc); uw_par_for((PALL + PB - 1) / PB, fit_, nullptr);
    int (*sy)[4] = xm(16 * (size_t)nc); vedge *A = xm(sizeof *A * (size_t)nc); int64_t m = 0; fitsum(nc, lam, A, &m, sy);
    if (say) f = uw_new(say, "wb"), fwrite(sy, 16, (size_t)nc, f), uw_end(f, say);
    if (gn) {   /* the graph with the field as one more piece, all pieces tied to it: uw quick .. --drop 1 */
        char *g = whole(gn, "", 0, &s); long long n, e; int q = 0; if (sscanf(g, "uwv1 %lld %lld%n", &n, &e, &q) != 2 || n != nc) die("not this strip's graph:", gn);
        f = uw_new(argv[5], "wb"); fprintf(f, "uwv1 %lld %lld\n", n + 1, e + (long long)m); const int zero = 0; fwrite(PNUM, 4, (size_t)n, f), fwrite(&zero, 4, 1, f), fwrite(g + q + 1 + 4 * n, sizeof(vedge), (size_t)e, f), fwrite(A, sizeof *A, (size_t)m, f), uw_end(f, argv[5]);
    }
    return 0;
}
int cmd_quick(int argc, char **argv);
int cmd_quick(int argc, char **argv)
{
    if (argc < 4) return fprintf(stderr, "usage: the head of uwvol.c\n"), 2;
    static qlev L[25]; memset(L, 0, sizeof L); size_t gs; long long n, m; int h = 0; char *g = whole(argv[2], "", 0, &gs); if (sscanf(g, "uwv1 %lld %lld%n", &n, &m, &h) != 2) die("not a graph:", argv[2]);
    L[0].n = n, L[0].e = xm(sizeof(vedge) * (size_t)m), L[0].c = xm(4 * (size_t)n); memcpy(L[0].c, g + h + 1, 4 * (size_t)n), memcpy(L[0].e, g + h + 1 + 4 * n, sizeof(vedge) * (size_t)m), free(g);
    for (int64_t i = 0; i < m; i++) if (L[0].e[i].w != 0 && L[0].e[i].a != L[0].e[i].b) L[0].e[L[0].m++] = L[0].e[i];
    int64_t nh = 0; for (int64_t i = 0; i < L[0].m; i++) nh += ISHARD(L[0].e[i].w); if (nh) {   /* rules between given patches: the start meets them all, and what breaks one costs more than all else, so no better answer breaks one */
        vedge *R = xm(sizeof *R * (size_t)nh); int64_t k = 0; for (int64_t i = 0; i < L[0].m; i++) if (ISHARD(L[0].e[i].w)) R[k++] = L[0].e[i]; bool more = true; for (int64_t r = 0; more; r++) { if (r > 2 * nh + 2) die("the rules between given patches contradict one another in", argv[2]); more = false; for (k = 0; k < nh; k++) if (L[0].c[R[k].b] < L[0].c[R[k].a] + R[k].k) L[0].c[R[k].b] = L[0].c[R[k].a] + R[k].k, more = true; } free(R);
    }
    double tot = 0; for (int64_t i = 0; i < L[0].m; i++) if (!ISHARD(L[0].e[i].w)) tot += fabsf(L[0].e[i].w); if (nh && tot >= .5 * HARD) { const float q = (float)(.25 * HARD / tot); tot = 0; for (int64_t i = 0; i < L[0].m; i++) if (!ISHARD(L[0].e[i].w)) L[0].e[i].w *= q, tot += fabsf(L[0].e[i].w); }   /* a scroll with more weight than a rule that must hold: all of it lighter alike, which changes no answer */
    const double c0 = qcost(L); double best = c0; int *keep = xm(4 * (size_t)n); memcpy(keep, L[0].c, 4 * (size_t)n);
    PA = xm(4 * (size_t)n), MM = xm(4 * (size_t)n);
    for (int r = 0, idle = 0; r < 12 && idle < 2; r++) { const double c = qcycle(L, r & 1, r & 1 ? "joined by most links" : "joined where they agree", tot); if (c < best * .999) idle = 0; else idle++; if (c < best) best = c, memcpy(keep, L[0].c, 4 * (size_t)n); else memcpy(L[0].c, keep, 4 * (size_t)n); }
    if (!getenv("UW_NOBEST")) { memcpy(L[0].c, keep, 4 * (size_t)n); const double c = qbest(L, tot); if (c < best) best = c, memcpy(keep, L[0].c, 4 * (size_t)n); }
    printf("uw quick: %lld patches, %lld links, off by weight %.4f -> %.4f\n", n, (long long)L[0].m, c0 / tot, best / tot);
    double lw = 0, lo = 0; int64_t ln = 0, lb = 0; for (int64_t i = 0; i < L[0].m; i++) if (L[0].e[i].w < 0) { const vedge *e = L[0].e + i; const bool bad = keep[e->b] - keep[e->a] < e->k; if (ISHARD(e->w)) { if (bad) die("a rule between given patches is broken in", argv[2]); continue; } ln++, lb += bad, lw -= e->w, lo -= bad ? e->w : 0; } if (ln) printf("uw quick: of %lld rules (at least so far apart) %lld are broken, by weight %.5f\n", (long long)ln, (long long)lb, lo / lw);
    const char *hn = nullptr, *gv = nullptr; int64_t drop = 0; for (int i = 4; i + 1 < argc; i += 2) if (!strcmp(argv[i], "--held")) hn = argv[i + 1]; else if (!strcmp(argv[i], "--drop")) drop = atoi(argv[i + 1]); else if (!strcmp(argv[i], "--given")) gv = argv[i + 1]; else die("what is", argv[i]);
    if (drop) { n -= drop; const int z = keep[n]; for (int64_t i = 0; i < n; i++) keep[i] -= z; }
    if (gv) { int64_t q[4]; snprintf(NF, sizeof NF, "%s.nodes", gv); FILE *f = fopen(NF, "rb"); if (!f || fread(q, 8, 4, f) != 4) die("cannot read", NF); fclose(f), heads(q); if (GABS) { const int z = keep[GIV0]; for (int64_t i = 0; i < n; i++) keep[i] -= z; } }   /* absolute numbers count from here */
    if (hn) {
        size_t hs; const vedge *H = whole(hn, "", 0, &hs); int64_t q[4] = {0}; const int64_t nh = (int64_t)(hs / sizeof *H); double w = 0, ok = 0; for (int64_t i = 0; i < nh; i++) { const int d = abs(keep[H[i].b] - keep[H[i].a] - H[i].k); q[d > 3 ? 3 : d]++, w += H[i].w, ok += d ? 0 : H[i].w; }
        printf("uw quick: ties kept back: %lld; right %.4f (by length %.4f), a turn off %.4f, two %.4f, more %.4f\n", (long long)nh, (double)q[0] / (double)nh, ok / w, (double)q[1] / (double)nh, (double)q[2] / (double)nh, (double)q[3] / (double)nh);
    }
    FILE *o = uw_new(argv[3], "wb"); fwrite(keep, 4, (size_t)n, o); uw_end(o, argv[3]); return 0;
}
/* uw loop NODES NUMBERS GRAPH OUT --org --dim --umb FILE [--sense -1] [--mask FILE] [--rounds 6] [--weight .1] [--smooth 1]
   the numbers and the whole scroll's field in turn, until no number changes: the strip's readings on blocks of 16 voxels, the field (uw coarse), what it says of every piece (uw fit), uw quick again. All in one process: OUT.n, OUT.f32 and OUT.rI.n, a round's numbers.
   From the second round on only what the changed pieces touch is gathered again. --mask: nothing is solved outside the scroll. */
void uw_mask(const char *p), uw_watch(void); const float *uw_coarse_mem(const char *um, int bv, const int64_t bo[3], const int64_t bn[3], double *BK, float smooth);
static float *ZL, *ZH; static int *NOFP;
static void fits_(int64_t j, void *v)   /* the strip's nodes from the file, a part each */
{
    (void)v; int64_t a = PALL * j / SBJ; const int64_t b = PALL * (j + 1) / SBJ; enum { Q = 1 << 15 }; snode *B = xm(sizeof *B * Q); FILE *f = fopen(NF, "rb"); if (!f) die("cannot read", NF); fseeko(f, 32 + a * (int64_t)sizeof(snode), SEEK_SET);
    for (; a < b; a += Q) { const size_t m = (size_t)(b - a < Q ? b - a : Q); if (fread(B, sizeof *B, m, f) != m) die("short:", NF); for (size_t i = 0; i < m; i++) fit1(B + i); } fclose(f), free(B);
}
static void span_(int64_t j, void *v)   /* how high and low a piece reaches, and its nodes; to within the threads' races, so with a margin where it is used */
{
    (void)v; int64_t a = PALL * j / SBJ; const int64_t b = PALL * (j + 1) / SBJ; enum { Q = 1 << 15 }; snode *B = xm(sizeof *B * Q); FILE *f = fopen(NF, "rb"); if (!f) die("cannot read", NF); fseeko(f, 32 + a * (int64_t)sizeof(snode), SEEK_SET);
    for (; a < b; a += Q) { const size_t m = (size_t)(b - a < Q ? b - a : Q); if (fread(B, sizeof *B, m, f) != m) die("short:", NF); for (size_t i = 0; i < m; i++) { const int c = B[i].comp; const float z = B[i].p[0]; atomic_fetch_add_explicit((_Atomic int *)NOFP + c, 1, memory_order_relaxed); if (z < ZL[c] || z > ZH[c]) { pthread_mutex_lock(&BM[c & 255]); if (z < ZL[c]) ZL[c] = z; if (z > ZH[c]) ZH[c] = z; pthread_mutex_unlock(&BM[c & 255]); } } } fclose(f), free(B);
}
int cmd_loop(int argc, char **argv);
static uint64_t state(const int *n, int64_t nc) { uint64_t h = 14695981039346656037ull; for (int64_t i = 0; i < nc; i++) h = (h ^ (uint32_t)(n[i] - n[0])) * 1099511628211ull, h ^= h >> 29; return h; }   /* a round's numbers, up to one constant */
int cmd_loop(int argc, char **argv)
{
    if (argc < 6) return fprintf(stderr, "usage: the end of uwvol.c\n"), 2; const char *um = nullptr; int rounds = 6; float smooth = 1; double lam = .1; sec_(), uw_watch();
    for (int i = 6; i + 1 < argc; i += 2) { const char *k = argv[i], *w = argv[i + 1]; if (!strcmp(k, "--org")) three(w, O); else if (!strcmp(k, "--dim")) three(w, D); else if (!strcmp(k, "--sense")) SN = atoi(w); else if (!strcmp(k, "--umb")) umb(w), um = w; else if (!strcmp(k, "--mask")) uw_mask(w); else if (!strcmp(k, "--rounds")) rounds = atoi(w); else if (!strcmp(k, "--weight")) lam = atof(w); else if (!strcmp(k, "--smooth")) smooth = strtof(w, nullptr); else die("what is", k); }
    if (D[0] < 2 || !um) die("--org, --dim and --umb are needed", ""); for (int a = 0; a < 3; a++) D[a] /= 2;
    snprintf(NF, sizeof NF, "%s.nodes", argv[2]); FILE *f = fopen(NF, "rb"); int64_t h[4]; if (!f || fread(h, 8, 4, f) != 4) die("cannot read", NF); fclose(f); PALL = h[0], heads(h); const int64_t nc = h[1], allz = D[0], o0 = O[0]; size_t s; PNUM = whole(argv[3], "", 0, &s); if ((int64_t)(s / 4) != nc) die("not this strip's numbers:", argv[3]);
    for (int i = 0; i < 256; i++) pthread_mutex_init(BM + i, nullptr); BV = 16, BOXED = true; if (D[0] > 372) D[0] = 372; memcpy(OB, O, sizeof OB), memcpy(DB, D, sizeof DB); CTILE = xm(4 * (size_t)nc + 4); PC_[0] = 0;
    ZL = xm(4 * (size_t)nc), ZH = xm(4 * (size_t)nc), NOFP = xm(4 * (size_t)nc); for (int64_t i = 0; i < nc; i++) ZL[i] = 1e9f, ZH[i] = -1e9f; uw_par_for(SBJ, span_, nullptr);
    O[0] = o0 + (allz > 372 ? allz : 0); look(); if (!PK) die("no node of the strip lies in the middle of the box", ""); out_(); O[0] = -1; char p[900], q[900];
    size_t gs; char *g = whole(argv[4], "", 0, &gs); long long gn, gm; int hd = 0; if (sscanf(g, "uwv1 %lld %lld%n", &gn, &gm, &hd) != 2 || gn != nc) die("not this strip's graph:", argv[4]); hd++; FV = xm(72 * (size_t)nc); bool *hit = nullptr; if (rounds > 999) rounds = 999; static uint64_t was_[1000]; was_[0] = state(PNUM, nc);
    for (int r = 1; r <= rounds; r++) {
        const double t0 = sec_(); gather(o0, allz, r == 1 || !hit, hit); CHG = nullptr; const double t1 = sec_(); const float *x = uw_coarse_mem(um, BV, BO, BN, BK, smooth); const double t2 = sec_();
        CF = (float *)(uintptr_t)x; CH[0] = BV; for (int a = 0; a < 3; a++) CH[1 + a] = BO[a], CH[4 + a] = BN[a]; memset(FV, 0, 72 * (size_t)nc); uw_par_for(SBJ, fits_, nullptr); vedge *A = xm(sizeof *A * (size_t)nc); int64_t m = 0; fitsum(nc, lam, A, &m, nullptr);
        snprintf(p, sizeof p, "%s.g", argv[5]); f = uw_new(p, "wb"); int32_t zero = 0; fprintf(f, "uwv1 %lld %lld\n", (long long)nc + 1, (long long)(gm + m)); fwrite(PNUM, 4, (size_t)nc, f), fwrite(&zero, 4, 1, f), fwrite(g + hd + 4 * nc, sizeof(vedge), (size_t)gm, f), fwrite(A, sizeof *A, (size_t)m, f), uw_end(f, p); free(A); const double t3 = sec_();
        snprintf(q, sizeof q, "%s.r%d.n", argv[5], r); char *qa[] = {argv[0], (char *)"quick", p, q, (char *)"--drop", (char *)"1"}; if (cmd_quick(6, qa)) return 1; remove(p);
        int *was = PNUM; PNUM = whole(q, "", 0, &s); int64_t dv[33] = {0}; for (int64_t i = 0; i < nc; i++) { const int d = PNUM[i] - was[i]; if (abs(d) <= 16) dv[d + 16] += NOFP[i]; } int off = 16; for (int k = 0; k < 33; k++) if (dv[k] > dv[off]) off = k; off -= 16;
        free(POLD), POLD = was; bool *ch = xm((size_t)nc); int64_t n = 0, nn = 0, big = 0; const int64_t nw = allz <= 372 ? 1 : (allz - 372 + 307) / 308 + 1; free(hit), hit = xm((size_t)nw); for (int64_t i = 0; i < nc; i++) { PNUM[i] -= off; if (PNUM[i] == was[i]) continue; ch[i] = true, n++, nn += NOFP[i], big += NOFP[i] > 1000; for (int64_t k = 0; k < nw; k++) if (ZH[i] >= (float)(o0 + 616 * k - 80) && ZL[i] <= (float)(o0 + 616 * k + 744 + 80)) hit[k] = true; }
        f = uw_new(q, "wb"); fwrite(PNUM, 4, (size_t)nc, f), uw_end(f, q); int64_t hw = 0; for (int64_t k = 0; k < nw; k++) hw += hit[k]; if (hw * 2 > nw && !getenv("UW_CHANGES")) free(hit), hit = nullptr;   /* (UW_CHANGES: the changes alone all the same, for the test) */
        printf("uw loop: round %d: pieces changed %lld, nodes %lld, over 1000 nodes %lld; gathered %.1f s, field %.1f s, its word %.1f s, numbers %.1f s; %.1f s in all\n", r, (long long)n, (long long)nn, (long long)big, t1 - t0, t2 - t1, t3 - t2, sec_() - t3, sec_() - t0), fflush(stdout);
        was_[r] = state(PNUM, nc); int back = r - 1; while (back >= 0 && was_[back] != was_[r]) back--; if (n && back >= 0) printf("uw loop: round %d's numbers are those of round %d again: it goes round between %d states and does not settle; stopped\n", r, back, r - back), fflush(stdout);
        if (hit) CHG = ch; else free(ch); if (!n || back >= 0 || r == rounds) { const int zero_ = GABS ? PNUM[GIV0] : 0; float *y = (float *)(uintptr_t)x; if (zero_) { for (int64_t i = 0; i < nc; i++) PNUM[i] -= zero_; for (int64_t i = 0; i < BN[0] * BN[1] * BN[2]; i++) y[i] -= (float)zero_; }   /* absolute numbers count from the given patches' zero */
            snprintf(p, sizeof p, "%s.f32", argv[5]); f = uw_new(p, "wb"); fwrite(CH, 8, 8, f); for (int64_t z = 0; z < BN[0]; z++) fwrite(x + z * BN[1] * BN[2], 4, (size_t)(BN[1] * BN[2]), f); uw_end(f, p); break; }
    }
    snprintf(p, sizeof p, "%s.n", argv[5]); f = uw_new(p, "wb"); fwrite(PNUM, 4, (size_t)nc, f), uw_end(f, p); return 0;
}
