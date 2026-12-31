/* uw unvote DIR VOTES --dim NZ,NY,NX
   a published slab (representations/predictions/windings/.../slabNN: *.zst) unpacked: VOTES.g, .lab.u8, .labt, .pap and .phi.i8, whose steps along x are added up.
   uw strip MAP UMB VOTES OUT --org Z,Y,X --dim NZ,NY,NX [--sense -1] [--leave BOXES.tsv] [--followed 1]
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
    double (*L)[6] = nullptr; int nl = 0; bool onlyf = false; int64_t bridged = 0;
    for (int i = 6; i + 1 < argc; i += 2) if (!strcmp(argv[i], "--org")) three(argv[i + 1], O); else if (!strcmp(argv[i], "--dim")) three(argv[i + 1], D); else if (!strcmp(argv[i], "--sense")) SN = atoi(argv[i + 1]); else if (!strcmp(argv[i], "--followed")) onlyf = atoi(argv[i + 1]) != 0; else if (!strcmp(argv[i], "--leave")) {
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
                #define TIE(JOIN, pp, tt, o) do { const double e0 = pt[i][0] - (pp)[0], e1 = pt[i][1] - (pp)[1], e2 = pt[i][2] - (pp)[2]; if (e0 * e0 + e1 * e1 + e2 * e2 < NEAR * NEAR) { const int k = (int)lrintf(((tt) - th[i]) / (float)(2 * M_PI)); if (JOIN) { if (nj == cj) { cj = cj ? 2 * cj : 1 << 20; if (!(J = realloc(J, sizeof *J * (size_t)cj))) die("no memory", ""); } J[nj++] = (step){o, me, k}; } else odd += tie(o, me, k); } else cutn++; } while (0)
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
    if (alone) {
        const size_t rest = nk % KB || !nk ? (size_t)(nk % KB) : KB; if (fwrite(K, sizeof *K, rest, no) != rest) die("disk full?", np);
        int *id = xm(4 * (size_t)NN_), nc = 0; for (int64_t at_ = 0; at_ < nk; at_ += KB) {   /* the pieces are whole only now */
            const size_t n = (size_t)(nk - at_ < KB ? nk - at_ : KB); const int64_t o = 32 + at_ * (int64_t)sizeof *K; fseeko(no, o, SEEK_SET); if (fread(K, sizeof *K, n, no) != n) die("cannot read back", np);
            for (size_t i = 0; i < n; i++) { const int me = K[i].comp, q = top(me); if (!id[q]) id[q] = ++nc; K[i].comp = id[q] - 1, K[i].m = SN * MM[me]; }
            fseeko(no, o, SEEK_SET); if (fwrite(K, sizeof *K, n, no) != n) die("disk full?", np);
        }
        vedge *E = xm(sizeof *E * (size_t)(nj + 1)); int64_t ne = 0, m = 0; for (int64_t i = 0; i < nj; i++) { const int a = top(J[i].a), b = top(J[i].b); if (a != b && id[a] && id[b]) E[ne++] = (vedge){id[a] - 1, id[b] - 1, SN * (MM[J[i].a] + J[i].k - MM[J[i].b]), 1}; }
        qsort(E, (size_t)ne, sizeof *E, cmpe); for (int64_t i = 0; i < ne; i++) if (m && E[m - 1].a == E[i].a && E[m - 1].b == E[i].b && E[m - 1].k == E[i].k) E[m - 1].w += E[i].w; else E[m++] = E[i];
        const int64_t h4[4] = {nk, nc, m, H}; fseeko(no, 32 + nk * (int64_t)sizeof *K, SEEK_SET); fwrite(E, sizeof *E, (size_t)m, no); fseeko(no, 0, SEEK_SET); fwrite(h4, 8, 4, no); if (fclose(no)) die("disk full?", np);
        printf("strip: pairs of neighbours of which one or both are drawn, not followed: %.4f a node%s\n", (double)bridged / (double)nodes, onlyf ? ", none of them a tie" : ""); printf("strip alone: %lld x %lld nodes; ties that do not close %.6f a node; in the slab %lld nodes in %d pieces, %lld ties between pieces: %s\n", (long long)H, (long long)W, (double)odd / (double)nodes, (long long)nk, nc, (long long)m, np); return 0;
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
   uw given NODES DIR TABLE OUT --umb FILE [--sense -1] [--scale 1] [--slack 5] [--room 3]
   between uw strip (.. - OUT) and uw pair (.. - OUT). NODES: the strip alone (NODES.nodes), - for no strip at all. DIR: patches, a tifxyz folder each. TABLE (- for none): a line a patch: NAME, then `abs N`, or `rel GROUP K`, or nothing, then maybe z y x: the point the number belongs to (else the patch's
   first point, row by row). N is the winding's whole number there: winding = N + SENSE a / 2 pi, a the angle about the centre line (-pi .. pi, cut behind it); K: as far the patches of a group lie apart. Along a patch the number runs on by itself. --scale: voxels of the strip's level per voxel of the patches'.
   Exact by the way it is put, not by weight: all patches with an absolute number are ONE unknown of the solve (the number 0, taken off at the end), each group is one, each patch without a number one. What the patches say of one another is a rule no weight can break (HARD): under --slack voxels apart two of them
   may be the same sheet, further apart the outer one has the higher number, and for every turn between them there must be --room voxels. Rules that cannot all be met, in one patch, between two or round a chain of them, stop the run, with names and places.
   Of the strip, the nodes that lie on a patch (within .35 of the sheets' distance, 2 to 6 voxels) are taken out: the patch lies there now. What they said of the turn stays as a tie, one a node, and may be overruled.
   OUT.nodes: strip and patches, for uw pair, uw quick, uw loop, uw slab as before (its first line's fourth number holds, over the rows, where the patches' unknowns begin); OUT.given: a line a part, for uw cut's report; OUT.on: what the strip said on each: int32 part, piece, number asked for, nodes. */
#include "uwgiven.h"
typedef struct { int a, b, v, n; uint8_t hi, room; float d; float p[3]; } says;   /* parts a < b: number of b less that of a is v or more (hi 0), v or less (1); n: places that say so, d apart, one of them p */
static int GS; static _Atomic int *OWNG; static const gnode *GN; static int GBASE; static float SLACK = 5, ROOM = 3; static says *SY; static int64_t SYN, SYC; static pthread_mutex_t SYM = PTHREAD_MUTEX_INITIALIZER; static _Atomic uint64_t *ONP; static _Atomic int64_t CROSS;
static int saysby(const void *x, const void *y) { const says *a = x, *b = y; if (a->a != b->a) return a->a < b->a ? -1 : 1; if (a->b != b->b) return a->b < b->b ? -1 : 1; if (a->hi != b->hi) return a->hi < b->hi ? -1 : 1; if (a->v != b->v) return a->v < b->v ? -1 : 1; if (a->room != b->room) return a->room - b->room; for (int k = 0; k < 3; k++) if (a->p[k] != b->p[k]) return a->p[k] < b->p[k] ? -1 : 1; return (a->d > b->d) - (a->d < b->d); }
static void say(const says *s, int64_t n) { if (!n) return; pthread_mutex_lock(&SYM); if (SYN + n > SYC) { SYC = 2 * (SYN + n); if (!(SY = realloc(SY, sizeof *SY * (size_t)SYC))) die("no memory", ""); } memcpy(SY + SYN, s, sizeof *s * (size_t)n), SYN += n; pthread_mutex_unlock(&SYM); }
static void cols_(void) { free(PCOL), PMAXC = PK ? PN[PK - 1].c : -1, PCOL = xm(8 * (size_t)(PMAXC + 3)); for (int64_t i = 0; i < PK; i++) PCOL[PN[i].c + 1]++; for (int c = 0; c <= PMAXC; c++) PCOL[c + 1] += PCOL[c]; PCOL[PMAXC + 2] = PCOL[PMAXC + 1]; }
static void gown_(int64_t b, void *v)
{
    (void)v; for (int64_t i = b * 4096; i < (b + 1) * 4096 && i < PK; i++) { const quad Q = square(i); if (!Q.ok) continue; _Atomic int *g = i < GS ? (_Atomic int *)OWN_ : OWNG; for (int s = 0; s < SUB * SUB; s++) { float p[3]; spot(&Q, s, p); const int64_t c = cellof(p); if (c < 0) continue; const int me = (int)(i * SUB * SUB + s + 1); int w = atomic_load_explicit(g + c, memory_order_relaxed); while (me > w && !atomic_compare_exchange_weak_explicit(g + c, &w, me, memory_order_relaxed, memory_order_relaxed)); } }
}
static inline int partof(int64_t i) { return PN[i].comp - GBASE; }   /* (while patches are looked at, a node's piece is its part) */
/* what one patch says of another place of a patch at x, d voxels outwards of p: parts and windings (their unknown numbers left out) */
static says two(int a, double wa, int b, double wb, float d, const float p[3], bool hi)
{
    if (d < 0) { const int t = a; a = b, b = t; const double w = wa; wa = wb, wb = w; d = -d; }   /* b lies further out */
    const bool room = hi; const int s = (int)lrint(wb - wa); int v = hi ? (int)floorf(d / ROOM) - s : (d > SLACK) - s; if (a > b) { const int t = a; a = b, b = t; v = -v, hi = !hi; } return (says){a, b, v, 1, hi, room, d, {p[0], p[1], p[2]}};
}
static void meet_(int64_t b, void *v)
{
    (void)v; says S[512]; int ns = 0;
    #define SAY(x) do { if (ns > 500) say(S, ns), ns = 0; S[ns++] = (x); } while (0)
    #define FARG(k) (partof(k - PN) != partof(i) || abs((k)->c - PN[i].c) + abs((k)->r - PN[i].r) > 2)
    for (int64_t i = b * 256; i < (b + 1) * 256 && i < PK; i++) {
        if (i < GS) continue; const quad Q = square(i); if (!Q.ok) continue; const int me = partof(i); float p[3]; const snode *o = spot(&Q, SUB * SUB / 2, p); const bool core = PN[i].p[0] >= CORE[0] && PN[i].p[0] < CORE[1]; const double w0 = windat(o, p);
        if (core) {
            for (int s = 0; s < SUB * SUB; s++) {   /* places shared with another patch */
                const snode *a = spot(&Q, s, p); const int64_t c = cellof(p); if (c < 0) continue; const int g = OWNG[c]; const int64_t j = (g - 1) / (SUB * SUB); if (!g || j == i) continue; const quad R = square(j); float x[3]; const snode *k = spot(&R, (g - 1) % (SUB * SUB), x); if (!FARG(k)) continue; const float al = R.n[0] * Q.n[0] + R.n[1] * Q.n[1] + R.n[2] * Q.n[2], d = (x[0] - p[0]) * Q.n[0] + (x[1] - p[1]) * Q.n[1] + (x[2] - p[2]) * Q.n[2];
                if (fabsf(al) < .5f) { const int t = partof(k - PN); atomic_fetch_add(&CROSS, 1); SAY(((says){me < t ? me : t, me < t ? t : me, INT32_MIN, 1, 0, 0, d, {p[0], p[1], p[2]}})); continue; } if (al < 0) continue; const double wa = windat(a, p), wb = windat(k, x); SAY(two(me, wa, partof(k - PN), wb, d, p, true)); SAY(two(me, wa, partof(k - PN), wb, d, p, false));
            }
            spot(&Q, SUB * SUB / 2, p); for (float t = 1; t < FAR; t += 1) {   /* the next patch outwards */
                const float q[3] = {p[0] + t * Q.n[0], p[1] + t * Q.n[1], p[2] + t * Q.n[2]}; const int64_t c = cellof(q); if (c < 0) break; const int g = OWNG[c]; if (!g) continue; const quad R = square((g - 1) / (SUB * SUB)); float x[3]; const snode *k = spot(&R, (g - 1) % (SUB * SUB), x); if (!FARG(k) || R.n[0] * Q.n[0] + R.n[1] * Q.n[1] + R.n[2] * Q.n[2] < .5f) continue;
                const float d = (x[0] - p[0]) * Q.n[0] + (x[1] - p[1]) * Q.n[1] + (x[2] - p[2]) * Q.n[2]; if (d < 1) continue; const double wb = windat(k, x); SAY(two(me, w0, partof(k - PN), wb, d, p, true)); SAY(two(me, w0, partof(k - PN), wb, d, p, false)); break;
            }
        }
        if (!OWN_) continue; float hit[2 * FAR]; int nh = 0;   /* how far apart the strip's sheets lie here */
        spot(&Q, SUB * SUB / 2, p); for (float t = -FAR + 1; t < FAR; t += 1) { const float q[3] = {p[0] + t * Q.n[0], p[1] + t * Q.n[1], p[2] + t * Q.n[2]}; const int64_t c = cellof(q); const int g = c < 0 ? 0 : OWN_[c]; if (!g) continue; const quad R = square((g - 1) / (SUB * SUB)); float x[3]; spot(&R, (g - 1) % (SUB * SUB), x); if (R.n[0] * Q.n[0] + R.n[1] * Q.n[1] + R.n[2] * Q.n[2] < .5f) continue; const float d = (x[0] - p[0]) * Q.n[0] + (x[1] - p[1]) * Q.n[1] + (x[2] - p[2]) * Q.n[2]; if (!nh || d > hit[nh - 1] + 3) hit[nh++] = d; }
        int near = 0; for (int k = 1; k < nh; k++) if (fabsf(hit[k]) < fabsf(hit[near])) near = k; float gap = 1e9f; if (nh && near) gap = hit[near] - hit[near - 1]; if (nh && near + 1 < nh && hit[near + 1] - hit[near] < gap) gap = hit[near + 1] - hit[near]; const float on = gap > 1e8f ? 4 : fminf(6, fmaxf(2, .35f * gap));
        for (int s = 0; s < SUB * SUB && nh; s++) { const snode *a = spot(&Q, s, p); const double wa = windat(a, p); int last = 0; for (float t = -7; t <= 7; t += 1) {
            const float q[3] = {p[0] + t * Q.n[0], p[1] + t * Q.n[1], p[2] + t * Q.n[2]}; const int64_t c = cellof(q); const int g = c < 0 ? 0 : OWN_[c]; if (!g || g == last) continue; last = g; const quad R = square((g - 1) / (SUB * SUB)); float x[3]; const snode *k = spot(&R, (g - 1) % (SUB * SUB), x); const float al = R.n[0] * Q.n[0] + R.n[1] * Q.n[1] + R.n[2] * Q.n[2], d = (x[0] - p[0]) * Q.n[0] + (x[1] - p[1]) * Q.n[1] + (x[2] - p[2]) * Q.n[2]; if (fabsf(d) > (al < .5f ? 2 : on)) continue;
            const int ask = al < .5f ? -(1 << 17) : (int)lrint(windat(k, x) - wa); uint64_t m = (uint64_t)(fabsf(d) * 1000) << 48 | (uint64_t)me << 18 | (uint64_t)(ask + (1 << 17)), was = atomic_load_explicit(ONP + (k - PN), memory_order_relaxed); while (m < was && !atomic_compare_exchange_weak_explicit(ONP + (k - PN), &was, m, memory_order_relaxed, memory_order_relaxed)); } }
    }
    say(S, ns);
}
typedef struct { int part, comp, k, n; } onsay; static int byon(const void *x, const void *y) { const onsay *a = x, *b = y; return a->part != b->part ? (a->part < b->part ? -1 : 1) : a->comp != b->comp ? (a->comp < b->comp ? -1 : 1) : (a->k > b->k) - (a->k < b->k); }
static const char *pname(const gpart *g, char *s) { if (g->parts > 1) snprintf(s, 260, "%s (part %d)", g->name, g->part + 1); else snprintf(s, 260, "%s", g->name); return s; }
int cmd_given(int argc, char **argv);
int cmd_given(int argc, char **argv)
{
    const char *um = nullptr; double scale = 1; for (int i = 6; i + 1 < argc; i += 2) { const char *k = argv[i], *w = argv[i + 1]; if (!strcmp(k, "--umb")) umb(w), um = w; else if (!strcmp(k, "--sense")) SN = atoi(w); else if (!strcmp(k, "--scale")) scale = atof(w); else if (!strcmp(k, "--slack")) SLACK = strtof(w, nullptr); else if (!strcmp(k, "--room")) ROOM = strtof(w, nullptr); else die("what is", k); }
    if (argc < 6 || !um || !(scale > 0) || !(ROOM > 0) || SN * SN != 1) return fprintf(stderr, "usage: uw given NODES|- DIR TABLE|- OUT --umb FILE [--sense -1] [--scale 1] [--slack 5] [--room 3] (uwvol.c)\n"), 2;
    int64_t h[4] = {0}; vedge *T = nullptr; const bool strip = strcmp(argv[2], "-"); int maxc = -1;
    if (strip) { snprintf(NF, sizeof NF, "%s.nodes", argv[2]); FILE *f = fopen(NF, "rb"); if (!f || fread(h, 8, 4, f) != 4) die("cannot read", NF); if (h[3] >> 32) die("holds given patches already:", NF); T = xm(sizeof *T * (size_t)(h[2] + 1)); fseeko(f, 32 + h[0] * (int64_t)sizeof(snode), SEEK_SET); if (fread(T, sizeof *T, (size_t)h[2], f) != (size_t)h[2]) die("short:", NF); snode l; fseeko(f, 32 + (h[0] - 1) * (int64_t)sizeof(snode), SEEK_SET); if (fread(&l, sizeof l, 1, f) != 1) die("short:", NF); maxc = l.c; fclose(f); }
    PALL = h[0]; const int nc = (int)h[1]; GBASE = nc; PSG = 1; if (strip) { FILE *f = fopen(NF, "rb"); snode k; fseeko(f, 32 + h[0] / 2 * (int64_t)sizeof k, SEEK_SET); if (!f || fread(&k, sizeof k, 1, f) != 1) die("short:", NF); fclose(f); D[0] = 372, O[0] = (int64_t)k.p[0] - 372; pick(), out_(); }   /* which side of the strip's squares is out: the patches are laid the same way round */
    gnode *N; gpart *Q; int np, bad; const int64_t n = uw_patches(argv[3], argv[4], scale, SN, (int)PSG, mid, maxc + 3, &N, &Q, &np, &bad); if (n > INT32_MAX / 2 || np >= 1 << 30) die("too many patches", "");
    float zlo = 1e30f, zhi = -1e30f; for (int64_t i = 0; i < n; i++) zlo = fminf(zlo, N[i].p[0]), zhi = fmaxf(zhi, N[i].p[0]);
    const int64_t z0 = (int64_t)floorf(zlo / 2) * 2 - 64, rows = strip ? h[3] : 0; uint8_t *gone = xm(strip ? (size_t)((int64_t)(maxc + 1) * rows / 8 + 1) : 1); onsay *A = nullptr; int64_t na = 0, ca = 0, took = 0;
    for (int64_t z = z0; z < (int64_t)zhi + 1; z += 616) {
        D[0] = 372, O[0] = z; float lo[2] = {1e30f, 1e30f}, hi[2] = {-1e30f, -1e30f}; int64_t m = 0; const float a = (float)z, e = (float)(z + 744); for (int64_t i = 0; i < n; i++) if (N[i].p[0] >= a && N[i].p[0] < e) { m++; for (int k = 0; k < 2; k++) lo[k] = fminf(lo[k], N[i].p[1 + k]), hi[k] = fmaxf(hi[k], N[i].p[1 + k]); } if (!m) continue;
        for (int k = 0; k < 2; k++) O[1 + k] = (int64_t)floorf(lo[k] / 2) * 2 - 64, D[1 + k] = ((int64_t)ceilf(hi[k]) + 66 - O[1 + k]) / 2;
        if (strip) { pick(); int64_t k = 0; for (int64_t i = 0; i < PK; i++) if (PN[i].p[1] >= (float)O[1] && PN[i].p[1] < (float)(O[1] + 2 * D[1]) && PN[i].p[2] >= (float)O[2] && PN[i].p[2] < (float)(O[2] + 2 * D[2])) PN[k++] = PN[i]; PK = k; } else free(PN), PN = nullptr, PK = 0;
        if (PK + m >= INT32_MAX / (SUB * SUB)) die("too many nodes in one window", ""); if (!(PN = realloc(PN, sizeof *PN * (size_t)(PK + m + 1)))) die("no memory", ""); GS = (int)PK; for (int64_t i = 0; i < n; i++) if (N[i].p[0] >= a && N[i].p[0] < e) PN[PK++] = (snode){{N[i].p[0], N[i].p[1], N[i].p[2]}, N[i].th, nc + N[i].part, N[i].m, N[i].c, N[i].r}; cols_();
        const size_t M = (size_t)(D[0] * D[1] * D[2]); free(OWN_), OWN_ = strip ? xm(4 * M) : nullptr, OWNG = xm(4 * M), ONP = xm(8 * (size_t)GS + 8); for (int i = 0; i < GS; i++) ONP[i] = UINT64_MAX; CORE[0] = z == z0 ? -1e9f : a + 64, CORE[1] = a + 616 + 64;
        uw_par_for((PK + 4095) / 4096, gown_, nullptr), uw_par_for((PK + 255) / 256, meet_, nullptr);
        for (int i = 0; i < GS; i++) if (ONP[i] != UINT64_MAX && PN[i].p[0] >= CORE[0] && PN[i].p[0] < CORE[1]) { const int64_t b = (int64_t)PN[i].c * rows + PN[i].r; gone[b >> 3] |= (uint8_t)(1 << (b & 7)), took++; const int ask = (int)(ONP[i] & ((1 << 18) - 1)) - (1 << 17); if (ask == -(1 << 17)) continue; if (na == ca && !(A = realloc(A, sizeof *A * (size_t)(ca = ca ? 2 * ca : 1 << 16)))) die("no memory", ""); A[na++] = (onsay){(int)(ONP[i] >> 18 & ((1 << 30) - 1)), PN[i].comp, ask, 1}; }
        free((void *)OWNG), free((void *)ONP), OWNG = nullptr;
    }
    free(OWN_), OWN_ = nullptr; qsort(A, (size_t)na, sizeof *A, byon); int64_t u = 0; for (int64_t i = 0; i < na; i++) if (u && !byon(A + u - 1, A + i)) A[u - 1].n++; else A[u++] = A[i]; na = u;
    /* the bodies: unknowns of the solve. off: a part's number less its body's */
    int *body = xm(4 * (size_t)np), *off = xm(4 * (size_t)np), nb = 0; bool abs_ = false; for (int i = 0; i < np; i++) abs_ |= Q[i].how == 1; nb = abs_;
    for (int i = 0; i < np; i++) { if (Q[i].how == 1) { body[i] = 0, off[i] = Q[i].num; continue; } body[i] = -1; if (Q[i].how == 2) { off[i] = Q[i].num; for (int j = 0; j < i; j++) if (Q[j].how == 2 && !strcmp(Q[j].group, Q[i].group)) { body[i] = body[j]; break; } } if (body[i] < 0) body[i] = nb++; }
    /* what the places say, one line for each pair of parts, side and number; then the bounds that four places or more stand behind */
    enum { MINP = 4 }; qsort(SY, (size_t)SYN, sizeof *SY, saysby); u = 0; for (int64_t i = 0; i < SYN; i++) { says *t = u ? SY + u - 1 : nullptr; if (t && t->a == SY[i].a && t->b == SY[i].b && t->hi == SY[i].hi && t->v == SY[i].v) t->n++; else SY[u++] = SY[i]; } SYN = u;
    typedef struct { int a, b, lo, hi; const says *l, *h; } bound; bound *B = xm(sizeof *B * (size_t)(SYN + 1)); int64_t nB = 0, few = 0; char s1[260], s2[260], s3[260];
    for (int64_t i = 0; i < SYN;) {
        int64_t j = i; while (j < SYN && SY[j].a == SY[i].a && SY[j].b == SY[i].b) j++; bound b = {SY[i].a, SY[i].b, INT32_MIN, INT32_MAX, nullptr, nullptr}; int sum = 0;
        for (int64_t k = j - 1; k >= i; k--) if (!SY[k].hi && SY[k].v != INT32_MIN) { sum += SY[k].n; if (sum >= MINP) { b.lo = SY[k].v, b.l = SY + k; break; } } sum = 0; for (int64_t k = i; k < j; k++) if (SY[k].hi) { sum += SY[k].n; if (sum >= MINP) { b.hi = SY[k].v, b.h = SY + k; break; } }
        for (int64_t k = i; k < j; k++) if (SY[k].v != INT32_MIN && (SY[k].hi ? SY[k].v < b.hi : SY[k].v > b.lo)) few += SY[k].n;
        const gpart *pa = Q + b.a, *pb = Q + b.b; pname(pa, s1), pname(pb, s2); if (SY[i].v == INT32_MIN && SY[i].n >= MINP) { bad++; fprintf(stderr, "uw given: CONTRADICTION: %s %s%s at z y x %.1f %.1f %.1f (%d places)\n", s1, b.a == b.b ? "crosses itself" : "crosses ", b.a == b.b ? "" : s2, SY[i].p[0], SY[i].p[1], SY[i].p[2], SY[i].n); i = j; continue; }
        if (body[b.a] == body[b.b]) {   /* their numbers are known against each other */
            const int d = off[b.b] - off[b.a]; for (int s = 0; s < 2; s++) {
                const says *t = s ? b.h : b.l; const int e = !t ? 0 : s ? d - b.hi : b.lo - d; if (e <= 0) continue; bad++; char w[200];   /* e: turns too few or too many between the inner and the outer sheet */
                if (t->room ? t->d < ROOM : t->d < ROOM && t->d <= SLACK) snprintf(w, sizeof w, "two numbers at one place, %d apart", e); else if (t->room) snprintf(w, sizeof w, "no room for the turns between them: %.1f voxels, and %d turns more than %.1f voxels each allow", t->d, e, ROOM);
                else if (t->d > SLACK && e == 1) snprintf(w, sizeof w, "one number for two sheets %.1f voxels apart", t->d); else snprintf(w, sizeof w, "%.1f voxels apart, and the inner sheet has the higher number, by %d", t->d, t->d > SLACK ? e - 1 : e);
                fprintf(stderr, "uw given: CONTRADICTION: %s%s%s: %s, at z y x %.1f %.1f %.1f (%d places)\n", s1, b.a == b.b ? " with itself" : " and ", b.a == b.b ? "" : s2, w, t->p[0], t->p[1], t->p[2], t->n);
            }
        } else if (b.l && b.h && b.lo > b.hi) { bad++; fprintf(stderr, "uw given: CONTRADICTION: %s and %s cross or lie on different sheets of each other: no two numbers fit both z y x %.1f %.1f %.1f (%.1f voxels apart) and %.1f %.1f %.1f (%.1f voxels apart)\n", s1, s2, b.l->p[0], b.l->p[1], b.l->p[2], b.l->d, b.h->p[0], b.h->p[1], b.h->p[2], b.h->d); }
        else B[nB++] = b;
        i = j;
    }
    if (few) printf("uw given: %lld places say more than these bounds, but fewer than %d of a kind: rims and noise, not counted\n", (long long)few, MINP);
    /* chains: numbers that meet all bounds between bodies, by raising what is too low; a ring that raises itself is a contradiction */
    int *num = xm(4 * (size_t)nb), *from = xm(4 * (size_t)nb); for (int i = 0; i < nb; i++) from[i] = -1;
    #define EACHB(...) for (int64_t e = 0; e < 2 * nB; e++) { const bound *b = B + e / 2; const bool H = e & 1; if (H ? !b->h : !b->l) continue; const int x = H ? body[b->b] : body[b->a], y = H ? body[b->a] : body[b->b], k = H ? off[b->b] - off[b->a] - b->hi : b->lo + off[b->a] - off[b->b]; __VA_ARGS__ }   /* number of y less that of x is k or more */
    if (!bad) { int last = -1; for (int r = 0; r <= nb; r++) { last = -1; EACHB(if (num[y] < num[x] + k) num[y] = num[x] + k, from[y] = (int)e, last = y;) if (last < 0) break; }
        if (last >= 0) { bad++; for (int i = 0; i < nb; i++) { const int e = from[last]; last = body[e & 1 ? B[e / 2].b : B[e / 2].a]; } fprintf(stderr, "uw given: CONTRADICTION round a chain of patches, no numbers fit all of it:\n"); int y = last; do { const int e = from[y]; const bound *b = B + e / 2; const says *t = e & 1 ? b->h : b->l; fprintf(stderr, "uw given:   %s and %s, %.1f voxels apart at z y x %.1f %.1f %.1f\n", pname(Q + b->a, s1), pname(Q + b->b, s3), t->d, t->p[0], t->p[1], t->p[2]); y = body[e & 1 ? b->b : b->a]; } while (y != last); } }
    if (bad) { fprintf(stderr, "uw given: %d contradictions among the given patches; nothing was solved, nothing written\n", bad); return 1; }
    /* the file: the strip less what lies on patches, the patches, all ties */
    char p[900]; snprintf(p, sizeof p, "%s.nodes", argv[5]); if (strip && !strcmp(p, NF)) die("would overwrite the strip:", p); FILE *o = uw_new(p, "wb"); fwrite((int64_t[4]){0}, 8, 4, o); int64_t nk = 0;
    if (strip) { FILE *f = fopen(NF, "rb"); if (!f) die("cannot read", NF); fseeko(f, 32, SEEK_SET); snode *K = xm(sizeof *K * PB); for (int64_t i = 0; i < PALL; i += PB) { const size_t m = (size_t)(PALL - i < PB ? PALL - i : PB); if (fread(K, sizeof *K, m, f) != m) die("short:", NF); size_t k = 0; for (size_t j = 0; j < m; j++) { const int64_t b = (int64_t)K[j].c * rows + K[j].r; if (!(gone[b >> 3] >> (b & 7) & 1)) K[k++] = K[j]; } fwrite(K, sizeof *K, k, o), nk += (int64_t)k; } fclose(f), free(K); }
    for (int64_t i = 0; i < n; i++) { const snode k = {{N[i].p[0], N[i].p[1], N[i].p[2]}, N[i].th, nc + body[N[i].part], N[i].m + off[N[i].part], N[i].c, N[i].r}; fwrite(&k, sizeof k, 1, o); }
    int64_t m = 0; if (h[2]) fwrite(T, sizeof *T, (size_t)h[2], o), m = h[2]; for (int64_t i = 0; i < na; i++) { const vedge e = {A[i].comp, nc + body[A[i].part], A[i].k - off[A[i].part], (float)A[i].n}; fwrite(&e, sizeof e, 1, o), m++; } EACHB(if (x != y) { const vedge q = {nc + x, nc + y, k, -HARD}; fwrite(&q, sizeof q, 1, o), m++; })
    int maxr = (int)rows; for (int64_t i = 0; i < n; i++) if (N[i].r >= maxr) maxr = N[i].r + 1; const int64_t h4[4] = {nk + n, nc + nb, m, (int64_t)maxr | (int64_t)(nc + 1) << 32 | (abs_ ? (int64_t)1 << 62 : 0)}; fseeko(o, 0, SEEK_SET), fwrite(h4, 8, 4, o), uw_end(o, p);
    snprintf(p, sizeof p, "%s.on", argv[5]), o = uw_new(p, "wb"), fwrite(A, sizeof *A, (size_t)na, o), uw_end(o, p);
    int64_t *onn = xm(16 * (size_t)np); for (int64_t i = 0; i < na; i++) onn[2 * A[i].part] += A[i].n; snprintf(p, sizeof p, "%s.given", argv[5]), o = uw_new(p, "wb"); fprintf(o, "part\tname\tpiece\tpieces\tnumber\tgroup\tasked\tunknown\toffset\tz\ty\tx\tfirst\tpast\toff_own_points\toutwards\tstrip_nodes\n");
    for (int i = 0; i < np; i++) { const gpart *g = Q + i; const float *q = N[g->at].p; static const char *W3[3] = {"none", "abs", "rel"}; fprintf(o, "%d\t%s\t%d\t%d\t%s\t%s\t%d\t%d\t%d\t%.2f\t%.2f\t%.2f\t%lld\t%lld\t%.3f\t%.3f\t%lld\n", i, g->name, g->part + 1, g->parts, W3[g->how], g->how == 2 ? g->group : "-", g->num, nc + body[i], off[i], q[0], q[1], q[2], (long long)(nk + g->a), (long long)(nk + g->b), g->dev, g->out, (long long)onn[2 * i]); if (g->out < .7f) printf("uw given: %s: only %.2f of its squares face outwards: folded, or near the centre line\n", pname(g, s1), g->out); }
    uw_end(o, p); printf("uw given: %d unknown numbers for the patches%s; %lld nodes of the strip lie on them and are taken out (%.5f of all), %lld bounds between patches: %s.nodes\n", nb, abs_ ? ", the first the absolute zero" : "", (long long)took, strip ? (double)took / (double)PALL : 0., (long long)nB, argv[5]); return 0;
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
static int64_t *FC_, FQN, FQC; static int *FP, *FR, *FD_, *FTS, *FQ_; static uint8_t *FT; static int64_t *FU; static int FTIME;   /* arcs' room, parents (an arc of its own; -1 none, -2 the terminal), an arc's back arc's place in its node, how far from the root, when that was known, the queue; tree: 1 up, 2 stays; what a terminal still gives or takes */
static void fpush(int i) { if (FT[i] & 4) return; FT[i] |= 4; FQ_[(FQC + FQN++) % (QL->n + 1)] = i; }
static int64_t fback(int64_t j) { return QL->at[QL->to[j]] + FR[j]; }
static double fbest(qlev *l, int s)   /* moves the best set of pieces by s; the cost it saves */
{
    const double U = 1024; const int64_t n = l->n, na = l->at[n]; memset(FC_, 0, 8 * (size_t)na), memset(FU, 0, 8 * (size_t)n), memset(FT, 0, (size_t)n), memset(FTS, 0, 4 * (size_t)n), memset(FD_, 0, 4 * (size_t)n); FQN = FQC = 0, FTIME = 0; int64_t base = 0, flow = 0;
    for (int64_t a = 0; a < n; a++) { FP[a] = -1; for (int64_t j = l->at[a]; j < l->at[a + 1]; j++) {   /* each link once, from its a: side 0 has it on both sides, the rules on one each */
        const int b = l->to[j]; if (l->side[j] == 1 || (l->side[j] == 0 && fback(j) < j)) continue; const int d = l->c[b] - l->c[a]; const float w = l->side[j] ? -l->w[j] : l->w[j]; const double f = lcost(w, l->k[j], d); int64_t p = llrint(U * (lcost(w, l->k[j], d + s) - f)), q = llrint(U * (lcost(w, l->k[j], d - s) - f)); const int64_t r = fback(j);   /* p: only b goes, q: only a */
        if (p < 0) FU[b] -= p, FU[a] += p, q += p, p = 0; else if (q < 0) FU[a] -= q, FU[b] += q, p += q, q = 0; FC_[j] += q > 0 ? q : 0, FC_[r] += p > 0 ? p : 0;
    } }
    for (int64_t i = 0; i < n; i++) if (FU[i]) { FT[i] = FU[i] > 0 ? 1 : 2, FP[i] = -2, FD_[i] = 1, fpush((int)i); if (FU[i] > 0) base += FU[i]; }
    int *orph = xm(4 * (size_t)n + 4); int64_t no = 0; while (FQN) {
        const int i = FQ_[FQC]; if (FP[i] == -1) { FT[i] &= 3, FQC = (FQC + 1) % (n + 1), FQN--; continue; } const int t = FT[i] & 3; int64_t mid = -1;
        for (int64_t j = l->at[i]; j < l->at[i + 1]; j++) {
            const int64_t r = fback(j); if ((t == 1 ? FC_[j] : FC_[r]) <= 0) continue; const int b = l->to[j]; if (FP[b] == -1) FT[b] = (uint8_t)((FT[b] & 4) | t), FP[b] = (int)(r - l->at[b]), FTS[b] = FTS[i], FD_[b] = FD_[i] + 1, fpush(b); else if ((FT[b] & 3) != t) { mid = t == 1 ? j : r; break; } else if (FTS[b] <= FTS[i] && FD_[b] > FD_[i] + 1 && FP[b] >= 0) FP[b] = (int)(r - l->at[b]), FTS[b] = FTS[i], FD_[b] = FD_[i] + 1;
        }
        if (mid < 0) { FT[i] &= 3, FQC = (FQC + 1) % (n + 1), FQN--; continue; }
        FTIME++; const int b = l->to[mid], a = l->to[fback(mid)]; int64_t f = FC_[mid]; int x = a; for (; FP[x] != -2; x = l->to[l->at[x] + FP[x]]) { const int64_t r = fback(l->at[x] + FP[x]); if (FC_[r] < f) f = FC_[r]; } if (FU[x] < f) f = FU[x]; for (x = b; FP[x] != -2; x = l->to[l->at[x] + FP[x]]) if (FC_[l->at[x] + FP[x]] < f) f = FC_[l->at[x] + FP[x]]; if (-FU[x] < f) f = -FU[x];
        FC_[mid] -= f, FC_[fback(mid)] += f, flow += f; no = 0; for (x = a; FP[x] != -2;) { const int64_t j = l->at[x] + FP[x], r = fback(j); const int up = l->to[j]; FC_[r] -= f, FC_[j] += f; if (!FC_[r]) FP[x] = -3, orph[no++] = x; x = up; } FU[x] -= f; if (!FU[x]) FP[x] = -3, orph[no++] = x;
        for (x = b; FP[x] != -2;) { const int64_t j = l->at[x] + FP[x], r = fback(j); const int up = l->to[j]; FC_[j] -= f, FC_[r] += f; if (!FC_[j]) FP[x] = -3, orph[no++] = x; x = up; } FU[x] += f; if (!FU[x]) FP[x] = -3, orph[no++] = x;
        while (no) {   /* pieces cut off from their root look for another way to it; without one they are free, and those that hung on them look in turn */
            x = orph[--no]; const int tx = FT[x] & 3; int64_t bj = -1; int bd = INT32_MAX; for (int64_t j = l->at[x]; j < l->at[x + 1]; j++) { const int y = l->to[j]; if (FP[y] == -1 || (FT[y] & 3) != tx || (tx == 1 ? FC_[fback(j)] : FC_[j]) <= 0) continue; int d = 0, z = y; bool root = true; for (;; z = l->to[l->at[z] + FP[z]]) { if (FTS[z] == FTIME) { d += FD_[z]; break; } if (FP[z] < 0) { root = FP[z] == -2; if (root) FTS[z] = FTIME, FD_[z] = 1, d++; break; } d++; } if (!root) continue; if (d < bd) bd = d, bj = j; for (z = y; FTS[z] != FTIME; z = l->to[l->at[z] + FP[z]]) FTS[z] = FTIME, FD_[z] = d--; }
            if (bj >= 0) { FP[x] = (int)(bj - l->at[x]), FTS[x] = FTIME, FD_[x] = bd + 1; continue; }
            for (int64_t j = l->at[x]; j < l->at[x + 1]; j++) { const int y = l->to[j]; if (FP[y] == -1 || (FT[y] & 3) != tx) continue; if ((tx == 1 ? FC_[fback(j)] : FC_[j]) > 0) fpush(y); if (FP[y] >= 0 && l->to[l->at[y] + FP[y]] == x) FP[y] = -3, orph[no++] = y; } FP[x] = -1, FT[x] &= 4;
        }
    }
    free(orph); if (flow < base) for (int64_t i = 0; i < n; i++) if (FP[i] != -1 && (FT[i] & 3) == 1) l->c[i] += s; return (double)(base - flow) / U;
}
static double qbest(qlev *l, double tot)
{
    struct timespec a, b; clock_gettime(CLOCK_MONOTONIC, &a); QL = l; qlinks(l); const size_t na = (size_t)l->at[l->n], n = (size_t)l->n; FC_ = xm(8 * na), FR = xm(4 * na), FP = xm(4 * n), FD_ = xm(4 * n), FTS = xm(4 * n), FQ_ = xm(4 * n + 4), FT = xm(n), FU = xm(8 * n);
    int64_t *p = xm(8 * n + 8); memcpy(p, l->at, 8 * n); for (int64_t i = 0; i < l->m; i++) { const vedge *e = l->e + i; const int64_t j = p[e->a]++, r = p[e->b]++; FR[j] = (int)(r - l->at[e->b]), FR[r] = (int)(j - l->at[e->a]); } free(p);   /* (as qlinks lays them) */
    const double c0 = qcost(l); int *was = xm(4 * n); memcpy(was, l->c, 4 * n); int r = 0, still = 0; for (int s = 1; r < 200 && still < 2; r++) { const double g = fbest(l, s); if (g > 0) { still = 0; continue; } still++, s = -s; }
    const double c1 = qcost(l); int64_t hs[65] = {0}, top_ = 0; for (size_t i = 0; i < n; i++) { const int d = l->c[i] - was[i]; hs[d < -32 ? 0 : d > 32 ? 64 : d + 32]++; } for (int i = 0; i < 65; i++) if (hs[i] > top_) top_ = hs[i]; const int64_t mv = (int64_t)n - top_;   /* (against the rest: all by one number is no change) */ clock_gettime(CLOCK_MONOTONIC, &b); printf("uw quick: whole sets at once, %d cuts: off by weight %.4f -> %.4f, %lld patches moved%s; %.1f s\n", r, c0 / tot, c1 / tot, (long long)mv, still < 2 ? " (NOT the best yet)" : ", the best there is", (double)(b.tv_sec - a.tv_sec) + 1e-9 * (double)(b.tv_nsec - a.tv_nsec));
    free(was), free(FC_), free(FR), free(FP), free(FD_), free(FTS), free(FQ_), free(FT), free(FU), free(l->at), free(l->to), free(l->k), free(l->w), free(l->side), l->at = nullptr; return c1;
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
    double tot = 0; for (int64_t i = 0; i < L[0].m; i++) if (!ISHARD(L[0].e[i].w)) tot += fabsf(L[0].e[i].w); if (tot >= .5 * HARD) die("too much weight in all for rules that must hold:", argv[2]); const double c0 = qcost(L); double best = c0; int *keep = xm(4 * (size_t)n); memcpy(keep, L[0].c, 4 * (size_t)n);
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
