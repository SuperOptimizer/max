/* uw cut VOL.wv LINE OUT [--sense -1] [--step 8] [--umm 0] [--given NODES NUMBERS]
   the surfaces of a solved scroll: from a winding volume (uw slab, uw dense) one tifxyz folder a turn, OUT/wNNN: x.tif, y.tif, z.tif (float32, voxels of the volume's level, whole numbers at a voxel's middle, -1: nothing), source.tif (where the winding there comes from: 0 no surface, 1 read, 2 filled, 3 overruled,
   4 by v3's phase, 7 by its own sheet, 255 GIVEN: on a patch of uw given) and meta.json. Turn N is where winding = N + SENSE a / 2 pi, a the angle about LINE (-pi .. pi, cut behind it): the sheet's middle, or the side of the sheet the patches were drawn on.
   Rows: heights --step voxels apart, the same in all turns; columns run outwards along the spiral, so that a turn's last column is the next one's first; about --step voxels apart in the middle of a turn's radii. Of several places on one way out the given one is taken, else the one that its neighbours have.
   Folders are named after N (N less the lowest one, plus 1, if there are any below 0): OUT/turns.tsv. The volume is read layer by layer, twice for a few layers.
   --given: the report on the patches of uw given (NODES.nodes, .given, .on; NUMBERS: uw loop's or uw quick's): OUT/given.tsv, a line a part: its number, how far the volume and the surfaces are from it, how much of the strip that lay on it says another number, and how much of what was read within 4 to 12 voxels of it was
   overruled or falls outwards. A patch round which much has to give way is not where, or not which turn, it was said to be. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include "uwout.h"
#include "uwpar.h"
int64_t uw_layer(const char *vol, int64_t *pl, int64_t h[8], int32_t **w, uint8_t **k);
static _Noreturn void die(const char *a, const char *b) { fprintf(stderr, "uw cut: %s %s\n", a, b), exit(1); }
static void *xm(size_t n) { void *p = calloc(n ? n : 1, 1); if (!p) die("no memory", ""); return uw_got(p, n); }
static double (*UL)[3]; static int UN, SN = -1;
static void mid(double z, double *y, double *x)
{
    int a = 0, b = UN - 1; if (z <= UL[0][0]) { *y = UL[0][1], *x = UL[0][2]; return; } if (z >= UL[b][0]) { *y = UL[b][1], *x = UL[b][2]; return; } while (b - a > 1) { const int m = (a + b) / 2; if (UL[m][0] <= z) a = m; else b = m; }
    const double t = (z - UL[a][0]) / (UL[b][0] - UL[a][0]); *y = UL[a][1] + t * (UL[b][1] - UL[a][1]), *x = UL[a][2] + t * (UL[b][2] - UL[a][2]);
}
typedef struct { const int32_t *w; const uint8_t *k; int64_t ny, nx, oy, ox; } plane;   /* cells; its box's first voxel */
/* the winding between four cells of a plane, less none; false: one of them is outside */
static inline bool read4(const plane *p, double y, double x, double *w, bool *given)
{
    const double v = (y + .5 - (double)p->oy) / 2 - .5, u = (x + .5 - (double)p->ox) / 2 - .5, fv = floor(v), fu = floor(u); const int64_t j = (int64_t)fv, i = (int64_t)fu; if (j < 0 || i < 0 || j + 1 >= p->ny || i + 1 >= p->nx) return false; const int64_t c = j * p->nx + i; const int32_t *q = p->w + c, *r = q + p->nx; if (q[0] == INT32_MIN || q[1] == INT32_MIN || r[0] == INT32_MIN || r[1] == INT32_MIN) return false;
    const double a = u - fu, b = v - fv; *w = ((1 - b) * ((1 - a) * q[0] + a * q[1]) + b * ((1 - a) * r[0] + a * r[1])) / 65536; if (given) *given = !(p->k[c] & 7) && !(p->k[c + 1] & 7) && !(p->k[c + p->nx] & 7) && !(p->k[c + p->nx + 1] & 7); return true;
}
/* turns */
static int K0 = INT32_MAX, K1 = INT32_MIN, *WD; static float **RAD, *RM; static int64_t RZ0, ROWS, STEP; typedef struct { float *p[3]; uint8_t *s; } turn; static turn *TU;   /* turns K0 .. K1; columns; a layer's coarse rays; middling radius; the first row's plane (cells), rows, cells between rows */
enum { RAYS = 1024, FIRSTR = 200, KS = 4096, KOFF = 2048 }; static _Atomic int64_t HR[KS][64];
static int NRAY; typedef struct { plane *P; int64_t z0, first, n, dz; bool count; } fan;   /* rows first, first + dz .. of planes that begin at plane z0 */
/* every whole turn a way out crosses: rad[k]: how far out, 0 never */
static void ray(const plane *P, double z, double a, float *rad)
{
    double cy, cx, w, was = NAN; mid(z, &cy, &cx); const double s = sin(a), c = cos(a), t = SN * a / (2 * M_PI); const double far = 2. * (double)(P->ny + P->nx); bool in = false;
    for (double r = 1; r < far; r += 1) {
        const double y = cy + r * s, x = cx + r * c; if (y < (double)P->oy || x < (double)P->ox || y > (double)(P->oy + 2 * P->ny) || x > (double)(P->ox + 2 * P->nx)) { if (in) break; continue; } in = true; bool g; if (!read4(P, y, x, &w, &g)) { was = NAN; continue; } w -= t;
        if (was == was && w > was) for (int k = (int)floor(was) + 1; k <= (int)floor(w); k++) { const int q = k + KOFF; if (q < 0 || q >= KS) die("a turn's number is over 2,000 away from 0: this volume has no sound numbers", ""); if (rad[q] <= 0 || g) rad[q] = (float)(r - 1 + (k - was) / (w - was)); }
        was = w;
    }
}
static void look_(int64_t i, void *v)
{
    const fan *F = v; float *rad = xm(4 * KS); ray(F->P, 2. * (double)F->z0 + .5, 2 * M_PI * ((double)i + .5) / 256 - M_PI, rad);
    for (int k = 0; k < KS; k++) if (rad[k] > 0) { int b = 0; while (b < 63 && 8 * pow(1.12, b) < rad[k]) b++; atomic_fetch_add(&HR[k][b], 1); } free(rad);
}
/* one row of all turns: rays all round first, then each column's own */
static void row_(int64_t q, void *v)
{
    const fan *F = v; const int64_t pl = F->first + q * STEP, r = (pl - RZ0) / STEP; const plane *P = F->P + (pl - F->z0); const double z = 2. * (double)pl + .5; double cy, cx; mid(z, &cy, &cx); if (r < 0 || r >= ROWS) return;
    float *rad = xm(4 * (size_t)KS * RAYS); for (int i = 0; i < RAYS; i++) ray(P, z, 2 * M_PI * ((double)i + .5) / RAYS - M_PI, rad + (size_t)i * KS);
    for (int k = K0; k <= K1; k++) {
        turn *T = TU + (k - K0); const int W = WD[k - K0]; for (int c = 0; c < W; c++) {
            const double a = SN * (2 * M_PI * c / (W - 1) - M_PI), s = sin(a), e = cos(a), t = k + SN * a / (2 * M_PI), u = (a + M_PI) / (2 * M_PI) * RAYS - .5; const int i = (int)floor(u); float g[2]; for (int j = 0; j < 2; j++) { int h = i + j, kk = k; if (h < 0) h += RAYS, kk = k - SN; if (h >= RAYS) h -= RAYS, kk = k + SN; g[j] = kk + KOFF < 0 || kk + KOFF >= KS ? 0 : rad[(size_t)h * KS + (size_t)(kk + KOFF)]; }   /* (over the cut it is the next turn's) */
            if (g[0] <= 0 && g[1] <= 0) continue; const double lo = fmax(1, (g[0] <= 0 ? g[1] : g[1] <= 0 ? g[0] : fminf(g[0], g[1])) - 12), hi = fmaxf(g[0], g[1]) + 12, aim = g[0] <= 0 ? g[1] : g[1] <= 0 ? g[0] : g[0] + (u - i) * (g[1] - g[0]);
            double w, was = NAN, best = -1; bool bg = false; for (double d = lo; d <= hi; d += 1) { bool gv; if (!read4(P, cy + d * s, cx + d * e, &w, &gv)) { was = NAN; continue; } if (was == was && was < t && w >= t) { const double x = d - 1 + (t - was) / (w - was); if (best < 0 || (gv && !bg) || (gv == bg && fabs(x - aim) < fabs(best - aim))) best = x, bg = gv; } was = w; }
            if (best < 0) continue; const double y = cy + best * s, x = cx + best * e; const size_t o = (size_t)(r * W + c); T->p[0][o] = (float)z, T->p[1][o] = (float)y, T->p[2][o] = (float)x; const int64_t cj = (int64_t)floor((y + .5 - (double)P->oy) / 2), ci = (int64_t)floor((x + .5 - (double)P->ox) / 2); const uint8_t kd = P->k[cj * P->nx + ci] & 7; T->s[o] = bg ? 255 : kd ? kd : 255;
        }
    }
    free(rad);
}
static void wtif(const char *path, const void *v, int64_t w, int64_t h, int bits)   /* plain, one strip */
{
    FILE *f = uw_new(path, "wb"); const uint64_t n = (uint64_t)w * (uint64_t)h * (uint64_t)bits / 8; if (n > 4000000000u) die("too large for a TIFF:", path); const uint32_t nb = (uint32_t)n, pad = nb & 1, ifd = 8 + nb + pad; uint8_t hd[8] = {'I', 'I', 42, 0}; memcpy(hd + 4, &ifd, 4); fwrite(hd, 1, 8, f), fwrite(v, 1, nb, f); if (pad) fputc(0, f);
    struct { uint16_t tag, type; uint32_t cnt, val; } e[] = {{256, 4, 1, (uint32_t)w}, {257, 4, 1, (uint32_t)h}, {258, 3, 1, (uint32_t)bits}, {259, 3, 1, 1}, {262, 3, 1, 1}, {273, 4, 1, 8}, {277, 3, 1, 1}, {278, 4, 1, (uint32_t)h}, {279, 4, 1, nb}, {339, 3, 1, bits == 32 ? 3 : 1}};
    const uint16_t m = sizeof e / sizeof e[0]; const uint32_t z = 0; fwrite(&m, 2, 1, f), fwrite(e, 12, m, f), fwrite(&z, 4, 1, f), uw_end(f, path);
}
/* ---- the report ---- */
typedef struct { float p[3], th; int comp, m, c, r; } snode; typedef struct { char name[200], group[64], how[8]; int piece, pieces, asked, unknown, off, num; float at[3], own, out; int64_t a, b, strip, says, n, in, given, volfar; float vol, mean; int64_t rd, ov, fl, all, none, faro; double sum; float *d; int64_t nd; } part;
static snode *GN; static int64_t GF, GNN; static part *PT; static int NP, *NUMS, *PO; static float *VD, *SD; static uint8_t *EV[3];   /* nodes of patches; each one's part, and what was found at it: off in the volume, off the surfaces; read, overruled, falling about it */
typedef struct { plane *P; int64_t z0, n; } lot; static lot LT;   /* planes z0 .. z0 + n - 1 */
static double turnof(const snode *k) { return NUMS[k->comp] + k->m; }
static void vol_(int64_t b, void *v)
{
    (void)v; for (int64_t i = b * 1024; i < (b + 1) * 1024 && i < GNN; i++) {
        const snode *k = GN + i; const double zc = (k->p[0] + .5) / 2 - .5; const int64_t z = (int64_t)floor(zc); if (z < LT.z0 || z + 1 >= LT.z0 + LT.n) continue; double cy, cx; mid(k->p[0], &cy, &cx); const double t = turnof(k) + SN * atan2(k->p[1] - cy, k->p[2] - cx) / (2 * M_PI);
        #define AT(dz, dy, dx, W) (read4(LT.P + (z - LT.z0), k->p[1] + (dy), k->p[2] + (dx), &a0, &g0) && read4(LT.P + (z + 1 - LT.z0), k->p[1] + (dy), k->p[2] + (dx), &a1, &g1) ? (W = a0 + (zc - (double)z + (dz) / 2) * (a1 - a0), true) : false)
        double a0, a1, w, y0, y1, x0, x1; bool g0 = false, g1 = false; if (!AT(0, 0, 0, w)) { VD[i] = -1; continue; } const bool gv = g0 && g1; const double gz = (a1 - a0) / 2; double s = gz * gz; if (AT(0, -1.5, 0, y0) && AT(0, 1.5, 0, y1) && AT(0, 0, -1.5, x0) && AT(0, 0, 1.5, x1)) s += (y1 - y0) * (y1 - y0) / 9 + (x1 - x0) * (x1 - x0) / 9; s = sqrt(s);   /* (how steep it is there: turns a voxel) */
        VD[i] = (float)(fabs(w - t) / fmax(s, 1. / 100)) + (gv ? 0 : 1e6f);
        double r = hypot(k->p[1] - cy, k->p[2] - cx) + 1e-9, ny = (k->p[1] - cy) / r, nx = (k->p[2] - cx) / r; if (s > 1e-3 && AT(0, -1.5, 0, y0) && AT(0, 1.5, 0, y1) && AT(0, 0, -1.5, x0) && AT(0, 0, 1.5, x1)) { ny = (y1 - y0) / 3, nx = (x1 - x0) / 3, r = hypot(ny, nx) + 1e-9, ny /= r, nx /= r; }
        for (int q = -12; q <= 12; q += 2) { if (abs(q) < 4) continue; const plane *P = LT.P + (z - LT.z0); const int64_t j = (int64_t)floor((k->p[1] + q * ny + .5 - (double)P->oy) / 2), i2 = (int64_t)floor((k->p[2] + q * nx + .5 - (double)P->ox) / 2); if (j < 0 || i2 < 0 || j >= P->ny || i2 >= P->nx) continue; const uint8_t c = P->k[j * P->nx + i2]; const int kd = c & 7; if (kd == 5 || !kd) continue; EV[0][i] += kd == 1, EV[1][i] += kd == 3, EV[2][i] += (kd == 1 || kd == 3) && (c & 32); }
    }
}
static float totri(const float *p, const float *a, const float *b, const float *c)   /* a point's distance from a triangle */
{
    float ab[3], ac[3], ap[3]; for (int k = 0; k < 3; k++) ab[k] = b[k] - a[k], ac[k] = c[k] - a[k], ap[k] = p[k] - a[k]; 
    #define DOT(u, v) ((u)[0] * (v)[0] + (u)[1] * (v)[1] + (u)[2] * (v)[2])
    const float d1 = DOT(ab, ap), d2 = DOT(ac, ap), aa = DOT(ab, ab), cc = DOT(ac, ac), bc = DOT(ab, ac), det = aa * cc - bc * bc; float s = 0, t = 0; if (det > 1e-9f) s = (d1 * cc - d2 * bc) / det, t = (d2 * aa - d1 * bc) / det; float best = 1e30f, q[3];
    if (det > 1e-9f && s >= 0 && t >= 0 && s + t <= 1) { for (int k = 0; k < 3; k++) q[k] = ap[k] - s * ab[k] - t * ac[k]; return sqrtf(DOT(q, q)); }
    const float *E[3][2] = {{a, b}, {b, c}, {c, a}}; for (int e = 0; e < 3; e++) { float u[3], w[3]; for (int k = 0; k < 3; k++) u[k] = E[e][1][k] - E[e][0][k], w[k] = p[k] - E[e][0][k]; const float l = DOT(u, u); float f = l > 0 ? DOT(u, w) / l : 0; f = f < 0 ? 0 : f > 1 ? 1 : f; for (int k = 0; k < 3; k++) q[k] = w[k] - f * u[k]; const float g = sqrtf(DOT(q, q)); if (g < best) best = g; }
    return best;
}
static void surf_(int64_t b, void *v)
{
    (void)v; for (int64_t i = b * 1024; i < (b + 1) * 1024 && i < GNN; i++) {
        const snode *n = GN + i; SD[i] = -1; double cy, cx; mid(n->p[0], &cy, &cx); const double a = atan2(n->p[1] - cy, n->p[2] - cx); const int k = (int)lrint(turnof(n) + SN * (n->th - a) / (2 * M_PI)); const double rr = ((n->p[0] - .5) / 2 - (double)RZ0) / (double)STEP; const int64_t r0 = (int64_t)floor(rr); float best = 1e30f;
        for (int kk = k - 1; kk <= k + 1; kk++) { if (kk < K0 || kk > K1) continue; const turn *T = TU + (kk - K0); const int W = WD[kk - K0]; const double cc = (SN * a + M_PI) / (2 * M_PI) * (W - 1) + (k - kk) * (double)(W - 1); const int64_t c0 = (int64_t)floor(cc); if (c0 < -2 || c0 > W + 1) continue;
            for (int64_t r = r0 - 1; r <= r0 + 1; r++) for (int64_t c = c0 - 2; c <= c0 + 2; c++) { if (r < 0 || c < 0 || r + 1 >= ROWS || c + 1 >= W) continue; const size_t o = (size_t)(r * W + c), q[4] = {o, o + 1, o + (size_t)W, o + (size_t)W + 1}; float x[4][3]; bool ok = true; for (int j = 0; j < 4; j++) { ok = ok && T->s[q[j]]; for (int d = 0; d < 3; d++) x[j][d] = T->p[d][q[j]]; } if (!ok) continue; best = fminf(best, fminf(totri(n->p, x[0], x[1], x[2]), totri(n->p, x[3], x[2], x[1]))); } }
        if (best < 1e29f) SD[i] = best;
    }
}
static int fc(const void *a, const void *b) { const float x = *(const float *)a, y = *(const float *)b; return (x > y) - (x < y); }
static void *whole(const char *a, const char *b, size_t *n) { char p[900]; snprintf(p, sizeof p, "%s%s", a, b); FILE *f = fopen(p, "rb"); if (!f) die("cannot read", p); fseeko(f, 0, SEEK_END); const size_t s = (size_t)ftello(f); rewind(f); char *o = xm(s + 1); if (fread(o, 1, s, f) != s) die("short:", p); fclose(f); if (n) *n = s; return o; }
static void patches(const char *nodes, const char *nums)
{
    char p[900]; snprintf(p, sizeof p, "%s.given", nodes); FILE *f = fopen(p, "r"); if (!f) die("cannot read", p); char l[2000]; int cap = 64; PT = xm(sizeof *PT * (size_t)cap); if (!fgets(l, sizeof l, f)) die("empty:", p); GF = INT64_MAX; int64_t end = 0;
    while (fgets(l, sizeof l, f)) { if (NP == cap) { PT = realloc(PT, sizeof *PT * (size_t)(cap *= 2)); if (!PT) die("no memory", ""); } part *q = PT + NP; memset(q, 0, sizeof *q); int id; long long a, b, s; if (sscanf(l, "%d %199s %d %d %7s %63s %d %d %d %f %f %f %lld %lld %f %f %lld", &id, q->name, &q->piece, &q->pieces, q->how, q->group, &q->asked, &q->unknown, &q->off, q->at, q->at + 1, q->at + 2, &a, &b, &q->own, &q->out, &s) != 17 || id != NP) die("not uw given's:", p); q->a = a, q->b = b, q->strip = s; if (a < GF) GF = a; if (b > end) end = b; NP++; } fclose(f);
    size_t n; NUMS = whole(nums, "", &n); const int64_t nn = (int64_t)(n / 4); snprintf(p, sizeof p, "%s.nodes", nodes); f = fopen(p, "rb"); int64_t h[4]; if (!f || fread(h, 8, 4, f) != 4) die("cannot read", p); if (nn != h[1]) die("not these nodes' numbers:", nums); GNN = end - GF; if (GF < 0 || end != h[0]) die("the patches are not this file's:", p); GN = xm(sizeof *GN * (size_t)GNN); fseeko(f, 32 + GF * (int64_t)sizeof *GN, SEEK_SET); if (fread(GN, sizeof *GN, (size_t)GNN, f) != (size_t)GNN) die("short:", p); fclose(f);
    for (int i = 0; i < NP; i++) { if (PT[i].unknown < 0 || PT[i].unknown >= nn) die("not these numbers:", nums); PT[i].num = NUMS[PT[i].unknown] + PT[i].off; if (!strcmp(PT[i].how, "abs") && PT[i].num != PT[i].asked) die("an absolute number was not kept (uw quick needs --given NODES at the end):", PT[i].name); }
    int32_t (*o)[4] = whole(nodes, ".on", &n); for (size_t i = 0; i < n / 16; i++) { part *q = PT + o[i][0]; q->says += (int64_t)o[i][3] * (q->num - NUMS[o[i][1]] != o[i][2]); } free(o);
    PO = xm(4 * (size_t)GNN), VD = xm(4 * (size_t)GNN), SD = xm(4 * (size_t)GNN); for (int k = 0; k < 3; k++) EV[k] = xm((size_t)GNN); for (int64_t i = 0; i < GNN; i++) VD[i] = -1;
    /* whose is a node? A patch's parts share its range: they are told apart by their unknown and, inside one, by the part's own file number, which is not kept: so such parts are reported together */
    for (int i = NP - 1; i >= 0; i--) for (int64_t j = PT[i].a - GF; j < PT[i].b - GF; j++) if (GN[j].comp == PT[i].unknown) PO[j] = i;
}
int cmd_cut(int argc, char **argv);
int cmd_cut(int argc, char **argv)
{
    int step = 8; double um = 0; const char *gn = nullptr, *gm = nullptr; for (int i = 5; i < argc;) { const char *k = argv[i]; if (i + 1 < argc && !strcmp(k, "--sense")) SN = atoi(argv[i + 1]), i += 2; else if (i + 1 < argc && !strcmp(k, "--step")) step = atoi(argv[i + 1]), i += 2; else if (i + 1 < argc && !strcmp(k, "--um")) um = atof(argv[i + 1]), i += 2; else if (i + 2 < argc && !strcmp(k, "--given")) gn = argv[i + 1], gm = argv[i + 2], i += 3; else die("what is", k); }
    if (argc < 5 || SN * SN != 1 || step < 4 || step % 2) return fprintf(stderr, "usage: uw cut VOL.wv LINE OUT [--sense -1] [--step 8 (even)] [--um VOXEL] [--given NODES NUMBERS] (uwcut.c)\n"), 2; STEP = step / 2;
    { FILE *f = fopen(argv[3], "r"); if (!f) die("cannot read", argv[3]); UL = xm(24 * 100000); while (UN < 100000 && fscanf(f, "%lf %lf %lf", UL[UN], UL[UN] + 1, UL[UN] + 2) == 3) UN++; fclose(f); if (UN < 2) die("no centre line in", argv[3]); } if (gn) patches(gn, gm);
    /* which turns there are and how far out they lie: a row of every layer, or of some thirty of them */
    int64_t pl = 0, h[8], nl = 0, z0 = -1, z1 = 0; int32_t *w; uint8_t *k; char p[900]; while (true) { FILE *f = nullptr; int64_t q = pl; for (const int64_t e = pl ? pl + 512 : 30000; q < e && !f; q++) snprintf(p, sizeof p, "%s.d/z%05lld", argv[2], (long long)q), f = fopen(p, "rb"); if (!f) break; if (fread(h, 8, 8, f) != 8) die("short:", p); fclose(f); if (z0 < 0) z0 = h[0]; z1 = pl = h[0] + h[1], nl++; } if (z0 < 0) die("no layers of", argv[2]);
    const int64_t skip = nl / 30 + 1; pl = z0; for (int64_t i = 0; i < nl; i++) { if (i % skip) { snprintf(p, sizeof p, "%s.d/z%05lld", argv[2], (long long)pl); FILE *f = fopen(p, "rb"); if (!f || fread(h, 8, 8, f) != 8) die("cannot read", p); fclose(f), pl = h[0] + h[1]; continue; } const int64_t n = uw_layer(argv[2], &pl, h, &w, &k); plane P = {w + n / 2 * h[2] * h[3], k + n / 2 * h[2] * h[3], h[2], h[3], h[6], h[7]}; fan F = {.P = &P, .z0 = h[0] + n / 2}; uw_par_for(256, look_, &F); free(w), free(k); }
    int64_t most = 0; for (int q = 0; q < KS; q++) { int64_t s = 0; for (int b = 0; b < 64; b++) s += HR[q][b]; if (s > most) most = s; } for (int q = 0; q < KS; q++) { int64_t s = 0; for (int b = 0; b < 64; b++) s += HR[q][b]; if (s >= 8 && s * 500 >= most) { if (q - KOFF < K0) K0 = q - KOFF; if (q - KOFF > K1) K1 = q - KOFF; } } if (K0 > K1) die("no whole turn in", argv[2]);
    for (int64_t i = 0; i < GNN; i++) { const int q = NUMS[GN[i].comp] + GN[i].m; if (abs(q) >= KOFF) die("a patch's number is over 2,000 away from 0", ""); if (q < K0) K0 = q; if (q > K1) K1 = q; } const int nt = K1 - K0 + 1; RM = xm(4 * (size_t)nt), WD = xm(4 * (size_t)nt), TU = xm(sizeof *TU * (size_t)nt);
    for (int t = 0; t < nt; t++) { int64_t s = 0, a = 0; int b = 0; for (int q = 0; q < 64; q++) s += HR[t + K0 + KOFF][q]; while (b < 63 && (a += HR[t + K0 + KOFF][b]) * 2 < s) b++; RM[t] = s ? (float)(8 * pow(1.12, b)) : 0; } for (int t = 1; t < nt; t++) if (RM[t] <= 0) RM[t] = RM[t - 1] + 14; for (int t = nt - 2; t >= 0; t--) if (RM[t] <= 0) RM[t] = RM[t + 1];
    RZ0 = (z0 + STEP - 1) / STEP * STEP, ROWS = (z1 - 1 - RZ0) / STEP + 1; size_t all = 0; for (int t = 0; t < nt; t++) { WD[t] = (int)fmax(16, ceil(2 * M_PI * RM[t] / step)) + 1; const size_t n = (size_t)WD[t] * (size_t)ROWS; all += n; for (int d = 0; d < 3; d++) TU[t].p[d] = xm(4 * n); TU[t].s = xm(n); } printf("uw cut: turns %d to %d, %lld heights %d voxels apart, %.1f million places\n", K0, K1, (long long)ROWS, step, (double)all / 1e6), fflush(stdout);
    int32_t *lw = nullptr; uint8_t *lk = nullptr; plane last = {0}; int64_t lz = -9; pl = z0; for (int64_t i = 0; i < nl; i++) {
        const int64_t n = uw_layer(argv[2], &pl, h, &w, &k), A = h[2] * h[3]; plane *P = xm(sizeof *P * (size_t)(n + 1)); for (int64_t z = 0; z < n; z++) P[z + 1] = (plane){w + z * A, k + z * A, h[2], h[3], h[6], h[7]}; P[0] = last; const int64_t first = (h[0] + STEP - 1) / STEP * STEP; fan F = {.P = P + 1, .z0 = h[0], .first = first}; if (first < h[0] + n) uw_par_for((h[0] + n - 1 - first) / STEP + 1, row_, &F);
        if (GNN) { const bool on = lz == h[0] - 1; LT = (lot){on ? P : P + 1, on ? lz : h[0], on ? n + 1 : n}; uw_par_for((GNN + 1023) / 1024, vol_, nullptr); free(lw), free(lk), lw = xm(4 * (size_t)A), lk = xm((size_t)A), memcpy(lw, w + (n - 1) * A, 4 * (size_t)A), memcpy(lk, k + (n - 1) * A, (size_t)A), last = (plane){lw, lk, h[2], h[3], h[6], h[7]}, lz = h[0] + n - 1; }
        free(w), free(k), free(P);
    }
    mkdir(argv[4], 0775); const int shift = K0 < 0 ? 1 - K0 : 0; if (K1 + shift > 999) die("over 999 turns", ""); snprintf(p, sizeof p, "%s/turns.tsv", argv[4]); FILE *T = uw_new(p, "wb"); fprintf(T, "folder\tturn\trows\tcolumns\tplaces\tread\tby_its_sheet\tby_phase\tfilled\toverruled\tgiven\n"); int wrote = 0; int64_t sum[256] = {0}, sa = 0;
    for (int t = 0; t < nt; t++) {
        turn *q = TU + t; const size_t n = (size_t)WD[t] * (size_t)ROWS; int64_t c[256] = {0}, s = 0; for (size_t i = 0; i < n; i++) { c[q->s[i]]++; if (!q->s[i]) q->p[0][i] = q->p[1][i] = q->p[2][i] = -1; else s++; } if (!s) continue; char d[700]; snprintf(d, sizeof d, "%s/w%03d", argv[4], t + K0 + shift), mkdir(d, 0775); wrote++, sa += s; for (int i = 1; i < 256; i++) sum[i] += c[i];
        float lo[3] = {1e30f, 1e30f, 1e30f}, hi[3] = {0}; for (size_t i = 0; i < n; i++) if (q->s[i]) for (int a = 0; a < 3; a++) lo[a] = fminf(lo[a], q->p[a][i]), hi[a] = fmaxf(hi[a], q->p[a][i]); for (int a = 0; a < 3; a++) snprintf(p, sizeof p, "%s/%c.tif", d, "zyx"[a]), wtif(p, q->p[a], WD[t], ROWS, 32); snprintf(p, sizeof p, "%s/source.tif", d), wtif(p, q->s, WD[t], ROWS, 8);
        snprintf(p, sizeof p, "%s/meta.json", d); FILE *f = uw_new(p, "wb"); fprintf(f, "{\"format\": \"tifxyz\", \"type\": \"seg\", \"uuid\": \"w%03d\", \"turn\": %d, \"scale\": [%g, %g], \"bbox\": [[%.1f, %.1f, %.1f], [%.1f, %.1f, %.1f]]", t + K0 + shift, t + K0, 1. / step, 1. / step, lo[2], lo[1], lo[0], hi[2], hi[1], hi[0]); if (um > 0) fprintf(f, ", \"voxel_size_um\": %g", um); fprintf(f, "}\n"), uw_end(f, p);
        fprintf(T, "w%03d\t%d\t%lld\t%d\t%lld", t + K0 + shift, t + K0, (long long)ROWS, WD[t], (long long)s); const int o[6] = {1, 7, 4, 2, 3, 255}; for (int i = 0; i < 6; i++) fprintf(T, "\t%.4f", (double)c[o[i]] / (double)s); fprintf(T, "\n");
    }
    snprintf(p, sizeof p, "%s/turns.tsv", argv[4]), uw_end(T, p); const double S = (double)sa + 1e-9; printf("uw cut: %d turns in %s%s: read %.4f, by its sheet %.4f, by v3's phase %.4f, filled %.4f, overruled %.4f, given %.4f\n", wrote, argv[4], shift ? " (folders do not bear the turns' numbers: turns.tsv)" : "", (double)sum[1] / S, (double)sum[7] / S, (double)sum[4] / S, (double)sum[2] / S, (double)sum[3] / S, (double)sum[255] / S);
    if (!gn) return 0;
    uw_par_for((GNN + 1023) / 1024, surf_, nullptr); int64_t *cn = xm(8 * (size_t)(NP + 1)); for (int64_t i = 0; i < GNN; i++) cn[PO[i] + 1]++; for (int i = 0; i < NP; i++) PT[i].n = cn[i + 1], cn[i + 1] += cn[i], PT[i].d = nullptr; float *V = xm(4 * (size_t)GNN), *Z = xm(4 * (size_t)GNN); int64_t *av = xm(16 * (size_t)NP), *as = av + NP; for (int64_t i = 0; i < GNN; i++) { part *q = PT + PO[i]; if (VD[i] < 0) q->none++; else { const bool g = VD[i] < 1e6f; q->given += g; V[cn[PO[i]] + av[PO[i]]++] = g ? VD[i] : VD[i] - 1e6f; } if (SD[i] < 0) q->faro++; else Z[cn[PO[i]] + as[PO[i]]++] = SD[i]; q->rd += EV[0][i], q->ov += EV[1][i], q->fl += EV[2][i]; }
    snprintf(p, sizeof p, "%s/given.tsv", argv[4]); FILE *f = uw_new(p, "wb"); fprintf(f, "name\tpiece\tpieces\tnumber\tfrom\tgroup\tz\ty\tx\tnodes\tvolume_largest\tvolume_middle\tsurface_largest\tsurface_middle\tsurface_99\tnot_in_volume\tnot_on_a_surface\tcells_given\tstrip_nodes\tstrip_another_number\tread_about\toverruled_about\tfalls_about\tthinned_off\n"); float wv = 0, ws = 0; int doubt = 0;
    for (int i = 0; i < NP; i++) {
        part *q = PT + i; if (!q->n) { printf("uw cut: %s, piece %d: counted with another piece of the same patch\n", q->name, q->piece); continue; } float *v = V + cn[i], *s = Z + cn[i]; qsort(v, (size_t)av[i], 4, fc), qsort(s, (size_t)as[i], 4, fc); const float v1 = av[i] ? v[av[i] - 1] : NAN, v5 = av[i] ? v[av[i] / 2] : NAN, s1 = as[i] ? s[as[i] - 1] : NAN, s5 = as[i] ? s[as[i] / 2] : NAN, s9 = as[i] ? s[(as[i] - 1) * 99 / 100] : NAN; if (v1 > wv) wv = v1; if (s1 > ws) ws = s1;
        const double st = q->strip ? (double)q->says / (double)q->strip : 0, rd = (double)(q->rd + q->ov) + 1e-9, ov = (double)q->ov / rd, fl = (double)q->fl / rd; const bool d = (q->strip > 20 && st > .5) || (q->rd + q->ov > 100 && (ov > .2 || fl > .1)); doubt += d;
        fprintf(f, "%s\t%d\t%d\t%d\t%s\t%s\t%.1f\t%.1f\t%.1f\t%lld\t%.3f\t%.3f\t%.3f\t%.3f\t%.3f\t%lld\t%lld\t%.4f\t%lld\t%.4f\t%lld\t%.4f\t%.4f\t%.3f\n", q->name, q->piece, q->pieces, q->num, !strcmp(q->how, "none") ? "solve" : q->how, q->group, q->at[0], q->at[1], q->at[2], (long long)q->n, v1, v5, s1, s5, s9, (long long)q->none, (long long)q->faro, (double)q->given / (double)q->n, (long long)q->strip, st, (long long)(q->rd + q->ov), ov, fl, q->own);
        if (NP <= 40 || d) printf("uw cut: %s%s: number %d (%s); off by %.2f voxels at the most in the volume, %.2f on the surfaces (99 in 100 within %.2f)%s; of the strip on it %.3f had another number; of what was read beside it %.3f overruled, %.3f falls%s\n", q->name, q->pieces > 1 ? " (one piece of several)" : "", q->num, !strcmp(q->how, "none") ? "from the solve" : !strcmp(q->how, "abs") ? "given" : "its group's", v1, s1, s9, q->none || q->faro ? ", and in part outside" : "", st, ov, fl, d ? "   <- LOOK AT THIS ONE" : "");
    }
    uw_end(f, p); printf("uw cut: %d parts of patches, at the most %.2f voxels off in the volume and %.2f on the surfaces; %d of them stand against what was read about them: %s\n", NP, wv, ws, doubt, p); return 0;
}
