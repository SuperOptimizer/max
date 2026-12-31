/* uw line MAP OUT.txt [--old LINE.txt] [--cell 8] [--step 16] [--inner 0]
   a centre line inside the innermost turns, found from an unwrapped strip (MAP: unroll.map, tools/strips.py). Every turn of the winding is counted round the centre line (uw strip, uw pair, uw fill): where the line lies outside a sheet's turn, going
   once along that sheet adds nothing, and the turns there fold into one another.
   Every --step voxels of height the strip is cut: from each column the point that lies at this height (its rows run aslant: on PHerc0139 the inner twelfth of a row lies 775 voxels under the row's end at the core), one column after the other a curve. How often
   it goes round a cell (--cell voxels a side) is the mean of its crossings with the four rays from the cell's middle. The line is the way up the scroll that stays in the cells the strip goes round most, away from the sheets, with little sideways motion;
   the heights lie so near one another that the line runs through no sheet between two. Only the innermost columns have a say (--inner; 0: a fortieth of the strip, 3,000 at least), at each height the innermost that lie
   there (the core may be lost at half the heights: PHerc1545, PHerc0191): the turns outside them go round all of the core alike, and where an outer turn has a hole of half a turn the curve would run straight through the core.
   OUT.txt: z y x in voxels, as the published centre lines. Said: turns missed at the line, mean over the heights and where over 1.5; with --old the same for that line. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <zstd.h>
#include "uwout.h"
#include "uwpar.h"
static _Noreturn void die(const char *a, const char *b) { fprintf(stderr, "uw line: %s %s\n", a, b), exit(1); }
static void *xm(size_t n) { void *p = calloc(n ? n : 1, 1); if (!p) die("no memory", ""); return uw_got(p, n); }
static const char *js(const char *h, const char *key) { char q[40]; snprintf(q, sizeof q, "\"%s\":", key); const char *p = strstr(h, q); if (!p) die("the map's first line has no", key); return p + strlen(q); }
typedef struct { float z, y, x; bool ok; } pnt;
static const char *MF; static int64_t H, W, B, *AT, *ZL; static float SC;   /* the map: rows, columns (from the core outwards), columns a block, where the blocks lie */
static pnt *block(int64_t b, int64_t *wide)   /* H rows of *wide points */
{
    const int64_t w = W - b * B < B ? W - b * B : B, n = H * w * 3; void *z = xm((size_t)ZL[b]); uint8_t *r = xm((size_t)(4 * n)); FILE *f = fopen(MF, "rb"); if (!f) die("cannot read", MF);
    fseeko(f, AT[b], SEEK_SET); if (fread(z, 1, (size_t)ZL[b], f) != (size_t)ZL[b]) die("the map is short", ""); fclose(f); const size_t got = ZSTD_decompress(r, (size_t)(4 * n), z, (size_t)ZL[b]); if (ZSTD_isError(got) || got != (size_t)(4 * n)) die("the map does not unpack", ""); free(z);
    pnt *P = xm(sizeof *P * (size_t)(H * w)); uint32_t *row = xm(12 * (size_t)H);   /* steps along the rows of steps along the columns, a byte plane after the other */
    for (int64_t c = 0; c < w; c++) {
        uint32_t up[3] = {0};
        for (int64_t i = 0; i < H; i++) {
            for (int d = 0; d < 3; d++) { const int64_t j = (i * w + c) * 3 + d; up[d] += (uint32_t)r[j] | (uint32_t)r[n + j] << 8 | (uint32_t)r[2 * n + j] << 16 | (uint32_t)r[3 * n + j] << 24; row[3 * i + d] += up[d]; }
            const int32_t *q = (const int32_t *)(const void *)(row + 3 * i); P[i * w + c] = (pnt){2.f * (float)q[0] / SC - .5f, 2.f * (float)q[1] / SC - .5f, 2.f * (float)q[2] / SC - .5f, q[0] || q[1] || q[2]};
        }
    }
    free(r), free(row); *wide = w; return P;
}
static float G = 8, Y0, X0, Z0, ST = 16; static int64_t NY, NX, NR, HB; static float *ZR; static _Atomic int16_t *CR; static uint8_t *OC; static pnt *FI, *LA;   /* cells; heights; crossings with the cells' lines, a height's after the other's; cells with strip in them; a block's first and last point at a height */
static void cross(int64_t k, const pnt *a, const pnt *b)
{
    for (int ax = 0; ax < 2; ax++) {
        const float u0 = (ax ? a->x - X0 : a->y - Y0) / G - .5f, u1 = (ax ? b->x - X0 : b->y - Y0) / G - .5f, v0 = (ax ? a->y - Y0 : a->x - X0) / G - .5f, v1 = (ax ? b->y - Y0 : b->x - X0) / G - .5f; const int64_t n = ax ? NX : NY, m = ax ? NY : NX;
        const float lo = u0 < u1 ? u0 : u1, hi = u0 < u1 ? u1 : u0; int64_t i = (int64_t)floorf(lo) + 1; if (i < 0) i = 0;   /* the cells whose middle line lies in (lo, hi] */
        for (; i < n && (float)i <= hi; i++) { const float v = v0 + (v1 - v0) * ((float)i - u0) / (u1 - u0); int64_t j = (int64_t)ceilf(v); if (j < 0) j = 0; if (j > m) j = m; atomic_fetch_add_explicit(CR + k * HB + (ax ? NY * (NX + 1) + i * (NY + 1) : i * (NX + 1)) + j, u1 > u0 ? 1 : -1, memory_order_relaxed); }
    }
}
static int64_t NB, INN, K0; static int32_t *CN; enum { KM = 1 << 15 };   /* CN: a block's columns with a point at each height; then how many lie further in */
static float (*BX)[4];   /* a block's box of the columns that count most */
static void tally_(int64_t b, void *v)
{
    (void)v; int64_t w; pnt *P = block(b, &w); int32_t *n = CN + b * KM, *last = xm(4 * KM); for (int64_t c = 0; c < w; c++) for (int64_t i = 0; i < H; i++) { const pnt p = P[i * w + c]; if (!p.ok) continue; const int64_t k = (int64_t)floorf(p.z / ST + .5f); if (k >= 0 && k < KM && last[k] != c + 1) last[k] = (int32_t)c + 1, n[k]++; }
    free(last), free(P);
}
static bool wanted(int64_t b) { for (int64_t k = 0; k < NR; k++) if (CN[b * KM + K0 + k] < INN) return true; return false; }
static void box_(int64_t b, void *v)
{
    (void)v; float *x = BX[b]; x[0] = x[1] = 1e9f, x[2] = x[3] = -1e9f; bool any = false; for (int64_t k = 0; k < NR; k++) any |= CN[b * KM + K0 + k] < INN / 2; if (!any) return;
    int64_t w; pnt *P = block(b, &w); int32_t *n = xm(4 * (size_t)NR), *last = xm(4 * (size_t)NR); for (int64_t k = 0; k < NR; k++) n[k] = CN[b * KM + K0 + k];
    for (int64_t c = 0; c < w; c++) for (int64_t i = 0; i < H; i++) { const pnt p = P[i * w + c]; if (!p.ok) continue; const int64_t k = (int64_t)floorf(p.z / ST + .5f) - K0; if (k < 0 || k >= NR) continue; if (last[k] != c + 1) last[k] = (int32_t)c + 1, n[k]++; if (n[k] > INN / 2) continue; x[0] = fminf(x[0], p.y), x[1] = fminf(x[1], p.x), x[2] = fmaxf(x[2], p.y), x[3] = fmaxf(x[3], p.x); }
    free(n), free(last), free(P);
}
static void count_(int64_t b, void *v)
{
    (void)v; if (!wanted(b)) return; int64_t w; pnt *P = block(b, &w); const int64_t full = w; int32_t *n = xm(4 * (size_t)NR); for (int64_t k = 0; k < NR; k++) n[k] = CN[b * KM + K0 + k]; pnt *q = xm(sizeof *q * (size_t)NR), *was = xm(sizeof *was * (size_t)NR);
    for (int64_t c = 0; c < w; c++) {
        for (int64_t k = 0; k < NR; k++) q[k].ok = false;
        for (int64_t i = 0; i < H; i++) { const pnt p = P[i * full + c]; if (!p.ok) continue; const int64_t k = (int64_t)floorf((p.z - Z0) / ST + .5f); if (k < 0 || k >= NR) continue; if (!q[k].ok || fabsf(p.z - ZR[k]) < fabsf(q[k].z - ZR[k])) q[k] = p; }   /* the column's point nearest to each height */
        for (int64_t k = 0; k < NR; k++) {
            if (!q[k].ok || ++n[k] > INN) continue; if (was[k].ok) cross(k, was + k, q + k); else FI[b * NR + k] = q[k]; was[k] = q[k];
            const int64_t y = (int64_t)floorf((q[k].y - Y0) / G), x = (int64_t)floorf((q[k].x - X0) / G); if (y >= 0 && y < NY && x >= 0 && x < NX) OC[(k * NY + y) * NX + x] = 1;
        }
    }
    memcpy(LA + b * NR, was, sizeof *was * (size_t)NR); free(P), free(q), free(was), free(n);
}
static void stitch_(int64_t k, void *v) { (void)v; const pnt *was = nullptr; for (int64_t b = 0; b < NB; b++) if (FI[b * NR + k].ok) { if (was) cross(k, was, FI + b * NR + k); was = LA + b * NR + k; } }
static float *TOP; static double SG;   /* the most a section goes round anything */
static void round_(int64_t k, float *M)   /* how often the strip goes round each cell at height k */
{
    const _Atomic int16_t *a = CR + k * HB, *c = a + NY * (NX + 1);
    for (int64_t y = 0; y < NY; y++) { int all = 0, l = 0; for (int64_t x = 0; x <= NX; x++) all += a[y * (NX + 1) + x]; for (int64_t x = 0; x < NX; x++) l += a[y * (NX + 1) + x], M[y * NX + x] = .25f * (float)(all - 2 * l); }
    for (int64_t x = 0; x < NX; x++) { int all = 0, l = 0; for (int64_t y = 0; y <= NY; y++) all += c[x * (NY + 1) + y]; for (int64_t y = 0; y < NY; y++) l += c[x * (NY + 1) + y], M[y * NX + x] -= .25f * (float)(all - 2 * l); }
}
static void most_(int64_t k, void *v) { double *s = v; float *M = xm(4 * (size_t)(NY * NX)), t = 0; round_(k, M); for (int64_t i = 0; i < NY * NX; i++) if (fabsf(M[i]) > fabsf(t)) t = M[i]; s[k] = t; free(M); }
static float *S0, *S1, *VL; static uint8_t *BP; static int RAD;
static void step_(int64_t y, void *v)
{
    uint8_t *bp = v; for (int64_t x = 0; x < NX; x++) {
        float best = -1e30f; int w = 0; for (int a = -RAD; a <= RAD; a++) for (int b = -RAD; b <= RAD; b++) { const int64_t p = y + a, q = x + b; if (p < 0 || q < 0 || p >= NY || q >= NX) continue; const float s = S0[p * NX + q] - .04f * sqrtf((float)(a * a + b * b)); if (s > best) best = s, w = (a + 7) * 15 + b + 7; }
        S1[y * NX + x] = best + VL[y * NX + x], bp[y * NX + x] = (uint8_t)w;
    }
}
static float at(const float *M, double y, double x) { int64_t j = (int64_t)floor((y - Y0) / G), i = (int64_t)floor((x - X0) / G); if (j < 0) j = 0; if (i < 0) i = 0; if (j >= NY) j = NY - 1; if (i >= NX) i = NX - 1; return M[j * NX + i]; }
int cmd_line(int argc, char **argv);
int cmd_line(int argc, char **argv)
{
    if (argc < 4) return fprintf(stderr, "usage: the head of uwline.c\n"), 2; const char *old = nullptr; MF = argv[2];
    for (int i = 4; i + 1 < argc; i += 2) if (!strcmp(argv[i], "--old")) old = argv[i + 1]; else if (!strcmp(argv[i], "--cell")) G = strtof(argv[i + 1], nullptr); else if (!strcmp(argv[i], "--inner")) INN = atoll(argv[i + 1]); else if (!strcmp(argv[i], "--step")) ST = strtof(argv[i + 1], nullptr); else die("what is", argv[i]);
    FILE *f = fopen(MF, "rb"); static char hd[1 << 16]; if (!f || !fgets(hd, sizeof hd, f)) die("cannot read", MF); H = atoll(js(hd, "h")), W = atoll(js(hd, "w")), B = atoll(js(hd, "block")), SC = strtof(js(hd, "scale"), nullptr); NB = (W + B - 1) / B; if (G < 1 || ST < 1) die("--cell and --step are 1 or more", "");
    AT = xm(8 * (size_t)NB), ZL = xm(8 * (size_t)NB); int64_t p = ftello(f); { const char *s = strchr(js(hd, "xyz"), '['); for (int64_t i = 0; i < NB; i++) { char *e; ZL[i] = strtoll(s + 1, &e, 10), AT[i] = p, p += ZL[i], s = e; } } fclose(f);
    /* the heights where something lies, how many columns lie further in at each, the box of the innermost */
    if (!INN) INN = W / 40 > 3000 ? W / 40 : 3000; if (INN > W) INN = W; CN = xm(4 * (size_t)(NB * KM)), BX = xm(sizeof *BX * (size_t)NB); uw_par_for(NB, tally_, nullptr); int64_t k1 = -1; K0 = -1;
    for (int64_t k = 0; k < KM; k++) { int64_t t = 0; for (int64_t b = 0; b < NB; b++) { const int32_t n = CN[b * KM + k]; CN[b * KM + k] = (int32_t)t, t += n; } if (t >= 500) { if (K0 < 0) K0 = k; k1 = k; } }
    if (K0 < 0 || k1 <= K0) die("too few heights", ""); NR = k1 - K0 + 1, Z0 = (float)K0 * ST; ZR = xm(4 * (size_t)NR); for (int64_t k = 0; k < NR; k++) ZR[k] = Z0 + (float)k * ST;
    uw_par_for(NB, box_, nullptr); float bx[4] = {1e9f, 1e9f, -1e9f, -1e9f}; for (int64_t b = 0; b < NB; b++) bx[0] = fminf(bx[0], BX[b][0]), bx[1] = fminf(bx[1], BX[b][1]), bx[2] = fmaxf(bx[2], BX[b][2]), bx[3] = fmaxf(bx[3], BX[b][3]);
    Y0 = bx[0] - 32, X0 = bx[1] - 32; for (;; G *= 1.25f) { NY = (int64_t)((bx[2] + 32 - Y0) / G) + 1, NX = (int64_t)((bx[3] + 32 - X0) / G) + 1; if (NY * NX < 300000) break; }   /* (coarser cells where the innermost turns that are left lie far apart) */
    HB = NY * (NX + 1) + NX * (NY + 1); const int64_t P2 = NY * NX; CR = xm(2 * (size_t)(NR * HB)), OC = xm((size_t)(NR * P2)), FI = xm(sizeof *FI * (size_t)(NB * NR)), LA = xm(sizeof *LA * (size_t)(NB * NR)); uw_par_for(NB, count_, nullptr), uw_par_for(NR, stitch_, nullptr);
    double *mo = xm(8 * (size_t)NR), sum = 0; uw_par_for(NR, most_, mo); for (int64_t k = 0; k < NR; k++) sum += mo[k]; SG = sum < 0 ? -1 : 1;
    /* the way up the scroll */
    const int64_t n = NR;
    BP = xm((size_t)(n * P2)), S0 = xm(4 * (size_t)P2), S1 = xm(4 * (size_t)P2), VL = xm(4 * (size_t)P2); float *M = xm(4 * (size_t)P2), *D = xm(4 * (size_t)P2); TOP = xm(4 * (size_t)n); RAD = (int)ceilf(3 * ST / 16); if (RAD < 2) RAD = 2; if (RAD > 7) RAD = 7;
    for (int64_t a = 0; a < n; a++) {
        round_(a, M); float t = -1e9f; for (int64_t i = 0; i < P2; i++) { M[i] *= (float)SG; if (M[i] > t) t = M[i]; } TOP[a] = t; const uint8_t *oc = OC + a * P2;
        for (int64_t i = 0; i < P2; i++) D[i] = oc[i] ? 0 : 99;   /* how far the strip is, in cells: there and back again */
        for (int64_t y = 0; y < NY; y++) for (int64_t x = 0; x < NX; x++) { float *d = D + y * NX + x; if (x && d[-1] + 1 < *d) *d = d[-1] + 1; if (y && d[-NX] + 1 < *d) *d = d[-NX] + 1; if (x && y && d[-NX - 1] + 1.4f < *d) *d = d[-NX - 1] + 1.4f; if (y && x + 1 < NX && d[1 - NX] + 1.4f < *d) *d = d[1 - NX] + 1.4f; }
        for (int64_t y = NY - 1; y >= 0; y--) for (int64_t x = NX - 1; x >= 0; x--) { float *d = D + y * NX + x; if (x + 1 < NX && d[1] + 1 < *d) *d = d[1] + 1; if (y + 1 < NY && d[NX] + 1 < *d) *d = d[NX] + 1; if (x + 1 < NX && y + 1 < NY && d[NX + 1] + 1.4f < *d) *d = d[NX + 1] + 1.4f; if (y + 1 < NY && x && d[NX - 1] + 1.4f < *d) *d = d[NX - 1] + 1.4f; }
        for (int64_t i = 0; i < P2; i++) VL[i] = fmaxf(M[i] - t, -6) + .06f * fminf(D[i], 5);
        if (!a) { memcpy(S0, VL, 4 * (size_t)P2); continue; }
        uw_par_for(NY, step_, BP + a * P2); float *h = S0; S0 = S1, S1 = h;
    }
    int64_t c = 0; for (int64_t i = 0; i < P2; i++) if (S0[i] > S0[c]) c = i; int64_t *w = xm(8 * (size_t)n); for (int64_t a = n - 1;; a--) { w[a] = c; if (!a) break; const int q = BP[a * P2 + c]; c += (int64_t)(q / 15 - 7) * NX + q % 15 - 7; }
    double (*U)[3] = nullptr; int nu = 0; if (old) { if (!(f = fopen(old, "r"))) die("cannot read", old); U = xm(24 * 100000); while (nu < 100000 && fscanf(f, "%lf %lf %lf", U[nu], U[nu] + 1, U[nu] + 2) == 3) nu++; fclose(f); if (!nu) die("no line in", old); }
    double m0 = 0, m1 = 0, b0 = 0, b1 = 0, far = 0, side = 0; FILE *g = uw_new(argv[3], "wb");
    for (int64_t a = 0; a < n; a++) {
        round_(a, M); const double y = Y0 + G * ((float)(w[a] / NX) + .5f), x = X0 + G * ((float)(w[a] % NX) + .5f), z = ZR[a], e = TOP[a] - SG * M[w[a]]; m0 += e, b0 += e > 1.5; if (a) side = fmax(side, hypot((double)(w[a] / NX - w[a - 1] / NX), (double)(w[a] % NX - w[a - 1] % NX)) * G);
        if (old) { int i = 0; while (i + 1 < nu && U[i + 1][0] < z) i++; const int j = i + 1 < nu ? i + 1 : i; const double t = j == i ? 0 : fmin(1, fmax(0, (z - U[i][0]) / (U[j][0] - U[i][0]))), yy = U[i][1] + t * (U[j][1] - U[i][1]), xx = U[i][2] + t * (U[j][2] - U[i][2]), q = TOP[a] - SG * at(M, yy, xx); m1 += q, b1 += q > 1.5, far += hypot(yy - y, xx - x); }
        fprintf(g, "%.1f %.1f %.1f\n", z, y, x);
    }
    uw_end(g, argv[3]); const double q = 1 / (double)n; printf("uw line: %s: %lld heights; turns missed at the line %.2f in the mean, over 1.5 at %.3f of the heights; at most %.0f voxels sideways from one to the next; cells of %.1f\n", argv[3], (long long)n, m0 * q, b0 * q, side, (double)G);
    printf("uw line: the strip is wound %+d: from the core outwards the angle atan2(y, x) about the line %s\n", (int)SG, SG > 0 ? "grows" : "falls");
    if (old) printf("uw line: %s: turns missed %.2f, over 1.5 at %.3f of the heights; %.0f voxels from the new line in the mean\n", old, m1 * q, b1 * q, far * q); return 0;
}
