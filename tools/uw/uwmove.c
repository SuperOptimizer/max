/* uw move MAP LINE OUT --slip CUT.tsv [--band 150] [--smooth 300] [--fill 80] [--seam 19]
   uw move --pic IN.u8 ROWS COLS OUT.plan OUT.u8 [--per 6.76] [--turned 1]
   a strip that slipped by a turn (MAP: unroll.map) with the ground above the cut moved to where it belongs, so that what stands above and below the cut in one column is one sheet again. The surface itself stays where it is in the scan: every point
   that was there is there, in another column. CUT.tsv: uw strip --slipped (slip, column, first row below the cut, k): what lies above the cut is k turns further out than the strip says.
   Where a column of it goes: where the ground below the cut has the same angle round LINE (z y x, voxels), k turns on; both angles from the --band rows beside the cut, as means over --smooth columns to either side, and the way then once more as its mean over a whole turn (the parts of a broken scroll lean against one another: followed turn by turn, the sheet would wave). So the moved part is stretched by what a turn
   is longer than the one before, and by nothing else. It is shifted in height too, so that the heights of the scan run on across the cut, in the mean over a turn (the rows of a strip run aslant, a turn on they lie higher or lower).
   Ground that was only drawn from one side of the cut to the other is left out; where the sides now lie within --fill rows of one another it is drawn anew, straight (grade 1, kind 2). Where the sides now lie over one another the cut goes where the fewest
   followed points are lost. A slip that ends inside the strip leaves a tear or a doubled turn there: the numbers say how much.
   OUT.xyz.f4, .txt and a file for each of the map's layers, as tools/bench/p3/mappack.py and wholeout.py take them; OUT.seam.u8: 1 within --seam rows of the cut: a net that read the strip there saw the wrong neighbour beside it; 2: the same, in a column where followed ground of one side is left out.
   OUT.plan: the move itself. --pic moves a picture of the old strip with it (an ink map: a byte a pixel, 0: nothing; pixel i lies at node i / --per; --turned 1: the outer end at the left). Without a cut everything comes out as it was. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <zstd.h>
#ifndef _WIN32
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif
#include "uwout.h"
#include "uwpar.h"
static _Noreturn void die(const char *a, const char *b) { fprintf(stderr, "uw move: %s %s\n", a, b), exit(1); }
static void *xm(size_t n) { void *p = calloc(n ? n : 1, 1); if (!p) die("no memory", ""); return uw_got(p, n); }
static const char *js(const char *h, const char *key) { char q[40]; snprintf(q, sizeof q, "\"%s\":", key); const char *p = strstr(h, q); if (!p) die("the map's first line has no", key); return p + strlen(q); }
static uint8_t *unz(FILE *f, int64_t n, size_t want) { void *b = xm((size_t)n); if (fread(b, 1, (size_t)n, f) != (size_t)n) die("the map is short", ""); uint8_t *o = xm(want); const size_t r = ZSTD_decompress(o, want, b, (size_t)n); if (ZSTD_isError(r) || r != want) die("the map does not unpack", ""); free(b); return o; }
static const char *MF; static int64_t H, W, B, NB, *AT, *ZL; static float SC; static double CELL = 2;   /* the map: rows, columns, columns a block, where the blocks lie */
static float (*X)[3], (*Y)[3];   /* places in cells of 2 voxels, nan: none; before and after */
static void load_(int64_t b, void *v)
{
    (void)v; const int64_t w = W - b * B < B ? W - b * B : B, n = H * w * 3; FILE *f = fopen(MF, "rb"); if (!f || fseeko(f, AT[b], SEEK_SET)) die("cannot read", MF); uint8_t *r = unz(f, ZL[b], (size_t)(4 * n)); fclose(f); uint32_t *row = xm(12 * (size_t)H);
    for (int64_t c = 0; c < w; c++) {   /* steps along the rows of steps along the columns, a byte plane after the other */
        uint32_t up[3] = {0};
        for (int64_t i = 0; i < H; i++) {
            for (int d = 0; d < 3; d++) { const int64_t j = (i * w + c) * 3 + d; up[d] += (uint32_t)r[j] | (uint32_t)r[n + j] << 8 | (uint32_t)r[2 * n + j] << 16 | (uint32_t)r[3 * n + j] << 24; row[3 * i + d] += up[d]; }
            const int32_t *q = (const int32_t *)(const void *)(row + 3 * i); float *p = X[i * W + b * B + c]; const bool is = q[0] || q[1] || q[2]; for (int d = 0; d < 3; d++) p[d] = is ? (float)q[d] / SC : NAN;
        }
    }
    free(r), free(row);
}
static double (*LN)[3]; static int nln;
static void mid(double z, double *y, double *x) { int a = 0, b = nln - 1; while (b - a > 1) { const int m = (a + b) / 2; if (LN[m][0] <= z) a = m; else b = m; } double t = nln > 1 ? (z - LN[a][0]) / (LN[b][0] - LN[a][0]) : 0; t = t < 0 ? 0 : t > 1 ? 1 : t; *y = LN[a][1] + t * (LN[b][1] - LN[a][1]), *x = LN[a][2] + t * (LN[b][2] - LN[a][2]); }
static uint8_t *G, *T2, *KD; static int32_t *R; static int *KT;   /* grades, doubled places, kinds of drawn ground; a column's first row below the cut, or -1; its turns */
static int64_t BAND = 150, SM = 300, FILL = 80, SEAM = 19; static double ROWZ;   /* voxels of height a row */
typedef struct { double t[2], z[2], r; int n[2]; } side;   /* beside the cut, above and below: the mean angle, the height at the cut, the radius */
static side *SD;
static inline bool fol(int64_t i) { return G[i] >= 2 && !(T2 && T2[i]) && X[i][0] == X[i][0]; }
static void sides_(int64_t c, void *v)
{
    (void)v; side *s = SD + c; if (R[c] < 0) return; double rs = 0; int rn = 0;
    for (int k = 0; k < 2; k++) for (int64_t band = BAND; band <= 4 * BAND; band *= 4) {
        double a = 0, b = 0, zs = 0; int n = 0; const int64_t lo = k ? R[c] : R[c] - band, hi = k ? R[c] + band : R[c];
        for (int64_t i = lo < 0 ? 0 : lo; i < hi && i < H; i++) { if (!fol(i * W + c)) continue; const float *p = X[i * W + c]; const double z = p[0] * CELL - .5; double y, x; mid(z, &y, &x); y = p[1] * CELL - .5 - y, x = p[2] * CELL - .5 - x; const double r = hypot(y, x); if (r < 1) continue; a += y / r, b += x / r, rs += r, rn++; zs += z - ROWZ * (double)(i - R[c]); n++; }
        if (n >= 8) { s->t[k] = atan2(a, b), s->z[k] = zs / n, s->n[k] = n; break; }
    }
    s->r = rn ? rs / rn : 0;
}
static double wrapd(double a) { return a - 2 * M_PI * floor(a / (2 * M_PI) + .5); }
/* gaps (nan) closed straight, then the mean over n places to either side, fewer at the ends so that a straight line stays one */
static void even(double *v, int64_t n, int64_t m, const char *what)
{
    int64_t a = -1; for (int64_t i = 0; i < n; i++) if (v[i] == v[i]) { if (a < 0) for (int64_t j = 0; j < i; j++) v[j] = v[i]; else for (int64_t j = a + 1; j < i; j++) v[j] = v[a] + (v[i] - v[a]) * (double)(j - a) / (double)(i - a); a = i; }
    if (a < 0) die("nothing is known of", what); for (int64_t j = a + 1; j < n; j++) v[j] = v[a];
    double *s = xm(8 * (size_t)(n + 1)); for (int64_t i = 0; i < n; i++) s[i + 1] = s[i] + v[i]; for (int64_t i = 0; i < n; i++) { int64_t k = m; if (k > i) k = i; if (k > n - 1 - i) k = n - 1 - i; v[i] = (s[i + k + 1] - s[i - k]) / (double)(2 * k + 1); } free(s);
}
static void turnmean(double *v, int64_t n, const double *len)   /* the mean over one whole turn, twice: what comes back at each turn goes, a straight line stays */
{
    double *s = xm(8 * (size_t)(n + 1)); for (int k = 0; k < 2; k++) { for (int64_t i = 0; i < n; i++) s[i + 1] = s[i] + v[i]; for (int64_t i = 0; i < n; i++) { const double l = fabs(len[i]); int64_t m = llround((l - 1) / 2); if (m > i) m = i; if (m > n - 1 - i) m = n - 1 - i; if (m > 0) v[i] = (s[i + m + 1] - s[i - m]) / (double)(2 * m + 1); } } free(s);
}
static int64_t HN, WN, P0, C0; static float *SRC, *DR; static int32_t *UP, *LO;   /* after: rows, columns; rows and columns put before; for a new column the old one that its upper part comes from (-1: none), how many rows it went down; its rows above UP come from above the cut, those from LO on from below */
static int32_t *LF;   /* a column's followed points that are left out */
static const char *OUTF; static _Atomic int64_t lost, drawn, filled; static uint8_t *NG, *WH;   /* WH: where a new point comes from: 1 above, 2 below, 3 drawn anew */
static bool from(int64_t j, int64_t i, double *r, double *c) { const double q = SRC[j]; if (q < 0) return false; *c = q; *r = (double)(i - P0) - DR[j]; return true; }
static int64_t near_(double r, double c) { const int64_t i = (int64_t)floor(r + .5), k = (int64_t)floor(c + .5); return i < 0 || k < 0 || i >= H || k >= W || R[k] < 0 || i >= R[k] ? -1 : i * W + k; }   /* the old point that lies nearest, if it is one above the cut */
static int64_t old(int64_t j, int64_t i, int side) { double r, c; if (side == 1) return from(j, i, &r, &c) ? near_(r, c) : -1; const int64_t k = j - C0, q = i - P0; return k < 0 || k >= W || q < 0 || (R[k] >= 0 && q < R[k]) ? -1 : q * W + k; }
static bool just(int64_t o) { return G[o] == 1 && (!KD || KD[o] != 1); }   /* drawn only */
static double D2(const float *a, const float *b) { double s = 0; for (int d = 0; d < 3; d++) s += (double)(a[d] - b[d]) * (double)(a[d] - b[d]); return s; }
static void column_(int64_t j, void *v)
{
    (void)v; double r, c; int64_t ue = 0, ls = HN; const int64_t k = j - C0;   /* the first row that is not above any more, the first that is below */
    if (from(j, 0, &r, &c)) { const int64_t q = (int64_t)floor(c + .5); if (q >= 0 && q < W && R[q] >= 0) for (ue = HN; ue > 0 && old(j, ue - 1, 1) < 0; ue--); }
    if (k >= 0 && k < W) ls = P0 + (R[k] >= 0 ? R[k] : 0);
    if (ue > ls) {   /* both claim rows: the cut where the fewest followed points go */
        int64_t n = 0, best, at = ls; for (int64_t i = ls; i < ue; i++) { const int64_t o = old(j, i, 1); n += o >= 0 && fol(o); } best = n; int64_t last = ls;
        for (int64_t i = ls; i < ue; i++) { const int64_t o = old(j, i, 1), u = old(j, i, 2); n -= o >= 0 && fol(o); n += u >= 0 && fol(u); if (n < best) best = n, at = last = i + 1; else if (n == best && last == i) last = i + 1; }
        ue = ls = (at + last) / 2; lost += best, LF[j] = (int32_t)best;
    }
    if (SRC[j] >= 0 || (k >= 0 && k < W && R[k] >= 0)) {   /* ground drawn across the cut goes */
        while (ue > 0) { const int64_t o = old(j, ue - 1, 1); if (o >= 0 && G[o] && !just(o)) break; drawn += o >= 0 && G[o]; ue--; }
        while (ls < HN) { const int64_t o = old(j, ls, 2); if (o >= 0 && G[o] && !just(o)) break; drawn += o >= 0 && G[o]; ls++; }
    }
    UP[j] = (int32_t)ue, LO[j] = (int32_t)ls;
    for (int64_t i = 0; i < ue; i++) {
        const int64_t o = old(j, i, 1); float *p = Y[i * WN + j]; if (o < 0) continue; if (X[o][0] != X[o][0]) { if (G[o]) NG[i * WN + j] = G[o], WH[i * WN + j] = 1; continue; } from(j, i, &r, &c); memcpy(p, X[o], 12); NG[i * WN + j] = G[o], WH[i * WN + j] = 1;
        const int64_t a = (int64_t)floor(r), b = (int64_t)floor(c); const float f = (float)(r - (double)a), g = (float)(c - (double)b); if (a < 0 || (f == 0 && g == 0)) continue;
        const int64_t a1 = f > 0 ? a + 1 : a, b1 = g > 0 ? b + 1 : b; if (a1 >= H || b1 >= W || R[b] < 0 || R[b1] < 0 || a1 >= R[b] || a1 >= R[b1]) continue; const float *q[4] = {X[a * W + b], X[a * W + b1], X[a1 * W + b], X[a1 * W + b1]}; bool ok = true; for (int m = 0; m < 4; m++) ok = ok && q[m][0] == q[m][0] && D2(q[m], X[o]) < 64;   /* (neighbours on one sheet: under 16 voxels away) */
        if (ok) for (int d = 0; d < 3; d++) p[d] = (1 - f) * ((1 - g) * q[0][d] + g * q[1][d]) + f * ((1 - g) * q[2][d] + g * q[3][d]);
    }
    for (int64_t i = ls; i < HN; i++) { const int64_t o = old(j, i, 2); if (o >= 0) { memcpy(Y[i * WN + j], X[o], 12); NG[i * WN + j] = G[o], WH[i * WN + j] = 2; } }
    if (ue > 0 && ls < HN && ls > ue && ls - ue <= FILL) { const float *a = Y[(ue - 1) * WN + j], *b = Y[ls * WN + j]; const double d = sqrt(D2(a, b)) * CELL, e = (double)(ls - ue + 1) * fabs(ROWZ); if (a[0] == a[0] && b[0] == b[0] && d < 1.5 * e + 16) for (int64_t i = ue; i < ls; i++) { const float t = (float)(i - ue + 1) / (float)(ls - ue + 1); for (int q = 0; q < 3; q++) Y[i * WN + j][q] = a[q] + t * (b[q] - a[q]); NG[i * WN + j] = 1, WH[i * WN + j] = 3; filled++; } }
}
static int cmpd(const void *a, const void *b) { const double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }
static void area(const char *when, const uint8_t *g, int64_t n) { int64_t a[4] = {0}; for (int64_t i = 0; i < n; i++) a[g[i] & 3]++; printf("%s: points trusted %lld, likely %lld, drawn %lld\n", when, (long long)a[3], (long long)a[2], (long long)a[1]); }
static void seam(const char *when, const float (*P)[3], const uint8_t *g, int64_t h, int64_t w, bool now)   /* how far do the two sides miss one another? */
{
    double *e = xm(8 * (size_t)w); int64_t n = 0; for (int64_t c = 0; c < w; c++) { int64_t a = now ? UP[c] : R[c], b = now ? LO[c] : R[c]; if (a <= 0 || b < 0) continue; while (a > 0 && !(g[(a - 1) * w + c] >= 2 && P[(a - 1) * w + c][0] == P[(a - 1) * w + c][0])) a--; while (b < h && !(g[b * w + c] >= 2 && P[b * w + c][0] == P[b * w + c][0])) b++; if (!a || b >= h || b - a > 40) continue;
        const float *p = P[(a - 1) * w + c], *q = P[b * w + c]; double y0, x0, y1, x1; mid(p[0] * CELL - .5, &y0, &x0), mid(q[0] * CELL - .5, &y1, &x1); e[n++] = hypot(q[1] * CELL - .5 - y1, q[2] * CELL - .5 - x1) - hypot(p[1] * CELL - .5 - y0, p[2] * CELL - .5 - x0); }
    qsort(e, (size_t)n, 8, cmpd); if (n) printf("%s, %lld columns whose sides lie within 40 rows: the lower side lies %.1f voxels further out than the upper (middle; quarters %.1f to %.1f)\n", when, (long long)n, e[n / 2], e[n / 4], e[3 * n / 4]); free(e);
}
static void put(const char *ext, const void *p, size_t n) { char s[900]; snprintf(s, sizeof s, "%s.%s", OUTF, ext); FILE *f = uw_new(s, "wb"); if (fwrite(p, 1, n, f) != n) die("disk full?", s); uw_end(f, s); }
static const uint8_t *PA; static uint8_t *PO; static int64_t Ph, Pw, PW, PY; static double PER; static bool TURN; static _Atomic int64_t seen;   /* the picture: rows, columns, the new one's columns, first row of the band being made */
static void picrow_(int64_t i, void *v)
{
    (void)v; uint8_t *L = PO + i * PW; const double r = (double)(PY + i) / PER, e = .5; int64_t got = 0;
    for (int64_t x = 0; x < PW; x++) {
        const double c = (double)x / PER; int64_t j = (int64_t)floor(c + .5); j = j < 0 ? 0 : j >= WN ? WN - 1 : j; double a, b; uint8_t *o = L + (TURN ? PW - 1 - x : x);   /* a, b: the old place, in nodes */
        if (r < (double)UP[j] - e) { int64_t k = (int64_t)floor(c); k = k < 0 ? 0 : k > WN - 2 ? WN - 2 : k; double t = c - (double)k; if (SRC[k] < 0 || SRC[k + 1] < 0) k = j, t = 0; b = SRC[k] + t * (SRC[k + (t != 0)] - SRC[k]), a = r - (double)P0 - (DR[k] + t * (DR[k + (t != 0)] - DR[k])); }
        else if (r >= (double)LO[j] - e) b = c - (double)C0, a = r - (double)P0; else { *o = 0; continue; }
        double py = a * PER, px = b * PER; if (fabs(py - rint(py)) < 1e-3) py = rint(py); if (fabs(px - rint(px)) < 1e-3) px = rint(px); const int64_t y0 = (int64_t)floor(py), x0 = (int64_t)floor(px); const double fy = py - (double)y0, fx = px - (double)x0; double s = 0; bool all = true;
        #define PX(y, x) ((y) < 0 || (x) < 0 || (y) >= Ph || (x) >= Pw ? 0 : PA[(y) * Pw + (TURN ? Pw - 1 - (x) : (x))])
        for (int m = 0; m < 4; m++) { const double q = (m & 2 ? fy : 1 - fy) * (m & 1 ? fx : 1 - fx); if (q == 0) continue; const int z = PX(y0 + (m >> 1), x0 + (m & 1)); if (!z) all = false; s += q * z; }
        if (!all) s = PX((int64_t)floor(py + .5), (int64_t)floor(px + .5));
        *o = (uint8_t)(s + .5); got += *o > 0;
    }
    seen += got;
}
static int pic(int argc, char **argv)
{
    if (argc < 8) return fprintf(stderr, "usage: the head of uwmove.c\n"), 2; Ph = atoll(argv[4]), Pw = atoll(argv[5]), PER = 1; for (int i = 8; i + 1 < argc; i += 2) if (!strcmp(argv[i], "--per")) PER = atof(argv[i + 1]); else if (!strcmp(argv[i], "--turned")) TURN = atoi(argv[i + 1]); else die("what is", argv[i]);
    FILE *f = fopen(argv[6], "rb"); int64_t n[6]; if (!f || fread(n, 8, 6, f) != 6) die("cannot read", argv[6]); HN = n[0], WN = n[1], P0 = n[2], C0 = n[3], H = n[4], W = n[5]; SRC = xm(4 * (size_t)WN), DR = xm(4 * (size_t)WN), UP = xm(4 * (size_t)WN), LO = xm(4 * (size_t)WN);
    if (fread(SRC, 4, (size_t)WN, f) != (size_t)WN || fread(DR, 4, (size_t)WN, f) != (size_t)WN || fread(UP, 4, (size_t)WN, f) != (size_t)WN || fread(LO, 4, (size_t)WN, f) != (size_t)WN) die("a short plan:", argv[6]); fclose(f);
    if (fabs((double)Ph / PER - (double)H) > 2 || fabs((double)Pw / PER - (double)W) > 2) die("the picture is not as large as the strip: --per?", argv[3]);
    const size_t all = (size_t)(Ph * Pw);
#ifdef _WIN32
    { uint8_t *a = xm(all); f = fopen(argv[3], "rb"); if (!f || fread(a, 1, all, f) != all) die("cannot read all of", argv[3]); fclose(f); PA = a; }
#else
    { const int d = open(argv[3], O_RDONLY); struct stat st; if (d < 0 || fstat(d, &st) || (size_t)st.st_size != all) die("cannot read all of", argv[3]); void *a = mmap(nullptr, all, PROT_READ, MAP_SHARED, d, 0); if (a == MAP_FAILED) die("cannot map", argv[3]); close(d); PA = a; }   /* (a map of a whole scroll is larger than the memory may be) */
#endif
    const int64_t hn = Ph + llround((double)(HN - H) * PER), BD = 256; PW = Pw + llround((double)(WN - W) * PER); PO = xm((size_t)(BD * PW)); FILE *o = uw_new(argv[7], "wb"); for (PY = 0; PY < hn; PY += BD) { const int64_t m = hn - PY < BD ? hn - PY : BD; uw_par_for(m, picrow_, nullptr); if (fwrite(PO, 1, (size_t)(m * PW), o) != (size_t)(m * PW)) die("disk full?", argv[7]); }
    uw_end(o, argv[7]); printf("uw move: %s: %lld x %lld pixels, %lld with a value; before %lld x %lld\n", argv[7], (long long)hn, (long long)PW, (long long)seen, (long long)Ph, (long long)Pw); return 0;
}
int cmd_move(int argc, char **argv);
int cmd_move(int argc, char **argv)
{
    if (argc >= 3 && !strcmp(argv[2], "--pic")) return pic(argc, argv);
    if (argc < 5) return fprintf(stderr, "usage: the head of uwmove.c\n"), 2; MF = argv[2], OUTF = argv[4]; const char *cf = nullptr;
    for (int i = 5; i + 1 < argc; i += 2) if (!strcmp(argv[i], "--slip")) cf = argv[i + 1]; else if (!strcmp(argv[i], "--band")) BAND = atoll(argv[i + 1]); else if (!strcmp(argv[i], "--smooth")) SM = atoll(argv[i + 1]); else if (!strcmp(argv[i], "--fill")) FILL = atoll(argv[i + 1]); else if (!strcmp(argv[i], "--seam")) SEAM = atoll(argv[i + 1]); else die("what is", argv[i]);
    FILE *f = fopen(MF, "rb"); static char hd[1 << 16], tx[200]; if (!f || !fgets(hd, sizeof hd, f)) die("cannot read", MF); H = atoll(js(hd, "h")), W = atoll(js(hd, "w")), B = atoll(js(hd, "block")), SC = strtof(js(hd, "scale"), nullptr); NB = (W + B - 1) / B;
    double u0 = 0, v0 = 0, Q = 4; if (strstr(hd, "\"txt\":")) { const char *p = strchr(js(hd, "txt"), '"'); if (sscanf(p + 1, "%*d %*d %lf %lf %lf", &u0, &v0, &Q) != 3) die("the map's line txt", ""); }
    AT = xm(8 * (size_t)NB), ZL = xm(8 * (size_t)NB); int64_t at = ftello(f); { const char *s = strchr(js(hd, "xyz"), '['); for (int64_t i = 0; i < NB; i++) { char *e; ZL[i] = strtoll(s + 1, &e, 10), AT[i] = at, at += ZL[i], s = e; } }
    X = xm(12 * (size_t)(H * W)); uw_par_for(NB, load_, nullptr);
    /* the layers: their names and where they lie */
    struct { char n[16]; int64_t at, z; } M[32]; int nm = 0; { const char *s = strchr(js(hd, "maps"), '{'); for (s = s ? strchr(s, '"') : nullptr; s && nm < 32; nm++) { const char *e = strchr(s + 1, '"'); if (!e || e - s > 15) die("a layer without a name", ""); memcpy(M[nm].n, s + 1, (size_t)(e - s - 1)), M[nm].n[e - s - 1] = 0; char *q; M[nm].z = strtoll(strchr(e, ':') + 1, &q, 10), M[nm].at = at, at += M[nm].z; s = *q == ',' ? strchr(q, '"') : (nm++, nullptr); if (!s) break; } }
    for (int i = 0; i < nm; i++) { uint8_t **p = !strcmp(M[i].n, "g") ? &G : !strcmp(M[i].n, "two") ? &T2 : !strcmp(M[i].n, "kind") ? &KD : nullptr; if (p) { if (fseeko(f, M[i].at, SEEK_SET)) die("the map is short", ""); *p = unz(f, M[i].z, (size_t)(H * W)); } } if (!G) die("the map has no grades", "");
    { FILE *l = fopen(argv[3], "r"); char s[400]; int cap = 0; if (!l) die("cannot read", argv[3]); double a[3]; while (fgets(s, sizeof s, l)) if (sscanf(s, "%lf %lf %lf", a, a + 1, a + 2) == 3) { if (nln == cap) { cap = cap ? 2 * cap : 1024; if (!(LN = realloc(LN, 24 * (size_t)cap))) die("no memory", ""); } memcpy(LN[nln++], a, 24); } fclose(l); if (!nln) die("an empty centre line:", argv[3]); }
    R = xm(4 * (size_t)W); for (int64_t c = 0; c < W; c++) R[c] = -1; int k = 0;
    if (cf) { FILE *l = fopen(cf, "r"); char s[400]; if (!l) die("cannot read", cf); while (fgets(s, sizeof s, l)) { int id, c, r, q; if (sscanf(s, "%d %d %d %d", &id, &c, &r, &q) != 4) continue; if (c < 0 || c >= W || r < 1 || r >= H || !q || (k && q != k)) die("--slip: a cut outside the strip, or two cuts of different turns (one after the other):", s); k = q, R[c] = r; } fclose(l); for (int64_t c = 1, a = -1; c <= W; c++) { if (c < W && R[c] < 0) { if (R[c - 1] >= 0) a = c - 1; } else if (c < W && a >= 0 && R[c - 1] < 0 && c - a <= 64) { for (int64_t q = a + 1; q < c; q++) R[q] = (int32_t)lrint(R[a] + (double)(R[c] - R[a]) * (double)(q - a) / (double)(c - a)); } } }
    { double *d = xm(8 * (size_t)(W / 97 + 1) * 64); int64_t n = 0; for (int64_t c = 0; c < W; c += 97) for (int64_t i = 0, m = 0; i + 8 < H && m < 64; i += H / 64 + 1) if (fol(i * W + c) && fol((i + 8) * W + c)) d[n++] = (X[(i + 8) * W + c][0] - X[i * W + c][0]) * CELL / 8, m++; if (!n) die("nothing is followed on this strip", ""); qsort(d, (size_t)n, 8, cmpd); ROWZ = d[n / 2]; free(d); if (fabs(ROWZ) < 1) die("the rows of this strip do not run along the scroll's height", ""); }
    const double STEP = Q * CELL; area("before", G, H * W); WN = W; HN = H;
    double *sh = nullptr, *dr = nullptr;
    if (k) {
        SD = xm(sizeof *SD * (size_t)W); uw_par_for(W, sides_, nullptr);
        /* both sides' angles, carried along the strip; which way they run */
        int64_t ca = -1, cb = -1; for (int64_t c = 0; c < W; c++) if (R[c] >= 0) { if (ca < 0) ca = c; cb = c; } double way = 0; for (int64_t c = ca; c + 8 <= cb; c += 8) for (int q = 0; q < 2; q++) if (SD[c].n[q] && SD[c + 8].n[q]) way += wrapd(SD[c + 8].t[q] - SD[c].t[q]) > 0 ? 1 : -1; const double S = way > 0 ? 1 : -1;
        double *A[2] = {xm(8 * (size_t)W), xm(8 * (size_t)W)}, a = 0, rad = 0; int64_t was = -1, far = 0; for (int64_t c = 0; c < W; c++) A[0][c] = A[1][c] = NAN;
        for (int64_t c = ca; c <= cb; c++) { const side *s = SD + c; if (!s->n[0] && !s->n[1]) continue; if (was < 0) a = s->n[1] ? s->t[1] : s->t[0], rad = s->r; else a += S * (double)(c - was) * STEP / ((rad + s->r) / 2); double m = 0; int n = 0; for (int q = 0; q < 2; q++) if (s->n[q]) { A[q][c] = a + wrapd(s->t[q] - a); m += A[q][c], n++; } far += n == 2 && fabs(A[0][c] - A[1][c]) > 1; a = m / n, rad = s->r, was = c; }
        /* each side against the strip's mean turning, made even; then back */
        double *ramp = xm(8 * (size_t)W), rr = 0; for (int64_t c = ca; c <= cb; c++) { if (SD[c].r > 0) rr = SD[c].r; ramp[c] = c > ca ? ramp[c - 1] + (rr > 0 ? S * STEP / rr : 0) : 0; }
        const int64_t nc = cb - ca + 1; for (int q = 0; q < 2; q++) { for (int64_t c = ca; c <= cb; c++) A[q][c] -= ramp[c]; even(A[q] + ca, nc, SM, q ? "the ground below the cut" : "the ground above the cut"); for (int64_t c = ca; c <= cb; c++) A[q][c] = S * (A[q][c] + ramp[c]); } for (int q = 0; q < 2; q++) for (int64_t c = ca + 1; c <= cb; c++) if (A[q][c] <= A[q][c - 1]) A[q][c] = A[q][c - 1] + 1e-7;
        /* column c below the cut: which column above has its angle less k turns? how far is that? */
        sh = xm(8 * (size_t)W); int64_t p = ca, f0 = -1, f1 = -1; const double by = 2 * M_PI * k; for (int64_t c = ca; c <= cb; c++) { const double t = A[1][c] - by; sh[c] = NAN; if (t < A[0][ca] || t > A[0][cb]) continue; while (p < cb && A[0][p + 1] < t) p++; while (p > ca && A[0][p] > t) p--; sh[c] = (double)c - ((double)p + (p < cb ? (t - A[0][p]) / (A[0][p + 1] - A[0][p]) : 0)); if (f0 < 0) f0 = c; f1 = c; } if (f0 < 0 || f1 - f0 < 64) die("the cut is shorter than a turn: nothing of it can be moved", "");
        { double *len = xm(8 * (size_t)(f1 - f0 + 1)); for (int64_t c = f0; c <= f1; c++) { if (sh[c] != sh[c]) die("the angles beside the cut run to and fro", ""); len[c - f0] = sh[c]; } turnmean(sh + f0, f1 - f0 + 1, len); free(len); }   /* the ground above the cut is one sheet that lies flat: it is moved, not bent to follow how the two parts of the scroll lean against one another */
        const int64_t g0 = llround(fmin(fmax(fabs(sh[f0]), 64), (double)(f1 - f0))), g1 = llround(fmin(fmax(fabs(sh[f1]), 64), (double)(f1 - f0))); const double s0 = (sh[f0 + g0] - sh[f0]) / (double)g0, s1 = (sh[f1] - sh[f1 - g1]) / (double)g1;   /* beyond what is known: as it goes over the last turn */
        #define SH(c) ((c) < f0 ? sh[f0] + s0 * (double)((c) - f0) : (c) > f1 ? sh[f1] + s1 * (double)((c) - f1) : sh[c])
        int64_t lo = 0, hi = W - 1; while ((double)(hi + 1) - SH(hi + 1) <= (double)cb) hi++; while ((double)(lo - 1) - SH(lo - 1) >= (double)ca) lo--; C0 = -lo, WN = hi - lo + 1;
        SRC = xm(4 * (size_t)WN), DR = xm(4 * (size_t)WN); dr = xm(8 * (size_t)WN); double l0 = 1e9, l1 = -1e9; for (int64_t j = 0; j < WN; j++) { const int64_t c = j - C0; const double q = (double)c - SH(c); SRC[j] = q < (double)ca || q > (double)cb ? -1 : (float)q; dr[j] = NAN; if (SRC[j] < 0) continue; const double s = SH(c); l0 = fmin(l0, s), l1 = fmax(l1, s); const int64_t o = (int64_t)floor(q + .5); if (c >= ca && c <= cb && SD[c].n[1] && SD[o].n[0]) dr[j] = (double)(R[c] - R[o]) + (SD[o].z[0] - SD[c].z[1]) / ROWZ; }
        int64_t h0 = -1, h1 = -1; for (int64_t j = 0; j < WN; j++) if (dr[j] == dr[j]) { if (h0 < 0) h0 = j; h1 = j; } if (h0 < 0) die("nothing is known of", "the heights beside the cut"); even(dr + h0, h1 - h0 + 1, SM, "the heights beside the cut"); { double *len = xm(8 * (size_t)WN); for (int64_t j = h0; j <= h1; j++) len[j] = SH(j - C0); turnmean(dr + h0, h1 - h0 + 1, len + h0); free(len); }
        for (int64_t j = 0; j < WN; j++) if (j < h0 || j > h1) { const int64_t e = j < h0 ? h0 : h1; dr[j] = dr[e] * SH(j - C0) / SH(e - C0); }   /* (a row that runs aslant: as the turn is longer) */
        double lowest = 0, d0 = 1e9, d1 = -1e9; for (int64_t j = 0; j < WN; j++) { DR[j] = (float)dr[j]; if (SRC[j] >= 0) lowest = fmin(lowest, dr[j]), d0 = fmin(d0, dr[j]), d1 = fmax(d1, dr[j]); } P0 = (int64_t)ceil(-lowest); HN = H + P0;
        printf("uw move: %+d turn%s above the cut, columns %lld to %lld; the strip is wound %+.0f; the two sides were over 1 radian apart in %lld columns\nmoved by %.0f to %.0f columns, %+.1f to %+.1f rows; the strip grows from %lld x %lld to %lld x %lld (%lld rows and %lld columns come first)\n", k, abs(k) > 1 ? "s" : "", (long long)ca, (long long)cb, S, (long long)far, l0, l1, d0, d1, (long long)H, (long long)W, (long long)HN, (long long)WN, (long long)P0, (long long)C0);
        seam("before", (const float (*)[3])X, G, H, W, false);
    } else { SRC = xm(4 * (size_t)WN), DR = xm(4 * (size_t)WN); for (int64_t j = 0; j < WN; j++) SRC[j] = -1; }
    UP = xm(4 * (size_t)WN), LO = xm(4 * (size_t)WN), LF = xm(4 * (size_t)WN); Y = xm(12 * (size_t)(HN * WN)); for (int64_t i = 0; i < HN * WN; i++) Y[i][0] = Y[i][1] = Y[i][2] = NAN; NG = xm((size_t)(HN * WN)), WH = xm((size_t)(HN * WN)); uw_par_for(WN, column_, nullptr);
    area("after", NG, HN * WN); if (k) printf("followed points lost where the two sides lie over one another: %lld; drawn ground across the cut left out: %lld, drawn anew: %lld\n", (long long)lost, (long long)drawn, (long long)filled), seam("after", (const float (*)[3])Y, NG, HN, WN, true);
    put("xyz.f4", Y, 12 * (size_t)(HN * WN)); snprintf(tx, sizeof tx, "%lld %lld %g %g %g\n", (long long)HN, (long long)WN, u0 - (double)C0 * Q, v0 - (double)P0 * Q, Q); put("txt", tx, strlen(tx));
    for (int m = 0; m < nm; m++) {
        const int q = strcmp(M[m].n, "x") ? 1 : 4; const int64_t h = (H + q - 1) / q, w = (W + q - 1) / q, hn = (HN + q - 1) / q, wn = (WN + q - 1) / q; char e[24]; snprintf(e, sizeof e, "%s.u8", M[m].n); if (!strcmp(M[m].n, "g")) { put(e, NG, (size_t)(HN * WN)); continue; }
        if (fseeko(f, M[m].at, SEEK_SET)) die("the map is short", ""); uint8_t *a = unz(f, M[m].z, (size_t)(h * w)), *b = xm((size_t)(hn * wn));
        for (int64_t i = 0; i < hn; i++) for (int64_t j = 0; j < wn; j++) { const int64_t y = i * q, x = j * q; const uint8_t s = WH[y * WN + x]; if (s == 3) { b[i * wn + j] = !strcmp(M[m].n, "kind") ? 2 : 0; continue; } const int64_t o = old(x, y, y < UP[x] ? 1 : 2); if (o < 0 || (y >= UP[x] && y < LO[x])) continue; const int64_t r = o / W, c = o % W; b[i * wn + j] = a[r / q * w + c / q]; }
        put(e, b, (size_t)(hn * wn)); free(a), free(b);
    }
    fclose(f); if (k) { uint8_t *s = xm((size_t)(HN * WN)); for (int64_t j = 0; j < WN; j++) if (UP[j] > 0 && LO[j] < HN && WH[(UP[j] - 1) * WN + j] == 1) for (int64_t i = UP[j] - SEAM < 0 ? 0 : UP[j] - SEAM; i < LO[j] + SEAM && i < HN; i++) s[i * WN + j] = NG[i * WN + j] > 0 ? LF[j] > 0 ? 2 : 1 : 0; put("seam.u8", s, (size_t)(HN * WN)); }
    { char s[900]; snprintf(s, sizeof s, "%s.plan", OUTF); FILE *o = uw_new(s, "wb"); const int64_t n[6] = {HN, WN, P0, C0, H, W}; fwrite(n, 8, 6, o), fwrite(SRC, 4, (size_t)WN, o), fwrite(DR, 4, (size_t)WN, o), fwrite(UP, 4, (size_t)WN, o), fwrite(LO, 4, (size_t)WN, o), fwrite(LF, 4, (size_t)WN, o); uw_end(o, s); }
    return 0;
}
