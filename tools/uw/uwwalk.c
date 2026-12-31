/* uw walk OUT.wv LINE VOTES [--sense -1] [--every 8] [--pic Z,OUT] [--flat 1] [--truth VOL]
   How well the cells that the strip did not read follow their own sheet. In a plane the unread papyrus (kinds 2, 3, 4, 7) that hangs together (8 neighbours) is one patch. The angle round the centre line is carried along it from cell to cell, so that
   number = winding - sense x angle / 2 pi has one value on a sheet, over as many turns as it runs. The read cells at a patch's rim are its ends. Do nine tenths of them agree within a quarter turn, the patch's own numbers must lie among them:
   one that is further than .25 (.5) of a turn outside is wrong, whatever the fill thought. Where the ends do not agree nothing is said of the patch, only its size, and whether ends a turn apart lie side by side (two sheets that touch) or not (one sheet, broken).
   Read papyrus lies at every depth of its sheet, and in pressed ground one sheet goes over into the next: so v3's phase, which says how deep, is carried along too, step by step, never its whole turns (--flat 1: only the angle).
   between: the ends lie apart (over a third of the patch's size); one end: a loose piece, held on one side. --pic: a plane as bytes, NY x NX: 0 no papyrus, 1 read, 2 no end, 3 sheets side by side, 4 one end, 5 between, 6 ends less than a turn apart, 7 one sheet broken; +8 over .25, +16 over .5.
   --truth: another volume of the same box, that read cells which this one was not given: is the measure right about them? */
#include <math.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "uwpar.h"
int64_t uw_layer(const char *vol, int64_t *pl, int64_t h[8], int32_t **w, uint8_t **k); int8_t *uw_phase(const char *dir, const int64_t o[3], const int64_t n[3]); uint8_t *uw_papyrus(const char *dir, const int64_t o[3], int64_t at[3], int64_t dim[3]);
static _Noreturn void die(const char *a, const char *b) { fprintf(stderr, "uw walk: %s %s\n", a, b), exit(1); }
static void *xm(size_t n) { void *p = calloc(n ? n : 1, 1); if (!p) die("no memory", ""); return uw_got(p, n); }
enum { BANDS = 6, WHAT = 6, TILE = 8 }; static const float EDGE[BANDS] = {100, 200, 400, 800, 1200, 1e9f};   /* cells from the centre line */
typedef struct { int64_t cells, k4, q, h, q4, red; } tally; static tally TT[BANDS][WHAT]; static int64_t RD[BANDS]; static pthread_mutex_t TM = PTHREAD_MUTEX_INITIALIZER;
typedef struct { uint8_t *p; int8_t *f; int64_t z, oy, ox, ny, nx, at[3], n[3]; } paps;   /* a slab's papyrus, a bit a cell, as it lies in the layer's box */
typedef struct { const int32_t *w, *tw; const uint8_t *k, *tk; int64_t h[8]; const paps *a, *b; const char *pic; int64_t pz, every; } job; static _Atomic int64_t TR[WHAT][2][2], TK[8][3];   /* against a volume that read them: called wrong, is wrong; by kind: all, over .25, over .5 */
static _Atomic int64_t MV[2][42];   /* how far, half cells, the place where one sheet goes over into the next is from the true one: all kinds, and where both sides are kind 7 */
static _Atomic int64_t K7[WHAT][3];   /* kind 7 without the marks +32 and +128, which is what a net may learn from: all, over .25, over .5 */
static int64_t PN[WHAT];   /* patches of each kind of over 20 cells */
static double (*UL)[3]; static int UN; static float SENSE = -1; static bool FLAT;
static bool on(const paps *a, int64_t z, int64_t y, int64_t x) { z -= a->z + a->at[0], y -= a->at[1], x -= a->at[2]; if (z < 0 || z >= a->n[0] || y < 0 || y >= a->n[1] || x < 0 || x >= a->n[2]) return false; return a->p[(z * a->n[1] + y) * ((a->n[2] + 7) / 8) + (x >> 3)] >> (7 - (x & 7)) & 1; }
static int byf(const void *a, const void *b) { const float x = *(const float *)a, y = *(const float *)b; return (x > y) - (x < y); }
static void plane_(int64_t j, void *v)
{
    const job *b = v; const int64_t z = j * b->every, ny = b->h[2], nx = b->h[3], P = ny * nx, zz = b->h[0] + z; const int32_t *w = b->w + z * P; const uint8_t *k = b->k + z * P; if (z >= b->h[1]) return; const paps *a = b->b && zz >= b->b->z ? b->b : b->a; if (!a) return; const int8_t *f = a->f ? a->f + (zz - a->z) * P : nullptr;
    const double hz = 2 * (double)zz + .5; int u = 0; while (u + 1 < UN && UL[u + 1][0] < hz) u++; const int q = u + 1 < UN ? u + 1 : u; const double t = q == u ? 0 : fmin(1, fmax(0, (hz - UL[u][0]) / (UL[q][0] - UL[u][0])));
    const float cy = (float)((UL[u][1] + t * (UL[q][1] - UL[u][1]) - (double)b->h[6] - .5) / 2), cx = (float)((UL[u][2] + t * (UL[q][2] - UL[u][2]) - (double)b->h[7] - .5) / 2);
    uint8_t *s = xm((size_t)P), *out = b->pic && b->pz == zz ? xm((size_t)P) : nullptr; float *L = xm(4 * (size_t)P); const int64_t tx = nx / TILE + 3; int32_t *mark = xm(4 * (size_t)(tx * (ny / TILE + 3))), *RI = nullptr, id = 0; int64_t pn[WHAT] = {0}; int32_t *Q = xm(4 * (size_t)P); int64_t cap = 1 << 16; RI = xm(4 * (size_t)cap); float *R = xm(4 * (size_t)cap), *Y = xm(4 * (size_t)cap); tally T[BANDS][WHAT] = {0}; int64_t rd[BANDS] = {0};
    #define BAND(y, x) ({ const float r_ = hypotf((float)(y) - cy, (float)(x) - cx); int c_ = 0; while (r_ > EDGE[c_]) c_++; c_; })
    #define ANG(y, x) (atan2f((float)(y) - cy, (float)(x) - cx) * (float)(.5 / M_PI))
    for (int64_t y = 0; y < ny; y++) for (int64_t x = 0; x < nx; x++) { const int64_t i = y * nx + x; const int c = k[i] & 7; if (c == 5 || c == 6 || !on(a, zz, y, x)) continue; s[i] = c < 2 ? 3 : 1; if (c < 2) rd[BAND(y, x)]++; if (out) out[i] = c < 2; }
    for (int64_t i0 = 0; i0 < P; i0++) if (s[i0] == 1) {
        int64_t e = 0, g = 0, r = 0, lo[2] = {ny, nx}, hi[2] = {0}, rl[2] = {ny, nx}, rh[2] = {0}; bool loop = false; Q[e++] = (int32_t)i0, s[i0] = 2, L[i0] = SENSE * ANG(i0 / nx, i0 % nx) + (f ? (float)f[i0] / 254 : 0);
        while (g < e) {
            const int64_t i = Q[g++], y = i / nx, x = i % nx; if (y < lo[0]) lo[0] = y; if (y > hi[0]) hi[0] = y; if (x < lo[1]) lo[1] = x; if (x > hi[1]) hi[1] = x;
            for (int64_t dy = -1; dy < 2; dy++) for (int64_t dx = -1; dx < 2; dx++) {
                const int64_t yy = y + dy, xx = x + dx, n = yy * nx + xx; if (yy < 0 || yy >= ny || xx < 0 || xx >= nx || !s[n] || n == i) continue; float d = ANG(yy, xx) - ANG(y, x); d = SENSE * (d - rintf(d)); if (f && f[n] && f[i]) { const float q = (float)(f[n] - f[i]) / 254; d += q - rintf(q); }   /* what a step along the sheet, and through its thickness, adds */
                if (s[n] == 2) { if (fabsf(L[n] - L[i] - d) > .5f) loop = true; continue; } if (s[n] == 1) { s[n] = 2, L[n] = L[i] + d, Q[e++] = (int32_t)n; continue; }
                if (r == cap) { cap *= 2; R = realloc(R, 4 * (size_t)cap); Y = realloc(Y, 4 * (size_t)cap), RI = realloc(RI, 4 * (size_t)cap); if (!R || !Y || !RI) die("no memory", ""); } Y[r] = R[r] = (float)(w[n] / 65536.) - L[i] - d, RI[r++] = (int32_t)n; if (yy < rl[0]) rl[0] = yy; if (yy > rh[0]) rh[0] = yy; if (xx < rl[1]) rl[1] = xx; if (xx > rh[1]) rh[1] = xx;
            }
        }
        int what = 0; float p = 0, m = 0; if (r) { qsort(R, (size_t)r, 4, byf); p = R[r / 20], m = R[r - 1 - r / 20]; what = loop || m - p > .25f ? 1 : 3 * hypotf((float)(rh[0] - rl[0]), (float)(rh[1] - rl[1])) < hypotf((float)(hi[0] - lo[0]), (float)(hi[1] - lo[1])) ? 2 : 3; }
        if (what == 1) {   /* do its ends differ by less than a turn; or is it two sheets side by side; or one sheet, broken along its way? */
            if (m - p < .75f && !loop) what = 4; else { id++; for (int64_t q = 0; q < r; q++) if (Y[q] < p + .3f) mark[(RI[q] / nx / TILE + 1) * tx + RI[q] % nx / TILE + 1] = id; bool by = false; for (int64_t q = 0; q < r && !by; q++) if (Y[q] > p + .6f) { const int64_t c = (RI[q] / nx / TILE + 1) * tx + RI[q] % nx / TILE + 1; for (int dy = -1; dy < 2; dy++) for (int dx = -1; dx < 2; dx++) by |= mark[c + dy * tx + dx] == id; } if (!by) what = 5; }
        }
        if (e > 20) pn[what]++;
        for (int64_t d = 0; d < e; d++) {
            const int64_t i = Q[d]; tally *o = &T[BAND(i / nx, i % nx)][what]; const bool four = (k[i] & 7) == 4; o->cells++, o->k4 += four; int c = 0; if (what == 2 || what == 3) { const float g = (float)(w[i] / 65536.) - L[i], far = g < p ? p - g : g - m; c = (far > .25f) + (far > .5f); o->q += c > 0, o->h += c > 1, o->q4 += c > 0 && four, o->red += c > 0 && (k[i] & 32); }
            if ((k[i] & 167) == 7) K7[what][0]++, K7[what][1] += c > 0, K7[what][2] += c > 1;
            if (b->tk && (b->tk[z * P + i] & 7) == 1) { const int64_t g = llabs((int64_t)w[i] - b->tw[z * P + i]); TR[what][c > 0][g > 16384]++; const int q = k[i] & 7; TK[q][0]++, TK[q][1] += g > 16384, TK[q][2] += g > 32768; }
            if (out) out[i] = (uint8_t)((what < 4 ? 2 + what : what + 2) + 8 * (c > 0) + 16 * (c > 1));
        }
    }
    if (b->tk) {   /* papyrus against papyrus, both sides kept back: true number changes between a cell and the next one outwards (along y or x, whichever is nearer to outwards) */
        const int32_t *tw = b->tw + z * P; const uint8_t *tk = b->tk + z * P; enum { FAR = 20 };
        #define NUM(v, y, x) floorf((float)((v)[(y) * nx + (x)] / 65536.) - SENSE * ANG(y, x) + .5f)
        for (int64_t y = FAR + 1; y + FAR + 1 < ny; y++) for (int64_t x = FAR + 1; x + FAR + 1 < nx; x++) {
            const int64_t i = y * nx + x; if ((tk[i] & 7) != 1 || (k[i] & 7) == 1 || !on(a, zz, y, x)) continue; const float ry = (float)y - cy, rx = (float)x - cx, rr = hypotf(ry, rx); if (rr < 30 || fabsf(ANG(y, x)) > .49f) continue;
            const int64_t dy = fabsf(ry) >= fabsf(rx) ? (ry > 0 ? 1 : -1) : 0, dx = dy ? 0 : rx > 0 ? 1 : -1, j = i + dy * nx + dx; if ((tk[j] & 7) != 1 || (k[j] & 7) == 1 || !on(a, zz, y + dy, x + dx)) continue;
            const float n0 = NUM(tw, y, x), n1 = NUM(tw, y + dy, x + dx); if (n1 != n0 + 1) continue; int best = 41; for (int d = 0; d < FAR && best == 41; d++) for (int s = -1; s < 2; s += 2) { const int64_t q = s * d; if (NUM(w, y + q * dy, x + q * dx) <= n0 && NUM(w, y + (q + 1) * dy, x + (q + 1) * dx) >= n1) { best = 2 * d * fmaxf(fabsf(ry), fabsf(rx)) / rr; break; } }
            MV[0][best]++; if ((k[i] & 7) == 7 && (k[j] & 7) == 7) MV[1][best]++;
        }
    }
    if (out) { char nm[900]; snprintf(nm, sizeof nm, "%s", b->pic); FILE *o = fopen(nm, "wb"); if (!o || fwrite(out, 1, (size_t)P, o) != (size_t)P) die("cannot write", nm); fclose(o); printf("uw walk: plane %lld (cells): %lld x %lld from %lld, %lld to %s\n", (long long)zz, (long long)ny, (long long)nx, (long long)b->h[6], (long long)b->h[7], nm); free(out); }
    pthread_mutex_lock(&TM); for (int d = 0; d < WHAT; d++) PN[d] += pn[d]; for (int c = 0; c < BANDS; c++) { RD[c] += rd[c]; for (int d = 0; d < WHAT; d++) { tally *o = &TT[c][d]; const tally *n = &T[c][d]; o->cells += n->cells, o->k4 += n->k4, o->q += n->q, o->h += n->h, o->q4 += n->q4, o->red += n->red; } } pthread_mutex_unlock(&TM);
    free(s), free(L), free(Q), free(R), free(Y), free(RI), free(mark);
}
int cmd_walk(int argc, char **argv);
int cmd_walk(int argc, char **argv)
{
    job b = {.every = 8, .pz = -1}; char pic[900] = ""; const char *tv = nullptr; for (int i = 5; i + 1 < argc; i += 2) { const char *o = argv[i], *v = argv[i + 1]; long long z; if (!strcmp(o, "--sense")) SENSE = (float)atof(v); else if (!strcmp(o, "--every")) b.every = atoi(v); else if (!strcmp(o, "--truth")) tv = v; else if (!strcmp(o, "--flat")) FLAT = atoi(v) != 0; else if (!strcmp(o, "--pic") && sscanf(v, "%lld,%899s", &z, pic) == 2) b.pz = z / 2, b.pic = pic; else die("what is", o); }
    if (argc < 5 || argc % 2 == 0 || b.every < 1) return fprintf(stderr, "usage: the head of uwwalk.c\n"), 2; FILE *f = fopen(argv[3], "r"); if (!f) die("cannot read", argv[3]); UL = xm(24 * 100000); while (UN < 100000 && fscanf(f, "%lf %lf %lf", UL[UN], UL[UN] + 1, UL[UN] + 2) == 3) UN++; fclose(f); if (!UN) die("no line in", argv[3]);
    char p[900], l[512]; int64_t zs[4097]; int ns = 0; long long zl; snprintf(p, sizeof p, "%s/slabs.tsv", argv[4]); if (!(f = fopen(p, "r"))) die("cannot read", p); while (ns < 4096 && fgets(l, sizeof l, f)) if (sscanf(l, "%*s %lld", &zl) == 1) zs[ns++] = zl / 2; fclose(f);
    paps A[2] = {0}; int32_t *w; uint8_t *k; int64_t pl = 0, planes = 0;
    while (uw_layer(argv[2], &pl, b.h, &w, &k)) {
        b.w = w, b.k = k, b.a = b.b = nullptr; int32_t *tw = nullptr; uint8_t *tk = nullptr; if (tv) { int64_t q = b.h[0], h[8]; if (!uw_layer(tv, &q, h, &tw, &tk) || memcmp(h, b.h, sizeof h)) die("not the same layers as", tv); b.tw = tw, b.tk = tk; } const paps *g[2] = {0}; int m = 0;
        for (int s = 0; s < ns && m < 2; s++) {   /* the one or two slabs of the votes that this layer lies in: each has its own papyrus */
            const int64_t end = s + 1 < ns ? zs[s + 1] : INT64_MAX; if (end <= b.h[0] || zs[s] >= b.h[0] + b.h[1]) continue; int c = 0; while (c < 2 && !(A[c].p && A[c].z == zs[s] && A[c].ny == b.h[2] && A[c].nx == b.h[3] && A[c].oy == b.h[6] && A[c].ox == b.h[7])) c++;
            if (c == 2) { c = m && g[0] == A ? 1 : 0; free(A[c].p), free(A[c].f), A[c].f = nullptr; const int64_t o[3] = {2 * zs[s], b.h[6], b.h[7]}; A[c].p = uw_papyrus(argv[4], o, A[c].at, A[c].n), A[c].z = zs[s], A[c].oy = o[1], A[c].ox = o[2], A[c].ny = b.h[2], A[c].nx = b.h[3]; if (!A[c].p) die("no papyrus in a slab of", argv[4]); if (!FLAT) { const int64_t n[3] = {A[c].at[0] + A[c].n[0], b.h[2], b.h[3]}; A[c].f = uw_phase(argv[4], o, n); } }
            g[m++] = A + c;
        }
        b.a = g[0], b.b = g[1]; if (b.pic && b.pz >= b.h[0] && b.pz < b.h[0] + b.h[1] && b.pz % b.every != b.h[0] % b.every) { job one = b; one.w += (b.pz - b.h[0]) * b.h[2] * b.h[3], one.k += (b.pz - b.h[0]) * b.h[2] * b.h[3], one.tk = nullptr, one.h[0] = b.pz, one.h[1] = 1; plane_(0, &one); }
        uw_par_for((b.h[1] + b.every - 1) / b.every, plane_, &b); planes += (b.h[1] + b.every - 1) / b.every; free(w), free(k), free(tw), free(tk);
    }
    printf("uw walk: %lld planes. Unread papyrus by its distance from the centre line; wrong: further than that outside its agreeing ends\ncells out | papyrus, 1e6 | unread | of the unread: between two ends, one end, ends disagree (by less than a turn; sheets side by side; one sheet broken), no end | between: wrong by .25, .5 | one end: .25, .5 | of the wrong: by phase, red\n", (long long)planes);
    for (int c = 0; c <= BANDS; c++) {
        tally t[WHAT] = {0}; int64_t rd = 0; for (int d = 0; d < BANDS; d++) if (d == c || c == BANDS) { rd += RD[d]; for (int e = 0; e < WHAT; e++) t[e].cells += TT[d][e].cells, t[e].q += TT[d][e].q, t[e].h += TT[d][e].h, t[e].q4 += TT[d][e].q4, t[e].red += TT[d][e].red; }
        const double un = (double)(t[0].cells + t[1].cells + t[2].cells + t[3].cells + t[4].cells + t[5].cells) + 1e-9, bt = (double)t[3].cells + 1e-9, on1 = (double)t[2].cells + 1e-9, wr = (double)(t[2].q + t[3].q) + 1e-9; char nm[40]; snprintf(nm, sizeof nm, c == BANDS ? "all" : c + 1 == BANDS ? "further" : "to %.0f", c < BANDS ? EDGE[c] : 0);
        printf("%-9s| %.2f | %.4f | %.4f %.4f %.4f (%.4f %.4f %.4f) %.4f | %.4f %.4f | %.4f %.4f | %.3f %.3f\n", nm, ((double)rd + un) / 1e6, un / ((double)rd + un), bt / un, on1 / un, (double)(t[1].cells + t[4].cells + t[5].cells) / un, (double)t[4].cells / un, (double)t[1].cells / un, (double)t[5].cells / un, (double)t[0].cells / un, (double)t[3].q / bt, (double)t[3].h / bt, (double)t[2].q / on1, (double)t[2].h / on1, (double)(t[2].q4 + t[3].q4) / wr, (double)(t[2].red + t[3].red) / wr);
    }
    printf("patches of over 20 cells: %lld between, %lld one end, %lld none; ends disagree: %lld by less than a turn, %lld sheets side by side, %lld one sheet broken\n", (long long)PN[3], (long long)PN[2], (long long)PN[0], (long long)PN[4], (long long)PN[1], (long long)PN[5]);
    { int64_t n = 0; for (int d = 0; d < WHAT; d++) n += K7[d][0]; printf("kind 7 without the marks +32 and +128: %lld cells; %.4f of them between two ends that agree, %.4f and %.4f of those wrong by .25 and .5; %.4f with one end, %.4f and %.4f\n", (long long)n, (double)K7[3][0] / (double)(n + !n), (double)K7[3][1] / ((double)K7[3][0] + 1e-9), (double)K7[3][2] / ((double)K7[3][0] + 1e-9), (double)K7[2][0] / (double)(n + !n), (double)K7[2][1] / ((double)K7[2][0] + 1e-9), (double)K7[2][2] / ((double)K7[2][0] + 1e-9)); }
    if (tv) { static const char *nm[WHAT] = {"no end", "side by side", "one end", "between", "less than a turn", "broken"}; printf("cells that %s read: called right and right, right but wrong, wrong but right, wrong and wrong (by .25)\n", tv); for (int d = 0; d < WHAT; d++) { const double s = (double)(TR[d][0][0] + TR[d][0][1] + TR[d][1][0] + TR[d][1][1]) + 1e-9; printf("  %-16s %9.0f | %.4f %.4f %.4f %.4f%s\n", nm[d], s, (double)TR[d][0][0] / s, (double)TR[d][0][1] / s, (double)TR[d][1][0] / s, (double)TR[d][1][1] / s, d == 2 || d == 3 ? "" : " (not judged)"); } for (int q = 1; q < 8; q++) if (TK[q][0]) printf("  kind %d: %lld cells, off by over .25 on %.4f, .5 on %.4f\n", q, (long long)TK[q][0], (double)TK[q][1] / (double)TK[q][0], (double)TK[q][2] / (double)TK[q][0]); }

    if (tv) for (int q = 0; q < 2; q++) { int64_t s = 0, c = 0; for (int d = 0; d < 42; d++) s += MV[q][d]; if (!s) continue; int m[2] = {41, 41}; for (int d = 0; d < 42; d++) { c += MV[q][d]; for (int e = 0; e < 2; e++) if (m[e] == 41 && (double)c >= (e ? .95 : .5) * (double)s) m[e] = d; } printf("where one sheet goes over into the next, %s: %lld places; off by %d voxels in the median, %d at the 95th percentile (41: 40 and over, or nowhere: %.4f)\n", q ? "both sides by their sheet" : "all kept back", (long long)s, m[0], m[1], (double)MV[q][41] / (double)s); }
    return 0;
}