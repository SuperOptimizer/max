/* pick.c: which patches of a laid sheet (laysheet.py) lie on the sheet that runs through there (docs/wsm.md, "The saw"). Where the count gave one turn to two sheets, both are laid in one place of the plane, their patches side by side, and the map, that takes the nearest patch, goes to and fro between them.
   Two patches within R cells of each other in the plane are tied: how far does each lie off the other's own plane, over the distance to the next sheet? That figure has two humps, at 0 and at .9, and a valley from .2 to .4 between: alike, the two want one answer; a sheet apart, not both stay.
   Patches with none a sheet off beside them, in pieces of LIM patches and over, are sound and stay. From there the answers spread over the ties until they stand; two that both go bind each other little (.3). What stays but hangs with nothing sound, and is under LIM itself, goes.
   int64_t pick(n, U, x, nr, E, sp, R, lim, threads, s, rims, say): s: 1 sound, .5 taken back when asked again, else the answer, -1 .. 1: over .3 stays. gcc -std=gnu2x -O3 -march=native -ffast-math -shared -fPIC -pthread -o bin/pick.so pick.c -lm */
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
static double clk(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec; }
typedef struct { int32_t q; int8_t w; } __attribute__((packed)) tie_t;
typedef struct { float u, v, x[3], n[3], e[6], s; int32_t id; } patch;   // 64 bytes, in the order of the bins
static int64_t N, NB, B0, B1, NF; static patch *P; static double RR; static int64_t *BS; static int32_t *LST, *PAR; static uint8_t *ST; static float *S0, *S1;
static int64_t *TS; static tie_t *TT; static int NT; static double CH[256];
typedef void job(int64_t, int64_t, int);
static job *JF; static int64_t JN, JS; static _Atomic int64_t JX;
static void *work(void *p) { int t = (int)(intptr_t)p; for (int64_t a; (a = atomic_fetch_add(&JX, JS)) < JN;) JF(a, a + JS < JN ? a + JS : JN, t); return nullptr; }
static void each(job *f, int64_t n) { pthread_t th[256]; JF = f; JN = n; JS = 4096; atomic_store(&JX, 0); for (int i = 0; i < NT; i++) if (pthread_create(&th[i], nullptr, work, (void *)(intptr_t)i)) abort(); for (int i = 0; i < NT; i++) pthread_join(th[i], nullptr); }
static inline int tie(int64_t p, int64_t q, float d2, float u, float v)   // -100 .. 100
{
    const patch *x = P + p, *y = P + q; float a = 0, b = 0;
    for (int k = 0; k < 3; k++) { float h = y->x[k] - x->x[k]; a += (h - x->e[k] * u - x->e[3 + k] * v) * x->n[k]; b += (h - y->e[k] * u - y->e[3 + k] * v) * y->n[k]; }
    a = fabsf(a); b = fabsf(b); float s = x->s < y->s ? x->s : y->s, h = (a < b ? a : b) / s; int f = d2 > 256;   // 256: over 16 cells the planes say less
    float lo = .35f, hi = f ? .7f : d2 < 64 ? .45f : .5f, w = h < lo ? 100 * (1 - h / lo) : h > hi ? -fminf(100, 20 + 320 * (h - hi)) : 0; return (int)(f ? .5f * w : w);
}
#define BESIDE(p, ...) do { float u_ = P[p].u, v_ = P[p].v; int64_t bu = (int64_t)(u_ / RR), bv = (int64_t)(v_ / RR); \
    for (int64_t y_ = bu ? bu - 1 : 0; y_ <= bu + 1 && y_ < B0; y_++) for (int64_t q = BS[y_ * B1 + (bv ? bv - 1 : 0)], z_ = BS[y_ * B1 + (bv + 2 < B1 ? bv + 2 : B1)]; q < z_; q++) { \
        float du = P[q].u - u_, dv = P[q].v - v_, d2 = du * du + dv * dv; if (q == (p) || d2 > R2) continue; __VA_ARGS__ } } while (0)
static float R2;
static void sound(int64_t a, int64_t b, int t) { (void)t; for (int64_t p = a; p < b; p++) { int bad = 0; BESIDE(p, { if (d2 < 256 && tie(p, q, d2, du, dv) < -10) { bad = 1; break; } }); ST[p] = !bad; } }
static void count(int64_t a, int64_t b, int t) { (void)t; for (int64_t i = a; i < b; i++) { int64_t p = LST[i], n = 0; BESIDE(p, { n += tie(p, q, d2, du, dv) != 0; }); TS[i + 1] = n; } }
static void fill(int64_t a, int64_t b, int t) { (void)t; for (int64_t i = a; i < b; i++) { int64_t p = LST[i], n = TS[i]; BESIDE(p, { int w = tie(p, q, d2, du, dv); if (w) TT[n].q = (int32_t)q, TT[n++].w = (int8_t)w; }); } }
static void spread(int64_t a, int64_t b, int t)
{
    for (int64_t i = a; i < b; i++) {
        int64_t p = LST[i]; float u = 0, v = 40; for (int64_t e = TS[i]; e < TS[i + 1]; e++) { float x = S0[TT[e].q], g = TT[e].w; if (g < 0 && x < 0) g *= .3f; u += g * x; v += fabsf(g * x); }
        u = 1.6f * u / v; u = u > 1 ? 1 : u < -1 ? -1 : u; u = .5f * (S0[p] + u); CH[t] += fabsf(u - S0[p]); S1[p] = u;
    }
}
static int32_t root(int32_t i) { while (PAR[i] != i) { PAR[i] = PAR[PAR[i]]; i = PAR[i]; } return i; }
static void hang(int lim, int what)   // pieces of ST over ties of one sheet; what 0: those under lim lose ST; 1: those without a sound one (ST odd) and under lim
{
    int32_t *sz = calloc((size_t)N, 4); uint8_t *ok = calloc((size_t)N, 1); for (int64_t i = 0; i < N; i++) PAR[i] = (int32_t)i;
    for (int64_t p = 0; p < N; p++) if (ST[p]) BESIDE(p, { if (q < p && ST[q] && d2 < 256 && tie(p, q, d2, du, dv) > 10) { int32_t x = root((int32_t)p), y = root((int32_t)q); if (x < y) PAR[y] = x; else PAR[x] = y; } });
    for (int64_t p = 0; p < N; p++) if (ST[p]) { int32_t r = root((int32_t)p); sz[r]++; ok[r] |= ST[p] & 1; }
    for (int64_t p = 0; p < N; p++) if (ST[p]) { int32_t r = root((int32_t)p); if (sz[r] < lim && !(what && ok[r])) ST[p] = 0; }
    free(sz); free(ok);
}
static int settle(void) { int it = 0; for (double ch = 1; it < 1000 && ch > 2e-5; it++) { memset(CH, 0, sizeof CH); each(spread, NF); ch = 0; for (int i = 0; i < NT; i++) ch += CH[i]; ch /= (double)(NF ? NF : 1); float *z = S0; S0 = S1; S1 = z; } return it; }
/* Where nothing stays: patches that did not stay and have none that stays a sheet off within 16 cells are open. What contended with them may be gone by now, so the same question is put to them alone, by the same limits: sound in pieces of lim and over, the answers spread, what hangs goes; and again, until nothing more stands. Whole pieces of sheet come back so; at their rim the count steps by a turn, and which side is right this does not know. */
static uint8_t *OPEN;
static void openp(int64_t a, int64_t b, int t) { (void)t; for (int64_t i = a; i < b; i++) { int64_t p = LST[i]; int v = ST[p]; if (!v) BESIDE(p, { if (ST[q] && d2 < 256 && tie(p, q, d2, du, dv) < -10) { v = 1; break; } }); OPEN[p] = !v; } }
static void clear(int64_t a, int64_t b, int t) { (void)t; for (int64_t i = a; i < b; i++) { int64_t p = LST[i]; if (!OPEN[p]) continue; int v = 0; BESIDE(p, { if (OPEN[q] && d2 < 256 && tie(p, q, d2, du, dv) < -10) { v = 1; break; } }); if (!v) ST[p] = 3; } }
static void ties(void) { free(TS); free(TT); TS = calloc((size_t)NF + 1, 8); each(count, NF); for (int64_t i = 0; i < NF; i++) TS[i + 1] += TS[i]; TT = malloc((size_t)TS[NF] * sizeof(tie_t) + 1); if (!TT) abort(); each(fill, NF); }
static int again(int lim, int64_t *in, int64_t *open)
{
    int32_t *left = LST, *mine = malloc((size_t)NF * 4 + 4); int64_t all = NF; int it = 0; OPEN = calloc((size_t)N, 1); *in = 0;
    for (; it < 20; it++) {
        int64_t k = 0, was = *in; each(openp, NF); each(clear, NF); hang(lim, 0); for (int64_t i = 0; i < all; i++) k += ST[left[i]] == 3; if (!k) break;
        NF = 0; for (int64_t i = 0; i < all; i++) { int32_t p = left[i]; S0[p] = S1[p] = ST[p] != 0; if (OPEN[p] && !ST[p]) mine[NF++] = p; }
        LST = mine; ties(); settle(); for (int64_t i = 0; i < NF; i++) if (S0[mine[i]] > .3f) ST[mine[i]] = 4;
        hang(lim, 1); LST = left; NF = all; *in = 0; for (int64_t i = 0; i < all; i++) { uint8_t *z = ST + left[i]; if (*z == 3) *z = 5; else if (*z == 4) *z = 6; *in += *z > 4; }
        fprintf(stderr, "pick: asked again, %lld patches more\n", (long long)(*in - was)); if (*in - was < 1000) break;
    }
    each(openp, NF); *open = 0; for (int64_t i = 0; i < all; i++) { int32_t p = left[i]; *open += OPEN[p]; S0[p] = ST[p] > 4 ? .5f : ST[p] ? 1.f : !OPEN[p] ? -1.f : S0[p] > .3f ? .25f : S0[p] > .1f ? .1f : S0[p]; }
    free(OPEN); free(mine); return it;
}
/* The rims: a patch that is drawn and has one drawn within R cells that lies a sheet off: the count steps there by a turn. How far off the nearest such one lies, in sheets, + along the normal. */
static float *RIM;
static void rim(int64_t a, int64_t b, int t) { (void)t; for (int64_t p = a; p < b; p++) { float o = 0, m = R2 + 1; if (ST[p]) BESIDE(p, { if (ST[q] && d2 < m && tie(p, q, d2, du, dv) < -10) { const patch *x = P + p; m = d2; o = 0; for (int k = 0; k < 3; k++) o += (P[q].x[k] - x->x[k] - x->e[k] * du - x->e[3 + k] * dv) * x->n[k]; o /= x->s; } }); RIM[P[p].id] = o; } }
int64_t pick(int64_t n, const double *u, const float *x, const float *nr, const float *e, const float *sp, double r, int lim, int threads, float *s, float *rims, int64_t *say)
{
    double O[2] = {1e30, 1e30}, hi[2] = {-1e30, -1e30}; N = n; RR = r; R2 = (float)(r * r); NT = threads; for (int64_t i = 0; i < 2 * n; i++) { if (u[i] < O[i & 1]) O[i & 1] = u[i]; if (u[i] > hi[i & 1]) hi[i & 1] = u[i]; }
    B0 = (int64_t)((hi[0] - O[0]) / r) + 1; B1 = (int64_t)((hi[1] - O[1]) / r) + 1; NB = B0 * B1; BS = calloc((size_t)NB + 2, 8); P = aligned_alloc(64, (size_t)n * 64); ST = malloc((size_t)n); PAR = malloc((size_t)n * 4); LST = malloc((size_t)n * 4); if (!BS || !P || !ST || !PAR || !LST) return -1;
    #define BIN(i) ((int64_t)((float)(u[2 * (i)] - O[0]) / RR) * B1 + (int64_t)((float)(u[2 * (i) + 1] - O[1]) / RR))
    for (int64_t i = 0; i < n; i++) BS[BIN(i) + 2]++;
    for (int64_t b = 0; b < NB; b++) BS[b + 2] += BS[b + 1];
    for (int64_t i = 0; i < n; i++) { patch *q = P + BS[BIN(i) + 1]++; q->u = (float)(u[2 * i] - O[0]); q->v = (float)(u[2 * i + 1] - O[1]); for (int k = 0; k < 3; k++) q->x[k] = x[3 * i + k], q->n[k] = nr[3 * i + k]; for (int k = 0; k < 6; k++) q->e[k] = e[6 * i + k]; q->s = sp[i]; q->id = (int32_t)i; }
    double t0 = clk(); each(sound, n); say[0] = 0; for (int64_t i = 0; i < n; i++) say[0] += ST[i];
    hang(lim, 0); say[1] = 0; NF = 0; for (int64_t i = 0; i < n; i++) if (ST[i]) say[1]++; else LST[NF++] = (int32_t)i;
    fprintf(stderr, "pick: %.4f sound, %.0f s\n", (double)say[1] / (double)n, clk() - t0); TS = calloc((size_t)NF + 1, 8); each(count, NF); for (int64_t i = 0; i < NF; i++) TS[i + 1] += TS[i];
    TT = malloc((size_t)TS[NF] * sizeof(tie_t) + 1); S0 = malloc((size_t)n * 4); S1 = malloc((size_t)n * 4); if (!TT || !S0 || !S1) return -1;
    each(fill, NF); fprintf(stderr, "pick: %lld ties, %.0f s\n", (long long)TS[NF], clk() - t0); for (int64_t i = 0; i < n; i++) S0[i] = S1[i] = ST[i]; int it = settle(); fprintf(stderr, "pick: %d rounds, %.0f s\n", it, clk() - t0);
    for (int64_t i = 0; i < NF; i++) { int64_t p = LST[i]; ST[p] = S0[p] > .3f ? 2 : 0; }
    hang(lim, 1); say[2] = it; say[3] = say[4] = say[5] = 0;
    for (int64_t i = 0; i < NF; i++) { int64_t p = LST[i]; float v = S0[p]; if (ST[p]) say[3]++; else if (v > .3f) say[5]++, S0[p] = .25f; else if (v > -.3f) say[4]++; }
    say[6] = TS[NF]; if (!getenv("ONCE")) { say[9] = again(lim, say + 7, say + 8); fprintf(stderr, "pick: %lld patches more in %lld rounds, %lld still open, %.0f s\n", (long long)say[7], (long long)say[9], (long long)say[8], clk() - t0); }
    for (int64_t i = 0; i < n; i++) s[P[i].id] = S0[i];
    RIM = rims; each(rim, n);
    free(BS); free(P); free(ST); free(PAR); free(LST); free(TS); free(TT); free(S0); free(S1); return 0;
}
