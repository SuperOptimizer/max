/* inkstrip: a 3D ink volume seen along a laid strip.   inkstrip XYZ.npy VOL OUT.raw [--up 4] [--lo -3] [--hi 5] [--rows A:B] [--threads N] [--flip 1]
   XYZ.npy: readmap.py's places, float32 (rows, columns, 3), z y x in cells of 8 voxels of level 0, nan where nothing lies (voxel of level 2: 2 cell - .5).
   VOL: infer's zarr (src/inkzarr.h: volcomp or plain zstd, cubes of T^3) on the grid of level 2. A chunk that is not there reads as 0.
   OUT.raw: (rows - 1) UP x (columns - 1) UP bytes: 0 no surface, else 1 + 254 p, p the most over the layers LO .. HI (9.6 um each, + towards the core, where the writing is) of the mean of
   three layers. The side of the core is asked once for the whole strip: the normal that looks to the middle of its height's nodes on most places; --flip 1: the other side, a control.
   --fine 2: VOL is on a grid twice as fine (infer --cells 4.8): layers half as far apart, as many again.   --cols A:B: those columns of nodes alone, OUT.raw no wider than they are.
   Three layers of chunks are held at once, only those that are there, and the pixels whose place lies in the middle one are read, then the next. */
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>
#include "inkzarr.h"
enum { M = 16 };
static const float *X; static uint8_t *O; static int64_t R, C, N[3], T; static int UP = 4, LO = -3, HI = 5, NT = 32, FLIP; static const char *VOL; static iz IV; static double SGN = 1; static float *CEN;
static int64_t BAD, READ, PX, CA, CE; static int G = 1; static uint8_t **PT; static int64_t HAVE = -9; static int TS; static uint8_t *POOL[4096]; static int NPOOL; static pthread_mutex_t PM = PTHREAD_MUTEX_INITIALIZER;   /* TS: T is 1 << TS; POOL: chunks to be used again */   /* PT: the chunks of three layers round SK, as they are */
static _Noreturn void die(const char *a, const char *b) { fprintf(stderr, "inkstrip: %s %s\n", a, b); exit(1); }
static void par(int64_t n, void (*f)(int64_t));
static int64_t NEXT, LAST; static void (*FN)(int64_t);
static void *run(void *v) { (void)v; for (int64_t i; (i = __atomic_fetch_add(&NEXT, 1, __ATOMIC_RELAXED)) < LAST;) FN(i); return 0; }
static void par(int64_t n, void (*f)(int64_t)) { pthread_t t[512]; NEXT = 0, LAST = n, FN = f; for (int i = 0; i < NT; i++) if (pthread_create(t + i, 0, run, 0)) die("threads", ""); for (int i = 0; i < NT; i++) pthread_join(t[i], 0); }
static const float *at(int64_t r, int64_t c) { return X + (r * C + c) * 3; }
static int is(const float *p) { return p[0] == p[0]; }
/* ---- the slab ---- */
static int64_t SK, GY, GX;
static void give(uint8_t *u) { if (!u) return; pthread_mutex_lock(&PM); const int k = NPOOL < 4096; if (k) POOL[NPOOL++] = u; pthread_mutex_unlock(&PM); if (!k) free(u); }
static uint8_t *get(size_t n) { pthread_mutex_lock(&PM); uint8_t *u = NPOOL ? POOL[--NPOOL] : 0; pthread_mutex_unlock(&PM); return u ? u : malloc(n); }
static void clear_(int64_t i) { give(PT[i]), PT[i] = 0; }
static void step(void);   /* on to SK: the layers held already move down, the others are read */
static void chunk(int64_t i)   /* chunk i of the three layers of chunks round SK */
{
    const int64_t k = SK - 1 + i / (GY * GX), y = i / GX % GY, x = i % GX; if (k < 0 || k * T >= N[0]) return;
    char p[4096]; iz_path(&IV, VOL, k, y, x, p, sizeof p); const size_t full = (size_t)(T * T * T); if (access(p, F_OK)) return; uint8_t *u = get(full); if (!u) die("out of memory", "");
    const int ok = iz_load(&IV, p, u); if (!ok) { give(u); return; } if (ok < 0) { give(u), __atomic_fetch_add(&BAD, 1, __ATOMIC_RELAXED); fprintf(stderr, "inkstrip: %s is broken\n", p); return; }
    int64_t s = 0; for (size_t j = 0; j < full && !s; j++) s = u[j]; if (!s) { give(u); return; }
    __atomic_fetch_add(&READ, 1, __ATOMIC_RELAXED), PT[i] = u;
}
static void more(int64_t i) { chunk(2 * GY * GX + i); }
static void step(void)
{
    const int64_t n = GY * GX;
    if (HAVE == SK - 1) { par(n, clear_), memmove(PT, PT + n, 2 * (size_t)n * sizeof *PT), memset(PT + 2 * n, 0, (size_t)n * sizeof *PT), par(n, more); }
    else par(3 * n, clear_), par(3 * n, chunk);
    HAVE = SK;
}
static float vx(int64_t z, int64_t y, int64_t x)
{
    if (z < 0 || y < 0 || x < 0 || z >= N[0] || y >= N[1] || x >= N[2]) return 0;
    const int64_t k = (z >> TS) - (SK - 1), m = T - 1; if (k < 0 || k > 2) return 0;
    const uint8_t *u = PT[(k * GY + (y >> TS)) * GX + (x >> TS)]; return u ? u[((z & m) << TS | (y & m)) << TS | (x & m)] : 0;
}
static float tri(const double *p)
{
    const int64_t a = (int64_t)floor(p[0]), b = (int64_t)floor(p[1]), c = (int64_t)floor(p[2]), m = T - 1; const float f = (float)(p[0] - (double)a), g = (float)(p[1] - (double)b), h = (float)(p[2] - (double)c);
    if (a >= 0 && b >= 0 && c >= 0 && (a & m) < m && (b & m) < m && (c & m) < m && c < N[2] - 1 && b < N[1] - 1) {   /* within one chunk */
        const int64_t k = (a >> TS) - (SK - 1); if (k < 0 || k > 2) return 0;
        const uint8_t *u = PT[(k * GY + (b >> TS)) * GX + (c >> TS)]; if (!u) return 0;
        const uint8_t *q = u + (((a & m) << TS | (b & m)) << TS | (c & m)); const int64_t Y = T, Z = T * T;
#define L(o) ((1 - h) * (float)q[o] + h * (float)q[(o) + 1])
        return (1 - f) * ((1 - g) * L(0) + g * L(Y)) + f * ((1 - g) * L(Z) + g * L(Z + Y));
#undef L
    }
#define L(z, y) ((1 - h) * vx(z, y, c) + h * vx(z, y, c + 1))
    return (1 - f) * ((1 - g) * L(a, b) + g * L(a, b + 1)) + f * ((1 - g) * L(a + 1, b) + g * L(a + 1, b + 1));
#undef L
}
/* ---- the strip ---- */
static int normal(int64_t r, int64_t c, double *n)   /* from the nodes on either side, as far as there are any; turned to the core's side of the strip */
{
    double u[3] = {0}, v[3] = {0}; const float *m = at(r, c); if (!is(m)) return 0; int nu = 0, nv = 0;
    for (int d = 1; d <= 2; d++) {
        if (r - d >= 0 && r + d < R && is(at(r - d, c)) && is(at(r + d, c))) { for (int k = 0; k < 3; k++) u[k] += at(r + d, c)[k] - at(r - d, c)[k]; nu++; }
        if (c - d >= 0 && c + d < C && is(at(r, c - d)) && is(at(r, c + d))) { for (int k = 0; k < 3; k++) v[k] += at(r, c + d)[k] - at(r, c - d)[k]; nv++; }
    }
    if (!nu) { const float *a = r > 0 && is(at(r - 1, c)) ? at(r - 1, c) : m, *b = r + 1 < R && is(at(r + 1, c)) ? at(r + 1, c) : m; for (int k = 0; k < 3; k++) u[k] = b[k] - a[k]; }
    if (!nv) { const float *a = c > 0 && is(at(r, c - 1)) ? at(r, c - 1) : m, *b = c + 1 < C && is(at(r, c + 1)) ? at(r, c + 1) : m; for (int k = 0; k < 3; k++) v[k] = b[k] - a[k]; }
    n[0] = u[1] * v[2] - u[2] * v[1], n[1] = u[2] * v[0] - u[0] * v[2], n[2] = u[0] * v[1] - u[1] * v[0]; const double l = sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]); if (!(l > 1e-9)) return 0;
    for (int k = 0; k < 3; k++) n[k] *= SGN / l;
    return 1;
}
enum { CB = 512 };
static float *ZLO, *ZHI; static int64_t RB, RA, RE;
static int64_t nblk(void) { return (R - 1 + CB - 1) / CB * ((C - 1 + CB - 1) / CB); }
static void range(int64_t b)   /* the heights a block of quads spans, in level 2 voxels */
{
    const int64_t w = (C - 1 + CB - 1) / CB, r0 = b / w * CB, c0 = b % w * CB; float lo = 1e9f, hi = -1e9f;
    for (int64_t r = r0; r <= r0 + CB && r < R; r++) for (int64_t c = c0; c <= c0 + CB && c < C; c++) { const float z = at(r, c)[0]; if (z < lo) lo = z; if (z > hi) hi = z; }
    ZLO[b] = (float)G * 2 * lo - .5f, ZHI[b] = (float)G * 2 * hi - .5f;
}
static void block(int64_t b)
{
    const int64_t w = (C - 1 + CB - 1) / CB, r0 = b / w * CB, c0 = b % w * CB, wide = (CE - CA) * UP; if (c0 >= CE || c0 + CB <= CA) return; const double s0 = (double)(SK * T), s1 = s0 + (double)T; if (!(ZHI[b] >= s0 && ZLO[b] < s1)) return; int64_t px = 0;
    for (int64_t r = r0; r < r0 + CB && r < R - 1; r++) { if (r < RA || r >= RE) continue; for (int64_t c = c0; c < c0 + CB && c < C - 1; c++) {
        if (c < CA || c >= CE) continue;
        const float *q[4] = {at(r, c), at(r, c + 1), at(r + 1, c), at(r + 1, c + 1)}; if (!is(q[0]) || !is(q[1]) || !is(q[2]) || !is(q[3])) continue;
        const double a = 2 * G * fmin(fmin(q[0][0], q[1][0]), fmin(q[2][0], q[3][0])) - .5, e = 2 * G * fmax(fmax(q[0][0], q[1][0]), fmax(q[2][0], q[3][0])) - .5; if (e < s0 || a >= s1) continue;
        double n[4][3]; if (!normal(r, c, n[0]) || !normal(r, c + 1, n[1]) || !normal(r + 1, c, n[2]) || !normal(r + 1, c + 1, n[3])) continue;
        for (int i = 0; i < UP; i++) for (int j = 0; j < UP; j++) {
            const double f = (i + .5) / UP, g = (j + .5) / UP, W[4] = {(1 - f) * (1 - g), (1 - f) * g, f * (1 - g), f * g}; double p[3] = {0}, m[3] = {0}; for (int t = 0; t < 4; t++) for (int k = 0; k < 3; k++) p[k] += W[t] * q[t][k], m[k] += W[t] * n[t][k];
            for (int k = 0; k < 3; k++) p[k] = 2 * G * p[k] - .5;
            if (p[0] < s0 || p[0] >= s1) continue; const double l = sqrt(m[0] * m[0] + m[1] * m[1] + m[2] * m[2]); if (!(l > .1)) continue;
            float v[128], best = 0; const int nl = (HI - LO) * G + 3; for (int d = 0; d < nl; d++) { const double t = (LO * G - 1 + d) / l, o[3] = {p[0] + t * m[0], p[1] + t * m[1], p[2] + t * m[2]}; v[d] = tri(o); }
            for (int d = 1; d + 1 < nl; d++) { const float x = (v[d - 1] + v[d] + v[d + 1]) / 3; if (x > best) best = x; }
            O[(r * UP + i) * wide + (c - CA) * UP + j] = (uint8_t)(1.5f + best * (254.f / 255)); px++;
        }
    } }
    __atomic_fetch_add(&PX, px, __ATOMIC_RELAXED);
}
int main(int argc, char **argv)
{
    if (argc < 4) return fprintf(stderr, "usage: inkstrip XYZ.npy VOL OUT.raw .. (the head of src/inkstrip.c)\n"), 2;
    RA = 0, RE = INT64_MAX; for (int i = 4; i + 1 < argc; i += 2) { const char *k = argv[i], *v = argv[i + 1]; if (!strcmp(k, "--up")) UP = atoi(v); else if (!strcmp(k, "--lo")) LO = atoi(v); else if (!strcmp(k, "--hi")) HI = atoi(v); else if (!strcmp(k, "--threads")) NT = atoi(v); else if (!strcmp(k, "--flip")) FLIP = atoi(v); else if (!strcmp(k, "--fine")) G = atoi(v); else if (!strcmp(k, "--cols")) { long long a, b; if (sscanf(v, "%lld:%lld", &a, &b) != 2) die("--cols", v); CA = a, CE = b; } else if (!strcmp(k, "--rows")) { long long a, b; if (sscanf(v, "%lld:%lld", &a, &b) != 2) die("--rows", v); RA = a, RE = b; } else die("what is", k); }
    if (HI < LO || HI - LO > 40 || LO < 2 - M || HI > M - 3 || NT < 1 || NT > 512) die("layers or threads out of range", "");
    int f = open(argv[1], O_RDONLY); if (f < 0) die("cannot open", argv[1]); const int64_t sz = lseek(f, 0, SEEK_END); const char *h = mmap(0, (size_t)sz, PROT_READ, MAP_PRIVATE, f, 0); if (h == MAP_FAILED) die("cannot map", argv[1]);
    const int hl = (uint8_t)h[6] == 1 ? 10 + ((uint8_t)h[8] | (uint8_t)h[9] << 8) : 12 + (int)*(const uint32_t *)(h + 8); char hd[1024] = {0}; memcpy(hd, h + 10, (size_t)(hl - 10 < 1000 ? hl - 10 : 1000)); const char *s = strstr(hd, "'shape'"); long long a, b, c;
    if (!strstr(hd, "<f4") || !s || sscanf(strchr(s, '('), "(%lld, %lld, %lld)", &a, &b, &c) != 3 || c != 3 || hl + a * b * 12 != sz) die("not (rows, columns, 3) of float32:", hd); R = a, C = b, X = (const float *)(h + hl);
    VOL = argv[2]; char p[4096]; if (iz_open(VOL, &IV)) die("not a volume of infer's:", VOL);
    for (int k = 0; k < 3; k++) N[k] = IV.n[k]; T = IV.t; GY = (N[1] + T - 1) / T, GX = (N[2] + T - 1) / T;
    for (TS = 0; 1 << TS < T;) TS++; if (1 << TS != T) die("chunks whose side is no power of two", "");
    PT = calloc((size_t)(3 * GY * GX), sizeof *PT); if (!CE || CE > C - 1) CE = C - 1; if (CA < 0 || CA >= CE || G < 1 || G > 2) die("--cols or --fine out of range", "");
    const int64_t out = (R - 1) * UP * (CE - CA) * UP; int g = open(argv[3], O_RDWR | O_CREAT | O_TRUNC, 0644); if (g < 0) die("cannot write", argv[3]); O = mmap(0, (size_t)out, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0); if (O == MAP_FAILED) die("no memory for", argv[3]);   /* (in memory: through a mapped file 100 threads waited for the file system's lock) */
    const int64_t nh = N[0] / 64 + 2; double *sy = calloc((size_t)nh, 8), *sx = calloc((size_t)nh, 8), *sn = calloc((size_t)nh, 8); int64_t in = 0, ou = 0;
    for (int64_t r = 0; r < R; r += 7) for (int64_t k = 0; k < C; k += 31) if (is(at(r, k))) { const int64_t v = (int64_t)(2 * at(r, k)[0]) / 64; if (v >= 0 && v < nh) sy[v] += at(r, k)[1], sx[v] += at(r, k)[2], sn[v]++; }
    for (int64_t r = 0; r < R; r += 7) for (int64_t k = 0; k < C; k += 31) { double n[3]; if (!is(at(r, k)) || !normal(r, k, n)) continue; const int64_t v = (int64_t)(2 * at(r, k)[0]) / 64; if (v < 0 || v >= nh || sn[v] < 200) continue; if (n[1] * (sy[v] / sn[v] - at(r, k)[1]) + n[2] * (sx[v] / sn[v] - at(r, k)[2]) > 0) in++; else ou++; }
    SGN = (in >= ou ? 1 : -1) * (FLIP ? -1 : 1); printf("inkstrip: %lld x %lld nodes, chunks of %lld, layers %d to %d; the normal looks to the middle on %.4f of the places%s\n", (long long)R, (long long)C, (long long)T, LO, HI, (double)in / (double)(in + ou + !(in + ou)), FLIP ? " ; THE OTHER SIDE" : ""); fflush(stdout);
    RB = nblk(); ZLO = malloc(4 * (size_t)RB), ZHI = malloc(4 * (size_t)RB); par(RB, range);
    for (SK = 0; SK * T < N[0]; SK++) { int any = 0; for (int64_t i = 0; i < RB; i++) any |= ZHI[i] >= (float)(SK * T) && ZLO[i] < (float)(SK * T + T); if (!any) continue; int there = IV.sep == '.'; for (int64_t k = SK - 1; k <= SK + 1 && !there; k++) { snprintf(p, sizeof p, "%s/%s%lld", VOL, IV.vc ? "c/" : "", (long long)k); there = !access(p, F_OK); } if (!there) continue; const int64_t r0 = READ, p0 = PX; step(); par(RB, block); printf("planes %lld: %lld chunks, %.0f M pixels\n", (long long)(SK * T), (long long)(READ - r0), (double)(PX - p0) * 1e-6); fflush(stdout); }
    for (int64_t o = 0; o < out;) { const ssize_t w = write(g, O + o, (size_t)(out - o < 1 << 26 ? out - o : 1 << 26)); if (w <= 0) die("cannot write out", argv[3]); o += w; }
    if (close(g)) die("cannot write out", argv[3]); printf("inkstrip: %lld x %lld pixels, %.0f M of them read, %lld broken chunks\n", (long long)((R - 1) * UP), (long long)((CE - CA) * UP), (double)PX * 1e-6, (long long)BAD); return BAD > 0;
}
