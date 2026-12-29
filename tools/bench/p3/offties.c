/* offties.c: pairs of patches that the count gave one turn though they lie a sheet apart (pick.c tells them), for the count to be solved once more with them (offties.py, units.py TIES).
   For each patch p that is drawn (s over .3) the nearest patches within R cells in the plane that do not stay (s under -.3) or are drawn too, and lie lo to hi sheets off its own plane by both patches' planes, normals within 37 degrees: at most two on either side.
   int64_t offties(n, U, x, nr, E, sp, s, R, threads, out, room): out: p, q, +1 if q lies along p's normal, else -1; returns how many (more than room: not all written). gcc -std=gnu2x -O3 -march=native -ffast-math -shared -fPIC -pthread -o bin/offties.so offties.c -lm
   looked(k, pairs, x, nr, E, sp, dir, grid, threads, out): the scan under each pair (dir: cuttings of 128^3 cells, z_y_x, rawup.py): greys at p, at q's plane over p, and the lowest between them, each over 5 x 5 cells in the plane. */
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
static int64_t N, B0, B1, *BS, ROOM; static const double *U; static const float *X, *V, *E, *SP, *S; static int32_t *ID, *OUT; static double O[2]; static float R; static _Atomic int64_t JX, K;
static void *work(void *z)
{
    (void)z;
    for (int64_t a; (a = atomic_fetch_add(&JX, 4096)) < N;) for (int64_t p = a; p < a + 4096 && p < N; p++) {
        if (!(S[p] > .3f)) continue;
        float u = (float)(U[2 * p] - O[0]), v = (float)(U[2 * p + 1] - O[1]), d[2][2] = {{1e9f, 1e9f}, {1e9f, 1e9f}}; int32_t g[2][2] = {{-1, -1}, {-1, -1}}; int64_t bu = (int64_t)(u / R), bv = (int64_t)(v / R);
        for (int64_t y = bu ? bu - 1 : 0; y <= bu + 1 && y < B0; y++) for (int64_t i = BS[y * B1 + (bv ? bv - 1 : 0)], e = BS[y * B1 + (bv + 2 < B1 ? bv + 2 : B1)]; i < e; i++) {
            int32_t q = ID[i]; if (q == p || !(S[q] < -.3f || S[q] > .3f)) continue;
            float du = (float)(U[2 * q] - O[0]) - u, dv = (float)(U[2 * q + 1] - O[1]) - v, d2 = du * du + dv * dv; if (d2 > R * R) continue;
            float h = 0, k = 0, c = 0; for (int j = 0; j < 3; j++) { float w = X[3 * q + j] - X[3 * p + j]; h += (w - E[6 * p + j] * du - E[6 * p + 3 + j] * dv) * V[3 * p + j]; k += (w - E[6 * q + j] * du - E[6 * q + 3 + j] * dv) * V[3 * q + j]; c += V[3 * p + j] * V[3 * q + j]; }
            float s = SP[p] < SP[q] ? SP[p] : SP[q]; h /= s, k /= s; if (c < .8f || h * k <= 0 || fabsf(h) < .7f || fabsf(h) > 1.4f || fabsf(k) < .7f || fabsf(k) > 1.4f) continue;
            int o = h > 0; if (d2 < d[o][0]) d[o][1] = d[o][0], g[o][1] = g[o][0], d[o][0] = d2, g[o][0] = q; else if (d2 < d[o][1]) d[o][1] = d2, g[o][1] = q;
        }
        for (int o = 0; o < 2; o++) for (int j = 0; j < 2; j++) if (g[o][j] >= 0) { int64_t t = atomic_fetch_add(&K, 1); if (t < ROOM) OUT[3 * t] = (int32_t)p, OUT[3 * t + 1] = g[o][j], OUT[3 * t + 2] = o ? 1 : -1; }
    }
    return nullptr;
}
int64_t offties(int64_t n, const double *u, const float *x, const float *nr, const float *e, const float *sp, const float *s, double r, int threads, int32_t *out, int64_t room)
{
    double hi[2] = {-1e30, -1e30}; O[0] = O[1] = 1e30; N = n, U = u, X = x, V = nr, E = e, SP = sp, S = s, R = (float)r, OUT = out, ROOM = room;
    for (int64_t i = 0; i < 2 * n; i++) { if (u[i] < O[i & 1]) O[i & 1] = u[i]; if (u[i] > hi[i & 1]) hi[i & 1] = u[i]; }
    B0 = (int64_t)((hi[0] - O[0]) / r) + 1, B1 = (int64_t)((hi[1] - O[1]) / r) + 1; BS = calloc((size_t)(B0 * B1) + 2, 8); ID = malloc((size_t)n * 4); if (!BS || !ID) return -1;
    #define BIN(i) ((int64_t)((float)(u[2 * (i)] - O[0]) / R) * B1 + (int64_t)((float)(u[2 * (i) + 1] - O[1]) / R))
    for (int64_t i = 0; i < n; i++) BS[BIN(i) + 2]++;
    for (int64_t b = 0; b < B0 * B1; b++) BS[b + 2] += BS[b + 1];
    for (int64_t i = 0; i < n; i++) ID[BS[BIN(i) + 1]++] = (int32_t)i;
    pthread_t t[256]; atomic_store(&JX, 0), atomic_store(&K, 0); for (int i = 0; i < threads; i++) if (pthread_create(t + i, nullptr, work, nullptr)) return -1;
    for (int i = 0; i < threads; i++) pthread_join(t[i], nullptr);
    free(BS); free(ID); return atomic_load(&K);
}
static const char *DIR_; static int32_t GN_[3]; static _Atomic(const uint8_t *) *CH; static const uint8_t *NONE; static uint8_t *GREY; static int64_t NP_;
static int at(int64_t z, int64_t y, int64_t x)
{
    if (z < 0 || y < 0 || x < 0) return 0;
    int64_t a = z >> 7, b = y >> 7, c = x >> 7; if (a >= GN_[0] || b >= GN_[1] || c >= GN_[2]) return 0;
    _Atomic(const uint8_t *) *s = CH + (a * GN_[1] + b) * GN_[2] + c; const uint8_t *m = atomic_load_explicit(s, memory_order_acquire);
    if (!m) {   // (two threads may map the same one: harmless)
        char f[512]; snprintf(f, sizeof f, "%s/%d_%d_%d", DIR_, (int)a, (int)b, (int)c); int d = open(f, O_RDONLY); struct stat q; m = NONE;
        if (d >= 0) { if (!fstat(d, &q) && q.st_size == 1 << 21) { void *v = mmap(nullptr, 1 << 21, PROT_READ, MAP_SHARED, d, 0); if (v != MAP_FAILED) m = v; } close(d); }
        atomic_store_explicit(s, m, memory_order_release);
    }
    return m[(z & 127) << 14 | (y & 127) << 7 | (x & 127)];
}
static void *look(void *z)
{
    (void)z;
    for (int64_t a; (a = atomic_fetch_add(&JX, 4096)) < NP_;) for (int64_t i = a; i < a + 4096 && i < NP_; i++) {
        int32_t p = OUT[3 * i], q = OUT[3 * i + 1]; float du = (float)(U[2 * p] - U[2 * q]), dv = (float)(U[2 * p + 1] - U[2 * q + 1]), h = 0, e[2] = {0, 0};
        for (int j = 0; j < 3; j++) { h += (X[3 * q + j] + E[6 * q + j] * du + E[6 * q + 3 + j] * dv - X[3 * p + j]) * V[3 * p + j]; for (int o = 0; o < 2; o++) e[o] += E[6 * p + 3 * o + j] * E[6 * p + 3 * o + j]; }
        int n = (int)ceilf(2 * fabsf(h)); if (n < 2) n = 2; if (n > 63) n = 63; float g[64];
        for (int t = 0; t <= n; t++) { int sum = 0; for (int b = -2; b <= 2; b++) for (int c = -2; c <= 2; c++) { int64_t w[3]; for (int j = 0; j < 3; j++) w[j] = (int64_t)floorf(X[3 * p + j] + V[3 * p + j] * h * (float)t / (float)n + (float)b * E[6 * p + j] / sqrtf(e[0]) + (float)c * E[6 * p + 3 + j] / sqrtf(e[1])); sum += at(w[0], w[1], w[2]); } g[t] = (float)sum / 25; }
        float A = fmaxf(g[0], g[1]), B = fmaxf(g[n], g[n - 1]), L = 255; for (int t = 0; t <= n; t++) L = fminf(L, g[t]);
        GREY[3 * i] = (uint8_t)(A + .5f), GREY[3 * i + 1] = (uint8_t)(B + .5f), GREY[3 * i + 2] = (uint8_t)(L + .5f);
    }
    return nullptr;
}
int64_t looked(int64_t k, int32_t *pairs, const double *u, const float *x, const float *nr, const float *e, const char *dir, const int32_t *grid, int threads, uint8_t *out)
{
    OUT = pairs, U = u, X = x, V = nr, E = e, DIR_ = dir, GREY = out, NP_ = k; for (int j = 0; j < 3; j++) GN_[j] = grid[j];
    CH = calloc((size_t)grid[0] * (size_t)grid[1] * (size_t)grid[2], sizeof *CH); NONE = calloc(1 << 21, 1); if (!CH || !NONE) return -1;
    pthread_t t[256]; atomic_store(&JX, 0); for (int i = 0; i < threads; i++) if (pthread_create(t + i, nullptr, look, nullptr)) return -1;
    for (int i = 0; i < threads; i++) pthread_join(t[i], nullptr);
    return k;   // (the maps stay until the program ends)
}
