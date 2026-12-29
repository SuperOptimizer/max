/* cutfine: a piece of a sheet as layers along its normal out of a packed scan, for tools/atlas/fine.py.   cutfine ZARR L0 LAYERS MIRROR < piece > layers
   src/cut.c's arithmetic in floats, eight samples at a time, and the scan's chunks decoded here when a sample first asks for one (no plain copy of them in between): LAYERS layers from L0 voxels
   from the sheet on (each dl voxels from the one before; L0 > 0: downwards), each line turned about with MIRROR 1. A sample differs from cut.c's by 1 of 255 at most, where the two round apart.
   In: as src/cut.c's piece (its L, m, R are not used), then H x W bytes: 0 where a pixel need not be read (it is 0 in every layer).
   Out: LAYERS x H x W bytes. A chunk of the scan that is not there reads as 0; how many were decoded goes to stderr. */
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif
#include "nt_data.h"
static nt_arr *A;
static int64_t C, S[3], N[3], had;
static uint8_t **T;
static const uint8_t *chunk(int64_t z, int64_t y, int64_t x)
{
    uint8_t **t = &T[(z * N[1] + y) * N[2] + x];
    if (*t) return *t;
    uint8_t *b = calloc((size_t)(C * C * C + 8), 1), *q = b;   // (eight bytes more: a sample reads four at once)
    const int64_t o[3] = { z * C, y * C, x * C }, r[6] = { o[0], o[1], o[2], S[0] - o[0] < C ? S[0] - o[0] : C, S[1] - o[1] < C ? S[1] - o[1] : C, S[2] - o[2] < C ? S[2] - o[2] : C };
    const int whole = r[3] == C && r[4] == C && r[5] == C;
    if (!b || (!whole && !(q = malloc((size_t)(r[3] * r[4] * r[5]))))) fprintf(stderr, "cutfine: no memory\n"), exit(1);
    if (nt_arr_read(A, r, NT_D_U8, q)) fprintf(stderr, "cutfine: %s\n", nt_data_error()), exit(1);
    if (!whole) {
        for (int64_t i = 0; i < r[3]; i++)
            for (int64_t j = 0; j < r[4]; j++) memcpy(b + (i * C + j) * C, q + (i * r[4] + j) * r[5], (size_t)r[5]);
        free(q);
    }
    had++;
    return *t = b;
}
static float voxel(int64_t z, int64_t y, int64_t x)
{
    if (z < 0 || y < 0 || x < 0 || z >= S[0] || y >= S[1] || x >= S[2]) return 0;
    return chunk(z / C, y / C, x / C)[((z % C) * C + y % C) * C + x % C];
}
static uint8_t one(float z, float y, float x)
{
    const float a = floorf(z), b = floorf(y), c = floorf(x), t = z - a, u = y - b, v = x - c;
    const int64_t i = (int64_t)a, j = (int64_t)b, k = (int64_t)c;
    float q[4];
    if (i >= 0 && j >= 0 && k >= 0 && i + 1 < S[0] && j + 1 < S[1] && k + 1 < S[2] && i % C + 1 < C && j % C + 1 < C && k % C + 1 < C) {
        const uint8_t *p = chunk(i / C, j / C, k / C) + ((i % C) * C + j % C) * C + k % C;
        for (int m = 0; m < 4; m++) { const uint8_t *e = p + (m >> 1) * C * C + (m & 1) * C; q[m] = (float)e[0] + v * (float)(e[1] - e[0]); }
    } else
        for (int m = 0; m < 4; m++) { const float g = voxel(i + (m >> 1), j + (m & 1), k), h = voxel(i + (m >> 1), j + (m & 1), k + 1); q[m] = g + v * (h - g); }
    const float g = q[0] + u * (q[1] - q[0]), h = q[2] + u * (q[3] - q[2]);
    return (uint8_t)nearbyintf(g + t * (h - g));
}
static __m256 pair(const uint8_t *b, __m256i at, __m256 v)   // (two neighbours along x, blended)
{
    const __m256i g = _mm256_i32gather_epi32((const int *)(const void *)b, at, 1), m = _mm256_set1_epi32(255);
    const __m256 p = _mm256_cvtepi32_ps(_mm256_and_si256(g, m)), q = _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(g, 8), m));
    return _mm256_fmadd_ps(v, _mm256_sub_ps(q, p), p);
}
/* n samples at p + d r, places z y x in p[0..2] and d[0..2], each a line of floats */
static void line(const float *const p[3], const float *const d[3], const uint8_t *m, float r, int64_t n, uint8_t *o)
{
    const __m256 R = _mm256_set1_ps(r);
    const __m256i lim = _mm256_set1_epi32((int)C - 1), c = _mm256_set1_epi32((int)C);
    int64_t x = 0;
    for (; x + 8 <= n; x += 8) {
        uint64_t w;
        memcpy(&w, m + x, 8);
        if (!w) { memset(o + x, 0, 8); continue; }
        __m256 q[3], f[3];
        __m256i i[3], in = _mm256_set1_epi32(-1);
        int64_t k[3];
        int ok = 1;
        for (int a = 0; a < 3; a++) {
            q[a] = _mm256_fmadd_ps(_mm256_loadu_ps(d[a] + x), R, _mm256_loadu_ps(p[a] + x)), f[a] = _mm256_floor_ps(q[a]), i[a] = _mm256_cvtps_epi32(f[a]);
            const int e = _mm256_cvtsi256_si32(i[a]);
            if (e < 0) { ok = 0; break; }
            k[a] = e / C, i[a] = _mm256_sub_epi32(i[a], _mm256_set1_epi32((int)(k[a] * C)));
            if ((k[a] + 1) * C > S[a]) { ok = 0; break; }
            in = _mm256_and_si256(in, _mm256_and_si256(_mm256_cmpgt_epi32(i[a], _mm256_set1_epi32(-1)), _mm256_cmpgt_epi32(lim, i[a])));
        }
        if (!ok || _mm256_movemask_epi8(in) != -1) {
            float e[3][8];
            for (int a = 0; a < 3; a++) _mm256_storeu_ps(e[a], _mm256_fmadd_ps(_mm256_loadu_ps(d[a] + x), R, _mm256_loadu_ps(p[a] + x)));
            for (int j = 0; j < 8; j++) o[x + j] = m[x + j] ? one(e[0][j], e[1][j], e[2][j]) : 0;
            continue;
        }
        const uint8_t *b = chunk(k[0], k[1], k[2]);
        const __m256i at = _mm256_add_epi32(_mm256_mullo_epi32(_mm256_add_epi32(_mm256_mullo_epi32(i[0], c), i[1]), c), i[2]);
        const __m256 t = _mm256_sub_ps(q[0], f[0]), u = _mm256_sub_ps(q[1], f[1]), v = _mm256_sub_ps(q[2], f[2]);
        const __m256 e0 = pair(b, at, v), e1 = pair(b + C, at, v), e2 = pair(b + C * C, at, v), e3 = pair(b + C * C + C, at, v);
        const __m256 g = _mm256_fmadd_ps(u, _mm256_sub_ps(e1, e0), e0), h = _mm256_fmadd_ps(u, _mm256_sub_ps(e3, e2), e2);
        int32_t s[8];
        _mm256_storeu_si256((__m256i *)(void *)s, _mm256_cvtps_epi32(_mm256_fmadd_ps(t, _mm256_sub_ps(h, g), g)));
        for (int j = 0; j < 8; j++) o[x + j] = m[x + j] ? (uint8_t)s[j] : 0;
    }
    for (; x < n; x++) o[x] = m[x] ? one(p[0][x] + d[0][x] * r, p[1][x] + d[1][x] * r, p[2][x] + d[2][x] * r) : 0;
}
static int64_t node(double c, int64_t n, double *t)
{
    if (c < 0) c = 0;
    if (c > (double)(n - 1)) c = (double)(n - 1);
    const double f = floor(c);
    return *t = c - f, (int64_t)f;
}
typedef struct { int64_t h, w; const double *s, *n; int64_t rh, rw; const float *r; double px, m0, step, pad; } sheet;
static void at(const sheet *q, double y, double x, double *p, double *n)   // (src/cut.c's, patch.py's at())
{
    double ty, tx, l = 0;
    const int64_t i = node((y / q->px + q->m0) / q->step, q->h, &ty), j = node((x / q->px + q->m0) / q->step, q->w, &tx);
    const int64_t i1 = i + 1 < q->h ? 1 : 0, j1 = j + 1 < q->w ? 1 : 0, o[4] = { i * q->w + j, i * q->w + j + j1, (i + i1) * q->w + j, (i + i1) * q->w + j + j1 };
    const double w[4] = { (1.0 - ty) * (1.0 - tx), (1.0 - ty) * tx, ty * (1.0 - tx), ty * tx }, ey = y / q->px + q->pad, ex = x / q->px + q->pad;
    for (int a = 0; a < 3; a++) {
        p[a] = n[a] = 0;
        for (int k = 0; k < 4; k++) p[a] += q->s[o[k] * 3 + a] * w[k], n[a] += q->n[o[k] * 3 + a] * w[k];
    }
    if (ey >= 0 && ex >= 0 && ey <= (double)(q->rh - 1) && ex <= (double)(q->rw - 1)) {
        const int64_t b = node(ey, q->rh, &ty), e = node(ex, q->rw, &tx), b1 = b + 1 < q->rh ? 1 : 0, e1 = e + 1 < q->rw ? 1 : 0, g[4] = { b * q->rw + e, b * q->rw + e + e1, (b + b1) * q->rw + e, (b + b1) * q->rw + e + e1 };
        const double z[4] = { (1.0 - ty) * (1.0 - tx), (1.0 - ty) * tx, ty * (1.0 - tx), ty * tx };
        for (int a = 0; a < 3; a++)
            for (int k = 0; k < 4; k++) p[a] += (double)q->r[g[k] * 3 + a] * z[k];
    }
    l = sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
    for (int a = 0; a < 3; a++) n[a] /= l < 1e-9 ? 1e-9 : l;
}
static void *get(size_t n)
{
    void *p = malloc(n ? n : 1);
    if (!p || fread(p, 1, n, stdin) != n) fprintf(stderr, "cutfine: the piece ends too soon\n"), exit(1);
    return p;
}
int main(int c, char **v)
{
    if (c != 5) return fprintf(stderr, "usage: cutfine ZARR L0 LAYERS MIRROR < piece > layers\n"), 2;
#ifdef _WIN32
    _setmode(0, _O_BINARY), _setmode(1, _O_BINARY);
#endif
    if (!(A = nt_arr_open(v[1]))) return fprintf(stderr, "cutfine: %s\n", nt_data_error()), 1;
    nt_arr_cache(A, 0);
    const int l0 = atoi(v[2]), nl = atoi(v[3]), mirror = atoi(v[4]), dir = l0 > 0 ? -1 : 1;
    const int32_t *q = get(16 * sizeof *q);
    const double *d = get(5 * sizeof *d);
    const int64_t H = q[8], W = q[9], y0 = q[10], x0 = q[11];
    int64_t k[3];
    nt_arr_shape(A, S), nt_arr_chunks(A, k), C = k[0];
    if (k[1] != C || k[2] != C || C > 256) return fprintf(stderr, "cutfine: the scan's chunks are no small cubes\n"), 1;
    for (int a = 0; a < 3; a++) N[a] = (S[a] + C - 1) / C;
    sheet s = { .h = q[4], .w = q[5], .rh = q[6], .rw = q[7], .px = d[0], .m0 = d[1], .step = d[2], .pad = d[3] };
    s.s = get((size_t)(s.h * s.w) * 24), s.n = get((size_t)(s.h * s.w) * 24), s.r = get((size_t)(s.rh * s.rw) * 12);
    const uint8_t *m = get((size_t)(H * W));
    T = calloc((size_t)(N[0] * N[1] * N[2]), sizeof *T);
    uint8_t *o = calloc((size_t)(nl * H * W), 1);
    float *f = malloc((size_t)W * 6 * sizeof *f);
    if (!T || !o || !f) return fprintf(stderr, "cutfine: no memory\n"), 1;
    for (int64_t y = 0; y < H; y++) {
        if (!memchr(m + y * W, 1, (size_t)W)) continue;
        for (int64_t x = 0; x < W; x++) {
            double p[3] = { 0 }, n[3] = { 0 };
            if (m[y * W + x]) at(&s, (double)(y0 + y), (double)(x0 + x), p, n);
            for (int a = 0; a < 3; a++) f[a * W + x] = (float)p[a], f[(3 + a) * W + x] = (float)n[a];
        }
        const float *const P[3] = { f, f + W, f + 2 * W }, *const D[3] = { f + 3 * W, f + 4 * W, f + 5 * W };
        for (int l = 0; l < nl; l++) {
            uint8_t *u = o + (l * H + y) * W;
            line(P, D, m + y * W, (float)((l0 + dir * l) * d[4]), W, u);
            if (mirror) for (int64_t i = 0, j = W - 1; i < j; i++, j--) { const uint8_t e = u[i]; u[i] = u[j], u[j] = e; }
        }
    }
    fprintf(stderr, "cutfine: %lld chunks\n", (long long)had);
    if (fwrite(o, 1, (size_t)(nl * H * W), stdout) != (size_t)(nl * H * W) || fflush(stdout)) return fprintf(stderr, "cutfine: cannot write\n"), 1;
}
