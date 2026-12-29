/* a crop of P^3 voxels at 9.6 um, resampled once from a box of a volume: train.c and infer.c share it */
#ifndef MAX_CROP_H
#define MAX_CROP_H
#include <math.h>
#ifdef __AVX2__
#include <immintrin.h>
#endif
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#define UM 9.6
/* volume axis a: position o[a] + s * (index along it), backwards where bit a of fl is set; the crop's axis pm[a] runs along it.
   ct, tg: the box at lo of size m; CT trilinear into oct, target nearest into otg (both 0 outside; tg may be null). hist: oct's */
static inline void crop_resample(const uint8_t *ct, const uint8_t *tg, const int64_t lo[3], const int64_t m[3], const double o[3], double s,
                                 const int pm[3], int fl, int64_t P, uint8_t *oct, uint8_t *otg, int64_t hist[256])
{
    /* each axis's table: the lower voxel (-1: outside), the upper one's share in 1/256, the nearest voxel */
    int *t0 = malloc(sizeof(int) * (size_t)(9 * P)), *t1 = t0 + 3 * P, *t2 = t1 + 3 * P;
    for (int a = 0; a < 3; a++)
        for (int64_t j = 0; j < P; j++) {
            const double x = o[a] + s * (double)(fl >> a & 1 ? P - 1 - j : j) - (double)lo[a], f = floor(x);
            const int in = f >= 0 && f + 1 < (double)m[a];
            t0[a * P + j] = in ? (int)f : -1, t1[a * P + j] = (int)((x - f) * 256), t2[a * P + j] = (int)(f + (x - f >= .5));
        }
    const int64_t st[2] = {m[1] * m[2], m[2]};
    int64_t ps[3];
    for (int a = 0; a < 3; a++) ps[a] = pm[a] == 0 ? P * P : pm[a] == 1 ? P : 1;
    memset(oct, 0, (size_t)(P * P * P)), memset(hist, 0, 256 * sizeof *hist);
    if (otg) memset(otg, 0, (size_t)(P * P * P));
    /* on the scan's own voxels, unturned (infer at 9.6 um): the rows as they are */
    int own = !fl && s == 1 && pm[0] == 0 && pm[1] == 1 && pm[2] == 2;
    for (int a = 0; a < 3; a++) own &= o[a] == floor(o[a]);
    if (own) {
        int64_t x0 = 0, x1 = P;   /* (the cells inside the box) */
        while (x0 < P && t0[2 * P + x0] < 0) x0++;
        while (x1 > x0 && t0[2 * P + x1 - 1] < 0) x1--;
        uint32_t(*h)[256] = calloc(4, sizeof *h);
        for (int64_t z = 0; z < P && x1 > x0; z++) for (int64_t y = 0; y < P; y++) {
            if (t0[z] < 0 || t0[P + y] < 0) continue;
            const int64_t at = t0[z] * st[0] + t0[P + y] * st[1] + t0[2 * P + x0], w = (z * P + y) * P + x0, n = x1 - x0;
            const uint8_t *u = ct + at;
            memcpy(oct + w, u, (size_t)n);
            if (tg) memcpy(otg + w, tg + at, (size_t)n);
            int64_t i = 0;
            for (; i + 4 <= n; i += 4) h[0][u[i]]++, h[1][u[i + 1]]++, h[2][u[i + 2]]++, h[3][u[i + 3]]++;
            for (; i < n; i++) h[0][u[i]]++;
        }
        for (int v = 0; v < 256; v++) hist[v] = (int64_t)h[0][v] + h[1][v] + h[2][v] + h[3][v];
        free(h), free(t0);
        return;
    }
    for (int64_t z = 0; z < P; z++) {
        if (t0[z] < 0) continue;
        for (int64_t y = 0; y < P; y++) {
            if (t0[P + y] < 0) continue;
            const uint8_t *q = ct + t0[z] * st[0] + t0[P + y] * st[1], *g = tg ? tg + t2[z] * st[0] + t2[P + y] * st[1] : nullptr;
            const int fz = t1[z], fy = t1[P + y];
            for (int64_t x = 0; x < P; x++) {
                const int e = t0[2 * P + x], fx = t1[2 * P + x];
                if (e < 0) continue;
                const uint8_t *h = q + e;
#define LX(d) (h[d] * (256 - fx) + h[(d) + 1] * fx)
                const int64_t a0 = LX(0) * (256 - fy) + LX(st[1]) * fy, a1 = LX(st[0]) * (256 - fy) + LX(st[0] + st[1]) * fy;
#undef LX
                const int v = (int)((a0 * (256 - fz) + a1 * fz + (1 << 23)) >> 24);
                const int64_t w = z * ps[0] + y * ps[1] + x * ps[2];
                oct[w] = (uint8_t)v, hist[v]++;
                if (g) otg[w] = g[t2[2 * P + x]];
            }
        }
    }
    free(t0);
}
/* the box a crop at o reads: lo, m, inside a volume of n; returns its voxels */
static inline int64_t crop_box(const double o[3], double s, int64_t P, const int64_t n[3], int64_t lo[3], int64_t m[3])
{
    for (int a = 0; a < 3; a++) {
        lo[a] = (int64_t)floor(o[a]), m[a] = (int64_t)floor(o[a] + s * (double)(P - 1)) + 2;
        if (lo[a] < 0) lo[a] = 0;
        if (m[a] > n[a]) m[a] = n[a];
        m[a] = m[a] > lo[a] ? m[a] - lo[a] : 0;
    }
    return m[0] * m[1] * m[2];
}
/* bit x of a row's words: is u[x] 0? The bits past n stay 0 */
static inline void crop_zeros(const uint8_t *u, uint64_t *b, int64_t n)
{
    int64_t x = 0;
#ifdef __AVX2__
    for (const __m256i o = _mm256_setzero_si256(); x + 64 <= n; x += 64) {
        const uint32_t l = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i *)(u + x)), o)), h = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i *)(u + x + 32)), o));
        b[x / 64] = l | (uint64_t)h << 32;
    }
#endif
    for (; x < n; x += 64) {
        uint64_t w = 0;
        for (int64_t i = 0; i < 64 && x + i < n; i++) w |= (uint64_t)!u[x + i] << i;
        b[x / 64] = w;
    }
}
/* over the windows of 5 along each axis: all (and) or any (or) of a's bits, in place; outside the box counts as set for "all", as not set for "any". w: words a row; t: room for 3 planes */
static inline void crop_win5(uint64_t *a, const int64_t m[3], int64_t w, uint64_t *t, int any)
{
    const uint64_t out = any ? 0 : ~0ull, last = m[2] % 64 ? (1ull << m[2] % 64) - 1 : ~0ull;
    for (int64_t r = 0; r < m[0] * m[1]; r++) {   /* along x: shifts, the bits past the row's end as "outside" */
        uint64_t *p = a + r * w, l = out;
        if (!any) p[w - 1] |= ~last;
        for (int64_t i = 0; i < w; i++) {
            const uint64_t c = p[i], h = i + 1 < w ? p[i + 1] : out, l1 = c << 1 | l >> 63, l2 = c << 2 | l >> 62, h1 = c >> 1 | h << 63, h2 = c >> 2 | h << 62;
            p[i] = any ? c | l1 | l2 | h1 | h2 : c & l1 & l2 & h1 & h2, l = c;
        }
        p[w - 1] &= last;
    }
    for (int ax = 1; ax >= 0; ax--) {   /* along y, then z, a line of `run` words at a time; t keeps the lines before it as they were */
        const int64_t n = m[ax], run = ax ? w : m[1] * w, nb = ax ? m[0] : 1;
        for (int64_t k = 0; k < nb; k++)
            for (int64_t i = 0; i < n; i++) {
                uint64_t *o = a + (k * n + i) * run;
                memcpy(t + i % 3 * run, o, (size_t)run * 8);
                const uint64_t *q[4] = {i > 0 ? t + (i + 2) % 3 * run : nullptr, i > 1 ? t + (i + 1) % 3 * run : nullptr, i + 1 < n ? o + run : nullptr, i + 2 < n ? o + 2 * run : nullptr};
                for (int e = 0; e < 4; e++) {
                    if (!q[e]) continue;
                    if (any) for (int64_t x = 0; x < run; x++) o[x] |= q[e][x];
                    else for (int64_t x = 0; x < run; x++) o[x] &= q[e][x];
                }
            }
    }
}
/* the zeros of a box that are not "no scan" (vctomo clips the darkest rims between sheets to 0) become 1: "no scan" is what a cube of 5^3 zeros covers. The number changed */
static inline int64_t crop_holes(uint8_t *ct, const int64_t m[3])
{
    const int64_t w = (m[2] + 63) / 64, R = m[0] * m[1], W = R * w;
    if (W <= 0) return 0;
    uint64_t *z = malloc((size_t)(2 * W + 3 * m[1] * w) * 8), *a = z + W, some = 0;
    int64_t n = 0;
    for (int64_t r = 0; r < R; r++) crop_zeros(ct + r * m[2], z + r * w, m[2]);
    for (int64_t i = 0; i < W; i++) some |= z[i];
    if (some) {
        memcpy(a, z, (size_t)W * 8);
        crop_win5(a, m, w, a + W, 0), crop_win5(a, m, w, a + W, 1);
        for (int64_t i = 0; i < W; i++)
            for (uint64_t b = z[i] & ~a[i]; b; b &= b - 1) ct[i / w * m[2] + i % w * 64 + __builtin_ctzll(b)] = 1, n++;
    }
    free(z);
    return n;
}
/* the CT's mean and spread over the voxels > 0 */
static inline void crop_stats(const int64_t hist[256], double *mu, double *sd)
{
    double n = 0, s1 = 0, s2 = 0;
    for (int v = 1; v < 256; v++) n += (double)hist[v], s1 += (double)hist[v] * v, s2 += (double)hist[v] * v * v;
    *mu = n > 0 ? s1 / n : 0, *sd = n > 0 ? sqrt(fmax(s2 / n - *mu * *mu, 1)) : 1;
}
#endif
