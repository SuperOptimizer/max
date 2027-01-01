/* windaug: what wind96 may do to a training crop besides where it lies, how it is turned and how large it is: bend it, take pieces out, and change the scan's sharpness, its greys and its noise.
   It works on the finished crop: ct, P^3 bytes, 0 outside the scan; f, the turn asked for a cell of 4 voxels, and w, 100 where it is asked (1: known, not asked; 0 afterwards). The angle and the way from the middle that the net is told are the crop's own, unbent:
   f is moved with the scan, so a sheet keeps its whole number, as in a scroll that had been pressed into this shape.
   Nothing is read from outside the crop: the bend dies out towards its faces. */
#pragma once
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct { double bend, holes, grey; } wa_how;   /* shares of the crops, 0 to 1: bent; with pieces out; (each of them) sharper or blurred, by gamma, noisy */
typedef struct { uint8_t *t; float *d, *f; uint8_t *w; int64_t P; } wa_room;   /* a thread's own room, made at the first use */

static uint64_t wa_r(uint64_t *s) { uint64_t z = (*s += 0x9e3779b97f4a7c15ull); z = (z ^ z >> 30) * 0xbf58476d1ce4e5b9ull, z = (z ^ z >> 27) * 0x94d049bb133111ebull; return z ^ z >> 31; }
static double wa_u(uint64_t *s) { return (double)(wa_r(s) >> 11) * 0x1p-53; }
static double wa_pm(uint64_t *s) { return 2 * wa_u(s) - 1; }
static void *wa_m(size_t n) { void *p = aligned_alloc(64, (n + 127) / 64 * 64); if (!p) abort(); return p; }

/* where the crop's cell corners come from: 3 numbers a corner, in voxels, on (P / 4 + 1)^3 corners. Three grids of knots, H apart, each knot moved by up to A, smooth between them, none on the crop's faces: the steepest it gets is 3 A / H a voxel,
   .28, .33 and .16 here, .77 in all: it never folds over */
static void wa_bend(float *d, int64_t P, uint64_t *s)
{
    const int64_t Q = P / 4, N = Q + 1; memset(d, 0, 12 * (size_t)(N * N * N));
    const double a = .25 + .75 * wa_u(s);
    for (int o = 0; o < 3; o++) {
        const int64_t H = 256 >> o, K = P / H + 1; const double A = a * (double[]){24, 14, 3.5}[o];
        float *k = wa_m(12 * (size_t)(K * K * K));
        for (int64_t z = 0; z < K; z++) for (int64_t y = 0; y < K; y++) for (int64_t x = 0; x < K; x++) for (int c = 0; c < 3; c++) {
            const double v = A * wa_pm(s); k[((z * K + y) * K + x) * 3 + c] = z && y && x && z < K - 1 && y < K - 1 && x < K - 1 ? (float)v : 0;
        }
        for (int64_t z = 0; z < N; z++) for (int64_t y = 0; y < N; y++) for (int64_t x = 0; x < N; x++) {
            const int64_t p[3] = {4 * z, 4 * y, 4 * x}; int64_t i[3]; float t[3];
            for (int c = 0; c < 3; c++) { i[c] = p[c] / H; if (i[c] > K - 2) i[c] = K - 2; const float u = (float)(p[c] - i[c] * H) / (float)H; t[c] = u * u * (3 - 2 * u); }
            float *e = d + ((z * N + y) * N + x) * 3;
            for (int q = 0; q < 8; q++) {
                const float g = (q & 4 ? t[0] : 1 - t[0]) * (q & 2 ? t[1] : 1 - t[1]) * (q & 1 ? t[2] : 1 - t[2]); const float *n = k + (((i[0] + (q >> 2)) * K + i[1] + (q >> 1 & 1)) * K + i[2] + (q & 1)) * 3;
                e[0] += g * n[0], e[1] += g * n[1], e[2] += g * n[2];
            }
        }
        free(k);
    }
}
/* the scan through the bend: voxel p shows what lay at p + d(p) */
static void wa_scan(uint8_t *ct, const uint8_t *t, const float *d, int64_t P)   /* t: ct as it was, with 4 bytes of room behind it */
{
    const int64_t Q = P / 4, N = Q + 1; float *row = wa_m(12 * (size_t)N + 64);
    const __m256 st = _mm256_setr_ps(0, 1, 2, 3, 4, 5, 6, 7), top = _mm256_set1_ps((float)(P - 1)), one = _mm256_set1_ps(1); const __m256i P1 = _mm256_set1_epi32((int)P), PP = _mm256_set1_epi32((int)(P * P)), last = _mm256_set1_epi32((int)(P - 2)), ff = _mm256_set1_epi32(255);
    for (int64_t z = 0; z < P; z++) for (int64_t y = 0; y < P; y++) {
        const int64_t i = z / 4, j = y / 4; const float a = (float)(z & 3) * .25f, b = (float)(y & 3) * .25f;
        const float *q0 = d + (i * N + j) * N * 3, *q1 = q0 + N * 3, *q2 = q0 + N * N * 3, *q3 = q2 + N * 3;
        for (int64_t x = 0; x < 3 * N; x++) row[x] = (1 - a) * ((1 - b) * q0[x] + b * q1[x]) + a * ((1 - b) * q2[x] + b * q3[x]);
        uint8_t *o = ct + (z * P + y) * P;
        for (int64_t x = 0; x < P; x += 8) {
            const float *r = row + x / 4 * 3; __m256 p[3];
            for (int c = 0; c < 3; c++) {   /* between the corners of this cell and the next */
                const float u = r[c], v = r[3 + c], g = r[6 + c]; const float base = c == 0 ? (float)z : c == 1 ? (float)y : (float)x;
                p[c] = _mm256_add_ps(_mm256_set1_ps(base), _mm256_setr_ps(u, u + (v - u) * .25f, u + (v - u) * .5f, u + (v - u) * .75f, v, v + (g - v) * .25f, v + (g - v) * .5f, v + (g - v) * .75f));
            }
            p[2] = _mm256_add_ps(p[2], st);
            __m256i I[3]; __m256 w[3];
            for (int c = 0; c < 3; c++) p[c] = _mm256_min_ps(_mm256_max_ps(p[c], _mm256_setzero_ps()), top), I[c] = _mm256_min_epi32(_mm256_cvttps_epi32(p[c]), last), w[c] = _mm256_sub_ps(p[c], _mm256_cvtepi32_ps(I[c]));
            const __m256i at = _mm256_add_epi32(_mm256_add_epi32(_mm256_mullo_epi32(I[0], PP), _mm256_mullo_epi32(I[1], P1)), I[2]);
            __m256 l[4];
            for (int c = 0; c < 4; c++) {
                const __m256i g = _mm256_i32gather_epi32((const int *)t, _mm256_add_epi32(at, _mm256_add_epi32(c & 2 ? PP : _mm256_setzero_si256(), c & 1 ? P1 : _mm256_setzero_si256())), 1);
                l[c] = _mm256_add_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_and_si256(g, ff)), _mm256_sub_ps(one, w[2])), _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(g, 8), ff)), w[2]));
            }
            const __m256 m0 = _mm256_add_ps(l[0], _mm256_mul_ps(_mm256_sub_ps(l[1], l[0]), w[1])), m1 = _mm256_add_ps(l[2], _mm256_mul_ps(_mm256_sub_ps(l[3], l[2]), w[1]));
            const __m256i v = _mm256_cvtps_epi32(_mm256_add_ps(m0, _mm256_mul_ps(_mm256_sub_ps(m1, m0), w[0]))); const __m128i h = _mm_packus_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
            _mm_storel_epi64((__m128i *)(o + x), _mm_packus_epi16(h, h));
        }
    }
    free(row);
}
/* the labels through the same bend: read between the eight round the place where the turn is known at all of them (w 1: known, not asked), and asked where those that are asked weigh half or more */
static int64_t wa_labels(float *f, uint8_t *w, const float *f0, const uint8_t *w0, const float *d, int64_t P)
{
    const int64_t Q = P / 4, N = Q + 1; int64_t in = 0;
    for (int64_t z = 0; z < Q; z++) for (int64_t y = 0; y < Q; y++) for (int64_t x = 0; x < Q; x++) {
        const int64_t q = (z * Q + y) * Q + x; double p[3] = {(double)z, (double)y, (double)x};
        for (int c = 0; c < 3; c++) {   /* the cell's middle is 1.5 voxels past its corner */
            double v = 0; for (int e = 0; e < 8; e++) v += (e & 4 ? .375 : .625) * (e & 2 ? .375 : .625) * (e & 1 ? .375 : .625) * d[(((z + (e >> 2)) * N + y + (e >> 1 & 1)) * N + x + (e & 1)) * 3 + c];
            p[c] += v * .25;
        }
        int64_t i[3]; double t[3]; int ok = 1;
        for (int c = 0; c < 3; c++) { if (p[c] < 0) p[c] = 0; if (p[c] > (double)(Q - 1)) p[c] = (double)(Q - 1); i[c] = (int64_t)p[c]; if (i[c] > Q - 2) i[c] = Q - 2; t[c] = p[c] - (double)i[c]; }
        double v = 0, half = 0; uint8_t m = 0;
        for (int e = 0; e < 8; e++) { const int64_t a = ((i[0] + (e >> 2)) * Q + i[1] + (e >> 1 & 1)) * Q + i[2] + (e & 1); const double g = (e & 4 ? t[0] : 1 - t[0]) * (e & 2 ? t[1] : 1 - t[1]) * (e & 1 ? t[2] : 1 - t[2]); if (g < 1e-6) continue; if (!w0[a]) { ok = 0; break; } v += g * f0[a]; if (w0[a] > 1) half += g, m = w0[a] > m ? w0[a] : m; }
        ok = ok && half >= .5;
        f[q] = ok ? (float)v : 0, w[q] = ok ? m : 0, in += ok;
    }
    return in;
}
/* a piece out of the sheets: an ellipsoid of one grey (or of nothing); nothing is asked in it, but on both sides of it */
static void wa_hole(uint8_t *ct, uint8_t *w, int64_t P, int grey, uint64_t *s)
{
    const int64_t Q = P / 4; double m[3], r[3]; for (int c = 0; c < 3; c++) m[c] = wa_u(s) * (double)P, r[c] = 10 * pow(6, wa_u(s));   /* 10 to 60 voxels: .1 to .6 mm */
    for (int64_t z = (int64_t)fmax(0, m[0] - r[0]); z < P && (double)z < m[0] + r[0]; z++) for (int64_t y = (int64_t)fmax(0, m[1] - r[1]); y < P && (double)y < m[1] + r[1]; y++) {
        const double a = ((double)z - m[0]) / r[0], b = ((double)y - m[1]) / r[1], h = 1 - a * a - b * b; if (h <= 0) continue;
        const double e = r[2] * sqrt(h); const int64_t x0 = (int64_t)fmax(0, ceil(m[2] - e)), x1 = (int64_t)fmin((double)P, floor(m[2] + e) + 1); if (x0 >= x1) continue;
        uint8_t *o = ct + (z * P + y) * P; for (int64_t x = x0; x < x1; x++) if (o[x]) o[x] = (uint8_t)grey;
        memset(w + (z / 4 * Q + y / 4) * Q + x0 / 4, 0, (size_t)((x1 - 1) / 4 - x0 / 4 + 1));
    }
}
/* a voxel and its two neighbours along an axis, a / 256 each of the neighbours: a > 0 blurs, a < 0 sharpens; places outside the scan stay 0 and do not count as neighbours */
static inline __m256i wa_three(__m256i l, __m256i m, __m256i r, __m256i k)
{
    const __m256i no = _mm256_setzero_si256(), h = _mm256_set1_epi32(128); l = _mm256_blendv_epi8(l, m, _mm256_cmpeq_epi8(l, no)), r = _mm256_blendv_epi8(r, m, _mm256_cmpeq_epi8(r, no));
    __m256i o[2];
    for (int i = 0; i < 2; i++) {
        const __m256i a = i ? _mm256_unpackhi_epi8(l, no) : _mm256_unpacklo_epi8(l, no), b = i ? _mm256_unpackhi_epi8(m, no) : _mm256_unpacklo_epi8(m, no), c = i ? _mm256_unpackhi_epi8(r, no) : _mm256_unpacklo_epi8(r, no), ac = _mm256_add_epi16(a, c);
        o[i] = _mm256_packs_epi32(_mm256_srai_epi32(_mm256_add_epi32(_mm256_madd_epi16(_mm256_unpacklo_epi16(ac, b), k), h), 8), _mm256_srai_epi32(_mm256_add_epi32(_mm256_madd_epi16(_mm256_unpackhi_epi16(ac, b), k), h), 8));
    }
    const __m256i v = _mm256_max_epu8(_mm256_packus_epi16(o[0], o[1]), _mm256_set1_epi8(1));
    return _mm256_andnot_si256(_mm256_cmpeq_epi8(m, no), v);
}
static void wa_sharp(uint8_t *ct, int64_t P, int a)
{
    const __m256i k = _mm256_set1_epi32((int)((uint32_t)(uint16_t)a | (uint32_t)(256 - 2 * a) << 16)); const int64_t PP = P * P; uint8_t *b = wa_m((size_t)(2 * PP)), *l = wa_m((size_t)P + 128);
    #define WA_LD(p) _mm256_loadu_si256((const __m256i *)(p))
    for (int64_t z = 0; z < P; z++) {
        uint8_t *o = ct + z * PP;
        for (int64_t y = 0; y < P; y++) { l[31] = o[y * P], memcpy(l + 32, o + y * P, (size_t)P), l[32 + P] = o[y * P + P - 1]; for (int64_t x = 0; x < P; x += 32) _mm256_storeu_si256((__m256i *)(o + y * P + x), wa_three(WA_LD(l + 31 + x), WA_LD(l + 32 + x), WA_LD(l + 33 + x), k)); }
        memcpy(b, o, (size_t)PP);
        for (int64_t y = 0; y < P; y++) { const uint8_t *m = b + y * P, *u = y ? m - P : m, *v = y < P - 1 ? m + P : m; for (int64_t x = 0; x < P; x += 32) _mm256_storeu_si256((__m256i *)(o + y * P + x), wa_three(WA_LD(u + x), WA_LD(m + x), WA_LD(v + x), k)); }
    }
    uint8_t *was = b, *now = b + PP; memcpy(was, ct, (size_t)PP);   /* was: the plane before, as it was */
    for (int64_t z = 0; z < P; z++) {
        uint8_t *o = ct + z * PP; const uint8_t *n = z < P - 1 ? o + PP : o; memcpy(now, o, (size_t)PP);
        for (int64_t x = 0; x < PP; x += 32) { const __m256i u = WA_LD(was + x), m = WA_LD(now + x), v = z < P - 1 ? WA_LD(n + x) : m; _mm256_storeu_si256((__m256i *)(o + x), wa_three(u, m, v, k)); }
        uint8_t *q = was; was = now, now = q;
    }
    #undef WA_LD
    free(b), free(l);
}
static void wa_noise(uint8_t *ct, int64_t P, double sd, uint64_t *s)
{
    enum { N = 1 << 16 }; int8_t *t = wa_m(N + 4096);
    for (int i = 0; i < N + 4096; i++) t[i] = i < N ? (int8_t)fmin(127, fmax(-127, rint(sd * sqrt(-2 * log(1 - wa_u(s))) * cos(2 * M_PI * wa_u(s))))) : t[i - N];
    const __m256i no = _mm256_setzero_si256(), one = _mm256_set1_epi8(1), f = _mm256_set1_epi8((char)0x80);
    for (int64_t y = 0; y < P * P; y++) {
        uint8_t *o = ct + y * P; const int8_t *q = t + (wa_r(s) & (N - 1)); const int fl = P > 4096 ? 0 : 1;
        for (int64_t x = 0; fl && x < P; x += 32) { const __m256i v = _mm256_loadu_si256((const __m256i *)(o + x)), e = _mm256_loadu_si256((const __m256i *)(q + x)); _mm256_storeu_si256((__m256i *)(o + x), _mm256_andnot_si256(_mm256_cmpeq_epi8(v, no), _mm256_max_epu8(_mm256_xor_si256(_mm256_adds_epi8(_mm256_xor_si256(v, f), e), f), one))); }
    }
    free(t);
}
static void wa_hist(const uint8_t *ct, int64_t P, int64_t h[256])
{
    memset(h, 0, 256 * sizeof *h); for (int64_t z = 0; z < P; z++) for (int64_t y = z & 7; y < P; y += 8) { const uint8_t *d = ct + (z * P + y) * P; for (int64_t x = 0; x < P; x += 3) h[d[x]]++; }
}
static void wa_spread(const int64_t h[256], double *mean, double *sd) { double n = 0, m = 0, q = 0; for (int g = 1; g < 256; g++) n += (double)h[g], m += (double)h[g] * g, q += (double)h[g] * g * g; n = fmax(n, 1), *mean = m / n, *sd = sqrt(fmax(q / n - *mean * *mean, 1)); }
/* all of it, by chance; the number of cells still asked comes back */
static int64_t wa_augment(uint8_t *ct, float *f, uint8_t *w, int64_t in, int64_t P, wa_how a, wa_room *m, uint64_t *s)
{
    const int64_t Q = P / 4, N = Q + 1; const size_t V = (size_t)(P * P * P), C = (size_t)(Q * Q * Q);
    if (m->P != P) free(m->t), free(m->d), free(m->f), free(m->w), m->t = wa_m(V + 64), m->d = wa_m(12 * (size_t)(N * N * N) + 64), m->f = wa_m(4 * C), m->w = wa_m(C), m->P = P;
    const int bend = wa_u(s) < a.bend, holes = wa_u(s) < a.holes ? 1 + (int)(8 * wa_u(s)) : 0, sharp = wa_u(s) < a.grey, gamma = wa_u(s) < a.grey, noise = wa_u(s) < a.grey, first = wa_u(s) < .5;
    int64_t h[256]; double mean, sd;
    if (bend) wa_bend(m->d, P, s), memcpy(m->t, ct, V), memset(m->t + V, 0, 64), wa_scan(ct, m->t, m->d, P), memcpy(m->f, f, 4 * C), memcpy(m->w, w, C), in = wa_labels(f, w, m->f, m->w, m->d, P);
    if (holes) {
        wa_hist(ct, P, h), wa_spread(h, &mean, &sd);
        for (int i = 0; i < holes; i++) { const int g = (int)fmax(1, mean + (-1.5 + 1.5 * wa_u(s)) * sd); wa_hole(ct, w, P, wa_u(s) < .3 ? 0 : g, s); }   /* (from about the grey of air to the mean) */
        in = 0; for (size_t i = 0; i < C; i++) in += w[i] > 1;
    }
    for (size_t i = 0; i < C; i++) if (w[i] == 1) w[i] = 0;
    if (gamma) { const double g = exp(.35 * wa_pm(s)); uint8_t t[256]; t[0] = 0; for (int i = 1; i < 256; i++) t[i] = (uint8_t)(1 + lrint(254 * pow((i - 1) / 254., g))); for (size_t i = 0; i < V; i++) ct[i] = t[ct[i]]; }
    wa_hist(ct, P, h), wa_spread(h, &mean, &sd);
    const double ns = .35 * sd * wa_u(s);
    if (noise && first) wa_noise(ct, P, ns, s);   /* (before the blur: noise with a grain) */
    if (sharp) wa_sharp(ct, P, (int)lrint(-30 + 94 * wa_u(s)));   /* (64: 1 2 1) */
    if (noise && !first) wa_noise(ct, P, ns, s);
    return in;
}
