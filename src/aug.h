/* aug.h: the changes of train --aug. No ink is painted, moved on its papyrus or changed by itself: every change is one of the whole crop's geometry (scan and labels sampled once, at the same places), of its greys (blind to the
   labels), or takes papyrus and its labels away. Order: aug_plan before the volume is read, aug_warp for scan and labels, aug_cut, aug_grey. All from the crop's own random numbers. */
#ifndef AUG_H
#define AUG_H
#ifdef __AVX2__
#include <immintrin.h>
#endif
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef __linux__
#include <sys/mman.h>
#endif
#include "crop.h"
#include "../third_party/volcomp/volcomp.h"
typedef struct { double c[3], M[3][3], g; float *u; int n; } warp;   /* place of the crop's voxel p: c + M (p - centre) + a cubic B-spline of the shifts u at every g voxels */
typedef struct { float q[256], b[3]; } look;                          /* a scan's greys at 256 even ranks; the spread of three bands of detail over the whole spread */
static inline uint64_t aug_rng(uint64_t *s) { uint64_t z = (*s += 0x9e3779b97f4a7c15ull); z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull, z = (z ^ (z >> 27)) * 0x94d049bb133111ebull; return z ^ (z >> 31); }
static inline double aug_u(uint64_t *s) { return (double)(aug_rng(s) >> 11) * 0x1p-53; }
static inline double aug_pm(uint64_t *s) { return 2 * aug_u(s) - 1; }

/* the direction along which a u8 box changes most: the sheets' normal; 0 if there is none to speak of */
static inline int aug_normal(const uint8_t *v, const int64_t m[3], const int64_t c[3], int64_t h, int st, double n[3])
{
    double J[3][3] = {}, t = 0;
    const int64_t d[3] = {m[1] * m[2], m[2], 1};
    int64_t a[3], b[3];
    for (int k = 0; k < 3; k++) a[k] = c[k] - h < 2 ? 2 : c[k] - h, b[k] = c[k] + h > m[k] - 3 ? m[k] - 3 : c[k] + h;
    for (int64_t z = a[0]; z <= b[0]; z += st)
        for (int64_t y = a[1]; y <= b[1]; y += st)
            for (int64_t x = a[2]; x <= b[2]; x += st) {
                const uint8_t *q = v + z * d[0] + y * d[1] + x;
                double g[3];
                int ok = 1;
                for (int k = 0; k < 3; k++) ok &= q[2 * d[k]] && q[-2 * d[k]], g[k] = (double)q[2 * d[k]] + q[d[k]] - q[-d[k]] - q[-2 * d[k]];
                if (ok) for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) J[i][j] += g[i] * g[j];
            }
    t = J[0][0] + J[1][1] + J[2][2];
    if (t <= 0) return 0;
    n[0] = .5, n[1] = .6, n[2] = .62;
    double l = 0;
    for (int e = 0; e < 60; e++) {
        double q[3];
        for (int i = 0; i < 3; i++) q[i] = J[i][0] * n[0] + J[i][1] * n[1] + J[i][2] * n[2];
        l = sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2]);
        if (l <= 0) return 0;
        for (int i = 0; i < 3; i++) n[i] = q[i] / l;
    }
    return l > .45 * t;
}
/* any rotation (one in three, and without turn all: one of the 48), size and stretch by axis, a squeeze along the normal n (null: none), a bend. s: voxels of the scan a voxel of the crop; ce: its centre in the scan */
static inline void aug_plan(warp *w, double A, double s, const double ce[3], const int pm[3], int fl, const double *n, int64_t P, int turn, uint64_t *r)
{
    double R[3][3] = {}, S[3], q[4], t = 0;
    const int any = aug_u(r) < .67 && turn, sq = aug_u(r) < .5, bend = aug_u(r) < .5;
    for (int i = 0; i < 4; i += 2) { const double a = sqrt(-2 * log(1 - aug_u(r))), b = 2 * M_PI * aug_u(r); q[i] = a * cos(b), q[i + 1] = a * sin(b); }
    const double iso = pow(1.25, A * aug_pm(r)), k = pow(1.25, A * aug_pm(r));
    for (int i = 0; i < 3; i++) S[i] = iso * pow(1.1, A * aug_pm(r));
    for (int i = 0; i < 3; i++) R[i][pm[i]] = fl >> i & 1 ? -1 : 1;   /* the scan's axis i runs along the crop's pm[i] */
    if (any) {
        for (int i = 0; i < 4; i++) t += q[i] * q[i];
        t = sqrt(t);
        const double a = q[0] / t, b = q[1] / t, c = q[2] / t, d = q[3] / t, sg = fl & 1 ? -1 : 1;
        const double Q[3][3] = {{a * a + b * b - c * c - d * d, 2 * (b * c - a * d), 2 * (b * d + a * c)}, {2 * (b * c + a * d), a * a - b * b + c * c - d * d, 2 * (c * d - a * b)}, {2 * (b * d - a * c), 2 * (c * d + a * b), a * a - b * b - c * c + d * d}};
        for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) R[i][j] = sg * Q[i][j];
    }
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) {   /* (1 + (k - 1) n nT) R diag S */
        double m = R[i][j];
        if (n && sq) for (int l = 0; l < 3; l++) m += (k - 1) * n[i] * n[l] * R[l][j];
        w->M[i][j] = s * m * S[j], w->c[i] = ce[i];
    }
    w->u = nullptr, w->g = 40 + 40 * aug_u(r), w->n = (int)((double)P / w->g) + 5;
    const double a = s * A * .07 * w->g * aug_u(r);
    if (!bend) return;
    w->u = malloc(sizeof(float) * (size_t)(3 * w->n * w->n * w->n));
    for (int i = 0; i < 3 * w->n * w->n * w->n; i++) w->u[i] = (float)(a * aug_pm(r));
}
/* the crop laid so that the sheets' normal n0 runs along its first axis, to either side; the stretch of w's axes kept; r: some 5 degrees off, any turn about the normal, mirrored or not; null: exact */
static inline void aug_pose(warp *w, double s, const double n0[3], uint64_t *r)
{
    double n[3], u[3], v[3], S[3] = {1, 1, 1}, t = 0, th = 0, sg = 1, fl = 1;
    int m = 0;
    for (int i = 0; i < 3; i++) n[i] = n0[i] + (r ? .1 * aug_pm(r) : 0);
    if (r) { th = 2 * M_PI * aug_u(r), sg = aug_u(r) < .5 ? -1 : 1, fl = aug_u(r) < .5 ? -1 : 1; for (int j = 0; j < 3; j++) S[j] = sqrt(w->M[0][j] * w->M[0][j] + w->M[1][j] * w->M[1][j] + w->M[2][j] * w->M[2][j]) / s; }
    for (int i = 0; i < 3; i++) t += n[i] * n[i];
    for (int i = 0; i < 3; i++) { n[i] /= sqrt(t); if (fabs(n[i]) < fabs(n[m])) m = i; }
    t = 0;
    for (int i = 0; i < 3; i++) u[i] = (i == m) - n[m] * n[i], t += u[i] * u[i];
    for (int i = 0; i < 3; i++) u[i] /= sqrt(t);
    for (int i = 0; i < 3; i++) v[i] = n[(i + 1) % 3] * u[(i + 2) % 3] - n[(i + 2) % 3] * u[(i + 1) % 3];
    for (int i = 0; i < 3; i++) w->M[i][0] = s * S[0] * sg * n[i], w->M[i][1] = s * S[1] * (cos(th) * u[i] + sin(th) * v[i]), w->M[i][2] = s * S[2] * fl * (cos(th) * v[i] - sin(th) * u[i]);
}
/* the same places read from another scan of the papyrus, whose voxel lies at A x + b for x in the scan's: the warp of a crop F times finer on the same cube */
static inline warp aug_onto(const warp *w, const double A[3][4], int F)
{
    warp v = *w;
    v.g = w->g * F;
    for (int i = 0; i < 3; i++) {
        v.c[i] = A[i][3];
        for (int k = 0; k < 3; k++) v.c[i] += A[i][k] * w->c[k];
        for (int j = 0; j < 3; j++) { v.M[i][j] = 0; for (int k = 0; k < 3; k++) v.M[i][j] += A[i][k] * w->M[k][j] / F; }
    }
    if (!w->u) return v;
    const int n = w->n * w->n * w->n;
    v.u = malloc(sizeof(float) * 3 * (size_t)n);
    for (int e = 0; e < n; e++) for (int i = 0; i < 3; i++) v.u[3 * e + i] = (float)(A[i][0] * w->u[3 * e] + A[i][1] * w->u[3 * e + 1] + A[i][2] * w->u[3 * e + 2]);
    return v;
}
/* the box of the scan the crop needs: lo, its size m; returns its voxels */
static inline int64_t aug_box(const warp *w, int64_t P, const int64_t n[3], int64_t lo[3], int64_t m[3])
{
    double e = 0;
    if (w->u) for (int i = 0; i < 3 * w->n * w->n * w->n; i++) e = fmax(e, fabs((double)w->u[i]));
    for (int i = 0; i < 3; i++) {
        const double h = .5 * (double)(P - 1) * (fabs(w->M[i][0]) + fabs(w->M[i][1]) + fabs(w->M[i][2])) + e + 1;
        double a = floor(w->c[i] - h), b = ceil(w->c[i] + h) + 1;
        a = fmin(fmax(a, 0), (double)n[i] - 2), b = fmax(fmin(b, (double)n[i]), a + 2);
        lo[i] = (int64_t)a, m[i] = (int64_t)(b - a);
    }
    return m[0] * m[1] * m[2];
}
static inline void aug_bs(double t, float w[4])
{
    const double a = 1 - t;
    w[0] = (float)(a * a * a / 6), w[1] = (float)((3 * t * t * t - 6 * t * t + 4) / 6), w[2] = (float)((3 * a * a * a - 6 * a * a + 4) / 6), w[3] = (float)(t * t * t / 6);
}
/* ct trilinear into oct; the label volumes tg[0..2] (null: none) nearest into otg[k]; tg[2], where 0 is unknown, is 0 where half or more of what the place lies between is unknown */
static inline void aug_warp(const warp *w, const uint8_t *ct, const uint8_t *const tg[3], const int64_t lo[3], const int64_t m[3], int64_t P, uint8_t *oct, uint8_t *const otg[3])
{
    const int64_t d1 = m[2], d0 = m[1] * m[2], of[8] = {0, 1, d1, d1 + 1, d0, d0 + 1, d0 + d1, d0 + d1 + 1};
    const double h = .5 * (double)(P - 1);
    float (*B)[4] = malloc(sizeof *B * (size_t)P), *row = malloc(sizeof(float) * 3 * (size_t)w->n);
    int *I = malloc(sizeof(int) * (size_t)P);
    for (int64_t i = 0; i < P; i++) { const double t = (double)i / w->g; I[i] = (int)t, aug_bs(t - floor(t), B[i]); }
    for (int64_t z = 0, i = 0; z < P; z++)
        for (int64_t y = 0; y < P; y++) {
            const float b[3] = {(float)(w->c[0] - (double)lo[0] + w->M[0][0] * ((double)z - h) + w->M[0][1] * ((double)y - h)), (float)(w->c[1] - (double)lo[1] + w->M[1][0] * ((double)z - h) + w->M[1][1] * ((double)y - h)),
                                (float)(w->c[2] - (double)lo[2] + w->M[2][0] * ((double)z - h) + w->M[2][1] * ((double)y - h))};
            if (w->u) {
                memset(row, 0, sizeof(float) * 3 * (size_t)w->n);
                for (int e = 0; e < 4; e++) for (int f = 0; f < 4; f++) {
                    const float *u = w->u + 3 * (((I[z] + e) * w->n + I[y] + f) * w->n), v = B[z][e] * B[y][f];
                    for (int k = 0; k < 3 * w->n; k++) row[k] += v * u[k];
                }
            }
            for (int64_t x = 0; x < P; x++, i++) {
                float p[3];
                const float dx = (float)((double)x - h);
                for (int k = 0; k < 3; k++) p[k] = b[k] + (float)w->M[k][2] * dx;
                if (w->u) for (int e = 0; e < 4; e++) for (int k = 0; k < 3; k++) p[k] += B[x][e] * row[3 * (I[x] + e) + k];
                oct[i] = 0;
                for (int k = 0; k < 3; k++) if (otg[k]) otg[k][i] = 0;
                if (!(p[0] >= 0 && p[1] >= 0 && p[2] >= 0 && p[0] < (float)(m[0] - 1) && p[1] < (float)(m[1] - 1) && p[2] < (float)(m[2] - 1))) continue;
                const int64_t a = (int64_t)p[0], c = (int64_t)p[1], e = (int64_t)p[2];
                const float fz = p[0] - (float)a, fy = p[1] - (float)c, fx = p[2] - (float)e;
                const float W[8] = {(1 - fz) * (1 - fy) * (1 - fx), (1 - fz) * (1 - fy) * fx, (1 - fz) * fy * (1 - fx), (1 - fz) * fy * fx, fz * (1 - fy) * (1 - fx), fz * (1 - fy) * fx, fz * fy * (1 - fx), fz * fy * fx};
                const int64_t j = a * d0 + c * d1 + e;
                float v = 0;
                int no = 0;
                for (int k = 0; k < 8; k++) v += W[k] * ct[j + of[k]], no |= !ct[j + of[k]];
                const int ne = (fz >= .5f) * 4 + (fy >= .5f) * 2 + (fx >= .5f);
                if (no && !ct[j + of[ne]]) continue;   /* (outside the scan's mask) */
                oct[i] = (uint8_t)(v < 1 ? 1 : v + .5f);
                for (int k = 0; k < 3; k++) if (tg[k]) {
                    float un = 0;
                    if (k == 2) for (int l = 0; l < 8; l++) if (!tg[k][j + of[l]]) un += W[l];
                    if (un < .5f) otg[k][i] = tg[k][j + of[ne]];
                }
            }
        }
    free(B), free(row), free(I);
}
/* memory for a box or a crop of a GB, on large pages where the system has them (a rotated crop's row takes a page a voxel); free() */
static inline void *aug_big(size_t n)
{
#ifdef __linux__
    void *p = aligned_alloc((size_t)1 << 21, (n + ((size_t)1 << 21) - 1) >> 21 << 21);
    if (p) (void)madvise(p, n, MADV_HUGEPAGE);
    return p;
#else
    return malloc(n);
#endif
}
/* aug_warp for the CT alone, 8 voxels at a time (a crop of 1024^3); ct is read up to 3 bytes past a place's upper corner: the box is allocated with 8 to spare. Same values but for the last bit of a float */
static inline void aug_warp_ct(const warp *w, const uint8_t *ct, const int64_t lo[3], const int64_t m[3], int64_t P, uint8_t *oct)
{
#ifdef __AVX2__
    const double h = .5 * (double)(P - 1);
    const int64_t d1 = m[2], d0 = m[1] * m[2];
    enum { YB = 16, XB = 64 };   /* (a tile of the crop at a time, so that what a row crosses is still in the cache for the next one, whichever way the crop lies) */
    float (*B)[4] = malloc(sizeof *B * (size_t)(P + 8)), *rows = malloc(YB * YB * (sizeof(float) * 3 * (size_t)w->n + 32)), *X = malloc(sizeof(float) * 3 * (size_t)(XB + 8));
    int *I = malloc(sizeof(int) * (size_t)(P + 8));
    for (int64_t i = 0; i < P + 8; i++) { const double t = (double)i / w->g; I[i] = (int)t, aug_bs(t - floor(t), B[i]); }
    const __m256 one = _mm256_set1_ps(1), hf = _mm256_set1_ps(.5f), zero = _mm256_setzero_ps(), hi[3] = {_mm256_set1_ps((float)(m[0] - 1)), _mm256_set1_ps((float)(m[1] - 1)), _mm256_set1_ps((float)(m[2] - 1))};
    const __m256i lb = _mm256_set1_epi32(255), zi = _mm256_setzero_si256(), vd0 = _mm256_set1_epi32((int)d0), vd1 = _mm256_set1_epi32((int)d1), by = _mm256_set1_epi32(0x0c080400);
    const int64_t nr = 3 * w->n + 8;
    for (int64_t zb = 0; zb < P; zb += YB) for (int64_t yb = 0; yb < P; yb += YB) for (int64_t xb = 0; xb < P; xb += XB)
    for (int64_t z = zb; z < zb + YB && z < P; z++) for (int64_t y = yb; y < yb + YB && y < P; y++) {
        uint8_t *o = oct + (z * P + y) * P;
        float *row = rows + ((z - zb) * YB + y - yb) * nr;
        if (w->u && !xb) {
            memset(row, 0, sizeof(float) * 3 * (size_t)w->n);
            for (int e = 0; e < 4; e++) for (int f = 0; f < 4; f++) {
                const float *u = w->u + 3 * (((I[z] + e) * w->n + I[y] + f) * w->n), v = B[z][e] * B[y][f];
                for (int k = 0; k < 3 * w->n; k++) row[k] += v * u[k];
            }
        }
        const int64_t xe = xb + XB < P ? xb + XB : P, xn = xe - xb;
        for (int k = 0; k < 3; k++) {
            const float b = (float)(w->c[k] - (double)lo[k] + w->M[k][0] * ((double)z - h) + w->M[k][1] * ((double)y - h)), mx = (float)w->M[k][2];
            float *q = X + k * (XB + 8);
            for (int64_t x = 0; x < xn; x++) q[x] = b + mx * (float)((double)(x + xb) - h);
            if (w->u && w->g >= 128) {   /* (the bend at every eighth voxel, a line between: under .004 voxels off) */
                const __m256 rp = _mm256_setr_ps(0, .125f, .25f, .375f, .5f, .625f, .75f, .875f);
                float d = 0, e = 0;
                for (int64_t x = 0; x < xn + 8; x += 8, d = e) {
                    const float *u = row + 3 * I[x + xb] + k, *g = B[x + xb];
                    e = g[0] * u[0] + g[1] * u[3] + g[2] * u[6] + g[3] * u[9];
                    if (x) _mm256_storeu_ps(q + x - 8, _mm256_add_ps(_mm256_loadu_ps(q + x - 8), _mm256_add_ps(_mm256_set1_ps(d), _mm256_mul_ps(rp, _mm256_set1_ps(e - d)))));
                }
            } else if (w->u) for (int64_t x = 0; x < xn; x++) { const float *u = row + 3 * I[x + xb] + k, *g = B[x + xb]; q[x] += g[0] * u[0] + g[1] * u[3] + g[2] * u[6] + g[3] * u[9]; }
            for (int64_t x = xn; x < (xn + 7) / 8 * 8; x++) q[x] = -1;
        }
        for (int64_t x = xb; x < xe; x += 8) {
            const __m256 pz = _mm256_loadu_ps(X + x - xb), py = _mm256_loadu_ps(X + XB + 8 + x - xb), px = _mm256_loadu_ps(X + 2 * (XB + 8) + x - xb);
            __m256 in = _mm256_and_ps(_mm256_and_ps(_mm256_cmp_ps(pz, zero, _CMP_GE_OQ), _mm256_cmp_ps(pz, hi[0], _CMP_LT_OQ)), _mm256_and_ps(_mm256_cmp_ps(py, zero, _CMP_GE_OQ), _mm256_cmp_ps(py, hi[1], _CMP_LT_OQ)));
            in = _mm256_and_ps(in, _mm256_and_ps(_mm256_cmp_ps(px, zero, _CMP_GE_OQ), _mm256_cmp_ps(px, hi[2], _CMP_LT_OQ)));
            const int im = _mm256_movemask_ps(in);
            const int64_t left = P - x < 8 ? P - x : 8;
            if (!im) { memset(o + x, 0, (size_t)left); continue; }
            const __m256 gz = _mm256_floor_ps(pz), gy = _mm256_floor_ps(py), gx = _mm256_floor_ps(px), fz = _mm256_sub_ps(pz, gz), fy = _mm256_sub_ps(py, gy), fx = _mm256_sub_ps(px, gx);
            const __m256i j = _mm256_and_si256(_mm256_castps_si256(in), _mm256_add_epi32(_mm256_add_epi32(_mm256_mullo_epi32(_mm256_cvttps_epi32(gz), vd0), _mm256_mullo_epi32(_mm256_cvttps_epi32(gy), vd1)), _mm256_cvttps_epi32(gx)));   /* (0 outside; the box is under 2^31 voxels) */
            const __m256i q[4] = {_mm256_i32gather_epi32((const int *)(const void *)ct, j, 1), _mm256_i32gather_epi32((const int *)(const void *)(ct + d1), j, 1), _mm256_i32gather_epi32((const int *)(const void *)(ct + d0), j, 1), _mm256_i32gather_epi32((const int *)(const void *)(ct + d0 + d1), j, 1)};
            __m256 l[4], ne[4];
            __m256i no = zi;
            const __m256 nx = _mm256_cmp_ps(fx, hf, _CMP_GE_OQ);
            for (int e = 0; e < 4; e++) {
                const __m256i v = q[e], a = _mm256_and_si256(v, lb), b = _mm256_and_si256(_mm256_srli_epi32(v, 8), lb);
                no = _mm256_or_si256(no, _mm256_or_si256(_mm256_cmpeq_epi32(a, zi), _mm256_cmpeq_epi32(b, zi)));
                const __m256 fa = _mm256_cvtepi32_ps(a), fb = _mm256_cvtepi32_ps(b);
                l[e] = _mm256_add_ps(fa, _mm256_mul_ps(fx, _mm256_sub_ps(fb, fa))), ne[e] = _mm256_blendv_ps(fa, fb, nx);
            }
            const __m256 ly = _mm256_add_ps(l[0], _mm256_mul_ps(fy, _mm256_sub_ps(l[1], l[0]))), hy = _mm256_add_ps(l[2], _mm256_mul_ps(fy, _mm256_sub_ps(l[3], l[2])));
            __m256 v = _mm256_add_ps(ly, _mm256_mul_ps(fz, _mm256_sub_ps(hy, ly)));
            const __m256 my = _mm256_cmp_ps(fy, hf, _CMP_GE_OQ), n = _mm256_blendv_ps(_mm256_blendv_ps(ne[0], ne[1], my), _mm256_blendv_ps(ne[2], ne[3], my), _mm256_cmp_ps(fz, hf, _CMP_GE_OQ));
            const __m256 out = _mm256_and_ps(_mm256_castsi256_ps(no), _mm256_cmp_ps(n, zero, _CMP_EQ_OQ));   /* (outside the scan's mask) */
            v = _mm256_and_ps(_mm256_andnot_ps(out, in), _mm256_max_ps(_mm256_add_ps(v, hf), one));
            const __m256i t = _mm256_shuffle_epi8(_mm256_cvttps_epi32(v), by);
            uint8_t r[8];
            _mm_storel_epi64((__m128i *)(void *)r, _mm_unpacklo_epi32(_mm256_castsi256_si128(t), _mm256_extracti128_si256(t, 1)));
            if (left == 8) memcpy(o + x, r, 8); else memcpy(o + x, r, (size_t)left);
        }
    }
    free(B), free(rows), free(X), free(I);
#else
    aug_warp(w, ct, (const uint8_t *const[3]){}, lo, m, P, oct, (uint8_t *const[3]){});
#endif
}
static inline void aug_blur(float *v, float *l, int64_t P, double sg)
{
    const int K = (int)ceil(3 * sg);
    float w[16];
    double t = 0;
    for (int k = 0; k <= K; k++) w[k] = (float)exp(-.5 * k * k / (sg * sg)), t += (k ? 2 : 1) * (double)w[k];
    for (int k = 0; k <= K; k++) w[k] /= (float)t;
    for (int64_t a = 0; a < P; a++) for (int64_t b = 0; b < P; b++) {   /* x */
        float *q = v + (a * P + b) * P;
        for (int64_t i = 0; i < P + 2 * K; i++) l[i] = q[i < K ? 0 : i > P + K - 1 ? P - 1 : i - K];
        for (int64_t i = 0; i < P; i++) { float s = w[0] * l[i + K]; for (int k = 1; k <= K; k++) s += w[k] * (l[i + K - k] + l[i + K + k]); q[i] = s; }
    }
    for (int ax = 0; ax < 2; ax++) {   /* y, z: a row of x at a time */
        const int64_t st = ax ? P * P : P, so = ax ? P : P * P;
        for (int64_t a = 0; a < P; a++) {
            float *o = v + a * so;
            for (int64_t i = 0; i < P + 2 * K; i++) memcpy(l + i * P, o + (i < K ? 0 : i > P + K - 1 ? P - 1 : i - K) * st, sizeof(float) * (size_t)P);
            for (int64_t i = 0; i < P; i++) {
                float *q = o + i * st;
                const float *c = l + (i + K) * P;
                for (int64_t x = 0; x < P; x++) q[x] = w[0] * c[x];
                for (int k = 1; k <= K; k++) { const float *e = c - k * P, *f = c + k * P, g = w[k]; for (int64_t x = 0; x < P; x++) q[x] += g * (e[x] + f[x]); }
            }
        }
    }
}
/* v: what is left of it after blurs of .7, 1.5 and 3 voxels; D[k]: the detail each takes away */
static inline void aug_split(int64_t P, float *D[3], float *v)
{
    static const double sg[3] = {.7, 1.327, 2.598};   /* (each after the ones before) */
    const int64_t Q = P * P * P;
    float *l = malloc(sizeof(float) * (size_t)((P + 32) * P));
    for (int k = 0; k < 3; k++) {
        memcpy(D[k], v, sizeof(float) * (size_t)Q), aug_blur(v, l, P, sg[k]);
        for (int64_t i = 0; i < Q; i++) D[k][i] -= v[i];
    }
    free(l);
}
/* the greys' two groups, air and papyrus: their means; the border between them */
static inline double aug_two(const uint8_t *ct, int64_t Q, double m[2])
{
    int64_t h[256] = {};
    double c, sd;
    for (int64_t i = 0; i < Q; i++) h[ct[i]]++;
    crop_stats(h, &c, &sd), m[0] = m[1] = c;
    for (int e = 0; e < 12; e++) {
        double k[2] = {}, u[2] = {};
        for (int v = 1; v < 256; v++) k[v > c] += (double)h[v], u[v > c] += (double)h[v] * v;
        for (int g = 0; g < 2; g++) if (k[g] > 0) m[g] = u[g] / k[g];
        c = .5 * (m[0] + m[1]);
    }
    return c;
}
/* one side of a sheet's surroundings made air: beyond a plane along a labelled face, 230 um or more past every labelled voxel of a face, so that the sheets with labels stay. The air is like the crop's own: the mean,
   and the spread of four bands of detail, of a block of 32^3 that holds air alone. Returns 1 if it was done; without such a block, or with nothing to take away, the crop is left alone */
static inline int aug_air(uint8_t *ct, uint8_t *kn, const uint8_t *la, int64_t P, uint64_t *r)
{
    const int64_t Q = P * P * P, B = 32;
    int64_t n = 0, i = 0, at[3] = {-1, 0, 0}, few = B * B * B / 500;
    double g2[2], nn[3];
    if (la) for (int64_t v = 0; v < Q; v++) n += la[v] && la[v] != 2;
    if (!n) return 0;
    n = (int64_t)(aug_rng(r) % (uint64_t)n);
    while (!(la[i] && la[i] != 2 && !n--)) i++;
    const int64_t c[3] = {i / (P * P), i / P % P, i % P}, m[3] = {P, P, P};
    const double past = 24 + 40 * aug_u(r), cut = aug_two(ct, Q, g2);
    int sg = aug_u(r) < .5 ? -1 : 1;
    uint64_t w = aug_rng(r) | 1;
    if (!aug_normal(ct, m, c, 14, 1, nn)) return 0;
    double hi[2] = {-1e9, -1e9};
    for (int64_t z = 0, j = 0; z < P; z++) for (int64_t y = 0; y < P; y++) for (int64_t x = 0; x < P; x++, j++) if (la[j] && la[j] != 2) {
        const double e = nn[0] * (double)(z - c[0]) + nn[1] * (double)(y - c[1]) + nn[2] * (double)(x - c[2]);
        hi[0] = fmax(hi[0], -e), hi[1] = fmax(hi[1], e);
    }
    const double far[2] = {-(nn[0] * (nn[0] > 0 ? -c[0] : P - c[0]) + nn[1] * (nn[1] > 0 ? -c[1] : P - c[1]) + nn[2] * (nn[2] > 0 ? -c[2] : P - c[2])),
                           nn[0] * (nn[0] > 0 ? P - c[0] : -c[0]) + nn[1] * (nn[1] > 0 ? P - c[1] : -c[1]) + nn[2] * (nn[2] > 0 ? P - c[2] : -c[2])};   /* the crop's last corner on each side */
    if (hi[sg > 0] + past + 24 > far[sg > 0]) sg = -sg;
    if (hi[sg > 0] + past + 24 > far[sg > 0]) return 0;
    const double d = hi[sg > 0] + past;
    for (int64_t z = 0; z + B <= P; z += 16) for (int64_t y = 0; y + B <= P; y += 16) for (int64_t x = 0; x + B <= P; x += 16) {
        int64_t k = 0;
        for (int64_t a = z; a < z + B && k <= few; a++) for (int64_t b = y; b < y + B; b++) for (int64_t e = x; e < x + B; e++) { const uint8_t v = ct[(a * P + b) * P + e]; k += !v || v > cut; }
        if (k <= few) few = k, at[0] = z, at[1] = y, at[2] = x;
        if (at[0] >= 0 && !few) z = y = x = P;
    }
    if (at[0] < 0) return 0;
    float *f = malloc(sizeof(float) * 4 * (size_t)Q), *D[4] = {f + Q, f + 2 * Q, f + 3 * Q, f};
    double sd[2][4], mu = 0;
    for (int t = 0; t < 2; t++) {   /* the scan, then white noise that is brought to its spreads */
        for (int64_t j = 0; j < Q; j++) {
            if (t) w ^= w << 13, w ^= w >> 7, w ^= w << 17;
            f[j] = !t ? (float)ct[j] : (float)((w & 255) + (w >> 8 & 255) + (w >> 16 & 255) + (w >> 24 & 255)) - 510;
        }
        aug_split(P, D, f);
        for (int k = 0; k < 4; k++) {
            double a = 0, b = 0, q = 0;
            if (t) for (int64_t j = 0; j < Q; j += 5) a += D[k][j], b += (double)D[k][j] * D[k][j], q++;
            else for (int64_t z = 4; z < B - 4; z++) for (int64_t y = 4; y < B - 4; y++) for (int64_t x = 4; x < B - 4; x++) { const double v = D[k][((at[0] + z) * P + at[1] + y) * P + at[2] + x]; a += v, b += v * v, q++; }
            a /= q, sd[t][k] = sqrt(fmax(b / q - a * a, 1e-9));
            if (!t) mu += a;
        }
    }
    for (int64_t z = 0, j = 0; z < P; z++) for (int64_t y = 0; y < P; y++) for (int64_t x = 0; x < P; x++, j++) {
        const double e = sg * (nn[0] * (double)(z - c[0]) + nn[1] * (double)(y - c[1]) + nn[2] * (double)(x - c[2])) - d;
        if (e <= 0 || !ct[j]) continue;
        double v = mu;
        for (int k = 0; k < 4; k++) v += (double)D[k][j] * sd[0][k] / sd[1][k];
        if (e < 2) v = (1 - e / 2) * ct[j] + e / 2 * v;
        ct[j] = (uint8_t)(v < 1 ? 1 : v > 255 ? 255 : v + .5), kn[j] = 0;
    }
    return free(f), 1;
}
/* 1 to 4 blocks of 16 to 48 voxels a side, or slabs 4 to 16 thick, blanked: as no scan, as air, or with the crop's mean */
static inline void aug_blocks(uint8_t *ct, uint8_t *kn, int64_t P, uint64_t *r)
{
    double g[2];
    const int n = 1 + (int)(aug_rng(r) % 4);
    (void)aug_two(ct, P * P * P, g);
    const uint8_t fill[3] = {0, (uint8_t)(g[0] + .5), (uint8_t)(.5 * (g[0] + g[1]) + .5)};
    for (int b = 0; b < n; b++) {
        int64_t lo[3], hi[3];
        const int slab = aug_u(r) < .25, ax = (int)(aug_rng(r) % 3), f = (int)(aug_rng(r) % 3);
        for (int a = 0; a < 3; a++) {
            const double s = slab ? (a == ax ? 4 + 12 * aug_u(r) : (double)P * (.4 + .6 * aug_u(r))) : 16 + 32 * aug_u(r);
            lo[a] = (int64_t)((double)P * aug_u(r) - .5 * s), hi[a] = lo[a] + (int64_t)s, lo[a] = lo[a] < 0 ? 0 : lo[a], hi[a] = hi[a] > P ? P : hi[a];
        }
        for (int64_t z = lo[0]; z < hi[0]; z++) for (int64_t y = lo[1]; y < hi[1]; y++) for (int64_t x = lo[2]; x < hi[2]; x++) { const int64_t i = (z * P + y) * P + x; if (ct[i]) ct[i] = fill[f]; kn[i] = 0; }
    }
}
/* papyrus taken away, with its labels. kn: made 0 there; la: labels, for the sheets' places. Returns 1 for blocks, 2 for air, 3 for both */
static inline int aug_cut(double A, uint8_t *ct, uint8_t *kn, const uint8_t *la, int64_t P, uint64_t *r)
{
    const int bl = aug_u(r) < .4 * A, ai = aug_u(r) < .12 * A && aug_air(ct, kn, la, P, r);
    if (bl) aug_blocks(ct, kn, P, r);
    return bl + 2 * ai;
}
/* a trial (train --hide): 1 to 3 blocks of 12 to 32 voxels a side laid on labelled ink, their greys the crop's mean, the labels KEPT (kn 2): what lies there can only be told from the strokes around it. 1 if there was ink */
static inline int aug_hide(uint8_t *ct, uint8_t *kn, const uint8_t *la, int64_t P, uint64_t *r)
{
    const int64_t Q = P * P * P;
    int64_t n = 0;
    double g[2];
    for (int64_t i = 0; i < Q; i++) n += la[i] > 127 && kn[i];
    if (!n) return 0;
    (void)aug_two(ct, Q, g);
    const uint8_t f = (uint8_t)(.5 * (g[0] + g[1]) + .5);
    for (int b = 1 + (int)(aug_rng(r) % 3); b > 0; b--) {
        int64_t k = (int64_t)(aug_rng(r) % (uint64_t)n), i = 0, lo[3], hi[3];
        while (!(la[i] > 127 && kn[i] && !k--)) i++;
        const int64_t at[3] = {i / (P * P), i / P % P, i % P};
        for (int a = 0; a < 3; a++) { const double s = 12 + 20 * aug_u(r); lo[a] = (int64_t)((double)at[a] - s * aug_u(r)), hi[a] = lo[a] + (int64_t)s, lo[a] = lo[a] < 0 ? 0 : lo[a], hi[a] = hi[a] > P ? P : hi[a]; }
        for (int64_t z = lo[0]; z < hi[0]; z++) for (int64_t y = lo[1]; y < hi[1]; y++) for (int64_t x = lo[2]; x < hi[2]; x++) { const int64_t j = (z * P + y) * P + x; if (ct[j] && kn[j]) ct[j] = f, kn[j] = 2; }
    }
    return 1;
}
/* aug_split of a crop, and its look: lk */
static inline void aug_bands(const uint8_t *ct, int64_t P, float *D[3], float *v, look *lk)
{
    const int64_t Q = P * P * P;
    int64_t h[256] = {}, n = 0, c = 0;
    double mu, sd;
    for (int64_t i = 0; i < Q; i++) h[ct[i]]++;
    crop_stats(h, &mu, &sd);
    for (int i = 1; i < 256; i++) n += h[i];
    for (int k = 0, g = 1; k < 256; k++) { while (g < 255 && (double)(c + h[g]) < (k + .5) / 256 * (double)n) c += h[g++]; lk->q[k] = (float)g; }
    for (int64_t i = 0; i < Q; i++) v[i] = ct[i] ? (float)ct[i] : (float)mu;
    aug_split(P, D, v);
    for (int k = 0; k < 3; k++) {
        double s = 0;
        for (int64_t i = 0; i < Q; i++) s += (double)D[k][i] * D[k][i];
        lk->b[k] = (float)(sqrt(s / (double)Q) / sd);
    }
}
/* one look for all scans, from the crop alone (train --eq, a trial). 1: greys by rank, spread evenly over 1 to 255; 2: the three bands of detail brought to one share of the spread first (EQB; at most x or / 3), then 1; 3: air and papyrus at 70 and 160, straight between and beyond; 4: 2's bands, then 3 */
static const float EQB[3] = {.35f, .33f, .4f};
static inline void aug_eq(int how, uint8_t *ct, int64_t P)
{
    const int64_t Q = P * P * P;
    uint8_t T[256];
    if (how == 2 || how == 4) {
        float *f = malloc(sizeof(float) * 4 * (size_t)Q), *D[3] = {f + Q, f + 2 * Q, f + 3 * Q}, g[3];
        look me;
        aug_bands(ct, P, D, f, &me);
        for (int k = 0; k < 3; k++) g[k] = fminf(fmaxf(EQB[k] / fmaxf(me.b[k], 1e-3f), 1 / 3.f), 3);
        for (int64_t i = 0; i < Q; i++) if (ct[i]) { const float v = f[i] + g[0] * D[0][i] + g[1] * D[1][i] + g[2] * D[2][i]; ct[i] = (uint8_t)(v < 1 ? 1 : v > 255 ? 255 : v + .5f); }
        free(f);
    }
    if (how >= 3) {
        double m[2];
        (void)aug_two(ct, Q, m);
        for (int i = 0; i < 256; i++) { const double v = 70 + 90 * (i - m[0]) / fmax(m[1] - m[0], 4); T[i] = (uint8_t)(!i ? 0 : v < 1 ? 1 : v > 255 ? 255 : v + .5); }
    } else {
        int64_t h[256] = {}, n = 0, c = 0;
        for (int64_t i = 0; i < Q; i++) h[ct[i]]++;
        for (int i = 1; i < 256; i++) n += h[i];
        T[0] = 0;
        for (int i = 1; i < 256; i++) T[i] = (uint8_t)(1.5 + 254 * ((double)c + .5 * (double)h[i]) / (double)(n ? n : 1)), c += h[i];
    }
    for (int64_t i = 0; i < Q; i++) ct[i] = T[ct[i]];
}
/* the greys: another scan's look (to: null: none), blur or sharpening, a curve, a slow drift, noise (nw: its volume of nz^3 with the measured spectrum, ns: its spread at each grey; null: white), the look of volcomp at q 4 to 10 */
static inline void aug_grey(double A, uint8_t *ct, int64_t P, const look *to, const int8_t *nw, int nz, const float *ns, int codec, uint64_t *r)
{
    const int64_t Q = P * P * P;
    float *f = malloc(sizeof(float) * 4 * (size_t)Q), *D[3] = {f + Q, f + 2 * Q, f + 3 * Q}, cv[257], g[3];
    look me;
    aug_bands(ct, P, D, f, &me);
    const double pf = fmax(A, 1);   /* (over 1: each more often too) */
    const int mix = aug_u(r) < .4 * pf && to, bl = aug_u(r) < .6 * pf, cu = aug_u(r) < .6 * pf, dr = aug_u(r) < .4 * pf, no = aug_u(r) < .5 * pf, q8 = aug_u(r) < .3 && codec;
    const double t = fmin(A * (.2 + .7 * aug_u(r)), 1), b = bl ? A * (-1.2 + 1.7 * aug_u(r)) : 0, ga = cu ? pow(1.6, A * aug_pm(r)) : 1, a1 = cu ? .07 * A * aug_pm(r) : 0, a2 = cu ? .03 * A * aug_pm(r) : 0, na = no ? A * aug_u(r) : 0;
    double lin[3], amp[3], ph[3];
    for (int k = 0; k < 3; k++) {
        g[k] = (float)exp(b * (k ? k == 1 ? .5 : .15 : 1));
        if (mix) g[k] *= (float)fmin(fmax(pow((double)to->b[k] / fmax(me.b[k], 1e-3), t), .5), 2);
        lin[k] = dr ? .12 * A * aug_pm(r) : 0, amp[k] = dr ? .05 * A * aug_u(r) : 0, ph[k] = 2 * M_PI * aug_u(r);
    }
    for (int i = 0; i < 257; i++) {
        double v = i;
        if (mix) { int k = 0; while (k < 255 && me.q[k] < (float)i) k++; int e = k; while (e < 255 && me.q[e + 1] <= (float)i) e++; v = (1 - t) * v + t * .5 * (double)(to->q[k] + to->q[e]); }
        const double u = fmin(v / 255, 1), w = u + a1 * sin(M_PI * u) + a2 * sin(2 * M_PI * u);
        cv[i] = (float)(255 * pow(fmax(w, 0), ga));
    }
    const int oz = (int)(aug_rng(r) % (uint64_t)(nz ? nz : 1)), oy = (int)(aug_rng(r) % (uint64_t)(nz ? nz : 1)), ox = (int)(aug_rng(r) % (uint64_t)(nz ? nz : 1));
    float *X = malloc(sizeof(float) * (size_t)P);
    for (int64_t x = 0; x < P; x++) X[x] = (float)(lin[2] * (2. * (double)x / (double)P - 1) + amp[2] * cos(2 * M_PI * (double)x / (1.3 * (double)P) + ph[2]));
    uint64_t w = aug_rng(r) | 1;
    for (int64_t z = 0, i = 0; z < P; z++)
        for (int64_t y = 0; y < P; y++) {
            const float e = 1 + (float)(lin[0] * (2. * (double)z / (double)P - 1) + amp[0] * cos(2 * M_PI * (double)z / (1.3 * (double)P) + ph[0]) + lin[1] * (2. * (double)y / (double)P - 1) + amp[1] * cos(2 * M_PI * (double)y / (1.3 * (double)P) + ph[1]));
            const int8_t *nr = nw ? nw + (((z + oz) % nz) * nz + (y + oy) % nz) * nz : nullptr;
            for (int64_t x = 0; x < P; x++, i++) {
                if (!ct[i]) continue;
                float v = f[i] + g[0] * D[0][i] + g[1] * D[1][i] + g[2] * D[2][i];
                v = v < 1 ? 1 : v > 255 ? 255 : v;
                const int k = (int)v;
                v = (cv[k] + (v - (float)k) * (cv[k + 1] - cv[k])) * (e + X[x]);
                if (na > 0) {
                    if (nr) v += (float)na / 32 * ns[k] * (float)nr[(x + ox) % nz];
                    else w ^= w << 13, w ^= w >> 7, w ^= w << 17, v += (float)na * .04f * ((float)((w & 255) + (w >> 8 & 255) + (w >> 16 & 255) + (w >> 24 & 255)) - 510) / 3;
                }
                ct[i] = (uint8_t)(v < 1 ? 1 : v > 255 ? 255 : v + .5f);
            }
        }
    free(f), free(X);
    if (!q8) return;
    enum { C = 128, V = C * C * C };
    const float q = (float)(int)(4 + 7 * aug_u(r));
    uint8_t *a = malloc(V), *o = malloc(V), *en = malloc(VOLCOMP_ENCODE_BOUND);
    int64_t of[3];
    for (int k = 0; k < 3; k++) of[k] = (int64_t)(aug_rng(r) % C);
    for (int64_t z = -of[0]; z < P; z += C) for (int64_t y = -of[1]; y < P; y += C) for (int64_t x = -of[2]; x < P; x += C) {   /* its blocks, at any offset; outside the crop, the crop's border */
        size_t k = 0;
        for (int64_t i = 0, j = 0; i < C; i++) for (int64_t c = 0; c < C; c++) for (int64_t d = 0; d < C; d++, j++) {
#define CL(u) ((u) < 0 ? 0 : (u) > P - 1 ? P - 1 : (u))
            a[j] = ct[(CL(z + i) * P + CL(y + c)) * P + CL(x + d)];
#undef CL
        }
        if (volcomp_encode(a, q, en, VOLCOMP_ENCODE_BOUND, &k) || volcomp_decode(en, k, o, V)) continue;
        for (int64_t i = 0, j = 0; i < C; i++) for (int64_t c = 0; c < C; c++) for (int64_t d = 0; d < C; d++, j++)
            if (z + i >= 0 && z + i < P && y + c >= 0 && y + c < P && x + d >= 0 && x + d < P) { uint8_t *p = &ct[((z + i) * P + y + c) * P + x + d]; if (*p) *p = o[j] ? o[j] : 1; }
    }
    free(a), free(o), free(en);
}
#endif
