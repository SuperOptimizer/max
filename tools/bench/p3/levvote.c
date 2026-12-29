/* levvote.c: the inner loops of levels.py's field() (what every patch says about the points of the grid near it), of its fill3() and of surfmap.py's map (what every patch says about the pixels near it). Built without a C library, for ctypes,
   and without fused or reordered sums, so that it gives numpy's bytes:
     mcc -std=c23 -O2 -march=native -ffp-contract=off -fno-math-errno -nostdlib -shared -fPIC -o bin/levvote.so tools/bench/p3/levvote.c
   Both take bin/levvote.so if it is there, else they do the same in numpy (some fifteen times slower). */
#include <stdint.h>
#include <math.h>
#include <stddef.h>
extern void *malloc(size_t);
extern void free(void *);
/* the greatest value of each lot, as np.maximum.at */
void most(int64_t n, const int32_t *restrict b, const float *restrict v, double *restrict e) { for (int64_t i = 0; i < n; i++) if ((double)v[i] > e[b[i]]) e[b[i]] = (double)v[i]; }
/* m patches: x place, n normal, e1 e2 axes, sp the sheets' distance, t count, th angle, rel relief (4 x 4, 1/32 cell); the grid: S cells a step, ng planes of ny x nx from oz oy ox (steps); an: each point's angle; A, V: weights and weighted counts added up */
void vote(int64_t m, const float *restrict x, const float *restrict n, const float *restrict e1, const float *restrict e2, const float *restrict sp, const double *restrict t, const float *restrict th, const int8_t *restrict rel,
          int S, int64_t ng, int64_t ny, int64_t nx, int64_t oz, int64_t oy, int64_t ox, const float *restrict an, float *restrict A, float *restrict V)
{
    /* patch by patch, the points round it 3 to each side; but added up as numpy does and its sums want it: a stretch of patches at a time, and in it point by point round the patch, all patches each. So what each says is laid by first */
    enum { LOT = 20000, FAR = 343 };
    typedef struct { double w, v; int64_t at; } said;
    said *lay = malloc(sizeof(said) * LOT * FAR);
    int32_t len[FAR];
    for (int o = 0; o < FAR; o++) len[o] = 0;
    for (int64_t i = 0; i < m; i++) {
        const float *X = x + 3 * i, *N = n + 3 * i, *E = e1 + 3 * i, *F = e2 + 3 * i, far = .75f * sp[i] + 1.f;
        int64_t q[3];
        float D[3][7];
        for (int k = 0; k < 3; k++) { q[k] = (int64_t)__builtin_floorf(X[k] / (float)S + .5f) - 3; for (int o = 0; o < 7; o++) D[k][o] = (float)((double)((q[k] + o) * S) - (double)X[k]); }
        const int64_t w0 = q[2] - ox;
        for (int a = 0; a < 7; a++) for (int b = 0; b < 7; b++) {
            const int64_t z = q[0] + a - oz, y = q[1] + b - oy;
            if (z < 0 || z >= ng || y < 0 || y >= ny) continue;
            const float d0 = D[0][a], d1 = D[1][b], s1 = d0 * N[0] + d1 * N[1], l1 = d0 * d0 + d1 * d1;
            float sv[7], lv[7];
            for (int o = 0; o < 7; o++) sv[o] = s1 + D[2][o] * N[2], lv[o] = (l1 + D[2][o] * D[2][o]) - sv[o] * sv[o];
            for (int o = 0; o < 7; o++) {
                const float s = sv[o], l2 = lv[o], d2 = D[2][o];
                const int64_t w = w0 + o;
                if (!(l2 < 121.f) || !(__builtin_fabsf(s) < far) || w < 0 || w >= nx) continue;
                float g1 = (d0 * E[0] + d1 * E[1] + d2 * E[2] + 6.f) / 4.f, g2 = (d0 * F[0] + d1 * F[1] + d2 * F[2] + 6.f) / 4.f;
                g1 = g1 < 0.f ? 0.f : g1 > 3.f ? 3.f : g1, g2 = g2 < 0.f ? 0.f : g2 > 3.f ? 3.f : g2;
                const int ia = (int)g1 < 2 ? (int)g1 : 2, ib = (int)g2 < 2 ? (int)g2 : 2;
                const double f = (double)g1 - ia, g = (double)g2 - ib;
                const int8_t *R = rel + 16 * i + 4 * ia + ib;
                const double r = ((1 - f) * ((1 - g) * R[0] + g * R[1]) + f * ((1 - g) * R[4] + g * R[5])) / 32., p = ((double)s - r) / (double)sp[i];
                const float c = 1.f - l2 / 121.f, c2 = c * c;
                const double u = 1 - 1.2 * __builtin_fabs(p), wt = (double)c2 * (u > .01 ? u : .01);
                const int64_t at = (z * ny + y) * nx + w;
                float dt = an[at] - th[i];
                dt -= __builtin_rintf(dt);
                const int k = (a * 7 + b) * 7 + o;
                lay[(int64_t)k * LOT + len[k]++] = (said){wt, wt * (t[i] + p - (double)dt), at};
            }
        }
        if ((i + 1) % LOT && i + 1 < m) continue;
        for (int o = 0; o < FAR; o++) {
            for (const said *q = lay + (int64_t)o * LOT, *end = q + len[o]; q < end; q++) A[q->at] = (float)((double)A[q->at] + q->w), V[q->at] = (float)((double)V[q->at] + q->v);
            len[o] = 0;
        }
    }
    free(lay);
}
/* fill3()'s smoothing: each point that is not known (K) the mean of its six neighbours, it times, in P: n planes of a x b with a rim of one all round. t: a plane, was: a plane */
void smooth(int64_t n, int64_t a, int64_t b, const uint8_t *restrict K, int it, float *restrict P, float *restrict t, float *restrict was)
{
    const int64_t W = b + 2, A = (a + 2) * W;
    for (int k = 0; k < it; k++) {
        for (int64_t y = 0; y < a; y++) for (int64_t x = 0; x < b; x++) was[y * b + x] = P[(y + 1) * W + x + 1];
        for (int64_t z = 1; z <= n; z++) {
            for (int64_t y = 0; y < a; y++) {
                const float *restrict q = P + z * A + (y + 1) * W + 1, *restrict o = q + A, *restrict up = q - W, *restrict dn = q + W, *restrict l = q - 1, *restrict r = q + 1, *restrict v = was + y * b;
                float *restrict u = t + y * b;
                for (int64_t x = 0; x < b; x++) u[x] = (v[x] + o[x] + up[x] + dn[x] + l[x] + r[x]) / 6.f;
            }
            for (int64_t y = 0; y < a; y++) {
                float *restrict q = P + z * A + (y + 1) * W + 1, *restrict v = was + y * b;
                const float *restrict u = t + y * b;
                const uint8_t *restrict f = K + ((z - 1) * a + y) * b;
                for (int64_t x = 0; x < b; x++) { const float old = q[x]; v[x] = old, q[x] = f[x] ? old : u[x]; }
            }
        }
        for (int64_t i = 0; i < A; i++) P[i] = P[A + i], P[(n + 1) * A + i] = P[n * A + i];
        for (int64_t z = 0; z < n + 2; z++) {
            float *q = P + z * A;
            for (int64_t x = 0; x < W; x++) q[x] = q[W + x], q[(a + 1) * W + x] = q[a * W + x];
            for (int64_t y = 0; y < a + 2; y++) q[y * W] = q[y * W + 1], q[y * W + b + 1] = q[y * W + b];
        }
    }
}
/* a patch's place du, dv off its middle: on its own plane, with its own shape (rl; none: nullptr) along its normal */
typedef struct { const float *x, *e, *nr, *c1, *s1, *c2, *s2; const int8_t *rl; } patches;
static void place(const patches *T, int64_t j, double du, double dv, double *Y)
{
    for (int k = 0; k < 3; k++) Y[k] = ((double)T->x[3 * j + k] + (double)T->e[6 * j + k] * du) + (double)T->e[6 * j + 3 + k] * dv;
    if (!T->rl) return;
    double a = (du * T->c1[j] + dv * T->s1[j] + 6) / 4, b = (du * T->c2[j] + dv * T->s2[j] + 6) / 4;
    a = a < 0 ? 0 : a > 3 ? 3 : a, b = b < 0 ? 0 : b > 3 ? 3 : b;
    const int ia = (int)a < 2 ? (int)a : 2, ib = (int)b < 2 ? (int)b : 2;
    const double f = a - ia, g = b - ib;
    const int8_t *R = T->rl + 16 * j + 4 * ia + ib;
    const double r = ((1 - f) * ((1 - g) * R[0] + g * R[1]) + f * ((1 - g) * R[4] + g * R[5])) / 32.;
    for (int k = 0; k < 3; k++) Y[k] += r * (double)T->nr[3 * j + k];
}
/* n patches at pu, pv (pixels of Q cells, h x w of them), each asked by the pixels up to k from its own. First the weightiest at each pixel (best, all 0 at first; win: which, at: by which step) says where the place is (P); then all within 6
   cells of that are added up: S places, A weights, tr weights of the trusted (mk 1), tw of those over 8 off. In each step the sums of a pixel are made first and added then, as numpy's bincount does. row: n x 7 for them, slot: h x w */
void blend(int64_t n, const double *restrict pu, const double *restrict pv, const float *x, const float *e, const int8_t *rl, const float *nr, const float *c1, const float *s1, const float *c2, const float *s2, const float *restrict mk,
           double Q, int k, double rad2, int64_t h, int64_t w, float *restrict best, int32_t *restrict win, int32_t *restrict at, float *restrict P, double *restrict S, double *restrict A, double *restrict tr, double *restrict tw, double *restrict row, int32_t *restrict slot)
{
    const patches T = {x, e, nr, c1, s1, c2, s2, rl};
    const int side = 2 * k + 1;
    for (int pass = 0; pass < 2; pass++) {
        if (pass) for (int64_t p = 0; p < h * w; p++) if (best[p] > 0) {
            const int64_t v = win[p], iu = (int64_t)__builtin_floor(pu[v]) + at[p] / side - k, iv = (int64_t)__builtin_floor(pv[v]) + at[p] % side - k;
            double Y[3];
            place(&T, v, ((double)iu + .5 - pu[v]) * Q, ((double)iv + .5 - pv[v]) * Q, Y);
            for (int i = 0; i < 3; i++) P[3 * p + i] = (float)Y[i];
        }
        for (int o = 0; o < side * side; o++) {
            int64_t rows = 0;
            for (int64_t j = 0; j < n; j++) {
                const int64_t qu = (int64_t)__builtin_floor(pu[j]) + o / side - k, qv = (int64_t)__builtin_floor(pv[j]) + o % side - k;
                if (qu < 0 || qu >= w || qv < 0 || qv >= h) continue;
                const double du = ((double)qu + .5 - pu[j]) * Q, dv = ((double)qv + .5 - pv[j]) * Q, u = 1 - (du * du + dv * dv) / rad2;
                const float t = u > 0 ? (float)(u * u) : 0;
                const int64_t p = qv * w + qu;
                if (!(t > 0)) continue;
                if (!pass) { if (t > best[p] || (t == best[p] && at[p] == o)) best[p] = t, win[p] = (int32_t)j, at[p] = o; continue; }
                double Y[3], d = 0;
                place(&T, j, du, dv, Y);
                for (int i = 0; i < 3; i++) { const double q = Y[i] - (double)P[3 * p + i]; d += q * q; }
                d = __builtin_sqrt(d);
                if (d >= 6 && d <= 8) continue;
                int64_t r = slot[p];   /* the pixel's own row in this step */
                if (r >= rows || row[7 * r] != (double)p) { r = slot[p] = (int32_t)rows++, row[7 * r] = (double)p; for (int i = 1; i < 7; i++) row[7 * r + i] = 0; }
                double *R = row + 7 * r;
                if (d < 6) { for (int i = 0; i < 3; i++) R[1 + i] += (double)t * Y[i]; R[4] += t, R[5] += t * mk[j]; } else R[6] += t;
            }
            for (int64_t r = 0; r < rows; r++) { const double *R = row + 7 * r; const int64_t p = (int64_t)R[0]; for (int i = 0; i < 3; i++) S[3 * p + i] += R[1 + i]; A[p] += R[4], tr[p] += R[5], tw[p] += R[6]; }
        }
    }
}
