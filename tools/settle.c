/* settle.c: the last step of tools/face.py lay in C (settle.so beside it; without it face.py does the same itself, many times slower): where a move tore, kinked or folded a strip that was whole there before,
   the move, not the strip, is laid smoother round by round until it does not. The same sums and rounds as face.py's faults(), worse(), even().
   cc -std=c2x -O3 -mavx2 -mfma -shared -fPIC -o settle.so settle.c -lm */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
typedef int64_t i64;
typedef struct { double x, y, z; } v3;
static inline v3 sub(v3 a, v3 b) { return (v3){a.x - b.x, a.y - b.y, a.z - b.z}; }
static inline double dot(v3 a, v3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static inline double big(double a, double b) { return b > a ? b : a; }   /* (a not-a-number in b leaves a) */
static inline v3 bend(const v3 *p, i64 s) { v3 v = {p[s].x - 2 * p[0].x + p[-s].x, p[s].y - 2 * p[0].y + p[-s].y, p[s].z - 2 * p[0].z + p[-s].z}; return isnan(v.x) ? (v3){0, 0, 0} : v; }
static inline v3 square(const v3 *p, i64 w)   /* the normal of the square whose first corner is p */
{
    const v3 a = sub(p[1], p[0]), b = sub(p[w], p[0]);
    const v3 m = {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
    const double q = sqrt(dot(m, m)), n = q < 1e-9 ? 1e-9 : q;
    return (v3){m.x / n, m.y / n, m.z / n};
}
/* what no papyrus does, at one node: stretch, kink, fold, zigzag */
static void fault(const v3 *x, i64 h, i64 w, i64 r, i64 c, double f[4])
{
    const v3 *p = x + r * w + c;
    f[0] = f[1] = f[2] = f[3] = 0;
    for (int ax = 0; ax < 2; ax++) {
        const i64 s = ax ? 1 : w, i = ax ? c : r, n = ax ? w : h;
        if (i) { const v3 d = sub(p[0], p[-s]); f[0] = big(f[0], fabs(sqrt(4 * dot(d, d)) / 8 - 1)); }
        if (i < n - 1) { const v3 d = sub(p[s], p[0]); f[0] = big(f[0], fabs(sqrt(4 * dot(d, d)) / 8 - 1)); }
        if (!i || i == n - 1) continue;
        const v3 v = bend(p, s);
        const double k = sqrt(dot(v, v));
        f[1] = big(f[1], k);
        if (i < 2 || i > n - 3) continue;
        const v3 a = bend(p - s, s), b = bend(p + s, s);
        if (dot(a, v) < 0 && dot(v, b) < 0) f[3] = big(f[3], fmin(fmin(sqrt(dot(a, a)), sqrt(dot(b, b))), k));
    }
    v3 m[4];   /* the four squares round it: above left, above right, below left, below right */
    int on[4];
    for (int k = 0; k < 4; k++) { const i64 a = r - 1 + (k >> 1), b = c - 1 + (k & 1); on[k] = a >= 0 && b >= 0 && a < h - 1 && b < w - 1; if (on[k]) m[k] = square(x + a * w + b, w); }
    static const int e[4][2] = {{0, 2}, {1, 3}, {0, 1}, {2, 3}};
    for (int k = 0; k < 4; k++) if (on[e[k][0]] && on[e[k][1]]) f[2] = big(f[2], 1 - dot(m[e[k][0]], m[e[k][1]]));
}
void st_faults(i64 h, i64 w, const double *x, double *F) { for (i64 r = 0; r < h; r++) for (i64 c = 0; c < w; c++) fault((const v3 *)x, h, w, r, c, F + 4 * (r * w + c)); }
static i64 fold(i64 i, i64 n) { while (i < 0 || i >= n) i = i < 0 ? -1 - i : 2 * n - 1 - i; return i; }   /* the rim laid back on itself, as scipy does */
/* y and d (y = x + d where has) are changed in place. over, more: from where on a fault counts, and by how much more than before (F0); sg: the rounds' widths. bad: what is still worse at the end, first: at the beginning */
int st_settle(i64 h, i64 w, const double *x, double *y, double *d, const uint8_t *has, const uint8_t *there, const double *F0, const double *over, const double *more, const double *sg, int rounds, uint8_t *bad, uint8_t *first)
{
    const i64 n = h * w;
    uint8_t *m = malloc((size_t)n), *dirty = malloc((size_t)n), *t = malloc((size_t)w);
    double *V = malloc((size_t)(4 * n) * 8), K[1025];
    if (!m || !dirty || !t || !V) return 1;
    memset(dirty, 1, (size_t)n);
    for (int q = 0;; q++) {
        i64 left = 0;
        for (i64 i = 0; i < n; i++) {
            if (dirty[i]) {
                bad[i] = 0;
                if (there[i]) { double f[4]; fault((const v3 *)y, h, w, i / w, i % w, f); for (int k = 0; k < 4; k++) if (f[k] > over[k] && f[k] > F0[4 * i + k] + more[k]) bad[i] = 1; }
            }
            left += bad[i];
        }
        if (!q) memcpy(first, bad, (size_t)n);
        if (!left || q == rounds) break;
        const int R = (int)(4 * sg[q] + .5);
        if (R > 512) return 2;
        double s = 0;
        for (int k = -R; k <= R; k++) s += K[k + R] = exp(-.5 * k * k / (sg[q] * sg[q]));
        for (int k = 0; k <= 2 * R; k++) K[k] /= s;
        for (i64 r = 0; r < h; r++) for (i64 c = 0; c < w; c++) {   /* the nodes to lay anew: those one node round what is worse */
            uint8_t u = 0;
            for (i64 a = r ? r - 1 : 0; a <= r + 1 && a < h; a++) for (i64 b = c ? c - 1 : 0; b <= c + 1 && b < w; b++) u |= bad[a * w + b];
            m[r * w + c] = u && has[r * w + c];
        }
        memset(dirty, 0, (size_t)n);
        for (i64 r = 0; r < h; r++) {   /* down the columns that this row's nodes ask for */
            int any = 0;
            memset(t, 0, (size_t)w);
            for (i64 c = 0; c < w; c++) if (m[r * w + c]) { any = 1; if (c >= R && c < w - R) memset(t + c - R, 1, (size_t)(2 * R + 1)); else for (i64 b = c - R; b <= c + R; b++) t[fold(b, w)] = 1; }
            if (!any) continue;
            double *v = V + 4 * r * w;
            memset(v, 0, (size_t)(4 * w) * 8);
            for (int k = -R; k <= R; k++) {
                const i64 a = fold(r + k, h);
                const double g = K[k + R], *e = d + 3 * a * w;
                const uint8_t *o = has + a * w;
                for (i64 b = 0; b < w; b++) if (t[b] && o[b]) v[4 * b] += g * e[3 * b], v[4 * b + 1] += g * e[3 * b + 1], v[4 * b + 2] += g * e[3 * b + 2], v[4 * b + 3] += g;
            }
        }
        for (i64 r = 0; r < h; r++) for (i64 c = 0; c < w; c++) {   /* and along the row */
            const i64 i = r * w + c;
            if (!m[i]) continue;
            const double *v = V + 4 * r * w;
            double a[4] = {0};
            for (int k = -R; k <= R; k++) { const double *e = v + 4 * fold(c + k, w), g = K[k + R]; for (int j = 0; j < 4; j++) a[j] += g * e[j]; }
            const double u = a[3] < 1e-9 ? 1e-9 : a[3];
            for (int j = 0; j < 3; j++) d[3 * i + j] = a[j] / u, y[3 * i + j] = x[3 * i + j] + d[3 * i + j];
            for (i64 e = r > 2 ? r - 2 : 0; e <= r + 2 && e < h; e++) for (i64 f = c > 2 ? c - 2 : 0; f <= c + 2 && f < w; f++) dirty[e * w + f] = 1;
        }
    }
    free(m), free(dirty), free(t), free(V);
    return 0;
}
