/* cut: a piece of a sheet as layers along its normal, for tools/atlas/patch.py.   cut RAW < piece > layers
   RAW: a folder with a scan's plain chunks (tools/atlas/ct.py plain(): c/Z/Y/X, u8, sides of 64 or 128; a file that is not there reads as 0).
   In: int32 chunk Z Y X, h w (nodes of the fit), rh rw (nodes of what the fit leaves), H W (pixels), y0 x0 (the first pixel), layers to each side L, m (places for the profile), R (its reach);
   doubles px, m0 (the fit's node 0 lies m0 vertices before vertex 0), step (vertices a node), pad (the rest's node 0), dl (voxels a layer);
   h x w x 3 doubles, places z y x; as many, normals; rh x rw x 3 floats, the rest; m x 2 int32, the profile's pixels.
   Out: 2L + 1 layers of H x W bytes, then 2R + 1 rows of m floats, the CT at -R .. R voxels along the normal.
   The arithmetic is scipy.ndimage.map_coordinates' of order 1, step by step (its order of the sums too), so the layers are the ones patch.py made with it. */
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <io.h>
#endif
static const char *raw;
static int64_t C, S[3], N[3];   // (a chunk's side, the scan's shape, its chunks)
static uint8_t **T, *zero;
static const uint8_t *chunk(int64_t z, int64_t y, int64_t x)
{
    uint8_t **t = &T[(z * N[1] + y) * N[2] + x];
    if (*t) return *t;
    char p[1200];
    snprintf(p, sizeof p, "%s/c/%lld/%lld/%lld", raw, (long long)z, (long long)y, (long long)x);
    FILE *f = fopen(p, "rb");
    if (!f) return *t = zero;
    uint8_t *b = malloc((size_t)(C * C * C));
    if (!b || fread(b, 1, (size_t)(C * C * C), f) != (size_t)(C * C * C)) fprintf(stderr, "cut: %s is not whole\n", p), exit(1);
    fclose(f);
    return *t = b;
}
static double voxel(int64_t z, int64_t y, int64_t x)
{
    if (z < 0 || y < 0 || x < 0 || z >= S[0] || y >= S[1] || x >= S[2]) return 0;
    return chunk(z / C, y / C, x / C)[((z % C) * C + y % C) * C + x % C];
}
static float ct(const double *q)
{
    int64_t z = (int64_t)q[0], y = (int64_t)q[1], x = (int64_t)q[2];
    z -= (double)z > q[0], y -= (double)y > q[1], x -= (double)x > q[2];   // (floor)
    const double t[3] = { q[0] - (double)z, q[1] - (double)y, q[2] - (double)x }, w[3][2] = { { 1.0 - t[0], t[0] }, { 1.0 - t[1], t[1] }, { 1.0 - t[2], t[2] } };
    double v[8], s = 0;
    if (z >= 0 && y >= 0 && x >= 0 && z + 1 < S[0] && y + 1 < S[1] && x + 1 < S[2] && z % C + 1 < C && y % C + 1 < C && x % C + 1 < C) {
        const uint8_t *b = chunk(z / C, y / C, x / C) + ((z % C) * C + y % C) * C + x % C;
        v[0] = b[0], v[1] = b[1], v[2] = b[C], v[3] = b[C + 1], b += C * C, v[4] = b[0], v[5] = b[1], v[6] = b[C], v[7] = b[C + 1];
    } else
        for (int i = 0; i < 8; i++) v[i] = voxel(z + (i >> 2), y + (i >> 1 & 1), x + (i & 1));
    for (int i = 0; i < 4; i++) s += v[i] * w[0][0] * w[1][i >> 1] * w[2][i & 1];
    for (int i = 0; i < 4; i++) s += v[4 + i] * w[0][1] * w[1][i >> 1] * w[2][i & 1];
    return (float)s;
}
/* where a coordinate falls on a line of n nodes: the node before it and its share of the next one's */
static int64_t node(double c, int64_t n, double *t)
{
    if (c < 0) c = 0;
    if (c > (double)(n - 1)) c = (double)(n - 1);
    const double f = floor(c);
    return *t = c - f, (int64_t)f;
}
typedef struct { int64_t h, w; const double *s, *n; int64_t rh, rw; const float *r; double px, m0, step, pad; } sheet;
static void at(const sheet *q, double y, double x, double *p, double *n)   // (patch.py's at())
{
    double ty, tx, l = 0;
    const int64_t i = node((y / q->px + q->m0) / q->step, q->h, &ty), j = node((x / q->px + q->m0) / q->step, q->w, &tx);
    const double w[4] = { 1.0 - ty, ty, 1.0 - tx, tx }, ey = y / q->px + q->pad, ex = x / q->px + q->pad;
    const int64_t i1 = i + 1 < q->h ? 1 : 0, j1 = j + 1 < q->w ? 1 : 0, o[4] = { i * q->w + j, i * q->w + j + j1, (i + i1) * q->w + j, (i + i1) * q->w + j + j1 };
    for (int a = 0; a < 3; a++) {
        double u = 0, v = 0;
        for (int k = 0; k < 4; k++) {
            double c = q->s[o[k] * 3 + a], d = q->n[o[k] * 3 + a];
            c *= w[k >> 1], c *= w[2 + (k & 1)], d *= w[k >> 1], d *= w[2 + (k & 1)], u += c, v += d;
        }
        p[a] = u, n[a] = v;
    }
    if (ey >= 0 && ex >= 0 && ey <= (double)(q->rh - 1) && ex <= (double)(q->rw - 1)) {
        const int64_t b = node(ey, q->rh, &ty), e = node(ex, q->rw, &tx), b1 = b + 1 < q->rh ? 1 : 0, e1 = e + 1 < q->rw ? 1 : 0, g[4] = { b * q->rw + e, b * q->rw + e + e1, (b + b1) * q->rw + e, (b + b1) * q->rw + e + e1 };
        const double z[4] = { 1.0 - ty, ty, 1.0 - tx, tx };
        for (int a = 0; a < 3; a++) {
            double u = 0;
            for (int k = 0; k < 4; k++) {
                double c = q->r[g[k] * 3 + a];
                c *= z[k >> 1], c *= z[2 + (k & 1)], u += c;
            }
            p[a] += (double)(float)u;
        }
    }
    l = sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
    if (l < 1e-9) l = 1e-9;
    for (int a = 0; a < 3; a++) n[a] /= l;
}
static void *get(size_t n)
{
    void *p = malloc(n ? n : 1);
    if (!p || fread(p, 1, n, stdin) != n) fprintf(stderr, "cut: the piece ends too soon\n"), exit(1);
    return p;
}
int main(int c, char **v)
{
    if (c != 2) return fprintf(stderr, "usage: cut RAW < piece > layers\n"), 2;
#ifdef _WIN32
    _setmode(0, _O_BINARY), _setmode(1, _O_BINARY);
#endif
    raw = v[1];
    const int32_t *q = get(16 * sizeof *q);   // side, shape z y x, h w, rh rw, H W, y0 x0, L, m, R, 0
    const double *d = get(5 * sizeof *d);
    const int64_t H = q[8], W = q[9], y0 = q[10], x0 = q[11], L = q[12], m = q[13], R = q[14], P = H * W;
    C = q[0];
    for (int a = 0; a < 3; a++) S[a] = q[1 + a], N[a] = (S[a] + C - 1) / C;
    sheet s = { .h = q[4], .w = q[5], .rh = q[6], .rw = q[7], .px = d[0], .m0 = d[1], .step = d[2], .pad = d[3] };
    s.s = get((size_t)(s.h * s.w) * 24), s.n = get((size_t)(s.h * s.w) * 24), s.r = get((size_t)(s.rh * s.rw) * 12);
    const int32_t *k = get((size_t)m * 8);
    T = calloc((size_t)(N[0] * N[1] * N[2]), sizeof *T), zero = calloc((size_t)(C * C * C), 1);
    uint8_t *o = malloc((size_t)((2 * L + 1) * P));
    float *f = malloc((size_t)((2 * R + 1) * m + 1) * sizeof *f);
    double *p = malloc((size_t)W * 48);   // (a row's places and normals, for its layers one after another: near samples lie near in memory)
    if (!T || !zero || !o || !f || !p) return fprintf(stderr, "cut: no memory\n"), 1;
    for (int64_t y = 0; y < H; y++) {
        for (int64_t x = 0; x < W; x++) at(&s, (double)(y0 + y), (double)(x0 + x), p + x * 6, p + x * 6 + 3);
        for (int64_t l = -L; l <= L; l++) {
            const double r = (double)l * d[4];
            uint8_t *u = o + ((l + L) * H + y) * W;
            for (int64_t x = 0; x < W; x++) {
                const double *e = p + x * 6, z[3] = { e[0] + e[3] * r, e[1] + e[4] * r, e[2] + e[5] * r };
                const float g = nearbyintf(ct(z));
                u[x] = (uint8_t)(g < 0 ? 0 : g > 255 ? 255 : g);
            }
        }
    }
    for (int64_t i = 0; i < m; i++) {
        double e[6];
        at(&s, (double)k[2 * i], (double)k[2 * i + 1], e, e + 3);
        for (int64_t t = -R; t <= R; t++) {
            const double z[3] = { e[0] + e[3] * (double)t, e[1] + e[4] * (double)t, e[2] + e[5] * (double)t };
            f[(t + R) * m + i] = ct(z);
        }
    }
    if (fwrite(o, 1, (size_t)((2 * L + 1) * P), stdout) != (size_t)((2 * L + 1) * P) || fwrite(f, 4, (size_t)((2 * R + 1) * m), stdout) != (size_t)((2 * R + 1) * m) || fflush(stdout)) return fprintf(stderr, "cut: cannot write\n"), 1;
}
