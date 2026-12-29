/* splat: one canvas' label points into voxels, for tools/labels3d.py.   splat Z Y X ZMAX IN OUT MAXIN MAXOUT [tiles [STEP]] < points > chunks
   A point is ten floats: the face's place z y x, the outward normal z y x, the back face and the measured gap as outward distances from the face, ink (0 to 1; between: a net's soft value), 0.
   A point whose first number is not one (nan) says that no later point reaches under the z of its second: the blocks wholly below go out and their memory is free (a large sheet's are 15 GB else).
   Along the normal in half voxels: the shell [-IN, OUT] takes ink or blank; [-MAXIN, -IN - 2] above the back face and [OUT + 2, MAXOUT] under the gap's end are blank by their place.
   Out: for each block of 32^3 three int32 z y x and its bytes: 0 unknown, 1 blank, 2 blank by its place, 1 + 254 of ink's share of the shell's samples (never 2); the shell wins.
   tiles: the sheet's own grid in place of points (tools/soft3d.py), a tile at a time: int32 h w H W di dj n 0 and a double (the z no later point reaches under); h x w x 3 doubles, places z y x at every fourth pixel; as many, outward normals;
   h x w floats, 1 where a place is good; H x W doubles each: the face's, the back's and the gap's distance; 4H x 4W floats, ink; 4H x 4W bytes, 1 where a pixel counts. Every such pixel gives n x n points, bilinear between the places. H x W lies at di dj in h x w.
   Blocks then come as whole chunks of 128^3: three int32 z y x and their bytes. */
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <io.h>
#endif
enum { B = 32, N = B * B * B };
typedef struct { float k; uint16_t n; uint8_t off; } vox;
static vox **T;
static int64_t C[3], done;   // (the blocks below done, in T's order, are out)
static void fin(const vox *t, uint8_t *o, int64_t dy, int64_t dz)   // (one block's bytes; its rows lie dy, its layers dz apart)
{
    for (int z = 0; z < B; z++)
        for (int y = 0; y < B; y++)
            for (int x = 0; x < B; x++, t++) {
                const int p = t->n ? (int)(1.5f + 254.f * t->k / (float)t->n) : t->off ? 2 : 0;
                o[z * dz + y * dy + x] = (uint8_t)(t->n && p == 2 ? 3 : p);
            }
}
static bool put4(int64_t z4)   // (whole chunks of 4^3 blocks, all below chunk row z4)
{
    static uint8_t o[64 * N];
    static int64_t d4;
    for (; d4 < z4; d4++) {
        for (int64_t y = 0; y < C[1]; y += 4)
            for (int64_t x = 0; x < C[2]; x += 4) {
                bool any = false;
                for (int64_t i = d4 * 4; i < d4 * 4 + 4 && i < C[0]; i++)
                    for (int64_t j = y; j < y + 4 && j < C[1]; j++)
                        for (int64_t k = x; k < x + 4 && k < C[2]; k++) {
                            vox **b = &T[(i * C[1] + j) * C[2] + k];
                            if (!*b) continue;
                            if (!any) memset(o, 0, sizeof o), any = true;
                            fin(*b, o + (((i & 3) * 128 + (j & 3)) * 128 + (k & 3)) * 32, 128, 128 * 128), free(*b), *b = nullptr;
                        }
                const int32_t h[3] = { (int32_t)d4, (int32_t)(y / 4), (int32_t)(x / 4) };
                if (any && (fwrite(h, 4, 3, stdout) != 3 || fwrite(o, 1, sizeof o, stdout) != sizeof o)) return false;
            }
        done = (d4 + 1) * 4 < C[0] ? (d4 + 1) * 4 * C[1] * C[2] : C[0] * C[1] * C[2];
    }
    return true;
}
static bool put(int64_t to)
{
    static uint8_t o[N];
    for (; done < to; done++) {
        const int64_t k = done;
        if (!T[k]) continue;
        const int32_t h[3] = { (int32_t)(k / C[2] / C[1]), (int32_t)(k / C[2] % C[1]), (int32_t)(k % C[2]) };
        fin(T[k], o, B, B * B);
        if (fwrite(h, 4, 3, stdout) != 3 || fwrite(o, 1, N, stdout) != N) return false;
        free(T[k]), T[k] = nullptr;
    }
    return true;
}
static int64_t S[3], zm;
static float in, out, mi, mo, st = .5f;   /* st: the step along the normal, voxels */
static int dep(const float *P)   // (one point; 0: well)
{
    for (float t = -mi; t <= mo + .01f; t += st) {
        const bool sh = t > -in && t < out;
        if (!sh && !(t <= -in - 2 && t >= P[6]) && !(t >= out + 2 && t <= P[7] - 1)) continue;
        int64_t q[3];
        bool ok = true;
        for (int j = 0; j < 3; j++) q[j] = (int64_t)floorf(P[j] + P[3 + j] * t + .5f), ok &= q[j] >= 0 && q[j] < S[j];
        if (!ok || q[0] >= zm) continue;
        vox **b = &T[(q[0] / B * C[1] + q[1] / B) * C[2] + q[2] / B];
        if (b < T + done) return fprintf(stderr, "splat: a point under what was finished\n"), 1;
        if (!*b && !(*b = calloc(N, sizeof(vox)))) return fprintf(stderr, "splat: no memory\n"), 1;
        vox *w = &(*b)[(q[0] % B * B + q[1] % B) * B + q[2] % B];
        if (!sh) w->off = 1;
        else if (w->n < 65535) w->n++, w->k += P[8];
    }
    return 0;
}
static bool rd(void *p, size_t n) { return fread(p, 1, n, stdin) == n; }
static int tiles(void)
{
    int32_t g[8];
    for (double lo; fread(g, sizeof g, 1, stdin) == 1;) {
        if (!rd(&lo, 8) || g[0] < 1 || g[1] < 1 || g[2] < 1 || g[3] < 1) return 1;
        const int64_t h = g[0], w = g[1], H = g[2], W = g[3], n = g[6];
        if (!put4(lo <= 0 ? 0 : lo >= (double)S[0] ? (C[0] + 3) / 4 : (int64_t)lo / 128)) return 1;
        double *c = malloc((size_t)(h * w) * 6 * 8), *e = malloc((size_t)(H * W) * 3 * 8);
        float *wt = malloc((size_t)(h * w) * 4), *ink = malloc((size_t)(H * W) * 16 * 4);
        uint8_t *m = malloc((size_t)(H * W) * 16);
        if (!c || !e || !wt || !ink || !m) return fprintf(stderr, "splat: no memory\n"), 1;
        if (!rd(c, (size_t)(h * w) * 48) || !rd(wt, (size_t)(h * w) * 4) || !rd(e, (size_t)(H * W) * 24) || !rd(ink, (size_t)(H * W) * 64) || !rd(m, (size_t)(H * W) * 16)) return 1;
        const double *nr = c + h * w * 3, *f = e, *back = e + H * W, *gap = back + H * W;
        for (int u = 0; u < n; u++)
            for (int v = 0; v < n; v++)
                for (int64_t i = 0; i < H * 4; i++)
                    for (int64_t j = 0; j < W * 4; j++) {
                        if (!m[i * W * 4 + j]) continue;
                        const double yy = ((double)(i + g[4] * 4) + (u + .5) / n - .5 - 1.5) / 4, xx = ((double)(j + g[5] * 4) + (v + .5) / n - .5 - 1.5) / 4;
                        const double y = fmin(fmax(yy, 0), (double)(h - 1)), x = fmin(fmax(xx, 0), (double)(w - 1));
                        const int64_t a = (int64_t)y, b = (int64_t)x, a1 = a + 1 < h ? a + 1 : a, b1 = b + 1 < w ? b + 1 : b, k[4] = { a * w + b, a * w + b1, a1 * w + b, a1 * w + b1 };
                        const double t = y - (double)a, r = x - (double)b, q[4] = { (1 - t) * (1 - r), (1 - t) * r, t * (1 - r), t * r };
                        double s = 0, pos[3] = {}, nn[3] = {}, l = 0;
                        for (int d = 0; d < 4; d++) s += q[d] * wt[k[d]];
                        if (!((float)s > .999f)) continue;
                        for (int d = 0; d < 4; d++)
                            for (int o = 0; o < 3; o++) pos[o] += q[d] * c[k[d] * 3 + o], nn[o] += q[d] * nr[k[d] * 3 + o];
                        for (int o = 0; o < 3; o++) l += nn[o] * nn[o];
                        l = fmax(sqrt(l), 1e-9);
                        const int64_t z = i / 4 * W + j / 4;
                        float P[10];
                        for (int o = 0; o < 3; o++) nn[o] /= l, P[o] = (float)(pos[o] + nn[o] * f[z]), P[3 + o] = (float)nn[o];
                        P[6] = (float)(back[z] - f[z]), P[7] = (float)gap[z], P[8] = ink[i * W * 4 + j];
                        if (dep(P)) return 1;
                    }
        free(c), free(e), free(wt), free(ink), free(m);
    }
    return !put4((C[0] + 3) / 4) || fflush(stdout);
}
int main(int c, char **v)
{
    if (c < 9 || c > 11) return fprintf(stderr, "usage: splat Z Y X ZMAX IN OUT MAXIN MAXOUT [tiles [STEP]] < points > chunks\n"), 2;
#ifdef _WIN32
    _setmode(0, _O_BINARY), _setmode(1, _O_BINARY);
#endif
    zm = atoll(v[4]);
    for (int i = 0; i < 3; i++) S[i] = atoll(v[1 + i]), C[i] = (S[i] + B - 1) / B;
    in = strtof(v[5], nullptr), out = strtof(v[6], nullptr), mi = strtof(v[7], nullptr), mo = strtof(v[8], nullptr);
    T = calloc((size_t)(C[0] * C[1] * C[2]), sizeof *T);
    static float P[4096][10];
    if (!T) return 1;
    if (c == 11) st = strtof(v[10], nullptr);
    if (c >= 10) return tiles();
    for (size_t n; (n = fread(P, sizeof P[0], 4096, stdin)) > 0;)
        for (size_t i = 0; i < n; i++) {
            if (P[i][0] != P[i][0]) {
                const int64_t z = P[i][1] <= 0 ? 0 : P[i][1] >= (float)S[0] ? C[0] : (int64_t)P[i][1] / B;
                if (!put(z * C[1] * C[2])) return 1;
                continue;
            }
            if (dep(P[i])) return 1;
        }
    return !put(C[0] * C[1] * C[2]) || fflush(stdout);
}
