/* scan.c: an unwrapped surface against the scan, level 1 (18.7 um), a layer of chunks of 128^3 at a time (geocheck.py scan). At each node: the scan on it, the direction of the sheets round it (structure tensor, sigma 2.4 voxels), how far a step along the strip leaves that direction, and the papyrus' thickness where it lies free */
#define _GNU_SOURCE
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "volcomp.h"
typedef int64_t i64;
typedef int32_t i32;
typedef uint32_t u32;
typedef uint8_t u8;
typedef float f32;
typedef double f64;
enum { C = 128, M = 16, S = C + 2 * M, H = S / 2, HALF = 20 };   /* HALF: voxels of the scan's finest level looked at to either side along the normal */
static i64 h, w, nz, ny, nx, shp[3]; static const i32 *P; static const u8 *G; static u8 *O_ct, *O_coh, *O_tilt, *O_thick, *O_max; static int8_t *O_su, *O_sv; static i64 *first; static u32 *list; static f32 thA, thH; static const f32 *RO; static i64 roz, rot; static const f32 *CORE; static i64 ncore;
int sc_decode(const u8 *b, i64 n, u8 *o) { return volcomp_decode(b, (size_t)n, o, (size_t)C * C * C) != VOLCOMP_OK; }
static inline int kn(i64 i) { return G[i] && (P[3 * i] | P[3 * i + 1] | P[3 * i + 2]); }
static inline f64 lv(i32 p) { return (p / 16. + .5) / 2 - .5; }   /* sixteenths of a voxel to voxels of level 1 */
static inline i64 ck(i64 i) { i64 c[3]; for (int d = 0; d < 3; d++) { c[d] = (i64)floor(lv(P[3 * i + d]) / C); } if (c[0] < 0 || c[1] < 0 || c[2] < 0 || c[0] >= nz || c[1] >= ny || c[2] >= nx) return -1; return (c[0] * ny + c[1]) * nx + c[2]; }
/* the nodes by the chunk they lie in; `out` gets each chunk's count */
void sc_init(i64 h_, i64 w_, const i32 *p, const u8 *g, const i64 *shape, u8 *ct, u8 *coh, u8 *tilt, u8 *thick, u8 *mx, int8_t *su, int8_t *sv, i64 *out)
{
    h = h_, w = w_, P = p, G = g, O_ct = ct, O_coh = coh, O_tilt = tilt, O_thick = thick, O_max = mx, O_su = su, O_sv = sv; for (int d = 0; d < 3; d++) shp[d] = shape[d]; nz = (shp[0] + C - 1) / C, ny = (shp[1] + C - 1) / C, nx = (shp[2] + C - 1) / C;
    first = calloc(nz * ny * nx + 1, 8); for (i64 i = 0; i < h * w; i++) if (kn(i)) { const i64 k = ck(i); if (k >= 0) first[k + 1]++; } for (i64 k = 0; k < nz * ny * nx; k++) out[k] = first[k + 1], first[k + 1] += first[k];
    list = malloc(first[nz * ny * nx] * 4 + 4); i64 *at = malloc((nz * ny * nx + 1) * 8); memcpy(at, first, (nz * ny * nx + 1) * 8); for (i64 i = 0; i < h * w; i++) if (kn(i)) { const i64 k = ck(i); if (k >= 0) list[at[k]++] = (u32)i; } free(at);
}
void sc_grey(f32 air, f32 half, const f32 *ro, i64 rz, i64 rt, const f32 *core, i64 nc) { thA = air, thH = half, RO = ro, roz = rz, rot = rt, CORE = core, ncore = nc; }
static void box3(f32 *restrict a, f32 *restrict t)   /* a running mean of 3 along each axis, H^3 */
{
    for (i64 q = 0; q < H * H; q++) { f32 *l = a + q * H; f32 o[H]; memcpy(o, l, sizeof o); for (int i = 1; i < H - 1; i++) l[i] = (o[i - 1] + o[i] + o[i + 1]) * (1 / 3.f); }
    for (int d = 0; d < 2; d++) { const i64 st = d ? H * H : H, o2 = d ? H : H * H; for (i64 q = 0; q < H; q++) { f32 *l = a + q * o2; for (i64 i = 0; i < H; i++) memcpy(t + i * H, l + i * st, H * 4); for (i64 i = 1; i < H - 1; i++) { f32 *restrict r = l + i * st; const f32 *restrict p = t + (i - 1) * H; for (int x = 0; x < H; x++) r[x] = (p[x] + p[x + H] + p[x + 2 * H]) * (1 / 3.f); } } }
}
/* products of the Sobel gradients, summed over 2 x 2 x 2 voxels: 6 volumes of H^3 */
static void tensor(const f32 *restrict v, f32 *const T[6])
{
    for (int k = 0; k < 6; k++) memset(T[k], 0, (i64)H * H * H * 4);
    enum { a = S * S, b = S };
    for (int z = 1; z < S - 1; z++) for (int y = 1; y < S - 1; y++) {
        f32 g[3][S], q[6][S]; const f32 *restrict p = v + ((i64)z * S + y) * S; for (int d = 0; d < 3; d++) g[d][0] = g[d][S - 1] = 0;
        for (int x = 1; x < S - 1; x++) g[0][x] = 4 * (p[x + a] - p[x - a]) + 2 * (p[x + a + b] - p[x - a + b] + p[x + a - b] - p[x - a - b] + p[x + a + 1] - p[x - a + 1] + p[x + a - 1] - p[x - a - 1]);
        for (int x = 1; x < S - 1; x++) g[1][x] = 4 * (p[x + b] - p[x - b]) + 2 * (p[x + b + a] - p[x - b + a] + p[x + b - a] - p[x - b - a] + p[x + b + 1] - p[x - b + 1] + p[x + b - 1] - p[x - b - 1]);
        for (int x = 1; x < S - 1; x++) g[2][x] = 4 * (p[x + 1] - p[x - 1]) + 2 * (p[x + 1 + a] - p[x - 1 + a] + p[x + 1 - a] - p[x - 1 - a] + p[x + 1 + b] - p[x - 1 + b] + p[x + 1 - b] - p[x - 1 - b]);
        for (int x = 0; x < S; x++) q[0][x] = g[0][x] * g[0][x], q[1][x] = g[1][x] * g[1][x], q[2][x] = g[2][x] * g[2][x], q[3][x] = g[0][x] * g[1][x], q[4][x] = g[0][x] * g[2][x], q[5][x] = g[1][x] * g[2][x];
        for (int k = 0; k < 6; k++) { f32 *restrict r = T[k] + ((i64)(z / 2) * H + y / 2) * H; for (int x = 0; x < H; x++) r[x] += q[k][2 * x] + q[k][2 * x + 1]; }
    }
}
static f64 eig(const f64 a[6], f64 v[3], f64 *second)   /* zz yy xx zy zx yx: the greatest eigenvalue, its direction, the next one */
{
    f64 A[3][3] = {{a[0], a[3], a[4]}, {a[3], a[1], a[5]}, {a[4], a[5], a[2]}}, V[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    for (int s = 0; s < 6; s++) for (int p = 0; p < 2; p++) for (int q = p + 1; q < 3; q++) { if (fabs(A[p][q]) < 1e-12) continue; const f64 th = (A[q][q] - A[p][p]) / (2 * A[p][q]), t = (th >= 0 ? 1 : -1) / (fabs(th) + sqrt(th * th + 1)), c = 1 / sqrt(t * t + 1), n = t * c; for (int k = 0; k < 3; k++) { const f64 x = A[k][p], y = A[k][q]; A[k][p] = c * x - n * y, A[k][q] = n * x + c * y; } for (int k = 0; k < 3; k++) { const f64 x = A[p][k], y = A[q][k]; A[p][k] = c * x - n * y, A[q][k] = n * x + c * y; } for (int k = 0; k < 3; k++) { const f64 x = V[k][p], y = V[k][q]; V[k][p] = c * x - n * y, V[k][q] = n * x + c * y; } }
    int b = 0; for (int d = 1; d < 3; d++) if (A[d][d] > A[b][b]) b = d; *second = -1; for (int d = 0; d < 3; d++) if (d != b && A[d][d] > *second) *second = A[d][d]; for (int k = 0; k < 3; k++) v[k] = V[k][b]; return A[b][b];
}
static inline f32 tl(const f32 *v, f64 z, f64 y, f64 x)
{
    z = z < 0 ? 0 : z > S - 1.001 ? S - 1.001 : z, y = y < 0 ? 0 : y > S - 1.001 ? S - 1.001 : y, x = x < 0 ? 0 : x > S - 1.001 ? S - 1.001 : x; const int a = (int)z, b = (int)y, c = (int)x; const f32 u = (f32)(z - a), t = (f32)(y - b), s = (f32)(x - c); const f32 *q = v + ((i64)a * S + b) * S + c;
#define L2(p) ((p)[0] * (1 - s) + (p)[1] * s)
    return (L2(q) * (1 - t) + L2(q + S) * t) * (1 - u) + (L2(q + S * S) * (1 - t) + L2(q + S * S + S) * t) * u;
}
typedef struct { u8 **k; i64 z; _Atomic i64 next; _Atomic i64 pap, all, bad; } lay;
static void one(lay *L, i64 yx, f32 *v, f32 *T[6], f32 *t)
{
    const i64 cz = L->z, cy = yx / nx, cx = yx % nx, id = (cz * ny + cy) * nx + cx, n = first[id + 1] - first[id]; if (!n && !L->k[1 * ny * nx + yx]) return;
    memset(v, 0, (i64)S * S * S * 4);
    for (int a = -1; a < 2; a++) for (int b = -1; b < 2; b++) for (int c = -1; c < 2; c++) {
        const i64 y = cy + b, x = cx + c; if (y < 0 || x < 0 || y >= ny || x >= nx) continue; const u8 *q = L->k[(a + 1) * ny * nx + y * nx + x]; if (!q) continue;
        const int z0 = a < 0 ? C - M : 0, z1 = a > 0 ? M : C, y0 = b < 0 ? C - M : 0, y1 = b > 0 ? M : C, x0 = c < 0 ? C - M : 0, x1 = c > 0 ? M : C;
        for (int z = z0; z < z1; z++) for (int yy = y0; yy < y1; yy++) { const u8 *r = q + ((i64)z * C + yy) * C; f32 *o = v + ((i64)(z + M + a * C) * S + yy + M + b * C) * S + M + c * C; for (int xx = x0; xx < x1; xx++) o[xx] = r[xx]; }
    }
    if (RO) { i64 pap = 0, all = 0; for (int z = 0; z < C; z += 2) { const i64 zf = 2 * (cz * C + z), rz = zf / 32; if (rz >= roz) break; const f64 oy = CORE[2 * (zf < ncore ? zf : ncore - 1)], ox = CORE[2 * (zf < ncore ? zf : ncore - 1) + 1]; for (int y = 0; y < C; y += 2) for (int x = 0; x < C; x += 2) { const f64 dy = 2. * (cy * C + y) - oy, dx = 2. * (cx * C + x) - ox, r2 = dy * dy + dx * dx; f64 an = atan2(dy, dx) / 6.283185307179586; an -= floor(an); const f32 ro = RO[rz * rot + (i64)(an * rot) % rot]; if (!(r2 < (f64)ro * ro)) continue; all++; pap += v[((i64)(z + M) * S + y + M) * S + x + M] > thH; } } atomic_fetch_add(&L->pap, pap), atomic_fetch_add(&L->all, all); }
    if (!n) return;
    tensor(v, T); for (int k = 0; k < 6; k++) box3(T[k], t), box3(T[k], t);
    const f64 o[3] = {(f64)(cz * C - M), (f64)(cy * C - M), (f64)(cx * C - M)};
    for (i64 e = first[id]; e < first[id + 1]; e++) {
        const i64 i = list[e], r = i / w, c = i % w; const f64 p[3] = {lv(P[3 * i]) - o[0], lv(P[3 * i + 1]) - o[1], lv(P[3 * i + 2]) - o[2]};
        const i64 l = c && kn(i - 1) ? i - 1 : i, q = c + 1 < w && kn(i + 1) ? i + 1 : i, a = r && kn(i - w) ? i - w : i, b = r + 1 < h && kn(i + w) ? i + w : i; f64 du[3], dv[3], N[3]; for (int d = 0; d < 3; d++) du[d] = (P[3 * q + d] - P[3 * l + d]) / 32., dv[d] = (P[3 * b + d] - P[3 * a + d]) / 32.; if (q == l || a == b) continue; const f64 ku = q - l == 2 ? 1 : 2, kv = b - a == 2 * w ? 1 : 2;
        N[0] = du[1] * dv[2] - du[2] * dv[1], N[1] = du[2] * dv[0] - du[0] * dv[2], N[2] = du[0] * dv[1] - du[1] * dv[0]; const f64 m = sqrt(N[0] * N[0] + N[1] * N[1] + N[2] * N[2]); if (m < 1e-6) continue; for (int d = 0; d < 3; d++) N[d] /= m;
        i64 g[3]; f32 f[3]; for (int d = 0; d < 3; d++) { f64 a_ = (p[d] - .5) / 2; a_ = a_ < 2 ? 2 : a_ > H - 3.001 ? H - 3.001 : a_; g[d] = (i64)a_, f[d] = (f32)(a_ - g[d]); }
        const i64 at = (g[0] * H + g[1]) * H + g[2]; f64 A[6], E[3], e2; for (int k = 0; k < 6; k++) { f32 y_ = 0; for (int e_ = 0; e_ < 8; e_++) y_ += T[k][at + (e_ >> 2) * H * H + (e_ >> 1 & 1) * H + (e_ & 1)] * (e_ >> 2 ? f[0] : 1 - f[0]) * (e_ >> 1 & 1 ? f[1] : 1 - f[1]) * (e_ & 1 ? f[2] : 1 - f[2]); A[k] = y_; }
        const f64 e1 = eig(A, E, &e2); f64 cs = E[0] * N[0] + E[1] * N[1] + E[2] * N[2]; if (cs < 0) cs = -cs, E[0] = -E[0], E[1] = -E[1], E[2] = -E[2];
        O_coh[i] = (u8)lrint(255 * (e1 > 0 ? (e1 - e2) / (e1 + e2 + 1e-9) : 0)); O_tilt[i] = 1 + (u8)lrint(acos(cs > 1 ? 1 : cs) * 57.29577951308232);   /* 0: not read */
        f64 u = 0, x = 0; for (int d = 0; d < 3; d++) u += E[d] * du[d] * ku, x += E[d] * dv[d] * kv; u *= 8, x *= 8; O_su[i] = (int8_t)lrint(u > 127 ? 127 : u < -127 ? -127 : u), O_sv[i] = (int8_t)lrint(x > 127 ? 127 : x < -127 ? -127 : x);
        f32 sm = 0; for (int k = -2; k < 3; k++) sm += tl(v, p[0] + .7 * k * N[0], p[1] + .7 * k * N[1], p[2] + .7 * k * N[2]); O_ct[i] = (u8)lrintf(sm / 5);
        f32 pr[2 * HALF + 1]; int top = HALF; for (int k = -HALF; k <= HALF; k++) pr[k + HALF] = tl(v, p[0] + .5 * k * N[0], p[1] + .5 * k * N[1], p[2] + .5 * k * N[2]); for (int k = HALF - 4; k <= HALF + 4; k++) if (pr[k] > pr[top]) top = k; O_max[i] = (u8)lrintf(pr[top] < 1 ? 1 : pr[top]);
        if (pr[top] > thH) { int k0 = top, k1 = top; while (k0 > 0 && pr[k0] > thH) k0--; while (k1 < 2 * HALF && pr[k1] > thH) k1++; if (pr[k0] <= thH && pr[k1] <= thH) { f32 lo0 = 255, lo1 = 255; for (int k = k0; k >= 0 && k > k0 - 6; k--) lo0 = fminf(lo0, pr[k]); for (int k = k1; k <= 2 * HALF && k < k1 + 6; k++) lo1 = fminf(lo1, pr[k]); if (lo0 <= thA && lo1 <= thA) { const f64 t0 = k0 + (thH - pr[k0]) / (pr[k0 + 1] - pr[k0]), t1 = k1 - (thH - pr[k1]) / (pr[k1 - 1] - pr[k1]); O_thick[i] = (u8)lrint(fmin(255, 4 * (t1 - t0))); } } }   /* quarter voxels; clear air on both sides */
    }
}
static void *go(void *p) { lay *L = p; f32 *v = malloc((i64)S * S * S * 4), *t = malloc((i64)H * H * 4), *T[6]; for (int k = 0; k < 6; k++) T[k] = malloc((i64)H * H * H * 4); for (i64 i; (i = atomic_fetch_add(&L->next, 1)) < ny * nx;) one(L, i, v, T, t); free(v), free(t); for (int k = 0; k < 6; k++) free(T[k]); return nullptr; }
/* one layer of chunks: k holds the pointers of the layers below, here and above (0: no chunk); out: papyrus and all voxels inside the strip's outermost turn, every other voxel an axis */
void sc_layer(u8 **k, i64 z, int nt, i64 *out) { lay L = {k, z, 0, 0, 0, 0}; pthread_t th[64]; for (int t = 0; t < nt; t++) pthread_create(&th[t], nullptr, go, &L); for (int t = 0; t < nt; t++) pthread_join(th[t], nullptr); out[0] = L.pap, out[1] = L.all; }
