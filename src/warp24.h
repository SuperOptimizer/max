/* aug_warp_ct on the card, for the crops at 2.4 um: the loader only reads the box; the same places, the same trilinear greys (to the last step), the same mask. After synth's src/grid24.h, which turns its windows so.
   The box goes up as a cube of E a side (one program for every crop), its rows behind one another; the bend, a cubic B-spline, comes of three small matrix products. The box is best a state set once, the slabs' programs reading it. */
#ifndef MAX_WARP24_H
#define MAX_WARP24_H
#include "nt.h"
#include "aug.h"
enum { W24N = 12 };   /* knots a side, at most */
typedef struct { int64_t F, E; float u[3 * W24N * W24N * W24N], *b, p[16]; } warp24;   /* u [3][N][N][N] the knots; b [F][N] what each of them weighs at each voxel; p: M (9, a voxel's step), the first voxel's place (3), the box's size less 1 (3) */
/* 0: set; 1: a box over E a side, or too many knots */
static inline int warp24_set(warp24 *g, const warp *w, const int64_t lo[3], const int64_t m[3], int64_t F, int64_t E)
{
    const int q = w->u ? w->n : 0;
    const double h = .5 * (double)(F - 1);
    if (m[0] > E || m[1] > E || m[2] > E || q > W24N) return 1;
    if (g->F != F) g->b = realloc(g->b, sizeof(float) * (size_t)(F * W24N));
    g->F = F, g->E = E;
    for (int k = 0; k < 3; k++) {
        double c = w->c[k] - (double)lo[k];
        for (int j = 0; j < 3; j++) g->p[3 * k + j] = (float)w->M[k][j], c -= w->M[k][j] * h;
        g->p[9 + k] = (float)c, g->p[12 + k] = (float)(m[k] - 1);
    }
    memset(g->u, 0, sizeof g->u), memset(g->b, 0, sizeof(float) * (size_t)(F * W24N));
    if (!q) return 0;
    for (int z = 0; z < q; z++) for (int y = 0; y < q; y++) for (int x = 0; x < q; x++) for (int k = 0; k < 3; k++) g->u[((k * W24N + z) * W24N + y) * W24N + x] = w->u[3 * ((z * q + y) * q + x) + k];
    for (int64_t i = 0; i < F; i++) {
        const double t = (double)i / w->g, f = floor(t);
        float B[4];
        aug_bs(t - f, B);
        for (int e = 0; e < 4; e++) if ((int)f + e < q) g->b[i * W24N + (int)f + e] = B[e];
    }
    return 0;
}
static inline nt warp24_ax(int a, int64_t F) { int64_t s[5] = {1, 1, 1, 1, 1}; s[2 + a] = F; return nt_reshape(nt_arange(F), 5, s); }
static inline nt warp24_i(nt x) { return nt_cast(x, NT_I32); }
static inline nt warp24_ki(int64_t v) { return nt_cast(nt_const((double)v), NT_I32); }
/* the crop's D planes from z0 on (which is no part of the program): all at once would hold the places of 1024^3 voxels, some 24 numbers each. box: u8 [E^3], the box's rows m[2] long at a distance of E. f32 [1][1][D][F][F], whole greys, 0: no scan */
static inline nt warp24_run(const warp24 *g, nt box, int64_t D, const float *z0)
{
    const int64_t F = g->F, E = g->E, sh[5] = {1, 1, D, F, F}, N = W24N;
    nt P = nt_input(NT_F32, 1, (int64_t[]){16}, g->p), U = nt_input(NT_F32, 2, (int64_t[]){3 * N * N, N}, g->u), W = nt_input(NT_F32, 2, (int64_t[]){F, N}, g->b), Wz = nt_input(NT_F32, 2, (int64_t[]){D, N}, g->b + (int64_t)*z0 * N), i[3], p[3], in = nt_const(1);
    /* the bend, exact: sum over the knots, an axis at a time. [3 N][N][F], then [3][N][F][F], then [3][D][F F] */
    nt v1 = nt_reshape(nt_matmul_f32(U, nt_transpose(W, 0, 1)), 3, (int64_t[]){3 * N, N, F});
    nt v2 = nt_reshape(nt_matmul_f32(nt_expand(nt_reshape(W, 3, (int64_t[]){1, F, N}), 3, (int64_t[]){3 * N, F, N}), v1), 3, (int64_t[]){3, N, F * F});
    nt v3 = nt_matmul_f32(nt_expand(nt_reshape(Wz, 3, (int64_t[]){1, D, N}), 3, (int64_t[]){3, D, N}), v2);
#define WP(k) nt_reshape(nt_slice(P, (int64_t[]){k}, (int64_t[]){(k) + 1}), 5, (int64_t[]){1, 1, 1, 1, 1})
    for (int a = 0; a < 3; a++) i[a] = a ? nt_cast(warp24_ax(a, F), NT_F32) : nt_add(nt_cast(warp24_ax(a, D), NT_F32), nt_input(NT_F32, 0, nullptr, z0));
    for (int k = 0; k < 3; k++) {
        p[k] = nt_add(nt_reshape(nt_slice(v3, (int64_t[]){k, 0, 0}, (int64_t[]){k + 1, D, F * F}), 5, sh), WP(9 + k));
        for (int a = 0; a < 3; a++) p[k] = nt_add(p[k], nt_mul(i[a], WP(3 * k + a)));
        in = nt_mul(in, nt_mul(nt_cast(nt_ge(p[k], nt_const(0)), NT_F32), nt_cast(nt_lt(p[k], WP(12 + k)), NT_F32)));
    }
#undef WP
    nt j[3], t[3], v = nt_const(0), nb = warp24_ki(0);
    for (int a = 0; a < 3; a++) {
        nt q = nt_min(nt_max(p[a], nt_const(0)), nt_const((double)(E - 2) + .999)), l = nt_floor(q);
        j[a] = warp24_i(l), t[a] = nt_sub(q, l);
        nb = nt_add(nb, nt_mul(nt_add(j[a], warp24_i(nt_cast(nt_ge(t[a], nt_const(.5)), NT_F32))), warp24_ki(a == 0 ? E * E : a == 1 ? E : 1)));
    }
    for (int e = 0; e < 8; e++) {
        nt at = warp24_ki(0), wt = nt_const(1);
        for (int a = 0; a < 3; a++) {
            const int on = e >> (2 - a) & 1;
            at = nt_add(at, nt_mul(on ? nt_add(j[a], warp24_ki(1)) : j[a], warp24_ki(a == 0 ? E * E : a == 1 ? E : 1))), wt = nt_mul(wt, on ? t[a] : nt_sub(nt_const(1), t[a]));
        }
        v = nt_add(v, nt_mul(wt, nt_cast(nt_gather(box, nt_expand(at, 5, sh)), NT_F32)));
    }
    nt here = nt_cast(nt_gt(nt_cast(nt_gather(box, nt_expand(nb, 5, sh)), NT_F32), nt_const(0)), NT_F32);   /* (the nearest voxel says whether there is scan) */
    return nt_mul(nt_floor(nt_max(nt_adds(v, .5), nt_const(1))), nt_mul(in, here));
}
/* the box as it was read ([m0][m1][m2]) laid out in a cube of E */
static inline void warp24_lay(uint8_t *cube, int64_t E, const uint8_t *b, const int64_t m[3])
{
    for (int64_t z = 0; z < m[0]; z++) for (int64_t y = 0; y < m[1]; y++) memcpy(cube + (z * E + y) * E, b + (z * m[1] + y) * m[2], (size_t)m[2]);
}
#endif
