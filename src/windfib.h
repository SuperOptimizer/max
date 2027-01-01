/* windfib: which way the fibres run in a cell of a training crop, read from the scan itself. A sheet of papyrus is two layers: level fibres on the written side, upright ones behind them. Along a level fibre the grey hardly changes, across
   it (upwards) it does, and the other way round; so the grey's slopes inside the sheet tell the layer. No net and nobody's labels are in it: the turn's own slope says where the sheet lies, the scan does the rest.
   Three steps: the slopes' products summed over each cell of 4 voxels; turned into the cell's own frame (along the winding, up the sheet); summed over the cells beside it that lie equally deep in the same sheet (up to R cells off). */
#pragma once
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct { float *c, *j, *n, *e; int64_t P; } wf_room;
static void *wf_m(size_t n) { void *p = aligned_alloc(64, (n + 127) / 64 * 64); if (!p) abort(); return p; }

/* a: 0 where nothing is said, else 1 .. 255: the share of level fibres (128: as much of one as of the other). f, w as in wind96 (w 100: asked; anything else above 0: the turn is known there) */
static void wf_layers(uint8_t *a, const uint8_t *ct, const float *f, const uint8_t *w, int64_t P, int R, wf_room *m)
{
    const int64_t Q = P / 4, N = Q * Q * Q, W = P * P;
    if (m->P != P) m->c = wf_m(4 * (size_t)(4 * W)), m->j = wf_m(24 * (size_t)N), m->n = wf_m(16 * (size_t)N), m->e = wf_m(8 * (size_t)N), m->P = P;
    memset(a, 0, (size_t)N), memset(m->j, 0, 24 * (size_t)N);
    /* the grey, smoothed by 1 2 1 each way, in a ring of four planes */
    float *row = wf_m(4 * (size_t)W), *col = wf_m(4 * (size_t)W);
    for (int64_t z = 1; z < P; z++) {
        float *o = m->c + (z & 3) * W; if (z == P - 1) break;
        const uint8_t *p = ct + z * W;
        for (int64_t i = 0; i < W; i++) col[i] = (float)p[i - W] + 2 * (float)p[i] + (float)p[i + W];
        memcpy(row, col, 4 * (size_t)P), memcpy(row + W - P, col + W - P, 4 * (size_t)P);
        for (int64_t i = P; i < W - P; i++) row[i] = .25f * (col[i - P] + 2 * col[i] + col[i + P]);
        o[0] = row[0], o[W - 1] = row[W - 1]; for (int64_t i = 1; i < W - 1; i++) o[i] = row[i - 1] + 2 * row[i] + row[i + 1];
        if (z < 3) continue;
        const int64_t y0 = z - 1, qz = y0 / 4; const float *u = m->c + ((z - 2) & 3) * W, *c = m->c + ((z - 1) & 3) * W;   /* plane z - 1 between its neighbours */
        for (int64_t y = 1; y < P - 1; y++) {
            float *q = m->j + (qz * Q + y / 4) * Q * 6; const float *cc = c + y * P, *uu = u + y * P, *oo = o + y * P;
            for (int64_t h = 0; h < Q; h++) {
                float s[6] = {};
                for (int64_t x = h * 4 + !h; x < h * 4 + 4 - (h == Q - 1); x++) { const float gz = oo[x] - uu[x], gy = cc[x + P] - cc[x - P], gx = cc[x + 1] - cc[x - 1]; s[0] += gz * gz, s[1] += gy * gy, s[2] += gx * gx, s[3] += gz * gy, s[4] += gz * gx, s[5] += gy * gx; }
                for (int k = 0; k < 6; k++) q[h * 6 + k] += s[k];
            }
        }
    }
    free(row), free(col);
    /* the sheet's frame: n: the turn's slope, smoothed over the cells around; v: up, inside the sheet; h: along the winding */
    const int64_t st[3] = {Q * Q, Q, 1}; float *n = m->n, *e = m->e; memset(n, 0, 16 * (size_t)N);
    for (int64_t z = 1; z < Q - 1; z++) for (int64_t y = 1; y < Q - 1; y++) for (int64_t x = 1; x < Q - 1; x++) {
        const int64_t i = (z * Q + y) * Q + x; if (w[i] != 100) continue;
        float g[3]; int ok = 1;
        for (int k = 0; k < 3; k++) { const int l = w[i - st[k]] > 0, r = w[i + st[k]] > 0; if (!l && !r) ok = 0; g[k] = l && r ? .5f * (f[i + st[k]] - f[i - st[k]]) : r ? f[i + st[k]] - f[i] : f[i] - f[i - st[k]]; }
        if (ok) for (int k = 0; k < 3; k++) n[4 * i + k] = g[k];
        n[4 * i + 3] = (float)ok;
    }
    memset(e, 0, 8 * (size_t)N);
    for (int64_t z = 1; z < Q - 1; z++) for (int64_t y = 1; y < Q - 1; y++) for (int64_t x = 1; x < Q - 1; x++) {
        const int64_t i = (z * Q + y) * Q + x; if (n[4 * i + 3] == 0) continue;
        float s[4] = {}; for (int64_t A = -1; A < 2; A++) for (int64_t B = -1; B < 2; B++) for (int64_t C = -1; C < 2; C++) for (int k = 0; k < 4; k++) s[k] += n[4 * (i + A * st[0] + B * Q + C) + k];
        const float l = sqrtf(s[0] * s[0] + s[1] * s[1] + s[2] * s[2]); if (l < .02f * s[3] || l > .9f * s[3]) continue;   /* (.02 to .9 turns a cell) */
        const float d[3] = {s[0] / l, s[1] / l, s[2] / l}, r = 1 - d[0] * d[0]; if (r < .25f) continue;   /* (a sheet that lies flatter than 30 degrees has no up) */
        const float c = 1 / sqrtf(r), v[3] = {r * c, -d[0] * d[1] * c, -d[0] * d[2] * c}, h[3] = {0, d[2] * c, -d[1] * c}, *j = m->j + 6 * i;
        e[2 * i] = j[0] * v[0] * v[0] + j[1] * v[1] * v[1] + j[2] * v[2] * v[2] + 2 * (j[3] * v[0] * v[1] + j[4] * v[0] * v[2] + j[5] * v[1] * v[2]), e[2 * i + 1] = j[1] * h[1] * h[1] + j[2] * h[2] * h[2] + 2 * j[5] * h[1] * h[2];
    }
    /* the cells beside it, equally deep: weight by how far the turn there is off, in cells across the sheet */
    for (int64_t z = R; z < Q - R; z++) for (int64_t y = R; y < Q - R; y++) for (int64_t x = R; x < Q - R; x++) {
        const int64_t i = (z * Q + y) * Q + x; if (w[i] != 100 || e[2 * i] + e[2 * i + 1] <= 0) continue;
        const float l2 = n[4 * i] * n[4 * i] + n[4 * i + 1] * n[4 * i + 1] + n[4 * i + 2] * n[4 * i + 2], s = 1 / (.3f * l2 + 1e-9f); float p = 0, q = 0;   /* (weight a half at .46 cells) */
        for (int64_t A = -R; A <= R; A++) for (int64_t B = -R; B <= R; B++) {
            const int64_t k0 = i + A * st[0] + B * Q; const int64_t rr = (int64_t)R * R + R - A * A - B * B;
            for (int64_t C = -R; C <= R; C++) { const float df = f[k0 + C] - f[i], t = 1 - df * df * s * .5f, g = t > 0 && C * C <= rr && w[k0 + C] == 100 ? t * t : 0; p += g * e[2 * (k0 + C)], q += g * e[2 * (k0 + C) + 1]; }
        }
        if (p + q > 0) a[i] = (uint8_t)(1.5f + 254 * p / (p + q));
    }
}
