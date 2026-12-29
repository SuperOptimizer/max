/* stk cross FIELD.fld OUT.crs KEPT... [--za A] [--zb B]
   where each line through the stack (every 4 voxels in z and x) crosses each layer. Along the line every tile there says its phase; the solved field gives the whole number, the tiles'
   vote (weighted by the taper) the part of a turn; a crossing is where S passes a whole number upwards.
   OUT.crs: "crs1 z0 nz nx dz\n" (line (i, j) lies at z = z0 + dz i + .5, x = dz j + .5), offsets int64 [nz nx + 1], then for all crossings y float, layer int16, band uint8, vote uint8
   (the length of the mean phasor x 255: 255 when all windows agree on the part of a turn), each array whole. */
#include "stk.h"
static int64_t LO[3], N[3];
static float *X;
static uint8_t *WB;
typedef struct { float y; int16_t k; uint8_t b, r; } cr;
typedef struct { tset *F; int nf; int64_t row0; int64_t nx; cr **out; int *cnt; const int **near; const int *nn; } cjob;
typedef struct { tset *F; tile **L; } ljob;
/* a tile's cell means (as solve's) and its sign against the field: the one that follows the field's own steps */
static void prep(int64_t q, void *v)
{
    ljob *J = v;
    tile *t = J->L[q];
    const tset *F = J->F;
    tile_load(F, t);
    int64_t a[3];
    int n[3];
    cells(t, a, n), t->cm = xa(4 * (size_t)(n[0] * n[1] * n[2]));
    double up = 0;
    for (int z = 0; z < n[0]; z++) for (int y = 0; y < n[1]; y++) for (int x = 0; x < n[2]; x++) {
        const int64_t o[3] = {(a[0] + z) * C - t->o[0] / 2, (a[1] + y) * C - t->o[1] / 2, (a[2] + x) * C - t->o[2] / 2};
        float s = 0;
        for (int64_t j = 0; j < C; j++) for (int64_t k = 0; k < C; k++) for (int64_t l = 0; l < C; l++) s += t->phi[((o[0] + j) * H + o[1] + k) * H + o[2] + l];
        const int i = (z * n[1] + y) * n[2] + x;
        t->cm[i] = s / (C * C * C);
        const int64_t g[3] = {a[0] + z - LO[0], a[1] + y - LO[1], a[2] + x - LO[2]};
        if (y && g[0] >= 0 && g[1] >= 1 && g[2] >= 0 && g[0] < N[0] && g[1] < N[1] && g[2] < N[2]) {
            const int64_t c = (g[0] * N[1] + g[1]) * N[2] + g[2];
            if (WB[c] > 100 && WB[c - N[2]] > 100) up += (t->cm[i] - t->cm[i - n[2]]) * (X[c] - X[c - N[2]]);
        }
    }
    t->s = up < 0 ? -1 : 1;
}
static void row(int64_t q, void *v)
{
    cjob *J = v;
    enum { MY = 8192 };
    const int64_t hz = 2 * (J->row0 + q);   /* the half-resolution plane */
    float *S = xa(4 * MY), *W = xa(4 * MY), *Vc = xa(4 * MY), *Vs = xa(4 * MY), *B = xa(4 * MY);
    int cap = 4096, n = 0;
    cr *o = xa(sizeof *o * (size_t)cap);
    for (int64_t j = 0; j < J->nx; j++) {
        const int64_t hx = 2 * j;
        int64_t y0 = MY, y1 = 0;
        for (int s = 0; s < J->nf; s++) for (int e = 0; e < J->nn[s]; e++) {
            const tile *t = J->F[s].T + J->near[s][e];
            const int64_t iz = hz - t->o[0] / 2, ix = hx - t->o[2] / 2, oy = t->o[1] / 2;
            if (iz < 0 || iz >= H || ix < 0 || ix >= H || !t->cm) continue;
            int64_t ca[3];
            int m[3];
            cells(t, ca, m);
            const double ez = fmin((double)iz + .5, H - .5 - (double)iz), ex = fmin((double)ix + .5, H - .5 - (double)ix);
            /* field less the tile's own, at the cells of this line, between them in z and x */
            float K[H / C + 1], KW[H / C + 1];
            const double uz = fmin(fmax(((double)hz + .5) / C - .5 - (double)ca[0], 0), m[0] - 1.001), ux = fmin(fmax(((double)hx + .5) / C - .5 - (double)ca[2], 0), m[2] - 1.001);
            const int bz = (int)uz, bx = (int)ux;
            const float fz = (float)(uz - bz), fx = (float)(ux - bx);
            for (int y = 0; y < m[1]; y++) {
                float kc[4], wc[4], best = 0;
                int bi = 0;
                for (int c = 0; c < 4; c++) {
                    const int cz = bz + (c >> 1), cx = bx + (c & 1);
                    const int64_t g[3] = {ca[0] + cz - LO[0], ca[1] + y - LO[1], ca[2] + cx - LO[2]};
                    wc[c] = 0;
                    if (g[0] < 0 || g[1] < 0 || g[2] < 0 || g[0] >= N[0] || g[1] >= N[1] || g[2] >= N[2]) continue;
                    const int64_t i = (g[0] * N[1] + g[1]) * N[2] + g[2];
                    if (!WB[i]) continue;
                    kc[c] = X[i] - (float)t->s * t->cm[(cz * m[1] + y) * m[2] + cx], wc[c] = (c & 2 ? fz : 1 - fz) * (c & 1 ? fx : 1 - fx) + 1e-4f;
                    if (wc[c] > best) best = wc[c], bi = c;
                }
                float k = 0, w = 0;
                for (int c = 0; c < 4; c++) if (wc[c] > 0 && fabsf(kc[c] - kc[bi]) < .5f) k += wc[c] * kc[c], w += wc[c];   /* (not across a break of the field) */
                K[y] = w > 0 ? k / w : 0, KW[y] = w;
            }
            for (int64_t i = 0; i < H; i++) {
                const int64_t u = (iz * H + i) * H + ix, y = oy + i;
                if (!t->fg[u] || y >= MY) continue;
                const double uy = fmin(fmax(((double)i + .5 + (double)oy) / C - .5 - (double)ca[1], 0), m[1] - 1.001);
                const int b = (int)uy;
                const float f = (float)(uy - b), w0 = KW[b] > 0 ? 1 - f + 1e-4f : 0, w1 = KW[b + 1] > 0 ? f + 1e-4f : 0;
                if (w0 + w1 <= 0) continue;
                const float k = fabsf(K[b] - K[b + 1]) < .5f || w0 <= 0 || w1 <= 0 ? (w0 * K[b] + w1 * K[b + 1]) / (w0 + w1) : w0 > w1 ? K[b] : K[b + 1];
                const float p = (float)t->s * t->phi[u], w = taper(fmin(fmin(ez, ex), fmin((double)i + .5, H - .5 - (double)i)));
                S[y] += w * (p + k), W[y] += w, Vc[y] += w * cosf(2 * (float)M_PI * p), Vs[y] += w * sinf(2 * (float)M_PI * p), B[y] += w * t->b[u];
                if (y < y0) y0 = y;
                if (y > y1) y1 = y;
            }
        }
        const int c0 = n;
        float ps = 0;
        int have = 0;
        for (int64_t y = y0; y <= y1; y++) {
            if (!(W[y] > 0)) { have = 0; continue; }
            const float d = S[y] / W[y], u = atan2f(Vs[y], Vc[y]) / (2 * (float)M_PI), s = u + rintf(d - u);
            if (have && s > ps && s - ps < .9f && floorf(s) > floorf(ps)) {
                const float k = floorf(s), f = (k - ps) / (s - ps);
                const int64_t a = f < .5f ? y - 1 : y;
                if (n == cap) o = realloc(o, sizeof *o * (size_t)(cap *= 2));
                o[n++] = (cr){2 * ((float)(y - 1) + f) + .5f, (int16_t)k, (uint8_t)(B[a] / W[a]), (uint8_t)(255 * fminf(1, sqrtf(Vc[a] * Vc[a] + Vs[a] * Vs[a]) / W[a]))};
            }
            ps = s, have = 1;
        }
        J->cnt[q * J->nx + j] = n - c0;
        for (int64_t y = y0; y <= y1; y++) S[y] = W[y] = Vc[y] = Vs[y] = B[y] = 0;
    }
    J->out[q] = o, free(S), free(W), free(Vc), free(Vs), free(B);
}
int cmd_cross(int argc, char **argv);
int cmd_cross(int argc, char **argv)
{
    if (argc < 5) return fprintf(stderr, "usage: stk cross FIELD.fld OUT.crs KEPT... [--za A] [--zb B]\n"), 2;
    const double t0 = now();
    int nk = 0;
    const char *kept[8];
    int64_t za = 0, zb = 1ll << 40;
    for (int i = 4; i < argc; i++) if (!strcmp(argv[i], "--za") && i + 1 < argc) za = atoll(argv[++i]); else if (!strcmp(argv[i], "--zb") && i + 1 < argc) zb = atoll(argv[++i]); else if (nk < 8) kept[nk++] = argv[i];
    FILE *f = fopen(argv[2], "rb");
    long long h[6];
    if (!f || fscanf(f, "stk1 %lld %lld %lld %lld %lld %lld", h, h + 1, h + 2, h + 3, h + 4, h + 5) != 6 || fgetc(f) != '\n') die("no field in", argv[2]);
    for (int a = 0; a < 3; a++) LO[a] = h[a], N[a] = h[a + 3];
    const size_t NC = (size_t)(N[0] * N[1] * N[2]);
    X = xa(4 * NC), WB = xa(NC);
    if (fread(X, 4, NC, f) != NC || fread(WB, 1, NC, f) != NC) die("short:", argv[2]);
    fclose(f);
    if (za < LO[0] * CV) za = LO[0] * CV;
    if (zb > (LO[0] + N[0]) * CV) zb = (LO[0] + N[0]) * CV;
    const int64_t r0 = (za + 3) / 4, r1 = zb / 4, nz = r1 - r0, nx = (LO[2] + N[2]) * 2;
    tset F[8];
    for (int s = 0; s < nk; s++) F[s] = set_open(kept[s], za, zb);
    int64_t *off = xa(8 * (size_t)(nz * nx + 1)), tot = 0;
    int *cnt = xa(4 * (size_t)(nz * nx));
    cr **out = xa(sizeof *out * (size_t)nz);
    enum { BR = 24 };
    for (int64_t b = 0; b < nz; b += BR) {
        const int64_t e = b + BR < nz ? b + BR : nz, z0 = 4 * (r0 + b), z1 = 4 * (r0 + e);
        const int *near[8];
        int nn[8];
        for (int s = 0; s < nk; s++) {
            int *l = xa(sizeof *l * (size_t)(F[s].n + 1)), m = 0;
            tile **L = xa(sizeof *L * (size_t)(F[s].n + 1));
            int nl = 0;
            for (int i = 0; i < F[s].n; i++) {
                tile *t = F[s].T + i;
                const int in = t->o[0] + 2 * H > z0 && t->o[0] < z1;
                if (in) { l[m++] = i; if (!t->phi) L[nl++] = t; } else if (t->phi) tile_free(t);
            }
            near[s] = l, nn[s] = m;
            ljob P = {F + s, L};
            uw_par_for(nl, prep, &P), free(L);
        }
        cjob J = {F, nk, r0 + b, nx, out + b, cnt + b * nx, near, nn};
        uw_par_for(e - b, row, &J);
        for (int s = 0; s < nk; s++) free((void *)near[s]);
    }
    for (int64_t i = 0; i < nz * nx; i++) off[i + 1] = off[i] + cnt[i];
    tot = off[nz * nx];
    if (!(f = fopen(argv[3], "wb"))) die("cannot write", argv[3]);
    fprintf(f, "crs1 %lld %lld %lld 4\n", (long long)(4 * r0), (long long)nz, (long long)nx), fwrite(off, 8, (size_t)(nz * nx + 1), f);
    for (int w = 0; w < 4; w++) for (int64_t r = 0; r < nz; r++) {
        const size_t n = (size_t)(off[(r + 1) * nx] - off[r * nx]), sz = w == 0 ? 4 : w == 1 ? 2 : 1;
        uint8_t *u = xa(sz * n);
        for (size_t i = 0; i < n; i++) if (!w) ((float *)u)[i] = out[r][i].y; else if (w == 1) ((int16_t *)u)[i] = out[r][i].k; else u[i] = w == 2 ? out[r][i].b : out[r][i].r;
        if (fwrite(u, sz, n, f) != n) die("cannot write", argv[3]);
        free(u);
    }
    fclose(f);
    printf("stk cross: %lld x %lld lines, %.1f M crossings, %.0f s\n", (long long)nz, (long long)nx, (double)tot / 1e6, now() - t0);
    return 0;
}
