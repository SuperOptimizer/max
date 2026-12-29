/* uw norms ZARR OUT ZA ZB [--ys 4]
   the CT's sheet directions on a plain grid, free of any centre line: z every 8 voxels from ZA up to, not with, ZB (multiples of 8), y and x every --ys. As tools/unroll/ctnormals.py:
   the structure tensor (gradient at sigma 1.2, averaged at sigma 3 voxels), its main axis the sheet's normal n. OUT (.zst: through the zstd tool): a line "uwn1 ZA NZ 8 NY NX YS",
   then a z node after the other, each four planes of NY x NX bytes: n's largest-component code (see enc) in two bytes, the planeness (w1 - w2) / w1 x 255, 16 x log2(1 + w1).
   All four 0: no papyrus near.
   uw normpolar UMB OUT.f32 ZA ZB IN... [--nt 1024] [--dr 3] [--rmax 1800]
   ctnormals.py's dt, dz, c on the polar grid about a centre line (lines z y x), z ZA .. ZB every 8 with both ends, from files of uw norms: what uw sheets --norm takes. */
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "nt_data.h"
#include "uwio.h"
#include "uwpar.h"
enum { ZS = 8, BZ = 128, B = 128, RG = 5, RI = 12, PAD = RG + RI, W = B + 2 * PAD };   /* (scipy's radii: 4 sigma) */
static void *xn(size_t n) { void *p = malloc(n + 256);   /* (vectors run over the end) */ if (!p) fprintf(stderr, "uw norms: no memory for %.2f GB\n", (double)n / 1e9), exit(1); return p; }

static float G0[RG + 1], G1[RG + 1], GI[2 * RI + 1];
static void kernels(void)
{
    double s = 0, g[RG + 1];
    for (int i = 0; i <= RG; i++) g[i] = exp(-i * i / (2 * 1.2 * 1.2)), s += i ? 2 * g[i] : g[i];
    for (int i = 0; i <= RG; i++) G0[i] = (float)(g[i] / s), G1[i] = (float)(i / (1.2 * 1.2) * g[i] / s);   /* (the slope towards larger index: + for v[+i]) */
    s = 0;
    for (int i = -RI; i <= RI; i++) s += exp(-i * i / 18.);
    for (int i = -RI; i <= RI; i++) GI[i + RI] = (float)(exp(-i * i / 18.) / s);
}
/* d[0..n) = sum over i of k[i] (s[i st] +- s[-i st]) */
static void sym(float *restrict d, const float *s, int64_t st, int64_t n, const float *k, int odd)
{
    for (int64_t j = 0; j < n; j += 8) {
        __m256 a = odd ? _mm256_setzero_ps() : _mm256_mul_ps(_mm256_set1_ps(k[0]), _mm256_loadu_ps(s + j));
        for (int i = 1; i <= RG; i++) {
            const __m256 p = _mm256_loadu_ps(s + j + i * st), q = _mm256_loadu_ps(s + j - i * st);
            a = _mm256_fmadd_ps(_mm256_set1_ps(k[i]), odd ? _mm256_sub_ps(p, q) : _mm256_add_ps(p, q), a);
        }
        _mm256_storeu_ps(d + j, a);
    }
}
/* the main axis of a symmetric 3x3 (zz zy zx yy yx xx), its value w1 and the next, w2 */
static void eig(const float j[6], float n[3], float *w1, float *w2)
{
    const double a = j[0], b = j[3], c = j[5], d = j[1], e = j[2], f = j[4], q = (a + b + c) / 3, p1 = d * d + e * e + f * f;
    const double p = sqrt(((a - q) * (a - q) + (b - q) * (b - q) + (c - q) * (c - q) + 2 * p1) / 6);
    n[0] = 0, n[1] = 1, n[2] = 0, *w1 = *w2 = (float)q;
    if (!(p > 1e-9 * (fabs(q) + 1e-30))) return;
    const double A = (a - q) / p, C = (b - q) / p, D = (c - q) / p, x = d / p, y = e / p, z = f / p;
    double r = (A * (C * D - z * z) - x * (x * D - z * y) + y * (x * z - C * y)) / 2;
    r = r < -1 ? -1 : r > 1 ? 1 : r;
    const double t = acos(r) / 3, l1 = q + 2 * p * cos(t), l3 = q + 2 * p * cos(t + 2 * M_PI / 3), l2 = 3 * q - l1 - l3;
    const double M[3][3] = {{a - l1, d, e}, {d, b - l1, f}, {e, f, c - l1}};
    double best = 0, v[3] = {0, 1, 0};
    for (int i = 0; i < 3; i++) {   /* the longest cross product of two rows */
        const double *g = M[i], *h = M[(i + 1) % 3], u[3] = {g[1] * h[2] - g[2] * h[1], g[2] * h[0] - g[0] * h[2], g[0] * h[1] - g[1] * h[0]}, l = u[0] * u[0] + u[1] * u[1] + u[2] * u[2];
        if (l > best) best = l, memcpy(v, u, sizeof v);
    }
    if (best > 0) for (int i = 0; i < 3; i++) n[i] = (float)(v[i] / sqrt(best));
    *w1 = (float)l1, *w2 = (float)l2;
}
/* a direction up to its sign in two bytes: on the octahedron |z| + |y| + |x| = 1, z >= 0, turned by 45 degrees to fill the square */
static void enc(const float n[3], uint8_t o[2])
{
    const float s = (n[0] < 0 ? -1.f : 1.f) / (fabsf(n[0]) + fabsf(n[1]) + fabsf(n[2])), y = n[1] * s, x = n[2] * s;
    o[0] = (uint8_t)lrintf(1 + 127 * (1 + y + x)), o[1] = (uint8_t)lrintf(1 + 127 * (1 + y - x));
}
static void dec(const uint8_t o[2], float n[3])
{
    const float a = (float)(o[0] - 1) / 127 - 1, b = (float)(o[1] - 1) / 127 - 1, y = (a + b) / 2, x = (a - b) / 2, z = 1 - fabsf(y) - fabsf(x), s = 1 / sqrtf(z * z + y * y + x * x);
    n[0] = z * s, n[1] = y * s, n[2] = x * s;
}

typedef struct { nt_arr *a; int64_t za, zb, ny, nx, by, bx, gy, gx; int ys; uint8_t *out; _Atomic int64_t done; _Atomic int fail; } njob;
/* a column of BZ x B x B voxels */
static void column(int64_t it, void *v)
{
    njob *J = v;
    if (J->fail) return;
    const int64_t y0 = it / J->bx * B, x0 = it % J->bx * B, W3 = (int64_t)W * W * W, D = J->zb - J->za + 2 * PAD;
    uint8_t *u = xn((size_t)(D * W * W));
    if (nt_arr_read(J->a, (int64_t[]){J->za - PAD, y0 - PAD, x0 - PAD, D, W, W}, NT_D_U8, u)) { fprintf(stderr, "uw norms: %s\n", nt_data_error()); J->fail = 1; free(u); return; }
    int64_t any = 0;
    for (int64_t i = 0; i < D * W * W; i++) any += u[i] != 0;
    if (any > D * W * W / 1000) {
        float *V = xn(4 * (size_t)W3), *T[3], *g[3], *t = xn(4 * (size_t)W3);
        const int YS = J->ys, nyo = (B + YS - 1) / YS;
        float *P = xn(4 * (size_t)(nyo * W) * W), *Q = xn(4 * (size_t)(nyo * W));
        for (int i = 0; i < 3; i++) T[i] = xn(4 * (size_t)W3), g[i] = xn(4 * (size_t)W3);
        for (int64_t i = 0; i < D * W * W; i++) V[i] = u[i];
        const int64_t Y = W, S = W * W;
        /* gradients on [RG, W - RG) of each axis; rows go 8 at a time, the rim's rest is not used */
        for (int64_t z = RG; z < D - RG; z++) sym(T[0] + z * S, V + z * S, S, S, G1, 1), sym(T[1] + z * S, V + z * S, S, S, G0, 0);
        for (int64_t z = RG; z < D - RG; z++) {
            const int64_t o = z * S + RG * Y, n = S - 2 * RG * Y;
            sym(t + o, T[0] + o, Y, n, G0, 0), sym(g[1] + o, T[1] + o, Y, n, G1, 1), sym(g[2] + o, T[1] + o, Y, n, G0, 0);
            for (int64_t y = RG; y < W - RG; y++) {
                const int64_t q = z * S + y * Y + RG;
                sym(T[0] + q, t + q, 1, W - 2 * RG, G0, 0), sym(T[1] + q, g[1] + q, 1, W - 2 * RG, G0, 0), sym(T[2] + q, g[2] + q, 1, W - 2 * RG, G1, 1);
            }
        }
        const int64_t nz = (J->zb - J->za) / ZS, ox = x0 / YS, oy = y0 / YS;
        float *JJ = xn(4 * 6 * (size_t)(nz * nyo * nyo));
        static const int IJ[6][2] = {{0, 0}, {0, 1}, {0, 2}, {1, 1}, {1, 2}, {2, 2}};
        for (int c = 0; c < 6; c++) {
            const float *a = T[IJ[c][0]], *b = T[IJ[c][1]];
            /* over y first, at every YS-th row only; then z at every 8th slice; then x */
            for (int64_t z = RG; z < D - RG; z++) for (int j = 0; j < nyo; j++) {
                float *d = P + (z * nyo + j) * W;
                memset(d, 0, 4 * W);
                for (int i = 0; i <= 2 * RI; i++) {
                    const float *p = a + z * S + (PAD + j * YS + i - RI) * Y, *q = b + z * S + (PAD + j * YS + i - RI) * Y;
                    const __m256 k = _mm256_set1_ps(GI[i]);
                    for (int x = RG; x + 8 <= W - RG + 7 && x + 8 <= W; x += 8) _mm256_storeu_ps(d + x, _mm256_fmadd_ps(_mm256_mul_ps(k, _mm256_loadu_ps(p + x)), _mm256_loadu_ps(q + x), _mm256_loadu_ps(d + x)));
                }
            }
            for (int64_t n = 0; n < nz; n++) {
                memset(Q, 0, 4 * (size_t)(nyo * W));
                for (int i = 0; i <= 2 * RI; i++) {
                    const float *p = P + (PAD + n * ZS + i - RI) * nyo * W;
                    const __m256 k = _mm256_set1_ps(GI[i]);
                    for (int64_t x = 0; x + 8 <= nyo * W; x += 8) _mm256_storeu_ps(Q + x, _mm256_fmadd_ps(k, _mm256_loadu_ps(p + x), _mm256_loadu_ps(Q + x)));
                }
                for (int j = 0; j < nyo; j++) for (int i = 0; i < nyo; i++) {
                    float s = 0;
                    for (int k = 0; k <= 2 * RI; k++) s += GI[k] * Q[j * W + PAD + i * YS + k - RI];
                    JJ[((n * nyo + j) * nyo + i) * 6 + c] = s;
                }
            }
        }
        for (int64_t n = 0; n < nz; n++) {
            uint8_t *o = J->out + n * 4 * J->gy * J->gx;
            const int64_t PL = J->gy * J->gx;
            for (int j = 0; j < nyo; j++) for (int i = 0; i < nyo; i++) {
                if (oy + j >= J->gy || ox + i >= J->gx) continue;
                float w1, w2, m[3];
                uint8_t e[2];
                eig(JJ + ((n * nyo + j) * nyo + i) * 6, m, &w1, &w2);
                const int l = (int)lrintf(16 * log2f(1 + fmaxf(w1, 0)));
                if (l < 1) continue;
                enc(m, e);
                const int64_t q = (oy + j) * J->gx + ox + i;
                o[q] = e[0], o[PL + q] = e[1], o[2 * PL + q] = (uint8_t)lrintf(255 * fminf(1, fmaxf(0, (w1 - w2) / (w1 + 1e-6f)))), o[3 * PL + q] = (uint8_t)(l > 255 ? 255 : l);
            }
        }
        for (int i = 0; i < 3; i++) free(T[i]), free(g[i]);
        free(V), free(t), free(P), free(Q), free(JJ);
        J->done++;
    }
    free(u);
}
int cmd_norms(int argc, char **argv)
{
    if (argc < 6) return fprintf(stderr, "usage: uw norms ZARR OUT ZA ZB [--ys 4]\n"), 2;
    njob J = {.a = nt_arr_open(argv[2]), .ys = 4};
    const int64_t za = atoll(argv[4]);
    int64_t zb = atoll(argv[5]), sh[3];
    for (int i = 6; i + 1 < argc; i += 2) if (!strcmp(argv[i], "--ys")) J.ys = atoi(argv[i + 1]); else return fprintf(stderr, "uw norms: option %s\n", argv[i]), 2;
    if (!J.a) return fprintf(stderr, "uw norms: %s\n", nt_data_error()), 1;
    if (za % ZS || zb % ZS || zb <= za || J.ys < 1 || B % J.ys) return fprintf(stderr, "uw norms: z in steps of 8, --ys a divisor of %d\n", B), 2;
    nt_arr_shape(J.a, sh), nt_arr_cache(J.a, 6ll << 30), kernels();
    J.ny = sh[1], J.nx = sh[2], J.gy = (sh[1] + J.ys - 1) / J.ys, J.gx = (sh[2] + J.ys - 1) / J.ys, J.by = (sh[1] + B - 1) / B, J.bx = (sh[2] + B - 1) / B;
    FILE *f = uw_open(argv[3], 1);
    if (!f) return fprintf(stderr, "uw norms: cannot write %s\n", argv[3]), 1;
    fprintf(f, "uwn1 %lld %lld %d %lld %lld %d\n", (long long)za, (long long)((zb - za) / ZS), ZS, (long long)J.gy, (long long)J.gx, J.ys);
    for (int64_t z = za; z < zb; z += BZ) {
        J.za = z, J.zb = z + BZ < zb ? z + BZ : zb;
        const size_t n = (size_t)((J.zb - J.za) / ZS * 4 * J.gy * J.gx);
        J.out = calloc(n, 1);
        if (!J.out) return fprintf(stderr, "uw norms: no memory\n"), 1;
        uw_par_for(J.by * J.bx, column, &J);
        if (J.fail || fwrite(J.out, 1, n, f) != n) return fprintf(stderr, "uw norms: stopped at z %lld\n", (long long)z), 1;
        free(J.out);
    }
    if (uw_close(f, argv[3])) return fprintf(stderr, "uw norms: cannot write %s\n", argv[3]), 1;
    printf("uw norms: z %lld .. %lld, %lld columns of %d x %d with papyrus\n", (long long)za, (long long)zb, (long long)J.done, B, B);
    nt_arr_close(J.a);
    return 0;
}

/* ---- normpolar ---- */
static int64_t pNZ, pNT, pNR, pGY, pGX;
static int pYS;
static double pDR, *pU;
static uint8_t **pP;
static float *pS[2], *pW1, *pC;   /* slopes along the angle and z, the strength, the planeness (0: too steep to say) */
static void pnode(int64_t it, void *v)
{
    (void)v;
    const int64_t z = it / pNT, t = it % pNT, PL = pGY * pGX;
    const double th = (double)t * 2 * M_PI / (double)pNT, sn = sin(th), cs = cos(th), *u = pU + 2 * z, *w0 = z + 1 < pNZ || !z ? u : u - 2, dy = pNZ > 1 ? w0[2] - w0[0] : 0, dx = pNZ > 1 ? w0[3] - w0[1] : 0;   /* (the last node leans as the one before) */
    const uint8_t *p = pP[z];
    for (int64_t r = 0; r < pNR; r++) {
        const double rho = (double)r * pDR, y = (u[0] + rho * sn) / pYS, x = (u[1] + rho * cs) / pYS;
        const int64_t o = it * pNR + r, iy = (int64_t)floor(y), ix = (int64_t)floor(x);
        if (iy < 0 || ix < 0 || iy + 1 >= pGY || ix + 1 >= pGX) continue;
        const float fy = (float)(y - (double)iy), fx = (float)(x - (double)ix);
        float n[3] = {0}, first[3] = {0}, w1 = 0, pl = 0;
        int have = 0;
        for (int k = 0; k < 4; k++) {
            const int64_t q = (iy + k / 2) * pGX + ix + k % 2;
            const float w = (k / 2 ? fy : 1 - fy) * (k % 2 ? fx : 1 - fx);
            if (!p[3 * PL + q] || !(w > 0)) continue;
            float m[3];
            dec((uint8_t[]){p[q], p[PL + q]}, m);
            const float l = exp2f((float)p[3 * PL + q] / 16) - 1;
            if (!have) memcpy(first, m, sizeof m), have = 1;
            const float s = (m[0] * first[0] + m[1] * first[1] + m[2] * first[2] < 0 ? -1.f : 1.f) * w * l;
            for (int i = 0; i < 3; i++) n[i] += s * m[i];
            w1 += w * l, pl += w * l * (float)p[2 * PL + q] / 255;
        }
        const float a = sqrtf(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
        pW1[o] = w1;
        if (!(a > 0)) continue;
        for (int i = 0; i < 3; i++) n[i] /= a;
        const double nr = n[1] * sn + n[2] * cs, nth = n[1] * cs - n[2] * sn;
        if (fabs(nr) <= .3) continue;
        pS[0][o] = (float)(-nth / nr * rho * 2 * M_PI / (double)pNT), pS[1][o] = (float)(-(n[0] * ZS + n[1] * dy + n[2] * dx) / nr), pC[o] = pl / w1;
    }
}
typedef struct { const float *s; float *o; int ax; } ljob;
static void lead(int64_t it, void *v)
{
    ljob *J = v;
    const int64_t z = it / pNT, t = it % pNT, to = J->ax ? (z + 1 < pNZ ? it + pNT : it) : z * pNT + (t + 1) % pNT;
    for (int64_t r = 0; r < pNR; r++) {
        const float s = J->s[it * pNR + r], q = fminf(fmaxf((float)r + s / (float)pDR, 0), (float)pNR - 1.001f), w = q - floorf(q);
        const float *T = J->s + to * pNR + (int64_t)q;
        J->o[it * pNR + r] = .5f * (s + (1 - w) * T[0] + w * T[1]);
    }
}
int cmd_normpolar(int argc, char **argv)
{
    if (argc < 7) return fprintf(stderr, "usage: uw normpolar UMB OUT.f32 ZA ZB IN... [--nt 1024] [--dr 3] [--rmax 1800]\n"), 2;
    const int64_t za = atoll(argv[4]), zb = atoll(argv[5]);
    double rmax = 1800;
    pNT = 1024, pDR = 3;
    for (int i = 6; i + 1 < argc; i++) {
        if (!strcmp(argv[i], "--nt")) pNT = atoll(argv[i + 1]);
        else if (!strcmp(argv[i], "--dr")) pDR = atof(argv[i + 1]);
        else if (!strcmp(argv[i], "--rmax")) rmax = atof(argv[i + 1]);
    }
    pNZ = (zb - za) / ZS + 1, pNR = (int64_t)(rmax / pDR) + 1;
    /* the centre line, straight between its lines, level beyond them */
    double (*L)[3] = malloc(sizeof *L * 100000), p[3];
    int nl = 0;
    FILE *f = fopen(argv[2], "r");
    while (f && nl < 100000 && fscanf(f, "%lf %lf %lf", p, p + 1, p + 2) == 3) memcpy(L[nl++], p, sizeof p);
    if (!nl) return fprintf(stderr, "uw normpolar: no centre line in %s\n", argv[2]), 1;
    fclose(f), pU = xn(16 * (size_t)pNZ), pP = calloc((size_t)pNZ, sizeof *pP);
    for (int64_t z = 0; z < pNZ; z++) {
        const double q = (double)(za + z * ZS);
        int i = 0;
        while (i + 1 < nl && L[i + 1][0] < q) i++;
        const double w = i + 1 < nl && L[i + 1][0] > L[i][0] ? fmin(1, fmax(0, (q - L[i][0]) / (L[i + 1][0] - L[i][0]))) : 0;
        for (int a = 0; a < 2; a++) pU[2 * z + a] = L[i][1 + a] + (w > 0 ? w * (L[i + 1][1 + a] - L[i][1 + a]) : 0);
    }
    for (int i = 6; i < argc; i++) {
        if (!strncmp(argv[i], "--", 2)) { i++; continue; }
        long long a, n, s, gy, gx;
        int ys;
        if (!(f = uw_open(argv[i], 0)) || fscanf(f, "uwn1 %lld %lld %lld %lld %lld %d", &a, &n, &s, &gy, &gx, &ys) != 6 || fgetc(f) != '\n' || s != ZS) return fprintf(stderr, "uw normpolar: %s is no file of uw norms\n", argv[i]), 1;
        pGY = gy, pGX = gx, pYS = ys;
        const size_t m = (size_t)(4 * gy * gx);
        uint8_t *b = xn(m);
        for (long long k = 0; k < n; k++) {
            if (fread(b, 1, m, f) != m) return fprintf(stderr, "uw normpolar: %s ends early\n", argv[i]), 1;
            const int64_t z = (a + k * ZS - za) / ZS;
            if (a + k * ZS < za || z >= pNZ || (a - za) % ZS || pP[z]) continue;
            pP[z] = b, b = xn(m);
        }
        free(b), uw_close(f, argv[i]);
    }
    for (int64_t z = 0; z < pNZ; z++) if (!pP[z]) return fprintf(stderr, "uw normpolar: no directions for z %lld\n", (long long)(za + z * ZS)), 1;
    const size_t N = (size_t)(pNZ * pNT * pNR);
    float **all[] = {&pS[0], &pS[1], &pW1, &pC};
    for (int k = 0; k < 4; k++) *all[k] = xn(4 * N), memset(*all[k], 0, 4 * N);
    uw_par_for(pNZ * pNT, pnode, nullptr);
    /* the strength against its 70th percentile (ctnormals.py: the median of what is over the 40th) */
    static int64_t H[4096];
    int64_t acc = 0;
    int h = 0;
    for (size_t i = 0; i < N; i++) H[(int)fminf(4095, 128 * log2f(1 + pW1[i]))]++;
    for (; h < 4095; h++) if ((acc += H[h]) >= (int64_t)(.7 * (double)N)) break;
    const float med = exp2f(((float)h + .5f) / 128) - 1;
    for (size_t i = 0; i < N; i++) pC[i] *= pW1[i] / (pW1[i] + med);
    if (!(f = fopen(argv[3], "wb"))) return fprintf(stderr, "uw normpolar: cannot write %s\n", argv[3]), 1;
    float *o = xn(4 * N);
    for (int k = 0; k < 2; k++) { ljob J = {pS[k], o, k}; uw_par_for(pNZ * pNT, lead, &J); if (fwrite(o, 4, N, f) != N) return 1; }
    if (fwrite(pC, 4, N, f) != N || fclose(f)) return fprintf(stderr, "uw normpolar: cannot write %s\n", argv[3]), 1;
    printf("uw normpolar: %lld x %lld x %lld nodes, strength %.1f at the 70th percentile\n", (long long)pNZ, (long long)pNT, (long long)pNR, med);
    return 0;
}
