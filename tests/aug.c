/* aug: the crop changes of train --aug (src/aug.h).  aug: labels stay on the scan under any geometry, what is cut away loses its labels, greys do not know of labels, the same numbers give the same crop.
   aug BOX.u8 N OUT.u8: pictures: BOX is N^3 of scan, then N^3 of labels; OUT: per kind of change P^3 of scan and P^3 of labels, in the order of KIND */
#include <stdio.h>
#include "aug.h"
enum { P = 192, KIND = 14 };
static int BAD, AIR;
#define CHECK(c, ...) do { if (!(c)) BAD++, printf("FAILED: " __VA_ARGS__), puts(""); } while (0)
int main(int argc, char **argv)
{
    const int64_t N = argc > 3 ? atoi(argv[2]) : 460, V = N * N * N, Q = (int64_t)P * P * P;
    uint8_t *ct = malloc((size_t)V), *la = malloc((size_t)V), *a = malloc((size_t)Q), *b = malloc((size_t)Q), *kn = malloc((size_t)Q), *s = malloc((size_t)Q);
    const int64_t n[3] = {N, N, N}, lo[3] = {0, 0, 0};
    const double c[3] = {.5 * (double)N, .5 * (double)N, .5 * (double)N};
    const int pm[3] = {0, 1, 2};
    if (argc > 3) {
        FILE *f = fopen(argv[1], "rb"), *g = fopen(argv[3], "wb");
        if (!f || !g || fread(ct, 1, (size_t)V, f) != (size_t)V || fread(la, 1, (size_t)V, f) != (size_t)V) return printf("aug: cannot read %s\n", argv[1]), 1;
        double nn[3];
        const int ok = aug_normal(ct, n, (int64_t[]){N / 2, N / 2, N / 2}, 80, 3, nn);
        for (int k = 0; k < KIND; k++) {
            warp w = {.c = {c[0], c[1], c[2]}, .M = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}, .g = 48, .n = P / 48 + 5};
            uint64_t r = 5;
            if (k == 1) { const double t = .5; w.M[0][0] = w.M[1][1] = cos(t), w.M[0][1] = -sin(t), w.M[1][0] = sin(t); }
            if (k == 2 || k == 3) for (int i = 0; i < 3; i++) w.M[i][i] = k == 2 ? .8 : 1.25;
            if ((k == 4 || k == 5) && ok) for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) w.M[i][j] += ((k == 4 ? .8 : 1.25) - 1) * nn[i] * nn[j];
            if (k == 6) { w.u = malloc(sizeof(float) * (size_t)(3 * w.n * w.n * w.n)); for (int i = 0; i < 3 * w.n * w.n * w.n; i++) w.u[i] = (float)(3.4 * aug_pm(&r)); }
            const uint8_t *tg[3] = {nullptr, nullptr, la};
            aug_warp(&w, ct, tg, lo, n, P, a, (uint8_t *const[]){nullptr, nullptr, b}), free(w.u), memset(kn, 1, (size_t)Q);
            if (k == 7) aug_blocks(a, kn, P, &r);
            if (k == 8) for (uint64_t q = 1; q < 20 && !aug_air(a, kn, b, P, &(uint64_t){q}); q++);
            for (int64_t i = 0; i < Q; i++) if (!kn[i]) b[i] = 0;
            if (k >= 9) { look me, to; float *f4 = malloc(sizeof(float) * 4 * (size_t)Q), *D[3] = {f4 + Q, f4 + 2 * Q, f4 + 3 * Q}; aug_bands(a, P, D, f4, &me), to = me, free(f4);
                for (int i = 0; i < 256; i++) to.q[i] = (float)(40 + .55 * me.q[i]);
                r = (uint64_t)(100 + k), aug_grey(1, a, P, k == 13 ? &to : nullptr, nullptr, 0, nullptr, 1, &r); }
            fwrite(a, 1, (size_t)Q, g), fwrite(b, 1, (size_t)Q, g);
        }
        return fclose(f), fclose(g) ? 1 : 0;
    }
    /* a scan whose labels can be told from its greys: waves 30 to 60 voxels long; ink where bright, blank where a little less, else unknown */
    for (int64_t z = 0, i = 0; z < N; z++) for (int64_t y = 0; y < N; y++) for (int64_t x = 0; x < N; x++, i++) {
        const double v = 128 + 60 * sin((double)z * .13 + 2 * sin((double)y * .05)) * cos((double)x * .11) + 40 * sin((double)(y + z) * .15);
        ct[i] = (uint8_t)v, la[i] = v > 160 ? 255 : v > 140 ? 1 : 0;
    }
    for (int k = 0; k < 25; k++) {   /* the last: labels moved by 3 voxels must be found out */
        warp w;
        uint64_t r = (uint64_t)k * 77 + 1;
        double nn[3];
        const int ok = aug_normal(ct, n, (int64_t[]){N / 2, N / 2, N / 2}, 80, 3, nn);
        int64_t l[3], m[3], bad = 0, kn1 = 0, miss = 0;
        aug_plan(&w, 1, 1, c, pm, k & 7, ok ? nn : (double[]){0, .6, .8}, P, 1, &r);
        const int64_t W = aug_box(&w, P, n, l, m);
        uint8_t *u = malloc((size_t)W + 8), *v = malloc((size_t)W);
        for (int64_t z = 0; z < m[0]; z++) for (int64_t y = 0; y < m[1]; y++) {
            const int64_t j = ((l[0] + z) * N + l[1] + y) * N + l[2], i = (z * m[1] + y) * m[2];
            memcpy(u + i, ct + j, (size_t)m[2]), memcpy(v + i, la + j + (k == 24 ? 3 : 0), (size_t)m[2]);
        }
        const uint8_t *tg[3] = {nullptr, nullptr, v};
        uint8_t *const ot[3] = {nullptr, nullptr, b};
        aug_warp(&w, u, tg, l, m, P, a, ot);
        {   /* the fast one gives the same, holes in the scan's mask too; and twice as fine, in another scan's voxels (here: the axes z and x changed about, 5 voxels off), it shows the same places */
            uint8_t *hu = malloc((size_t)W + 8), *a2 = malloc((size_t)Q), *a3 = malloc((size_t)Q), *t = malloc((size_t)W + 8), *a4 = malloc((size_t)(8 * Q));
            memcpy(hu, u, (size_t)W);
            for (int64_t i = 0; i < W; i++) if (i / 64 % 7 == 0) hu[i] = 0;
            aug_warp(&w, hu, (const uint8_t *const[3]){}, l, m, P, a2, (uint8_t *const[3]){}), aug_warp_ct(&w, hu, l, m, P, a3);
            int64_t df = 0, ze = 0;
            for (int64_t i = 0; i < Q; i++) df += a2[i] && a3[i] && abs(a2[i] - a3[i]) > 1, ze += !a2[i] != !a3[i];
            CHECK(!df && ze < Q / 20000, "geometry %d: the fast resampling differs at %lld voxels, its mask at %lld", k, (long long)df, (long long)ze);
            for (int64_t z = 0; z < m[0]; z++) for (int64_t y = 0; y < m[1]; y++) for (int64_t x = 0; x < m[2]; x++) t[(x * m[1] + y) * m[0] + z] = u[(z * m[1] + y) * m[2] + x];
            const double A[3][4] = {{0, 0, 1, 5 - (double)l[2]}, {0, 1, 0, 5 - (double)l[1]}, {1, 0, 0, 5 - (double)l[0]}};
            warp f = aug_onto(&w, A, 2);
            aug_warp_ct(&f, t, (int64_t[]){5, 5, 5}, (int64_t[]){m[2], m[1], m[0]}, 2 * P, a4), free(f.u);
            df = 0;
            for (int64_t z = 0, i = 0; z < P; z++) for (int64_t y = 0; y < P; y++) for (int64_t x = 0; x < P; x++, i++) {
                int e = 0, in = 1;
                for (int q = 0; q < 8; q++) { const int g = a4[((2 * z + (q >> 2)) * 2 * P + 2 * y + (q >> 1 & 1)) * 2 * P + 2 * x + (q & 1)]; e += g, in &= g > 0; }
                if (in && a[i]) df += abs(e / 8 - a[i]) > 4;
            }
            CHECK(!df, "geometry %d: %lld voxels of the finer crop are not where the crop's are", k, (long long)df);
            free(hu), free(a2), free(a3), free(t), free(a4);
        }
        for (int64_t i = 0; i < Q; i++) {   /* (14 greys: what half a voxel's step makes at the steepest places, at 1.4 times the size) */
            if (!a[i]) continue;
            if (b[i]) kn1++, bad += b[i] == 255 ? a[i] < 160 - 14 : a[i] < 140 - 14 || a[i] > 161 + 14;
            else miss += a[i] > 141 + 14;
        }
        if (k == 24) { CHECK(bad > 10000, "labels moved by 3 voxels: only %lld seen off the scan (0 where they lie right)", (long long)bad); break; }
        CHECK(kn1 > Q / 8 && !bad && !miss, "geometry %d: %lld known, %lld labels off the scan, %lld lost", k, (long long)kn1, (long long)bad, (long long)miss);
        memcpy(s, a, (size_t)Q), memset(kn, 1, (size_t)Q);
        uint64_t q = r, q2;
        aug_cut(1, a, kn, b, P, &q);
        {   /* hidden ink: only marked voxels change, some of them labelled ink */
            uint8_t *h = malloc((size_t)Q), *kh = memset(malloc((size_t)Q), 1, (size_t)Q);
            int64_t off = 0, ink = 0;
            uint64_t qh = r;
            memcpy(h, s, (size_t)Q);
            const int did = aug_hide(h, kh, b, P, &qh);
            for (int64_t i = 0; i < Q; i++) off += h[i] != s[i] && kh[i] != 2, ink += kh[i] == 2 && b[i] == 255;
            CHECK(did && !off && ink > 200, "hidden ink %d: %lld changed unmarked, %lld of ink", k, (long long)off, (long long)ink);
            free(h), free(kh);
        }
        bad = 0;
        for (int64_t i = 0; i < Q; i++) bad += a[i] != s[i] && kn[i];
        CHECK(!bad, "cut %d: %lld voxels changed that keep their labels", k, (long long)bad);
        memcpy(a, s, (size_t)Q), memset(kn, 1, (size_t)Q), bad = 0;
        if (aug_air(a, kn, b, P, &q)) AIR++;
        for (int64_t i = 0; i < Q; i++) bad += b[i] && b[i] != 2 && !kn[i];
        CHECK(!bad, "air %d: %lld labels of a face taken", k, (long long)bad);
        if (k < 4) {
            memcpy(s, a, (size_t)Q), q2 = q, aug_grey(1, a, P, nullptr, nullptr, 0, nullptr, 1, &q), aug_grey(1, s, P, nullptr, nullptr, 0, nullptr, 1, &q2);
            CHECK(!memcmp(a, s, (size_t)Q), "greys %d: the same numbers, another crop", k);
        }
        free(u), free(v), free(w.u);
    }
    printf(BAD ? "%d failed\n" : "ok\n", BAD);
    return BAD != 0;
}
