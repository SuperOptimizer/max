/* cutbox.c [TIMED SIDE]: src/cutbox.h against its rule written down plainly, all sixteen ways to lay a crop, stretched and not */
#include <stdio.h>
#include <string.h>
#include <time.h>
#include "../src/cutbox.h"
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (double)t.tv_sec + (double)t.tv_nsec * 1e-9; }
static void plain(uint8_t *d, int64_t P, const uint8_t *raw, const int64_t n[3], const double sc[3], int fl)
{
    const int sw = fl >> 3 & 1; int64_t c[3];
    for (c[0] = 0; c[0] < P; c[0]++) for (c[1] = 0; c[1] < P; c[1]++) for (c[2] = 0; c[2] < P; c[2]++) {
        int64_t at[3]; int w[3];
        for (int k = 0; k < 3; k++) { const int64_t i = c[k && sw ? 3 - k : k]; const double q = sc[k] * (double)(fl >> k & 1 ? P - 1 - i : i); at[k] = (int64_t)q, w[k] = (int)((q - floor(q)) * 256); }
        const int ax = sw ? 1 : 2, ay = 3 - ax; int64_t s[3] = {n[1] * n[2], n[2], 1}; uint32_t l[2];
        for (int x = 0; x < 2; x++) {   /* along z and the crop's y, cut; then along its x */
            const uint8_t *e = raw + at[0] * s[0] + at[1] * s[1] + at[2] + x * s[ax];
            l[x] = (uint32_t)(e[0] * (256 - w[0]) * (256 - w[ay]) + e[s[ay]] * (256 - w[0]) * w[ay] + e[s[0]] * w[0] * (256 - w[ay]) + e[s[0] + s[ay]] * w[0] * w[ay]) >> 8;
        }
        *d++ = (uint8_t)((l[0] * (uint32_t)(256 - w[ax]) + l[1] * (uint32_t)w[ax] + 32768) >> 16);
    }
}
int main(int argc, char **argv)
{
    const int64_t T = argc > 1 ? atoll(argv[1]) : 0; uint32_t r = 7; int bad = 0;
    static const double S[][3] = {{1, 1, 1}, {.81, 1.2075, .97}, {1.13, .8281, 1.19}, {2, 2, 2}, {.5, 1.999, 1.0001}};
    for (int i = 0; i < 5 && !T; i++) for (int fl = 0; fl < 16; fl++) {
        const int64_t P = fl & 1 ? 48 : 64; int64_t n[3]; for (int k = 0; k < 3; k++) n[k] = (int64_t)ceil(S[i][k] * (double)(P - 1)) + 2;
        const size_t N = (size_t)(n[0] * n[1] * n[2]), M = (size_t)(P * P * P); uint8_t *raw = malloc(N), *a = malloc(M), *b = malloc(M);
        for (size_t j = 0; j < N; j++) r = r * 1664525u + 1013904223u, raw[j] = r >> 28 == 3 ? 255 : r >> 28 == 5 ? 0 : (uint8_t)(r >> 13);
        cut_box(a, P, raw, n, S[i], fl), plain(b, P, raw, n, S[i], fl); if (memcmp(a, b, M)) bad++, printf("cutbox: not the same: stretch %d, way %d\n", i, fl);
        free(raw), free(a), free(b);
    }
    if (!T) return printf("cutbox: %s\n", bad ? "FAILED" : "80 crops the same bytes: ok"), bad > 0;
    for (int fl = 0; fl < 16; fl += 8) {
        int64_t n[3]; for (int k = 0; k < 3; k++) n[k] = (int64_t)ceil(S[1][k] * (double)(T - 1)) + 2;
        const size_t N = (size_t)(n[0] * n[1] * n[2]), M = (size_t)(T * T * T); uint8_t *raw = malloc(N), *a = malloc(M); memset(raw, 77, N), memset(a, 1, M);
        double best = 1e9; for (int k = 0; k < 3; k++) { const double t = now(); cut_box(a, T, raw, n, S[1], fl); best = fmin(best, now() - t); }
        printf("%lld^3, way %d: %.0f ms, %.2f ns a voxel\n", (long long)T, fl, best * 1e3, best * 1e9 / (double)M), free(raw), free(a);
    }
}
