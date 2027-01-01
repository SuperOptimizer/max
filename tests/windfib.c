/* windfib.c: on a made crop (leaning sheets, level stripes at the written face, upright ones behind) the two layers are told right, whichever way the turns count.
   windfib.c DIR N...: crops of `wind96 dry` (crop-N.u8, .f32, .w8): how well the scan tells the level layer at the written face from the upright one behind it, by how far along the sheet it is added up */
#include <stdio.h>
#include <time.h>
#include "../src/windfib.h"
static void rd(const char *d, int i, const char *x, void *p, size_t n) { char s[1200]; snprintf(s, sizeof s, "%s/crop-%d.%s", d, i, x); FILE *f = fopen(s, "rb"); if (!f || fread(p, 1, n, f) != n) { fprintf(stderr, "cannot read %s\n", s); exit(1); } fclose(f); }
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec; }
static int made(int sense)
{
    const int64_t P = 128, Q = P / 4, N = Q * Q * Q; uint8_t *ct = wf_m((size_t)(P * P * P)), *w = wf_m((size_t)N), *a = wf_m((size_t)N); float *f = wf_m(4 * (size_t)N); wf_room m = {};
    const double T = 20, s = .25; double e[2] = {}; int64_t n[2] = {};   /* voxels a turn; how much the sheets lean */
#define TURN(z, y, x) (((y) + s * (z) + .1 * (x)) / T)
    for (int64_t z = 0; z < P; z++) for (int64_t y = 0; y < P; y++) for (int64_t x = 0; x < P; x++) { const double t = TURN(z + .5, y + .5, x + .5), d = (t - floor(t)) * T; ct[(z * P + y) * P + x] = (uint8_t)(d < 8 ? 130 + 50 * sin(2 * M_PI * (double)z / 7) : d < 16 ? 130 + 50 * sin(2 * M_PI * (double)x / 7) : 40); }
    for (int64_t z = 0; z < Q; z++) for (int64_t y = 0; y < Q; y++) for (int64_t x = 0; x < Q; x++) { const int64_t i = (z * Q + y) * Q + x; const double t = TURN(4 * z + 2, 4 * y + 2, 4 * x + 2), d = (t - floor(t)) * T; f[i] = (float)(sense * t), w[i] = d < 16 ? 100 : 1; }
    wf_layers(a, ct, f, w, P, 2, &m);
    for (int64_t z = 0; z < Q; z++) for (int64_t y = 0; y < Q; y++) for (int64_t x = 0; x < Q; x++) { const int64_t i = (z * Q + y) * Q + x; const double t = TURN(4 * z + 2, 4 * y + 2, 4 * x + 2), d = (t - floor(t)) * T; const int k = d > 2.5 && d < 5.5 ? 0 : d > 10.5 && d < 13.5 ? 1 : -1; if (k >= 0 && a[i]) e[k] += a[i], n[k]++; if (a[i] && w[i] != 100) return printf("windfib: an answer where nothing is asked\n"), 1; }
    e[0] /= (double)n[0], e[1] /= (double)n[1]; printf("windfib: sense %+d: level layer %.0f of 255 (%lld cells), upright layer %.0f (%lld)\n", sense, e[0], (long long)n[0], e[1], (long long)n[1]);
    return n[0] < 500 || n[1] < 500 || e[0] < 200 || e[1] > 55;
}
int main(int argc, char **argv)
{
    if (argc < 2) return made(1) + made(-1);
    const int64_t P = 512, Q = P / 4, N = Q * Q * Q; uint8_t *ct = wf_m((size_t)(P * P * P)), *w = wf_m((size_t)N), *a = wf_m((size_t)N); float *f = wf_m(4 * (size_t)N); wf_room m = {};
    for (int c = 2; c < argc; c++) {
        const int i = atoi(argv[c]); rd(argv[1], i, "u8", ct, (size_t)(P * P * P)), rd(argv[1], i, "f32", f, 4 * (size_t)N), rd(argv[1], i, "w8", w, (size_t)N);
        for (int R = 0; R < 6; R++) {
            const double t = now(); wf_layers(a, ct, f, w, P, R, &m); const double e = now() - t;
            int64_t h[2][256] = {}, n = 0, b[16] = {}; double s[16] = {};
            for (int64_t k = 0; k < N; k++) if (a[k]) {
                const float l = sqrtf(m.n[4 * k] * m.n[4 * k] + m.n[4 * k + 1] * m.n[4 * k + 1] + m.n[4 * k + 2] * m.n[4 * k + 2]); float u = f[k] - floorf(f[k]); if (u > .85f) u -= 1;
                const float d = 4 * u / (l + 1e-9f); n++; const int q = (int)floorf(d + 2.5f); if (q >= 0 && q < 16) b[q]++, s[q] += a[k];   /* d: voxels behind the written face */
                if (d >= -1 && d < 1.5f) h[0][a[k]]++; else if (d >= 4 && d < 6.5f) h[1][a[k]]++;
            }
            double lo = 0, A = 0, n0 = 0, n1 = 0; for (int g = 0; g < 256; g++) n0 += (double)h[0][g], n1 += (double)h[1][g]; for (int g = 0; g < 256; g++) A += (double)h[0][g] * (lo + .5 * (double)h[1][g]), lo += (double)h[1][g];
            printf("crop %d, %d cells along the sheet: %.1f s, %.0f k cells; face and back told apart %.3f; by depth -2 .. 12:", i, R, e, (double)n / 1e3, A / (n0 * n1 + 1)); for (int q = 0; q < 15; q++) printf(" %.0f", b[q] ? 100 * (s[q] / (double)b[q] - 1) / 254 : 0); printf("\n"), fflush(stdout);
        }
    }
    return 0;
}
