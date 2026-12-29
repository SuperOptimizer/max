/* crop_holes: a line of zeros and one touching nothing big become 1; a cube of 6^3 and a slab at the end stay. Then random boxes against the definition, voxel by voxel; and crop_resample's short way (whole voxels,
   unturned) against its general one */
#include <stdio.h>
#include "../src/crop.h"
static uint64_t R = 88172645463325252ull;
static uint64_t rnd(void) { return R ^= R << 13, R ^= R >> 7, R ^= R << 17, R; }
/* is the zero at z, y, x under a window of 5^3 zeros? (What lies outside the box counts as zero, but a window's middle lies inside) */
static int noscan(const uint8_t *c, const int64_t m[3], int64_t z, int64_t y, int64_t x)
{
    for (int64_t i = 0; i < 125; i++) {
        const int64_t w[3] = {z + i / 25 - 2, y + i / 5 % 5 - 2, x + i % 5 - 2};
        int all = 1;
        for (int d = 0; d < 3; d++) all &= w[d] >= 0 && w[d] < m[d];
        for (int64_t k = 0; k < 125 && all; k++) {
            const int64_t a = w[0] + k / 25 - 2, b = w[1] + k / 5 % 5 - 2, e = w[2] + k % 5 - 2;
            if (a >= 0 && b >= 0 && e >= 0 && a < m[0] && b < m[1] && e < m[2] && c[(a * m[1] + b) * m[2] + e]) all = 0;
        }
        if (all) return 1;
    }
    return 0;
}
int main(void)
{
    int64_t m[3] = {40, 41, 42}, bad = 0, sum = 0;
    static uint8_t c[40 * 41 * 42], o[1 << 18], p[1 << 18];
    memset(c, 9, sizeof c);
#define A(z, y, x) c[((z) * 41 + (y)) * 42 + (x)]
    for (int i = 5; i < 35; i++) A(i, 20, 20) = 0;
    for (int z = 10; z < 16; z++) for (int y = 5; y < 11; y++) for (int x = 5; x < 11; x++) A(z, y, x) = 0;
    A(12, 8, 11) = 0;
    for (int z = 0; z < 40; z++) for (int y = 0; y < 41; y++) for (int x = 36; x < 42; x++) A(z, y, x) = 0;
    int64_t n = crop_holes(c, m), z = 0;
    for (size_t i = 0; i < sizeof c; i++) z += !c[i];
    printf("%lld changed, %lld left (31, %d)\n", (long long)n, (long long)z, 216 + 40 * 41 * 6);
    if (n != 31 || z != 216 + 40 * 41 * 6) return 1;
    for (int t = 0; t < 300; t++) {
        for (int d = 0; d < 3; d++) m[d] = 1 + (int64_t)(rnd() % (d < 2 ? 14 : t % 4 ? 20 : 150));
        const int64_t V = m[0] * m[1] * m[2];
        uint8_t *a = malloc((size_t)V), *b = malloc((size_t)V);
        for (int64_t i = 0; i < V; i++) a[i] = rnd() % 256 < (uint64_t[]){0, 10, 120, 250}[t % 4] ? 0 : 7;
        for (int q = 0; q < t % 5; q++) {   /* blocks of zeros */
            int64_t l[3], h[3];
            for (int d = 0; d < 3; d++) l[d] = (int64_t)(rnd() % (uint64_t)m[d]), h[d] = l[d] + 3 + (int64_t)(rnd() % 7), h[d] = h[d] > m[d] ? m[d] : h[d];
            for (int64_t i = l[0]; i < h[0]; i++) for (int64_t j = l[1]; j < h[1]; j++) memset(a + (i * m[1] + j) * m[2] + l[2], 0, (size_t)(h[2] - l[2]));
        }
        memcpy(b, a, (size_t)V), sum += crop_holes(b, m);
        for (int64_t i = 0; i < V; i++) bad += b[i] != (a[i] || noscan(a, m, i / (m[1] * m[2]), i / m[2] % m[1], i % m[2]) ? a[i] : 1);
        free(a), free(b);
    }
    printf("%lld zeros changed in 300 random boxes, %lld voxels not as defined\n", (long long)sum, (long long)bad);
    for (int t = 0; t < 200; t++) {   /* the general way: the same place, and a scale so little over 1 that no voxel moves */
        const int64_t P = 16 + (int64_t)(rnd() % 40), N[3] = {20 + (int64_t)(rnd() % 80), 20 + (int64_t)(rnd() % 80), 20 + (int64_t)(rnd() % 80)};
        double at[3];
        int64_t lo[3], q[3], h[2][256];
        for (int d = 0; d < 3; d++) at[d] = (double)(int64_t)(rnd() % (uint64_t)N[d]) - 12;
        const int64_t V = crop_box(at, 1, P, N, lo, q);
        if (V <= 0) continue;
        uint8_t *a = malloc((size_t)V);
        for (int64_t i = 0; i < V; i++) a[i] = (uint8_t)rnd();
        crop_resample(a, nullptr, lo, q, at, 1, (int[]){0, 1, 2}, 0, P, o, nullptr, h[0]), crop_resample(a, nullptr, lo, q, at, 1 + 1e-9, (int[]){0, 1, 2}, 0, P, p, nullptr, h[1]);
        bad += memcmp(o, p, (size_t)(P * P * P)) || memcmp(h[0], h[1], sizeof h[0]);
        free(a);
    }
    printf("%lld wrong in all\n", (long long)bad);
    return bad != 0;
}
