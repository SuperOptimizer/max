/* windzarr.c (sh tests/windzarr.sh): src/windzarr.h on a group: boxes and chunks of 64^3 against chunks of 128^3, by four threads that ask in any order; then what a damaged group is answered.  windzarrtest GROUP [N] */
#include <pthread.h>
#include "../src/windzarr.h"
static wz V; static int N = 40, T; static _Atomic int64_t BAD, IN;
static uint64_t rn(uint64_t *s) { uint64_t z = *s += 0x9e3779b97f4a7c15ull; z = (z ^ z >> 30) * 0xbf58476d1ce4e5b9ull; z = (z ^ z >> 27) * 0x94d049bb133111ebull; return z ^ z >> 31; }
static void *look(void *a)
{
    uint64_t s = (uint64_t)(uintptr_t)a + 7; const size_t m = 100 * 90 * 170;
    int32_t *w = malloc(4 * m), *W = malloc(4 * WZ_V), *h = malloc(4 * 64 * 64 * 64); uint8_t *k = malloc(m), *K = malloc(WZ_V), *q = malloc(64 * 64 * 64), *k2 = malloc(m);
    for (int t = 0; t < N; t++) {
        int64_t lo[3]; const int64_t n[3] = {100, 90, 170};
        for (int i = 0; i < 3; i++) lo[i] = (int64_t)(rn(&s) % (uint64_t)(V.n[i] + 200)) - 100;
        if (wz_box(&V, lo, n, w, k) != 1 || wz_box(&V, lo, n, nullptr, k2) != 1 || memcmp(k, k2, m)) BAD += 1;
        for (int64_t cz = (lo[0] + 128) / 128 - 1; cz * 128 < lo[0] + n[0]; cz++) for (int64_t cy = (lo[1] + 128) / 128 - 1; cy * 128 < lo[1] + n[1]; cy++) for (int64_t cx = (lo[2] + 128) / 128 - 1; cx * 128 < lo[2] + n[2]; cx++) {
            const int r = wz_chunk(&V, cz, cy, cx, 128, W, K);
            for (int64_t z = 0; z < 128; z++) for (int64_t y = 0; y < 128; y++) for (int64_t x = 0; x < 128; x++) {
                const int64_t p[3] = {cz * 128 + z - lo[0], cy * 128 + y - lo[1], cx * 128 + x - lo[2]}; if (p[0] < 0 || p[1] < 0 || p[2] < 0 || p[0] >= n[0] || p[1] >= n[1] || p[2] >= n[2]) continue;
                const int64_t d = (p[0] * n[1] + p[1]) * n[2] + p[2], o = (z * 128 + y) * 128 + x;
                BAD += k[d] != (r == 1 ? K[o] : 5) || w[d] != (r == 1 ? W[o] : 0), IN += r == 1;
            }
            for (int64_t i = 0; i < 8; i++) {
                const int64_t c[3] = {i >> 2, i >> 1 & 1, i & 1}; const int e = wz_chunk(&V, 2 * cz + c[0], 2 * cy + c[1], 2 * cx + c[2], 64, h, q); int in = 0;
                for (int64_t z = 0; z < 64; z++) for (int64_t y = 0; y < 64; y++) for (int64_t x = 0; x < 64; x++) { const int64_t o = ((c[0] * 64 + z) * 128 + c[1] * 64 + y) * 128 + c[2] * 64 + x, d = (z * 64 + y) * 64 + x; in |= r == 1 && K[o] != 5; if (e == 1) BAD += h[d] != W[o] || q[d] != K[o]; }
                BAD += e != in;
            }
        }
    }
    return wz_free(), free(w), free(W), free(h), free(k), free(K), free(q), free(k2), nullptr;
}
int main(int c, char **v)
{
    if (c < 2) return 1;
    const char *bad = wz_open(v[1], &V); if (bad) return printf("%s\n", bad), 2;
    if (c > 2) N = atoi(v[2]);
    pthread_t t[4]; for (; T < 4; T++) pthread_create(&t[T], nullptr, look, (void *)(uintptr_t)T); while (T) pthread_join(t[--T], nullptr);
    printf("%lld cells looked at, %lld wrong\n", (long long)IN, (long long)BAD); wz_close(&V);
    return BAD || !IN ? 3 : 0;
}
