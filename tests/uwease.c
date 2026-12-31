/* tools/uw/uwease.h against its rule written down plainly: random fields, kinds and marks on volumes of many shapes; the same bytes. With a number: the time of a volume of 128 x 1024 x N cells instead */
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include "../tools/uw/uwease.h"
static uint32_t R = 1; static uint32_t rnd(void) { return R = R * 1664525u + 1013904223u, R >> 8; }
static void plain(const eg_field *F, int32_t *w)
{
    const int64_t *D = F->D, st[3] = {D[1] * D[2], D[2], 1};
    for (int q = 0; q < EG_PASS; q++) for (int64_t z = 0; z < D[0]; z++) for (int64_t y = 0; y < D[1]; y++) for (int64_t x = 0; x < D[2]; x++) {
        const int64_t p[3] = {z, y, x}, i = z * st[0] + y * st[1] + x; if (((z + y + x) & 1) != (q & 1) || !(F->k[i] & EG_MARK) || (F->k[i] & 15) == EG_GIV || !F->fs[(z * D[1] + y) * F->fsx + x / 64]) continue;
        int64_t s = 0; int m = 0; for (int k = 0; k < 3; k++) if (p[k] && p[k] + 1 < D[k] && (F->k[i - st[k]] & 15) != EG_OUT && (F->k[i + st[k]] & 15) != EG_OUT) s += (int64_t)w[i - st[k]] + w[i + st[k]], m += 2;
        if (m) w[i] = (int32_t)(s < 0 ? -((2 * -s + m) / (2 * m)) : (2 * s + m) / (2 * m));
    }
}
static void ease(eg_field *F, bool back)   /* back: the tiles in the other order that the threads may take: line after line, or tile b of all lines first */
{
    const int64_t n = F->D[0] * F->D[1]; int64_t s = 0, c[2]; F->en = calloc((size_t)(2 * n) + 1, 8), F->el = nullptr; for (int64_t r = 0; r < n; r++) eg_row(F, r / F->D[1], r % F->D[1], c), F->en[2 * r] = s, F->en[2 * r + 1] = s + c[0], s += c[0] + c[1];
    F->en[2 * n] = s, F->el = malloc(4 * (size_t)(s + 1)); for (int64_t r = 0; r < n; r++) { eg_row(F, r / F->D[1], r % F->D[1], c); if (c[0] != F->en[2 * r + 1] - F->en[2 * r] || c[1] != F->en[2 * r + 2] - F->en[2 * r + 1]) puts("a row counted wrongly"), exit(1); }
    const int64_t A = eg_lines(F), B = eg_tiles(F); if (back) { for (int64_t b = 0; b < B; b++) for (int64_t a = 0; a < A; a++) eg_tile(F, a, b); } else for (int64_t a = 0; a < A; a++) for (int64_t b = 0; b < B; b++) eg_tile(F, a, b);
    free(F->en), free(F->el);
}
int main(int argc, char **argv)
{
    const int64_t side = argc > 1 ? atoll(argv[1]) : 0; int bad = 0; const int runs = side ? 1 : 200; int64_t eased = 0;
    for (int r = 0; r < runs; r++) {
        eg_field F = {.D = {side ? 128 : 1 + rnd() % 30, side ? 1024 : 1 + rnd() % 60, side ? side : r % 4 ? 8 * (1 + rnd() % 90) : 1 + rnd() % 700}}; const int64_t M = F.D[0] * F.D[1] * F.D[2]; F.fsx = (F.D[2] + 63) / 64; const unsigned marks = side ? 40 : rnd() % 100, outs = side ? 1 : rnd() % 30;
        int32_t *w = malloc(4 * (size_t)M), *v = malloc(4 * (size_t)M), *o = malloc(4 * (size_t)M); uint8_t *k = malloc((size_t)M), *fs = malloc((size_t)(F.D[0] * F.D[1] * F.fsx)); const int big = r % 5 ? 1 << 22 : 300000000;
        for (int64_t i = 0; i < M; i++) { const unsigned c = rnd() % 100; k[i] = (uint8_t)((c < outs ? EG_OUT : c < outs + 3 ? EG_GIV : 1 + rnd() % 4) | (rnd() % 100 < marks ? EG_MARK : 0) | (rnd() % 4 ? 0 : 32)); w[i] = (k[i] & 15) == EG_OUT ? INT32_MIN : (int32_t)((((int64_t)rnd() << 8) + rnd()) % (2 * (int64_t)big)) - big; eased += (k[i] & 31) > 16; }
        for (int64_t i = 0; i < F.D[0] * F.D[1] * F.fsx; i++) fs[i] = side || rnd() % 5; F.k = k, F.fs = fs; memcpy(v, w, 4 * (size_t)M), memcpy(o, w, 4 * (size_t)M);
        struct timespec a, b; clock_gettime(CLOCK_MONOTONIC, &a); F.w = w, ease(&F, false); clock_gettime(CLOCK_MONOTONIC, &b); if (side) printf("%.0f million cells marked, eased %d times: %.3f s on one core\n", (double)eased / 1e6, EG_PASS, (double)(b.tv_sec - a.tv_sec) + 1e-9 * (double)(b.tv_nsec - a.tv_nsec));
        plain(&F, v); if (memcmp(w, v, 4 * (size_t)M)) bad++, printf("%lld x %lld x %lld: not the rule's bytes\n", (long long)F.D[0], (long long)F.D[1], (long long)F.D[2]); F.w = o, ease(&F, true); if (memcmp(o, v, 4 * (size_t)M)) bad++, printf("%lld x %lld x %lld: another order of tiles, other bytes\n", (long long)F.D[0], (long long)F.D[1], (long long)F.D[2]);
        free(w), free(v), free(o), free(k), free(fs);
    }
    printf("uwease: %d volumes, %lld million cells marked: %s\n", runs, (long long)(eased / 1000000), bad ? "NOT the same" : "the same bytes: ok"); return bad != 0;
}
