/* a crop of P^3 bytes out of a box of a scan, stretched, mirrored and turned, by straight lines between the eight voxels round each place: 8 bits of weight along each axis. AVX2; a z plane at a time.
   raw [n0][n1][n2], n >= ceil(sc (P - 1)) + 2; sc: voxels of the box a voxel of the crop, z y x of the box, 2 at the most; fl: 1, 2, 4 mirrored along the box's z, y, x, 8 the crop's y and x swapped.
   Along z and the crop's y first, their sum cut to 16 bits, then along the crop's x, rounded: tests/cutbox.c holds it against that rule written down plainly. */
#ifndef MAX_CUTBOX_H
#define MAX_CUTBOX_H
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
typedef struct { int32_t at; int16_t w[2]; } cb_tap;                         /* from voxel at to at + 1 */
typedef struct { int32_t at[2]; __m256i pick, w; } cb_eight;                 /* the same for eight places: two loads of 8 values, which of them, their weights */
static void cb_taps(cb_tap *t, cb_eight *e, int64_t P, double sc, int back)
{
    for (int64_t i = 0; i < P; i++) { const double q = sc * (double)(back ? P - 1 - i : i), f = floor(q); const int w = (int)((q - f) * 256); t[i] = (cb_tap){(int32_t)f, {(int16_t)(256 - w), (int16_t)w}}; }
    for (int64_t i = 0; e && i + 8 <= P; i += 8, e++) {
        uint8_t p[32]; int16_t w[16];
        for (int h = 0; h < 2; h++) {
            const int32_t a = t[i + 4 * h + (back ? 3 : 0)].at; e->at[h] = a;
            for (int k = 0; k < 4; k++) { const cb_tap *q = &t[i + 4 * h + k]; for (int b = 0; b < 4; b++) p[16 * h + 4 * k + b] = (uint8_t)(2 * (q->at - a) + b); w[2 * (4 * h + k)] = q->w[0], w[2 * (4 * h + k) + 1] = q->w[1]; }
        }
        e->pick = _mm256_loadu_si256((const __m256i *)p), e->w = _mm256_loadu_si256((const __m256i *)w);
    }
}
/* o[i] = a[i] w0 + b[i] w1 - 32768, as 16 bits (at most 255 x 256) */
static void cb_two(int16_t *o, const uint8_t *a, const uint8_t *b, const int16_t w[2], int64_t n)
{
    const __m256i u = _mm256_set1_epi16(w[0]), v = _mm256_set1_epi16(w[1]), h = _mm256_set1_epi16(-32768); int64_t i = 0;
    for (; i + 16 <= n; i += 16) _mm256_storeu_si256((__m256i *)(o + i), _mm256_xor_si256(h, _mm256_add_epi16(_mm256_mullo_epi16(u, _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(a + i)))), _mm256_mullo_epi16(v, _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(b + i)))))));
    for (; i < n; i++) o[i] = (int16_t)(a[i] * w[0] + b[i] * w[1] - 32768);
}
/* a w0 + b w1 of 16-bit values (less 32768), in 32 bits, two halves in the order of unpack */
#define CB_MIX(lo, hi, a, b, w) const __m256i lo = _mm256_madd_epi16(_mm256_unpacklo_epi16(a, b), w), hi = _mm256_madd_epi16(_mm256_unpackhi_epi16(a, b), w)
static __m256i cb_along(const int16_t *s, const cb_eight *e)   /* eight places along a line */
{
    return _mm256_madd_epi16(_mm256_shuffle_epi8(_mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128((const __m128i *)(s + e->at[0]))), _mm_loadu_si128((const __m128i *)(s + e->at[1])), 1), e->pick), e->w);
}
static void cb_turn(uint8_t *d, const uint8_t *s, int64_t P)   /* P x P bytes, P a multiple of 16: rows to columns */
{
    for (int64_t y = 0; y < P; y += 16) for (int64_t x = 0; x < P; x += 16) {
        __m128i a[16], b[16];
        for (int i = 0; i < 16; i++) a[i] = _mm_loadu_si128((const __m128i *)(s + (y + i) * P + x));
        for (int k = 0; k < 4; k++) { for (int i = 0; i < 8; i++) b[2 * i] = _mm_unpacklo_epi8(a[i], a[i + 8]), b[2 * i + 1] = _mm_unpackhi_epi8(a[i], a[i + 8]); for (int i = 0; i < 16; i++) a[i] = b[i]; }
        for (int i = 0; i < 16; i++) _mm_storeu_si128((__m128i *)(d + (x + i) * P + y), a[i]);
    }
}
static void cut_box(uint8_t *d, int64_t P, const uint8_t *raw, const int64_t n[3], const double sc[3], int fl)   /* P a multiple of 16 */
{
    const int sw = fl >> 3 & 1; const int64_t N1 = n[1], N2 = n[2], W = (N2 > P ? N2 : P) + 32;
    cb_tap *t = malloc(3 * (size_t)P * sizeof *t), *tz = t, *ty = t + P, *tx = t + 2 * P; cb_eight *e = aligned_alloc(32, (size_t)(P / 8) * sizeof *e);
    int16_t *l = malloc(2 * (size_t)W * (size_t)(sw ? N1 + 1 : 3)); uint8_t *turn = sw ? malloc((size_t)(P * P)) : nullptr;
    if (!t || !e || !l || (sw && !turn) || !(sc[0] <= 2 && sc[1] <= 2 && sc[2] <= 2)) abort();
    cb_taps(tz, nullptr, P, sc[0], fl & 1), cb_taps(ty, nullptr, P, sc[1], fl >> 1 & 1), cb_taps(tx, e, P, sc[2], fl >> 2 & 1);   /* (by the box's axes) */
    const __m256i r8 = _mm256_set1_epi32(32768 + (32768 << 8));
    for (int64_t z = 0; z < P; z++) {
        const uint8_t *p0 = raw + tz[z].at * N1 * N2, *p1 = p0 + N1 * N2; uint8_t *o = d + z * P * P; const __m256i wz = _mm256_set1_epi32((int)((uint32_t)(uint16_t)tz[z].w[0] | (uint32_t)tz[z].w[1] << 16));
        if (!sw) for (int64_t y = 0; y < P; y++) {
            int16_t *a = l, *b = l + W, *c = l + 2 * W; const int64_t q = ty[y].at * N2;
            cb_two(a, p0 + q, p0 + q + N2, ty[y].w, N2), cb_two(b, p1 + q, p1 + q + N2, ty[y].w, N2);
            for (int64_t x = 0; x < N2; x += 16) { const __m256i u = _mm256_loadu_si256((const __m256i *)(a + x)), v = _mm256_loadu_si256((const __m256i *)(b + x)); CB_MIX(lo, hi, u, v, wz); _mm256_storeu_si256((__m256i *)(c + x), _mm256_packs_epi32(_mm256_srai_epi32(lo, 8), _mm256_srai_epi32(hi, 8))); }
            for (int64_t x = 0; x < P; x += 16) {
                const __m256i u = _mm256_srli_epi32(_mm256_add_epi32(cb_along(c, &e[x / 8]), r8), 16), v = _mm256_srli_epi32(_mm256_add_epi32(cb_along(c, &e[x / 8 + 1]), r8), 16), s = _mm256_permute4x64_epi64(_mm256_packus_epi32(u, v), 0xd8);
                _mm_storeu_si128((__m128i *)(o + y * P + x), _mm_packus_epi16(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1)));
            }
        } else {   /* the box's x runs along the crop's y: its lines first, brought to the crop's P places, then between them, then rows to columns */
            int16_t *c = l + N1 * W;
            for (int64_t y = 0; y < N1; y++) {
                cb_two(c, p0 + y * N2, p1 + y * N2, tz[z].w, N2);
                for (int64_t x = 0; x < P; x += 16) _mm256_storeu_si256((__m256i *)(l + y * W + x), _mm256_permute4x64_epi64(_mm256_packs_epi32(_mm256_srai_epi32(cb_along(c, &e[x / 8]), 8), _mm256_srai_epi32(cb_along(c, &e[x / 8 + 1]), 8)), 0xd8));
            }
            for (int64_t y = 0; y < P; y++) {
                const int16_t *a = l + ty[y].at * W, *b = a + W; const __m256i w = _mm256_set1_epi32((int)((uint32_t)(uint16_t)ty[y].w[0] | (uint32_t)ty[y].w[1] << 16));
                for (int64_t x = 0; x < P; x += 16) { const __m256i u = _mm256_loadu_si256((const __m256i *)(a + x)), v = _mm256_loadu_si256((const __m256i *)(b + x)); CB_MIX(lo, hi, u, v, w); const __m256i s = _mm256_packus_epi32(_mm256_srli_epi32(_mm256_add_epi32(lo, r8), 16), _mm256_srli_epi32(_mm256_add_epi32(hi, r8), 16)); _mm_storeu_si128((__m128i *)(turn + y * P + x), _mm_packus_epi16(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1))); }
            }
            cb_turn(o, turn, P);
        }
    }
    free(t), free(e), free(l), free(turn);
}
#endif
