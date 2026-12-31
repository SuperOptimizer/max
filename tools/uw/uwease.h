/* uwease.h: the easing of uw fill. Marked cells take the mean of their neighbours along the axes on which both lie in the scroll, rounded, halves away from 0; first those of one colour ((z + y + x) even), then those of the other,
   EG_PASS passes in all. They are listed first, row by row and colour by colour, eight cells looked at at once; neither marks nor kinds change meanwhile. Then tile by tile (EG_Z planes, EG_Y rows), each pass one plane and one row further
   back, so that a cell finds its neighbours just as pass after pass over the whole would leave them, and a tile stays in the cache. tests/uwease.c holds it against the rule written down plainly.
   Tried on a real scroll and left out: easing eight cells at a time. Marked cells lie some three to an eighth of a row, half of them of a colour, and one after the other from the list they take half the time. */
#pragma once
#include <immintrin.h>
#include <stdint.h>
#include <string.h>
enum { EG_PASS = 8, EG_Z = 4, EG_Y = 32, EG_OUT = 5, EG_GIV = 8, EG_MARK = 16 };   /* kinds: outside the scroll; given, which stays; the mark */
typedef struct { int64_t D[3]; int32_t *w; const uint8_t *k, *fs; int64_t fsx; int64_t *en; uint32_t *el; } eg_field;   /* fs: a byte for every 64 cells of a row in which something is marked; en: where in el each row's cells of either colour begin; el: where in the row << 3 | along which axes both neighbours lie in the scroll */
static inline unsigned eg_is(const uint8_t *k, int64_t n, uint8_t kind) { uint8_t t[8]; if (n < 8) memset(t, EG_OUT, 8), memcpy(t, k, (size_t)n), k = t; return (unsigned)_mm_movemask_epi8(_mm_cmpeq_epi8(_mm_and_si128(_mm_loadl_epi64((const __m128i *)k), _mm_set1_epi8(15)), _mm_set1_epi8((char)kind))) & 255; }
/* a row's marked cells: n by colour; el null: counted only, else written from el[en[row]] on */
static inline void eg_row(const eg_field *F, int64_t z, int64_t y, int64_t n[2])
{
    const int64_t X = F->D[2], P = F->D[1] * X, r = z * F->D[1] + y; const uint8_t *k = F->k + r * X, *fs = F->fs + r * F->fsx; const unsigned even = (z + y) & 1 ? 0xaa : 0x55; uint32_t *l[2] = {F->el ? F->el + F->en[2 * r] : nullptr, F->el ? F->el + F->en[2 * r + 1] : nullptr}; n[0] = n[1] = 0;
    for (int64_t s = 0; s < F->fsx; s++) if (fs[s]) for (int64_t x = s * 64; x < s * 64 + 64 && x < X; x += 8) {
        const int64_t m = X - x < 8 ? X - x : 8; uint64_t q = 0; memcpy(&q, k + x, (size_t)m); if (!(q & 0x1010101010101010ull)) continue;
        const unsigned on = (unsigned)_mm_movemask_epi8(_mm_slli_epi16(_mm_and_si128(_mm_cvtsi64_si128((long long)q), _mm_set1_epi8(EG_MARK)), 3)) & ~eg_is(k + x, m, EG_GIV) & 255; if (!on) continue; if (!F->el) { n[0] += __builtin_popcount(on & even), n[1] += __builtin_popcount(on & ~even); continue; }
        const unsigned u = eg_is(k + x, m, EG_OUT), lo = u << 1 | (x ? (k[x - 1] & 15) == EG_OUT : 1u), hi = u >> 1 | (x + 8 < X ? (unsigned)((k[x + 8] & 15) == EG_OUT) << 7 : 1u << (m - 1)); unsigned a = 0, b = 0; const unsigned c = ~(lo | hi);
        if (z && z + 1 < F->D[0]) a = ~(eg_is(k + x - P, m, EG_OUT) | eg_is(k + x + P, m, EG_OUT)); if (y && y + 1 < F->D[1]) b = ~(eg_is(k + x - X, m, EG_OUT) | eg_is(k + x + X, m, EG_OUT));
        for (int o = 0; o < 2; o++) for (unsigned g = on & (o ? ~even : even); g; g &= g - 1) { const int i = __builtin_ctz(g); l[o][n[o]++] = (uint32_t)(x + i) << 3 | (a >> i & 1) | (b >> i & 1) << 1 | (c >> i & 1) << 2; }
    }
}
static inline int64_t eg_lines(const eg_field *F) { return (F->D[0] + EG_PASS - 1 + EG_Z - 1) / EG_Z; }   /* lines of tiles, and tiles in a line */
static inline int64_t eg_tiles(const eg_field *F) { return (F->D[1] + EG_PASS - 1 + EG_Y - 1) / EG_Y; }
/* tile b of line a: after tile b of line a - 1 and tile b - 1 of its own */
static inline void eg_tile(const eg_field *F, int64_t a, int64_t b)
{
    const int64_t X = F->D[2], P = F->D[1] * X;
    for (int q = 0; q < EG_PASS; q++) for (int64_t z = a * EG_Z - q; z < (a + 1) * EG_Z - q; z++) if (z >= 0 && z < F->D[0]) for (int64_t y = b * EG_Y - q; y < (b + 1) * EG_Y - q; y++) if (y >= 0 && y < F->D[1]) {
        const int64_t r = z * F->D[1] + y, *e = F->en + 2 * r + (q & 1); int32_t *w = F->w + r * X;
        for (const uint32_t *l = F->el + e[0], *end = F->el + e[1]; l < end; l++) {   /* (at the rim along the rim) */
            const int64_t i = *l >> 3; const uint32_t o = *l & 7; int64_t s = 0; if (o == 7) { s = (int64_t)w[i - P] + w[i + P] + w[i - X] + w[i + X] + w[i - 1] + w[i + 1]; w[i] = (int32_t)(s < 0 ? (2 * s - 6) / 12 : (2 * s + 6) / 12); continue; }
            int m = 0; if (o & 1) s += (int64_t)w[i - P] + w[i + P], m += 2; if (o & 2) s += (int64_t)w[i - X] + w[i + X], m += 2; if (o & 4) s += (int64_t)w[i - 1] + w[i + 1], m += 2; if (m) w[i] = (int32_t)(s < 0 ? (2 * s - m) / (2 * m) : (2 * s + m) / (2 * m));
        }
    }
}
