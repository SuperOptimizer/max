/* A tile's file, plain or packed. Plain: the phase i16 (turns x 2048), the band u8, the papyrus u8, H^3 each, one after the other (src/wsm.c). Packed (wsm tiles --pack 1): the same bytes, lossless, at a third
   of the size: "WT1", H, the sizes of three zstd streams, then the streams: the phase and the band less what their seven neighbours before them foretell (x + y + z - xy - xz - yz + xyz, by wrapping numbers),
   the phase's high bytes before its low ones, and the papyrus a bit a voxel. Readers take either: the first four bytes tell. */
#ifndef WSMTILE_H
#define WSMTILE_H
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <zstd.h>
typedef struct { char id[4]; uint32_t H, n[3]; } wt_head;
static void wt_add(uint16_t *restrict d, const uint16_t *restrict a, size_t n) { for (size_t i = 0; i < n; i++) d[i] = (uint16_t)(d[i] + a[i]); }
static void wt_sub(uint16_t *restrict d, const uint16_t *restrict a, size_t n) { for (size_t i = 0; i < n; i++) d[i] = (uint16_t)(d[i] - a[i]); }
/* v in place: H^3 numbers of 16 bits (the band's are widened, and taken back mod 256), each less its foretelling, and back: along each axis in turn */
static void wt_fold(uint16_t *v, size_t H, int back)
{
    const size_t st[3] = {1, H, H * H};
    for (int a = 0; a < 3; a++) {
        const size_t s = st[a], N = H * H * H;
        for (size_t o = 0; o < N; o += s * H) {   /* a run of H steps of s, s lines side by side */
            uint16_t *p = v + o;
            if (s == 1) {
                if (back) for (size_t i = 1; i < H; i++) p[i] = (uint16_t)(p[i] + p[i - 1]);
                else for (size_t i = H; i-- > 1;) p[i] = (uint16_t)(p[i] - p[i - 1]);
            } else if (back) for (size_t l = 1; l < H; l++) wt_add(p + l * s, p + (l - 1) * s, s);
            else for (size_t l = H; l-- > 1;) wt_sub(p + l * s, p + (l - 1) * s, s);
        }
    }
}
/* the packed file in *out (malloc), its length; 0: no memory */
static size_t wt_pack(const int16_t *q, const uint8_t *b, const uint8_t *f, size_t H, uint8_t **out)
{
    const size_t N = H * H * H, cap = sizeof(wt_head) + ZSTD_compressBound(2 * N) + ZSTD_compressBound(N) + ZSTD_compressBound(N / 8 + 1);
    uint16_t *v = malloc(2 * N);
    uint8_t *s = malloc(2 * N), *o = malloc(cap);
    wt_head h = {"WT1", (uint32_t)H, {0}};
    size_t n = sizeof h;
    ZSTD_CCtx *z = ZSTD_createCCtx();
    if (!v || !s || !o || !z) return free(v), free(s), free(o), ZSTD_freeCCtx(z), 0;
    ZSTD_CCtx_setParameter(z, ZSTD_c_compressionLevel, 1), ZSTD_CCtx_setParameter(z, ZSTD_c_checksumFlag, 1);   /* (one wrong bit would run through the rest of the tile: it is refused instead) */
    for (int k = 0; k < 3; k++) {
        size_t m = N;
        if (k == 0) {
            memcpy(v, q, 2 * N), wt_fold(v, H, 0), m = 2 * N;
            for (size_t i = 0; i < N; i++) { const uint16_t e = (uint16_t)(v[i] << 1 ^ (v[i] & 0x8000 ? 0xffff : 0)); s[i] = (uint8_t)(e >> 8), s[N + i] = (uint8_t)e; }
        } else if (k == 1) {
            for (size_t i = 0; i < N; i++) v[i] = b[i];
            wt_fold(v, H, 0);
            for (size_t i = 0; i < N; i++) s[i] = (uint8_t)v[i];
        } else {
            memset(s, 0, m = N / 8 + 1);
            for (size_t i = 0; i < N; i++) if (f[i]) s[i >> 3] |= (uint8_t)(1 << (i & 7));
        }
        const size_t c = ZSTD_compress2(z, o + n, cap - n, s, m);
        if (ZSTD_isError(c)) return free(v), free(s), free(o), ZSTD_freeCCtx(z), 0;
        h.n[k] = (uint32_t)c, n += c;
    }
    memcpy(o, &h, sizeof h), free(v), free(s), ZSTD_freeCCtx(z), *out = o;
    return n;
}
/* a tile's file into q (H^3), b, f: 0, or -1: it cannot be read, or is no whole tile of side H */
static int wt_read(const char *path, size_t H, int16_t *q, uint8_t *b, uint8_t *f)
{
    const size_t N = H * H * H;
    wt_head h;
    FILE *o = fopen(path, "rb");
    if (!o) return -1;
    if (fread(&h, 1, sizeof h, o) != sizeof h) return fclose(o), -1;
    if (memcmp(h.id, "WT1", 4) || h.H != H) {   /* (a plain tile could begin so by chance only with H too in its place) */
        rewind(o);
        const int ok = fread(q, 2, N, o) == N && fread(b, 1, N, o) == N && fread(f, 1, N, o) == N && fgetc(o) == EOF;
        return fclose(o), ok ? 0 : -1;
    }
    const size_t t = (size_t)h.n[0] + h.n[1] + h.n[2];
    uint8_t *c = t < 8 * N ? malloc(t) : nullptr, *s = malloc(2 * N);
    uint16_t *v = malloc(2 * N);
    int ok = c && s && v && fread(c, 1, t, o) == t && fgetc(o) == EOF;
    fclose(o);
    if (ok && (ok = ZSTD_decompress(s, 2 * N, c, h.n[0]) == 2 * N)) {
        for (size_t i = 0; i < N; i++) { const uint16_t z = (uint16_t)(s[i] << 8 | s[N + i]); v[i] = (uint16_t)(z >> 1 ^ (z & 1 ? 0xffff : 0)); }
        wt_fold(v, H, 1), memcpy(q, v, 2 * N);
    }
    if (ok && (ok = ZSTD_decompress(s, 2 * N, c + h.n[0], h.n[1]) == N)) {
        for (size_t i = 0; i < N; i++) v[i] = s[i];
        wt_fold(v, H, 1);
        for (size_t i = 0; i < N; i++) b[i] = (uint8_t)v[i];
    }
    if (ok && (ok = ZSTD_decompress(s, 2 * N, c + h.n[0] + h.n[1], h.n[2]) == N / 8 + 1)) for (size_t i = 0; i < N; i++) f[i] = s[i >> 3] >> (i & 7) & 1;
    free(c), free(s), free(v);
    return ok ? 0 : -1;
}
#endif
