/* windzarr.h: reads a dense winding volume that lies as a zarr v3 group of two arrays on one grid (src/windzarr.c writes it). A cell is 2 voxels of the scan, counted from its first voxel:
     winding  int32: turns from the centre line outwards x 256, exact (volcomp, mode "predict"); 0 where the kind is 5
     kinds    uint8: kind in the lowest three bits, marks above them (volcomp, mode "labels"); 5: outside the scroll, no winding
   both in chunks of 128^3, shards of 1024^3 with their index at the end. A chunk that is in neither lies wholly outside.
     wz_open(DIR, &v)               null, or what is wrong; wz_close(&v)
     wz_chunk(&v, z, y, x, s, w, k) the chunk z, y, x of s^3 cells, s 64 or 128; w may be null. 1: read; 0: wholly outside (w and k are left as they were); -1: broken
     wz_box(&v, lo, n, w, k)        n cells from lo on, over the edges too: w 0 and k 5 outside; w may be null. 1, or -1: broken
   wz_chunk and wz_box may be called from many threads at once. Each thread keeps the last chunk of 128^3 it decoded (some 12 MB, until it calls wz_free()): eight of 64^3 out of the same one, asked for in a row, cost one. */
#ifndef WINDZARR_H
#define WINDZARR_H
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../tools/uw/volcomp.h"
#if VOLCOMP_FORMAT_REVISION < 6
#error "windzarr.h needs volcomp 1.5.0: an older volcomp.h was included before it"
#endif
enum { WZ_C = 128, WZ_V = WZ_C * WZ_C * WZ_C, WZ_E = VOLCOMP_TYPED_ENCODE_BOUND };
typedef struct { int64_t n[3], g[3], s, id; uint64_t *ix[2]; char dir[600]; } wz;   /* n: cells; g: shards; s: a shard's side; ix: of every chunk of every shard where it lies and its bytes, all ones: not there */
static const char *const wz_name[2] = {"winding", "kinds"};
static uint32_t wz_crc(const uint8_t *b, size_t n)   /* crc32c, as zarr's */
{
    uint32_t c = 0xFFFFFFFFu;
    for (size_t i = 0; i < n; i++) { c ^= b[i]; for (int k = 0; k < 8; k++) c = c >> 1 ^ (c & 1 ? 0x82F63B78u : 0); }
    return c ^ 0xFFFFFFFFu;
}
static void wz_path(const wz *v, int a, int64_t sh, char *p, size_t n) { snprintf(p, n, "%s/%s/c/%lld/%lld/%lld", v->dir, wz_name[a], (long long)(sh / (v->g[1] * v->g[2])), (long long)(sh / v->g[2] % v->g[1]), (long long)(sh % v->g[2])); }
static void wz_close(wz *v) { free(v->ix[0]), free(v->ix[1]), v->ix[0] = v->ix[1] = nullptr; }
static const char *wz_open(const char *dir, wz *v)
{
    static _Atomic int64_t ids;
    char p[800], j[2][4096]; long long q[3], t[3], c[3];
    memset(v, 0, sizeof *v);
    if ((size_t)snprintf(v->dir, sizeof v->dir, "%s", dir) >= sizeof v->dir) return "its name is too long";
    for (int a = 0; a < 2; a++) {
        snprintf(p, sizeof p, "%s/%s/zarr.json", dir, wz_name[a]);
        FILE *f = fopen(p, "rb"); if (!f) return "no winding/zarr.json or kinds/zarr.json";
        j[a][fread(j[a], 1, sizeof j[a] - 1, f)] = 0, fclose(f);
        const char *s = strstr(j[a], "\"shape\""), *o = strstr(j[a], "\"chunk_shape\""), *i = o ? strstr(o + 1, "\"chunk_shape\"") : nullptr;
        if (!s || !i || !(s = strchr(s, '[')) || !(o = strchr(o, '[')) || !(i = strchr(i, '[')) || sscanf(s, "[%lld ,%lld ,%lld", q, q + 1, q + 2) != 3 || sscanf(o, "[%lld ,%lld ,%lld", t, t + 1, t + 2) != 3 || sscanf(i, "[%lld ,%lld ,%lld", c, c + 1, c + 2) != 3
            || !strstr(j[a], "sharding_indexed") || !strstr(j[a], "\"volcomp\"") || !strstr(j[a], "\"end\"") || !strstr(j[a], a ? "\"uint8\"" : "\"int32\"")) return "a zarr.json that is not a winding volume's";
        for (int k = 0; k < 3; k++) {
            if (q[k] < 1 || q[k] > 1 << 20 || t[k] != t[0] || t[k] < WZ_C || t[k] > 8192 || t[k] % WZ_C || c[k] != WZ_C || (a && (v->n[k] != q[k] || v->s != t[0]))) return "chunks other than 128^3, or two arrays of different grids";
            v->n[k] = q[k];
        }
        v->s = t[0];
    }
    for (int k = 0; k < 3; k++) v->g[k] = (v->n[k] + v->s - 1) / v->s;
    const int64_t m = v->g[0] * v->g[1] * v->g[2], b = v->s / WZ_C; const size_t xn = (size_t)(b * b * b) * 16;
    const char *bad = nullptr;
    for (int a = 0; a < 2 && !bad; a++) {
        if (!(v->ix[a] = malloc((size_t)m * xn + 4))) { bad = "out of memory"; break; }
        for (int64_t i = 0; i < m && !bad; i++) {
            uint8_t *x = (uint8_t *)v->ix[a] + (size_t)i * xn, r[4]; uint32_t crc;
            wz_path(v, a, i, p, sizeof p);
            FILE *f = fopen(p, "rb"); if (!f) { memset(x, 255, xn); continue; }
            if (fseeko(f, -(int64_t)xn - 4, SEEK_END) || fread(x, 1, xn, f) != xn || fread(r, 1, 4, f) != 4 || (memcpy(&crc, r, 4), crc != wz_crc(x, xn))) bad = "a shard is cut short, or its index is damaged";
            fclose(f);
        }
    }
    for (int64_t i = 0; !bad && i < m * b * b * b; i++) if ((v->ix[0][2 * i] == UINT64_MAX) != (v->ix[1][2 * i] == UINT64_MAX)) bad = "a chunk is in one of the two arrays only: a shard is missing";
    if (bad) wz_close(v);
    v->id = ++ids;
    return bad;
}
typedef struct { int64_t id, c, w; int32_t *W; uint8_t *K, *e; } wz_last;
static _Thread_local wz_last wz_mine;
[[maybe_unused]] static void wz_free(void) { free(wz_mine.W), free(wz_mine.K), free(wz_mine.e), wz_mine = (wz_last){0}; }
static int wz_load(const wz *v, int a, int64_t sh, int64_t in, wz_last *t)
{
    const int64_t b = v->s / WZ_C; const uint64_t *x = v->ix[a] + 2 * (sh * b * b * b + in);
    char p[800]; wz_path(v, a, sh, p, sizeof p);
    if (x[1] > WZ_E || x[0] > INT64_MAX) return 0;
    FILE *f = fopen(p, "rb"); if (!f) return 0;
    const int ok = !fseeko(f, (int64_t)x[0], SEEK_SET) && fread(t->e, 1, (size_t)x[1], f) == (size_t)x[1];
    fclose(f);
    return ok && !(a ? volcomp_decode(t->e, (size_t)x[1], t->K, WZ_V) : volcomp_decode_typed(t->e, (size_t)x[1], t->W, 4 * (size_t)WZ_V, VOLCOMP_DTYPE_I32));
}
static int wz_get(const wz *v, int64_t z, int64_t y, int64_t x, int win, const wz_last **out)   /* the chunk of 128^3, decoded: as wz_chunk */
{
    wz_last *t = &wz_mine;
    const int64_t b = v->s / WZ_C;
    if (z < 0 || y < 0 || x < 0 || z >= v->g[0] * b || y >= v->g[1] * b || x >= v->g[2] * b) return 0;
    const int64_t sh = (z / b * v->g[1] + y / b) * v->g[2] + x / b, in = (z % b * b + y % b) * b + x % b, c = sh * b * b * b + in;
    if (v->ix[1][2 * c] == UINT64_MAX) return 0;
    if (!t->e) { t->W = malloc(4 * (size_t)WZ_V), t->K = malloc(WZ_V), t->e = malloc(WZ_E); if (!t->W || !t->K || !t->e) { wz_free(); return -1; } }
    if (t->id != v->id || t->c != c) { t->id = 0; if (!wz_load(v, 1, sh, in, t)) return -1; t->id = v->id, t->c = c, t->w = 0; }
    if (win && !t->w) { if (!wz_load(v, 0, sh, in, t)) return -1; t->w = 1; }
    *out = t;
    return 1;
}
[[maybe_unused]] static int wz_chunk(const wz *v, int64_t z, int64_t y, int64_t x, int s, int32_t *w, uint8_t *k)
{
    const wz_last *t; const int m = WZ_C / s; int in = 0;
    if (z < 0 || y < 0 || x < 0) return 0;
    const int r = wz_get(v, z / m, y / m, x / m, w != nullptr, &t); if (r < 1) return r;
    const int64_t o = ((z % m * WZ_C + y % m) * WZ_C + x % m) * s;
    for (int64_t i = 0; i < s; i++) for (int64_t j = 0; j < s; j++) { const uint8_t *q = t->K + o + (i * WZ_C + j) * WZ_C; for (int64_t h = 0; h < s; h++) in |= q[h] != 5; }
    if (!in) return 0;
    for (int64_t i = 0; i < s; i++) for (int64_t j = 0; j < s; j++) {
        const int64_t q = o + (i * WZ_C + j) * WZ_C;
        memcpy(k + (i * s + j) * s, t->K + q, (size_t)s); if (w) memcpy(w + (i * s + j) * s, t->W + q, 4 * (size_t)s);
    }
    return 1;
}
[[maybe_unused]] static int wz_box(const wz *v, const int64_t lo[3], const int64_t n[3], int32_t *w, uint8_t *k)
{
    int64_t a[3], b[3]; const wz_last *t;
    memset(k, 5, (size_t)(n[0] * n[1] * n[2])); if (w) memset(w, 0, 4 * (size_t)(n[0] * n[1] * n[2]));
    for (int i = 0; i < 3; i++) a[i] = lo[i] < 0 ? 0 : lo[i], b[i] = lo[i] + n[i] < v->n[i] ? lo[i] + n[i] : v->n[i];
    if (a[0] >= b[0] || a[1] >= b[1] || a[2] >= b[2]) return 1;
    for (int64_t cz = a[0] / WZ_C; cz * WZ_C < b[0]; cz++) for (int64_t cy = a[1] / WZ_C; cy * WZ_C < b[1]; cy++) for (int64_t cx = a[2] / WZ_C; cx * WZ_C < b[2]; cx++) {
        const int r = wz_get(v, cz, cy, cx, w != nullptr, &t); if (r < 0) return -1; if (!r) continue;
        const int64_t c[3] = {cz * WZ_C, cy * WZ_C, cx * WZ_C}; int64_t p[3], q[3];
        for (int i = 0; i < 3; i++) p[i] = a[i] > c[i] ? a[i] : c[i], q[i] = b[i] < c[i] + WZ_C ? b[i] : c[i] + WZ_C;
        for (int64_t z = p[0]; z < q[0]; z++) for (int64_t y = p[1]; y < q[1]; y++) {
            const int64_t s = ((z - c[0]) * WZ_C + y - c[1]) * WZ_C + p[2] - c[2], d = ((z - lo[0]) * n[1] + y - lo[1]) * n[2] + p[2] - lo[2];
            memcpy(k + d, t->K + s, (size_t)(q[2] - p[2])); if (w) memcpy(w + d, t->W + s, 4 * (size_t)(q[2] - p[2]));
        }
    }
    return 1;
}
#endif
