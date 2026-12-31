/* inkzarr.h: a volume of cubes of T^3 bytes on disk, a file a cube, in either of two forms:
     volcomp (what infer writes since 31 December 2026): zarr v3, OUT/zarr.json and OUT/c/z/y/x, a cube a shard of volcomp chunks of 128^3 at a quality q: 3D ink takes 6 to 10 times less room at q 2 than in zstd;
     zstd: zarr v2, OUT/.zarray and OUT/z/y/x (or z.y.x), without loss.
   iz_open tells which; iz_load reads a cube of either; iz_make and iz_pack write the first. A cube of nothing but 0 is a shard whose index is empty, so that a cube that is missing was not computed. */
#ifndef INKZARR_H
#define INKZARR_H
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <zstd.h>
#include "../third_party/volcomp/volcomp.h"
enum { IZ_C = 128, IZ_V = IZ_C * IZ_C * IZ_C };
typedef struct { int64_t n[3], t; int vc; char sep; } iz;
static uint32_t iz_crc(const uint8_t *b, size_t n)   /* crc32c, as zarr's */
{
    uint32_t c = 0xFFFFFFFFu;
    for (size_t i = 0; i < n; i++) { c ^= b[i]; for (int k = 0; k < 8; k++) c = c >> 1 ^ (c & 1 ? 0x82F63B78u : 0); }
    return c ^ 0xFFFFFFFFu;
}
static int iz_make(const char *out, const int64_t n[3], int64_t t, float q)   /* OUT/zarr.json */
{
    char p[4300]; snprintf(p, sizeof p, "%s/zarr.json", out); FILE *f = fopen(p, "w"); if (!f) return 1;
    fprintf(f, "{\"zarr_format\":3,\"node_type\":\"array\",\"shape\":[%lld,%lld,%lld],\"data_type\":\"uint8\",\"chunk_grid\":{\"name\":\"regular\",\"configuration\":{\"chunk_shape\":[%lld,%lld,%lld]}},"
            "\"chunk_key_encoding\":{\"name\":\"default\",\"configuration\":{\"separator\":\"/\"}},\"fill_value\":0,\"codecs\":[{\"name\":\"sharding_indexed\",\"configuration\":{\"chunk_shape\":[128,128,128],"
            "\"codecs\":[{\"name\":\"volcomp\",\"configuration\":{\"q\":%.1f}}],\"index_codecs\":[{\"name\":\"bytes\",\"configuration\":{\"endian\":\"little\"}},{\"name\":\"crc32c\"}],\"index_location\":\"end\"}}],"
            "\"attributes\":{},\"dimension_names\":[\"z\",\"y\",\"x\"]}\n", (long long)n[0], (long long)n[1], (long long)n[2], (long long)t, (long long)t, (long long)t, (double)q);
    return fclose(f) != 0;
}
static uint8_t *iz_pack(const uint8_t *u, int64_t t, float q, size_t *n)   /* the cube as a shard, malloc'ed; null: the encoder failed */
{
    const int64_t g = t / IZ_C, m = g * g * g; size_t cap = 1 << 16, at = 0;
    uint8_t *o = malloc(cap), *c = malloc(IZ_V), *e = malloc(VOLCOMP_ENCODE_BOUND); uint64_t *ix = malloc((size_t)m * 16);
    if (!o || !c || !e || !ix) { free(o), free(c), free(e), free(ix); return nullptr; }
    memset(ix, 255, (size_t)m * 16);
    for (int64_t k = 0; k < m; k++) {
        const uint8_t *s = u + ((k / (g * g) * t + k / g % g) * t + k % g) * IZ_C; int any = 0; size_t w = 0;
        for (int64_t z = 0; z < IZ_C; z++) for (int64_t y = 0; y < IZ_C; y++) memcpy(c + (z * IZ_C + y) * IZ_C, s + (z * t + y) * t, IZ_C);
        for (int64_t j = 0; j < IZ_V; j++) any |= c[j];
        if (!any) continue;
        if (volcomp_encode(c, q, e, VOLCOMP_ENCODE_BOUND, &w)) { free(o), o = nullptr; break; }
        if (at + w > cap) { uint8_t *r = realloc(o, cap = (at + w) * 2); if (!r) { free(o), o = nullptr; break; } o = r; }
        memcpy(o + at, e, w), ix[2 * k] = at, ix[2 * k + 1] = w, at += w;
    }
    if (o) { uint8_t *r = realloc(o, at + (size_t)m * 16 + 4); if (!r) free(o); o = r; }
    if (o) { memcpy(o + at, ix, (size_t)m * 16); const uint32_t r = iz_crc(o + at, (size_t)m * 16); at += (size_t)m * 16, memcpy(o + at, &r, 4), *n = at + 4; }
    free(c), free(e), free(ix);
    return o;
}
static int iz_open(const char *dir, iz *v)   /* 0: v tells the volume; 1: neither form is there; 2: it is, but not one this can read */
{
    char p[4300], j[4096] = {0}; snprintf(p, sizeof p, "%s/zarr.json", dir); FILE *f = fopen(p, "rb"); v->vc = f != nullptr;
    if (!f) snprintf(p, sizeof p, "%s/.zarray", dir), f = fopen(p, "rb");
    if (!f) return 1;
    const size_t k = fread(j, 1, sizeof j - 1, f); fclose(f); long long q[3], t[3];
    const char *s = k ? strstr(j, "\"shape\"") : nullptr, *c = k ? strstr(j, v->vc ? "\"chunk_shape\"" : "\"chunks\"") : nullptr, *d = strstr(j, "dimension_separator");
    if (!s || !c || !strchr(s, '[') || !strchr(c, '[') || sscanf(strchr(s, '['), "[%lld ,%lld ,%lld", q, q + 1, q + 2) != 3 || sscanf(strchr(c, '['), "[%lld ,%lld ,%lld", t, t + 1, t + 2) != 3 || t[0] != t[1] || t[0] != t[2] || t[0] < 1) return 2;
    if (v->vc ? !strstr(j, "volcomp") || !strstr(j, "uint8") || !strstr(j, "\"end\"") || t[0] % IZ_C : !strstr(j, "zstd") || !strstr(j, "u1")) return 2;
    for (int i = 0; i < 3; i++) v->n[i] = q[i];
    v->t = t[0], v->sep = v->vc || (d && strchr(d + 20, '/') && strchr(d + 20, '/') < d + 28) ? '/' : '.';
    return 0;
}
static void iz_path(const iz *v, const char *dir, int64_t z, int64_t y, int64_t x, char *p, size_t n) { snprintf(p, n, "%s/%s%lld%c%lld%c%lld", dir, v->vc ? "c/" : "", (long long)z, v->sep, (long long)y, v->sep, (long long)x); }
static int iz_load(const iz *v, const char *path, uint8_t *u)   /* 1: read into u, T^3; 0: no such cube; -1: broken */
{
    FILE *f = fopen(path, "rb"); if (!f) return 0;
    fseek(f, 0, SEEK_END); const size_t n = (size_t)ftell(f), full = (size_t)(v->t * v->t * v->t); rewind(f);
    uint8_t *b = malloc(n + 1); int ok = b && fread(b, 1, n, f) == n; fclose(f);
    if (ok && !v->vc) ok = ZSTD_decompress(u, full, b, n) == full;
    else if (ok) {
        const int64_t t = v->t, g = t / IZ_C, m = g * g * g; const size_t xn = (size_t)m * 16; uint32_t r; uint8_t *c = malloc(IZ_V); uint64_t e[2];
        ok = c && n >= xn + 4 && (memcpy(&r, b + n - 4, 4), r == iz_crc(b + n - 4 - xn, xn)); memset(u, 0, full);
        for (int64_t k = 0; ok && k < m; k++) {
            memcpy(e, b + n - 4 - xn + 16 * (size_t)k, 16); if (e[0] == UINT64_MAX && e[1] == UINT64_MAX) continue;
            if (e[1] > n || e[0] > n - e[1] || volcomp_decode(b + e[0], (size_t)e[1], c, IZ_V)) { ok = 0; break; }
            uint8_t *s = u + ((k / (g * g) * t + k / g % g) * t + k % g) * IZ_C; for (int64_t z = 0; z < IZ_C; z++) for (int64_t y = 0; y < IZ_C; y++) memcpy(s + (z * t + y) * t, c + (z * IZ_C + y) * IZ_C, IZ_C);
        }
        free(c);
    }
    free(b);
    return ok ? 1 : -1;
}
#endif
