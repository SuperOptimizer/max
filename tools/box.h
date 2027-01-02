/* box.h: parts of a zarr v3 array on the web (shards, volcomp inside; the scans of community-uploads/forrest/volcomp above all), copied as they are stored into a small zarr on the disk, which nt_arr reads.
   What is reserved is kept here and nowhere else: bx_open looks a scan (.../SCROLL/volumes/NAME.zarr/LEVEL) up in data/reserved.tsv ($RESERVED: the table's path, where a program does not run in max's folder).
   A scan that is not in the table, or a program without the table, gets nothing; no chunk that reaches the first barred plane is fetched; the test scroll PHerc0332 wants BX_TEST.
   BX_READING lets the reserved part be read, for pictures, sections and unrolling alone, never for a net's training, tuning or labels: only into a folder with RESERVED in its path.
   An address without /volumes/ (a winding volume) is no scan: who reads it sees to its height himself.
     bx v; e = bx_open(&v, URL, 0);                        v.n: the array's size, v.c and v.s: the sides of a chunk and a shard, v.bar: the first barred plane at this level (INT64_MAX: none)
     e = bx_box(&v, lo, size, OUT, threads, at);           the box, widened to whole chunks; at: where it begins. OUT is a zarr of its own, and OUT/box.txt says where it lies
     e = bx_some(&v, chunks, n, OUT, threads);             these chunks (z y x each, counted in chunks) in a zarr of the array's own size; what is not in it reads as nothing; shards that are there already are kept
     bx_close(&v)
   e: what went wrong, or nullptr. Pure C and the program curl; nothing of nwc */
#pragma once
#include <errno.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>
enum { BX_TEST = 1, BX_READING = 2 };
typedef struct { char url[700], js[32768]; int64_t n[3], g[3], bar; int c, s, k, flags, scan; _Atomic(uint64_t *) *ix; } bx;   /* g: shards an axis, k: chunks a shard's side */
static _Atomic int64_t bx_got;   /* bytes fetched */
static const char *bx_say(const char *f, ...) __attribute__((format(printf, 1, 2)));
#include <stdarg.h>
static const char *bx_say(const char *f, ...) { static _Thread_local char m[2000]; char t[2000]; va_list a; va_start(a, f), vsnprintf(t, sizeof t, f, a), va_end(a); return memcpy(m, t, sizeof m); }

/* the first barred plane of SCAN at LEVEL: INT64_MAX none, 0 all of it. The table's rows: scan, scroll, first barred z, last, level, um, source */
static const char *bx_bar(const char *url, int level, int64_t *bar)
{
    const char *v = strstr(url, "/volumes/"), *t = getenv("RESERVED"); *bar = 0; if (!v) return bx_say("%s: not a scan's address", url);
    if (!t || !*t) t = "data/reserved.tsv";
    const char *b = v, *name = v + 9; while (b > url && b[-1] != '/') b--;
    char l[2048], id[64], sc[64], z[32], last[32]; int lv, rows = 0, hit = 0; FILE *f = fopen(t, "r"); if (!f) return bx_say("no table of what is reserved (%s): nothing is read without it", t);
    const char *e = nullptr;
    while (!e && fgets(l, sizeof l, f)) {
        if (*l == '#' || *l == '\n' || *l == '\r' || !strncmp(l, "scan\t", 5)) continue;
        char *end = z; if (sscanf(l, "%63[^\t]\t%63[^\t]\t%31[^\t]\t%31[^\t]\t%d\t", id, sc, z, last, &lv) != 5 || lv < 0 || lv > 8 || (strcmp(z, "none") && (strtoll(z, &end, 10) < 0 || end == z || *end))) { e = bx_say("%s: a row that is not good: %.80s", t, l); break; }
        rows++; const size_t k = strlen(id); if (strncmp(name, id, k) || (name[k] != '-' && name[k] != '.')) continue;
        if (hit++) e = bx_say("%s: scan %s is listed twice", t, id);
        else if (strlen(sc) != (size_t)(v - b) || strncmp(b, sc, strlen(sc))) e = bx_say("scan %s is listed for %s, not for %.*s", id, sc, (int)(v - b), b);
        else if (!strcmp(z, "none")) *bar = INT64_MAX;
        else { const int64_t p = atoll(z) << lv; *bar = p >> level; }   /* (rounded down: a coarse plane that holds a barred one is barred) */
    }
    fclose(f); if (!e && !rows) e = bx_say("%s: an empty table", t); if (!e && !hit) e = bx_say("%.*s is not in %s: not looked at, so not read", (int)strcspn(name, "/"), name, t);
    if (e) *bar = 0;
    return e;
}
/* bytes RANGE (A-B, -N the last N, nullptr all) of U into B: how many; 0: not there; -1: no luck */
static int64_t bx_get(const char *u, const char *range, void *b, size_t cap)
{
    if (strncmp(u, "http", 4) || u[strspn(u, "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789:/._~+=-")]) return -1;   /* (it goes through a shell) */
#ifdef _WIN32
    const char *mode = "rb";
#else
    const char *mode = "r";
#endif
    uint8_t *t = malloc(cap + 4); if (!t) return -1;
    for (int k = 0; k < 8; k++) {
        char c[1400]; snprintf(c, sizeof c, "curl -sL --connect-timeout 20 --max-time 900 --speed-limit 1000 --speed-time 60 -A zarr-fetch %s%s -w \"%%{http_code}\" \"%s\"", range ? "-r " : "", range ? range : "", u);
        FILE *f = popen(c, mode); if (!f) break;
        size_t n = fread(t, 1, cap + 4, f); while (n == cap + 4 && fgetc(f) != EOF) { } const int r = pclose(f);
        const int h = n >= 3 && n < cap + 4 ? atoi((char[4]){(char)t[n - 3], (char)t[n - 2], (char)t[n - 1], 0}) : 0; n -= 3;
        if (!r && (h == 200 || h == 206)) { if (range && h == 200 && *range != '-' && strncmp(range, "0-", 2)) break; memcpy(b, t, n), free(t), bx_got += (int64_t)n; return (int64_t)n; }
        if (!r && (h == 404 || h == 403)) { free(t); return 0; }
        sleep(1u << (k < 4 ? k : 4));
    }
    free(t); return -1;
}
static int bx_three(const char *s, const char *key, long long *q) { for (; s && (s = strstr(s, key)); s++) if (sscanf(s + strlen(key), " : [ %lld , %lld , %lld", q, q + 1, q + 2) == 3) return 1; return 0; }
static void bx_close(bx *v) { if (v->ix) for (int64_t i = 0; i < v->g[0] * v->g[1] * v->g[2]; i++) free(v->ix[i]); free(v->ix), v->ix = nullptr; }
static const char *bx_open(bx *v, const char *url, int flags)
{
    memset(v, 0, sizeof *v); v->flags = flags, v->bar = INT64_MAX; snprintf(v->url, sizeof v->url, "%s", url); size_t l = strlen(v->url); while (l && v->url[l - 1] == '/') v->url[--l] = 0;
    if ((v->scan = strstr(v->url, "/volumes/") != nullptr)) {
        const char *p = strrchr(v->url, '/') + 1; if (*p < '0' || *p > '8' || p[1]) return bx_say("%s: want .../SCROLL/volumes/NAME.zarr/LEVEL", url);
        const char *e = bx_bar(v->url, *p - '0', &v->bar); if (e) return e;
        if (strstr(v->url, "PHerc0332") && !(flags & BX_TEST)) return bx_say("PHerc0332: the test scroll");
        if (!v->bar && !(flags & BX_READING)) return bx_say("%s: reserved by the prize, all of it", url);
    }
    char p[760]; snprintf(p, sizeof p, "%s/zarr.json", v->url); const int64_t n = bx_get(p, nullptr, v->js, sizeof v->js - 1); if (n <= 0) return bx_say("%s: %s", p, n ? "cannot be fetched" : "not there"); v->js[n] = 0;
    long long q[3], s[3], c[3]; const char *o = strstr(v->js, "\"chunk_grid\""), *i = strstr(v->js, "\"sharding_indexed\"");
    if (!bx_three(v->js, "\"shape\"", q) || !bx_three(o, "\"chunk_shape\"", s) || !i) return bx_say("%s: not a sharded zarr of three axes", p);
    const char *k = strstr(v->js, "\"codecs\""); if (!bx_three(k, "\"chunk_shape\"", c) || s[0] != s[1] || s[0] != s[2] || c[0] != c[1] || c[0] != c[2] || c[0] < 1 || s[0] % c[0] || s[0] / c[0] > 32 || q[0] < 1 || q[1] < 1 || q[2] < 1) return bx_say("%s: shards and chunks must be cubes", p);
    v->c = (int)c[0], v->s = (int)s[0], v->k = v->s / v->c; for (int a = 0; a < 3; a++) v->n[a] = q[a], v->g[a] = (q[a] + s[0] - 1) / s[0];
    return (v->ix = calloc((size_t)(v->g[0] * v->g[1] * v->g[2]), sizeof *v->ix)) ? nullptr : "out of memory";
}
/* may chunks up to plane Z1 be fetched, into OUT? */
static const char *bx_may(const bx *v, int64_t z1, const char *out)
{
    if (z1 > v->n[0]) z1 = v->n[0];
    if (z1 <= v->bar) return nullptr;
    if (!(v->flags & BX_READING)) return bx_say("%s: up to plane %lld: reserved by the prize from plane %lld", v->url, (long long)z1, (long long)v->bar);
    return strstr(out, "RESERVED") ? nullptr : bx_say("reading what is reserved goes only into a folder with RESERVED in its path, not %s", out);
}
static uint32_t bx_crc(const void *p, size_t n) { const uint8_t *b = p; uint32_t c = ~0u; for (size_t i = 0; i < n; i++) { c ^= b[i]; for (int k = 0; k < 8; k++) c = c >> 1 ^ (c & 1 ? 0x82F63B78u : 0); } return ~c; }   /* crc32c, as zarr's */
static const char *bx_index(bx *v, const int64_t s[3], const uint64_t **x)   /* a shard's index: where each chunk begins and its bytes, both ~0 where there is none */
{
    _Atomic(uint64_t *) *at = &v->ix[(s[0] * v->g[1] + s[1]) * v->g[2] + s[2]]; if ((*x = *at)) return nullptr;
    const size_t m = 16 * (size_t)(v->k * v->k * v->k); uint64_t *b = malloc(m + 8), *none = nullptr; char p[800], r[32]; if (!b) return "out of memory";
    snprintf(p, sizeof p, "%s/c/%lld/%lld/%lld", v->url, (long long)s[0], (long long)s[1], (long long)s[2]), snprintf(r, sizeof r, "-%zu", m + 4); const int64_t n = bx_get(p, r, b, m + 4); uint32_t c = 0;
    if (!n) memset(b, 255, m); else if (n == (int64_t)m + 4) memcpy(&c, (char *)b + m, 4);
    if (n && (n != (int64_t)m + 4 || c != bx_crc(b, m))) { free(b); return bx_say("%s: %s", p, n < 0 ? "cannot be fetched" : "its index is broken"); }
    if (!atomic_compare_exchange_strong(at, &none, b)) free(b);
    *x = *at; return nullptr;
}
static int bx_dirs(const char *p, int last) { char q[1400]; if (snprintf(q, sizeof q, "%s", p) >= (int)sizeof q) return 0; for (char *s = q + 1; *s; s++) if (*s == '/') { *s = 0; if (s[-1] != ':') mkdir(q, 0755); *s = '/'; } if (last) mkdir(q, 0755); return 1; }
static const char *bx_put(const char *p, const void *a, size_t n, const void *b, size_t m) { char t[1420]; snprintf(t, sizeof t, "%s.part", p); FILE *f = fopen(t, "wb"); int ok = f && fwrite(a, 1, n, f) == n && fwrite(b, 1, m, f) == m; if (f && fclose(f)) ok = 0; return ok && !rename(t, p) ? nullptr : bx_say("cannot write %s", p); }
/* chunks FROM the array TO the small zarr: one shard of that after the other, each by a thread of its own */
typedef struct { int64_t f[3], t[3]; uint64_t o, l; const uint8_t *b; } bx_chunk;
static struct { bx *v; bx_chunk *c; int64_t *at, n; const char *out; _Atomic int64_t next, shards, chunks; char e[2000]; pthread_mutex_t mu; } BXW = {.mu = PTHREAD_MUTEX_INITIALIZER};
static int bx_cmp(const void *a, const void *b) { const bx_chunk *p = a, *q = b; for (int k = 0; k < 3; k++) if (p->t[k] / BXW.v->k != q->t[k] / BXW.v->k) return p->t[k] / BXW.v->k < q->t[k] / BXW.v->k ? -1 : 1; for (int k = 0; k < 3; k++) if (p->t[k] != q->t[k]) return p->t[k] < q->t[k] ? -1 : 1; return 0; }
static int bx_cmpo(const void *a, const void *b) { const bx_chunk *p = a, *q = b; for (int k = 0; k < 3; k++) if (p->f[k] / BXW.v->k != q->f[k] / BXW.v->k) return p->f[k] / BXW.v->k < q->f[k] / BXW.v->k ? -1 : 1; return (p->o > q->o) - (p->o < q->o); }
static const char *bx_shard(bx_chunk *c, int64_t n)
{
    bx *v = BXW.v; const int k = v->k; char p[1400]; snprintf(p, sizeof p, "%s/c/%lld/%lld/%lld", BXW.out, (long long)(c->t[0] / k), (long long)(c->t[1] / k), (long long)(c->t[2] / k)); struct stat st; if (!stat(p, &st)) return nullptr;
    int64_t m = 0; uint64_t all = 0; for (int64_t i = 0; i < n; i++) {
        const int64_t *f = c[i].f, s[3] = {f[0] / k, f[1] / k, f[2] / k}; const uint64_t *x; const char *e = bx_index(v, s, &x); if (e) return e;
        const int64_t j = ((f[0] % k) * k + f[1] % k) * k + f[2] % k; if (x[2 * j] == UINT64_MAX) continue;
        bx_chunk q = c[i]; q.o = x[2 * j], q.l = x[2 * j + 1], c[m++] = q, all += q.l; }
    if (!m) return nullptr;
    qsort(c, (size_t)m, sizeof *c, bx_cmpo); const size_t ni = 16 * (size_t)(k * k * k); uint64_t *ix = malloc(ni + 8); uint8_t *b = malloc(all + 1); const char *e = ix && b ? nullptr : "out of memory"; if (!e) memset(ix, 255, ni); uint64_t at = 0;
    for (int64_t i = 0, j; !e && i < m; i = j) {   /* chunks that lie close together in a shard: one request */
        for (j = i + 1; j < m && !memcmp((int64_t[]){c[j].f[0] / k, c[j].f[1] / k, c[j].f[2] / k}, (int64_t[]){c[i].f[0] / k, c[i].f[1] / k, c[i].f[2] / k}, 24) && c[j].o <= c[j - 1].o + c[j - 1].l + (1 << 18) && c[j].o + c[j].l - c[i].o <= 1 << 25; j++) { }
        const uint64_t len = c[j - 1].o + c[j - 1].l - c[i].o; char u[800], r[64]; snprintf(u, sizeof u, "%s/c/%lld/%lld/%lld", v->url, (long long)(c[i].f[0] / k), (long long)(c[i].f[1] / k), (long long)(c[i].f[2] / k)), snprintf(r, sizeof r, "%llu-%llu", (unsigned long long)c[i].o, (unsigned long long)(c[i].o + len - 1));
        uint8_t *t = malloc(len); if (!t || bx_get(u, r, t, len) != (int64_t)len) e = bx_say("%s, bytes %s: cannot be fetched", u, r);
        for (int64_t q = i; !e && q < j; q++) { const int64_t *w = c[q].t, h = ((w[0] % k) * k + w[1] % k) * k + w[2] % k; memcpy(b + at, t + (c[q].o - c[i].o), c[q].l), ix[2 * h] = at, ix[2 * h + 1] = c[q].l, at += c[q].l; }
        free(t);
    }
    if (!e) { const uint32_t crc = bx_crc(ix, ni); memcpy((char *)ix + ni, &crc, 4); bx_dirs(p, 0), e = bx_put(p, b, at, ix, ni + 4), BXW.shards++, BXW.chunks += m; }
    free(ix), free(b); return e;
}
static void *bx_work(void *) { for (int64_t i; (i = atomic_fetch_add(&BXW.next, 1)) < BXW.n && !BXW.e[0];) { const char *e = bx_shard(BXW.c + BXW.at[i], BXW.at[i + 1] - BXW.at[i]); if (e) { pthread_mutex_lock(&BXW.mu); if (!BXW.e[0]) snprintf(BXW.e, sizeof BXW.e, "%s", e); pthread_mutex_unlock(&BXW.mu); } } return nullptr; }
static const char *bx_copy(bx *v, bx_chunk *c, int64_t n, const int64_t shape[3], const char *out, int threads)   /* (one at a time in a program) */
{
    int64_t top = 0; for (int64_t i = 0; i < n; i++) { for (int a = 0; a < 3; a++) if (c[i].f[a] < 0 || c[i].f[a] * v->c >= v->n[a]) return bx_say("chunk %lld %lld %lld lies outside the array", (long long)c[i].f[0], (long long)c[i].f[1], (long long)c[i].f[2]); if (c[i].f[0] >= top) top = c[i].f[0] + 1; }
    const char *e = n ? bx_may(v, top * v->c, out) : "no chunks are asked for"; if (e) return e;   /* before anything of it is fetched */
    if (!bx_dirs(out, 1)) return "the path is too long";
    char *a = strstr(v->js, "\"shape\""), *b = strchr(a, '['), *d = strchr(b, ']'), js[33000], p[1400]; const int l = snprintf(js, sizeof js, "%.*s[%lld, %lld, %lld%s", (int)(b - v->js), v->js, (long long)shape[0], (long long)shape[1], (long long)shape[2], d);
    snprintf(p, sizeof p, "%s/zarr.json", out); if ((e = bx_put(p, js, (size_t)l, "", 0))) return e;
    BXW.v = v, BXW.c = c, BXW.out = out, BXW.next = BXW.shards = BXW.chunks = 0, BXW.e[0] = 0, BXW.n = 0; qsort(c, (size_t)n, sizeof *c, bx_cmp); if (!(BXW.at = malloc(8 * (size_t)(n + 1)))) return "out of memory";
    for (int64_t i = 0; i < n; i++) if (!i || memcmp((int64_t[]){c[i].t[0] / v->k, c[i].t[1] / v->k, c[i].t[2] / v->k}, (int64_t[]){c[i - 1].t[0] / v->k, c[i - 1].t[1] / v->k, c[i - 1].t[2] / v->k}, 24)) BXW.at[BXW.n++] = i;
    BXW.at[BXW.n] = n; pthread_t t[64]; int m = threads < 1 ? 1 : threads > 64 ? 64 : threads, k = 0; for (; k < m; k++) if (pthread_create(&t[k], nullptr, bx_work, nullptr)) break; if (!k) bx_work(nullptr); while (k) pthread_join(t[--k], nullptr);
    free(BXW.at); return BXW.e[0] ? bx_say("%s", BXW.e) : nullptr;
}
static const char *bx_some(bx *v, const int64_t (*c)[3], int64_t n, const char *out, int threads)
{
    bx_chunk *q = calloc((size_t)n + 1, sizeof *q); if (!q) return "out of memory"; for (int64_t i = 0; i < n; i++) memcpy(q[i].f, c[i], 24), memcpy(q[i].t, c[i], 24);
    const char *e = bx_copy(v, q, n, v->n, out, threads); free(q); return e;
}
static const char *bx_box(bx *v, const int64_t lo[3], const int64_t size[3], const char *out, int threads, int64_t at[3])
{
    int64_t a[3], m[3], sh[3]; for (int k = 0; k < 3; k++) { if (lo[k] < 0 || size[k] < 1 || lo[k] >= v->n[k]) return "the box is outside the array"; const int64_t e = lo[k] + size[k] < v->n[k] ? lo[k] + size[k] : v->n[k]; a[k] = lo[k] / v->c, m[k] = (e + v->c - 1) / v->c - a[k], sh[k] = m[k] * v->c, at[k] = a[k] * v->c; }
    char p[1400], s[1200]; struct stat st; snprintf(p, sizeof p, "%s/zarr.json", out); if (!stat(p, &st)) return bx_say("%s is there already", out);   /* (its shards would be taken for this box's) */
    const int64_t n = m[0] * m[1] * m[2]; bx_chunk *q = calloc((size_t)n, sizeof *q); if (!q) return "out of memory"; for (int64_t i = 0; i < n; i++) { const int64_t t[3] = {i / (m[1] * m[2]), i / m[2] % m[1], i % m[2]}; for (int k = 0; k < 3; k++) q[i].t[k] = t[k], q[i].f[k] = a[k] + t[k]; }
    const char *e = bx_copy(v, q, n, sh, out, threads); free(q); if (e) return e;
    const int l = snprintf(s, sizeof s, "%s at %lld %lld %lld size %lld %lld %lld\n", v->url, (long long)at[0], (long long)at[1], (long long)at[2], (long long)sh[0], (long long)sh[1], (long long)sh[2]); snprintf(p, sizeof p, "%s/box.txt", out); return bx_put(p, s, (size_t)l, "", 0);
}
