/* inkpack: a 3D ink volume of infer's (zarr v2, u8, zstd, chunks of T^3) as the scans lie on the mirror: zarr v3, shards of 1024^3, chunks of 128^3 in volcomp, coarser levels beside it.
   inkpack SRC OUT.zarr Q UM LEVELS [THREADS (32)] [ATTRIBUTES.json]     UM: a voxel of SRC; ATTRIBUTES.json goes into the group's zarr.json as it stands
   Level l + 1 is the mean of 2^3 voxels of level l (of those inside the volume). Chunks that are all 0 are left out and read as 0. Every chunk is decoded again and compared; ends with 1 if anything could not be read or written, or if the correlation of level 0 is under .99.
   A thread holds a shard whole: 1.2 GB each. */
#include <dirent.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>
#include <zstd.h>
#include "../third_party/volcomp/volcomp.h"
enum { C = 128, V = C * C * C, B = 1024, H = 512 };
static const char *SRC, *OUT; static float Q; static int64_t N0[3], N[3], G[3], T, NEXT, NSH; static int LV; static char SEP; static pthread_mutex_t MU = PTHREAD_MUTEX_INITIALIZER;
static int64_t BAD, CH, SH, BYTES, MAXD; static double S[6], SD; static uint32_t CRC[256];
static _Noreturn void die(const char *a, const char *b) { fprintf(stderr, "inkpack: %s %s\n", a, b); exit(1); }
static uint32_t crc32c(const uint8_t *b, size_t n) { uint32_t c = 0xFFFFFFFFu; for (size_t i = 0; i < n; i++) c = CRC[(c ^ b[i]) & 255] ^ c >> 8; return c ^ 0xFFFFFFFFu; }
static uint8_t *slurp(const char *p, size_t *n) { FILE *f = fopen(p, "rb"); if (!f) return nullptr; fseek(f, 0, SEEK_END); *n = (size_t)ftell(f); rewind(f); uint8_t *b = malloc(*n + 1); if (fread(b, 1, *n, f) != *n) { free(b); b = nullptr; __atomic_fetch_add(&BAD, 1, __ATOMIC_RELAXED); } fclose(f); return b; }
static int put(const char *p, const void *a, size_t n) { char t[4300]; snprintf(t, sizeof t, "%s.part", p); FILE *f = fopen(t, "wb"); if (!f) return 1; int bad = fwrite(a, 1, n, f) != n; bad |= fclose(f) != 0; return bad || rename(t, p); }
/* the pieces of a shard: level 0 from SRC's chunks, the others from the halves of the level under it. 0: there is none */
static int load(const int64_t *s, uint8_t *a, uint8_t *u)
{
    const int64_t t = LV ? H : T; int any = 0;
    for (int64_t z = s[0] * B / t; z < (s[0] + 1) * B / t; z++) for (int64_t y = s[1] * B / t; y < (s[1] + 1) * B / t; y++) for (int64_t x = s[2] * B / t; x < (s[2] + 1) * B / t; x++) {
        char p[4200]; if (LV) snprintf(p, sizeof p, "%s/.half%d/%lld.%lld.%lld", OUT, LV, (long long)z, (long long)y, (long long)x); else snprintf(p, sizeof p, "%s/%lld%c%lld%c%lld", SRC, (long long)z, SEP, (long long)y, SEP, (long long)x);
        size_t n = 0; uint8_t *b = slurp(p, &n); if (!b) continue; if (ZSTD_decompress(u, (size_t)(t * t * t), b, n) != (size_t)(t * t * t)) { fprintf(stderr, "inkpack: %s is broken\n", p); __atomic_fetch_add(&BAD, 1, __ATOMIC_RELAXED); free(b); continue; } free(b); if (!any) memset(a, 0, (size_t)B * B * B); any = 1;
        const int64_t w = x * t + t > N[2] ? N[2] - x * t : t; if (w <= 0) continue;
        for (int64_t i = 0; i < t && z * t + i < N[0]; i++) for (int64_t j = 0; j < t && y * t + j < N[1]; j++) memcpy(a + (((z * t + i) % B) * B + (y * t + j) % B) * B + (x * t) % B, u + (i * t + j) * t, (size_t)w);
    }
    return any;
}
static void half(const int64_t *s, const uint8_t *a, uint8_t *h)
{
    int64_t n[3]; for (int k = 0; k < 3; k++) n[k] = N[k] - s[k] * B < B ? N[k] - s[k] * B : B;
    memset(h, 0, (size_t)H * H * H); int any = 0;
    for (int64_t z = 0; z < H && 2 * z < n[0]; z++) for (int64_t y = 0; y < H && 2 * y < n[1]; y++) for (int64_t x = 0; x < H && 2 * x < n[2]; x++) {
        int v = 0, m = 0; for (int i = 0; i < 2 && 2 * z + i < n[0]; i++) for (int j = 0; j < 2 && 2 * y + j < n[1]; j++) for (int k = 0; k < 2 && 2 * x + k < n[2]; k++) v += a[((2 * z + i) * B + 2 * y + j) * B + 2 * x + k], m++;
        any |= (h[(z * H + y) * H + x] = (uint8_t)((v + m / 2) / m));
    }
    if (!any) return; char p[4200]; snprintf(p, sizeof p, "%s/.half%d/%lld.%lld.%lld", OUT, LV + 1, (long long)s[0], (long long)s[1], (long long)s[2]); const size_t cap = ZSTD_compressBound((size_t)H * H * H); uint8_t *b = malloc(cap); const size_t k = ZSTD_compress(b, cap, h, (size_t)H * H * H, 1); if (ZSTD_isError(k) || put(p, b, k)) { fprintf(stderr, "inkpack: cannot write %s\n", p); __atomic_fetch_add(&BAD, 1, __ATOMIC_RELAXED); } free(b);
}
static int LEVELS;
static void *work(void *arg)
{
    (void)arg; uint8_t *a = malloc((size_t)B * B * B), *u = malloc((size_t)(T > H ? T * T * T : (int64_t)H * H * H)), *c = malloc(V), *d = malloc(V), *e = malloc(VOLCOMP_ENCODE_BOUND), *o = nullptr; size_t cap = 0; if (!a || !u || !c || !d || !e) die("no memory", "");
    for (int64_t i; (i = __atomic_fetch_add(&NEXT, 1, __ATOMIC_RELAXED)) < NSH;) {
        const int64_t s[3] = {i / (G[1] * G[2]), i / G[2] % G[1], i % G[2]}; if (!load(s, a, u)) continue; uint64_t ix[512][2]; memset(ix, 255, sizeof ix); size_t at = 0; int64_t nc = 0, mx = 0; double t[6] = {0}, sd = 0; int bad = 0;
        for (int64_t k = 0; k < 512; k++) {
            const uint8_t *q = a + ((k / 64 * B + k / 8 % 8) * B + k % 8) * C; int any = 0; for (int64_t z = 0; z < C; z++) for (int64_t y = 0; y < C; y++) memcpy(c + (z * C + y) * C, q + (z * B + y) * B, C); for (int64_t j = 0; j < V; j++) any |= c[j]; if (!any) continue;
            size_t n = 0; if (volcomp_encode(c, Q, e, VOLCOMP_ENCODE_BOUND, &n) || volcomp_decode(e, n, d, V)) { bad = 1; break; }
            double g[6] = {V}, sf = 0; for (int64_t j = 0; j < V; j++) { const double x = c[j], y = d[j]; const int64_t w = llabs((long long)c[j] - d[j]); g[1] += x, g[2] += y, g[3] += x * x, g[4] += y * y, g[5] += x * y, sf += (double)w; if (w > mx) mx = w; } for (int j = 0; j < 6; j++) t[j] += g[j]; sd += sf;
            if (at + n + 8200 > cap) o = realloc(o, cap = (at + n + 8200) * 2); memcpy(o + at, e, n); ix[k][0] = at, ix[k][1] = n, at += n, nc++;
        }
        if (nc && !bad) {
            memcpy(o + at, ix, sizeof ix); const uint32_t r = crc32c(o + at, sizeof ix); at += sizeof ix; memcpy(o + at, &r, 4); at += 4; char p[4200]; snprintf(p, sizeof p, "%s/%d/c/%lld", OUT, LV, (long long)s[0]), mkdir(p, 0755); snprintf(p, sizeof p, "%s/%d/c/%lld/%lld", OUT, LV, (long long)s[0], (long long)s[1]), mkdir(p, 0755);
            snprintf(p, sizeof p, "%s/%d/c/%lld/%lld/%lld", OUT, LV, (long long)s[0], (long long)s[1], (long long)s[2]); bad = put(p, o, at); if (bad) fprintf(stderr, "inkpack: cannot write %s\n", p);
        }
        if (nc && LV + 1 < LEVELS) half(s, a, u);
        pthread_mutex_lock(&MU); BAD += bad; if (nc && !bad) { SH++, CH += nc, BYTES += (int64_t)at, SD += sd; if (mx > MAXD) MAXD = mx; for (int j = 0; j < 6; j++) S[j] += t[j]; } pthread_mutex_unlock(&MU);
    }
    free(a), free(u), free(c), free(d), free(e), free(o); return nullptr;
}
int main(int argc, char **argv)
{
    if (argc < 6) return fprintf(stderr, "usage: inkpack SRC OUT.zarr Q UM LEVELS [THREADS] [ATTRIBUTES.json]\n"), 2;
    SRC = argv[1], OUT = argv[2], Q = (float)atof(argv[3]); const double um = atof(argv[4]); LEVELS = atoi(argv[5]); const int nt = argc > 6 ? atoi(argv[6]) : 32; if (!(Q == 0 || (Q >= 1 && Q <= 255)) || !(um > 0) || LEVELS < 1 || LEVELS > 8 || nt < 1 || nt > 256) die("Q 0 or 1 to 255, UM over 0, LEVELS 1 to 8, THREADS 1 to 256", "");
    for (uint32_t i = 0; i < 256; i++) { uint32_t c = i; for (int k = 0; k < 8; k++) c = c >> 1 ^ (c & 1 ? 0x82F63B78u : 0); CRC[i] = c; }
    char p[4300], j[4096] = {0}; snprintf(p, sizeof p, "%s/.zarray", SRC); size_t n; uint8_t *m = slurp(p, &n); if (!m || n > 4000) die("cannot read", p); memcpy(j, m, n); free(m); const char *s = strstr(j, "\"shape\""), *c = strstr(j, "\"chunks\""), *d = strstr(j, "dimension_separator"); long long q[3], t[3];
    if (!s || !c || sscanf(strchr(s, '['), "[%lld ,%lld ,%lld", q, q + 1, q + 2) != 3 || sscanf(strchr(c, '['), "[%lld ,%lld ,%lld", t, t + 1, t + 2) != 3 || t[0] != t[1] || t[0] != t[2] || t[0] < 1 || B % t[0] || !strstr(j, "zstd") || !strstr(j, "u1")) die("not a zarr of zstd cubes that fill 1024:", j);
    for (int k = 0; k < 3; k++) N0[k] = N[k] = q[k]; T = t[0]; SEP = d && strchr(d + 20, '/') && strchr(d + 20, '/') < d + 28 ? '/' : '.'; if (!access(OUT, F_OK)) die("is there already:", OUT); if (mkdir(OUT, 0755)) die("cannot make", OUT);
    static char at[1 << 16] = "{}"; if (argc > 7) { m = slurp(argv[7], &n); if (!m || n >= sizeof at) die("cannot read", argv[7]); memcpy(at, m, n), at[n] = 0; free(m); while (n && strchr(" \r\n", at[n - 1])) at[--n] = 0; if (at[0] != '{' || at[n - 1] != '}') die("not an object:", argv[7]); }
    static char g[1 << 17]; int k = snprintf(g, sizeof g, "{\"zarr_format\":3,\"node_type\":\"group\",\"attributes\":{\"ome\":{\"version\":\"0.5\",\"multiscales\":[{\"name\":\"/\",\"axes\":[{\"name\":\"z\",\"type\":\"space\",\"unit\":\"micrometer\"},{\"name\":\"y\",\"type\":\"space\",\"unit\":\"micrometer\"},{\"name\":\"x\",\"type\":\"space\",\"unit\":\"micrometer\"}],\"datasets\":[");
    for (int l = 0; l < LEVELS; l++) { const double f = um * (1 << l), o = um * ((1 << l) - 1) / 2; k += snprintf(g + k, sizeof g - (size_t)k, "%s{\"path\":\"%d\",\"coordinateTransformations\":[{\"type\":\"scale\",\"scale\":[%g,%g,%g]},{\"type\":\"translation\",\"translation\":[%g,%g,%g]}]}", l ? "," : "", l, f, f, f, o, o, o); }
    k += snprintf(g + k, sizeof g - (size_t)k, "]}]},\"ink\":%s}}\n", at);
    for (LV = 0; LV < LEVELS; LV++) {
        snprintf(p, sizeof p, "%s/%d", OUT, LV), mkdir(p, 0755), snprintf(p, sizeof p, "%s/%d/c", OUT, LV), mkdir(p, 0755); if (LV + 1 < LEVELS) snprintf(p, sizeof p, "%s/.half%d", OUT, LV + 1), mkdir(p, 0755);
        NSH = 1; for (int i = 0; i < 3; i++) G[i] = (N[i] + B - 1) / B, NSH *= G[i]; NEXT = CH = SH = BYTES = MAXD = 0, SD = 0; memset(S, 0, sizeof S); pthread_t h[256]; for (int i = 0; i < nt; i++) if (pthread_create(h + i, nullptr, work, nullptr)) die("threads", ""); for (int i = 0; i < nt; i++) pthread_join(h[i], nullptr);
        char z[1600]; const int w = snprintf(z, sizeof z, "{\"zarr_format\":3,\"node_type\":\"array\",\"shape\":[%lld,%lld,%lld],\"data_type\":\"uint8\",\"chunk_grid\":{\"name\":\"regular\",\"configuration\":{\"chunk_shape\":[1024,1024,1024]}},\"chunk_key_encoding\":{\"name\":\"default\",\"configuration\":{\"separator\":\"/\"}},\"fill_value\":0,\"codecs\":[{\"name\":\"sharding_indexed\",\"configuration\":{\"chunk_shape\":[128,128,128],\"codecs\":[{\"name\":\"volcomp\",\"configuration\":{\"q\":%.1f}}],\"index_codecs\":[{\"name\":\"bytes\",\"configuration\":{\"endian\":\"little\"}},{\"name\":\"crc32c\"}],\"index_location\":\"end\"}}],\"attributes\":{},\"dimension_names\":[\"z\",\"y\",\"x\"]}\n", (long long)N[0], (long long)N[1], (long long)N[2], (double)Q);
        snprintf(p, sizeof p, "%s/%d/zarr.json", OUT, LV); if (put(p, z, (size_t)w)) die("cannot write", p);
        const double r = (S[0] * S[5] - S[1] * S[2]) / sqrt(fmax((S[0] * S[3] - S[1] * S[1]) * (S[0] * S[4] - S[2] * S[2]), 1e-300)); printf("level %d: %lld x %lld x %lld, %lld shards, %lld chunks, %.3f GB; r %.5f, difference %.3f, at most %lld; %lld bad\n", LV, (long long)N[0], (long long)N[1], (long long)N[2], (long long)SH, (long long)CH, (double)BYTES * 1e-9, r, SD / fmax(S[0], 1), (long long)MAXD, (long long)BAD); fflush(stdout); if (CH && !LV && r < .99) BAD++;
        if (LV) { snprintf(p, sizeof p, "%s/.half%d", OUT, LV); DIR *y = opendir(p); for (struct dirent *f; y && (f = readdir(y));) if (f->d_name[0] != '.') { char v[4600]; snprintf(v, sizeof v, "%s/%s", p, f->d_name); unlink(v); } if (y) closedir(y); rmdir(p); }
        for (int i = 0; i < 3; i++) N[i] = (N[i] + 1) / 2;
    }
    snprintf(p, sizeof p, "%s/zarr.json", OUT); if (put(p, g, (size_t)k)) die("cannot write", p); return BAD > 0;
}
