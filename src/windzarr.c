/* windzarr: a dense winding volume from its layers (uw dense; tools/readwind.py says how they are laid out) into one zarr v3 group in volcomp, and every cell of it checked:

     windzarr DIR OUT [--threads 4] [--scan NAME --level L --um VOXEL] [--shape NZ,NY,NX]
     windzarr DIR OUT --check         only the check, of a group that is there

   DIR: holds layers/zNNNNN, or the zNNNNN themselves. OUT: the group; winding and kinds in it (src/windzarr.h says what they hold and reads them). Cell (z, y, x) of the arrays is cell (z, y, x) of the scan, so the voxel (z, y, x) of the next coarser level.
   The scan's name, its level and the voxel come from DIR/README.txt where they are not given. --shape: the arrays' cells, where they shall be larger than the layers reach (the coarser level's shape, to lay one over the other).
   Half the bytes of the layers, no loss. A winding under kind 5 means nothing and is written as 0. The check reads every chunk back from the disk and holds it against the layers, and counts the cells inside the scroll in both; only then OUT/zarr.json is written: a group without it is not finished.
   The last line says "ok" with the numbers; else the code is 1. */
#include <pthread.h>
#include <sys/stat.h>
#include <zstd.h>
#include "windzarr.h"

enum { S = 64, M = S * S * S, SH = 1024, B = SH / WZ_C, MAXL = 1024, MAXT = 64 };
static _Noreturn void die(const char *m, const char *a) { fflush(stdout), fprintf(stderr, "windzarr: %s %s\n", m, a ? a : ""); exit(1); }
static void *xm(size_t n) { void *p = malloc(n ? n : 1); if (!p) die("out of memory", nullptr); return p; }
typedef struct { int64_t z, nz, ny, nx, oy, ox, cy, cx; int64_t *end; char path[700]; } layer;   /* oy, ox: the first cell */
static layer L[MAXL]; static int NL, NT = 4;
static int64_t N[3], G[3];
static const char *OUT;

static void layers(const char *dir)
{
    char p[700]; struct stat sb; int64_t h[8];
    snprintf(p, sizeof p, "%s/layers", dir); const char *sub = stat(p, &sb) ? "" : "/layers";
    for (int z = 0; z < 100000; z++) {   /* (named by their first plane) */
        layer *l = &L[NL];
        if ((size_t)snprintf(l->path, sizeof l->path, "%s%s/z%05d", dir, sub, z) >= sizeof l->path) die("too long a name:", dir);
        if (stat(l->path, &sb)) continue;
        if (NL == MAXL - 1) die("too many layers in", dir);
        FILE *f = fopen(l->path, "rb"); if (!f || fread(h, 8, 8, f) != 8 || h[4] != S || h[5] != 256 || h[0] != z || h[1] < 1 || h[1] > S || h[2] < 1 || h[3] < 1 || h[2] > 1 << 17 || h[3] > 1 << 17 || h[6] < 0 || h[7] < 0 || (h[6] | h[7]) & 1) die("not a layer of a winding volume:", l->path);
        l->z = h[0], l->nz = h[1], l->ny = h[2], l->nx = h[3], l->oy = h[6] / 2, l->ox = h[7] / 2, l->cy = (l->ny + S - 1) / S, l->cx = (l->nx + S - 1) / S;
        const size_t n = (size_t)(l->cy * l->cx);
        if (fread(l->end = xm(8 * n), 8, n, f) != n) die("cut short:", l->path);
        fclose(f);
        if (sb.st_size != (int64_t)(64 + 8 * n) + l->end[n - 1]) die("its size is not what its head says:", l->path);
        if (NL && l->z < L[NL - 1].z + L[NL - 1].nz) die("it holds planes that the one before holds too:", l->path);
        const int64_t e[3] = {l->z + l->nz, l->oy + l->ny, l->ox + l->nx};
        for (int k = 0; k < 3; k++) if (e[k] > N[k]) N[k] = e[k];
        NL++;
    }
    if (!NL) die("no layers in", dir);
}
/* one chunk of a layer: W x 256 (w null: not asked for) and kinds; 0: wholly outside */
static int chunk(const layer *l, FILE *f, int64_t c, int32_t *w, uint8_t *k)
{
    static _Thread_local ZSTD_DCtx *zd; static _Thread_local uint8_t *in, *b; static _Thread_local size_t cap;
    if (!zd && !(zd = ZSTD_createDCtx())) die("out of memory", nullptr);
    if (!b) b = xm(3 * M + 4);
    const int64_t a = c ? l->end[c - 1] : 0, n = l->end[c] - a;
    if (!n) return 0;
    if (n < 0 || n > 1 << 24) die("a chunk is damaged in", l->path);
    if ((size_t)n > cap) free(in), in = xm(cap = (size_t)n);
    if (fseeko(f, 64 + 8 * l->cy * l->cx + a, SEEK_SET) || fread(in, 1, (size_t)n, f) != (size_t)n) die("cannot read a chunk of", l->path);
    if (ZSTD_decompressDCtx(zd, b, 3 * M + 4, in, (size_t)n) != 3 * M + 4) die("a chunk is damaged in", l->path);
    memcpy(k, b + 4 + 2 * M, M);
    if (!w) return 1;
    int32_t e; memcpy(&e, b, 4);
    for (int o = 0; o < M; o++) w[o] = (int16_t)(b[4 + o] | b[4 + M + o] << 8) + (o % S ? w[o - 1] : o / S % S ? w[o - S] : o ? w[o - S * S] : e);
    return 1;
}
static int64_t least(int64_t a, int64_t b) { return a < b ? a : b; }
static int64_t most(int64_t a, int64_t b) { return a > b ? a : b; }
/* the arrays' chunk (z, y, x) out of the layers; how many of its cells lie inside */
static int64_t gather(const int64_t c[3], int32_t *W, uint8_t *K)
{
    static _Thread_local int32_t *w; static _Thread_local uint8_t *k;
    if (!w) w = xm(4 * M), k = xm(M);
    memset(K, 5, WZ_V), memset(W, 0, 4 * WZ_V);
    const int64_t z0 = c[0] * WZ_C, y0 = c[1] * WZ_C, x0 = c[2] * WZ_C; int64_t in = 0;
    for (const layer *l = L; l < L + NL; l++) {
        if (l->z >= z0 + WZ_C || l->z + l->nz <= z0) continue;
        FILE *f = nullptr;
        for (int64_t cy = most(0, (y0 - l->oy) / S); cy < l->cy && l->oy + cy * S < y0 + WZ_C; cy++) for (int64_t cx = most(0, (x0 - l->ox) / S); cx < l->cx && l->ox + cx * S < x0 + WZ_C; cx++) {
            const int64_t oy = l->oy + cy * S, ox = l->ox + cx * S;
            const int64_t za = most(l->z, z0), zb = least(l->z + l->nz, z0 + WZ_C), ya = most(oy, y0), yb = least(least(oy + S, l->oy + l->ny), y0 + WZ_C), xa = most(ox, x0), xb = least(least(ox + S, l->ox + l->nx), x0 + WZ_C);
            if (ya >= yb || xa >= xb) continue;
            if (!f && !(f = fopen(l->path, "rb"))) die("cannot read", l->path);
            if (!chunk(l, f, cy * l->cx + cx, w, k)) continue;
            for (int64_t z = za; z < zb; z++) for (int64_t y = ya; y < yb; y++) for (int64_t x = xa; x < xb; x++) {
                const int64_t s = ((z - l->z) * S + y - oy) * S + x - ox, d = ((z - z0) * WZ_C + y - y0) * WZ_C + x - x0;
                if (k[s] != 5) K[d] = k[s], W[d] = w[s], in++;
            }
        }
        if (f) fclose(f);
    }
    return in;
}

/* ---- writing: a shard at a time, its chunks by all threads, laid down in order */
static pthread_mutex_t MU = PTHREAD_MUTEX_INITIALIZER; static pthread_cond_t CV = PTHREAD_COND_INITIALIZER;
static struct { int64_t sh, next, turn; FILE *f[2]; uint64_t ix[2][2 * B * B * B], at[2]; } J;
static int64_t BYTES[2], CHUNKS;
static void *pack(void *)
{
    int32_t *W = xm(4 * WZ_V); uint8_t *K = xm(WZ_V), *e[2] = {xm(WZ_E), xm(WZ_E)};
    for (;;) {
        pthread_mutex_lock(&MU); const int64_t i = J.next++; pthread_mutex_unlock(&MU);
        if (i >= B * B * B) break;
        const int64_t c[3] = {J.sh / (G[1] * G[2]) * B + i / (B * B), J.sh / G[2] % G[1] * B + i / B % B, J.sh % G[2] * B + i % B};
        size_t n[2] = {0};
        if (gather(c, W, K) && (volcomp_encode_typed_pred(W, VOLCOMP_DTYPE_I32, 0, e[0], WZ_E, &n[0]) || volcomp_labels_encode(K, e[1], WZ_E, &n[1]))) die("a chunk cannot be packed", nullptr);
        pthread_mutex_lock(&MU);
        while (J.turn != i) pthread_cond_wait(&CV, &MU);
        if (n[0]) for (int a = 0; a < 2; a++) {
            if (fwrite(e[a], 1, n[a], J.f[a]) != n[a]) die("cannot write to", OUT);
            J.ix[a][2 * i] = J.at[a], J.ix[a][2 * i + 1] = n[a], J.at[a] += n[a];
        }
        J.turn++, pthread_cond_broadcast(&CV), pthread_mutex_unlock(&MU);
    }
    return free(W), free(K), free(e[0]), free(e[1]), nullptr;
}
static void all(void *(*f)(void *)) { pthread_t t[MAXT]; for (int i = 0; i < NT; i++) if (pthread_create(&t[i], nullptr, f, nullptr)) die("no thread", nullptr); for (int i = 0; i < NT; i++) pthread_join(t[i], nullptr); }
static void folders(const char *p) { char b[900]; snprintf(b, sizeof b, "%s", p); for (char *c = b + 1; *c; c++) if (*c == '/') *c = 0, mkdir(b, 0777), *c = '/'; }
static void write_all(void)
{
    wz v = {.g = {G[0], G[1], G[2]}}; snprintf(v.dir, sizeof v.dir, "%s", OUT);
    char p[800], q[2][810];
    for (J.sh = 0; J.sh < G[0] * G[1] * G[2]; J.sh++) {
        for (int a = 0; a < 2; a++) {
            wz_path(&v, a, J.sh, p, sizeof p), snprintf(q[a], sizeof q[a], "%s.part", p), folders(q[a]);
            if (!(J.f[a] = fopen(q[a], "wb"))) die("cannot write", q[a]);
            J.at[a] = 0;
        }
        J.next = J.turn = 0, memset(J.ix, 255, sizeof J.ix), all(pack);
        for (int a = 0; a < 2; a++) {
            const uint32_t crc = wz_crc((uint8_t *)J.ix[a], sizeof J.ix[a]);
            if (fwrite(J.ix[a], sizeof J.ix[a], 1, J.f[a]) != 1 || fwrite(&crc, 4, 1, J.f[a]) != 1 || fclose(J.f[a])) die("cannot write", q[a]);
            wz_path(&v, a, J.sh, p, sizeof p), remove(p);
            if (J.at[a] ? rename(q[a], p) : remove(q[a])) die("cannot put in its place", p);
            if (J.at[a]) BYTES[a] += (int64_t)(J.at[a] + sizeof J.ix[a] + 4);
        }
        printf("shard %lld of %lld: %.1f and %.1f MB\n", (long long)J.sh + 1, (long long)(G[0] * G[1] * G[2]), (double)J.at[0] / 1e6, (double)J.at[1] / 1e6), fflush(stdout);
    }
}
static void array_json(int a)
{
    char p[800]; snprintf(p, sizeof p, "%s/%s/zarr.json", OUT, wz_name[a]); folders(p);
    FILE *f = fopen(p, "w"); if (!f) die("cannot write", p);
    fprintf(f, "{\"zarr_format\":3,\"node_type\":\"array\",\"shape\":[%lld,%lld,%lld],\"data_type\":\"%s\",\"chunk_grid\":{\"name\":\"regular\",\"configuration\":{\"chunk_shape\":[%d,%d,%d]}},"
            "\"chunk_key_encoding\":{\"name\":\"default\",\"configuration\":{\"separator\":\"/\"}},\"fill_value\":%d,\"codecs\":[{\"name\":\"sharding_indexed\",\"configuration\":{\"chunk_shape\":[%d,%d,%d],"
            "\"codecs\":[{\"name\":\"volcomp\",\"configuration\":{\"mode\":\"%s\",\"q\":0}}],\"index_codecs\":[{\"name\":\"bytes\",\"configuration\":{\"endian\":\"little\"}},{\"name\":\"crc32c\"}],\"index_location\":\"end\"}}],"
            "\"attributes\":{},\"dimension_names\":[\"z\",\"y\",\"x\"]}\n", (long long)N[0], (long long)N[1], (long long)N[2], a ? "uint8" : "int32", SH, SH, SH, a ? 5 : 0, WZ_C, WZ_C, WZ_C, a ? "labels" : "predict");
    if (fclose(f)) die("cannot write", p);
}
static void group_json(const char *scan, int level, double um, int64_t inside)
{
    char p[800]; snprintf(p, sizeof p, "%s/zarr.json", OUT);
    FILE *f = fopen(p, "w"); if (!f) die("cannot write", p);
    fprintf(f, "{\"zarr_format\":3,\"node_type\":\"group\",\"attributes\":{\n"
            " \"what\":\"dense winding volume: for every cell inside the scroll how many turns it lies from the centre line, going outwards\",\n"
            " \"winding\":\"int32: turns x 256; means nothing where the kind is 5 (0 is written there)\",\n"
            " \"steps_a_turn\":256,\n"
            " \"scan\":\"%s\",\"level\":%d,\"voxel_um\":%.6g,\n"
            " \"cell_voxels\":2,\"cell_um\":%.6g,\"origin_voxel\":[0,0,0],\n"
            " \"grid\":\"cell (z,y,x) covers the voxels 2z..2z+1, 2y..2y+1, 2x..2x+1 of that level: it is voxel (z,y,x) of the next coarser one\",\n"
            " \"first_cell\":[%lld,%lld,%lld],\"cells_inside\":%lld,\n"
            " \"kinds\":{\"0\":\"given: a surface known to be good was laid down there\",\"1\":\"read: the flat strip says so\",\"2\":\"filled from the surroundings: not sure on papyrus\","
            "\"3\":\"the strip read it, the surroundings overruled it by over half a turn\",\"4\":\"its place within a turn comes from the winding net, the whole turn from the surroundings: not sure\","
            "\"5\":\"outside the scroll: no winding\",\"6\":\"bright but no papyrus: film or a tube round the scroll\",\"7\":\"papyrus not read that hangs together with read papyrus: carried on along its sheet\"},\n"
            " \"marks\":{\"8\":\"papyrus beyond the outermost read cell\",\"16\":\"eased, so that the winding grows outwards\",\"32\":\"the winding falls outwards all the same: wrong there\","
            "\"64\":\"the winding hardly grows\",\"128\":\"beyond the outermost read cell of its direction: a guess\"},\n"
            " \"kind_mask\":7,\"for_training\":\"papyrus of kinds 1 and 7 without the marks 32 and 128\"\n}}\n",
            scan, level, um, 2 * um, (long long)L[0].z, (long long)L[0].oy, (long long)L[0].ox, (long long)inside);
    if (fclose(f)) die("cannot write", p);
}

/* ---- the check: every chunk from the disk against the layers, and the cells inside of both */
static wz V; static _Atomic int64_t NEXT, WRONG, HAVE, WANT;
static void *hold(void *)
{
    int32_t *W = xm(4 * WZ_V), *w = xm(4 * WZ_V); uint8_t *K = xm(WZ_V), *k = xm(WZ_V);
    for (int64_t i; (i = NEXT++) < G[0] * G[1] * G[2] * B * B * B;) {
        const int64_t c[3] = {i / (G[1] * B * G[2] * B), i / (G[2] * B) % (G[1] * B), i % (G[2] * B)}, in = gather(c, W, K); const int r = wz_chunk(&V, c[0], c[1], c[2], WZ_C, w, k);
        int64_t bad = r < 0 || r != (in > 0), n = 0;
        if (r == 1) for (int o = 0; o < WZ_V; o++) bad += k[o] != K[o] || w[o] != W[o], n += k[o] != 5;
        WRONG += bad; HAVE += n;
        if (bad) fprintf(stderr, "windzarr: chunk %lld %lld %lld: %lld cells differ\n", (long long)c[0], (long long)c[1], (long long)c[2], (long long)bad);
    }
    return wz_free(), free(W), free(w), free(K), free(k), nullptr;
}
static void *count(void *)   /* the cells inside, straight from the layers' own chunks */
{
    uint8_t *k = xm(M);
    for (int64_t i; (i = NEXT++) < NL;) {
        const layer *l = &L[i]; FILE *f = fopen(l->path, "rb"); if (!f) die("cannot read", l->path);
        int64_t n = 0;
        for (int64_t c = 0; c < l->cy * l->cx; c++) if (chunk(l, f, c, nullptr, k)) for (int64_t z = 0; z < l->nz; z++) for (int64_t y = 0; y < least(S, l->ny - c / l->cx * S); y++) for (int64_t x = 0; x < least(S, l->nx - c % l->cx * S); x++) n += k[(z * S + y) * S + x] != 5;
        WANT += n; fclose(f);
    }
    return free(k), nullptr;
}
int main(int c, char **v)
{
    char scan[200] = "", s[2000], p[800]; int level = -1, check = 0; double um = 0; long long n[3] = {0}; struct stat sb;
    if (c < 3) return fprintf(stderr, "windzarr DIR OUT [--threads 4] [--scan NAME --level L --um VOXEL] [--shape NZ,NY,NX] | --check\n"), 1;
    for (int i = 3; i < c; i++) {
        const char *a = v[i], *b = i + 1 < c ? v[i + 1] : "";
        if (!strcmp(a, "--check")) { check = 1; continue; }
        if (!strcmp(a, "--threads")) NT = atoi(b);
        else if (!strcmp(a, "--scan")) snprintf(scan, sizeof scan, "%s", b);
        else if (!strcmp(a, "--level")) level = atoi(b);
        else if (!strcmp(a, "--um")) um = atof(b);
        else if (strcmp(a, "--shape") || sscanf(b, "%lld,%lld,%lld", n, n + 1, n + 2) != 3) die("what is", a);
        i++;
    }
    if (NT < 1 || NT > MAXT) die("--threads: 1 to 64", nullptr);
    OUT = v[2], layers(v[1]), snprintf(p, sizeof p, "%s/README.txt", v[1]);
    FILE *f = fopen(p, "rb");
    if (f) {   /* "... 2 x 2 x 2 voxels of the scan NAME, level L (voxel UM um)" */
        s[fread(s, 1, sizeof s - 1, f)] = 0, fclose(f); const char *a = strstr(s, "voxels of the scan "); char nm[200]; int lv; double u;
        if (a && sscanf(a + 19, "%199[^,\n], level %d (voxel %lf um)", nm, &lv, &u) == 3) { if (!*scan) strcpy(scan, nm); if (level < 0) level = lv; if (um <= 0) um = u; }
    }
    if (!check && (!*scan || strpbrk(scan, "\"\\") || level < 0 || um <= 0)) die("which scan? --scan NAME --level L --um VOXEL: no README.txt tells it in", v[1]);
    for (int k = 0; k < 3; k++) { if (n[k] && n[k] < N[k]) die("--shape: the layers reach further", nullptr); if (n[k]) N[k] = n[k]; }
    if (check) { const char *bad = wz_open(OUT, &V); if (bad) die(bad, OUT); if (V.s != SH) die("shards of another size in", OUT); for (int k = 0; k < 3; k++) { if (V.n[k] < N[k]) die("the layers reach further than", OUT); N[k] = V.n[k]; } }
    for (int k = 0; k < 3; k++) G[k] = (N[k] + SH - 1) / SH;
    int64_t was = 0; for (int i = 0; i < NL; i++) was += 64 + 8 * L[i].cy * L[i].cx + L[i].end[L[i].cy * L[i].cx - 1];
    printf("%d layers, %.1f MB; arrays of %lld x %lld x %lld cells\n", NL, (double)was / 1e6, (long long)N[0], (long long)N[1], (long long)N[2]), fflush(stdout);
    if (!check) {
        snprintf(p, sizeof p, "%s/zarr.json", OUT); if (!stat(p, &sb)) die("there is a finished group already in", OUT);
        write_all(), array_json(0), array_json(1);
        const char *bad = wz_open(OUT, &V); if (bad) die(bad, OUT);
    }
    NEXT = 0; all(hold); NEXT = 0; all(count);
    for (int64_t i = 0; i < G[0] * G[1] * G[2] * B * B * B; i++) for (int a = 0; a < 2; a++) if (V.ix[a][2 * i] != UINT64_MAX) { if (check) BYTES[a] += (int64_t)V.ix[a][2 * i + 1]; CHUNKS += a; }
    if (WRONG || HAVE != WANT) return printf("WRONG: %lld cells differ; %lld inside, %lld in the layers\n", (long long)WRONG, (long long)HAVE, (long long)WANT), 1;
    if (!check) group_json(scan, level, um, HAVE);
    printf("ok: %lld chunks, %lld cells inside, every one as in the layers; winding %.1f MB, kinds %.1f MB, together %.3f of the layers\n", (long long)CHUNKS, (long long)HAVE, (double)BYTES[0] / 1e6, (double)BYTES[1] / 1e6, (double)(BYTES[0] + BYTES[1]) / (double)was);
    return 0;
}
