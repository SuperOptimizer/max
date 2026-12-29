/* uw keep TILEDIR ZARR ZA ZB [--q 32] [--bq 4] [--drop 1]
   the tiles of wsm's rows ZA .. ZB - 1 (gz; ZA and ZB on whole shards, ZB the last row allowed) into a zarr v3 group for keeping, volcomp (volcomp.h) in 128^3 chunks, one a tile:
     phase  int16, turns x 2048, typed mode 8: every value within q / 2 (--q 0: exact)
     band   uint8, 255 x probability, volcomp's q --bq (0: exact)
     mask   uint8, 255 where the scan is not 0, mask-lossless
   Tile (gz, gy, gx) lies at [128 gz .. + 96) and so on; the 32 cells beyond repeat its edge and mean nothing. Shards hold 3 x 23 x 23 tiles; one with no tile is not written.
   tiles/zAAA-BBB.tsv, one for each three rows: idx gz gy gx oz oy ox, a tile's origin in voxels of the scan's level. --drop 1: the tiles' own files are deleted once the shards are closed.
   uw unkeep ZARR TILEDIR ZA ZB
   back to wsm's own files and tiles-z*.tsv, which uw sync, field and fuse read.
   uw sound ZARR
   unpacks every tile and says which are broken (exit 1). A chunk carries no sum of its own, so uw keep unpacks each one as soon as it is made and holds it against what went in; one that
   does not come back is made again, three times at most, and counted: a machine that needs that has bad memory.
   uw sound ZARR OTHER
   the tiles that both hold (the same rows read twice, on two machines): how many cells of the sheet band say another phase (over .05 turns), and each tile where more than one in a hundred does. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include "uwout.h"
#include "uwpar.h"
#include "volcomp.h"
enum { VC = 128, VC3 = VC * VC * VC, SZ_ = 3, SY = 23, NCH = SZ_ * SY * SY };
static const char *const VN[3] = {"phase", "band", "mask"};
static void mkd(const char *p)
{
#ifdef _WIN32
    mkdir(p);
#else
    mkdir(p, 0755);
#endif
}
static uint32_t crc32c(const uint8_t *p, size_t n)
{
    uint32_t c = ~0u;
    for (size_t i = 0; i < n; i++) { c ^= p[i]; for (int k = 0; k < 8; k++) c = c >> 1 ^ (c & 1 ? 0x82f63b78u : 0); }
    return ~c;
}
typedef struct { long long v[7]; } trow;
typedef struct { const char *dir; trow *r; int n, side; float q, bq; uint8_t **e[3]; size_t *len[3]; _Atomic int bad, again; } kjob;
static trow *rows(const char *p, int *n, char head[600])
{
    FILE *f = fopen(p, "r");
    char line[600];
    if (!f || !fgets(head, 600, f)) { if (f) fclose(f); return nullptr; }
    int cap = 8192;
    trow *r = malloc((size_t)cap * sizeof *r);
    *n = 0;
    while (fgets(line, sizeof line, f)) {
        if (*n == cap) r = realloc(r, (size_t)(cap *= 2) * sizeof *r);
        long long *v = r[*n].v;
        if (sscanf(line, "%lld %lld %lld %lld %lld %lld %lld", v, v + 1, v + 2, v + 3, v + 4, v + 5, v + 6) == 7) (*n)++;
    }
    fclose(f);
    return r;
}
static int same(int k, const void *in, const uint8_t *e, size_t n, void *out, float q)   /* does chunk e give back what went in? */
{
    if (k == 0 ? volcomp_decode_typed(e, n, out, 2 * VC3, VOLCOMP_DTYPE_I16) : volcomp_decode(e, n, out, VC3)) return 0;
    double d = 0;
    if (k == 0) { for (int o = 0; o < VC3; o++) if (abs(((const int16_t *)in)[o] - ((const int16_t *)out)[o]) > q / 2 + 1) return 0; return 1; }
    if (k == 2) return !memcmp(in, out, VC3);
    for (int o = 0; o < VC3; o++) d += abs(((const uint8_t *)in)[o] - ((const uint8_t *)out)[o]);
    return d <= (q > 1 ? q : 1) * VC3;
}
static void enc1(int64_t i, void *a)
{
    kjob *J = a;
    const int H = J->side / 2, H3 = H * H * H;
    int16_t *q = malloc(2 * (size_t)H3), *Q = malloc(2 * VC3);
    uint8_t *b = malloc(2 * (size_t)H3), *B = malloc(VC3), *G = malloc(VC3), *e = malloc(VOLCOMP_SURFACE_ENCODE_BOUND + VOLCOMP_TYPED_ENCODE_BOUND);
    int16_t *back = malloc(2 * VC3);
    char p[1400];
    snprintf(p, sizeof p, "%s/t%07lld.bin", J->dir, J->r[i].v[0]);
    FILE *f = fopen(p, "rb");
    if (!f || fread(q, 2, (size_t)H3, f) != (size_t)H3 || fread(b, 1, 2 * (size_t)H3, f) != 2 * (size_t)H3) { fprintf(stderr, "uw keep: cannot read %s\n", p), J->bad = 1; goto out; }
    for (int z = 0; z < VC; z++) for (int y = 0; y < VC; y++) for (int x = 0; x < VC; x++) {
        const int o = (z * VC + y) * VC + x, k = ((z < H ? z : H - 1) * H + (y < H ? y : H - 1)) * H + (x < H ? x : H - 1);
        Q[o] = q[k], B[o] = b[k], G[o] = b[H3 + k] ? 255 : 0;
    }
    for (int k = 0; k < 3; k++) {
        size_t n = 0;
        int t = 0;
    more:;
        const volcomp_status s = k == 0 ? volcomp_encode_typed(Q, VOLCOMP_DTYPE_I16, J->q, e, VOLCOMP_TYPED_ENCODE_BOUND, &n) : k == 1 ? volcomp_encode(B, J->bq, e, VOLCOMP_ENCODE_BOUND, &n) : volcomp_mask_encode_lossless(G, e, VOLCOMP_ENCODE_BOUND, &n);
        if (s) { fprintf(stderr, "uw keep: volcomp: %d\n", (int)s), J->bad = 1; goto out; }
        free(J->e[k][i]), memcpy(J->e[k][i] = malloc(n), e, n), J->len[k][i] = n;
        if (!same(k, k == 0 ? (const void *)Q : k == 1 ? B : G, J->e[k][i], n, back, k ? J->bq : J->q)) {
            J->again++;
            if (++t < 3) goto more;
            fprintf(stderr, "uw keep: %s of tile %lld does not come back from its chunk\n", VN[k], J->r[i].v[0]), J->bad = 1;
            goto out;
        }
    }
out:
    if (f) fclose(f);
    free(q), free(Q), free(b), free(B), free(G), free(e), free(back);
}
static int meta(const char *root, float q, float bq, int nz, int ny, const char *head)
{
    char p[1400];
    snprintf(p, sizeof p, "%s/zarr.json", root);
    FILE *f = fopen(p, "w");
    if (!f) return 0;
    fprintf(f, "{\"zarr_format\": 3, \"node_type\": \"group\", \"attributes\": {\"content\": \"tiles of the winding surface model v3; tile (gz, gy, gx) at 128 (gz, gy, gx), 96 cells a side, the rest repeats its edge; origins in tiles/*.tsv\", \"tiles\": \"%.*s\", \"volcomp\": \"%s, format revision %u\"}}\n",
            (int)strcspn(head, "\r\n"), head, VOLCOMP_VERSION_STRING, VOLCOMP_FORMAT_REVISION);
    int ok = !ferror(f);
    ok &= !fclose(f);
    for (int k = 0; k < 3; k++) {
        snprintf(p, sizeof p, "%s/%s", root, VN[k]), mkd(p), snprintf(p, sizeof p, "%s/%s/zarr.json", root, VN[k]);
        if (!(f = fopen(p, "w"))) return 0;
        char c[100];
        if (k < 2) snprintf(c, sizeof c, "\"q\": %g", (double)(k ? bq : q)); else snprintf(c, sizeof c, "\"mode\": \"mask-lossless\", \"q\": 0");
        fprintf(f, "{\"zarr_format\": 3, \"node_type\": \"array\", \"shape\": [%d, %d, %d], \"data_type\": \"%s\", \"chunk_grid\": {\"name\": \"regular\", \"configuration\": {\"chunk_shape\": [%d, %d, %d]}}, "
                   "\"chunk_key_encoding\": {\"name\": \"default\", \"configuration\": {\"separator\": \"/\"}}, \"fill_value\": 0, \"codecs\": [{\"name\": \"sharding_indexed\", \"configuration\": {\"chunk_shape\": [128, 128, 128], "
                   "\"codecs\": [{\"name\": \"volcomp\", \"configuration\": {%s}}], \"index_codecs\": [{\"name\": \"bytes\", \"configuration\": {\"endian\": \"little\"}}, {\"name\": \"crc32c\"}], \"index_location\": \"end\"}}], "
                   "\"attributes\": {\"value\": \"%s\"}, \"dimension_names\": [\"z\", \"y\", \"x\"]}\n",
                nz * VC, ny * VC, ny * VC, k ? "uint8" : "int16", SZ_ * VC, SY * VC, SY * VC, c, k == 0 ? "turns x 2048, up to a sign and a constant a tile" : k == 1 ? "255 x probability of the sheet band" : "255 where the scan is not 0");
        ok &= !ferror(f), ok &= !fclose(f);
    }
    return ok;
}
static int gridn(int n, int S, int st) { return n > S ? 1 + (n - S + st - 1) / st : 1; }
int cmd_keep(int argc, char **argv)
{
    if (argc < 6) return fprintf(stderr, "usage: uw keep TILEDIR ZARR ZA ZB [--q 32] [--bq 4] [--drop 1]\n"), 2;
    const int za = atoi(argv[4]), zb = atoi(argv[5]);
    kjob J = {.dir = argv[2], .q = 32, .bq = 4};
    int drop = 0, ov = 38, n[3] = {0};
    for (int i = 6; i + 1 < argc; i += 2) if (!strcmp(argv[i], "--q")) J.q = (float)atof(argv[i + 1]); else if (!strcmp(argv[i], "--bq")) J.bq = (float)atof(argv[i + 1]); else if (!strcmp(argv[i], "--drop")) drop = atoi(argv[i + 1]); else return 2;
    char p[1400], head[600] = "";
    snprintf(p, sizeof p, "%s/tiles-z%03d-%03d.tsv", argv[2], za, zb);
    J.r = rows(p, &J.n, head);
    const char *c = strstr(head, "(side ");
    if (!J.r || !c || sscanf(c, "(side %d, overlap %d, crop %d %d %d", &J.side, &ov, n, n + 1, n + 2) != 5 || J.side > 2 * VC) return fprintf(stderr, "uw keep: no tiles in %s\n", p), 1;
    const int nz = gridn(n[0], J.side, J.side - ov) + 1, ny = gridn(n[1] > n[2] ? n[1] : n[2], J.side, J.side - ov) + 1;   /* (a shifted grid can have one more) */
    if (za % SZ_ || zb <= za || zb > nz || (zb % SZ_ && zb < nz - 1)) return fprintf(stderr, "uw keep: rows in threes\n"), 2;
    for (int k = 0; k < 3; k++) J.e[k] = calloc((size_t)J.n + 1, sizeof *J.e[k]), J.len[k] = calloc((size_t)J.n + 1, sizeof *J.len[k]);
    uw_par_for(J.n, enc1, &J);
    if (J.again) fprintf(stderr, "uw keep: BAD MEMORY? %d chunks had to be made again\n", J.again);
    if (J.bad) return 1;
    mkd(argv[3]), snprintf(p, sizeof p, "%s/tiles", argv[3]), mkd(p);
    if (!meta(argv[3], J.q, J.bq, nz, ny, head)) return fprintf(stderr, "uw keep: cannot write %s\n", argv[3]), 1;
    double tot[3] = {0};
    const int ns = (ny + SY - 1) / SY;
    int *at = malloc(sizeof *at * NCH);
    for (int s = za / SZ_; s * SZ_ < zb; s++) for (int sy = 0; sy < ns; sy++) for (int sx = 0; sx < ns; sx++) {
        int any = 0;
        for (int i = 0; i < NCH; i++) at[i] = -1;
        for (int i = 0; i < J.n; i++) { const long long *v = J.r[i].v; if (v[1] / SZ_ == s && v[2] / SY == sy && v[3] / SY == sx) at[(v[1] % SZ_ * SY + v[2] % SY) * SY + v[3] % SY] = i, any = 1; }
        if (any) for (int k = 0; k < 3; k++) {
            snprintf(p, sizeof p, "%s/%s/c", argv[3], VN[k]), mkd(p), snprintf(p, sizeof p, "%s/%s/c/%d", argv[3], VN[k], s), mkd(p), snprintf(p, sizeof p, "%s/%s/c/%d/%d", argv[3], VN[k], s, sy), mkd(p);
            snprintf(p, sizeof p, "%s/%s/c/%d/%d/%d", argv[3], VN[k], s, sy, sx);
            FILE *f = fopen(p, "wb");
            uint64_t ix[2 * NCH], o = 0;
            int bad = !f;
            for (int i = 0; i < NCH && !bad; i++) {
                if (at[i] < 0) { ix[2 * i] = ix[2 * i + 1] = ~0ull; continue; }
                const size_t l = J.len[k][at[i]];
                ix[2 * i] = o, ix[2 * i + 1] = l, o += l, bad = fwrite(J.e[k][at[i]], 1, l, f) != l;
            }
            const uint32_t crc = crc32c((const uint8_t *)ix, sizeof ix);
            if (bad || fwrite(ix, 1, sizeof ix, f) != sizeof ix || fwrite(&crc, 4, 1, f) != 1 || fclose(f)) return fprintf(stderr, "uw keep: cannot write %s\n", p), 1;
            tot[k] += (double)o;
        }
    }
    for (int z = za; z < zb; z += SZ_) {   /* a table for each row of shards, as uw unkeep looks for them */
        const int e = z + SZ_ < zb ? z + SZ_ : zb;
        snprintf(p, sizeof p, "%s/tiles/z%03d-%03d.tsv", argv[3], z, e);
        FILE *f = fopen(p, "w");
        if (!f) return fprintf(stderr, "uw keep: cannot write %s\n", p), 1;
        fputs(head, f);
        for (int i = 0; i < J.n; i++) { const long long *v = J.r[i].v; if (v[1] >= z && v[1] < e) fprintf(f, "%lld\t%lld\t%lld\t%lld\t%lld\t%lld\t%lld\n", v[0], v[1], v[2], v[3], v[4], v[5], v[6]); }
        uw_end(f, p);
    }
    if (drop) for (int i = 0; i < J.n; i++) snprintf(p, sizeof p, "%s/t%07lld.bin", argv[2], J.r[i].v[0]), remove(p);
    const double cells = (double)(J.n ? J.n : 1) * pow(J.side / 2, 3) / 8;
    printf("uw keep: rows %d .. %d, %d tiles, %.3f GB; bits a cell: phase %.3f band %.3f mask %.4f\n", za, zb, J.n, (tot[0] + tot[1] + tot[2]) / 1e9, tot[0] / cells, tot[1] / cells, tot[2] / cells);
    return 0;
}

typedef struct { const char *out; int H; const uint8_t *d[3]; uint64_t ix[3][2 * NCH]; size_t n[3]; const trow *r; _Atomic int bad; } ujob;
static void dec1(int64_t i, void *a)
{
    ujob *J = a;
    const long long *v = J->r[i].v;
    const int H = J->H, H3 = H * H * H, c = (int)((v[1] % SZ_ * SY + v[2] % SY) * SY + v[3] % SY);
    int16_t *Q = malloc(2 * VC3), *q = malloc(2 * (size_t)H3);
    uint8_t *B = malloc(2 * VC3), *b = malloc(2 * (size_t)H3);
    int ok = 1;
    for (int k = 0; k < 3; k++) {
        const uint64_t o = J->ix[k][2 * c], l = J->ix[k][2 * c + 1];
        if (o > J->n[k] || l > J->n[k] - o) { ok = 0; break; }
        ok &= !(k ? volcomp_decode(J->d[k] + o, l, B + (k - 1) * VC3, VC3) : volcomp_decode_typed(J->d[0] + o, l, Q, 2 * VC3, VOLCOMP_DTYPE_I16));
    }
    if (ok) for (int z = 0; z < H; z++) for (int y = 0; y < H; y++) for (int x = 0; x < H; x++) { const int o = (z * VC + y) * VC + x, k = (z * H + y) * H + x; q[k] = Q[o], b[k] = B[o], b[H3 + k] = B[VC3 + o] != 0; }
    char p[1400];
    snprintf(p, sizeof p, "%s/t%07lld.bin", J->out, v[0]);
    FILE *f = ok ? fopen(p, "wb") : nullptr;
    if (!f || fwrite(q, 2, (size_t)H3, f) != (size_t)H3 || fwrite(b, 1, 2 * (size_t)H3, f) != 2 * (size_t)H3 || fclose(f)) fprintf(stderr, "uw unkeep: %s: %s\n", p, ok ? "cannot write" : "its chunk is broken"), J->bad = 1;
    free(Q), free(q), free(B), free(b);
}
static void snd1(int64_t i, void *a)
{
    ujob *J = a;
    const long long *v = J->r[i].v;
    const int c = (int)((v[1] % SZ_ * SY + v[2] % SY) * SY + v[3] % SY);
    int16_t *Q = malloc(2 * VC3);
    for (int k = 0; k < 3; k++) {
        const uint64_t o = J->ix[k][2 * c], l = J->ix[k][2 * c + 1];
        if (o > J->n[k] || l > J->n[k] - o || (k ? volcomp_decode(J->d[k] + o, l, (uint8_t *)Q, VC3) : volcomp_decode_typed(J->d[0] + o, l, Q, 2 * VC3, VOLCOMP_DTYPE_I16))) printf("broken: %s of tile %lld at %lld %lld %lld\n", VN[k], v[0], v[1], v[2], v[3]), J->bad++;
    }
    free(Q);
}
static int unkeep(const char *zarr, const char *out, int za, int zb);
typedef struct { const char *d[2]; const trow *r; double *off; int H; } pjob;
static int chunk(const char *d, int k, const long long *v, void *out)
{
    char p[1400];
    snprintf(p, sizeof p, "%s/%s/c/%lld/%lld/%lld", d, VN[k], v[1] / SZ_, v[2] / SY, v[3] / SY);
    const long c = (long)((v[1] % SZ_ * SY + v[2] % SY) * SY + v[3] % SY);
    uint64_t ix[2];
    FILE *f = fopen(p, "rb");
    uint8_t *e = nullptr;
    const int ok = f && !fseek(f, -(long)(16 * NCH + 4) + 16 * c, SEEK_END) && fread(ix, 16, 1, f) == 1 && ix[1] < 1u << 26 && !fseek(f, (long)ix[0], SEEK_SET) && (e = malloc(ix[1] + 1)) && fread(e, 1, ix[1], f) == ix[1] &&
        !(k ? volcomp_decode(e, ix[1], out, VC3) : volcomp_decode_typed(e, ix[1], out, 2 * VC3, VOLCOMP_DTYPE_I16));
    if (f) fclose(f);
    free(e);
    return ok;
}
static void two1(int64_t i, void *a)   /* off: -1: not in both; -2: broken in one; else the share of band cells that differ */
{
    pjob *J = a;
    int16_t *q[2];
    uint8_t *b[2];
    int ok = 1;
    for (int k = 0; k < 2; k++) q[k] = malloc(2 * VC3), b[k] = malloc(VC3), ok &= chunk(J->d[k], 1, J->r[i].v, b[k]) && chunk(J->d[k], 0, J->r[i].v, q[k]);
    long n = 0, m = 0;
    if (ok) for (int z = 0; z < J->H; z++) for (int y = 0; y < J->H; y++) for (int x = 0; x < J->H; x++) { const int o = (z * VC + y) * VC + x; if (b[0][o] > 127 || b[1][o] > 127) n++, m += abs(q[0][o] - q[1][o]) > 102 || (b[0][o] > 127 ? b[1][o] < 64 : b[0][o] < 64); }
    J->off[i] = ok ? n ? (double)m / (double)n : 0 : -2;
    for (int k = 0; k < 2; k++) free(q[k]), free(b[k]);
}
static int byidx(const void *a, const void *b) { const long long x = ((const trow *)a)->v[0], y = ((const trow *)b)->v[0]; return (x > y) - (x < y); }
static int two(const char *a, const char *b)
{
    int tot = 0, broken = 0, far = 0;
    double sum = 0;
    for (int za = 0; za < 1 << 12; za += SZ_) {
        trow *r[2] = {nullptr, nullptr};
        int n[2] = {0, 0}, m = 0;
        char p[1400], head[600];
        for (int k = 0; k < 2; k++) for (int e = za + SZ_; e > za && !r[k]; e--) snprintf(p, sizeof p, "%s/tiles/z%03d-%03d.tsv", k ? b : a, za, e), r[k] = rows(p, &n[k], head);
        if (r[0] && r[1]) {
            for (int k = 0; k < 2; k++) qsort(r[k], (size_t)n[k], sizeof(trow), byidx);   /* (uw unkeep writes them shard by shard) */
            for (int i = 0, j = 0; i < n[0]; i++) { while (j < n[1] && r[1][j].v[0] < r[0][i].v[0]) j++; if (j < n[1] && !memcmp(&r[1][j], &r[0][i], sizeof(trow))) r[0][m++] = r[0][i]; }
            pjob J = {.d = {a, b}, .r = r[0], .off = calloc((size_t)m + 1, sizeof(double)), .H = atoi(strstr(head, "(side ") + 6) / 2};
            uw_par_for(m, two1, &J);
            for (int i = 0; i < m; i++) {
                if (J.off[i] < 0) broken++; else sum += J.off[i], far += J.off[i] > .01;
                if (J.off[i] < 0 || J.off[i] > .01) printf("tile %lld at %lld %lld %lld: %s %.4f\n", r[0][i].v[0], r[0][i].v[1], r[0][i].v[2], r[0][i].v[3], J.off[i] < 0 ? "broken in one" : "differs on", J.off[i]);
            }
            free(J.off), tot += m;
            if (m != n[0] || m != n[1]) printf("rows from %d: %d and %d tiles, %d in both\n", za, n[0], n[1], m);
        }
        free(r[0]), free(r[1]);
    }
    printf("uw sound: %d tiles in both, %d broken in one, %d differ on more than .01 of the band; on the mean over tiles: %.6f\n", tot, broken, far, sum / (tot - broken > 0 ? tot - broken : 1));
    return tot == 0;
}
int cmd_sound(int argc, char **argv)
{
    if (argc < 3) return fprintf(stderr, "usage: uw sound ZARR [OTHER]\n"), 2;
    if (argc > 3) return two(argv[2], argv[3]);
    return unkeep(argv[2], nullptr, 0, 1 << 20);
}
int cmd_unkeep(int argc, char **argv)
{
    if (argc < 6) return fprintf(stderr, "usage: uw unkeep ZARR TILEDIR ZA ZB\n"), 2;
    return unkeep(argv[2], argv[3], atoi(argv[4]) / SZ_ * SZ_, atoi(argv[5]));
}
static int unkeep(const char *zarr, const char *out, int za, int zb)   /* out: null: only look whether every chunk unpacks */
{
    int tot = 0, bad = 0;
    if (out) mkd(out);
    for (; za < zb; za += SZ_) {
        char p[1400], head[600];
        int n = 0, side = 0, e = za + SZ_;
        trow *r = nullptr;
        for (; e > za && !r; e--) snprintf(p, sizeof p, "%s/tiles/z%03d-%03d.tsv", zarr, za, e), r = rows(p, &n, head);
        e++;
        if (!r && !out && tot) break;
        if (!r || !strstr(head, "(side ") || (side = atoi(strstr(head, "(side ") + 6)) < 2 || side > 2 * VC) return fprintf(stderr, "uw unkeep: no tiles for row %d in %s\n", za, zarr), 1;
        for (int i = 0; i < n;) {   /* shard by shard: the rows are sorted by z, y, x, so take what falls in the first one's */
            const long long sy = r[i].v[2] / SY, sx = r[i].v[3] / SY;
            int m = i;
            for (int k = i; k < n; k++) if (r[k].v[2] / SY == sy && r[k].v[3] / SY == sx) { const trow t = r[k]; r[k] = r[m], r[m++] = t; }
            ujob J = {.out = out, .H = side / 2, .r = r + i};
            for (int k = 0; k < 3; k++) {
                snprintf(p, sizeof p, "%s/%s/c/%d/%lld/%lld", zarr, VN[k], za / SZ_, sy, sx);
                FILE *f = fopen(p, "rb");
                struct stat sb;
                if (!f || stat(p, &sb) || (size_t)sb.st_size < sizeof J.ix[k] + 4) return fprintf(stderr, "uw unkeep: cannot read %s\n", p), 1;
                uint8_t *d = malloc((size_t)sb.st_size);
                uint32_t crc;
                J.n[k] = (size_t)sb.st_size - sizeof J.ix[k] - 4;
                if (fread(d, 1, (size_t)sb.st_size, f) != (size_t)sb.st_size) return fprintf(stderr, "uw unkeep: cannot read %s\n", p), 1;
                memcpy(J.ix[k], d + J.n[k], sizeof J.ix[k]), memcpy(&crc, d + J.n[k] + sizeof J.ix[k], 4), J.d[k] = d, fclose(f);
                if (crc != crc32c((const uint8_t *)J.ix[k], sizeof J.ix[k])) return fprintf(stderr, "uw unkeep: %s: a broken index\n", p), 1;
            }
            uw_par_for(m - i, out ? dec1 : snd1, &J);
            for (int k = 0; k < 3; k++) free((void *)J.d[k]);
            if (J.bad && out) return 1;
            bad += J.bad, i = m;
        }
        tot += n;
        if (!out) { free(r); continue; }
        snprintf(p, sizeof p, "%s/tiles-z%03d-%03d.tsv", out, za, e);
        FILE *f = fopen(p, "w");
        if (!f) return fprintf(stderr, "uw unkeep: cannot write %s\n", p), 1;
        fputs(head, f);
        for (int i = 0; i < n; i++) { const long long *v = r[i].v; fprintf(f, "%lld\t%lld\t%lld\t%lld\t%lld\t%lld\t%lld\n", v[0], v[1], v[2], v[3], v[4], v[5], v[6]); }
        uw_end(f, p), free(r);
    }
    if (out) printf("uw unkeep: %d tiles -> %s\n", tot, out); else printf("uw sound: %d tiles in %s, %d broken chunks\n", tot, zarr, bad);
    return bad > 0;
}
