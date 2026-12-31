/* uw pack SLAB OUT.wv --org Z,Y,X --dim NZ,NY,NX [--tail FILE] [--last 1]
   a dense slab (uw fill's SLAB.w.i32, SLAB.k.u8) added to the winding volume of a whole scroll. --tail: the last planes of the slab before, kept there between the calls; where two slabs share planes the one goes over into the other, evenly:
   both rise outwards, so what lies between does. All slabs need the same Y, X, NY, NX and come in order. How far two slabs were apart is said. OUT.wv.d/zZZZZZ: a file a layer of 64 planes.
   uw slab: a slab from the strip to here in one go (at the end of this file).
   uw unpack OUT.wv OUT --org Z,Y,X --dim NZ,NY,NX: a window of it again, OUT.w.i32 and OUT.k.u8 as uw fill's.
   uw at OUT.wv POINTS OUT: the winding at points (float32 z, y, x in voxels): 8 bytes a point: float32 winding (the cell's own; nan: outside), uint8 kind, 3 empty.
   A layer: 8 int64 (first plane, planes, NY, NX, chunk side 64, 256 steps a turn, first voxel y, x), the chunks' ends (int64 each), then the chunks: zstd over [the first value, int32; values less their neighbours' (z, y, x, one after the other), int16, low bytes and
   then high bytes; kinds, uint8]. Values: winding x 256, cells of 2 voxels. Kinds: 1 read from the strip, 4 by v3's phase, 2 filled, 3 read but overruled; +16 eased, +32 falls outwards, +64 flat. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <zstd.h>
#include "uwout.h"
#include "uwpar.h"
enum { S = 64 };
static int64_t O[3], D[3], NC, CY, CX; static int32_t **W; static uint8_t **K;   /* plane by plane, wherever they lie */
extern bool uw_hand; extern int32_t *uw_w; extern uint8_t *uw_k;
 static uint8_t **Z; static size_t *ZN; static const char *DIRN;
static _Noreturn void die(const char *a, const char *b) { fprintf(stderr, "uw pack: %s %s\n", a, b), exit(1); }
static void *xm(size_t n) { void *p = calloc(n ? n : 1, 1); if (!p) die("no memory", ""); return p; }
static void three(const char *s, int64_t *v) { long long a, b, c; if (sscanf(s, "%lld,%lld,%lld", &a, &b, &c) != 3) die("three numbers, not", s); v[0] = a, v[1] = b, v[2] = c; }
static FILE *in(const char *a, const char *b) { char p[900]; snprintf(p, sizeof p, "%s%s", a, b); FILE *f = fopen(p, "rb"); if (!f) die("cannot read", p); return f; }
static inline int32_t q8(int32_t w) { return (w + 128) >> 8; }   /* turns x 65536 -> x 256 */
/* the first planes of W and K, one layer, as chunks */
static void chunk_(int64_t c, void *v)
{
    const int64_t nz = *(int64_t *)v, y0 = c / CX * S, x0 = c % CX * S; static _Thread_local int32_t *a; static _Thread_local uint8_t *b; static _Thread_local ZSTD_CCtx *zc; const size_t M = S * S * S; if (!a) a = xm(4 * M), b = xm(3 * M + 4), zc = ZSTD_createCCtx();
    for (int64_t z = 0; z < S; z++) for (int64_t y = 0; y < S; y++) for (int64_t x = 0; x < S; x++) {   /* (over the rim the last value again) */
        const int64_t zz = z < nz ? z : nz - 1, i = (y0 + y < D[1] ? y0 + y : D[1] - 1) * D[2] + (x0 + x < D[2] ? x0 + x : D[2] - 1), o = (z * S + y) * S + x; a[o] = q8(W[zz][i]), b[4 + 2 * M + (size_t)o] = K[zz][i];
    }
    memcpy(b, a, 4);
    for (int64_t o = S * S * S - 1; o >= 0; o--) { const int64_t x = o % S, y = o / S % S; const int32_t e = x ? a[o - 1] : y ? a[o - S] : o ? a[o - S * S] : a[0]; const int32_t d = a[o] - e; if (d > 32767 || d < -32768) die("a jump of over 128 turns between neighbours", ""); b[4 + o] = (uint8_t)d, b[4 + (int64_t)M + o] = (uint8_t)((uint32_t)d >> 8); }
    const size_t cap = ZSTD_compressBound(3 * M + 4); Z[c] = xm(cap); ZN[c] = ZSTD_compressCCtx(zc, Z[c], cap, b, 3 * M + 4, 3); if (ZSTD_isError(ZN[c])) die("zstd:", ZSTD_getErrorName(ZN[c]));
}
static int64_t layer(int64_t plane, int64_t nz)
{
    Z = xm(sizeof *Z * (size_t)NC), ZN = xm(sizeof *ZN * (size_t)NC); uw_par_for(NC, chunk_, &nz); char p[900]; snprintf(p, sizeof p, "%s.d/z%05lld", DIRN, (long long)plane);
    FILE *f = uw_new(p, "wb"); const int64_t h[8] = {plane, nz, D[1], D[2], S, 256, O[1], O[2]}; fwrite(h, 8, 8, f); int64_t e = 0; for (int64_t c = 0; c < NC; c++) e += (int64_t)ZN[c], fwrite(&e, 8, 1, f); for (int64_t c = 0; c < NC; c++) fwrite(Z[c], 1, ZN[c], f), free(Z[c]); uw_end(f, p); free(Z), free(ZN); return e;
}
typedef int64_t eight[8]; static eight *BL; static int64_t BLs; static const int32_t *BLw; static const uint8_t *BLk;
static void blend_(int64_t z, void *v)   /* a shared plane: from the slab before over into this one */
{
    (void)v; const int64_t P = D[1] * D[2]; int32_t *w = W[z]; uint8_t *k = K[z]; const int32_t *a = BLw + z * P; const uint8_t *b = BLk + z * P; int64_t m[8] = {0}; const double u = ((double)z + .5) / (double)BLs;
    for (int64_t i = 0; i < P; i++) { const int64_t d = llabs((int64_t)w[i] - a[i]); const int r = (k[i] & 15) == 2 || (b[i] & 15) == 2 ? 4 : 0; m[r]++, m[r + 1] += d > 6554, m[r + 2] += d > 16384, m[r + 3] += d > 32768; w[i] = (int32_t)llrint(a[i] + u * ((double)w[i] - a[i])); if (!(u > .5)) k[i] = b[i]; }
    memcpy(BL[z], m, sizeof m);
}
int cmd_pack(int argc, char **argv);
int cmd_pack(int argc, char **argv)
{
    const char *tn = nullptr; bool last = false; if (argc < 4) return fprintf(stderr, "usage: the head of uwdense.c\n"), 2; DIRN = argv[3];
    for (int i = 4; i + 1 < argc; i += 2) if (!strcmp(argv[i], "--org")) three(argv[i + 1], O); else if (!strcmp(argv[i], "--dim")) three(argv[i + 1], D); else if (!strcmp(argv[i], "--tail")) tn = argv[i + 1]; else if (!strcmp(argv[i], "--last")) last = atoi(argv[i + 1]) != 0; else die("what is", argv[i]);
    for (int a = 0; a < 3; a++) D[a] /= 2; if (D[0] < 1 || O[0] % 2) die("--org (even) and --dim are needed", ""); CY = (D[1] + S - 1) / S, CX = (D[2] + S - 1) / S, NC = CY * CX;
    char p[900]; snprintf(p, sizeof p, "%s.d", DIRN);
    mkdir(p, 0775);
    const int64_t P = D[1] * D[2]; int64_t z0 = O[0] / 2, have = 0, th[8] = {0}; FILE *t = tn ? fopen(tn, "rb") : nullptr; int64_t lead = 0;
    if (t) { if (fread(th, 8, 8, t) != 8 || th[2] != D[1] || th[3] != D[2] || th[4] != O[1] || th[5] != O[2]) die("another scroll's tail:", tn); have = th[1], lead = z0 - th[0]; if (lead < 0 || lead > have) die("planes are missing between two slabs", ""); }
    /* planes th[0] .. are the tail's (some settled, waiting for a full layer, then the shared ones), then this slab's */
    const int64_t n = lead + D[0], sh = have - lead; int32_t **W0 = xm(sizeof *W0 * (size_t)n), *tw = nullptr, *sw = uw_w; uint8_t **K0 = xm(sizeof *K0 * (size_t)n), *tk = nullptr, *sk = uw_k;
    if (t) { tw = xm(4 * (size_t)(have * P)), tk = xm((size_t)(have * P)); if (fread(tw, 4, (size_t)(have * P), t) != (size_t)(have * P) || fread(tk, 1, (size_t)(have * P), t) != (size_t)(have * P)) die("short:", tn); fclose(t); } else th[0] = z0;
    if (!uw_hand) { sw = xm(4 * (size_t)(D[0] * P)), sk = xm((size_t)(D[0] * P)); FILE *f = in(argv[2], ".w.i32"), *g = in(argv[2], ".k.u8"); if (fread(sw, 4, (size_t)(D[0] * P), f) != (size_t)(D[0] * P) || fread(sk, 1, (size_t)(D[0] * P), g) != (size_t)(D[0] * P)) die("too short:", argv[2]); fclose(f), fclose(g); }
    for (int64_t z = 0; z < n; z++) if (z < lead) W0[z] = tw + z * P, K0[z] = tk + z * P; else W0[z] = sw + (z - lead) * P, K0[z] = sk + (z - lead) * P;
    BL = xm(sizeof *BL * (size_t)(sh > 0 ? sh : 1)), BLw = tw + lead * P, BLk = tk + lead * P, BLs = sh; W = W0 + lead, K = K0 + lead; if (sh > 0) uw_par_for(sh, blend_, nullptr); int64_t m[2][4] = {0}; for (int64_t z = 0; z < sh; z++) for (int r = 0; r < 8; r++) m[r / 4][r % 4] += BL[z][r];
    if (sh > 0) printf("uw pack: %lld planes shared with the slab before; apart by over .1 turn, .25, .5: read cells %.4f %.4f %.4f, filled ones %.4f %.4f %.4f\n", (long long)sh, (double)m[0][1] / (double)m[0][0], (double)m[0][2] / (double)m[0][0], (double)m[0][3] / (double)m[0][0], (double)m[1][1] / (double)(m[1][0] + 1), (double)m[1][2] / (double)(m[1][0] + 1), (double)m[1][3] / (double)(m[1][0] + 1));
    const int64_t keep = last ? 0 : 64; int64_t at = 0, bytes = 0, layers = 0;   /* 64 planes: what the next slab shares */
    while (n - at > keep && (n - at - keep >= S || last)) { const int64_t c = n - at < S ? n - at : S; W = W0 + at, K = K0 + at; bytes += layer(th[0] + at, c), layers++, at += c; }
    if (tn && !last) { snprintf(p, sizeof p, "%s", tn); FILE *o = uw_new(p, "wb"); const int64_t h[8] = {th[0] + at, n - at, D[1], D[2], O[1], O[2], 0, 0}; fwrite(h, 8, 8, o); for (int64_t z = at; z < n; z++) fwrite(W0[z], 4, (size_t)P, o); for (int64_t z = at; z < n; z++) fwrite(K0[z], 1, (size_t)P, o); uw_end(o, p); }
    printf("uw pack: planes %lld to %lld, %lld layers, %.1f MB, %.3f bits a cell\n", (long long)th[0], (long long)(th[0] + at), (long long)layers, (double)bytes / 1e6, at ? 8. * (double)bytes / (double)(at * P) : 0.); return 0;
}
int cmd_unpack(int argc, char **argv);
int cmd_unpack(int argc, char **argv)
{
    if (argc < 8) return fprintf(stderr, "usage: the head of uwdense.c\n"), 2; for (int i = 4; i + 1 < argc; i += 2) if (!strcmp(argv[i], "--org")) three(argv[i + 1], O); else if (!strcmp(argv[i], "--dim")) three(argv[i + 1], D); else die("what is", argv[i]);
    const size_t M = S * S * S; uint8_t *b = xm(3 * M + 4); int32_t *a = xm(4 * M); for (int k = 0; k < 3; k++) D[k] /= 2; const int64_t n = D[0] * D[1] * D[2]; int32_t *W = xm(4 * (size_t)n); uint8_t *K = xm((size_t)n); for (int64_t i = 0; i < n; i++) W[i] = INT32_MIN;
    int64_t z = O[0] / 2, first = -1; const int64_t z1 = z + D[0];
    while (z < z1) {
        FILE *f = nullptr; char p[900]; int64_t h[8]; for (int64_t q = first < 0 ? z : first; q > z - S && q >= 0 && !f; q--) { snprintf(p, sizeof p, "%s.d/z%05lld", argv[2], (long long)q); f = fopen(p, "rb"); } if (!f) die("no layer holds a plane asked for of", argv[2]);
        if (fread(h, 8, 8, f) != 8) die("short:", p); const int64_t cy = (h[2] + S - 1) / S, cx = (h[3] + S - 1) / S, y0 = (O[1] - h[6]) / 2, x0 = (O[2] - h[7]) / 2; int64_t *e = xm(8 * (size_t)(cy * cx + 1)); if (fread(e + 1, 8, (size_t)(cy * cx), f) != (size_t)(cy * cx)) die("short:", p); const int64_t base = 64 + 8 * cy * cx;
        for (int64_t c = 0; c < cy * cx; c++) {
            const int64_t y = c / cx * S - y0, x = c % cx * S - x0; if (y >= D[1] || x >= D[2] || y + S <= 0 || x + S <= 0) continue; const size_t s = (size_t)(e[c + 1] - e[c]); uint8_t *zb = xm(s); fseeko(f, base + e[c], SEEK_SET); if (fread(zb, 1, s, f) != s || ZSTD_decompress(b, 3 * M + 4, zb, s) != 3 * M + 4) die("does not unpack:", p); free(zb);
            memcpy(a, b, 4); for (int64_t o = 0; o < (int64_t)M; o++) { const int64_t xx = o % S, yy = o / S % S; const int32_t v = xx ? a[o - 1] : yy ? a[o - S] : o ? a[o - S * S] : a[0]; a[o] = v + (int16_t)(b[4 + o] | b[4 + (int64_t)M + o] << 8); }
            for (int64_t q = 0; q < h[1]; q++) for (int64_t r = 0; r < S; r++) for (int64_t t = 0; t < S; t++) { const int64_t g = h[0] + q - O[0] / 2, u = y + r, v = x + t; if (g < 0 || g >= D[0] || u < 0 || u >= D[1] || v < 0 || v >= D[2] || u + y0 >= h[2] || v + x0 >= h[3]) continue; const int64_t i = (g * D[1] + u) * D[2] + v, o = (q * S + r) * S + t; W[i] = a[o] * 256, K[i] = b[4 + 2 * (int64_t)M + o]; }
        }
        z = first = h[0] + h[1]; fclose(f), free(e);
    }
    char p[900]; snprintf(p, sizeof p, "%s.w.i32", argv[3]); FILE *o = uw_new(p, "wb"); fwrite(W, 4, (size_t)n, o), uw_end(o, p); snprintf(p, sizeof p, "%s.k.u8", argv[3]); o = uw_new(p, "wb"), fwrite(K, 1, (size_t)n, o), uw_end(o, p); return 0;
}
/* ---- at points ---- */
typedef struct { int64_t key, i; } atk; typedef struct { float w; uint8_t k, e[3]; } ato;
static int byk(const void *a, const void *b) { const atk *x = a, *y = b; return x->key != y->key ? (x->key > y->key) - (x->key < y->key) : (x->i > y->i) - (x->i < y->i); }
static atk *AK; static ato *AO; static float (*AP)[3]; static int64_t *AS; static char LF[900]; static int64_t LH[8], *LE;
static void at_(int64_t c, void *v)   /* the points of one chunk */
{
    (void)v; const int64_t a = AS[c], b = AS[c + 1]; if (a == b) return; static _Thread_local uint8_t *u; static _Thread_local int32_t *q; const size_t M = S * S * S; if (!u) u = xm(3 * M + 4), q = xm(4 * M);
    const int64_t cx = (LH[3] + S - 1) / S, cy = (LH[2] + S - 1) / S; const size_t s = (size_t)(LE[c + 1] - LE[c]); uint8_t *zb = xm(s); FILE *f = fopen(LF, "rb"); fseeko(f, 64 + 8 * cy * cx + LE[c], SEEK_SET); if (fread(zb, 1, s, f) != s || ZSTD_decompress(u, 3 * M + 4, zb, s) != 3 * M + 4) die("does not unpack:", LF); fclose(f), free(zb);
    memcpy(q, u, 4); for (int64_t o = 0; o < (int64_t)M; o++) { const int64_t x = o % S, y = o / S % S; q[o] = (x ? q[o - 1] : y ? q[o - S] : o ? q[o - S * S] : q[0]) + (int16_t)(u[4 + o] | u[4 + (int64_t)M + o] << 8); }
    for (int64_t j = a; j < b; j++) { const float *p = AP[AK[j].i]; int64_t w[3]; for (int k = 0; k < 3; k++) w[k] = (int64_t)floorf((p[k] + .5f) / 2) - (k ? LH[5 + k] / 2 : LH[0]); const int64_t o = (w[0] * S + w[1] % S) * S + w[2] % S; AO[AK[j].i].w = (float)q[o] / 256, AO[AK[j].i].k = u[4 + 2 * M + (size_t)o]; }
}
int cmd_at(int argc, char **argv);
int cmd_at(int argc, char **argv)
{
    if (argc != 5) return fprintf(stderr, "usage: the head of uwdense.c\n"), 2; FILE *f = in(argv[3], ""); fseeko(f, 0, SEEK_END); const int64_t n = ftello(f) / 12; rewind(f); AP = xm(12 * (size_t)n); if (fread(AP, 12, (size_t)n, f) != (size_t)n) die("short:", argv[3]); fclose(f);
    AK = xm(sizeof *AK * (size_t)n), AO = xm(sizeof *AO * (size_t)n); for (int64_t i = 0; i < n; i++) AO[i].w = NAN; int64_t got = 0;
    for (int64_t pl = 0; pl < 100000;) {   /* layer by layer */
        snprintf(LF, sizeof LF, "%s.d/z%05lld", argv[2], (long long)pl); if (!(f = fopen(LF, "rb"))) { pl++; continue; } if (fread(LH, 8, 8, f) != 8) die("short:", LF); const int64_t cy = (LH[2] + S - 1) / S, cx = (LH[3] + S - 1) / S; NC = cy * cx; LE = xm(8 * (size_t)(NC + 1)); if (fread(LE + 1, 8, (size_t)NC, f) != (size_t)NC) die("short:", LF); fclose(f);
        int64_t m = 0; for (int64_t i = 0; i < n; i++) { int64_t w[3]; for (int k = 0; k < 3; k++) w[k] = (int64_t)floorf((AP[i][k] + .5f) / 2) - (k ? LH[5 + k] / 2 : LH[0]); if (w[0] >= 0 && w[0] < LH[1] && w[1] >= 0 && w[1] < LH[2] && w[2] >= 0 && w[2] < LH[3]) AK[m++] = (atk){w[1] / S * cx + w[2] / S, i}; }
        qsort(AK, (size_t)m, sizeof *AK, byk); AS = xm(8 * (size_t)(NC + 2)); for (int64_t c = 0, j = 0; c <= NC; c++) { while (j < m && AK[j].key < c) j++; AS[c] = j; } uw_par_for(NC, at_, nullptr); got += m; pl = LH[0] + LH[1]; free(AS), free(LE);
    }
    f = uw_new(argv[4], "wb"); fwrite(AO, sizeof *AO, (size_t)n, f), uw_end(f, argv[4]); printf("uw at: %lld of %lld points lie in the volume\n", (long long)got, (long long)n); return 0;
}
/* uw slab NODES NUMBERS OUT.wv --org Z,Y,X --dim NZ,NY,NX --umb FILE --phase DIR --coarse F.f32 --rise N --tail FILE [--sense -1] [--last 1]
   uw pair, uw fill and uw pack of one slab in one go: nothing between them goes over the disk, and v3's phase is unpacked meanwhile */
int cmd_pair(int argc, char **argv), cmd_fill(int argc, char **argv), cmd_slab(int argc, char **argv); int8_t *uw_phase(const char *dir, const int64_t o[3], const int64_t n[3]); extern int8_t *uw_p; void uw_phase_wait(void);
static pthread_t PT; static const char *PD; static int64_t PO[3], PZ[3]; static bool PON;
static void *phase_(void *v) { (void)v; uw_p = uw_phase(PD, PO, PZ); return nullptr; }
void uw_phase_wait(void) { if (PON) pthread_join(PT, nullptr), PON = false; }
int cmd_slab(int argc, char **argv)
{
    char *pa[40] = {argv[0], argv[1]}, *fi[40] = {argv[0], argv[1], "-", "-"}, *pk[40] = {argv[0], argv[1], "-"}; int np = 5, nf = 4, nk = 4; if (argc < 7) return fprintf(stderr, "usage: the tail of uwdense.c\n"), 2; pa[2] = argv[2], pa[3] = argv[3], pa[4] = "-", pk[3] = argv[4];
    for (int i = 5; i + 1 < argc && i < 33; i += 2) {
        char *k = argv[i], *v = argv[i + 1]; const bool box = !strcmp(k, "--org") || !strcmp(k, "--dim"), both = box || !strcmp(k, "--umb") || !strcmp(k, "--sense");
        if (!strcmp(k, "--org")) three(v, PO); if (!strcmp(k, "--dim")) { three(v, PZ); for (int a = 0; a < 3; a++) PZ[a] /= 2; } if (!strcmp(k, "--phase")) PD = v;
        if (both) pa[np++] = k, pa[np++] = v; if (box || !strcmp(k, "--tail") || !strcmp(k, "--last")) pk[nk++] = k, pk[nk++] = v; if (both || (strcmp(k, "--tail") && strcmp(k, "--last"))) fi[nf++] = k, fi[nf++] = v;
    }
    uw_hand = true; if (PD) PON = !pthread_create(&PT, nullptr, phase_, nullptr); int r = cmd_pair(np, pa); if (!r) r = cmd_fill(nf, fi); if (!r) r = cmd_pack(nk, pk); return r;
}
