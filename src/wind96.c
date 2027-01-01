/* wind96: a winding net of our own from random weights, taught by dense winding volumes (tools/uw: uw dense, uw slab), at the scans' own 8 to 10 um. A large cube of the scan in, one number a cell of 4 voxels out:
   how many turns out it lies. Nothing else is asked: papyrus is what is bright, and the written face of a wrap is where its papyrus begins, seen from the scroll's middle.

     wind96 train LIST OUT --net W0,..W5/D0,..D5/U0,..U4 [--p 512] [--steps 20000] [--lr 1e-3] [--warmup 300] [--seed 1] [--workers 6] [--save 1000] [--every 500 (a score on the val places)] [--valn 12] [--from CKPT] [--ema .999]
                   [--scale .15] [--grey .2] [--fillw 0: the weight of cells whose turn is unsure: by v3's phase, or filled] [--minutes 0] [--loss FAR,D2,D6,D16,D48,STEP (.1,1,.5,.25,.1,1)] [--phase 1] [--opt adamw|muon [--alr 3e-4]] [--solve 0] [--fixed N: the same N crops over and over: can it learn them at all]
     wind96 dry LIST OUT N [the same] [--places 1: the val places]        no net: the first N crops, their figures, and OUT/crop-K.{u8,f32,w8,ax}
     wind96 score LIST|DIR OUT --from CKPT [the same]                         the val places once: the figures, and each answer as OUT/answer-K.f32: U, then the second answer, cosines and sines
     wind96 grey SCAN                        the grey between air and papyrus, for LIST
     wind96 grad LIST|DIR|- OUT [--from CKPT] [the same]   the loss and every parameter's gradient at the val places (DIR: on the crops dry wrote there, --valn of them; -: on made numbers), OUT/grad-K.f32 (tools/gradcmp.py: two such folders): is a faster step still the same step
     wind96 time --net .. --p 1024           memory and ms a step on made numbers: 12 steps (--steps N), or --reads N: that many answers with no training (tools/bench/windbench.sh: two programs or settings in turns)
     --heads SCALE,EDGE,DIR,SURE,FIBRES (0,0,0,0,0)   weights of more to learn by: the turns on cells of 32, 16 and 8 voxels (under the answer), where a wrap ends, which way is outwards, whether the answer may be trusted (also given to score: it is the last map of an answer), the fibres' layer
     --aug BEND,HOLES,GREY (0,0,0)           shares of the training crops, 0 to 1, that are bent (src/windaug.h), have pieces taken out, are sharpened or blurred, get another gamma, get noise (GREY: each of the three by itself)
     --deep W6,W7/D6,D7/U6 (0,0/0,0/0)       one or two levels more under the net, cells of 128 and 256 voxels; also on a net trained without them (--from, last.nwc)
     --soft 1                                the scan's voxels averaged 2 x 2 x 2 before the net sees them: what 19.2 um would show
     --reach R1,R2,.. (score)                the same places again with all that lies further than R voxels from the middle taken away (blank-R) or another place's (other-R): with --inner 128, how far the net really looks
     --w8 C (0: none; score and time --reads)  the levels of C channels or more read with their convolutions' operands as 8-bit floats, a scale to 32 channels; for a card with 8-bit products (Blackwell). On six real crops, 64 or more: .04 to .06 turn
                                             (rms) off the answer in full f32, where bf16 is .005 off; the val figures within .3 of a point. Not for a score that is compared with one in bf16
     --at FILE (score, dry): the val places are the cubes with these corners, z y x in voxels, a line each, in the first scroll of LIST, whatever is kept back: for answers on neighbours that overlap
     --rim R: the val places' middles stay R voxels inside the boxes kept back (P / 2), --inner N: a score on the middle N^3 of them too: so nets of two crop sizes are judged on the same ground (both with the larger one's R and the smaller one's N)
     LIST: a line a scroll: NAME SCAN VOLUME LINE SENSE PAPYRUS WEIGHT [HOLD]: the scan's level as a zarr, the volume (VOLUME.zarr, windzarr's, or VOLUME.d, uw dense's layers), the centre line (z y x in voxels), +1 or -1, the grey from which a voxel is papyrus, its share of the crops, a file
           of boxes z0 y0 x0 z1 y1 x1 in voxels: no crop for training touches one; the val crops lie in them. A line "mask FILE" in it: a byte a block of 64 voxels, zstd, 1: no crop may hold any of it (where the turns may be miscounted)

   The volume says W, turns x 256, on cells of 2 voxels: smooth everywhere, rising outwards; a sheet is where W - SENSE angle / 2 pi is whole. The net's answer U is asked for F = W - T, T the angle from the crop's own middle
   times SENSE: so the sheets of one crop are the whole numbers of U, but for one shift a crop, which is not asked. The middle line is told to the net: how far off it is, and T. Only a crop with the line in it has a cut (opposite its middle), where nothing is asked.
   The answer is a plain U-Net's last map. Loss: U less F, less its mean, and its differences 2, 6, 16 and 48 cells apart, on papyrus alone: sqrt(r^2 + .05^2) - .05, the near ones weighed most: with the far ones loudest the net said the same spacing
   everywhere for 6,000 steps. --phase W: in training a second answer, cosine and sine of 2 pi F: where within its turn a cell lies, which each sheet shows by itself. --solve 1 (a trial, worse: 31 December): the net says how fast U rises and one least-squares solve adds that up.
   Asked: papyrus read from the strip or tied to it (kinds 1 and 7), or on a surface traced by hand (kind 0, uw given). Not asked: cells that fall outwards (+32) and their neighbours, beyond the outermost read cell (+128), overruled, outside, film. A crop: mirrored and y, x swapped at random, each axis stretched by up to --scale, greys by --grey. */
#include <fcntl.h>
#include <pthread.h>
#include <stdatomic.h>
#include <sys/stat.h>
#include <time.h>
#include <zstd.h>
#include "cutbox.h"
#include "windaug.h"
#include "windfib.h"
#include "windzarr.h"
#include "net24.h"
#include "nt_data.h"

enum { S = 64, MAXV = 64, MAXH = 512, MAXL = 1024, NTAB = 4 };
static _Noreturn void die(const char *m, const char *a) { fflush(stdout), fprintf(stderr, "wind96: %s %s\n", m, a ? a : ""); exit(1); }
static void *xm(size_t n) { void *p = malloc(n ? n : 1); if (!p) die("out of memory", nullptr); return p; }
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (double)t.tv_sec + (double)t.tv_nsec * 1e-9; }
static uint64_t rn(uint64_t *s) { uint64_t z = *s += 0x9e3779b97f4a7c15ull; z = (z ^ z >> 30) * 0xbf58476d1ce4e5b9ull; z = (z ^ z >> 27) * 0x94d049bb133111ebull; return z ^ z >> 31; }
static double ru(uint64_t *s) { return (double)(rn(s) >> 11) * 0x1p-53; }

/* ---- the scrolls ---- */
typedef struct { int64_t z, nz, ny, nx, oy, ox, cy, cx; int64_t *end; char path[600]; } layer;
typedef struct { int32_t c[3]; int64_t n; } spot;   /* a chunk of 128 voxels: its corner; the sum of asked cells up to and with it */
typedef struct { char name[64]; nt_arr *ct; int64_t dim[3]; layer *L; int nl; double (*ln)[3]; int nln, sense, thr; double w; int64_t hold[MAXH][6]; int nh; uint8_t *mask; spot *s; int64_t ns; wz z; int zarr; } scroll;
static scroll V[MAXV]; static int NV;
static double WS; static int FIXED;
/* more to learn by, each with a weight of its own (--heads; 0: it is not there): the turns at 32, 16 and 8 voxels a cell, each a step on the coarser one and all of them under the answer; cells where one wrap ends and the next begins;
   which way is outwards, [1][3]; the fibres' layer, level or upright, as the scan itself shows it (src/windfib.h; in its own units: 0 is the middle, 1 a deviation); and whether the answer may be trusted here: for two cells .6 mm apart the two numbers' sum is the log odds that their difference is right. That one learns from the answer and teaches the rest nothing */
enum { H_SCALE, H_EDGE, H_DIR, H_SURE, H_FIB, NHEAD }; static double HW[NHEAD];
static int64_t P = 512, RIM, INNER; static double SCALE = .15, GREY = .2, FILLW = 0; static uint64_t SEED = 1; static wa_how AUG;
static FILE *rb(const char *p) { FILE *f = fopen(p, "rb"); if (!f) die("cannot read", p); return f; }
static void centre(const scroll *v, double z, double *cy, double *cx)
{
    int i = 0, j = v->nln - 1;
    while (j - i > 1) { const int m = (i + j) / 2; if (v->ln[m][0] <= z) i = m; else j = m; }
    const double a = v->ln[i][0], b = v->ln[j][0], t = b > a ? fmin(fmax((z - a) / (b - a), 0), 1) : 0;
    *cy = v->ln[i][1] + t * (v->ln[j][1] - v->ln[i][1]), *cx = v->ln[i][2] + t * (v->ln[j][2] - v->ln[i][2]);
}
static int asked(uint8_t k) { const int q = k & 7; return k & (32 | 128) ? 0 : q == 0 || q == 1 || q == 7 ? 2 : q == 2 || q == 4 ? 1 : 0; }   /* 2: read from the strip, or tied to what was read (uw dense's mend: .3 % of hidden cells over half a turn off); 1: by v3's phase or filled: unsure (over a quarter off on 17 to 63 %) */
/* one chunk of a layer: W x 256 and kinds; 0: wholly outside */
static int chunk(const layer *l, FILE *f, int64_t c, int32_t *w, uint8_t *k)
{
    static _Thread_local ZSTD_DCtx *zd; static _Thread_local uint8_t *in, *b; static _Thread_local size_t cap;
    enum { M = S * S * S };
    if (!zd) zd = ZSTD_createDCtx(), b = xm(3 * M + 4);
    const int64_t a = c ? l->end[c - 1] : 0, n = l->end[c] - a;
    if (!n) return 0;
    if ((size_t)n > cap) free(in), in = xm(cap = (size_t)n);
    if (fseeko(f, 64 + 8 * l->cy * l->cx + a, SEEK_SET) || fread(in, 1, (size_t)n, f) != (size_t)n) die("cannot read a chunk of", l->path);
    if (ZSTD_decompressDCtx(zd, b, 3 * M + 4, in, (size_t)n) != 3 * M + 4) die("a chunk is damaged in", l->path);
    memcpy(k, b + 4 + 2 * M, M);
    if (!w) return 1;
    int32_t e; memcpy(&e, b, 4);
    for (int64_t o = 0; o < M; o++) {
        const int32_t d = (int16_t)(b[4 + o] | b[4 + M + o] << 8);
        w[o] = d + (o % S ? w[o - 1] : o / S % S ? w[o - S] : o ? w[o - S * S] : e);
    }
    return 1;
}
static struct { scroll *v; _Atomic int64_t next; int64_t n; int32_t (*at)[3]; int32_t *cnt; } IX;
static void *index_(void *)
{
    uint8_t *k = xm(S * S * S);
    int cur = -1; FILE *f = nullptr;
    if (IX.v->zarr) {   /* eight of 64^3 at a time, out of one of 128^3 */
        for (int64_t i; (i = atomic_fetch_add(&IX.next, 8)) < IX.n;) for (int64_t j = i; j < i + 8 && j < IX.n; j++) {
            const int g = wz_chunk(&IX.v->z, IX.at[j][0], IX.at[j][1], IX.at[j][2], S, nullptr, k);
            if (g < 0) die("a chunk is damaged in", IX.v->z.dir);
            int32_t n = 0;
            if (g) for (int o = 0; o < S * S * S; o++) n += asked(k[o]) > 1;
            IX.cnt[j] = n;
        }
        return wz_free(), free(k), nullptr;
    }
    for (int64_t i; (i = atomic_fetch_add(&IX.next, 1)) < IX.n;) {
        const layer *l = &IX.v->L[IX.at[i][0]];
        if (cur != IX.at[i][0]) { if (f) fclose(f); f = rb(l->path), cur = IX.at[i][0]; }
        int32_t n = 0;
        if (chunk(l, f, (int64_t)IX.at[i][1] * l->cx + IX.at[i][2], nullptr, k)) for (int o = 0; o < S * S * S; o++) n += asked(k[o]) > 1;
        IX.cnt[i] = n;
    }
    if (f) fclose(f);
    return free(k), nullptr;
}
/* a byte a block of 64 voxels of the scan (z, y, x; the last ones may stick out), zstd: 1: no crop may hold any of it */
static uint8_t *mask_read(const char *p, const int64_t dim[3])
{
    const size_t n = (size_t)(((dim[0] + 63) / 64) * ((dim[1] + 63) / 64) * ((dim[2] + 63) / 64));
    FILE *f = rb(p); fseek(f, 0, SEEK_END); const size_t c = (size_t)ftell(f); rewind(f);
    uint8_t *z = xm(c + 1), *m = xm(n);
    if (fread(z, 1, c, f) != c || ZSTD_getFrameContentSize(z, c) != n || ZSTD_decompress(m, n, z, c) != n) die("not a mask of this scan, one byte a block of 64 voxels:", p);
    return fclose(f), free(z), m;
}
static void open_scroll(scroll *v, char *line)
{
    char ct[600], wv[600], ln[600], hold[600] = "-", p[700], s[400];
    if (sscanf(line, "%63s %599s %599s %599s %d %d %lf %599s", v->name, ct, wv, ln, &v->sense, &v->thr, &v->w, hold) < 7) die("LIST: NAME SCAN VOLUME LINE SENSE PAPYRUS WEIGHT [HOLD], not", line);
    if (!(v->ct = nt_arr_open(ct))) die(nt_data_error(), ct);
    nt_arr_cache(v->ct, 0), nt_arr_shape(v->ct, v->dim);
    FILE *f = rb(ln);
    v->ln = xm(sizeof *v->ln * 100000);
    while (fgets(s, sizeof s, f)) if (sscanf(s, "%lf %lf %lf", &v->ln[v->nln][0], &v->ln[v->nln][1], &v->ln[v->nln][2]) == 3) v->nln++;
    fclose(f);
    if (strcmp(hold, "-")) {
        f = rb(hold);
        long long h[6];
        while (fgets(s, sizeof s, f)) if (!strncmp(s, "mask ", 5)) s[strcspn(s, "\r\n")] = 0, v->mask = mask_read(s + 5, v->dim); else if (sscanf(s, "%lld %lld %lld %lld %lld %lld", h, h + 1, h + 2, h + 3, h + 4, h + 5) == 6) { if (v->nh == MAXH) die("over 512 boxes in", hold); for (int i = 0; i < 6; i++) v->hold[v->nh][i] = h[i]; v->nh++; }
        fclose(f);
    }
    v->L = xm(sizeof *v->L * MAXL);
    int64_t n = 0;
    snprintf(p, sizeof p, "%s.zarr/zarr.json", wv);
    struct stat sz;
    if (!stat(p, &sz)) {
        p[strlen(p) - 10] = 0;
        const char *e = wz_open(p, &v->z);
        if (e) die(e, p);
        v->zarr = 1;
        for (int i = 0; i < 3; i++) if (v->z.n[i] >= (v->dim[i] + 1) / 2 + 2 * S) die("the volume is larger than its scan:", p);
        n = 8 * ((v->z.n[0] + 127) / 128) * ((v->z.n[1] + 127) / 128) * ((v->z.n[2] + 127) / 128);
    }
    for (int64_t z = 0; !v->zarr && z < 60000 && v->nl < MAXL; z++) {   /* (the layers are named by their first plane) */
        layer *l = &v->L[v->nl];
        snprintf(l->path, sizeof l->path, "%s.d/z%05lld", wv, (long long)z);
        struct stat sb;
        if (stat(l->path, &sb)) continue;
        int64_t h[8]; f = rb(l->path);
        if (fread(h, 8, 8, f) != 8 || h[4] != S || h[5] != 256) die("not a winding volume:", l->path);
        l->z = h[0], l->nz = h[1], l->ny = h[2], l->nx = h[3], l->oy = h[6], l->ox = h[7], l->cy = (l->ny + S - 1) / S, l->cx = (l->nx + S - 1) / S, l->end = xm(8 * (size_t)(l->cy * l->cx));
        if (fread(l->end, 8, (size_t)(l->cy * l->cx), f) != (size_t)(l->cy * l->cx)) die("cut short:", l->path);
        fclose(f), v->nl++, n += l->cy * l->cx;
    }
    if (!v->nl && !v->zarr) die("no layers of", wv);
    /* where there is something to ask: counted once, kept beside the volume */
    IX.v = v, IX.next = 0, IX.n = 0, IX.at = xm(sizeof *IX.at * (size_t)n), IX.cnt = xm(4 * (size_t)n);
    if (v->zarr) for (int64_t z = 0; z < v->z.n[0]; z += 128) for (int64_t y = 0; y < v->z.n[1]; y += 128) for (int64_t x = 0; x < v->z.n[2]; x += 128) for (int q = 0; q < 8; q++) IX.at[IX.n][0] = (int32_t)(z / S + (q >> 2)), IX.at[IX.n][1] = (int32_t)(y / S + (q >> 1 & 1)), IX.at[IX.n++][2] = (int32_t)(x / S + (q & 1));
    for (int i = 0; i < v->nl; i++) for (int64_t y = 0; y < v->L[i].cy; y++) for (int64_t x = 0; x < v->L[i].cx; x++) IX.at[IX.n][0] = i, IX.at[IX.n][1] = (int32_t)y, IX.at[IX.n++][2] = (int32_t)x;
    snprintf(p, sizeof p, v->zarr ? "%s.zarr/asked17.i32" : "%s.d/asked17.i32", wv);
    f = fopen(p, "rb");
    if (!f || fread(IX.cnt, 4, (size_t)n, f) != (size_t)n) {
        pthread_t t[16];
        for (int i = 0; i < 16; i++) pthread_create(&t[i], nullptr, index_, nullptr);
        for (int i = 0; i < 16; i++) pthread_join(t[i], nullptr);
        if (f) fclose(f);
        if (!(f = fopen(p, "wb")) || fwrite(IX.cnt, 4, (size_t)n, f) != (size_t)n) die("cannot write", p);
    }
    fclose(f);
    v->s = xm(sizeof *v->s * (size_t)n);
    int64_t sum = 0;
    for (int64_t i = 0; i < n; i++) if (IX.cnt[i] > S * S * S / 20) {
        const layer *l = v->zarr ? nullptr : &v->L[IX.at[i][0]];
        v->s[v->ns] = (spot){{l ? (int32_t)(2 * l->z) : 128 * IX.at[i][0], (int32_t)((l ? l->oy : 0) + 128 * IX.at[i][1]), (int32_t)((l ? l->ox : 0) + 128 * IX.at[i][2])}, sum += IX.cnt[i]}, v->ns++;
    }
    printf("%s: scan %lld %lld %lld, %d layers%s, %lld chunks with something to ask of %lld, %d points of the middle line, %d boxes kept back\n", v->name, (long long)v->dim[0], (long long)v->dim[1], (long long)v->dim[2], v->nl, v->zarr ? " (one zarr)" : "", (long long)v->ns, (long long)n, v->nln, v->nh);
    free(IX.at), free(IX.cnt), WS += v->w;
}

/* ---- a crop ---- */
typedef struct { uint8_t *ct, *w, *fib; float *f; float mu, g; float *ax[3][2]; int ready, scr; int64_t o[3]; double sc[3], r0; int64_t in; } crop;   /* ax: what the axes add up to: how far from the middle line, along the crop's own middle and across it, in mm */
static void crop_alloc(crop *c)
{
    const int64_t Q = P / 4;
    c->ct = xm((size_t)(P * P * P)), c->w = xm((size_t)(Q * Q * Q)), c->f = xm(4 * (size_t)(Q * Q * Q)), c->fib = HW[H_FIB] > 0 ? xm((size_t)(Q * Q * Q)) : nullptr, c->ready = 0;
    for (int i = 0; i < 3; i++) for (int k = 0; k < 2; k++) c->ax[i][k] = xm(4 * (size_t)Q);
}
/* the labels of the cells lo .. lo + n (cells of 2 voxels), W less base, x 256; k: 5 where there are none */
static void labels(const scroll *v, const int64_t lo[3], const int64_t n[3], int32_t *W, uint8_t *K)
{
    static _Thread_local int32_t *w; static _Thread_local uint8_t *k;
    if (v->zarr) { if (wz_box(&v->z, lo, n, W, K) < 1) die("a chunk is damaged in", v->z.dir); return; }
    if (!w) w = xm(4 * S * S * S), k = xm(S * S * S);
    memset(K, 5, (size_t)(n[0] * n[1] * n[2]));
    for (int i = 0; i < v->nl; i++) {
        const layer *l = &v->L[i];
        const int64_t oy = l->oy / 2, ox = l->ox / 2;
        if (l->z >= lo[0] + n[0] || l->z + l->nz <= lo[0]) continue;
        FILE *f = nullptr;
        for (int64_t cy = 0; cy < l->cy; cy++) for (int64_t cx = 0; cx < l->cx; cx++) {
            const int64_t y0 = oy + cy * S, x0 = ox + cx * S;
            if (y0 >= lo[1] + n[1] || y0 + S <= lo[1] || x0 >= lo[2] + n[2] || x0 + S <= lo[2]) continue;
            if (!f) f = rb(l->path);
            if (!chunk(l, f, cy * l->cx + cx, w, k)) continue;
            const int64_t a = x0 > lo[2] ? x0 : lo[2], b = x0 + S < lo[2] + n[2] ? x0 + S : lo[2] + n[2];
            for (int64_t z = l->z > lo[0] ? l->z : lo[0]; z < l->z + l->nz && z < lo[0] + n[0]; z++) for (int64_t y = y0 > lo[1] ? y0 : lo[1]; y < y0 + S && y < lo[1] + n[1] && y < oy + l->ny; y++) {
                const int64_t s = ((z - l->z) * S + y - y0) * S + a - x0, d = ((z - lo[0]) * n[1] + y - lo[1]) * n[2] + a - lo[2];
                memcpy(W + d, w + s, 4 * (size_t)(b - a)), memcpy(K + d, k + s, (size_t)(b - a));
            }
        }
        if (f) fclose(f);
    }
}
/* has the scroll a box kept back that a val crop fits into (small ones are only never trained on) */
static int tested(const scroll *v) { for (int i = 0; i < v->nh; i++) { const int64_t *h = v->hold[i]; if (h[3] - h[0] >= P + 2 && h[4] - h[1] >= P + 2 && h[5] - h[2] >= P + 2) return 1; } return 0; }
static int touches(const scroll *v, const int64_t b[6], int inside)   /* does the box touch a held one (inside: lie in one) */
{
    for (int i = 0; i < v->nh; i++) {
        const int64_t *h = v->hold[i];
        if (inside ? b[0] >= h[0] && b[1] >= h[1] && b[2] >= h[2] && b[3] <= h[3] && b[4] <= h[4] && b[5] <= h[5] : b[0] < h[3] && b[3] > h[0] && b[1] < h[4] && b[4] > h[1] && b[2] < h[5] && b[5] > h[2]) return 1;
    }
    return 0;
}
static int masked(const scroll *v, const int64_t b[6])   /* does the box hold any of a masked block */
{
    int64_t n[3], a[3], e[3]; if (!v->mask) return 0;
    for (int k = 0; k < 3; k++) n[k] = (v->dim[k] + 63) / 64, a[k] = b[k] < 0 ? 0 : b[k] / 64, e[k] = b[3 + k] <= 0 ? 0 : (b[3 + k] + 63) / 64, e[k] = e[k] > n[k] ? n[k] : e[k];
    for (int64_t z = a[0]; z < e[0]; z++) for (int64_t y = a[1]; y < e[1]; y++) if (a[2] < e[2] && memchr(v->mask + (z * n[1] + y) * n[2] + a[2], 1, (size_t)(e[2] - a[2]))) return 1;
    return 0;
}
static int64_t (*AT)[3]; static int64_t NAT;   /* --at: the val places' corners, one by one, in the first scroll of LIST */
static void crop_make(uint64_t i, int val, crop *c)
{
    const int64_t Q = P / 4;
    static _Thread_local uint8_t *raw, *K; static _Thread_local int32_t *W; static _Thread_local size_t cr, cl;
    double WT = 0; for (int i = 0; val && i < NV; i++) if (tested(&V[i])) WT += V[i].w;
    uint64_t r = (SEED * 2 + (uint64_t)val) * 0x9e3779b97f4a7c15ull ^ (i + 1) * 0xd1342543de82ef95ull;
    for (int t = 0;; t++) {
        if (t == 4000) die("no place for a crop: too much is kept back, or --p is too large", nullptr);
        double u = ru(&r) * (val ? WT : WS); int s = -1;   /* (val: of the scrolls with a tested box alone, so that the places stay as they are when other scrolls join) */
        for (int i = 0; i < NV; i++) if (!val || tested(&V[i])) { s = i; if ((u -= V[i].w) < 0) break; }
        if (val && AT) s = 0;
        if (s < 0) die("no box kept back that a val crop fits into", nullptr);
        const scroll *v = &V[s];
        double sc[3], ctr[3]; const double one = 1 + SCALE, all = val ? 1 : pow(one, 2 * ru(&r) - 1);   /* source voxels a voxel of the crop */
        for (int k = 0; k < 3; k++) sc[k] = val || SCALE <= 0 ? 1 : all * pow(1 + SCALE / 3, 2 * ru(&r) - 1);
        const int fl = val ? 0 : (int)(rn(&r) & 15);   /* mirrors of z, y, x; 8: y and x swapped */
        const double pick = ru(&r) * (double)v->s[v->ns - 1].n;
        int64_t a = 0, b = v->ns - 1;
        while (a < b) { const int64_t m = (a + b) / 2; if ((double)v->s[m].n > pick) b = m; else a = m + 1; }
        for (int k = 0; k < 3; k++) ctr[k] = v->s[a].c[k] + 128 * ru(&r);
        int64_t lo[3], n[3], box[6]; double o[3];
        if (val) for (int k = 0; k < 3; k++) for (int h = 0; h < v->nh; h++) if (ctr[k] >= (double)v->hold[h][k] && ctr[k] < (double)v->hold[h][3 + k]) ctr[k] = fmin(fmax(ctr[k], (double)(v->hold[h][k] + (RIM ? RIM : P / 2))), (double)(v->hold[h][3 + k] - (RIM ? RIM : P / 2)));   /* (brought in from the box's rim) */
        for (int k = 0; k < 3; k++) o[k] = val && AT ? (double)AT[i][k] : floor(ctr[k] - .5 * sc[k] * (double)P), lo[k] = (int64_t)o[k], n[k] = (int64_t)ceil(sc[k] * (double)(P - 1)) + 2, box[k] = lo[k], box[3 + k] = lo[k] + n[k];
        if (!(val && AT) && (touches(v, box, val) != val || masked(v, box))) continue;
        const size_t N = (size_t)(n[0] * n[1] * n[2]);
        if (N > cr) free(raw), raw = xm(cr = N);
        if (nt_arr_read(v->ct, (int64_t[]){lo[0], lo[1], lo[2], n[0], n[1], n[2]}, NT_D_U8, raw)) { fprintf(stderr, "PASSED OVER: %s %lld %lld %lld: %s\n", v->name, (long long)lo[0], (long long)lo[1], (long long)lo[2], nt_data_error()); continue; }
        const int sw = fl >> 3 & 1, sy = sw ? 2 : 1, sx = sw ? 1 : 2;   /* the source axis that the crop's y and x run along */
        cut_box(c->ct, P, raw, n, sc, fl);
        int64_t hist[256] = {0};
        for (int64_t z = 0; z < P; z++) for (int64_t y = z & 7; y < P; y += 8) { const uint8_t *d = c->ct + (z * P + y) * P; for (int64_t x = 0; x < P; x += 3) hist[d[x]]++; }
        double sn = 0, sm = 0, sq = 0; for (int g = 1; g < 256; g++) sn += (double)hist[g], sm += (double)hist[g] * g, sq += (double)hist[g] * g * g;
        if (sn < 1000) { if (val && AT) die("--at: no scan at a place in", v->name); continue; }
        sm /= sn, sq = sqrt(fmax(sq / sn - sm * sm, 1));
        c->g = (float)((val ? 1 : exp(GREY * (2 * ru(&r) - 1))) / sq), c->mu = (float)(sm + (val ? 0 : GREY * sq * (2 * ru(&r) - 1)));
        /* the labels */
        int64_t cl0[3], cn[3];
        for (int k = 0; k < 3; k++) cl0[k] = lo[k] / 2 - (lo[k] % 2 < 0) - 2, cn[k] = n[k] / 2 + 6;
        const size_t M = (size_t)(cn[0] * cn[1] * cn[2]);
        if (M > cl) free(W), free(K), W = xm(4 * M), K = xm(M), cl = M;
        labels(v, cl0, cn, W, K);
        double cy, cx; const double mz = o[0] + .5 * sc[0] * (double)(P - 1), my = o[1] + .5 * sc[1] * (double)(P - 1), mx = o[2] + .5 * sc[2] * (double)(P - 1);
        centre(v, mz, &cy, &cx);
        const double t0 = atan2(my - cy, mx - cx), co = cos(t0), si = sin(t0); c->r0 = hypot(my - cy, mx - cx);
        /* along (a) and across (b) the way from the line to the crop's middle; b so turned that T = atan2(b, a) rises with W: a = ax[0][0][z] + ax[1][0][y] + ax[2][0][x] */
        double *zy = xm(16 * (size_t)Q), *zx = zy + Q; double *py = xm(24 * (size_t)Q), *px = py + Q, *pz = px + Q;
        #define AT(k, i, on) (o[k] + sc[k] * (on ? (double)(P - 1) - (4. * (double)(i) + 1.5) : 4. * (double)(i) + 1.5))
        for (int64_t j = 0; j < Q; j++) pz[j] = AT(0, j, fl & 1), py[j] = AT(sy, j, fl >> sy & 1), px[j] = AT(sx, j, fl >> sx & 1), centre(v, pz[j], &zy[j], &zx[j]);
        const double um = .0095;   /* (mm a voxel, near enough: a scale) */
        for (int64_t j = 0; j < Q; j++) {
            c->ax[0][0][j] = (float)(um * (-zy[j] * si - zx[j] * co)), c->ax[0][1][j] = (float)(um * v->sense * (-zy[j] * co + zx[j] * si));
            c->ax[1][0][j] = (float)(um * py[j] * (sw ? co : si)), c->ax[1][1][j] = (float)(um * v->sense * py[j] * (sw ? -si : co));
            c->ax[2][0][j] = (float)(um * px[j] * (sw ? si : co)), c->ax[2][1][j] = (float)(um * v->sense * px[j] * (sw ? co : -si));
        }
        const int bends = !val && AUG.bend > 0; int64_t in = 0; double base = NAN;
        uint8_t *bad = calloc((size_t)(Q * Q * Q), 1);
        /* by the box's axes: the label cell before a crop cell's middle and how far past it that lies; of the eight labels round it: how many are none (5, 6), fall outwards, are asked, are sure, 4 bits each */
        int64_t *js = xm(3 * 8 * (size_t)Q), *jz = js, *jy = js + Q, *jx = js + 2 * Q; double *fs = xm(3 * 8 * (size_t)Q), *fz = fs, *fy = fs + Q, *fx = fs + 2 * Q; uint8_t *pap = xm((size_t)Q); uint32_t of[256], *sum = xm(4 * (size_t)Q);
        for (int i = 0; i < 256; i++) of[i] = (uint32_t)((i & 7) == 5 || (i & 7) == 6) | (uint32_t)((i & 32) > 0) << 4 | (uint32_t)(asked((uint8_t)i) > 0) << 8 | (uint32_t)(asked((uint8_t)i) > 1) << 12;
        for (int64_t j = 0; j < Q; j++) for (int k = 0; k < 3; k++) { const double u = ((k == 0 ? pz : k == sy ? py : px)[j] - .5) * .5; js[k * Q + j] = (int64_t)floor(u) - cl0[k], fs[k * Q + j] = u - floor(u); }
        for (int64_t z = 0; z < Q; z++) for (int64_t y = 0; y < Q; y++) {
            const int64_t q0 = (z * Q + y) * Q, d2 = cn[2], d1 = cn[1] * d2; int any = 0;
            for (int64_t x = 0; x < Q; x++) { const uint8_t *k = K + jz[z] * d1 + (sw ? jy[x] * d2 + jx[y] : jy[y] * d2 + jx[x]); any |= (sum[x] = of[k[0]] + of[k[1]] + of[k[d2]] + of[k[d2 + 1]] + of[k[d1]] + of[k[d1 + 1]] + of[k[d1 + d2]] + of[k[d1 + d2 + 1]]) >> 8 > 0; }
            for (int64_t x = 0; x < Q; x++) c->w[q0 + x] = 0, c->f[q0 + x] = 0, bad[q0 + x] = (sum[x] >> 4 & 15) > 0;
            if (!any) continue;
            for (int64_t x = 0; x < Q; x += 8) {   /* bright voxels a cell, of 64 */
                __m256i s = _mm256_setzero_si256(); const __m256i h = _mm256_set1_epi8((char)(v->thr > 255 ? 255 : v->thr)), one8 = _mm256_set1_epi8(1), one16 = _mm256_set1_epi16(1);
                for (int k = 0; k < 16; k++) { const __m256i d = _mm256_loadu_si256((const __m256i *)(c->ct + ((4 * z + (k >> 2)) * P + 4 * y + (k & 3)) * P + 4 * x)); s = _mm256_sub_epi8(s, _mm256_cmpeq_epi8(_mm256_max_epu8(d, h), d)); }
                s = _mm256_madd_epi16(_mm256_maddubs_epi16(s, one8), one16); int32_t n8[8]; _mm256_storeu_si256((__m256i *)n8, s); for (int k = 0; k < 8; k++) pap[x + k] = (uint8_t)n8[k];
            }
            for (int64_t x = 0; x < Q; x++) {
                const int64_t q = q0 + x; const int yes = sum[x] >> 8 & 15, full = sum[x] >> 12;
                const int ask = !(full < 5 && (yes < 6 || FILLW <= 0)) && pap[x] >= 24;
                if (sum[x] & 15 || !(ask || (bends && yes + full > 0))) continue;
                const double A = (double)c->ax[0][0][z] + (double)c->ax[1][0][y] + (double)c->ax[2][0][x], B = (double)c->ax[0][1][z] + (double)c->ax[1][1][y] + (double)c->ax[2][1][x], T = atan2(B, A) / (2 * M_PI);
                if (fabs(T) > .47) continue;
                const int64_t iy = sw ? x : y, ix = sw ? y : x; const int32_t *e = W + jz[z] * d1 + jy[iy] * d2 + jx[ix]; double s_ = 0;
                for (int k = 0; k < 8; k++) s_ += (k >> 2 ? fz[z] : 1 - fz[z]) * (k >> 1 & 1 ? fy[iy] : 1 - fy[iy]) * (k & 1 ? fx[ix] : 1 - fx[ix]) * e[(k >> 2) * d1 + (k >> 1 & 1) * d2 + (k & 1)];
                const double F = s_ / 256 - T - v->sense * t0 / (2 * M_PI);
                if (isnan(base)) base = rint(F);
                c->f[q] = (float)(F - base), c->w[q] = !ask ? 1 : full > 4 ? 100 : (uint8_t)(100 * FILLW), in += ask;   /* (1: known, not asked: for the bend to read between) */
            }
        }
        free(js), free(fs), free(pap), free(sum);
        for (int64_t z = 0; z < Q; z++) for (int64_t y = 0; y < Q; y++) for (int64_t x = 0; x < Q; x++) if (bad[(z * Q + y) * Q + x])   /* the neighbours of cells that fall outwards */
            for (int64_t e = z ? z - 1 : 0; e <= z + 1 && e < Q; e++) for (int64_t g = y ? y - 1 : 0; g <= y + 1 && g < Q; g++) for (int64_t h = x ? x - 1 : 0; h <= x + 1 && h < Q; h++) in -= c->w[(e * Q + g) * Q + h] > 1, c->w[(e * Q + g) * Q + h] = 0;
        free(bad), free(zy), free(py);
        if (!val && (AUG.bend > 0 || AUG.holes > 0 || AUG.grey > 0)) {   /* (its own chances: the crops lie where they lie without it) */
            static _Thread_local wa_room room; uint64_t ra = r ^ 0x6a09e667f3bcc909ull; const double jg = c->g * sq, jm = (c->mu - sm) / sq; in = wa_augment(c->ct, c->f, c->w, in, P, AUG, &room, &ra);
            wa_hist(c->ct, P, hist), wa_spread(hist, &sm, &sq), c->g = (float)(jg / sq), c->mu = (float)(sm + jm * sq);
        }
        if (in < Q * Q * Q / 50) continue;
        if (c->fib && !val) { static _Thread_local wf_room room; wf_layers(c->fib, c->ct, c->f, c->w, P, 4, &room); }
        c->scr = s, c->in = in; for (int k = 0; k < 3; k++) c->o[k] = lo[k], c->sc[k] = sc[k];
        return;
    }
}
static struct { crop *c; uint64_t cap, head, next; pthread_mutex_t mu; pthread_cond_t cv; } LD = {.mu = PTHREAD_MUTEX_INITIALIZER, .cv = PTHREAD_COND_INITIALIZER};
static void *worker(void *)
{
    for (;;) {
        pthread_mutex_lock(&LD.mu);
        while (LD.next >= LD.head + LD.cap) pthread_cond_wait(&LD.cv, &LD.mu);
        const uint64_t i = LD.next++;
        pthread_mutex_unlock(&LD.mu);
        crop *c = &LD.c[i % LD.cap];
        crop_make(FIXED ? i % (uint64_t)FIXED : i, 0, c);
        pthread_mutex_lock(&LD.mu), c->ready = 1, pthread_cond_broadcast(&LD.cv), pthread_mutex_unlock(&LD.mu);
    }
}

/* ---- the net ---- */
static int CW[6], CD[6], CU[6];
static int net_parse(const char *s)
{
    int *const d[3] = {CW, CD, CU};
    for (int k = 0; k < 3; k++, s++) {
        for (int i = 0; i < 6 && *s && *s != '/'; i++) { char *e; d[k][i] = (int)strtol(s, &e, 10); if (e == s) return -1; s = e + (*e == ','); }
        if (k == 2) return *s ? -1 : 0;
        if (*s != '/') return -1;
    }
    return 0;
}
static nt sum3(const nt a[3], int64_t n) { return nt_add(nt_add(nt_reshape(a[0], 5, (int64_t[]){1, 1, n, 1, 1}), nt_reshape(a[1], 5, (int64_t[]){1, 1, 1, n, 1})), nt_reshape(a[2], 5, (int64_t[]){1, 1, 1, 1, n})); }
/* what the net is told of the middle line, on cells of n a side: the direction (along the crop's own middle, across it), how far (3 cm: 1), the angle (turns x 4); T: the angle alone */
static nt polar(nt ax[3][2], int64_t n, nt *T)
{
    const int64_t Q = nt_dim(ax[0][0], 0), k = Q / n;
    nt a[3], b[3];
    for (int i = 0; i < 3; i++) a[i] = k > 1 ? nt_mean(nt_reshape(ax[i][0], 2, (int64_t[]){n, k}), 2u, 0) : ax[i][0], b[i] = k > 1 ? nt_mean(nt_reshape(ax[i][1], 2, (int64_t[]){n, k}), 2u, 0) : ax[i][1];
    nt A = sum3(a, n), B = sum3(b, n), R = nt_sqrt(nt_adds(nt_add(nt_square(A), nt_square(B)), 1e-3)), t = nt_muls(nt_atan2(B, A), 1 / (2 * M_PI));
    if (T) *T = t;
    return nt_concat(4, (nt[]){nt_div(A, R), nt_div(B, R), nt_muls(R, 1. / 30), nt_muls(t, 4)}, 1);
}
/* the U on n^3 cells whose steps to the next cell are, by least squares, g [1][3][n^3] (z, y, x); its mean is 0 */
static nt solve(nt g)
{
    static float *C, *M, *L; static int64_t at;
    const int64_t n = nt_dim(g, 2), c3[3] = {n, n, n}, z2[2] = {n, n * n}, x2[2] = {n * n, n};
    if (at != n) {   /* cosines; D^T (the steps' transpose) before them; one over the sum of their eigenvalues */
        C = xm(4 * (size_t)(n * n)), M = xm(4 * (size_t)(n * n)), L = xm(4 * (size_t)(n * n * n)), at = n;
        for (int64_t k = 0; k < n; k++) for (int64_t i = 0; i < n; i++) C[k * n + i] = (float)(sqrt((k ? 2. : 1.) / (double)n) * cos(M_PI * (double)k * ((double)i + .5) / (double)n));
        for (int64_t k = 0; k < n; k++) for (int64_t i = 0; i < n; i++) M[k * n + i] = i + 1 < n ? C[k * n + i + 1] - C[k * n + i] : 0;
        #define EV(k) (2 - 2 * cos(M_PI * (double)(k) / (double)n))
        for (int64_t z = 0; z < n; z++) for (int64_t y = 0; y < n; y++) for (int64_t x = 0; x < n; x++) L[(z * n + y) * n + x] = z + y + x ? (float)(1 / (EV(z) + EV(y) + EV(x))) : 0;
    }
    nt c = nt_input_ref(NT_F32, 2, (int64_t[]){n, n}, C), m = nt_input_ref(NT_F32, 2, (int64_t[]){n, n}, M), l = nt_input_ref(NT_F32, 3, c3, L), h = nullptr;
    g = nt_reshape(nt_cast(g, NT_F32), 4, (int64_t[]){3, n, n, n});
    for (int k = 0; k < 3; k++) {
        nt v = nt_reshape(nt_slice(g, (int64_t[]){k, 0, 0, 0}, (int64_t[]){k + 1, n, n, n}), 2, z2);
        v = nt_reshape(nt_matmul_f32(k == 0 ? m : c, v), 3, c3), v = nt_matmul_f32(k == 1 ? m : c, v);
        v = nt_matmul_f32(nt_reshape(v, 2, x2), nt_transpose(k == 2 ? m : c, 0, 1)), h = h ? nt_add(h, v) : v;
    }
    nt t = nt_transpose(c, 0, 1);
    h = nt_reshape(nt_mul(nt_reshape(h, 3, c3), l), 2, z2), h = nt_reshape(nt_matmul_f32(t, h), 3, c3), h = nt_matmul_f32(t, h);
    return nt_reshape(nt_matmul_f32(nt_reshape(h, 2, x2), c), 5, (int64_t[]){1, 1, n, n, n});
}
static int DW[2], DD[2], DU, SOFT;   /* --deep, --soft */
/* one or two levels more under the net, cells of 128 and 256 voxels (8^3 and 4^3 of them at 1024^3): they cost next to no time and carry word from corner to corner. What they add starts at nothing, so a trained net begins as it was */
static nt below(nt x, nt ax[3][2])
{
    static const int r2[3] = {2, 2, 2};
    const int64_t c = nt_dim(x, 1); nt h = x, e = nullptr;
    PR.add = 2;
    for (int l = 0; l < 2 && DW[l]; l++) {
        e = l ? h : nullptr, h = cv(an(h), DW[l], 2, 2), h = plus(h, cv(polar(ax, nt_dim(h, 2), nullptr), DW[l], 1, 1));
        for (int k = 0; k < DD[l]; k++) h = rb24(h);
    }
    if (e) { h = cv(an(h), 8 * DW[0], 1, 1), h = cv(an2(nt_concat(2, (nt[]){nt_pixel_shuffle(h, r2), e}, 1), h, e), DW[0], 1, 1); for (int k = 0; k < DU; k++) h = rb24(h); }
    h = nt_pixel_shuffle(nt_conv(an(h), par(5, (int64_t[]){8 * c, DW[0], 1, 1, 1}, 0), (int[]){1, 1, 1}, (int[]){0, 0, 0}, nullptr, 1), r2);
    PR.add = 0;
    return nt_add(nm(x), h);
}
static nt G3;   /* the steps the net says, [1][3][n^3] on cells of 8 voxels */
static nt PH;   /* the second answer, in training alone: where within its turn a cell lies, [1][2][Q^3]: cosine and sine of 2 pi F */
static nt SCL[3], EDG, DRC, SUR, FIB;
static int SOLVE; static double LW[5] = {.1, 1, .5, .25, .1}, STEPW = 1, PHW = 1;   /* the weights: far, differences 2, 6, 16, 48 cells apart; the steps by themselves */
/* x [1][1][P^3], greys at mean 0 and deviation 1, 0 where nothing was scanned -> U [1][1][(P / 4)^3], the turns less T */
static nt wind_net(nt x, nt ax[3][2])
{
    static const int r2[3] = {2, 2, 2};
    PR.k = 0, N24_MAC = 0;
    nt f = nt_cast(nt_gt(nt_abs(x), nt_const(0)), NT_F32);
    for (int l = 0; l < 6; l++) N24_MASK[l] = f = nt_cast(nt_gt(nt_mean(nt_pixel_unshuffle(f, r2), 2u, 1), nt_const(0)), NT_F32);
    N24_MASK[6] = DW[0] && P % 128 == 0 ? nt_cast(nt_gt(nt_mean(nt_pixel_unshuffle(f, r2), 2u, 1), nt_const(0)), NT_F32) : nullptr;
    nt x2 = nt_pixel_unshuffle(x, r2); if (SOFT) x2 = nt_expand(nt_mean(x2, 2u, 1), 5, (int64_t[]){1, 8, P / 2, P / 2, P / 2});   /* (each 2^3 voxels' mean in their place: what a scan of half the sharpness would show, the net otherwise the same) */
    nt pyr = nullptr; nt e[6] = {}, g3 = nullptr, h = CW[0] ? cv(x2, CW[0], 3, 1) : cv(nt_pixel_unshuffle(x, (int[]){4, 4, 4}), CW[1], 3, 1);
    for (int l = !CW[0]; l < 6; l++) {
        if (l > !CW[0]) h = cv(an(h), CW[l], l == 1 ? 4 : 2, 2);
        if (l) h = plus(h, cv(polar(ax, nt_dim(h, 2), nullptr), CW[l], 1, 1));
        for (int k = 0; k < CD[l]; k++) h = rb24(h);
        e[l] = h;
    }
    if (DW[0]) h = below(h, ax);
    for (int l = 4; l >= 1; l--) {
        h = cv(an(h), 8 * CW[l], 1, 1), h = cv(an2(nt_concat(2, (nt[]){nt_pixel_shuffle(h, r2), e[l]}, 1), h, e[l]), CW[l], 1, 1);
        for (int k = 0; k < CU[l]; k++) h = rb24(h);
        if (l == 2) g3 = cv(an(h), 3, 3, 1);
        if (l > 1 && HW[H_SCALE] > 0) {
            const int64_t n = nt_dim(h, 2); PR.add = 1; nt q = nt_cast(cv(an(h), 1, 3, 1), NT_F32); PR.add = 0;
            SCL[4 - l] = pyr = pyr ? nt_add(nt_upsample_linear(pyr, (int64_t[]){n, n, n}, 0), q) : q;
        }
    }
    const int64_t Q = nt_dim(h, 2);
    G3 = g3;
    nt a = an(h); const int64_t c = nt_dim(a, 1);
    PH = nullptr;
    if (PHW > 0) PR.add = 1, PH = cv(a, 2, 3, 1), PR.add = 0;
    PR.add = 1;
    EDG = HW[H_EDGE] > 0 ? nt_cast(cv(a, 1, 3, 1), NT_F32) : nullptr, DRC = HW[H_DIR] > 0 ? nt_cast(cv(a, 3, 3, 1), NT_F32) : nullptr;
    FIB = HW[H_FIB] > 0 ? nt_cast(cv(a, 1, 3, 1), NT_F32) : nullptr;
    SUR = HW[H_SURE] > 0 ? nt_cast(cv(nt_silu(cv(nt_detach(a), 16, 3, 1)), 1, 1, 1), NT_F32) : nullptr;
    PR.add = 0;
    nt fine = nt_conv(a, par(5, (int64_t[]){1, c, 3, 3, 3}, SOLVE ? 0 : (double)(27 * c)), (int[]){1, 1, 1}, (int[]){1, 1, 1}, nullptr, 1);   /* (it begins at nothing) */
    if (pyr) fine = nt_add(nt_cast(fine, NT_F32), nt_upsample_linear(pyr, (int64_t[]){Q, Q, Q}, 0));
    if (!SOLVE) return nt_cast(fine, NT_F32);
    return nt_add(nt_upsample_linear(solve(g3), (int64_t[]){Q, Q, Q}, 0), nt_cast(fine, NT_F32));
}
static nt rob(nt r) { return nt_adds(nt_sqrt(nt_adds(nt_square(r), .0025)), -.05); }
static const int GAP[] = {2, 6, 16, 48};
static nt yes(nt q) { return nt_cast(q, NT_F32); }
/* x [n^3] at the cells d further on along axis k (b 0) or as far back (b 1): the two of a pair, [n .. n - d .. n] */
static nt end(nt x, int k, int64_t d, int b) { const int64_t n = nt_dim(x, 0); int64_t lo[3] = {0, 0, 0}, hi[3] = {n, n, n}; if (b) hi[k] = n - d; else lo[k] = d; return nt_slice(x, lo, hi); }
/* a pair's number given to both its cells, added up: [n^3] */
static nt both(nt e, int k, int64_t d) { int64_t a[3] = {0, 0, 0}, z[3] = {0, 0, 0}; a[k] = d; return nt_add(nt_pad(e, a, z), nt_pad(e, z, a)); }
static nt share(nt s, nt n) { return nt_div(nt_sum_all(s), nt_adds(nt_sum_all(n), 1)); }
/* minus the log of the odds z's probability of what was: y 0 or 1 */
static nt odds(nt z, nt y) { return nt_add(nt_sub(nt_max(z, nt_const(0)), nt_mul(z, y)), nt_log(nt_adds(nt_exp(nt_neg(nt_abs(z))), 1))); }
/* the heads' losses, added to L; parts[0 .. NHEAD) */
static nt heads_loss(nt L, nt r, nt F, nt w, nt fib, nt *parts)
{
    const int64_t Q = nt_dim(F, 0), c3[3] = {Q, Q, Q}; nt ask = yes(nt_gt(w, nt_const(.5)));
    for (int i = 0; i < NHEAD; i++) parts[i] = nt_const(0);
    if (HW[H_SCALE] > 0) {
        static const int D[3][3] = {{2, 4, 8}, {4, 8, 16}, {2, 8, 24}}; nt t = nullptr;
        for (int i = 0; i < 3; i++) {
            const int64_t n = nt_dim(SCL[i], 2), m = Q / n, s6[6] = {n, m, n, m, n, m}, n3[3] = {n, n, n}; nt k = nt_sum(nt_reshape(w, 6, s6), 42u, 0), f = nt_div(nt_sum(nt_reshape(nt_mul(F, w), 6, s6), 42u, 0), nt_adds(k, 1e-3));
            nt q = nt_sub(nt_reshape(SCL[i], 3, n3), f), a = yes(nt_gt(k, nt_const(.25 * (double)(m * m * m)))), u = nullptr, v = nullptr;   /* (a quarter of its cells asked) */
            for (int j = 0; j < 3; j++) for (int x = 0; x < 3; x++) { const int64_t d = D[i][j]; if (2 * d > n) continue; nt ww = nt_mul(end(a, x, d, 0), end(a, x, d, 1)), e = nt_mul(rob(nt_sub(end(q, x, d, 0), end(q, x, d, 1))), ww); u = u ? nt_add(u, nt_sum_all(e)) : nt_sum_all(e), v = v ? nt_add(v, nt_sum_all(ww)) : nt_sum_all(ww); }
            if (u) u = nt_div(u, nt_adds(v, 1)), t = t ? nt_add(t, u) : u;
        }
        if (t) parts[H_SCALE] = nt_muls(t, 1. / 3), L = nt_add(L, nt_muls(parts[H_SCALE], HW[H_SCALE]));
    }
    if (HW[H_EDGE] > 0) {
        nt g = nt_floor(F), b = nullptr;
        for (int k = 0; k < 3; k++) { nt e = nt_mul(yes(nt_gt(nt_abs(nt_sub(end(g, k, 1, 0), end(g, k, 1, 1))), nt_const(.5))), nt_mul(end(ask, k, 1, 0), end(ask, k, 1, 1))); e = both(e, k, 1), b = b ? nt_add(b, e) : e; }
        parts[H_EDGE] = share(nt_mul(odds(nt_reshape(EDG, 3, c3), yes(nt_gt(b, nt_const(.5)))), ask), ask), L = nt_add(L, nt_muls(parts[H_EDGE], HW[H_EDGE]));
    }
    if (HW[H_DIR] > 0) {   /* outwards: how F rises, from the neighbours that are asked; where each axis has one */
        nt g[3], ok = ask, l = nullptr, dot = nullptr, pp = nullptr, p = nt_reshape(DRC, 4, (int64_t[]){3, Q, Q, Q});
        for (int k = 0; k < 3; k++) { nt ww = nt_mul(end(ask, k, 1, 0), end(ask, k, 1, 1)), c = both(ww, k, 1); g[k] = nt_div(both(nt_mul(nt_sub(end(F, k, 1, 0), end(F, k, 1, 1)), ww), k, 1), nt_max(c, nt_const(1))), ok = nt_mul(ok, yes(nt_gt(c, nt_const(.5)))), l = l ? nt_add(l, nt_square(g[k])) : nt_square(g[k]); }
        for (int k = 0; k < 3; k++) { nt q = nt_reshape(nt_slice(p, (int64_t[]){k, 0, 0, 0}, (int64_t[]){k + 1, Q, Q, Q}), 3, c3), d = nt_mul(q, g[k]); dot = dot ? nt_add(dot, d) : d, pp = pp ? nt_add(pp, nt_square(q)) : nt_square(q); }
        ok = nt_mul(ok, yes(nt_gt(l, nt_const(1e-4))));
        parts[H_DIR] = share(nt_mul(nt_sub(nt_const(1), nt_mul(dot, nt_rsqrt(nt_adds(nt_mul(l, nt_adds(pp, 1e-4)), 1e-8)))), ok), ok), L = nt_add(L, nt_muls(parts[H_DIR], HW[H_DIR]));
    }
    if (HW[H_FIB] > 0) {
        nt ok = yes(nt_gt(fib, nt_const(.5))), t = nt_muls(nt_adds(fib, -120), 1. / 38);   /* (of the cells of PHerc0139 and MANB: share .47, deviation .15) */
        parts[H_FIB] = share(nt_mul(nt_square(nt_sub(nt_reshape(FIB, 3, c3), t)), ok), ok), L = nt_add(L, nt_muls(parts[H_FIB], HW[H_FIB]));
    }
    if (HW[H_SURE] > 0) {
        nt q = nt_detach(r), c = nt_reshape(SUR, 3, c3), u = nullptr, v = nullptr;
        for (int k = 0; k < 3; k++) { const int64_t d = 16; nt ww = nt_mul(end(ask, k, d, 0), end(ask, k, d, 1)), y = yes(nt_gt(nt_const(.5), nt_abs(nt_sub(end(q, k, d, 0), end(q, k, d, 1))))), e = nt_sum_all(nt_mul(odds(nt_add(end(c, k, d, 0), end(c, k, d, 1)), y), ww)); u = u ? nt_add(u, e) : e, v = v ? nt_add(v, nt_sum_all(ww)) : nt_sum_all(ww); }
        parts[H_SURE] = nt_div(u, nt_adds(v, 1)), L = nt_add(L, nt_muls(parts[H_SURE], HW[H_SURE]));
    }
    return L;
}
static nt loss_of(nt U, nt F, nt w, nt fib, nt *parts)
{
    const int64_t Q = nt_dim(F, 0); nt r = nt_sub(nt_reshape(U, 3, (int64_t[]){Q, Q, Q}), F), sw = nt_adds(nt_sum_all(w), 1);
    nt m = nt_div(nt_sum_all(nt_mul(r, w)), sw), L = nt_muls(nt_div(nt_sum_all(nt_mul(rob(nt_sub(r, m)), w)), sw), LW[0]);
    parts[0] = nt_muls(L, 1 / fmax(LW[0], 1e-9));
    for (int i = 0; i < 4; i++) {
        nt s = nullptr, n = nullptr; const int64_t d = GAP[i]; if (2 * d > Q) { parts[1 + i] = nt_const(0); continue; }
        for (int k = 0; k < 3; k++) {
            int64_t a0[3] = {0, 0, 0}, a1[3] = {Q, Q, Q}, b0[3] = {0, 0, 0}, b1[3] = {Q, Q, Q}; a0[k] = d, b1[k] = Q - d;
            nt ww = nt_mul(nt_slice(w, a0, a1), nt_slice(w, b0, b1)), t = nt_sum_all(nt_mul(rob(nt_sub(nt_slice(r, a0, a1), nt_slice(r, b0, b1))), ww)), q = nt_sum_all(ww);
            s = s ? nt_add(s, t) : t, n = n ? nt_add(n, q) : q;
        }
        parts[1 + i] = nt_div(s, nt_adds(n, 1)), L = nt_add(L, nt_muls(parts[1 + i], LW[1 + i]));
    }
    if (STEPW > 0 && SOLVE) {   /* each step against its own two cells' labels, before anything is added up: through the solve an error of a whole crop's mean is hundreds of times as loud as one sheet too few */
        const int64_t n = Q / 2, s6[6] = {n, 2, n, 2, n, 2}; nt k = nt_sum(nt_reshape(w, 6, s6), 42u, 0), f = nt_div(nt_sum(nt_reshape(nt_mul(F, w), 6, s6), 42u, 0), nt_adds(k, 1e-3)), g = nt_reshape(nt_cast(G3, NT_F32), 4, (int64_t[]){3, n, n, n}), s = nullptr, c = nullptr;
        k = nt_cast(nt_gt(k, nt_const(3.5)), NT_F32);   /* (half of its eight cells asked) */
        for (int i = 0; i < 3; i++) {
            int64_t a0[3] = {0, 0, 0}, a1[3] = {n, n, n}, b0[3] = {0, 0, 0}, b1[3] = {n, n, n}; a0[i] = 1, b1[i] = n - 1;
            nt gi = nt_reshape(nt_slice(g, (int64_t[]){i, 0, 0, 0}, (int64_t[]){i + 1, b1[0], b1[1], b1[2]}), 3, b1), ww = nt_mul(nt_slice(k, a0, a1), nt_slice(k, b0, b1));
            nt e = nt_sum_all(nt_mul(rob(nt_sub(gi, nt_sub(nt_slice(f, a0, a1), nt_slice(f, b0, b1)))), ww)), q = nt_sum_all(ww); s = s ? nt_add(s, e) : e, c = c ? nt_add(c, q) : q;
        }
        parts[5] = nt_div(s, nt_adds(c, 1)), L = nt_add(L, nt_muls(parts[5], STEPW));
    } else parts[5] = nt_const(0);
    if (PHW > 0) {
        nt q = nt_reshape(nt_cast(PH, NT_F32), 4, (int64_t[]){2, Q, Q, Q}), f = nt_muls(F, 2 * M_PI), e0 = nt_sub(nt_reshape(nt_slice(q, (int64_t[]){0, 0, 0, 0}, (int64_t[]){1, Q, Q, Q}), 3, (int64_t[]){Q, Q, Q}), nt_cos(f)), e1 = nt_sub(nt_reshape(nt_slice(q, (int64_t[]){1, 0, 0, 0}, (int64_t[]){2, Q, Q, Q}), 3, (int64_t[]){Q, Q, Q}), nt_sin(f));
        parts[6] = nt_div(nt_sum_all(nt_mul(nt_add(nt_square(e0), nt_square(e1)), w)), sw), L = nt_add(L, nt_muls(parts[6], PHW));
    } else parts[6] = nt_const(0);
    return heads_loss(L, r, F, w, fib, parts + 7);
}
static nt feed(const crop *c, nt ax[3][2])
{
    const int64_t Q = P / 4;
    for (int i = 0; i < 3; i++) for (int k = 0; k < 2; k++) ax[i][k] = nt_input_ref(NT_F32, 1, &Q, c->ax[i][k]);
    nt u = nt_cast(nt_input_ref(NT_U8, 5, (int64_t[]){1, 1, P, P, P}, c->ct), NT_F32);
    return nt_where(nt_gt(u, nt_const(0)), nt_mul(nt_sub(u, nt_input(NT_F32, 0, nullptr, &c->mu)), nt_input(NT_F32, 0, nullptr, &c->g)), nt_const(0));
}
/* the answer against the labels: of pairs of asked cells d cells apart along an axis, the share over half a turn off (and over a quarter), d of 4 (.15 mm), 16 (.6), 64 (2.4 mm); then of cells the share over half a turn from the crop's middle value; then how much of the turns asked for it keeps */
typedef struct { double n[3], q[3], h[3], cn, ch, xx, xy; } tally;
static float nth(float *r, int64_t n, int64_t k)   /* the k-th smallest of r, which is left in disorder */
{
    int64_t a = 0, b = n - 1;
    while (a < b) {
        const float p = r[(a + b) / 2]; int64_t i = a, j = b;
        while (i <= j) { while (r[i] < p) i++; while (r[j] > p) j--; if (i <= j) { const float s = r[i]; r[i++] = r[j], r[j--] = s; } }
        if (k <= j) b = j; else if (k >= i) a = i; else break;
    }
    return r[k];
}
typedef struct { const crop *c; const float *U; int64_t z0, z1, A, B; float m; tally t; } jpart;
static void *judge_part(void *v)   /* planes z0 to z1 */
{
    static const int D[3] = {4, 16, 64}; jpart *j = v; tally t = {0}; const int64_t Q = P / 4, A = j->A, B = j->B, st[3] = {Q * Q, Q, 1}; const float *U = j->U, *F = j->c->f; const uint8_t *W = j->c->w; const float m = j->m;
    for (int64_t z = j->z0; z < j->z1; z++) for (int64_t y = A; y < B; y++) {
        const int64_t q = (z * Q + y) * Q, p[3] = {z, y, A}; int32_t cn = 0, ch = 0;
        for (int64_t i = q + A; i < q + B; i++) { const int on = W[i] == 100; cn += on, ch += on & (fabsf(U[i] - F[i] - m) > .5f); }
        t.cn += cn, t.ch += ch; if (!cn) continue;
        for (int k = 0; k < 3; k++) for (int d = 0; d < 3; d++) {
            if (p[k] + D[d] >= B) continue;
            const int64_t s = D[d] * st[k], e1 = q + (k == 2 ? B - D[d] : B); const float *u = U + s, *f = F + s; const uint8_t *w = W + s; int32_t n = 0, a4 = 0, a2 = 0;
            for (int64_t i = q + A; i < e1; i++) { const int on = (W[i] == 100) & (w[i] == 100); const float e = fabsf(u[i] - U[i] - (f[i] - F[i])); n += on, a4 += on & (e > .25f), a2 += on & (e > .5f); }
            t.n[d] += n, t.q[d] += a4, t.h[d] += a2; if (d != 1 || !n) continue;
            double xx = 0, xy = 0; for (int64_t i = q + A; i < e1; i++) { const double on = (W[i] == 100) & (w[i] == 100), b = (double)(f[i] - F[i]) * on; xx += b * b, xy += (double)(u[i] - U[i]) * b; }
            t.xx += xx, t.xy += xy;
        }
    }
    return j->t = t, nullptr;
}
/* what one crop's answer adds to the tallies a and b (b: nullptr, or another that it counts for too) */
static void judge(const crop *c, const float *U, int64_t in, tally *a, tally *b)   /* in: the middle in^3 cells alone */
{
    enum { NT = 4 }; const int64_t Q = P / 4, A = (Q - in) / 2, B = A + in; float *r = xm(4 * (size_t)(c->in + 1)); int64_t n = 0;
    for (int64_t z = A; z < B; z++) for (int64_t y = A; y < B; y++) for (int64_t x = A; x < B; x++) { const int64_t i = (z * Q + y) * Q + x; if (c->w[i] == 100 && n <= c->in) r[n++] = U[i] - c->f[i]; }
    if (!n) { free(r); return; }
    const float m = nth(r, n, n / 2); free(r);
    jpart j[NT]; pthread_t th[NT]; int up[NT] = {0};
    for (int i = 0; i < NT; i++) { j[i] = (jpart){.c = c, .U = U, .z0 = A + in * i / NT, .z1 = A + in * (i + 1) / NT, .A = A, .B = B, .m = m}; if (i) up[i] = !pthread_create(&th[i], nullptr, judge_part, &j[i]); }
    for (int i = 0; i < NT; i++) if (!up[i]) judge_part(&j[i]);
    for (int i = 0; i < NT; i++) {
        if (up[i]) pthread_join(th[i], nullptr);
        for (int k = 0; k < 2; k++) { tally *t = k ? b : a; const tally *s = &j[i].t; if (!t) continue; for (int d = 0; d < 3; d++) t->n[d] += s->n[d], t->q[d] += s->q[d], t->h[d] += s->h[d]; t->cn += s->cn, t->ch += s->ch, t->xx += s->xx, t->xy += s->xy; }
    }
}
static void say(FILE *f, const tally *t)
{
    for (int d = 0; d < 3; d++) fprintf(f, "\t%.2f\t%.2f", 100 * t->h[d] / fmax(t->n[d], 1), 100 * t->q[d] / fmax(t->n[d], 1));
    fprintf(f, "\t%.2f\t%.3f", 100 * t->ch / fmax(t->cn, 1), t->xy / fmax(t->xx, 1e-9));
}

/* the grey between air and papyrus: the cut that parts the greys of 400 blocks of 64^3 strewn over the scan best (Otsu; voxels of 0 are masked and left out) */
static int grey(const char *path)
{
    nt_arr *a = nt_arr_open(path);
    if (!a) die(nt_data_error(), path);
    int64_t d[3], h[256] = {0}; nt_arr_shape(a, d);
    uint8_t *b = xm(S * S * S); uint64_t r = 7;
    for (int got = 0, t = 0; got < 400 && t < 4000; t++) {
        int64_t o[3], n = 0;
        for (int i = 0; i < 3; i++) o[i] = d[i] > S ? (int64_t)(ru(&r) * (double)(d[i] - S)) : 0;
        if (nt_arr_read(a, (int64_t[]){o[0], o[1], o[2], S, S, S}, NT_D_U8, b)) die(nt_data_error(), path);
        for (int i = 0; i < S * S * S; i++) n += b[i] > 0;
        if (n * 10 < S * S * S * 9) continue;
        for (int i = 0; i < S * S * S; i++) h[b[i]]++;
        got++;
    }
    double n = 0, m = 0, c = 0, q = 0, best = -1; int at = 0;
    for (int i = 1; i < 256; i++) n += (double)h[i], m += (double)h[i] * i;
    for (int i = 1; i < 255; i++) { c += (double)h[i], q += (double)h[i] * i; if (c > 0 && c < n) { const double e = q / c - (m - q) / (n - c), v = c * (n - c) * e * e; if (v > best) best = v, at = i + 1; } }
    return printf("%d\n", at), 0;
}

/* the net's answers on the val places, by the averaged weights av, against the labels; OUT: each answer goes to OUT/answer-K.f32 too (crops: dry --places 1) */
/* --w8: this process only reads, and levels of w8 channels or more in 8 bits (as infer's read24). Before the first step; the environment's own NWC_ACT, NWC_PREC or NWC_PREC_SET: as that says */
static void read8(int w8)
{
    if (w8 < 1 || getenv("NWC_ACT") || getenv("NWC_PREC") || getenv("NWC_PREC_SET")) return;
    static char t[512]; size_t n = (size_t)snprintf(t, sizeof t, "="); int w = 0;
    for (int l = 0; l < 6; l++) if (CW[l] >= w8) w = 1, n += (size_t)snprintf(t + n, sizeof t - n, "infer:?~act:mul:[1,%d,%lld, 8.8..;", CW[l], (long long)(P / 2 >> l));
    if (w) setenv("NWC_PREC", "auto", 1), setenv("NWC_ACT", "", 1), setenv("NWC_GEMM", "bf16", 0), setenv("NWC_INF_MAT", "0", 0), nt_prec_file(t), nt_store16(NT_S16_MX);
}
static void val_all(int64_t at, int64_t valn, crop *vc, nt ax[3][2], nt *av, float *U, FILE *vf, const char *out)
{
    /* a place is only sent off: while the card reads the next one, the last one's answer is written down and judged */
    const int64_t Q = P / 4; const size_t NQ = (size_t)(Q * Q * Q); float *u[2] = {U, xm(4 * NQ)}, *ph[2] = {}, *su[2] = {};
    for (int k = 0; k < 2 && out; k++) ph[k] = PHW > 0 ? xm(8 * NQ) : nullptr, su[k] = HW[H_SURE] > 0 ? xm(4 * NQ) : nullptr;
    tally t = {0}, *tv = calloc((size_t)NV, sizeof *tv), *ti = calloc((size_t)NV, sizeof *ti); nt *q = PR.p; PR.p = av, N24_READ = 1;
    for (int i = 0; i <= valn; i++) {
        if (i < valn) { const int k = i & 1; nt_step_begin(); nt y2 = wind_net(feed(&vc[i], ax), ax); nt_out(y2, u[k]); if (ph[k]) nt_out(nt_cast(PH, NT_F32), ph[k]); if (su[k]) nt_out(SUR, su[k]); nt_step_end_async(); }
        else nt_sync();
        if (!i) continue;
        const int l = i - 1, k = l & 1; const crop *c = &vc[l];
        if (out) { char p[1200]; snprintf(p, sizeof p, "%s/answer-%d.f32", out, l); FILE *f = fopen(p, "wb"); if (!f || fwrite(u[k], 4, NQ, f) != NQ || (ph[k] && fwrite(ph[k], 8, NQ, f) != NQ) || (su[k] && fwrite(su[k], 4, NQ, f) != NQ) || fclose(f)) die("cannot write", p); }
        judge(c, u[k], Q, &t, &tv[c->scr]); if (INNER) judge(c, u[k], INNER / 4, &ti[c->scr], nullptr);
    }
    PR.p = q, N24_READ = 0; fprintf(vf, "%lld", (long long)at), say(vf, &t), fputc('\n', vf), fflush(vf);
    printf("== val at %lld: wrong by over half a turn at .15 mm %.1f %%, .6 mm %.1f, 2.4 mm %.1f; kept %.2f of the turns\n", (long long)at, 100 * t.h[0] / fmax(t.n[0], 1), 100 * t.h[1] / fmax(t.n[1], 1), 100 * t.h[2] / fmax(t.n[2], 1), t.xy / fmax(t.xx, 1e-9)), fflush(stdout);
    for (int v = 0; NV > 1 && v < NV; v++) if (tv[v].n[0] > 0) printf("   %s: %.1f %%, %.1f, %.1f; kept %.2f\n", V[v].name, 100 * tv[v].h[0] / tv[v].n[0], 100 * tv[v].h[1] / fmax(tv[v].n[1], 1), 100 * tv[v].h[2] / fmax(tv[v].n[2], 1), tv[v].xy / fmax(tv[v].xx, 1e-9)), fflush(stdout);
    for (int v = 0; INNER && v < NV; v++) if (ti[v].n[0] > 0) printf("   %s, the middle %lld: %.2f %%, %.2f; kept %.3f (%.0f pairs)\n", V[v].name, (long long)INNER, 100 * ti[v].h[0] / ti[v].n[0], 100 * ti[v].h[1] / fmax(ti[v].n[1], 1), ti[v].xy / fmax(ti[v].xx, 1e-9), ti[v].n[1]), fflush(stdout);
    free(tv), free(ti), free(u[1]); for (int k = 0; k < 2; k++) free(ph[k]), free(su[k]);
}

/* how far the net really looks: the val places once more with all that lies further than R voxels from the middle taken away, by blank (0: not scanned) and by another place's scan, its greys fitted; the answers go to OUT/blank-R and OUT/other-R, and
   the judge's line for the middle --inner voxels tells what the lost surroundings cost */
static void reach(const char *list, int64_t at, int64_t valn, crop *vc, nt ax[3][2], nt *av, float *U, FILE *vf, const char *out)
{
    const size_t P3 = (size_t)(P * P * P); uint8_t **was = xm(sizeof *was * (size_t)valn); char p[1300];
    for (int i = 0; i < valn; i++) was[i] = vc[i].ct, vc[i].ct = xm(P3);
    for (int kind = 0; kind < 2; kind++) for (const char *q = list; q && *q; q = strchr(q, ','), q = q ? q + 1 : q) {
        const int64_t R = atoll(q);
        for (int i = 0; i < valn; i++) {
            const crop *a = &vc[i], *b = &vc[(i + valn / 2) % valn]; const uint8_t *o = was[(i + valn / 2) % valn];
            uint8_t fit[256] = {0}; for (int v = 1; v < 256; v++) fit[v] = (uint8_t)fmin(255, fmax(1, ((double)v - b->mu) * b->g / a->g + a->mu + .5));
            for (int64_t z = 0, k = 0; z < P; z++) for (int64_t y = 0; y < P; y++) for (int64_t x = 0; x < P; x++, k++) {
                const int in = z >= P / 2 - R && z < P / 2 + R && y >= P / 2 - R && y < P / 2 + R && x >= P / 2 - R && x < P / 2 + R;
                vc[i].ct[k] = in ? was[i][k] : kind ? fit[o[k]] : 0;
            }
        }
        snprintf(p, sizeof p, "%s/%s-%lld", out, kind ? "other" : "blank", (long long)R), mkdir(p, 0755); printf("-- %s beyond %lld voxels\n", kind ? "another place" : "blank", (long long)R);
        val_all(at, valn, vc, ax, av, U, vf, p);
    }
    for (int i = 0; i < valn; i++) free(vc[i].ct), vc[i].ct = was[i];
    free(was);
}

/* the loss and the gradient at the places vc, each parameter's one after the other in their order, before any clipping */
static void grads(int64_t n, crop *vc, nt ax[3][2], const char *out)
{
    const int64_t Q = P / 4, c3[3] = {Q, Q, Q}; nt *g = xm(sizeof *g * (size_t)PR.n); size_t all = 0; char p[1200];
    for (int i = 0; i < PR.n; i++) all += (size_t)nt_numel(PR.p[i]);
    float *v = xm(4 * all), L;
    for (int k = 0; k < n; k++) {
        crop *c = &vc[k]; nt pr[7 + NHEAD]; size_t at = 0; nt_step_begin();
        nt x = feed(c, ax), y = wind_net(x, ax), l = loss_of(y, nt_input_ref(NT_F32, 3, c3, c->f), nt_muls(nt_cast(nt_input_ref(NT_U8, 3, c3, c->w), NT_F32), .01), HW[H_FIB] > 0 ? nt_cast(nt_input_ref(NT_U8, 3, c3, c->fib), NT_F32) : nullptr, pr);
        nt_grad(l, PR.n, PR.p, g), nt_out(l, &L);
        for (int i = 0; i < PR.n; i++) nt_out(nt_cast(g[i], NT_F32), v + at), at += (size_t)nt_numel(PR.p[i]);
        nt_step_end();
        snprintf(p, sizeof p, "%s/grad-%d.f32", out, k); FILE *f = fopen(p, "wb"); if (!f || fwrite(v, 4, all, f) != all || fclose(f)) die("cannot write", p);
        snprintf(p, sizeof p, "%s/grad.tsv", out), f = fopen(p, k ? "a" : "wb"); if (!f) die("cannot write", p);
        if (!k) { fprintf(f, "parameters"); for (int i = 0; i < PR.n; i++) fprintf(f, "\t%d:%lld:%d", PR.id[i], (long long)nt_numel(PR.p[i]), nt_rank(PR.p[i])); fputc('\n', f); }
        fprintf(f, "%d\t%.8g\n", k, (double)L), fclose(f), printf("place %d: loss %.7f\n", k, (double)L), fflush(stdout);
    }
    free(g), free(v);
}
/* a crop that dry wrote: DIR/crop-K.u8, .f32, .w8 and .ax (the six axes' numbers, then the greys' middle and one over their deviation) */
static int crop_read(const char *dir, int k, crop *c)
{
    const size_t Q = (size_t)P / 4, n[4] = {64 * Q * Q * Q, 4 * Q * Q * Q, Q * Q * Q, 4 * (6 * Q + 2)}; float *a = xm(n[3]); void *d[4] = {c->ct, c->f, c->w, a}; char p[1200];
    for (int i = 0; i < 4; i++) { snprintf(p, sizeof p, "%s/crop-%d.%s", dir, k, (const char *[]){"u8", "f32", "w8", "ax"}[i]); FILE *f = fopen(p, "rb"); const int ok = f && fread(d[i], 1, n[i], f) == n[i]; if (f) fclose(f); if (!ok) return free(a), 0; }
    for (int i = 0; i < 6; i++) memcpy(c->ax[i / 2][i % 2], a + (size_t)i * Q, 4 * Q);
    c->scr = 0, c->in = 0; for (size_t i = 0; i < n[2]; i++) c->in += c->w[i] > 1;
    return c->mu = a[6 * Q], c->g = a[6 * Q + 1], free(a), 1;
}
static int folder(const char *p) { struct stat s; return !stat(p, &s) && S_ISDIR(s.st_mode); }
static void at_read(const char *p)
{
    FILE *f = rb(p); char s[200]; AT = xm(sizeof *AT * 4096);
    while (fgets(s, sizeof s, f)) if (NAT < 4096 && sscanf(s, "%lld %lld %lld", (long long *)&AT[NAT][0], (long long *)&AT[NAT][1], (long long *)&AT[NAT][2]) == 3) NAT++;
    fclose(f); if (!NAT) die("no corner z y x in", p);
}
int main(int argc, char **argv)
{
    if (argc < 3) return fprintf(stderr, "usage: the head of src/wind96.c\n"), 2;
    if (!strcmp(argv[1], "grey")) return grey(argv[2]);
    const int dry = !strcmp(argv[1], "dry"), score = !strcmp(argv[1], "score"), grd = !strcmp(argv[1], "grad"), dir = (grd || score) && argc > 2 && folder(argv[2]), made = dir || (grd && argc > 2 && !strcmp(argv[2], "-")), tm = !strcmp(argv[1], "time") || made; int a0 = grd || made ? 4 : tm ? 2 : dry ? 5 : 4;
    const char *net = "8,24,40,64,80,96/1,1,2,2,2,2/0,1,1,1,1", *from = nullptr, *rch = nullptr; int64_t steps = 20000, warm = 300, save = 1000, every = 500, valn = 12, workers = 6; double lr = 1e-3, ema = .999, minutes = 0; int places = 0, muon = 0, tsteps = 12, reads = 0, w8 = 0; double alr = 3e-4;
    for (int i = a0; i + 1 < argc; i += 2) {
        const char *k = argv[i], *v = argv[i + 1];
        if (!strcmp(k, "--net")) net = v; else if (!strcmp(k, "--w8")) w8 = atoi(v); else if (!strcmp(k, "--reach")) rch = v; else if (!strcmp(k, "--soft")) SOFT = atoi(v); else if (!strcmp(k, "--deep")) { if (sscanf(v, "%d,%d/%d,%d/%d", &DW[0], &DW[1], &DD[0], &DD[1], &DU) != 5) die("--deep W6,W7/D6,D7/U6, not", v); } else if (!strcmp(k, "--p")) P = atoll(v); else if (!strcmp(k, "--rim")) RIM = atoll(v); else if (!strcmp(k, "--inner")) INNER = atoll(v); else if (!strcmp(k, "--steps")) steps = atoll(v), tsteps = (int)steps; else if (!strcmp(k, "--reads")) reads = atoi(v); else if (!strcmp(k, "--lr")) lr = atof(v); else if (!strcmp(k, "--warmup")) warm = atoll(v);
        else if (!strcmp(k, "--seed")) SEED = (uint64_t)atoll(v); else if (!strcmp(k, "--workers")) workers = atoll(v); else if (!strcmp(k, "--save")) save = atoll(v); else if (!strcmp(k, "--every")) every = atoll(v); else if (!strcmp(k, "--valn")) valn = atoll(v);
        else if (!strcmp(k, "--from")) from = v; else if (!strcmp(k, "--at")) at_read(v); else if (!strcmp(k, "--heads")) { if (sscanf(v, "%lf,%lf,%lf,%lf,%lf", &HW[0], &HW[1], &HW[2], &HW[3], &HW[4]) < 4) die("--heads SCALE,EDGE,DIR,SURE,FIBRES, not", v); } else if (!strcmp(k, "--aug")) { if (sscanf(v, "%lf,%lf,%lf", &AUG.bend, &AUG.holes, &AUG.grey) != 3) die("--aug BEND,HOLES,GREY, not", v); } else if (!strcmp(k, "--ema")) ema = atof(v); else if (!strcmp(k, "--scale")) SCALE = atof(v); else if (!strcmp(k, "--grey")) GREY = atof(v); else if (!strcmp(k, "--fillw")) FILLW = atof(v); else if (!strcmp(k, "--loss")) { if (sscanf(v, "%lf,%lf,%lf,%lf,%lf,%lf", LW, LW + 1, LW + 2, LW + 3, LW + 4, &STEPW) != 6) die("--loss FAR,D2,D6,D16,D48,STEP, not", v); } else if (!strcmp(k, "--solve")) SOLVE = atoi(v); else if (!strcmp(k, "--fixed")) FIXED = atoi(v); else if (!strcmp(k, "--phase")) PHW = atof(v); else if (!strcmp(k, "--opt")) muon = !strcmp(v, "muon"); else if (!strcmp(k, "--alr")) alr = atof(v); else if (!strcmp(k, "--norm")) N24_NORM = atoi(v); else if (!strcmp(k, "--minutes")) minutes = atof(v); else if (!strcmp(k, "--places")) places = atoi(v);
        else die("what is", k);
    }
    if (net_parse(net)) die("--net W0,..W5/D0,..D5/U0,..U4, not", net);
    if (P % 64 || P < 128) die("--p: a multiple of 64", nullptr);
    const int64_t Q = P / 4, NQ = Q * Q * Q; const double T0 = now(); char p[1200], tmp[1300];
    if (!tm) {
        FILE *f = rb(argv[2]); char s[4000]; mkdir(argv[3], 0777);
        while (fgets(s, sizeof s, f)) if (*s != '#' && *s > ' ') { if (NV == MAXV) die("too many scrolls", nullptr); open_scroll(&V[NV++], s); }
        fclose(f); if (!NV) die("nothing in", argv[2]);
        fflush(stdout);
    }
    if (dry) {
        crop c; crop_alloc(&c); const int N = AT && atoi(argv[4]) > NAT ? (int)NAT : atoi(argv[4]); if (AT) places = 1;
        for (int i = 0; i < N; i++) {
            const double t = now(); crop_make((uint64_t)i, places, &c); double lo = 1e9, hi = -1e9; int64_t fr[10] = {0}, up = 0, all = 0;
            for (int64_t q = 0; q < NQ; q++) if (c.w[q]) { const double u = c.f[q]; lo = fmin(lo, u), hi = fmax(hi, u), fr[(int)((u - floor(u)) * 10) % 10]++; }
            for (int64_t q = 0; q + 1 < NQ; q++) if (c.w[q] && c.w[q + 1] && (q + 1) % Q) all++, up += fabsf(c.f[q + 1] - c.f[q]) > 1;
            printf("%d %s at %lld %lld %lld, stretch %.3f %.3f %.3f, %.0f mm from the middle, asked %.3f of the cells, turns %.1f to %.1f, steps over 1 turn %.5f; parts of a turn", i, V[c.scr].name, (long long)c.o[0], (long long)c.o[1], (long long)c.o[2], c.sc[0], c.sc[1], c.sc[2], c.r0 * .0095, (double)c.in / (double)NQ, lo, hi, (double)up / fmax((double)all, 1));
            for (int k = 0; k < 10; k++) printf(" %.3f", (double)fr[k] / fmax((double)c.in, 1)); printf("; %.0f ms\n", (now() - t) * 1e3), fflush(stdout);
            if (i < 8 || places) { float *a = xm(4 * (size_t)(6 * Q + 2)); for (int k = 0; k < 6; k++) memcpy(a + k * Q, c.ax[k / 2][k % 2], 4 * (size_t)Q); a[6 * Q] = c.mu, a[6 * Q + 1] = c.g; const void *d[4] = {c.ct, c.f, c.w, a}; const size_t n[4] = {(size_t)(P * P * P), 4 * (size_t)NQ, (size_t)NQ, 4 * (size_t)(6 * Q + 2)}; for (int k = 0; k < 4; k++) { snprintf(p, sizeof p, "%s/crop-%d.%s", argv[3], i, (const char *[]){"u8", "f32", "w8", "ax"}[k]); FILE *f = fopen(p, "wb"); if (!f || fwrite(d[k], 1, n[k], f) != n[k] || fclose(f)) die("cannot write", p); } free(a); }
        }
        return 0;
    }
    PR.name = "wind", PR.seed = SEED << 20;
    crop z0; crop_alloc(&z0); memset(z0.ct, 0, (size_t)(P * P * P)), memset(z0.f, 0, 4 * (size_t)NQ), memset(z0.w, 0, (size_t)NQ), z0.fib ? memset(z0.fib, 0, (size_t)NQ) : nullptr, z0.mu = 0, z0.g = 1;
    for (int i = 0; i < 3; i++) for (int k = 0; k < 2; k++) for (int64_t j = 0; j < Q; j++) z0.ax[i][k][j] = (float)(j + 1);
    if (tm) { uint64_t r = 1; for (int64_t i = 0; i < P * P * P; i += 8) { const uint64_t q = rn(&r) | 0x0101010101010101ull; memcpy(z0.ct + i, &q, 8); } for (int64_t i = 0; i < NQ; i++) z0.w[i] = rn(&r) % 3 ? 100 : 0, z0.f[i] = (float)(i % Q) * .1f; z0.mu = 128, z0.g = 1.f / 74; }
    if (w8 && !score && !(tm && reads)) die("--w8 goes with score and time --reads", nullptr);
    read8(w8);
    nt ax[3][2]; float dum;
    nt_step_begin(); { nt q = wind_net(feed(&z0, ax), ax); nt_out(nt_sum_all(q), &dum); } nt_step_end();
    int64_t np = 0; nt *av = xm(sizeof *av * (size_t)PR.n), *g = xm(sizeof *g * (size_t)PR.n);
    for (int i = 0; i < PR.n; i++) { char nm[32]; int64_t d[8]; for (int k = 0; k < nt_rank(PR.p[i]); k++) d[k] = nt_dim(PR.p[i], k); snprintf(nm, sizeof nm, "ema.%d", PR.id[i]), av[i] = nt_state(nm, nt_rank(PR.p[i]), d), np += nt_numel(PR.p[i]); }
    nt_opt o = {0}; nt_opt_init(&o, muon ? NT_MUON : NT_ADAMW, PR.n, PR.p); o.wd = .01;
    int64_t s0 = 0; struct stat sb; snprintf(p, sizeof p, "%s/last.nwc", tm ? "." : argv[3]), snprintf(tmp, sizeof tmp, "%s.tmp", p);
    if (!tm && !stat(p, &sb)) { if (nt_load_opt(p, &o)) die("cannot load", p); s0 = (int64_t)o.t; }
    else if (from) { if (nt_load(from)) die("cannot load", from); nt_step_begin(); for (int i = 0; i < PR.n; i++) nt_assign(PR.p[i], av[i]); nt_step_end(); }
    fprintf(stderr, "wind96: %.2f M parameters from %s, cubes of %lld^3, %.0f G multiply-adds forward, from step %lld\n", (double)np * 1e-6, from ? from : "random numbers", (long long)P, N24_MAC * 1e-9, (long long)s0), formats("wind96", from || s0);
    FILE *lf = nullptr, *vf = nullptr; crop *vc = nullptr; float *U = xm(4 * (size_t)NQ);
    if (made) {
        mkdir(argv[3], 0777); if (!dir) return grads(1, &z0, ax, argv[3]), 0;
        vc = calloc((size_t)valn, sizeof *vc); int n = 0; while (n < valn && (crop_alloc(&vc[n]), crop_read(argv[2], n, &vc[n]))) n++;
        if (!n) die("no crops (crop-0.u8, .f32, .w8, .ax) of this --p in", argv[2]);
        if (grd) return grads(n, vc, ax, argv[3]), 0;
        if (!from) die("score: wants --from CKPT", nullptr);
        snprintf(p, sizeof p, "%s/val.tsv", argv[3]); if (!(vf = fopen(p, "a"))) die("cannot write", p);
        NV = 1, snprintf(V[0].name, sizeof V[0].name, "crops"); const double a = now(); val_all(0, n, vc, ax, av, U, vf, argv[3]); printf("%d places read and judged in %.2f s\n", n, now() - a);
        return fclose(vf), 0;
    }
    if (tm && reads) {
        double sum = 0; N24_READ = N24_NORM;   /* (--norm 0: as until 1 January 2027) */
        for (int i = 0; i < reads; i++) { const double a = now(); nt_step_begin(); nt y = wind_net(feed(&z0, ax), ax); nt_out(y, U); nt_step_end(); const double b = now(); sum = 0; for (int64_t q = 0; q < NQ; q++) sum += fabs((double)U[q]); printf("read %d sum %.6g, %.1f ms\n", i + 1, sum / (double)NQ, (b - a) * 1e3), fflush(stdout); }
        return 0;
    }
    if (tm) steps = tsteps, save = every = 1 << 30;
    else {
        char q[1200]; snprintf(q, sizeof q, "%s/train.tsv", argv[3]), lf = fopen(q, "a"), snprintf(q, sizeof q, "%s/val.tsv", argv[3]), vf = fopen(q, "a"); if (!lf || !vf) die("cannot write into", argv[3]);
        LD.cap = (uint64_t)workers + 3, LD.head = LD.next = (uint64_t)s0, LD.c = calloc(LD.cap, sizeof *LD.c); for (uint64_t i = 0; i < LD.cap; i++) crop_alloc(&LD.c[i]);
        int any = 0; if (AT && !score && !grd) die("--at goes with score, grad and dry", nullptr); if (AT) any = 1, valn = NAT; for (int i = 0; i < NV; i++) any |= tested(&V[i]); if (!any) valn = 0;
        vc = calloc((size_t)valn + 1, sizeof *vc); for (int i = 0; i < valn; i++) crop_alloc(&vc[i]), crop_make((uint64_t)i, 1, &vc[i]);
        for (int i = 0; i < workers && !score && !grd; i++) { pthread_t t; pthread_create(&t, nullptr, worker, nullptr), pthread_detach(t); }
        if (valn) printf("%lld val places ready, %.0f s\n", (long long)valn, now() - T0), fflush(stdout);
        if (grd) { if (!valn) die("grad: wants a box kept back in LIST", nullptr); return grads(valn, vc, ax, argv[3]), fclose(lf), fclose(vf), 0; }
        if (score) { if (!from || !valn) die("score: wants --from CKPT and a box kept back in LIST", nullptr); val_all(s0, valn, vc, ax, av, U, vf, argv[3]); if (rch) reach(rch, s0, valn, vc, ax, av, U, vf, argv[3]); return fclose(lf), fclose(vf), 0; }
    }
    double sum = 0, sn = 0, last = 0;
    /* a step is only sent off (nt_step_end_async): the one before it has landed by then and is written down while this one computes and the next cube goes up. The first step, one before a save or a score, and the last are waited for, so nothing is saved that was not looked at */
    struct { int64_t s; crop *c; float loss, gn, pt[7 + NHEAD]; int sc; double a, b; } fl[2];
    for (int64_t s = s0, up = 0; s < steps; s++) {
        const double a = now(); crop *c = &z0;
        if (!tm) { pthread_mutex_lock(&LD.mu); c = &LD.c[(uint64_t)s % LD.cap]; while (!c->ready) pthread_cond_wait(&LD.cv, &LD.mu); pthread_mutex_unlock(&LD.mu); }
        auto f = &fl[s & 1]; f->s = s, f->c = c, f->sc = !tm && s % 25 == 0, f->a = a, f->b = now();
        const int stop = s + 1 == steps || (minutes > 0 && now() - T0 > 60 * minutes), rest = s == s0 || stop || (s + 1) % save == 0 || (valn && (s + 1) % every == 0);
        o.lr = lr * (s < warm ? (double)(s + 1) / (double)warm : .01 + .99 * .5 * (1 + cos(M_PI * (double)(s - warm) / fmax((double)(steps - warm), 1))));
        o.adam_lr = alr * o.lr / lr;
        const float da = (float)(1 - fmin(ema, (double)(s + 1) / (double)(s + 100)));
        nt_step_begin();
        nt x = feed(c, ax), F = nt_input_ref(NT_F32, 3, (int64_t[]){Q, Q, Q}, c->f), w = nt_muls(nt_cast(nt_input_ref(NT_U8, 3, (int64_t[]){Q, Q, Q}, c->w), NT_F32), .01), y = wind_net(x, ax), pr[7 + NHEAD], fb = HW[H_FIB] > 0 ? nt_cast(nt_input_ref(NT_U8, 3, (int64_t[]){Q, Q, Q}, c->fib), NT_F32) : nullptr, L = loss_of(y, F, w, fb, pr);
        nt_grad(L, PR.n, PR.p, g);
        nt n2 = nullptr; for (int i = 0; i < PR.n; i++) { nt q = nt_sum_all(nt_square(nt_cast(g[i], NT_F32))); n2 = n2 ? nt_add(n2, q) : q; }
        nt G = nt_sqrt(n2), k = nt_min(nt_const(1), nt_div(nt_const(10), nt_adds(G, 1e-12))); for (int i = 0; i < PR.n; i++) g[i] = nt_mul(g[i], k);
        nt_opt_step(&o, g);
        nt dw = nt_input(NT_F32, 0, nullptr, &da); for (int i = 0; i < PR.n; i++) nt_assign(av[i], nt_add(av[i], nt_mul(nt_sub(PR.p[i], av[i]), dw)));
        nt_out(L, &f->loss), nt_out(G, &f->gn); for (int i = 0; i < 7 + NHEAD; i++) nt_out(pr[i], &f->pt[i]); if (f->sc) nt_out(y, U);
        if (rest) nt_step_end(); else nt_step_end_async();
        for (int k = up ? 0 : 1; k < 1 + rest; k++) {   /* what has landed: the step before if it was only sent off, then this one if it was waited for */
            f = &fl[(s + k + 1) & 1], c = f->c; const long long n = f->s + 1;
            const double e = now(), ms = (e - fmax(f->b, last)) * 1e3, wait = (f->b - f->a) * 1e3; last = e; if (!isfinite(f->loss) || !isfinite(f->gn)) die("loss or gradient not finite", nullptr);
            if (tm) { printf("step %lld loss %.4f, %.1f ms\n", n, (double)f->loss, ms); if (n == steps) { const nt_mem_info m = nt_mem_last(); printf("memory: %.2f GB for maps, %.2f GB for parameters, %d maps computed twice, %d moved out\n", (double)m.arena * 1e-9, (double)m.params * 1e-9, m.recompute, m.offload); } fflush(stdout); continue; }
            fprintf(lf, "%lld\t%.4f\t%.0f\t%.0f\t%.3g\t%s\t%lld\t%lld\t%lld", n, (double)f->loss, ms, wait, (double)f->gn, V[c->scr].name, (long long)c->o[0], (long long)c->o[1], (long long)c->o[2]); for (int i = 0; i < 7 + NHEAD; i++) fprintf(lf, "\t%.4f", (double)f->pt[i]);
            if (f->sc) { tally t = {0}; judge(c, U, Q, &t, nullptr), say(lf, &t); } fputc('\n', lf);
            sum += f->loss, sn++; if (n % 50 == 0) fflush(lf), printf("step %lld loss %.4f, %.0f ms, waited %.0f\n", n, sum / sn, ms, wait), fflush(stdout), sum = sn = 0;
            pthread_mutex_lock(&LD.mu), c->ready = 0, LD.head++, pthread_cond_broadcast(&LD.cv), pthread_mutex_unlock(&LD.mu);
        }
        if (up = !rest, tm) continue;
        if ((s + 1) % save == 0 || stop) if (nt_save_opt(tmp, &o) || rename(tmp, p)) die("cannot write", p);
        if (valn && ((s + 1) % every == 0 || stop)) {
            val_all(s + 1, valn, vc, ax, av, U, vf, nullptr);
        }
        if (stop) break;
    }
    if (lf) fclose(lf), fclose(vf);
    return 0;
}
