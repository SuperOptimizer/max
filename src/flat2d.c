/* flat2d: a small flat ink net of our own (docs/flat-ink.md): layers of the scan about the written face in, a map of ink out. Taught, from random weights, by the maps of Reader V3, Reader V4 and Studio over our unwraps.
     flat2d pack BANK H W < pieces      pieces one after another: u8 [H][W][32] layers (papyrus first, the face at layer 16: tools/flat/cut.py), then u8 [CH][H][W]: v3, v4, st (0 not read, else 1 + 254 p), mask (0 none, 1 rim, 2 read), hand (0 unknown, 1 blank, 2 ink). H and W multiples of 128
                                        -> BANK.vc (volcomp q 1, a chunk: four squares of 128 x 128, 32 layers each), BANK.mz (the maps, zstd, a square after another), BANK.idx (int64: magic, H, W, pieces, then where each chunk and each square begins)
     flat2d train LIST OUT --net STEM[h]/F0,F1,../B0,B1,.. [options]   (h: the picture folded 2 x 2 into channels first, so everything runs at half its size; the answer is unfolded again)     LIST: a line a bank, "BANK ROLE WEIGHT": ROLE train or val
     flat2d read CKPT LIST OUTDIR --net .. --sheet 3 --views 8 --shift 0,1,-1    a bank of single windows: the middle half, u8 [shifts][views][pieces][T / 2][T / 2]
     flat2d read CKPT LIST OUTDIR --net ..                             a map a bank: OUTDIR/NAME.map, u8 [pieces][heads][H][W], 1 + 254 p, 0 nothing there
                 [--sheet 1]     a bank's neighbouring pieces read as one sheet (BANK.tsv says where they lie): no seams where they meet
                 [--over 4]      windows a quarter apart; [--logit 1] logits summed; [--views 4|8] turned and mirrored in the plane; [--shift 0,1,-1] the surface moved by layers; with these also OUTDIR/NAME.sd, how far the views lie apart, 100 x logits
     flat2d plan GRID FILE --shape Z,Y,X --um UM --core -n [--strip 8192] [--zmin Z] [--grade 2]     which chunks of the scan each swath of a laid strip needs: int32 n, then n x 3 (tools/flat/quick.py)
     flat2d whole CKPT GRID OUTDIR --net .. --ct DIR --shape .. (as plan)     the strip cut from those chunks and read, swath by swath, each as soon as OUTDIR/go-NNNNN lies there: OUTDIR/strip-LEFT-0-H-W.u8 (--from K --to K: only these swaths)
     flat2d read CKPT LIST OUTDIR --net .. --strip 8192                all banks of LIST as one strip, so many columns at a time: OUTDIR/strip-LEFT-TOP-H-W.u8 (tools/flat/whole.py)
     flat2d show BANK > planes                                         a piece after another: the scan at the face, v3, v4, st (tools/flat/pic.py)
     flat2d dump BANK > planes                                         a piece after another: the 17 layers the readers read
     flat2d raw BANK | flat2d pack NEW H W                             the bank anew without the pieces of BANK.no and without the 3 outermost layers on either side
     flat2d time CKPT|- --net .. [--batch N] [--win T]                milliseconds a window, forward only
   --heads 1|3  one output against the mean of the three maps, or one for each reader (their mean is the answer)
   --steps N --batch N --win T (256) --lr X --wd X --warmup N --ema X --seed N --jobs N (4) --every N (scores on the val banks) --depth 17 */
#include <immintrin.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <zstd.h>
#include "nt.h"
#include "nt_data.h"
#include "nt_ink.h"
#include "../third_party/volcomp/volcomp.h"

enum { NL = 32, SQ = 128, CH = 5, V3 = 0, V4, ST, MASK, HAND, MAXB = 4096, MAXS = 8 };
static const int64_t MAGIC = 0x3230443254414c46;
static void die(const char *a, const char *b) { fprintf(stderr, "flat2d: %s %s\n", a, b ? b : ""), exit(1); }
static void *xm(size_t n) { void *p = malloc(n ? n : 1); if (!p) die("out of memory", nullptr); return p; }
static const double UMP = 9.362;   /* the nets' pixel, um */
static int JOBS = 4;   /* threads that unpack (--jobs) */
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec; }
typedef struct { uint64_t s; } rng;
static uint64_t mix(uint64_t x) { x ^= x >> 30, x *= 0xbf58476d1ce4e5b9u, x ^= x >> 27, x *= 0x94d049bb133111ebu; return x ^ x >> 31; }
static double u01(rng *r) { r->s += 0x9e3779b97f4a7c15u; return (double)(mix(r->s) >> 11) * 0x1p-53; }
static double uab(rng *r, double a, double b) { return a + (b - a) * u01(r); }
static double gau(rng *r) { return sqrt(-2 * log(1 - u01(r))) * cos(2 * M_PI * u01(r)); }

/* ---- banks ---- */
static FILE *op(const char *b, const char *e, const char *m)
{
    char p[1200];
    snprintf(p, sizeof p, "%s.%s", b, e);
    FILE *f = fopen(p, m);
    if (!f) die("cannot open", p);
    return f;
}
static int pack(char **a)
{
    const int64_t H = atoll(a[1]), W = atoll(a[2]), P = H * W, ns = P / (SQ * SQ);
    if (H % SQ || W % SQ) die("sides are multiples of 128", nullptr);
    FILE *vc = op(a[0], "vc", "wb"), *mz = op(a[0], "mz", "wb");
    uint8_t *v = xm((size_t)(P * NL)), *m = xm((size_t)(P * CH)), *c = calloc(1, 128 * 128 * 128), *e = xm(VOLCOMP_ENCODE_BOUND), *q = xm(CH * SQ * SQ), *z = xm(ZSTD_compressBound(CH * SQ * SQ));
    int64_t n = 0, nv = 0, nm = 0, cv = 0, cm = 0, cap = 1 << 16, *av = xm(8 * (size_t)cap), *am = xm(8 * (size_t)cap), k = 0;
    size_t len;
    while (fread(v, 1, (size_t)(P * NL), stdin) == (size_t)(P * NL)) {
        if (fread(m, 1, (size_t)(P * CH), stdin) != (size_t)(P * CH)) die("a piece without its maps", nullptr);
        for (int64_t s = 0; s < ns; s++, k++) {
            const int64_t y0 = s / (W / SQ) * SQ, x0 = s % (W / SQ) * SQ;
            for (int64_t y = 0; y < SQ; y++) for (int64_t x = 0; x < SQ; x++) memcpy(c + (y * 128 + x) * 128 + k % 4 * NL, v + ((y0 + y) * W + x0 + x) * NL, NL);
            if (k % 4 == 3) {
                if (volcomp_encode(c, 1, e, VOLCOMP_ENCODE_BOUND, &len) || fwrite(e, 1, len, vc) != len) die("volcomp", nullptr);
                if (nv + 2 > cap || k + 2 > cap) av = realloc(av, 8 * (size_t)(cap *= 2)), am = realloc(am, 8 * (size_t)cap);
                av[nv++] = cv, cv += (int64_t)len, memset(c, 0, 128 * 128 * 128);
            }
            for (int64_t h = 0; h < CH; h++) for (int64_t y = 0; y < SQ; y++) memcpy(q + (h * SQ + y) * SQ, m + (h * H + y0 + y) * W + x0, SQ);
            len = ZSTD_compress(z, ZSTD_compressBound(CH * SQ * SQ), q, CH * SQ * SQ, 6);
            if (ZSTD_isError(len) || fwrite(z, 1, len, mz) != len) die("zstd", nullptr);
            if (nm + 2 > cap) av = realloc(av, 8 * (size_t)(cap *= 2)), am = realloc(am, 8 * (size_t)cap);
            am[nm++] = cm, cm += (int64_t)len;
        }
        n++;
    }
    if (k % 4) { if (volcomp_encode(c, 1, e, VOLCOMP_ENCODE_BOUND, &len) || fwrite(e, 1, len, vc) != len) die("volcomp", nullptr); av[nv++] = cv, cv += (int64_t)len; }
    av[nv] = cv, am[nm] = cm;
    FILE *ix = op(a[0], "idx", "wb");
    const int64_t h[6] = {MAGIC, H, W, n, nv, nm};
    if (fwrite(h, 8, 6, ix) != 6 || fwrite(av, 8, (size_t)nv + 1, ix) != (size_t)nv + 1 || fwrite(am, 8, (size_t)nm + 1, ix) != (size_t)nm + 1 || fclose(ix) || fclose(vc) || fclose(mz)) die("cannot write", a[0]);
    printf("flat2d: %s: %lld pieces of %lld x %lld, layers %.1f MB (%.3f of a byte a voxel), maps %.1f MB\n", a[0], (long long)n, (long long)H, (long long)W, (double)cv * 1e-6, (double)cv / (double)(n * P * NL + 1), (double)cm * 1e-6);
    return 0;
}
typedef struct {
    char name[512];
    int val;
    double w;
    int64_t H, W, n, ns, *av, *am;
    uint8_t *vc, *mz;   /* whole in memory? no: read as asked for */
    FILE *fv, *fm;
    pthread_mutex_t mu;
    int32_t *ink, *all;   /* squares with ink (2 % of the read ground over .5), squares with ground: piece * ns + square */
    int64_t nink, nall;
    double cm2, share;
} bank;
static bank *BK;
static int NB;
static size_t take(bank *b, FILE *f, int64_t at, int64_t n, uint8_t *o)   /* (one handle a file, its place under a lock) */
{
    pthread_mutex_lock(&b->mu);
    const int bad = fseeko(f, at, SEEK_SET) || fread(o, 1, (size_t)n, f) != (size_t)n;
    pthread_mutex_unlock(&b->mu);
    if (bad) die("cannot read", b->name);
    return (size_t)n;
}
typedef struct { uint8_t *v, *m, *t, *c; int64_t cap; const uint8_t *need; } piece;   /* v [H][W][NL], m [CH][H][W]; need [H][W], if any: an answer is wanted where it is over 1 */
static void piece_room(piece *p, int64_t P)
{
    if (P <= p->cap) return;
    free(p->v), free(p->m), free(p->t), free(p->c), p->c = xm(128 * 128 * 128), p->v = xm((size_t)(P * NL) + 64), p->m = xm((size_t)(P * CH)), p->t = xm(VOLCOMP_ENCODE_BOUND + CH * SQ * SQ), p->cap = P;
}
static void maps_of(bank *b, int64_t i, piece *p)
{
    const int64_t P = b->H * b->W;
    uint8_t q[CH * SQ * SQ];
    piece_room(p, P);
    for (int64_t s = 0; s < b->ns; s++) {
        const int64_t k = i * b->ns + s, y0 = s / (b->W / SQ) * SQ, x0 = s % (b->W / SQ) * SQ;
        const size_t n = take(b, b->fm, b->am[k], b->am[k + 1] - b->am[k], p->t);
        if (ZSTD_decompress(q, sizeof q, p->t, n) != sizeof q) die("a square of maps is broken:", b->name);
        for (int64_t h = 0; h < CH; h++) for (int64_t y = 0; y < SQ; y++) memcpy(p->m + (h * b->H + y0 + y) * b->W + x0, q + (h * SQ + y) * SQ, SQ);
    }
}
static void layers_of(bank *b, int64_t i, piece *p)
{
    piece_room(p, b->H * b->W);
    int64_t have = -1;
    for (int64_t s = 0; s < b->ns; s++) {
        const int64_t k = i * b->ns + s, c = k / 4, y0 = s / (b->W / SQ) * SQ, x0 = s % (b->W / SQ) * SQ;
        if (c != have) {
            const size_t n = take(b, b->fv, b->av[c], b->av[c + 1] - b->av[c], p->t);
            if (volcomp_decode(p->t, n, p->c, 128 * 128 * 128)) die("a chunk is broken:", b->name);
            have = c;
        }
        for (int64_t y = 0; y < SQ; y++) for (int64_t x = 0; x < SQ; x++) memcpy(p->v + ((y0 + y) * b->W + x0 + x) * NL, p->c + (y * 128 + x) * 128 + k % 4 * NL, NL);
    }
}
static double mean3(const uint8_t *m, int64_t P, int64_t i) { return ((double)m[V3 * P + i] + m[V4 * P + i] + m[ST * P + i] - 3) / 762; }
static void banks(const char *list, int scan)
{
    FILE *f = fopen(list, "r");
    if (!f) die("cannot open", list);
    BK = calloc(MAXB, sizeof *BK);
    char role[32];
    piece p = {};
    while (NB < MAXB && fscanf(f, " %511s %31s %lf", BK[NB].name, role, &BK[NB].w) == 3) {
        bank *b = &BK[NB++];
        FILE *x = op(b->name, "idx", "rb");
        int64_t h[6];
        if (fread(h, 8, 6, x) != 6 || h[0] != MAGIC) die("not a bank:", b->name);
        b->val = !strcmp(role, "val"), b->H = h[1], b->W = h[2], b->n = h[3], b->ns = b->H * b->W / (SQ * SQ), b->av = xm(8 * (size_t)(h[4] + 1)), b->am = xm(8 * (size_t)(h[5] + 1));
        if (fread(b->av, 8, (size_t)h[4] + 1, x) != (size_t)h[4] + 1 || fread(b->am, 8, (size_t)h[5] + 1, x) != (size_t)h[5] + 1) die("not whole:", b->name);
        fclose(x), b->fv = op(b->name, "vc", "rb"), b->fm = op(b->name, "mz", "rb"), pthread_mutex_init(&b->mu, nullptr);
        if (!scan) continue;
        b->ink = xm(4 * (size_t)(b->n * b->ns)), b->all = xm(4 * (size_t)(b->n * b->ns));
        int64_t gr = 0, in = 0;
        char kn[600], kt[620];
        int64_t kh[4];
        uint8_t *no = calloc(1, (size_t)b->n);   /* BANK.no (tools/flat/wide.py list): a byte a piece, 1: never taught */
        snprintf(kn, sizeof kn, "%s.no", b->name);
        if ((x = fopen(kn, "rb"))) { if (fread(no, 1, (size_t)b->n, x) != (size_t)b->n) die("not whole:", kn); fclose(x); }
        snprintf(kn, sizeof kn, "%s.sq", b->name), snprintf(kt, sizeof kt, "%s.t", kn);
        FILE *kf = fopen(kn, "rb");
        if (kf) {   /* (counted before) */
            if (fread(kh, 8, 4, kf) != 4 || fread(b->ink, 4, (size_t)kh[2], kf) != (size_t)kh[2] || fread(b->all, 4, (size_t)kh[3], kf) != (size_t)kh[3]) die("not whole:", kn);
            fclose(kf), gr = kh[0], in = kh[1], b->nink = kh[2], b->nall = kh[3];
        } else for (int64_t i = 0; i < b->n; i++) {
            if (no[i]) continue;
            maps_of(b, i, &p);
            for (int64_t s = 0; s < b->ns; s++) {
                const int64_t P = b->H * b->W, y0 = s / (b->W / SQ) * SQ, x0 = s % (b->W / SQ) * SQ;
                int64_t g = 0, k = 0;
                for (int64_t y = y0; y < y0 + SQ; y += 2) for (int64_t x = x0; x < x0 + SQ; x += 2) if (p.m[MASK * P + y * b->W + x]) g++, k += mean3(p.m, P, y * b->W + x) > .5;
                gr += g, in += k;
                if (g >= SQ * SQ / 16) { b->all[b->nall++] = (int32_t)(i * b->ns + s); if (k * 50 >= g) b->ink[b->nink++] = (int32_t)(i * b->ns + s); }
            }
        }
        free(no);
        if (!kf && (kf = fopen(kt, "wb"))) {
            const int64_t w[4] = {gr, in, b->nink, b->nall};
            const int bad = fwrite(w, 8, 4, kf) != 4 || fwrite(b->ink, 4, (size_t)b->nink, kf) != (size_t)b->nink || fwrite(b->all, 4, (size_t)b->nall, kf) != (size_t)b->nall;
            if (fclose(kf) || bad) remove(kt); else rename(kt, kn);
        }
        b->cm2 = (double)gr * 4 * 9.362e-4 * 9.362e-4, b->share = (double)in / (double)(gr + 1);
        printf("flat2d: %s %s weight %g: %lld pieces, %.0f cm2 read, %.2f %% of it over .5, %lld squares, %lld with ink\n", b->name, role, b->w, (long long)b->n, b->cm2, 100 * b->share, (long long)b->nall, (long long)b->nink);
        fflush(stdout);
    }
    fclose(f);
    if (!NB) die("no bank in", list);
}

/* ---- a view of a piece ---- */
static int T = 256, ND = 17;
static int16_t *GR;   /* a million normals, 1024 the spread */
enum { NGR = 1 << 20 };
typedef struct { uint8_t *x; float *y, *w, *st; } slot;   /* x [T][T][ND]; y [heads][T][T]; w [T][T]; st: median, 1 / spread, lowest, highest */
static int HEADS = 1;
static double SHIFT;   /* the surface moved by so many layers (read --shift) */
static float HW = 0;   /* train --hand: the weight of a pixel that a person marked (0, the rule: such marks are not looked at) */
static int STRONG, TLOG;   /* train --strong 1: harder(); --teach 1: the readers' mean is of their logits, not of p */
static float LO[1025], SG[4097];   /* logit of i / 1024 (no nearer to 0 and 1 than the maps' half step); p of (i - 2048) / 256 */
static void tables(void)
{
    for (int i = 0; i <= 1024; i++) { const double p = fmin(fmax(i / 1024., .5 / 254), 1 - .5 / 254); LO[i] = (float)log(p / (1 - p)); }
    for (int i = 0; i <= 4096; i++) SG[i] = (float)(1 / (1 + exp((2048 - i) / 256.)));
}
/* blurs a window along one way (step d in bytes) by 1 2 1, zeros and all */
static void soften(uint8_t *x, uint8_t *t, int64_t n, int64_t d)
{
    memcpy(t, x, (size_t)n);
    int64_t i = d;
    for (; i + 32 <= n - d; i += 32) _mm256_storeu_si256((__m256i *)(x + i), _mm256_avg_epu8(_mm256_avg_epu8(_mm256_loadu_si256((const __m256i *)(t + i - d)), _mm256_loadu_si256((const __m256i *)(t + i + d))), _mm256_loadu_si256((const __m256i *)(t + i))));
    for (; i < n - d; i++) x[i] = (uint8_t)((((t[i - d] + t[i + d] + 1) >> 1) + t[i] + 1) >> 1);
}
/* what a window may meet on other scans and surfaces: layers that are missing or doubled, holes (nothing is taught there), blur, another tone curve, a gain that drifts over the window */
static void harder(rng *r, slot *o)
{
    const int64_t n = (int64_t)T * T * ND, S = (int64_t)T * ND;
    uint8_t *x = o->x;
    if (u01(r) < .35) {
        uint8_t *t = xm((size_t)n);
        for (int k = u01(r) < .4 ? 2 : 1; k > 0; k--) soften(x, t, n, S), soften(x, t, n, ND);
        if (u01(r) < .5) { soften(x, t, n, 1); for (int64_t i = 0; i < n; i += ND) x[i] = t[i], x[i + ND - 1] = t[i + ND - 1]; }
        free(t);
    }
    if (u01(r) < .5) {
        const double g = exp(uab(r, -.4, .4)), a = uab(r, 0, .2);
        uint8_t l[256];
        double k[3][3];
        for (int i = 0; i < 256; i++) l[i] = (uint8_t)(255 * pow(i / 255., g) + .5);
        for (int i = 0; i < 9; i++) k[i / 3][i % 3] = 1 + a * uab(r, -1, 1);
        for (int i = 0; i < T; i++) for (int j = 0; j < T; j++) {
            const double y = 2. * i / T, z = 2. * j / T;
            const int p = (int)y, q = (int)z;
            const double u = y - p, v = z - q;
            const int m = (int)(256 * ((1 - u) * ((1 - v) * k[p][q] + v * k[p][q + 1]) + u * ((1 - v) * k[p + 1][q] + v * k[p + 1][q + 1])) + .5);
            uint8_t *t = x + i * S + j * ND;
            for (int h = 0; h < ND; h++) { const int w = l[t[h]] * m >> 8; t[h] = (uint8_t)(w > 255 ? 255 : w); }
        }
    }
    if (u01(r) < .2) {
        const int k = 1 + (int)(3 * u01(r)), a = (int)((ND - k) * u01(r)), from = u01(r) < .5 ? -1 : a ? a - 1 : a + k;
        for (int64_t i = 0; i < n; i += ND) for (int h = a; h < a + k; h++) x[i + h] = from < 0 ? 0 : x[i + from];
    }
    if (u01(r) < .2) for (int k = 1 + (int)(3 * u01(r)); k > 0; k--) {
        const int h = (int)uab(r, 8, 56), w = (int)uab(r, 8, 56), y = (int)((T - h) * u01(r)), z = (int)((T - w) * u01(r));
        for (int i = y; i < y + h; i++) { memset(x + i * S + z * ND, 0, (size_t)(w * ND)); for (int j = z; j < z + w; j++) o->w[i * T + j] = 0; }
    }
}
void ink_robust_stats(const int64_t *h, int64_t n, float *plo, float *phi, float *pmed, float *pmad);   /* (nwc's: the 9 um readers' own) */
static void stats(const uint8_t *x, float *st)
{
    int64_t h[256] = {};
    float lo, hi, med, mad;
    for (int64_t i = 0; i < (int64_t)T * T * ND; i++) h[x[i]]++;
    ink_robust_stats(h, (int64_t)T * T * ND, &lo, &hi, &med, &mad);
    st[0] = med, st[1] = 1 / fmaxf(1.4826f * mad, 2), st[2] = lo, st[3] = hi;
}
/* (o->x needs 8 bytes more than its window) the window whose middle lies at cy, cx; aug: turned, stretched, mirrored, moved in depth, grained */
static int view(const bank *b, const piece *p, double cy, double cx, rng *r, int aug, slot *o)
{
    const int64_t H = b->H, W = b->W, P = H * W;
    double a = 1, c = 0, e = 0, d = 1, d0 = 0, dy = 0, dx = 0;
    if (aug) {
        const double t = (floor(4 * u01(r)) * 90 + uab(r, -15, 15)) * M_PI / 180, sy = exp(uab(r, -.14, .14)), sx = exp(uab(r, -.14, .14)) * (u01(r) < .5 ? -1 : 1);
        a = cos(t) * sy, c = -sin(t) * sx, e = sin(t) * sy, d = cos(t) * sx;
        const double m = STRONG ? 4 : 2.5, k = STRONG ? 1.6 : 1;
        d0 = fmax(-m, fmin(m, k * gau(r))), dy = .8 * k * gau(r) / T, dx = .8 * k * gau(r) / T;
    }
    const __m256i g = _mm256_set1_epi16((short)(aug && u01(r) < .5 ? uab(r, 1, 6) * 4096 : 0)), half = _mm256_set1_epi16(64), nil = _mm256_setzero_si256();
    const double z0 = NL / 2 - ND / 2;   /* (the window's middle layer on the face) */
    int64_t nw = 0;
    const int off = aug ? (int)(u01(r) * (NGR - 1)) : 0;
    for (int i = 0; i < T; i++) for (int j = 0; j < T; j++) {
        const double u = i - T / 2 + .5, v = j - T / 2 + .5, y = cy + a * u + c * v, x = cx + e * u + d * v;
        const int64_t iy = (int64_t)floor(y), ix = (int64_t)floor(x), q = (int64_t)i * T + j;
        uint8_t *t = o->x + q * ND;
        o->w[q] = 0;
        for (int h = 0; h < HEADS; h++) o->y[(int64_t)h * T * T + q] = 0;
        if (iy < 0 || ix < 0 || iy + 1 >= H || ix + 1 >= W) { memset(t, 0, (size_t)ND); continue; }
        const float fy = (float)(y - (double)iy), fx = (float)(x - (double)ix), w00 = (1 - fy) * (1 - fx), w01 = (1 - fy) * fx, w10 = fy * (1 - fx), w11 = fy * fx;
        double z = z0 + SHIFT + d0 + dy * u + dx * v;
        z = z < 0 ? 0 : z > NL - ND - 1.001 ? NL - ND - 1.001 : z;
        const int iz = (int)z;
        const float fz = (float)(z - iz), wz[2] = {32767 * (1 - fz), 32767 * fz}, wa[4] = {w00, w01, w10, w11};
        const uint8_t *p0 = p->v + (iy * W + ix) * NL + iz, *pa[4] = {p0, p0 + NL, p0 + W * NL, p0 + W * NL + NL};
        __m256i s0 = nil, s1 = nil;   /* 128 times the value: layers 0 .. 15, then 16 .. 23 */
        for (int c4 = 0; c4 < 4; c4++) for (int zz = 0; zz < 2; zz++) {
            const __m256i wt = _mm256_set1_epi16((short)(wa[c4] * wz[zz] + .5f));
            s0 = _mm256_add_epi16(s0, _mm256_mulhrs_epi16(_mm256_slli_epi16(_mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(pa[c4] + zz))), 7), wt));
            s1 = _mm256_add_epi16(s1, _mm256_mulhrs_epi16(_mm256_slli_epi16(_mm256_cvtepu8_epi16(_mm_loadl_epi64((const __m128i *)(pa[c4] + zz + 16))), 7), wt));
        }
        if (aug) {   /* (grain, where the scan holds anything) */
            const int16_t *n = GR + ((off + q * 31) & (NGR - 1 - 63));
            s0 = _mm256_adds_epi16(s0, _mm256_and_si256(_mm256_cmpgt_epi16(s0, half), _mm256_mulhrs_epi16(_mm256_loadu_si256((const __m256i *)n), g)));
            s1 = _mm256_adds_epi16(s1, _mm256_and_si256(_mm256_cmpgt_epi16(s1, half), _mm256_mulhrs_epi16(_mm256_loadu_si256((const __m256i *)(n + 16)), g)));
        }
        s0 = _mm256_srai_epi16(_mm256_adds_epi16(s0, half), 7), s1 = _mm256_srai_epi16(_mm256_adds_epi16(s1, half), 7);
        _mm_storeu_si128((__m128i *)t, _mm_packus_epi16(_mm256_castsi256_si128(s0), _mm256_extracti128_si256(s0, 1)));
        _mm_storel_epi64((__m128i *)(t + 16), _mm_packus_epi16(_mm256_castsi256_si128(s1), _mm256_castsi256_si128(s1)));   /* (runs into the next pixel, which is written after it) */
        const uint8_t *mk = p->m + MASK * P + iy * W + ix, hd = HW > 0 ? p->m[HAND * P + (y - (double)iy < .5 ? iy : iy + 1) * W + (x - (double)ix < .5 ? ix : ix + 1)] : 0;
        if (hd) {   /* (the hand's word stands before the readers': ink .95, none .05; not sure: nothing) */
            for (int h = 0; h < HEADS; h++) o->y[(int64_t)h * T * T + q] = hd == 2 ? .95f : .05f;
            o->w[q] = hd > 2 ? 0 : HW, nw += hd < 3;
            continue;
        }
        if (!mk[0] || !mk[1] || !mk[W] || !mk[W + 1]) continue;
        float s = 0;
        for (int h = 0; h < 3; h++) {
            const uint8_t *m = p->m + h * P + iy * W + ix;
            const float f = (w00 * m[0] + w01 * m[1] + w10 * m[W] + w11 * m[W + 1] - 1) / 254;
            s += TLOG ? LO[(int)(fmaxf(f, 0) * 1024 + .5f)] : f;
            if (HEADS == 3) o->y[(int64_t)h * T * T + q] = f;
        }
        if (HEADS == 1) o->y[q] = TLOG ? SG[(int)(s / 3 * 256 + 2048.5f)] : s / 3;
        o->w[q] = mk[0] > 1 ? 1 : .5f, nw++;
    }
    if (aug && STRONG) harder(r, o);
    stats(o->x, o->st);
    return nw >= (int64_t)T * T / 8;
}

/* ---- the net: a mixing stem over the layers, then a flat U-Net of residual blocks (the shape of nwc's lib/ink_ink9um.c, Reader V3's; widths and blocks our own) ---- */
static struct { nt *p; int n, k, cap; uint64_t seed; const char *name; } PR = {.name = "flat"};
static struct { int stem, half, ns, f[MAXS], b[MAXS]; } N;
static nt par(int rank, const int64_t *sh, double he)
{
    if (PR.k < PR.n) return PR.p[PR.k++];
    char name[32];
    snprintf(name, sizeof name, "%s.%d", PR.name, PR.n);
    nt p = nt_param(name, rank, sh);
    if (he > 0) nt_init_he(p, (int64_t)he, ++PR.seed);
    else if (he < 0) nt_init_uniform(p, 1, 1, 0);
    if (PR.n == PR.cap) PR.p = realloc(PR.p, (size_t)(PR.cap = PR.cap ? 2 * PR.cap : 256) * sizeof *PR.p);
    PR.p[PR.n++] = p, PR.k++;
    return p;
}
static nt lrelu(nt x) { return nt_max(x, nt_muls(x, .01)); }
static int READS;   /* 1: the net only reads */
/* InstanceNorm. Reading, both sums are taken in one pass over the map (nt_group_norm's second waits for the first's mean), and the mean and deviation are made for every pixel where the map is read: a handful of operations more in place of two launches a norm.
   The mean of x^2 less the mean's square cancels where |mean| >> deviation: a conv's answers have means of their deviations' size or less */
static nt inorm(nt x)
{
    const int64_t c = nt_dim(x, 1);
    nt g = par(1, &c, -1), b = par(1, &c, 0);
    if (!READS) return nt_group_norm(x, (int)c, g, b, 1e-5);
    const int r = nt_rank(x);
    const int64_t B = nt_dim(x, 0), n = nt_numel(x) / (B * c);
    int64_t s[5], o[5], e[5];
    for (int i = 0; i < r; i++) s[i] = nt_dim(x, i), o[i] = i == 1 ? c : 1, e[i] = i < 2 ? s[i] : 1;
    nt v = nt_reshape(x, 3, (int64_t[]){B, c, n}), m = nt_expand(nt_reshape(nt_sum(v, 4, 1), r, e), r, s), q = nt_expand(nt_reshape(nt_sum(nt_square(v), 4, 1), r, e), r, s);
    m = nt_muls(m, 1. / (double)n), q = nt_muls(q, 1. / (double)n);
    nt y = nt_mul(nt_sub(x, m), nt_rsqrt(nt_adds(nt_max(nt_sub(q, nt_square(m)), nt_const(0)), 1e-5)));
    return nt_add(nt_mul(y, nt_reshape(g, r, o)), nt_reshape(b, r, o));
}
static nt conv3(nt x, int64_t co) { const int64_t ci = nt_dim(x, 1); return nt_conv(x, par(5, (int64_t[]){co, ci, 3, 3, 3}, (double)(ci * 27)), nullptr, (int[]){1, 1, 1}, nullptr, 1); }
static nt conv2(nt x, int64_t co, int k, int s)
{
    const int64_t ci = nt_dim(x, 1);
    return nt_conv(x, par(4, (int64_t[]){co, ci, k, k}, (double)(ci * k * k)), (int[]){s, s}, (int[]){k / 2, k / 2}, nullptr, 1);
}
static nt block(nt x, int64_t co, int s)
{
    nt o = inorm(conv2(lrelu(inorm(conv2(x, co, 3, s))), co, 3, 1)), r = x;
    if (s > 1) r = nt_avg_pool(r, (int[]){s, s}, (int[]){s, s}, nullptr);
    if (nt_dim(x, 1) != co) r = inorm(conv2(r, co, 1, 1));
    return lrelu(nt_add(o, r));
}
static nt net(nt x)   /* [B][1][ND][T][T], normalised -> logits [B][HEADS][T][T] */
{
    PR.k = 0;
    const int64_t B = nt_dim(x, 0), h = HEADS;
    if (N.half) x = nt_reshape(nt_permute(nt_reshape(x, 6, (int64_t[]){B, ND, T / 2, 2, T / 2, 2}), (int[]){0, 3, 5, 1, 2, 4}), 5, (int64_t[]){B, 4, ND, T / 2, T / 2});
    nt f = lrelu(inorm(conv3(x, N.stem)));
    f = lrelu(inorm(conv3(f, N.stem)));
    const int64_t one = 1;
    nt a = nt_softmax(nt_add(nt_conv(f, par(5, (int64_t[]){1, N.stem, 1, 1, 1}, N.stem), nullptr, nullptr, nullptr, 1), nt_reshape(par(1, &one, 0), 5, (int64_t[]){1, 1, 1, 1, 1})), 2);
    nt y = nt_concat(2, (nt[]){nt_sum(nt_mul(f, a), 1u << 2, 0), nt_amax(f, 1u << 2, 0)}, 1), sk[MAXS];
    y = lrelu(inorm(conv2(y, N.f[0], 3, 1)));
    for (int s = 0; s < N.ns; s++) { for (int i = 0; i < N.b[s]; i++) y = block(y, N.f[s], s && !i ? 2 : 1); sk[s] = y; }
    for (int s = N.ns - 2; s >= 0; s--) {
        nt u = nt_pixel_shuffle(conv2(y, 4 * N.f[s], 1, 1), (int[]){2, 2});
        y = lrelu(inorm(conv2(nt_concat(2, (nt[]){u, sk[s]}, 1), N.f[s], 3, 1)));
    }
    y = conv2(y, HEADS * (N.half ? 4 : 1), 1, 1);
    if (N.half) y = nt_pixel_shuffle(y, (int[]){2, 2});
    return nt_add(y, nt_reshape(par(1, &h, 0), 4, (int64_t[]){1, h, 1, 1}));
}
static nt feed_in(const uint8_t *x, const float *st, int B)   /* u8 [B][T][T][ND] and four numbers a window -> what the net reads */
{
    nt u = nt_cast(nt_input_ref(NT_U8, 4, (int64_t[]){B, T, T, ND}, x), NT_F32), s = nt_input_ref(NT_F32, 5, (int64_t[]){4, B, 1, 1, 1}, st), q[4];
    for (int i = 0; i < 4; i++) q[i] = nt_reshape(nt_slice(s, (int64_t[]){i, 0, 0, 0, 0}, (int64_t[]){i + 1, B, 1, 1, 1}), 4, (int64_t[]){B, 1, 1, 1});
    u = nt_mul(nt_sub(nt_min(nt_max(u, q[2]), q[3]), q[0]), q[1]);
    return nt_reshape(nt_permute(u, (int[]){0, 3, 1, 2}), 5, (int64_t[]){B, 1, ND, T, T});
}
static void net_of(const char *s)
{
    char *e;
    N.stem = (int)strtol(s, &e, 10);
    if (*e == 'h') N.half = 1, e++;
    if (*e++ != '/') die("--net STEM/F0,F1,../B0,B1,..", s);
    for (; N.ns < MAXS; e++) { N.f[N.ns++] = (int)strtol(e, &e, 10); if (*e != ',') break; }
    if (*e++ != '/') die("--net STEM/F0,F1,../B0,B1,..", s);
    for (int i = 0; i < N.ns; i++, e++) N.b[i] = (int)strtol(e, &e, 10);
}

/* ---- batches made ahead: a thread takes a piece, cuts K windows out of it and puts them into K batches that follow one another ---- */
enum { SLOTS = 16, K = 8 };
static struct { pthread_mutex_t mu; pthread_cond_t cv; int B, stop; uint64_t seed; int64_t next, taken; int left[SLOTS]; slot s[SLOTS]; double cpu; int64_t made; } FD;
static const bank *pick(rng *r)
{
    double t = 0, u;
    for (int i = 0; i < NB; i++) t += BK[i].val ? 0 : BK[i].w;
    if (t <= 0) die("no bank to train on", nullptr);
    u = u01(r) * t;
    for (int i = 0; i < NB; i++) if (!BK[i].val && (u -= BK[i].w) < 0) return &BK[i];
    return pick(r);
}
static slot at(const slot *s, int64_t j) { const int64_t t = (int64_t)T * T; return (slot){s->x + j * t * ND, s->y + j * t * HEADS, s->w + j * t, s->st + 4 * j}; }
/* job n makes the window n % B of K batches that follow one another, so that a batch holds windows of B different pieces */
static void *feeder(void *v)
{
    (void)v;
    piece p = {};
    const int64_t t = (int64_t)T * T;
    slot l = {xm((size_t)(t * ND) + 8), xm(4 * (size_t)(t * HEADS)), xm(4 * (size_t)t), xm(16)};
    for (;;) {
        pthread_mutex_lock(&FD.mu);
        while (!FD.stop && FD.next / FD.B * K + K > FD.taken + SLOTS) pthread_cond_wait(&FD.cv, &FD.mu);
        if (FD.stop) { pthread_mutex_unlock(&FD.mu); return nullptr; }
        const int64_t n = FD.next++;
        pthread_mutex_unlock(&FD.mu);
        const double a = now();
        rng r = {mix(FD.seed * 0x100000001b3u + (uint64_t)n)};
        const bank *b = pick(&r);
        const int ink = u01(&r) < .6 && b->nink;
        const int32_t *L = ink ? b->ink : b->all;
        const int64_t nL = ink ? b->nink : b->nall, i0 = (int64_t)(u01(&r) * (double)nL), i = L[i0] / b->ns;
        maps_of((bank *)b, i, &p), layers_of((bank *)b, i, &p);
        int64_t lo = i0, hi = i0;   /* (this piece's squares in the list: neighbours in it) */
        while (lo > 0 && L[lo - 1] / b->ns == i) lo--;
        while (hi + 1 < nL && L[hi + 1] / b->ns == i) hi++;
        for (int k = 0; k < K; k++) {
            for (int tries = 0; tries < 24; tries++) {   /* (a piece with a scrap of ground may give no window that is an eighth full: then the last one drawn) */
                const int64_t s = L[lo + (int64_t)(u01(&r) * (double)(hi - lo + 1))] % b->ns;
                const double m = T * .3, cy = (double)(s / (b->W / SQ) * SQ) + SQ * u01(&r), cx = (double)(s % (b->W / SQ) * SQ) + SQ * u01(&r);
                if (view(b, &p, fmin(fmax(cy, m), (double)b->H - m), fmin(fmax(cx, m), (double)b->W - m), &r, 1, &l)) break;
            }
            const int64_t q = n / FD.B * K + k;
            slot o = at(&FD.s[q % SLOTS], n % FD.B);
            memcpy(o.x, l.x, (size_t)(t * ND)), memcpy(o.y, l.y, 4 * (size_t)(t * HEADS)), memcpy(o.w, l.w, 4 * (size_t)t);
            for (int j = 0; j < 4; j++) FD.s[q % SLOTS].st[j * FD.B + n % FD.B] = l.st[j];
            pthread_mutex_lock(&FD.mu);
            if (!--FD.left[q % SLOTS]) pthread_cond_broadcast(&FD.cv);
            pthread_mutex_unlock(&FD.mu);
        }
        pthread_mutex_lock(&FD.mu), FD.cpu += now() - a, FD.made += K, pthread_mutex_unlock(&FD.mu);
    }
}
static double auc(const double *p, const double *q)
{
    double a = 0, n = 0, m = 0;
    for (int i = 0; i < 256; i++) a += p[i] * (n + q[i] / 2), n += q[i], m += p[i];
    return a / fmax(n * m, 1);
}
static int OVER = 2;           /* windows begin T / OVER apart */
static int LOGIT, VIEWS = 1, NSH = 1;   /* read: sums of logits, not of p; the views and the surface's shifts read (4 views: turned and mirrored without exchanging rows and columns; 8: all) */
static double SH[16];
static int RIMS;              /* read --rims 1: how far a window's answers are from the blend, by the distance from its rim */
static double RM[3][8];
static const float *ONE;       /* one scaling for all windows (read --scale sheet), or each its own */
/* windows of a piece, half over one another, blended by a Hann window; o [HEADS][H][W] */
/* fn(a, i) for every i < n, on JOBS threads */
typedef struct { void (*fn)(void *, int64_t); void *a; int64_t n, next; pthread_mutex_t mu; } crew;
static void *crew_run(void *v)
{
    crew *c = v;
    for (;;) {
        pthread_mutex_lock(&c->mu);
        const int64_t i = c->next++;
        pthread_mutex_unlock(&c->mu);
        if (i >= c->n) return nullptr;
        c->fn(c->a, i);
    }
}
static void crewed(void (*fn)(void *, int64_t), void *a, int64_t n)
{
    crew c = {.fn = fn, .a = a, .n = n};
    pthread_t th[64];
    const int k = (int)(n < JOBS ? n : JOBS);
    pthread_mutex_init(&c.mu, nullptr);
    for (int i = 1; i < k; i++) if (pthread_create(&th[i], nullptr, crew_run, &c)) die("no thread", nullptr);
    crew_run(&c);
    for (int i = 1; i < k; i++) pthread_join(th[i], nullptr);
    pthread_mutex_destroy(&c.mu);
}
enum { BAND = 256 };   /* rows a thread takes at a time */
typedef struct { const bank *b; const piece *p; const double *ya, *xa; int n; const uint8_t *vw; slot s; float *z, *o, *den; const float *hn; } reading;
static void window_in(void *v, int64_t j)   /* window j as the net wants it, with its four numbers */
{
    const reading *a = v;
    const int64_t H = a->b->H, W = a->b->W;
    const int vw = a->vw[j];
    slot q = at(&a->s, j);
    if (SHIFT == floor(SHIFT) && NL / 2 - ND / 2 + SHIFT >= 0 && NL / 2 + ND / 2 + SHIFT < NL) {   /* on the grid: copied, not sampled */
        const int64_t y0 = (int64_t)a->ya[j], x0 = (int64_t)a->xa[j], l = NL / 2 - ND / 2 + (int64_t)SHIFT;
        for (int64_t u = 0; u < T; u++) for (int64_t e = 0; e < T; e++) {
            int64_t c = vw & 4 ? e : u, d = vw & 4 ? u : e;
            if (vw & 1) c = T - 1 - c;
            if (vw & 2) d = T - 1 - d;
            c += y0, d += x0;
            uint8_t *x = q.x + (u * T + e) * ND;
            if (c < 0 || d < 0 || c >= H || d >= W) memset(x, 0, (size_t)ND); else memcpy(x, a->p->v + (c * W + d) * NL + l, (size_t)ND);
        }
        stats(q.x, q.st);
        return;
    }
    if (vw) die("views need whole shifts", nullptr);
    rng r = {1};
    uint8_t *x = xm((size_t)((int64_t)T * T * ND) + 8), *to = q.x;   /* (view writes past its window's end) */
    q.x = x, view(a->b, a->p, a->ya[j] + T / 2 - .5, a->xa[j] + T / 2 - .5, &r, 0, &q);
    memcpy(to, x, (size_t)((int64_t)T * T * ND)), free(x);
}
static void windows_out(void *v, int64_t g)   /* the windows' answers added up under their hats, on the rows of band g */
{
    const reading *a = v;
    const int64_t H = a->b->H, W = a->b->W, t = (int64_t)T * T, r0 = g * BAND, r1 = r0 + BAND < H ? r0 + BAND : H;
    for (int j = 0; j < a->n; j++) {
        const int64_t y0 = (int64_t)a->ya[j], x0 = (int64_t)a->xa[j];
        const int vw = a->vw[j];
        for (int64_t c = y0 < r0 ? r0 - y0 : 0; c < T && y0 + c < r1; c++) for (int64_t d = x0 < 0 ? -x0 : 0; d < T && x0 + d < W; d++) {
            const int64_t e = vw & 1 ? T - 1 - c : c, f = vw & 2 ? T - 1 - d : d, u = vw & 4 ? f : e, x = vw & 4 ? e : f, k = (y0 + c) * W + x0 + d;
            const float w = a->hn[u] * a->hn[x] + 1e-3f;
            a->den[k] += w;
            for (int h = 0; h < HEADS; h++) { const float z = a->z[(j * HEADS + h) * t + u * T + x]; a->o[h * H * W + k] += w * (LOGIT ? z : 1 / (1 + expf(-z))); }
        }
    }
}
enum { SUMS = 64 };
typedef struct { float *o, *den, *q, *sd; int64_t A; float n; } sums;   /* long rows of numbers, SUMS parts of them side by side */
static void sums_zero(void *v, int64_t g) { const sums *a = v; const int64_t i = a->A * g / SUMS, e = a->A * (g + 1) / SUMS; memset(a->den + i, 0, 4 * (size_t)(e - i)); for (int h = 0; h < HEADS; h++) memset(a->o + h * a->A + i, 0, 4 * (size_t)(e - i)); }
static void sums_part(void *v, int64_t g) { const sums *a = v; for (int h = 0; h < HEADS; h++) for (int64_t i = a->A * g / SUMS; i < a->A * (g + 1) / SUMS; i++) if (a->den[i] > 0) a->o[h * a->A + i] /= a->den[i]; else if (LOGIT) a->o[h * a->A + i] = -20; }
static void sums_add(void *v, int64_t g) { const sums *a = v; for (int64_t i = a->A * g / SUMS; i < a->A * (g + 1) / SUMS; i++) { a->o[i] += a->q[i]; if (a->sd) a->sd[i] += a->q[i] * a->q[i]; } }
static void sums_mean(void *v, int64_t g) { const sums *a = v; for (int64_t i = a->A * g / SUMS; i < a->A * (g + 1) / SUMS; i++) { a->o[i] /= a->n; if (a->sd) a->sd[i] = sqrtf(fmaxf(a->sd[i] / a->n - a->o[i] * a->o[i], 0)); if (LOGIT) a->o[i] = 1 / (1 + expf(-a->o[i])); } }
static int HOP = 0;   /* reading: windows so many pixels apart; 0: T / OVER. Over T / 2 each view's grid stands half a hop beside the others' and all views are summed under one hat, so that every pixel lies well inside a window of some view */
static void *group_in(void *v) { reading *a = v; crewed(window_in, a, a->n); return nullptr; }
static void *group_out(void *v) { reading *a = v; crewed(windows_out, a, (a->b->H + BAND - 1) / BAND); return nullptr; }
static void read_once(const bank *b, const piece *p, int B, float *o, int v0, int v1)   /* the views v0 .. v1 - 1 under one sum; a view: 1 upside down, 2 mirrored, 4 rows for columns */
{
    const int64_t H = b->H, W = b->W, t = (int64_t)T * T, hop = HOP ? HOP : T / OVER;
    enum { GO = 8 };   /* batches whose windows are made at once */
    static slot ss[2];   /* a group is made while the card reads the one before and the answers of the one before that are added up */
    static float *zz[2], *den;
    static int64_t cap;
    if (B > 64) die("--batch up to 64 when reading", nullptr);
    if (!ss[0].x) for (int i = 0; i < 2; i++) ss[i] = (slot){xm((size_t)(GO * B * t * ND) + 8), nullptr, nullptr, xm(16 * (size_t)(GO * B))}, zz[i] = xm(4 * (size_t)(GO * B * t * HEADS));
    if (H * W > cap) free(den), den = xm(4 * (size_t)(cap = H * W));
    crewed(sums_zero, &(sums){.o = o, .den = den, .A = H * W}, SUMS);
    double *ya = nullptr, *xa = nullptr;
    uint8_t *va = nullptr;
    int n = 0, room = 0;
    float hn[1024];
    for (int i = 0; i < T; i++) hn[i] = (float)(.5 - .5 * cos(2 * M_PI * (i + .5) / T));
    for (int vw = v0; vw < v1; vw++) {
        const int64_t oy = 2 * hop > T && (vw == 1 || vw == 2) ? hop / 2 : 0, ox = 2 * hop > T && (vw == 1 || vw == 3) ? hop / 2 : 0;
        for (int64_t y = H > T ? -oy : (H - T) / 2;; y += hop) {
            const int64_t y1 = H > T && y > H - T ? H - T : y;
            for (int64_t x = W > T ? -ox : (W - T) / 2;; x += hop) {
                const int64_t x1 = W > T && x > W - T ? W - T : x;
                int any = 0;
                for (int64_t u = y1 < 0 ? 0 : y1; u < y1 + T && u < H && !any; u += 8) for (int64_t v = x1 < 0 ? 0 : x1; v < x1 + T && v < W && !any; v += 8) any = p->need ? p->need[u * W + v] > 1 : p->v[(u * W + v) * NL + NL / 2];
                if (any) { if (n == room) room = room ? 2 * room : 256, ya = realloc(ya, 8 * (size_t)room), xa = realloc(xa, 8 * (size_t)room), va = realloc(va, (size_t)room); va[n] = (uint8_t)vw, ya[n] = (double)y1, xa[n++] = (double)x1; }
                if (x1 + T >= W) break;
            }
            if (y1 + T >= H) break;
        }
    }
    float *keep = RIMS ? xm(4 * (size_t)(n * t)) : nullptr;
    reading a[3];   /* before, now, next */
    pthread_t to, ti;
    const int G = GO * B;
    for (int i0 = -G; i0 < n + G; i0 += G) {   /* i0: the group that the card reads in this round */
        const int out = i0 >= G, in = i0 + G < n;
        if (in) a[2] = (reading){b, p, ya + i0 + G, xa + i0 + G, n - i0 - G < G ? n - i0 - G : G, va + i0 + G, ss[(i0 / G + 1) & 1], zz[(i0 / G + 1) & 1], o, den, hn};
        if (in && pthread_create(&ti, nullptr, group_in, &a[2])) die("no thread", nullptr);
        if (out && pthread_create(&to, nullptr, group_out, &a[0])) die("no thread", nullptr);
        if (i0 >= 0 && i0 < n) {
            reading *q = &a[1];
            for (int j = q->n; j % B; j++) memcpy(q->s.x + j * t * ND, q->s.x + (q->n - 1) * t * ND, (size_t)(t * ND)), memcpy(q->s.st + 4 * j, q->s.st + 4 * (q->n - 1), 16);
            static float sts[GO][4 * 64];
            for (int g = 0; g < q->n; g += B) {   /* (a batch is launched while the card still works on the one before) */
                float *st = sts[g / B];
                for (int j = 0; j < B; j++) for (int k = 0; k < 4; k++) st[k * B + j] = ONE ? ONE[k] : q->s.st[4 * (g + j) + k];
                nt_step_begin(), nt_out(net(feed_in(q->s.x + g * t * ND, st, B)), q->z + g * t * HEADS), nt_step_end_async();
            }
            nt_sync();
            if (keep) for (int j = 0; j < q->n; j++) for (int64_t k = 0; k < t; k++) { const float e = q->z[j * HEADS * t + k]; keep[(i0 + j) * t + k] = LOGIT ? e : 1 / (1 + expf(-e)); }
        }
        if (in) pthread_join(ti, nullptr);
        if (out) pthread_join(to, nullptr);
        a[0] = a[1], a[1] = a[2];
    }
    crewed(sums_part, &(sums){.o = o, .den = den, .A = H * W}, SUMS);
    if (keep) {   /* a window's answers against the blend of all, by the distance from its rim: 8 rings */
        double e[8] = {}, m[8] = {}, c[8] = {};
        for (int i = 0; i < n; i++) for (int64_t u = 0; u < T; u++) for (int64_t v = 0; v < T; v++) {
            const int64_t y = (int64_t)ya[i] + u, x = (int64_t)xa[i] + v, a = u < T - 1 - u ? u : T - 1 - u, b_ = v < T - 1 - v ? v : T - 1 - v;
            if (y < T / 2 || x < T / 2 || y >= H - T / 2 || x >= W - T / 2 || !p->v[(y * W + x) * NL + NL / 2]) continue;
            const double d = keep[i * t + u * T + v] - o[y * W + x];
            const int g = (int)((a < b_ ? a : b_) * 16 / T);
            e[g] += d * d, m[g] += d, c[g]++;
        }
        for (int g = 0; g < 8; g++) RM[0][g] += e[g], RM[1][g] += m[g], RM[2][g] += c[g];
        free(keep);
    }
    free(ya), free(xa), free(va);
}
/* every view and every shift of the surface, their mean (of logits, --logit 1) as p in o; sd: how far they lie apart, in logits */
static void read_piece(const bank *b, const piece *p, int B, float *o, float *sd)
{
    if (VIEWS == 1 && NSH == 1 && !SH[0] && !LOGIT) { read_once(b, p, B, o, 0, 1); return; }
    const int64_t A = b->H * b->W * HEADS;
    if (2 * HOP > T) {   /* (one sum over all views) */
        if (sd || NSH != 1 || !LOGIT) die("--hop over half a window goes with --logit 1 and without shifts", nullptr);
        read_once(b, p, B, o, 0, VIEWS);
        crewed(sums_mean, &(sums){.o = o, .A = A, .n = 1}, SUMS);
        return;
    }
    float *q = xm(4 * (size_t)A);
    memset(o, 0, 4 * (size_t)A);
    if (sd) memset(sd, 0, 4 * (size_t)A);
    for (int k = 0; k < NSH; k++) for (int w = 0; w < VIEWS; w++) {
        SHIFT = SH[k], read_once(b, p, B, q, w, w + 1);
        crewed(sums_add, &(sums){.o = o, .q = q, .sd = sd, .A = A}, SUMS);
    }
    SHIFT = 0;
    const float n = (float)(NSH * VIEWS);
    crewed(sums_mean, &(sums){.o = o, .sd = sd, .A = A, .n = n}, SUMS);
    free(q);
}
/* a bank of single windows (the bench's slabs), all views and shifts apart, the middle half of each: u8 [shifts][views][pieces][T / 2][T / 2], 1 + 254 p */
static void read_slabs(bank *b, int B, FILE *f)
{
    const int64_t n = b->n, t = (int64_t)T * T, m = T / 2, V = VIEWS;
    piece p = {};
    uint8_t *v = xm((size_t)(n * t * NL)), *x = xm((size_t)(B * t * ND)), *u = xm((size_t)(n * m * m));
    float *st = xm(16 * (size_t)B), *z = xm(4 * (size_t)(B * t)), q[4];
    for (int64_t i = 0; i < n; i++) layers_of(b, i, &p), memcpy(v + i * t * NL, p.v, (size_t)(t * NL));
    for (int k = 0; k < NSH; k++) for (int w = 0; w < V; w++) {
        for (int64_t i0 = 0; i0 < n; i0 += B) {
            for (int j = 0; j < B; j++) {
                const uint8_t *a = v + (i0 + j < n ? i0 + j : n - 1) * t * NL + NL / 2 - ND / 2 + (int)SH[k];
                uint8_t *o = x + j * t * ND;
                for (int64_t y = 0; y < T; y++) for (int64_t e = 0; e < T; e++) { int64_t c = w & 4 ? e : y, d = w & 4 ? y : e; if (w & 1) c = T - 1 - c; if (w & 2) d = T - 1 - d; memcpy(o + (y * T + e) * ND, a + (c * T + d) * NL, (size_t)ND); }
                stats(o, q);
                for (int h = 0; h < 4; h++) st[h * B + j] = q[h];
            }
            nt_step_begin(), nt_out(net(feed_in(x, st, B)), z), nt_step_end();
            for (int j = 0; j < B && i0 + j < n; j++) for (int64_t y = 0; y < T; y++) for (int64_t e = 0; e < T; e++) {
                int64_t c = w & 4 ? e : y, d = w & 4 ? y : e;
                if (w & 1) c = T - 1 - c;
                if (w & 2) d = T - 1 - d;
                if (c >= m / 2 && c < m / 2 + m && d >= m / 2 && d < m / 2 + m) u[((i0 + j) * m + c - m / 2) * m + d - m / 2] = (uint8_t)(1.5f + 254 / (1 + expf(-z[j * t + y * T + e])));
            }
        }
        if (fwrite(u, 1, (size_t)(n * m * m), f) != (size_t)(n * m * m)) die("cannot write the slabs of", b->name);
    }
    free(v), free(x), free(u), free(st), free(z), free(p.v), free(p.m), free(p.t), free(p.c);
}
/* ---- whole sheets: a bank's pieces that lie beside one another on the strip (BANK.tsv: top, left) put together, each pixel from the piece whose rim is farthest, read as one sheet, and every piece's part given back ---- */
enum { JOINT = 24 };   /* a scan whose voxels are not 9.362 um: its pieces lie a joint apart (PHerc0841 1 pixel, PHerc1667 16) */
static int up_of(int *a, int i) { while (a[i] != i) i = a[i] = a[a[i]]; return i; }
typedef struct { bank *b; int64_t i, top, left; } lies;
/* JOBS pieces at a time: each unpacked by a thread, then laid down band by band of BAND rows, always in their order */
typedef struct { const lies *L; int64_t n, y0, x0, H, W; piece *p, *w; int16_t *far; } laying;
static void lay_unpack(void *v, int64_t i) { const laying *q = v; layers_of(q->L[i].b, q->L[i].i, &q->p[i]); }
static void lay_blank(void *v, int64_t r)
{
    const laying *q = v;
    const int64_t a = r * BAND * q->W, e = (r + 1) * BAND < q->H ? BAND : q->H - r * BAND;
    memset(q->w->v + a * NL, 0, (size_t)(e * q->W * NL)), memset(q->far + a, 0, (size_t)(e * q->W) * 2);
}
static void lay_band(void *v, int64_t r)
{
    const laying *q = v;
    const int64_t W = q->W, r0 = r * BAND, r1 = r0 + BAND < q->H ? r0 + BAND : q->H;
    int16_t *far = q->far;
    for (int64_t i = 0; i < q->n; i++) {
        const piece *p = &q->p[i];
        const int64_t P = q->L[i].b->H, a = q->L[i].top - q->y0, b = q->L[i].left - q->x0;
        for (int64_t y = a < r0 ? r0 - a : 0; y < P && a + y < r1; y++) for (int64_t x = b < 0 ? -b : 0; x < P && b + x < W; x++) {
            const int64_t e = y < P - 1 - y ? y : P - 1 - y, g = x < P - 1 - x ? x : P - 1 - x, k = (a + y) * W + b + x;
            const int d = (int)(e < g ? e : g) + 1;
            if (!far[k]) far[k] = -1;
            if (d > far[k] && p->v[(y * P + x) * NL + NL / 2]) far[k] = (int16_t)d, memcpy(q->w->v + k * NL, p->v + (y * P + x) * NL, NL);
        }
    }
}
/* m pieces laid on H x W pixels from (y0, x0) on, into w (its layers only): each pixel from the piece whose rim is farthest; how far that is (0 no piece, -1 a piece without ground here, or a joint). p: JOBS pieces' room */
static int16_t *lay(const lies *L, int64_t m, int64_t y0, int64_t x0, int64_t H, int64_t W, piece *p, piece *w)
{
    const int64_t A = H * W, R = (H + BAND - 1) / BAND;
    if (A > w->cap) free(w->v), w->v = xm((size_t)(A * NL) + 64), w->cap = A;
    int16_t *far = xm((size_t)A * 2);
    laying q = {.y0 = y0, .x0 = x0, .H = H, .W = W, .p = p, .w = w, .far = far};
    crewed(lay_blank, &q, R);
    for (int64_t i = 0; i < m; i += JOBS) q.L = L + i, q.n = m - i < JOBS ? m - i : JOBS, crewed(lay_unpack, &q, q.n), crewed(lay_band, &q, R);
    for (int g = 0; g < 2; g++) {   /* a joint takes the layers of the piece beside it, each half its own side's: along the rows, then down the columns */
        const int64_t n0 = g ? W : H, n1 = g ? H : W, q = g ? W : 1, o = g ? 1 : W;
        for (int64_t i = 0; i < n0; i++) for (int64_t x = 1; x < n1; x++) {
            if (far[i * o + x * q] || !far[i * o + (x - 1) * q]) continue;
            int64_t e = x;
            while (e < n1 && !far[i * o + e * q]) e++;
            if (e < n1 && e - x <= JOINT) for (int64_t j = x; j < e; j++) memcpy(w->v + (i * o + j * q) * NL, w->v + (i * o + (j - x < e - j ? x - 1 : e) * q) * NL, NL), far[i * o + j * q] = -1;
            x = e;
        }
    }
    return far;
}
static void places_of(bank *b, lies *L)
{
    char l[4096];
    FILE *f = op(b->name, "tsv", "r");
    if (b->W != b->H || !fgets(l, sizeof l, f)) die("no whole sheets of", b->name);
    for (int64_t i = 0; i < b->n; i++) { long long t, x; if (!fgets(l, sizeof l, f) || sscanf(l, "%lld %lld", &t, &x) != 2) die("BANK.tsv is short:", b->name); L[i] = (lies){b, i, t, x}; }
    fclose(f);
}
/* a strip's pieces, laid by a thread of its own while the net reads the strip before */
typedef struct { const lies *L; int64_t m, y0, a, H, W, c; piece *p, w; int16_t *far; double s; pthread_t th; } ahead;
static void *lay_ahead(void *v) { ahead *q = v; const double t = now(); q->far = lay(q->L, q->m, q->y0, q->a, q->H, q->W, q->p, &q->w), q->s = now() - t; return nullptr; }
/* all banks of LIST as one strip, columns by columns (C pixels, and 384 more on either side that the windows see): OUT/strip-LEFT-TOP-H-W.u8, 1 + 254 p, 0 nothing there */
static void read_strip(int B, int64_t C, const char *out)
{
    int64_t n = 0, y0 = INT64_MAX, x0 = INT64_MAX, y1 = 0, x1 = 0;
    for (int k = 0; k < NB; k++) n += BK[k].n;
    lies *L = xm(sizeof(lies) * (size_t)n), *N = xm(sizeof(lies) * (size_t)n);
    n = 0;
    for (int k = 0; k < NB; k++) places_of(&BK[k], L + n), n += BK[k].n;
    for (int64_t i = 0; i < n; i++) { const int64_t P = L[i].b->H; y0 = y0 < L[i].top ? y0 : L[i].top, x0 = x0 < L[i].left ? x0 : L[i].left, y1 = y1 > L[i].top + P ? y1 : L[i].top + P, x1 = x1 > L[i].left + P ? x1 : L[i].left + P; }
    if (HEADS != 1) die("a strip is read by a net with one output", nullptr);
    ahead q[2] = {};
    int k = 0;
    piece *p = calloc((size_t)JOBS, sizeof *p);
    int64_t c = x0;
    #define NEXT(Q) for ((Q).far = nullptr; c < x1 && !(Q).far; c += C) { \
        const int64_t a = c - 384, W = C + 768; \
        int64_t m = 0, g = 0; \
        for (int64_t i = 0; i < n; i++) if (L[i].left < a + W && L[i].left + L[i].b->W > a) N[m++] = L[i], g += L[i].left < c + C && L[i].left + L[i].b->W > c; \
        if (g) (Q).L = N, (Q).m = m, (Q).y0 = y0, (Q).a = a, (Q).H = y1 - y0, (Q).W = W, (Q).c = c, (Q).p = p, (Q).far = (int16_t *)p, pthread_create(&(Q).th, nullptr, lay_ahead, &(Q)); }
    NEXT(q[0]);
    for (; q[k].far; k ^= 1) {
        const double t0 = now();
        pthread_join(q[k].th, nullptr);
        ahead *z = &q[k];
        const double t1 = now();
        NEXT(q[k ^ 1]);
        const int64_t H = z->H, W = z->W, R = 384;
        bank s = *L[0].b;
        s.H = H, s.W = W;
        float *o = xm(4 * (size_t)(H * W));
        read_piece(&s, &z->w, B, o, nullptr);
        char nm[1300];
        snprintf(nm, sizeof nm, "%s/strip-%lld-%lld-%lld-%lld.u8", out, (long long)z->c, (long long)y0, (long long)H, (long long)C);
        FILE *f = fopen(nm, "wb");
        uint8_t *u = xm((size_t)(H * C));
        for (int64_t y = 0; y < H; y++) for (int64_t x = 0; x < C; x++) { const int64_t i = y * W + R + x; u[y * C + x] = z->far[i] > 0 ? (uint8_t)(1.5f + 254 * fminf(fmaxf(o[i], 0), 1)) : 0; }
        if (!f || fwrite(u, 1, (size_t)(H * C), f) != (size_t)(H * C) || fclose(f)) die("cannot write", nm);
        printf("flat2d: strip, columns %lld to %lld, %lld pieces, laid in %.1f s, %.1f of them waited for, read in %.1f s\n", (long long)z->c, (long long)(z->c + C), (long long)z->m, z->s, t1 - t0, now() - t1), fflush(stdout), free(u), free(o), free(z->far);
    }
    #undef NEXT
    free(L), free(N);
}
static void read_sheets(bank *b, int B, int scale, uint8_t *u, uint8_t *us, int64_t *px)
{
    const int64_t P = b->H, n = b->n, Q = b->H * b->W;
    int64_t *top = xm(8 * (size_t)n), *left = xm(8 * (size_t)n);
    int *a = xm(4 * (size_t)n);
    lies *K = xm(sizeof(lies) * (size_t)n), *L = xm(sizeof(lies) * (size_t)n);
    places_of(b, K);
    for (int64_t i = 0; i < n; i++) top[i] = K[i].top, left[i] = K[i].left, a[i] = (int)i;
    for (int64_t i = 0; i < n; i++) for (int64_t j = 0; j < i; j++) if (llabs(top[i] - top[j]) <= P + JOINT && llabs(left[i] - left[j]) <= P + JOINT) a[up_of(a, (int)i)] = up_of(a, (int)j);
    piece *p = calloc((size_t)JOBS, sizeof *p), w = {};
    for (int64_t c = 0; c < n; c++) {
        if (up_of(a, (int)c) != c) continue;
        int64_t y0 = INT64_MAX, x0 = INT64_MAX, y1 = 0, x1 = 0, m = 0;
        for (int64_t i = 0; i < n; i++) if (up_of(a, (int)i) == c) L[m++] = K[i], y0 = y0 < top[i] ? y0 : top[i], x0 = x0 < left[i] ? x0 : left[i], y1 = y1 > top[i] + P ? y1 : top[i] + P, x1 = x1 > left[i] + P ? x1 : left[i] + P;
        bank s = *b;
        s.H = y1 - y0, s.W = x1 - x0;
        const int64_t A = s.H * s.W;
        int16_t *far = lay(L, m, y0, x0, s.H, s.W, p, &w);
        float st[4];
        if (scale) {
            int64_t h[256] = {}, m = 0;
            float lo, hi, med, mad;
            for (int64_t k = 0; k < A; k++) if (far[k] > 0) for (int z = NL / 2 - ND / 2; z <= NL / 2 + ND / 2; z++) h[w.v[k * NL + z]]++, m++;
            ink_robust_stats(h, m, &lo, &hi, &med, &mad), st[0] = med, st[1] = 1 / fmaxf(1.4826f * mad, 2), st[2] = lo, st[3] = hi, ONE = st;
        }
        float *o = xm(4 * (size_t)(A * HEADS)), *sd = xm(4 * (size_t)(A * HEADS));
        memset(sd, 0, 4 * (size_t)(A * HEADS)), read_piece(&s, &w, B, o, sd), ONE = nullptr, *px += A;
        for (int64_t i = 0; i < n; i++) if (up_of(a, (int)i) == c) for (int h = 0; h < HEADS; h++) for (int64_t y = 0; y < P; y++) for (int64_t x = 0; x < P; x++) { const int64_t k = (top[i] - y0 + y) * s.W + left[i] - x0 + x; u[(i * HEADS + h) * Q + y * P + x] = far[k] ? (uint8_t)(1.5f + 254 * o[h * A + k]) : 0, us[(i * HEADS + h) * Q + y * P + x] = (uint8_t)fminf(255, 100 * sd[h * A + k]); }
        free(o), free(sd), free(far);
    }
    free(top), free(left), free(a), free(K), free(L), free(w.v);
    for (int i = 0; i < JOBS; i++) free(p[i].v), free(p[i].m), free(p[i].t), free(p[i].c);
    free(p);
}
/* against the mean of the three on the val banks: the pixels' correlation, and the order of its ink (> .5) before its blank (< .2) */
static void validate(int64_t step, int B)
{
    piece p = {};
    float *o = nullptr;
    for (int k = 0; k < NB; k++) {
        const bank *b = &BK[k];
        if (!b->val) continue;
        const int64_t P = b->H * b->W, every = b->n > 48 ? b->n / 48 : 1;
        double s[6] = {}, h[2][256] = {};
        o = realloc(o, 4 * (size_t)(P * HEADS));
        for (int64_t i = 0; i < b->n; i += every) {
            maps_of((bank *)b, i, &p), layers_of((bank *)b, i, &p), read_piece(b, &p, B, o, nullptr);
            for (int64_t j = 0; j < P; j++) if (p.m[MASK * P + j] > 1) {
                double a = 0;
                for (int e = 0; e < HEADS; e++) a += (double)o[e * P + j] / HEADS;
                const double y = mean3(p.m, P, j);
                s[0]++, s[1] += a, s[2] += y, s[3] += a * a, s[4] += y * y, s[5] += a * y;
                if (y > .5 || y < .2) h[y > .5][(int)(a * 255.99)]++;
            }
        }
        printf("   val %lld %s: r %.4f, order %.4f, mean %.4f (theirs %.4f)\n", (long long)step, strrchr(b->name, '/') ? strrchr(b->name, '/') + 1 : b->name, (s[5] - s[1] * s[2] / s[0]) / sqrt((s[3] - s[1] * s[1] / s[0]) * (s[4] - s[2] * s[2] / s[0]) + 1e-30), auc(h[1], h[0]), s[1] / s[0], s[2] / s[0]);
    }
    free(o), free(p.v), free(p.m), free(p.t), free(p.c), fflush(stdout);
}
static int show(const char *name, int dump)   /* dump: the 17 layers the readers read, papyrus first, a plane after another; else a piece after another to stdout: the scan at the face (the mean of layers 15 to 17), v3, v4, st */
{
    char l[1300];
    snprintf(l, sizeof l, "%s.show", name);
    FILE *f = fopen(l, "w");
    if (!f) die("cannot write", l);
    fprintf(f, "%s val 1\n", name), fclose(f), banks(l, 0), remove(l);
    piece p = {};
    const int64_t P = BK->H * BK->W;
    uint8_t *no = nullptr;
    snprintf(l, sizeof l, "%s.no", name);
    if (dump == 'r' && (f = fopen(l, "rb"))) { no = xm((size_t)BK->n); if (fread(no, 1, (size_t)BK->n, f) != (size_t)BK->n) die("not whole:", l); fclose(f); }
    for (int64_t i = 0; i < BK->n; i++) {
        if (dump == 'r' && no && no[i]) continue;
        maps_of(BK, i, &p), layers_of(BK, i, &p);
        if (dump == 'r') {
            for (int64_t j = 0; j < P; j++) memset(p.v + j * NL, 0, 3), memset(p.v + (j + 1) * NL - 3, 0, 3);
            if (fwrite(p.v, 1, (size_t)(NL * P), stdout) != (size_t)(NL * P) || fwrite(p.m, 1, (size_t)(CH * P), stdout) != (size_t)(CH * P)) die("cannot write", "stdout");
            continue;
        }
        if (dump) { for (int l = 8; l < 25; l++) for (int64_t j = 0; j < P; j++) putchar(p.v[j * NL + l]); continue; }
        for (int64_t j = 0; j < P; j++) putchar((p.v[j * NL + 15] + p.v[j * NL + 16] + p.v[j * NL + 17] + 1) / 3);
        fwrite(p.m, 1, (size_t)(3 * P), stdout);
    }
    return fflush(stdout) != 0;
}
/* the averaged weights of a save, as nwc's ink2d net reads them (lib/ink_ink2d.c): its names, the shape in the file's metadata, nothing of the training */
void ink_use(ink_model *);
int ink_reg_params(nt *p, const char **names);
void nwc_ckpt_meta_set(const char *k, const char *v);
static int export(const char *ck, const char *out, const char *nets)
{
    net_of(nets), PR.name = "ema", HEADS = 1;
    const int64_t t = (int64_t)T * T;
    uint8_t *x = calloc(1, (size_t)(t * ND));
    float st[4] = {100, .05f, 0, 255}, *z = xm(4 * (size_t)t);
    nt_step_begin(), nt_out(net(feed_in(x, st, 1)), z), nt_step_end();
    if (nt_load(ck)) die("cannot load", ck);
    const int n = PR.n;
    float **d = xm(sizeof *d * (size_t)n);
    int64_t *c = xm(sizeof *c * (size_t)n);
    for (int i = 0; i < n; i++) c[i] = nt_numel(PR.p[i]), d[i] = xm(4 * (size_t)c[i]), nt_param_get(PR.p[i], d[i]);
    nt_free_all();
    ink_profile p = *ink_profile_find("ink2d@small-2.8m");
    int arch[2 + 2 * MAXS] = {N.stem, N.ns};
    for (int s = 0; s < N.ns; s++) arch[2 + s] = N.f[s], arch[2 + N.ns + s] = N.b[s];
    p.arch = arch, p.tile = T, p.depth = ND;
    ink_model *m = ink_model_open(&p, nullptr, 1);
    if (!m) die("nwc has no net of this shape", nets);
    ink_use(m);
    nt q[256];
    if (ink_reg_params(nullptr, nullptr) != n || n > 256) die("not as many tensors as nwc's net has", nullptr);
    ink_reg_params(q, nullptr);   /* (both in the order in which the net is built, but for the one weight and its bias that are one addition's two sides) */
    for (int i = 0; i < n; i++) {
        int j = i;
        if (c[i] != nt_numel(q[i])) j = i + 1 < n && c[i + 1] == nt_numel(q[i]) && c[i] == nt_numel(q[i + 1]) ? i + 1 : i && c[i - 1] == nt_numel(q[i]) && c[i] == nt_numel(q[i - 1]) ? i - 1 : -1;
        if (j < 0) die("a tensor of another size", nullptr);
        nt_param_set(q[i], d[j]);
    }
    char tile[16], depth[16];
    snprintf(tile, sizeof tile, "%d", T), snprintf(depth, sizeof depth, "%d", ND);
    nwc_ckpt_meta_set("net", nets), nwc_ckpt_meta_set("tile", tile), nwc_ckpt_meta_set("depth", depth), nwc_ckpt_meta_set("um", "9.362");
    if (nt_save_safetensors(out)) die("cannot write", out);
    printf("flat2d: %d tensors, %lld numbers\n", n, (long long)ink_model_nparams(m));
    return 0;
}
/* ---- a whole strip straight from the scan: nodes every 8 voxels (--node: others; tools/bench/p3/mappack.py unpack: GRID.xyz.f4, .g.u8, .grit.u8, .txt), the scan's packed chunks as files CT/c/Z/Y/X; nothing is written in between ----
   A pixel is 9.362 um, the window's middle layer lies on the surface, papyrus first. Between the nodes straight lines; the normal: the plane through the nodes round about, weights of 2 nodes' spread. Beyond the ground and in holes
   the surface is carried on straight for FILL nodes (the net sees it, no answer is kept there). An answer counts where all four nodes round it are of grade GRADE or more and off the grit. */
enum { RN = 4, FILL = 12, PADN = RN + FILL + 1, GROUP = 512, SIDE = 128, RIM = 256 };
typedef struct { const char *grid, *ct; double um, zmin, node; int core, grade; int64_t h, w, S[3], N[3]; uint8_t **c; _Atomic uint32_t *want; uint32_t *got; FILE *fx, *fg, *ft; _Atomic int64_t lost; int64_t from, to; } ground;   /* lost: places whose chunk was not asked for: none, or cut_ask is wrong */
static ground GD = {.um = 9.362, .zmin = -1, .node = 8, .core = 1, .grade = 2};
/* the nodes [h][m] from column c0 on: place, normal, ok (1 ground, 2 carried on, 0 nothing), good (its answers count) */
typedef struct { int64_t c0, m; float *x, *n, *d; uint8_t *ok, *good, *nk; } nodes;
typedef struct { nodes *q; int64_t a, W, H, g0, g1; piece *w; uint8_t *mask; int64_t *list; double step; } cutting;
static int joined(const float *a, const float *b, double far2) { const double z = a[0] - b[0], y = a[1] - b[1], x = a[2] - b[2]; return z * z + y * y + x * x < far2; }
static void nodes_plane(void *v, int64_t i)   /* row i: the plane through the nodes round each */
{
    nodes *q = v;
    static const double W2[RN + 1] = {1, .8824969, .6065307, .3246525, .1353353};   /* exp(-k k / 8) */
    for (int64_t j = 0; j < q->m; j++) {
        const float *p = q->x + (i * q->m + j) * 3;
        float *d = q->d + (i * q->m + j) * 6;
        memset(d, 0, 24);
        if (!q->ok[i * q->m + j]) continue;
        double s[6] = {}, e[3][3] = {};
        for (int64_t a = -RN; a <= RN; a++) for (int64_t b = -RN; b <= RN; b++) {
            const int64_t y = i + a, x = j + b, k = y * q->m + x;
            if (y < 0 || y >= GD.h || x < 0 || x >= q->m || !q->ok[k]) continue;
            const double r = (1.75 * sqrt((double)(a * a + b * b)) + 1) * GD.node, w = W2[a < 0 ? -a : a] * W2[b < 0 ? -b : b], fa = (double)a, fb = (double)b;
            if (!joined(p, q->x + k * 3, r * r)) continue;
            s[0] += w, s[1] += w * fa, s[2] += w * fb, s[3] += w * fa * fa, s[4] += w * fa * fb, s[5] += w * fb * fb;
            for (int c = 0; c < 3; c++) { const double z = w * (q->x[k * 3 + c] - p[c]); e[c][0] += z, e[c][1] += z * fa, e[c][2] += z * fb; }
        }
        const double A = s[3] - s[1] * s[1] / s[0], F = s[4] - s[1] * s[2] / s[0], D = s[5] - s[2] * s[2] / s[0], det = A * D - F * F;
        if (s[0] < 1.5 || det < 1e-2) continue;
        q->nk[i * q->m + j] = 1;
        for (int c = 0; c < 3; c++) { const double u = e[c][1] - s[1] * e[c][0] / s[0], t = e[c][2] - s[2] * e[c][0] / s[0]; d[c] = (float)((D * u - F * t) / det), d[3 + c] = (float)((A * t - F * u) / det); }
    }
}
static void nodes_soft(void *v, int64_t i)   /* row i, written to n: each node drawn a little towards the middle of its two neighbours, along the rows and along the columns (a blur of half a node) */
{
    nodes *q = v;
    for (int64_t j = 0; j < q->m; j++) {
        const int64_t k = i * q->m + j;
        const float *p = q->x + k * 3;
        float *o = q->n + k * 3;
        memcpy(o, p, 12);
        if (!q->ok[k]) continue;
        for (int g = 0; g < 2; g++) {
            const int64_t s = g ? 1 : q->m;
            if (g ? j == 0 || j == q->m - 1 : i == 0 || i == GD.h - 1) continue;
            if (!q->ok[k - s] || !q->ok[k + s] || !joined(p, p - s * 3, 9 * GD.node * GD.node) || !joined(p, p + s * 3, 9 * GD.node * GD.node)) continue;
            for (int c = 0; c < 3; c++) o[c] += .106f * (p[c - s * 3] + p[c + s * 3] - 2 * p[c]);
        }
    }
}
static void nodes_on(void *v, int64_t i)   /* row i: nodes beside the ground take the mean of what their neighbours' planes say (nk: 1 stands, 3 new in this round) */
{
    nodes *q = v;
    for (int64_t j = 0; j < q->m; j++) {
        const int64_t k = i * q->m + j;
        if (q->nk[k]) continue;
        double s = 0, e[9] = {};
        for (int64_t a = -1; a <= 1; a++) for (int64_t b = -1; b <= 1; b++) {
            const int64_t y = i + a, x = j + b, u = y * q->m + x;
            if (y < 0 || y >= GD.h || x < 0 || x >= q->m || q->nk[u] != 1) continue;
            const double w = a && b ? .5 : 1;
            s += w;
            for (int c = 0; c < 3; c++) e[c] += w * (q->x[u * 3 + c] - (double)a * q->d[u * 6 + c] - (double)b * q->d[u * 6 + 3 + c]), e[3 + c] += w * q->d[u * 6 + c], e[6 + c] += w * q->d[u * 6 + 3 + c];
        }
        if (s == 0) continue;
        q->nk[k] = 3;
        for (int c = 0; c < 3; c++) q->x[k * 3 + c] = (float)(e[c] / s), q->d[k * 6 + c] = (float)(e[3 + c] / s), q->d[k * 6 + 3 + c] = (float)(e[6 + c] / s);
    }
}
static void nodes_new(void *v, int64_t i) { nodes *q = v; for (int64_t j = 0; j < q->m; j++) if (q->nk[i * q->m + j] == 3) q->nk[i * q->m + j] = 1, q->ok[i * q->m + j] = 2; }
static void nodes_normal(void *v, int64_t i)   /* d_row x d_col in x y z, kept as z y x */
{
    nodes *q = v;
    for (int64_t j = 0; j < q->m; j++) {
        const float *a = q->d + (i * q->m + j) * 6, *b = a + 3;
        float *n = q->n + (i * q->m + j) * 3;
        const double x = (double)a[1] * b[0] - (double)a[0] * b[1], y = (double)a[0] * b[2] - (double)a[2] * b[0], z = (double)a[2] * b[1] - (double)a[1] * b[2], l = sqrt(x * x + y * y + z * z);
        n[0] = n[1] = n[2] = 0;
        if (l > 1e-6) n[0] = (float)(z / l), n[1] = (float)(y / l), n[2] = (float)(x / l); else q->ok[i * q->m + j] = 0;
    }
}
static void nodes_of(nodes *q, int64_t c0, int64_t c1)
{
    const int64_t m = c1 - c0, A = GD.h * m;
    q->c0 = c0, q->m = m, q->x = xm(12 * (size_t)A), q->n = xm(12 * (size_t)A), q->d = xm(24 * (size_t)A), q->ok = xm((size_t)A), q->good = xm((size_t)A), q->nk = xm((size_t)A);
    memset(q->ok, 0, (size_t)A), memset(q->good, 0, (size_t)A), memset(q->nk, 0, (size_t)A), memset(q->x, 0, 12 * (size_t)A);
    const int64_t a = c0 < 0 ? 0 : c0, b = c1 > GD.w ? GD.w : c1, n = b - a;
    if (n > 0) {
        uint8_t *g = xm((size_t)n), *t = xm((size_t)n);
        memset(t, 0, (size_t)n);
        for (int64_t i = 0; i < GD.h; i++) {
            float *x = q->x + (i * m + a - c0) * 3;
            if (fseeko(GD.fx, (i * GD.w + a) * 12, SEEK_SET) || fread(x, 12, (size_t)n, GD.fx) != (size_t)n || fseeko(GD.fg, i * GD.w + a, SEEK_SET) || fread(g, 1, (size_t)n, GD.fg) != (size_t)n
                || (GD.ft && (fseeko(GD.ft, i * GD.w + a, SEEK_SET) || fread(t, 1, (size_t)n, GD.ft) != (size_t)n))) die("the strip's nodes are not whole:", GD.grid);
            for (int64_t j = 0; j < n; j++) {
                const int64_t k = i * m + a - c0 + j;
                const int is = isfinite(x[j * 3]) && isfinite(x[j * 3 + 1]) && isfinite(x[j * 3 + 2]) && g[j] && x[j * 3] * 2 - .5f >= GD.zmin;
                for (int c = 0; c < 3; c++) x[j * 3 + c] = is ? x[j * 3 + c] * 2 - .5f : 0;
                q->ok[k] = (uint8_t)is, q->good[k] = is && g[j] >= GD.grade && !t[j];
            }
        }
        free(g), free(t);
    }
    crewed(nodes_plane, q, GD.h), crewed(nodes_soft, q, GD.h);
    float *s = q->x;
    q->x = q->n, q->n = s;
    for (int64_t k = 0; k < A; k++) if (q->ok[k] && !q->nk[k]) q->ok[k] = q->good[k] = 0;   /* (a node without neighbours) */
    for (int r = 0; r < FILL; r++) crewed(nodes_on, q, GD.h), crewed(nodes_new, q, GD.h);
    crewed(nodes_normal, q, GD.h);
}
static void nodes_free(nodes *q) { free(q->x), free(q->n), free(q->d), free(q->ok), free(q->good), free(q->nk); *q = (nodes){}; }
/* pixel y, x: its place and its way through the layers, voxels a layer; 0 nothing there, 1 only seen, 2 its answer counts */
static int pixel_at(const cutting *c, int64_t y, int64_t x, double *p, double *n)
{
    const nodes *q = c->q;
    const double v = (double)y / c->step, u = (double)x / c->step - (double)q->c0;
    int64_t i = (int64_t)v, j = (int64_t)floor(u);
    if (i > GD.h - 2) i = GD.h - 2;
    if (j < 0 || j > q->m - 2) return 0;
    const double t = v - (double)i, s = u - (double)j, w[4] = {(1 - t) * (1 - s), (1 - t) * s, t * (1 - s), t * s};
    const int64_t k = i * q->m + j, o[4] = {k, k + 1, k + q->m, k + q->m + 1};
    if (!q->ok[o[0]] || !q->ok[o[1]] || !q->ok[o[2]] || !q->ok[o[3]]) return 0;
    const float *a = q->x + o[0] * 3, *b = q->x + o[1] * 3, *d = q->x + o[2] * 3, *e = q->x + o[3] * 3;
    if (!joined(a, b, 9 * GD.node * GD.node) || !joined(a, d, 9 * GD.node * GD.node) || !joined(b, e, 9 * GD.node * GD.node) || !joined(d, e, 9 * GD.node * GD.node)) return 0;
    double l = 0;
    for (int z = 0; z < 3; z++) {
        p[z] = n[z] = 0;
        for (int g = 0; g < 4; g++) p[z] += w[g] * q->x[o[g] * 3 + z], n[z] += w[g] * q->n[o[g] * 3 + z];
        l += n[z] * n[z];
    }
    if (l < 1e-4) return 0;
    l = GD.core * UMP / GD.um / sqrt(l);
    for (int z = 0; z < 3; z++) n[z] *= l;
    return 1 + (q->good[o[0]] && q->good[o[1]] && q->good[o[2]] && q->good[o[3]]);
}
static void cut_ask(void *v, int64_t i)   /* the chunks that the pixels of the cells of node row i need: a box about each cell and its layers, 3 voxels wider */
{
    const cutting *c = v;
    const nodes *q = c->q;
    const double L = (ND / 2) * UMP / GD.um;
    int64_t j = (int64_t)floor((double)c->g0 / c->step) - q->c0, e = (int64_t)floor((double)(c->g1 - 1) / c->step) - q->c0;
    for (j = j < 0 ? 0 : j, e = e > q->m - 2 ? q->m - 2 : e; j <= e; j++) {
        const int64_t k = i * q->m + j, o[4] = {k, k + 1, k + q->m, k + q->m + 1};
        if (!q->ok[o[0]] || !q->ok[o[1]] || !q->ok[o[2]] || !q->ok[o[3]]) continue;
        const float *a = q->x + o[0] * 3, *b = q->x + o[1] * 3, *d = q->x + o[2] * 3, *f = q->x + o[3] * 3;
        if (!joined(a, b, 9 * GD.node * GD.node) || !joined(a, d, 9 * GD.node * GD.node) || !joined(b, f, 9 * GD.node * GD.node) || !joined(d, f, 9 * GD.node * GD.node)) continue;
        double turn = 1;   /* corners whose normals differ much: between them they may look anywhere */
        for (int g = 0; g < 4; g++) for (int t = 0; t < g; t++) { const float *n = q->n + o[g] * 3, *w = q->n + o[t] * 3; turn = fmin(turn, (double)n[0] * w[0] + (double)n[1] * w[1] + (double)n[2] * w[2]); }
        int64_t lo[3], hi[3], v0[3], v1[3];   /* the chunks, and the voxels */
        for (int z = 0; z < 3; z++) {
            double l = 1e9, h = -1e9;
            for (int g = 0; g < 4; g++) { const double p = q->x[o[g] * 3 + z], n = L * (turn < .8 ? 1 : fabs((double)q->n[o[g] * 3 + z])); l = fmin(l, p - n), h = fmax(h, p + n); }
            l = floor(l) - 3, h = floor(h) + 4, v0[z] = l < 0 ? 0 : (int64_t)l, v1[z] = h < 0 ? -1 : (int64_t)h, lo[z] = v0[z] / SIDE, hi[z] = h < 0 ? -1 : v1[z] / SIDE;
            if (hi[z] >= GD.N[z]) hi[z] = GD.N[z] - 1;
        }
        for (int64_t z = lo[0]; z <= hi[0]; z++) for (int64_t y = lo[1]; y <= hi[1]; y++) for (int64_t x = lo[2]; x <= hi[2]; x++) {
            uint32_t m = 0;   /* a packed chunk is 32 streams, each 16 voxels of z by 32 of y by all 128 of x: only those that are looked at are unpacked */
            _Atomic uint32_t *w = &GD.want[(z * GD.N[1] + y) * GD.N[2] + x];
            for (int64_t s = z * 8 > v0[0] / 16 ? z * 8 : v0[0] / 16; s <= v1[0] / 16 && s < z * 8 + 8; s++) for (int64_t t = y * 4 > v0[1] / 32 ? y * 4 : v0[1] / 32; t <= v1[1] / 32 && t < y * 4 + 4; t++) m |= 1u << ((s & 7) * 4 + (t & 3));
            if (m & ~atomic_load_explicit(w, memory_order_relaxed)) atomic_fetch_or_explicit(w, m, memory_order_relaxed);
        }
    }
}
static uint8_t ZERO[SIDE * SIDE * SIDE];
static void cut_unpack(void *v, int64_t i)
{
    const cutting *c = v;
    const int64_t k = c->list[i];
    char f[1200];
    snprintf(f, sizeof f, "%s/c/%lld/%lld/%lld", GD.ct, (long long)(k / GD.N[2] / GD.N[1]), (long long)(k / GD.N[2] % GD.N[1]), (long long)(k % GD.N[2]));
    FILE *q = fopen(f, "rb");
    const uint32_t want = GD.want[k] & ~GD.got[k];
    if (!q) { GD.c[k] = ZERO, GD.got[k] = ~0u; return; }
    fseeko(q, 0, SEEK_END);
    const size_t n = (size_t)ftello(q);
    uint8_t *b = xm(n + 64), *o = GD.c[k] ? GD.c[k] : xm(sizeof ZERO);
    vf_parsed p;
    rewind(q);
    if (fread(b, 1, n, q) != n) die("a chunk is broken:", f);
    if (n > 5 && b[5] == VLL_MODE_LOSSY) {
        if (vf_parse(b, n, &p)) die("a chunk is broken:", f);
        for (uint32_t s = 0; s < VF_NSUB; s++) if (want >> s & 1 && vf_decode_sub(&p, s, o, -1, nullptr)) die("a chunk is broken:", f);
        GD.got[k] |= want;
    } else { if (volcomp_decode(b, n, o, sizeof ZERO)) die("a chunk is broken:", f); GD.got[k] = ~0u; }
    fclose(q), free(b), GD.c[k] = o;
}
static void cut_layers(void *v, int64_t r)
{
    const cutting *c = v;
    double p[3], n[3];
    for (int64_t y = r * 64; y < (r + 1) * 64 && y < c->H; y++) for (int64_t x = c->g0; x < c->g1; x++) {
        const int64_t k = y * c->W + x - c->a;
        const int is = pixel_at(c, y, x, p, n);
        if (!is) continue;
        c->mask[k] = (uint8_t)is;
        uint8_t *o = c->w->v + k * NL + NL / 2;
        for (int l = -(ND / 2); l <= ND / 2; l++) {
            const float z = (float)(p[0] + n[0] * l), t = (float)(p[1] + n[1] * l), s = (float)(p[2] + n[2] * l);
            const int64_t iz = (int64_t)floorf(z), iy = (int64_t)floorf(t), ix = (int64_t)floorf(s);
            if (iz < 0 || iy < 0 || ix < 0 || iz + 1 >= GD.S[0] || iy + 1 >= GD.S[1] || ix + 1 >= GD.S[2]) continue;
            const float fz = z - (float)iz, fy = t - (float)iy, fx = s - (float)ix;
            const int64_t mz = iz & 127, my = iy & 127, mx = ix & 127;
            float a[8];
            if (mz < 127 && my < 127 && mx < 127) {
                const uint8_t *b = GD.c[((iz >> 7) * GD.N[1] + (iy >> 7)) * GD.N[2] + (ix >> 7)];
                if (!b) { GD.lost++; continue; }
                b += (mz * 128 + my) * 128 + mx;
                a[0] = b[0], a[1] = b[1], a[2] = b[128], a[3] = b[129], b += 128 * 128, a[4] = b[0], a[5] = b[1], a[6] = b[128], a[7] = b[129];
            } else for (int g = 0; g < 8; g++) { const int64_t u = iz + (g >> 2), h = iy + (g >> 1 & 1), e = ix + (g & 1); const uint8_t *b = GD.c[((u >> 7) * GD.N[1] + (h >> 7)) * GD.N[2] + (e >> 7)]; if (b) a[g] = b[((u & 127) * 128 + (h & 127)) * 128 + (e & 127)]; else a[g] = 0, GD.lost++; }
            for (int g = 0; g < 4; g++) a[g] += fz * (a[4 + g] - a[g]);
            a[0] += fy * (a[2] - a[0]), a[1] += fy * (a[3] - a[1]);
            o[l] = (uint8_t)(a[0] + fx * (a[1] - a[0]) + .5f);
        }
        if (!o[0]) o[0] = 1;   /* (0 in the middle says: nothing here) */
    }
}
static void cut_blank(void *v, int64_t r) { const cutting *c = v; const int64_t a = r * 64 * c->W, e = (c->H - r * 64 < 64 ? c->H - r * 64 : 64) * c->W; memset(c->w->v + a * NL, 0, (size_t)(e * NL)), memset(c->mask + a, 0, (size_t)e); }
/* columns c - RIM .. c + C + RIM of the strip (a window more on either side: the same as the strip read whole); plan: only which chunks they need, written there */
typedef struct { int64_t c, C, k, chunks, fresh; const char *out; FILE *plan; piece w; uint8_t *mask; double s, waited; pthread_t th; int on; } swath;
static int64_t pixels(int64_t nodes) { return (int64_t)((double)(nodes - 1) * GD.node * GD.um / UMP + 1e-6) + 1; }   /* quick.py counts them the same way */
static void *swath_cut(void *v)
{
    swath *e = v;
    const double t0 = now(), step = GD.node * GD.um / UMP;
    nodes q;
    cutting c = {.q = &q, .a = e->c - RIM, .W = e->C + 2 * RIM, .H = pixels(GD.h), .w = &e->w, .step = step};
    const int64_t R = (c.H + 63) / 64, all = GD.N[0] * GD.N[1] * GD.N[2];
    nodes_of(&q, (int64_t)floor((double)c.a / step) - PADN, (int64_t)ceil((double)(c.a + c.W) / step) + PADN);
    c.list = xm(8 * (size_t)all), e->chunks = e->fresh = 0;
    if (!e->plan) {
        const int64_t A = c.H * c.W;
        if (A > e->w.cap) free(e->w.v), free(e->mask), e->w.v = xm((size_t)(A * NL) + 64), e->mask = xm((size_t)A), e->w.cap = A;
        c.mask = e->mask, crewed(cut_blank, &c, R);
        char f[1200], s[1200];
        snprintf(f, sizeof f, "%s/go-%05lld", e->out, (long long)e->k), snprintf(s, sizeof s, "%s/stop", e->out);
        const double t = now();
        for (;; nanosleep(&(struct timespec){.tv_nsec = 20000000}, nullptr)) {
            FILE *g = fopen(f, "rb");
            if (g) { fclose(g); break; }
            if ((g = fopen(s, "rb"))) die("told to stop by", s);
        }
        e->waited = now() - t;
    } else memset((void *)GD.want, 0, 4 * (size_t)all);
    for (c.g0 = c.a; c.g0 < c.a + c.W; c.g0 += GROUP) {
        c.g1 = c.g0 + GROUP < c.a + c.W ? c.g0 + GROUP : c.a + c.W;
        if (!e->plan) memset((void *)GD.want, 0, 4 * (size_t)all);
        crewed(cut_ask, &c, GD.h - 1);
        if (e->plan) continue;
        int64_t n = 0;
        for (int64_t k = 0; k < all; k++) {
            if (GD.c[k] && !GD.want[k]) { if (GD.c[k] != ZERO) free(GD.c[k]); GD.c[k] = nullptr, GD.got[k] = 0; }
            e->chunks += GD.want[k] != 0;
            if (GD.want[k] & ~GD.got[k]) c.list[n++] = k;
        }
        e->fresh += n, crewed(cut_unpack, &c, n), crewed(cut_layers, &c, R);
    }
    if (e->plan) {
        int32_t n = 0;
        for (int64_t k = 0; k < all; k++) n += GD.want[k] != 0;
        fwrite(&n, 4, 1, e->plan);
        for (int64_t k = 0; k < all; k++) if (GD.want[k]) fwrite((int32_t[]){(int32_t)(k / GD.N[2] / GD.N[1]), (int32_t)(k / GD.N[2] % GD.N[1]), (int32_t)(k % GD.N[2])}, 4, 3, e->plan);
        fflush(e->plan);
    }
    nodes_free(&q), free(c.list), e->s = now() - t0;
    return nullptr;
}
static int64_t ground_open(void)   /* the strip's width in pixels */
{
    FILE *f = op(GD.grid, "txt", "r");
    long long h, w;
    if (fscanf(f, "%lld %lld", &h, &w) != 2) die("no size in", GD.grid);
    fclose(f), GD.h = h, GD.w = w, GD.fx = op(GD.grid, "xyz.f4", "rb"), GD.fg = op(GD.grid, "g.u8", "rb");
    char q[1200];
    snprintf(q, sizeof q, "%s.grit.u8", GD.grid), GD.ft = fopen(q, "rb");
    if (!GD.S[0]) die("--shape Z,Y,X: the scan's voxels", nullptr);
    for (int i = 0; i < 3; i++) GD.N[i] = (GD.S[i] + SIDE - 1) / SIDE;
    const size_t n = (size_t)(GD.N[0] * GD.N[1] * GD.N[2]);
    GD.c = calloc(n, sizeof *GD.c), GD.want = calloc(n, sizeof *GD.want), GD.got = calloc(n, 4);
    if (!GD.c || !GD.want || !GD.got) die("out of memory", nullptr);
    return pixels(GD.w);
}
static void plan_ground(int64_t C, const char *out)
{
    const int64_t W = ground_open();
    swath e = {.C = C, .plan = fopen(out, "wb")};
    if (!e.plan) die("cannot write", out);
    for (e.c = 0; e.c < W; e.c += C) swath_cut(&e);
    fclose(e.plan), printf("flat2d: plan of %lld swaths\n", (long long)((W + C - 1) / C));
}
static void read_ground(int B, int64_t C, const char *out)
{
    const int64_t W = ground_open(), n = (W + C - 1) / C, end = GD.to > 0 && GD.to < n ? GD.to : n;
    if (HEADS != 1) die("a strip is read by a net with one output", nullptr);
    static swath e[2];
    double cm = 0;
    const double t0 = now();
    for (int64_t k = GD.from; k <= end; k++) {
        const double t1 = now();
        swath *z = &e[(k + 1) & 1];   /* cut before; read now, while the next one is cut */
        if (z->on) pthread_join(z->th, nullptr);
        const double t2 = now();
        if (k < end) { swath *a = &e[k & 1]; a->c = k * C, a->C = C, a->k = k, a->out = out, a->on = 1; if (pthread_create(&a->th, nullptr, swath_cut, a)) die("no thread", nullptr); }
        if (!z->on) continue;
        z->on = 0;
        const int64_t H = pixels(GD.h), V = C + 2 * RIM;
        bank s = {.H = H, .W = V};
        float *o = xm(4 * (size_t)(H * V));
        z->w.need = z->mask, read_piece(&s, &z->w, B, o, nullptr);
        uint8_t *u = xm((size_t)(H * C));
        int64_t m = 0;
        for (int64_t y = 0; y < H; y++) for (int64_t x = 0; x < C; x++) { const int64_t i = y * V + RIM + x; u[y * C + x] = z->mask[i] > 1 ? (uint8_t)(1.5f + 254 * fminf(fmaxf(o[i], 0), 1)) : 0, m += z->mask[i] > 1; }
        char nm[1300];
        snprintf(nm, sizeof nm, "%s/strip-%lld-0-%lld-%lld.u8", out, (long long)z->c, (long long)H, (long long)C);
        char tm[1310];
        snprintf(tm, sizeof tm, "%s.t", nm);
        FILE *f = fopen(tm, "wb");
        if (!f || fwrite(u, 1, (size_t)(H * C), f) != (size_t)(H * C) || fclose(f) || rename(tm, nm)) die("cannot write", nm);
        cm += (double)m * UMP * UMP * 1e-8;
        printf("flat2d: swath %lld of %lld, %.1f cm2, cut in %.1f s (%.1f of them waiting for the scan), %lld chunks, %lld unpacked; waited %.1f s, read in %.1f s; %.0f cm2 in %.0f s%s\n", (long long)z->k + 1, (long long)n, (double)m * UMP * UMP * 1e-8, z->s, z->waited,
            (long long)z->chunks, (long long)z->fresh, t2 - t1, now() - t2, cm, now() - t0, GD.lost ? "; PLACES WITHOUT THEIR CHUNK" : ""), fflush(stdout), free(u), free(o);
    }
}
int main(int argc, char **argv)
{
    if (argc == 6 && !strcmp(argv[1], "export") && !strcmp(argv[4], "--net")) return export(argv[2], argv[3], argv[5]);
    if (argc == 3 && (!strcmp(argv[1], "show") || !strcmp(argv[1], "dump") || !strcmp(argv[1], "raw"))) return show(argv[2], argv[1][0] == 's' ? 0 : argv[1][0]);
    if (argc == 5 && !strcmp(argv[1], "pack")) return pack(argv + 2);
    if (argc == 3 && !strcmp(argv[1], "squares")) return banks(argv[2], 1), 0;   /* counts the squares of LIST's banks (BANK.sq), so that training need not */
    if (argc < 4) die("see the head of src/flat2d.c", nullptr);
    const int train = !strcmp(argv[1], "train"), whole = !strcmp(argv[1], "whole"), rd = whole || !strcmp(argv[1], "read"), tm = !strcmp(argv[1], "time"), plan = !strcmp(argv[1], "plan");
    if (!train && !rd && !tm && !plan) die("what is", argv[1]);
    int B = train ? 16 : 8;
    int64_t strip = 0;   /* all banks of LIST one strip, read in so many columns at a time */
    int sheet = 0;   /* 1: whole sheets, each window scaled by itself; 2: a sheet with one scaling */
    int64_t steps = 20000, warm = 200, every = 2000, stop = 0, keep = 0;
    double lr = 1e-3, wd = .01, ema = .999;
    uint64_t seed = 1;
    const char *nets = nullptr, *gout = nullptr;
    for (int i = tm ? 3 : rd ? 5 : 4; i + 1 < argc; i += 2) {
        const char *a = argv[i], *v = argv[i + 1];
        if (!strcmp(a, "--net")) nets = v; else if (!strcmp(a, "--gradout")) gout = v; else if (!strcmp(a, "--heads")) HEADS = atoi(v); else if (!strcmp(a, "--steps")) steps = atoll(v); else if (!strcmp(a, "--batch")) B = atoi(v); else if (!strcmp(a, "--win")) T = atoi(v);
        else if (!strcmp(a, "--lr")) lr = atof(v); else if (!strcmp(a, "--wd")) wd = atof(v); else if (!strcmp(a, "--warmup")) warm = atoll(v); else if (!strcmp(a, "--ema")) ema = atof(v); else if (!strcmp(a, "--seed")) seed = strtoull(v, nullptr, 10);
        else if (!strcmp(a, "--jobs")) JOBS = atoi(v), JOBS = JOBS < 1 ? 1 : JOBS > 64 ? 64 : JOBS; else if (!strcmp(a, "--every")) every = atoll(v); else if (!strcmp(a, "--depth")) ND = atoi(v); else if (!strcmp(a, "--stop")) stop = atoll(v); else if (!strcmp(a, "--strong")) STRONG = atoi(v); else if (!strcmp(a, "--teach")) TLOG = atoi(v); else if (!strcmp(a, "--hand")) HW = (float)atof(v); else if (!strcmp(a, "--keep")) keep = atoll(v);
        else if (!strcmp(a, "--sheet")) sheet = atoi(v); else if (!strcmp(a, "--strip")) strip = atoll(v); else if (!strcmp(a, "--over")) OVER = atoi(v); else if (!strcmp(a, "--hop")) HOP = atoi(v), HOP = HOP < 0 || HOP > T ? 0 : HOP; else if (!strcmp(a, "--rims")) RIMS = atoi(v); else if (!strcmp(a, "--logit")) LOGIT = atoi(v); else if (!strcmp(a, "--views")) VIEWS = atoi(v);
        else if (!strcmp(a, "--shift")) { char *e = (char *)v; for (NSH = 0; NSH < 16; e++) { SH[NSH++] = strtod(e, &e); if (*e != ',') break; } }
        else if (!strcmp(a, "--ct")) GD.ct = v; else if (!strcmp(a, "--um")) GD.um = atof(v); else if (!strcmp(a, "--from")) GD.from = atoll(v); else if (!strcmp(a, "--to")) GD.to = atoll(v); else if (!strcmp(a, "--core")) GD.core = v[0] == '-' ? -1 : 1; else if (!strcmp(a, "--grade")) GD.grade = atoi(v); else if (!strcmp(a, "--zmin")) GD.zmin = atof(v); else if (!strcmp(a, "--node")) GD.node = atof(v);
        else if (!strcmp(a, "--shape")) { long long z, y, x; if (sscanf(v, "%lld,%lld,%lld", &z, &y, &x) != 3) die("--shape Z,Y,X", v); GD.S[0] = z, GD.S[1] = y, GD.S[2] = x; }
        else die("what is", a);
    }
    if (plan) { GD.grid = argv[2], plan_ground(strip ? strip : 8192, argv[3]); return 0; }
    if (!nets) die("--net is missing", nullptr);
    setenv("NWC_STORE_BF16", train ? "16" : "0.1", 0);   /* (maps of so many MB and more in bf16, as the convs read them, unless the environment says: docs/flat-ink.md, "Speed") */
    if (ND < 9 || ND > 23 || !(ND & 1) || T % 32 || (HEADS != 1 && HEADS != 3)) die("--depth odd, 9 to 23; --win a multiple of 32; --heads 1 or 3", nullptr);
    net_of(nets), PR.seed = seed * 1000;
    const int64_t t = (int64_t)T * T;
    if (tm || rd) {
        PR.name = tm && !strcmp(argv[2], "-") ? "flat" : "ema", READS = !getenv("FLAT_NORM");   /* FLAT_NORM=1: the norm as in training, to compare */
        slot s = {calloc(1, (size_t)(B * t * ND)), nullptr, nullptr, xm(16 * (size_t)B)};
        for (int i = 0; i < 4 * B; i++) s.st[i] = (float[]){100, .05f, 0, 255}[i / B];
        float *z = xm(4 * (size_t)(B * t * HEADS));
        nt_step_begin(), nt_out(net(feed_in(s.x, s.st, B)), z), nt_step_end();
        if (strcmp(argv[2], "-") && nt_load(argv[2])) die("cannot load", argv[2]);
        int64_t np = 0;
        for (int i = 0; i < PR.n; i++) np += nt_numel(PR.p[i]);
        if (tm) {
            double best = 1e9;
            for (int k = 0; k < 30; k++) { const double a = now(); nt_step_begin(), nt_out(net(feed_in(s.x, s.st, B)), z), nt_step_end(); best = fmin(best, now() - a); }
            printf("flat2d: %s, %.3f M numbers: %.3f ms a window of %d (batches of %d), %.2f ms a cm2 with windows half over one another, arena %.2f GB\n", nets, (double)np * 1e-6, best * 1e3 / B, T, B, best * 1e3 / B / ((double)t / 4 * 9.362e-4 * 9.362e-4), (double)nt_mem_last().arena / 1e9);
            return 0;
        }
        if (whole) { if (!GD.ct) die("--ct DIR: the scan's chunks", nullptr); GD.grid = argv[3], read_ground(B, strip ? strip : 8192, argv[4]); return 0; }
        banks(argv[3], 0);
        if (strip) { read_strip(B, strip, argv[4]); return 0; }
        piece p = {};
        for (int k = 0; k < NB; k++) {
            const bank *b = &BK[k];
            const int64_t P = b->H * b->W;
            const char *nm = strrchr(b->name, '/') ? strrchr(b->name, '/') + 1 : b->name;
            char path[1200];
            snprintf(path, sizeof path, "%s/%s.map", argv[4], nm);
            FILE *f = fopen(path, "wb");
            if (!f) die("cannot write", path);
            const double t0 = now();
            if (sheet == 3) { read_slabs((bank *)b, B, f), fclose(f), printf("flat2d: read %s, %lld slabs, %d views, %d shifts, %.1f s\n", nm, (long long)b->n, VIEWS, NSH, now() - t0), fflush(stdout); continue; }
            if (sheet) {
                uint8_t *u = xm((size_t)(b->n * P * HEADS)), *us = xm((size_t)(b->n * P * HEADS));
                int64_t px = 0;
                read_sheets((bank *)b, B, sheet == 2, u, us, &px);
                if (VIEWS * NSH > 1) { char q[1210]; snprintf(q, sizeof q, "%s/%s.sd", argv[4], nm); FILE *g = fopen(q, "wb"); if (!g || fwrite(us, 1, (size_t)(b->n * P * HEADS), g) != (size_t)(b->n * P * HEADS) || fclose(g)) die("cannot write", q); }
                if (fwrite(u, 1, (size_t)(b->n * P * HEADS), f) != (size_t)(b->n * P * HEADS) || fclose(f)) die("cannot write", path);
                printf("flat2d: read %s, %lld pieces as sheets, %.1f cm2 with gaps, %.1f s\n", nm, (long long)b->n, (double)px * 9.362e-4 * 9.362e-4, now() - t0), fflush(stdout), free(u), free(us);
                continue;
            }
            float *o = xm(4 * (size_t)(P * HEADS));
            uint8_t *u = xm((size_t)(P * HEADS));
            for (int64_t i = 0; i < b->n; i++) {
                layers_of((bank *)b, i, &p), maps_of((bank *)b, i, &p), read_piece(b, &p, B, o, nullptr);
                for (int64_t j = 0; j < P * HEADS; j++) u[j] = p.v[(j % P) * NL + NL / 2] ? (uint8_t)(1.5f + 254 * o[j]) : 0;
                if (fwrite(u, 1, (size_t)(P * HEADS), f) != (size_t)(P * HEADS)) die("cannot write", path);
            }
            if (fclose(f)) die("cannot write", path);
            printf("flat2d: read %s, %lld pieces, %.1f s\n", nm, (long long)b->n, now() - t0), fflush(stdout);
            free(o), free(u);
        }
        if (RIMS) { printf("rings of %d pixels from the rim inwards, a window's p less the blend, root mean square:", T / 16); for (int g = 0; g < 8; g++) printf(" %.4f", sqrt(RM[0][g] / fmax(RM[2][g], 1))); printf("\n"); }
        return 0;
    }
    tables(), banks(argv[2], 1);
    GR = xm(2 * NGR);
    rng gr = {seed + 99};
    for (int i = 0; i < NGR; i++) GR[i] = (int16_t)(1024 * gau(&gr));
    FD.B = B, FD.seed = seed, pthread_mutex_init(&FD.mu, nullptr), pthread_cond_init(&FD.cv, nullptr);
    for (int i = 0; i < SLOTS; i++) FD.left[i] = B, FD.s[i] = (slot){nt_host_alloc((size_t)(B * t * ND)), nt_host_alloc(4 * (size_t)(B * t * HEADS)), nt_host_alloc(4 * (size_t)(B * t)), nt_host_alloc(16 * (size_t)B)};
    nt_step_begin();
    nt q = net(feed_in(FD.s[0].x, FD.s[0].st, B));
    (void)q, nt_step_end();
    nt *av = xm(sizeof(nt) * (size_t)PR.n), *g = xm(sizeof(nt) * (size_t)PR.n);
    float **gb = xm(sizeof *gb * (size_t)PR.n);
    int64_t np = 0;
    for (int i = 0; i < PR.n; i++) {
        char nm[32];
        int64_t d[8];
        for (int j = 0; j < nt_rank(PR.p[i]); j++) d[j] = nt_dim(PR.p[i], j);
        snprintf(nm, sizeof nm, "ema.%d", i), av[i] = nt_state(nm, nt_rank(PR.p[i]), d), np += nt_numel(PR.p[i]);
        float *h = xm(4 * (size_t)nt_numel(PR.p[i]));
        nt_param_get(PR.p[i], h), nt_param_set(av[i], h), free(h);
    }
    nt_opt o;
    nt_opt_init(&o, NT_ADAMW, PR.n, PR.p), o.wd = wd, o.eps = 1e-10;
    char ck[1200], tmp[1300];
    snprintf(ck, sizeof ck, "%s/last.nwc", argv[3]), snprintf(tmp, sizeof tmp, "%s/tmp.nwc", argv[3]);
    int64_t s0 = 0;
    FILE *old = fopen(ck, "rb");
    if (old) { fclose(old); if (nt_load_opt(ck, &o)) die("cannot load", ck); s0 = o.t; }
    printf("flat2d: net %s, %d output%s, %.3f M numbers, RANDOM WEIGHTS at step 0; windows of %d, %d layers, %d a step; step %lld of %lld\n", nets, HEADS, HEADS > 1 ? "s" : "", (double)np * 1e-6, T, ND, B, (long long)s0, (long long)steps), fflush(stdout);
    FD.next = s0 / K * B, FD.taken = s0 / K * K, s0 = FD.taken;
    pthread_t th[64];
    for (int i = 0; i < JOBS; i++) pthread_create(&th[i], nullptr, feeder, nullptr);
    double sl = 0, sn = 0, wait = 0, t0 = now();
    int64_t n = 0, due = s0;   /* due: the first step whose loss has not come yet. A step is launched, and the next one is laid out while the card works on it: its loss comes, and its slot is free, at the next step's end */
    float Ls[2], Gs[2];
    for (int64_t s = s0; s < steps && (!stop || s < stop); s++) {
        const double a = now();
        const int k = (int)(s % SLOTS);
        pthread_mutex_lock(&FD.mu);
        while (FD.left[k]) pthread_cond_wait(&FD.cv, &FD.mu);
        pthread_mutex_unlock(&FD.mu), wait += now() - a;
        const slot *d = &FD.s[k];
        const float da = (float)(1 - fmin(ema, (double)(s + 1) / (double)(s + 10)));
        o.lr = lr * (s < warm ? (double)(s + 1) / (double)warm : .005 + .995 * .5 * (1 + cos(M_PI * (double)(s - warm) / (double)(steps - warm))));
        nt_step_begin();
        nt z = net(feed_in(d->x, d->st, B)), y = nt_input_ref(NT_F32, 4, (int64_t[]){B, HEADS, T, T}, d->y), w = nt_input_ref(NT_F32, 4, (int64_t[]){B, 1, T, T}, d->w), sw = nt_adds(nt_muls(nt_sum_all(w), HEADS), 1);
        /* the soft maps: cross entropy, and half of one less the overlap 2 p y / (p^2 + y^2), which is best at p = y too */
        nt ce = nt_div(nt_sum_all(nt_mul(nt_add(nt_sub(nt_relu(z), nt_mul(z, y)), nt_log(nt_adds(nt_exp(nt_neg(nt_abs(z))), 1))), w)), sw), p = nt_sigmoid(z), wp = nt_mul(w, p);
        nt dc = nt_div(nt_adds(nt_muls(nt_sum_all(nt_mul(wp, y)), 2), 1), nt_adds(nt_add(nt_sum_all(nt_mul(wp, p)), nt_sum_all(nt_mul(w, nt_square(y)))), 1)), l = nt_add(ce, nt_muls(nt_sub(nt_const(1), dc), .5));
        nt_grad(l, PR.n, PR.p, g);
        if (gout) for (int i = 0; i < PR.n; i++) gb[i] = xm(4 * (size_t)nt_numel(PR.p[i])), nt_out(nt_cast(g[i], NT_F32), gb[i]);
        nt n2 = nullptr;
        for (int i = 0; i < PR.n; i++) { nt e = nt_sum_all(nt_square(nt_cast(g[i], NT_F32))); n2 = n2 ? nt_add(n2, e) : e; }
        nt gn = nt_sqrt(n2), c = nt_min(nt_const(1), nt_recip(nt_adds(gn, 1e-12)));
        for (int i = 0; i < PR.n; i++) g[i] = nt_mul(g[i], c);
        nt_opt_step(&o, g);
        nt e = nt_input(NT_F32, 0, nullptr, &da);
        for (int i = 0; i < PR.n; i++) nt_assign(av[i], nt_add(av[i], nt_mul(nt_sub(PR.p[i], av[i]), e)));
        nt_out(l, &Ls[s & 1]), nt_out(gn, &Gs[s & 1]), nt_step_end_async();
        const int say = (s + 1) % 200 == 0 || s < 2, save = (s + 1) % every == 0 || s + 1 == steps || s + 1 == stop;
        if (say || save || gout) nt_sync();
        if (gout) {   /* the first step's gradient, before it is clipped, every parameter's f32 in the order they are made, and the end: two such files by tools/gradcos.py */
            FILE *f = fopen(gout, "wb");
            if (!f) die("cannot write", gout);
            for (int i = 0; i < PR.n; i++) { const int64_t m = nt_numel(PR.p[i]); fwrite(&m, 8, 1, f), fwrite(gb[i], 4, (size_t)m, f); }
            fclose(f), printf("gradient at step %lld, loss %.7f, norm %.6f\n", (long long)s, (double)Ls[s & 1], (double)Gs[s & 1]), fflush(stdout), _Exit(0);
        }
        for (; due < s + (say || save); due++) {
            const float L = Ls[due & 1], G = Gs[due & 1];
            if (!isfinite(L) || !isfinite(G)) die("not finite", nullptr);
            pthread_mutex_lock(&FD.mu), FD.left[due % SLOTS] = B, FD.taken++, pthread_cond_broadcast(&FD.cv), pthread_mutex_unlock(&FD.mu);
            sl += (double)L, sn += (double)G, n++;
        }
        if (say) {
            printf("step %lld loss %.4f gradient %.3f, %.1f ms a step, waited %.1f; a window %.1f ms of a core; arena %.2f GB\n", (long long)s + 1, sl / (double)n, sn / (double)n, (now() - t0) * 1e3 / (double)n, wait * 1e3 / (double)n, FD.cpu * 1e3 / (double)(FD.made + 1), (double)nt_mem_last().arena / 1e9), fflush(stdout);
            sl = sn = wait = 0, n = 0, t0 = now();
        }
        if (save) {
            if (nt_save_opt(tmp, &o) || (remove(ck), rename(tmp, ck))) die("cannot write", ck);
            if (keep && (s + 1) % keep == 0) { char kp[1300]; snprintf(kp, sizeof kp, "%s/%06lld.nwc", argv[3], (long long)s + 1); if (nt_save_opt(kp, &o)) die("cannot write", kp); }
            nt *p0 = PR.p;
            PR.p = av, validate(s + 1, 8), PR.p = p0, t0 = now();
        }
    }
    printf("FLAT2DDONE\n");
    fflush(stdout), _Exit(0);
}
