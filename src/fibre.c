/* fibre: AFV V2, the public net for papyrus fibres (huggingface Qualzz20/afv_fiber_9um_v2, Apache-2.0; docs/fibres.md), in nwc: nnU-Net's residual encoder (32 64 128 256 320 320 320; 1 3 4 6 6 6 6 blocks), one conv
   a decoder stage, heads for the class (none, V, H, crossing), the fibre's centre and its direction x y z. It reads scans at 8.6 to 9.6 um. checkpoint_final.pth is read as it is published.

     fibre ref CKPT DIR
        the net on DIR/ct.u8 (128^3) against tools/bench/fib/afvref.py's PyTorch outputs there: seg, centre, direction (.f32)
     fibre run CKPT CT.u8 NZ NY NX OUT.u8 [vh]
        CT.u8: a raw box of (NZ + 32) x (NY + 32) x (NX + 32) voxels, 16 more on every side than what is written; NZ NY NX multiples of 96. Tiles of 128 at a stride of 96, each standardised by itself, the inner 96
        of each kept: as the public whole-scroll runs do it (fibrs, villa's qualzz_inference.py), and the same tiles if the box begins at a multiple of 96 of the scan.
        OUT.u8: seven volumes NZ x NY x NX one after the other: 255 x P(V), P(H), P(crossing), P(centre), then the direction's x y z as 128 + 127 d.
        vh: the first two only, all that the tracer reads. FIBRE_BATCH: tiles a step (4). CKPT may be a .nwc that train wrote
     fibre many CKPT LIST NZ NY NX
        run, for every line "CT.u8 OUT.u8" of LIST
     fibre train CKPT LIST OUTDIR [--steps 20000] [--lr 5e-5] [--batch 2] [--clean .3] [--save 2000] [--val 1000] [--threads 6] [--seed 1] [--sheet .3] [--turn 0]
        the net taught on where papyrus is broken (docs/fibres.md): crops of clear patches made bad on purpose, the answer it gave on the clean crop still asked for. LIST: a box a line ("val BOX": to judge on), made by
        tools/bench/fib/fibbox.py: CT, the net's own V, H, crossing there and how near a voxel lies to the patch's sheet. --clean: this share of the crops stays as it is, and there everything counts; in a damaged zone only what is
        within a third of a spacing of the patch's sheet does, outside it everything at --sheet's weight. OUTDIR: train.tsv, w-STEP.nwc, last.nwc (goes on from it)
     fibre damage LIST OUTDIR [N]
        N damaged crops as pictures' raw material: dNN.ct.u8, dNN.t.u8 (V H X), dNN.w.u8, dNN.z.u8 (the zone) */
#include <math.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#include <zstd.h>
#include "nt.h"

static _Noreturn void die(const char *m, const char *a) { fprintf(stderr, "fibre: %s %s\n", m, a ? a : ""); exit(1); }
static void *xm(size_t n) { void *p = malloc(n ? n : 1); if (!p) die("out of memory", nullptr); return p; }
enum { S = 128, C = 96, M = 16, NPAR = 1024 };
static struct { char *name; nt p; } REG[NPAR];
static int NREG;
static nt par(int rank, const int64_t *sh, const char *fmt, ...)
{
    char nm[256];
    va_list ap;
    va_start(ap, fmt), vsnprintf(nm, sizeof nm, fmt, ap), va_end(ap);
    for (int i = 0; i < NREG; i++) if (!strcmp(REG[i].name, nm)) return REG[i].p;
    if (NREG == NPAR) die("too many parameters", nullptr);
    REG[NREG].name = strdup(nm);
    return REG[NREG++].p = nt_param(nm, rank, sh);
}
static nt chan(int64_t c, const char *pre, const char *what) { return nt_reshape(par(1, (int64_t[]){c}, "%s.%s", pre, what), 5, (int64_t[]){1, c, 1, 1, 1}); }
static nt conv(nt x, const char *pre, int64_t co, int k, const int *stride, int bias)
{
    nt y = nt_conv(x, par(5, (int64_t[]){co, nt_dim(x, 1), k, k, k}, "%s.weight", pre), stride ? stride : (int[]){1, 1, 1}, (int[]){k / 2, k / 2, k / 2}, nullptr, 1);
    return bias ? nt_add(y, chan(co, pre, "bias")) : y;
}
static nt lrelu(nt x) { return nt_max(x, nt_muls(x, 0.01)); }
static nt cn(nt x, const char *pre, int64_t co, int k, const int *stride, int bias)   /* conv, instance norm */
{
    char a[256], b[256];
    snprintf(a, sizeof a, "%s.conv", pre), snprintf(b, sizeof b, "%s.norm", pre);
    nt y = conv(x, a, co, k, stride, bias);
    return nt_group_norm(y, (int)co, par(1, (int64_t[]){co}, "%s.weight", b), par(1, (int64_t[]){co}, "%s.bias", b), 1e-5);
}
static nt upconv(nt x, const char *pre, int64_t co, const int *r)   /* a transposed conv, kernel = stride = r: every voxel spread over its own r cells */
{
    const int64_t ci = nt_dim(x, 1), n = r[0] * r[1] * r[2];
    nt w = par(5, (int64_t[]){ci, co, r[0], r[1], r[2]}, "%s.weight", pre);
    w = nt_reshape(nt_permute(w, (int[]){1, 2, 3, 4, 0}), 5, (int64_t[]){co * n, ci, 1, 1, 1});
    return nt_add(nt_pixel_shuffle(nt_conv(x, w, (int[]){1, 1, 1}, (int[]){0, 0, 0}, nullptr, 1), r), chan(co, pre, "bias"));
}
typedef struct { nt seg, centre, dir; } heads;
static heads net(nt x)
{
    static const int W[7] = {32, 64, 128, 256, 320, 320, 320}, B[7] = {1, 3, 4, 6, 6, 6, 6}, ST[7][3] = {{1, 1, 1}, {2, 2, 2}, {2, 2, 2}, {2, 2, 2}, {2, 2, 2}, {2, 2, 2}, {2, 2, 1}};
    char p[200], q[256];
    nt skip[7], h = lrelu(cn(x, "encoder.stem.convs.0", W[0], 3, nullptr, 1));
    for (int s = 0; s < 7; s++) {
        for (int b = 0; b < B[s]; b++) {
            const int *st = b ? ST[0] : ST[s], str = st[0] > 1;
            snprintf(p, sizeof p, "encoder.stages.%d.blocks.%d", s, b);
            nt sk = str ? nt_avg_pool(h, st, nullptr, nullptr) : h;
            if (nt_dim(h, 1) != W[s]) snprintf(q, sizeof q, "%s.skip.%d", p, str), sk = cn(sk, q, W[s], 1, nullptr, 0);
            snprintf(q, sizeof q, "%s.conv1", p);
            nt y = lrelu(cn(h, q, W[s], 3, st, 1));
            snprintf(q, sizeof q, "%s.conv2", p);
            h = lrelu(nt_add(cn(y, q, W[s], 3, nullptr, 1), sk));
        }
        skip[s] = h;
    }
    for (int i = 0; i < 6; i++) {
        const int s = 5 - i;
        snprintf(p, sizeof p, "decoder.transpconvs.%d", i), snprintf(q, sizeof q, "decoder.stages.%d.convs.0", i);
        h = lrelu(cn(nt_concat(2, (nt[]){upconv(h, p, W[s], ST[s + 1]), skip[s]}, 1), q, W[s], 3, nullptr, 1));
    }
    return (heads){conv(h, "decoder.seg_layers.5", 4, 1, nullptr, 1), conv(h, "centre", 1, 1, nullptr, 1), conv(h, "direction", 3, 1, nullptr, 1)};
}
static void load(const char *ckpt)
{
    const size_t l = strlen(ckpt);
    if (l > 4 && !strcmp(ckpt + l - 4, ".nwc")) { if (nt_load(ckpt)) die("cannot load", ckpt); return; }
    const int a = nt_load_pt(ckpt, "network_weights", nullptr), b = nt_load_pt(ckpt, "auxiliary_weights", nullptr);
    int n = 0;
    for (int i = 0; i < NREG; i++) n += nt_pt_loaded(REG[i].p);
    fprintf(stderr, "fibre: %d of the net's %d tensors loaded (%d + %d)\n", n, NREG, a, b);
    if (n != NREG) exit(1);
}
static void standard(const uint8_t *u, float *x)   /* model.py's normalize_ct: the tile's own mean and deviation (n - 1), that not under 10 */
{
    const int64_t n = (int64_t)S * S * S;
    int64_t m = 0, q = 0;
    for (int64_t i = 0; i < n; i++) m += u[i], q += (int64_t)u[i] * u[i];
    const double a = (double)m / (double)n, sd = fmax(sqrt(fmax((double)q - a * (double)m, 0) / (double)(n - 1)), 10);
    for (int64_t i = 0; i < n; i++) x[i] = (float)((u[i] - a) / sd);
}
static uint8_t *rdall(const char *p, int64_t n)
{
    FILE *f = fopen(p, "rb");
    if (!f) die("no", p);
    uint8_t *u = xm((size_t)n);
    if (fread(u, 1, (size_t)n, f) != (size_t)n || fgetc(f) != EOF) die("not the size it should have:", p);
    return fclose(f), u;
}
static int cmp(const char *dir, const char *nm, const float *a, int64_t n, double lim)
{
    char p[1100];
    snprintf(p, sizeof p, "%s/%s.f32", dir, nm);
    float *r = (float *)rdall(p, 4 * n);
    double md = 0, sd = 0, sr = 0;
    for (int64_t i = 0; i < n; i++) { const double d = (double)a[i] - r[i]; md = fmax(md, fabs(d)), sd += d * d, sr += (double)r[i] * r[i]; }
    free(r);
    const double rel = sqrt(sd / fmax(sr, 1e-30));
    printf("  %-10s max |d| %.3e  rel rms %.3e %s\n", nm, md, rel, rel < lim ? "ok" : "FAIL");
    return !(rel < lim);
}
static int cmd_ref(char **v)
{
    char p[1100];
    snprintf(p, sizeof p, "%s/ct.u8", v[3]);
    const int64_t n = (int64_t)S * S * S;
    uint8_t *u = rdall(p, n);
    float *x = xm(4 * (size_t)n), *g = xm(16 * (size_t)n), *c = xm(4 * (size_t)n), *d = xm(12 * (size_t)n);
    standard(u, x);
    nt_step_begin();
    const heads h = net(nt_input(NT_F32, 5, (int64_t[]){1, 1, S, S, S}, x));
    load(v[2]);
    nt_out(h.seg, g), nt_out(h.centre, c), nt_out(h.dir, d);
    nt_step_end();
    const char *e = getenv("FIBRE_REFTOL");
    const double lim = e ? atof(e) : 1e-3;
    const int bad = cmp(v[3], "seg", g, 4 * n, lim) + cmp(v[3], "centre", c, n, lim) + cmp(v[3], "direction", d, 3 * n, lim);
    return printf("fibre ref: %s\n", bad ? "FAIL" : "ok"), bad != 0;
}
static int cmd_run(int argc, char **v)
{
    const int64_t Z = atoll(v[4]), Y = atoll(v[5]), X = atoll(v[6]), y = Y + 2 * M, xx = X + 2 * M, n = (int64_t)S * S * S, N = Z * Y * X, c3 = (int64_t)C * C * C;
    const int q = argc > 8 ? 2 : 7, B = getenv("FIBRE_BATCH") ? atoi(getenv("FIBRE_BATCH")) : 4;
    if (Z < C || Y < C || X < C || Z % C || Y % C || X % C) die("the box's sides are multiples of 96:", v[4]);
    if (B < 1 || B > 64) die("FIBRE_BATCH: 1 .. 64, not", getenv("FIBRE_BATCH"));
    uint8_t *ct = rdall(v[3], (Z + 2 * M) * y * xx), *o = calloc((size_t)N, (size_t)q), *u = nt_host_alloc((size_t)(B * n)), *g = nt_host_alloc((size_t)(B * q * c3));
    float mean[64], inv[64];
    int64_t at[64], tiles = 0;
    if (!o || !u || !g) die("out of memory", nullptr);
    static int first = 1;
    int k = 0;
    for (int64_t t = 0, T = N / c3; t <= T; t++) {
        const int64_t a = t / (Y / C * (X / C)) * C, b = t / (X / C) % (Y / C) * C, c = t % (X / C) * C;
        if (t < T) {
            uint8_t *w = u + k * n;
            int64_t m = 0, r = 0;
            for (int64_t i = 0; i < S; i++) for (int64_t j = 0; j < S; j++) memcpy(w + (i * S + j) * S, ct + ((a + i) * y + b + j) * xx + c, S);
            for (int64_t i = 0; i < n; i++) m += w[i], r += (int64_t)w[i] * w[i];
            if (!m) continue;   /* outside the scan */
            const double e = (double)m / (double)n, sd = fmax(sqrt(fmax((double)r - e * (double)m, 0) / (double)(n - 1)), 10);   /* model.py's normalize_ct, as standard() */
            mean[k] = (float)-e, inv[k] = (float)(1 / sd), at[k++] = (a * Y + b) * X + c, tiles++;
        }
        if (k < B && (t < T || !k)) continue;
        for (int i = k; i < B; i++) mean[i] = mean[0], inv[i] = inv[0], memcpy(u + i * n, u, (size_t)n);   /* the last step's places left over */
        const int64_t one[5] = {B, 1, 1, 1, 1}, lo[5] = {0, 0, M, M, M}, hi[5] = {B, q, M + C, M + C, M + C}, p0[5] = {0, 1, 0, 0, 0}, p1[5] = {B, q == 2 ? 3 : 4, S, S, S};
        nt_step_begin();
        const heads h = net(nt_mul(nt_add(nt_cast(nt_input_ref(NT_U8, 5, (int64_t[]){B, 1, S, S, S}, u), NT_F32), nt_input(NT_F32, 5, one, mean)), nt_input(NT_F32, 5, one, inv)));
        if (first) load(v[2]), first = 0;
        nt z = nt_muls(nt_slice(nt_softmax(h.seg, 1), p0, p1), 255);
        if (q == 7) z = nt_concat(3, (nt[]){z, nt_muls(nt_sigmoid(h.centre), 255), nt_adds(nt_muls(nt_div(h.dir, nt_adds(nt_sqrt(nt_sum(nt_square(h.dir), 2, 1)), 1e-12)), 127), 128)}, 1);
        nt_out_u8(nt_cast(nt_clamp(nt_adds(nt_slice(z, lo, hi), .5), 0, 255), NT_U8), g);
        nt_step_end();
        for (int i = 0; i < k; i++) for (int e = 0; e < q; e++) for (int64_t f = 0; f < C; f++) for (int64_t j = 0; j < C; j++) memcpy(o + e * N + at[i] + (f * Y + j) * X, g + (((i * q + e) * C + f) * C + j) * C, C);
        k = 0;
    }
    nt_out_u8_done(g);
    nt_host_free(g), nt_host_free(u), free(ct);
    FILE *f = fopen(v[7], "wb");
    if (!f || fwrite(o, (size_t)q, (size_t)N, f) != (size_t)N || fclose(f)) die("cannot write", v[7]);
    free(o);
    return printf("fibre run: %s, %lld tiles\n", v[7], (long long)tiles), 0;
}
static int cmd_many(char **v)   /* fibre many CKPT LIST NZ NY NX: run for every line "CT.u8 OUT.u8" of LIST, one after the other */
{
    FILE *f = fopen(v[3], "r");
    char l[2300], a[1100], b[1100], *w[8] = {v[0], v[1], v[2], a, v[4], v[5], v[6], b};
    if (!f) die("no", v[3]);
    while (fgets(l, sizeof l, f)) if (sscanf(l, "%1099s %1099s", a, b) == 2 && cmd_run(8, w)) return 1;
    return fclose(f), 0;
}
/* ---- crops made bad on purpose ---- */
enum { BN = 192 };   /* a box's side */
typedef struct { float um, n[3], a[3]; int np; float (*p)[3]; uint8_t *z; size_t nz; char *name; } fbox;   /* n: across the patch's sheet, a: along its fibres; p: points of its traces; z: CT, V, H, X, W packed */
typedef struct { uint8_t *u, *t, *w, *z; float mean, inv; int kind; _Atomic int full; } crop;   /* u [S^3], t [3 S^3], w, z [S^3] */
static const int64_t S3 = (int64_t)S * S * S, B3 = (int64_t)BN * BN * BN;
static uint64_t rn(uint64_t *s) { uint64_t z = (*s += 0x9e3779b97f4a7c15u); z = (z ^ z >> 30) * 0xbf58476d1ce4e5b9u; z = (z ^ z >> 27) * 0x94d049bb133111ebu; return z ^ z >> 31; }
static double ru(uint64_t *s) { return (double)(rn(s) >> 11) * 0x1p-53; }
static double rr(uint64_t *s, double a, double b) { return a + (b - a) * ru(s); }
static double rg(uint64_t *s) { return sqrt(-2 * log(ru(s) + 1e-12)) * cos(2 * M_PI * ru(s)); }
static double secs(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec; }
static fbox *BX[2];
static int NBX[2];
static void read_boxes(const char *list)
{
    FILE *f = fopen(list, "r");
    char l[2048];
    if (!f) die("no", list);
    while (fgets(l, sizeof l, f)) {
        l[strcspn(l, "\r\n")] = 0;
        const int v = !strncmp(l, "val ", 4);
        const char *p = l + 4 * v;
        if (!*p) continue;
        FILE *g = fopen(p, "rb");
        fbox b = {.name = strdup(p)};
        char m[8];
        int32_t h[2];
        if (!g || fread(m, 1, 8, g) != 8 || memcmp(m, "fibbox1", 8) || fread(h, 4, 2, g) != 2 || h[0] != BN || h[1] < 1 || fread(&b.um, 4, 7, g) != 7) die("no box of fibbox.py:", p);
        b.np = h[1], b.p = xm(12 * (size_t)h[1]);
        int64_t nz;
        if (fread(b.p, 12, (size_t)h[1], g) != (size_t)h[1] || fread(&nz, 8, 1, g) != 1) die("short:", p);
        b.nz = (size_t)nz, b.z = xm(b.nz);
        if (fread(b.z, 1, b.nz, g) != b.nz) die("short:", p);
        fclose(g);
        BX[v] = realloc(BX[v], sizeof b * (size_t)(NBX[v] + 1)), BX[v][NBX[v]++] = b;
    }
    fclose(f);
}
static void blur(float *x, double sg)   /* a Gaussian on S^3, the edge held */
{
    if (sg < .2) return;
    const int R = (int)ceil(2.5 * sg);
    float k[32], *t = xm(4 * S);
    double q = 0;
    for (int i = 0; i <= R; i++) k[i] = (float)exp(-i * i / (2 * sg * sg)), q += (i ? 2 : 1) * k[i];
    for (int i = 0; i <= R; i++) k[i] /= (float)q;
    float *pl = xm(4 * S * S);
    for (int a = 0; a < 2; a++) {   /* z, y: whole rows at a time */
        const int64_t st = a ? S : S * S, wd = a ? S : S * S;
        for (int o = 0; o < (a ? S : 1); o++) {
            float *b = x + (a ? (int64_t)o * S * S : 0);
            float *c = xm(4 * (size_t)(S * wd));
            for (int i = 0; i < S; i++) {
                float *d = c + i * wd;
                for (int64_t j = 0; j < wd; j++) d[j] = k[0] * b[i * st + j];
                for (int e = 1; e <= R; e++) { const float *u = b + (i < e ? 0 : i - e) * st, *v = b + (i + e >= S ? S - 1 : i + e) * st, w = k[e]; for (int64_t j = 0; j < wd; j++) d[j] += w * (u[j] + v[j]); }
            }
            memcpy(b, c, 4 * (size_t)(S * wd)), free(c);
        }
    }
    for (int64_t o = 0; o < S * S; o++) {
        float *b = x + o * S;
        for (int i = 0; i < S; i++) { float v = k[0] * b[i]; for (int e = 1; e <= R; e++) v += k[e] * (b[i < e ? 0 : i - e] + b[i + e >= S ? S - 1 : i + e]); t[i] = v; }
        memcpy(b, t, 4 * S);
    }
    free(t), free(pl);
}
enum { GMAX = 24 };
typedef struct { int n; float v[GMAX * GMAX * GMAX]; } grid;   /* smooth noise: a lattice of normal numbers over the crop, read by smoothed trilinear weights */
static void mkgrid(grid *g, double step, uint64_t *r) { g->n = (int)ceil(S / step) + 2; if (g->n > GMAX) g->n = GMAX; for (int i = 0; i < g->n * g->n * g->n; i++) g->v[i] = (float)rg(r); }
static float gat(const grid *g, float z, float y, float x)   /* z y x 0 .. 1 over the crop */
{
    const float q[3] = {z * (float)(g->n - 1), y * (float)(g->n - 1), x * (float)(g->n - 1)};
    int i[3];
    float f[3], v = 0;
    for (int a = 0; a < 3; a++) { i[a] = (int)q[a]; if (i[a] > g->n - 2) i[a] = g->n - 2; f[a] = q[a] - (float)i[a], f[a] = f[a] * f[a] * (3 - 2 * f[a]); }
    for (int c = 0; c < 8; c++) v += (c & 4 ? f[0] : 1 - f[0]) * (c & 2 ? f[1] : 1 - f[1]) * (c & 1 ? f[2] : 1 - f[2]) * g->v[((i[0] + (c >> 2)) * g->n + i[1] + (c >> 1 & 1)) * g->n + i[2] + (c & 1)];
    return v;
}
static double step01(double a, double b, double x) { x = fmin(fmax((x - a) / (b - a), 0), 1); return x * x * (3 - 2 * x); }
/* KINDS, by what twenty silent gaps of PHerc0358 looked like: bent or crumpled 4, cracked or shifted 2, crumbled 2, faint 4 of the 12 with papyrus */
static int TURN;   /* --turn 1: crops are turned over (y and x changed over, any axis mirrored). Off: the unchanged net gives .108 as much H again where it gave none before, .042 without (15 clean crops, 27 December) */
static const double KP[4] = {4 / 12., 2 / 12., 2 / 12., 4 / 12.};
static void mkcrop(crop *c, const fbox *b, uint64_t r, double clean, double sheet)
{
    static _Thread_local uint8_t *bx;
    static _Thread_local float *g, *h;
    static _Thread_local grid *G;
    if (!bx) bx = xm(5 * (size_t)B3), g = xm(4 * (size_t)S3), h = xm(4 * (size_t)S3), G = xm(4 * sizeof *G);
    if (ZSTD_decompress(bx, 5 * (size_t)B3, b->z, b->nz) != 5 * (size_t)B3) die("cannot unpack", b->name);
    const float *P = b->p[(int64_t)(ru(&r) * b->np)];
    double o[3], cc[3], n[3], al[3], sd[3];
    for (int i = 0; i < 3; i++) o[i] = floor(fmin(fmax(P[i] - rr(&r, 32, 96), 16), BN - S - 16))   /* (16: what bends in from outside is there) */, n[i] = b->n[i], al[i] = b->a[i], cc[i] = P[i] - o[i];
    for (int i = 0; i < 3; i++) sd[i] = n[(i + 1) % 3] * al[(i + 2) % 3] - n[(i + 2) % 3] * al[(i + 1) % 3];
    const int bad = ru(&r) >= clean, fl = (int)(rn(&r) & 7) * TURN, sw = (int)(rn(&r) & 1) * TURN;
    int kd = 0;
    double u = ru(&r);
    for (; kd < 3 && u >= KP[kd]; kd++) u -= KP[kd];
    int on = bad ? 1 << kd : 0;
    if (bad && ru(&r) < .35) on |= 1 << (int)(ru(&r) * 4);   /* often two at once */
    c->kind = on;
    const double mm = 1000 / b->um, La = rr(&r, .5, 2.5) * mm, Ls = rr(&r, .4, 2) * mm, Ln = rr(&r, .3, 1.5) * mm;   /* the zone's half sizes: 1 to 5 mm along the fibre */
    const double shift = rr(&r, -.6, .6) * La;   /* the crop may see the zone's end or only its inside */
    const double sv = ru(&r), st = 44 - 30 * sv * ru(&r), A = on & 1 ? (.12 + .3 * sv) * st : 0, sq = on & 1 ? sv * rr(&r, 0, .9) : 0,   /* sv: how bad it is, 0 .. 1 */   /* (st: how far apart its bends lie; no higher than a third of that, or the papyrus would run through itself) */
        tl[2] = {rr(&r, -.6, .6), rr(&r, -.6, .6)}, cw = rr(&r, 2, 14), cs = (2 + 11 * sv) * (ru(&r) < .5 ? -1 : 1), ct = rr(&r, -8, 8), cat = rr(&r, -20, 20), sg = on & 8 ? .5 + 2 * sv * ru(&r) : 0, ko = on & 8 ? .75 - .67 * sv : 1, fa = rr(&r, 14, 40), fn = rr(&r, 7, 18), fu = 1.5 + 4 * sv, fg = rr(&r, 0, .004);
    mkgrid(&G[0], st, &r), mkgrid(&G[1], st, &r), mkgrid(&G[2], 10, &r), mkgrid(&G[3], 24, &r);
    const uint64_t cell = rn(&r);
    double lo = 0;   /* what stands for air: the crop's darkest twentieth */
    { int64_t hs[256] = {0}, t = 0, q = 0; for (int64_t i = 0; i < B3; i += 5) hs[bx[i]]++; for (int i = 1; i < 256; i++) t += hs[i]; for (int i = 1; i < 256; i++) if ((q += hs[i]) * 20 >= t) { lo = i; break; } }
    for (int z = 0; z < S; z++) for (int y = 0; y < S; y++) for (int x = 0; x < S; x++) {
        const int64_t i = ((int64_t)z * S + y) * S + x;
        const double d[3] = {z - cc[0], y - cc[1], x - cc[2]}, da = d[0] * al[0] + d[1] * al[1] + d[2] * al[2] - shift, ds = d[0] * sd[0] + d[1] * sd[1] + d[2] * sd[2], dn = d[0] * n[0] + d[1] * n[1] + d[2] * n[2];
        double m = bad ? (1 - step01(.7, 1, fabs(da) / La)) * (1 - step01(.7, 1, fabs(ds) / Ls)) * (1 - step01(.7, 1, fabs(dn) / Ln)) : 0, un = 0, us = 0;
        const float fz = (float)z / (S - 1), fy = (float)y / (S - 1), fx = (float)x / (S - 1);
        int air = 0;
        if (m > 0) {
            if (on & 1) un += m * (A * gat(&G[0], fz, fy, fx) + sq * dn), us += m * .5 * A * gat(&G[1], fz, fy, fx);
            if (on & 2) {
                const double q = da + shift - cat + tl[0] * dn + tl[1] * ds + 3 * gat(&G[3], fz, fy, fx), side = step01(-1.5, 1.5, q);
                un += m * cs * side, us += m * ct * side, air |= fabs(q) < .5 * cw * (.6 + .4 * m) && m > .3;
            }
            if (on & 4) {   /* crumbled: pieces fa long, fa wide and fn thick, each moved and tipped by itself, dark between those that part */
                const double wob = 4 * gat(&G[2], fz, fy, fx), q[3] = {(da + wob) / fa, (ds - wob) / fa, (dn + .5 * wob) / fn};
                double b1 = 1e9, b2 = 1e9;
                uint64_t who = 0;
                for (int e = 0; e < 27; e++) {
                    const int64_t k[3] = {(int64_t)floor(q[0]) + e / 9 - 1, (int64_t)floor(q[1]) + e / 3 % 3 - 1, (int64_t)floor(q[2]) + e % 3 - 1};
                    uint64_t id = cell ^ ((uint64_t)(k[0] + 512) << 40 | (uint64_t)(k[1] + 512) << 20 | (uint64_t)(k[2] + 512)), g0 = id;
                    double dd = 0;
                    for (int a = 0; a < 3; a++) { const double v = (double)k[a] + .15 + .7 * ru(&g0) - q[a]; dd += v * v; }
                    if (dd < b1) b2 = b1, b1 = dd, who = g0; else if (dd < b2) b2 = dd;
                }
                un += m * (fu * rg(&who) + .12 * rg(&who) * da), us += m * 1.5 * fu * rg(&who), air |= ru(&who) < .3 && sqrt(b2) - sqrt(b1) < .12 * m;
            }
        }
        double p[3];
        int off = 0;
        for (int a = 0; a < 3; a++) { const double v = (a == 0 ? z : a == 1 ? y : x) + o[a] + un * n[a] + us * sd[a]; off |= v < -1 || v > BN; }
        for (int a = 0; a < 3; a++) p[a] = fmin(fmax((a == 0 ? z : a == 1 ? y : x) + o[a] + un * n[a] + us * sd[a], 0), BN - 1.001);
        const int64_t i0 = (int64_t)p[0], i1 = (int64_t)p[1], i2 = (int64_t)p[2], j = (i0 * BN + i1) * BN + i2;
        const float f0 = (float)(p[0] - (double)i0), f1 = (float)(p[1] - (double)i1), f2 = (float)(p[2] - (double)i2);
#define TRI(v) ({ const uint8_t *q_ = (v) + j; const float a_ = (float)q_[0] + f2 * (float)(q_[1] - q_[0]), b_ = (float)q_[BN] + f2 * (float)(q_[BN + 1] - q_[BN]), c_ = (float)q_[BN * BN] + f2 * (float)(q_[BN * BN + 1] - q_[BN * BN]), d_ = (float)q_[BN * BN + BN] + f2 * (float)(q_[BN * BN + BN + 1] - q_[BN * BN + BN]), e_ = a_ + f1 * (b_ - a_), g_ = c_ + f1 * (d_ - c_); e_ + f0 * (g_ - e_); })
        const float v = TRI(bx);
        g[i] = air && v > .5f ? (float)(lo + 4 * rg(&r)) : v, h[i] = (float)m;
        if (on & 4 && m > .3 && ru(&r) < fg) g[i] = 255;   /* grit; the blur below leaves it a voxel or two wide */
        for (int e = 0; e < 3; e++) c->t[e * S3 + i] = (uint8_t)(TRI(bx + (1 + e) * B3) + .5f);   /* (what was there stays asked for, in cracks and holes too) */
        const float w = TRI(bx + 4 * B3) / 255.f;
        const int rim = z < M || y < M || x < M || z >= S - M || y >= S - M || x >= S - M;   /* there the net sees too little round a place, and `run` does not use it */
        c->w[i] = off || rim ? 0 : (uint8_t)(255 * (!bad ? 1 : m > .05 ? w : sheet) + .5), c->z[i] = (uint8_t)(255 * m + .5);
    }
    if (on & 6) {   /* cut edges as soft as the scan's own */
        float *q = xm(4 * (size_t)S3);
        memcpy(q, g, 4 * (size_t)S3), blur(q, .8);
        for (int64_t i = 0; i < S3; i++) if (g[i] > .5f && h[i] > 0) g[i] = fmaxf(g[i] + h[i] * (q[i] - g[i]), 1);
        free(q);
    }
    if (on & 8) {   /* faint: blurred, its contrast against its surroundings lowered, some grain put back */
        float *q = xm(4 * (size_t)S3), *a = xm(4 * (size_t)S3);
        memcpy(q, g, 4 * (size_t)S3), blur(q, sg), memcpy(a, g, 4 * (size_t)S3), blur(a, 8);
        const double gr = rr(&r, 4, 16);
        float *e = xm(4 * (size_t)S3);
        for (int64_t i = 0; i < S3; i++) e[i] = (float)(gr * 2.2 * rg(&r));
        blur(e, .8);   /* (a grain of the scan's own size; 2.2: what this blur takes from it) */
        for (int64_t i = 0; i < S3; i++) if (g[i] > .5f && h[i] > 0) { const float v = a[i] + (float)ko * (q[i] - a[i]) + e[i]; g[i] = fmaxf(g[i] + h[i] * (v - g[i]), 1); }
        free(q), free(a), free(e);
    }
    double m = 0, q = 0;
    const double gm = exp(rr(&r, -.15, .15));
    for (int64_t i = 0; i < S3; i++) { const int v = g[i] <= .5f ? 0 : (int)fmin(fmax(255 * pow(fmin(g[i], 255) / 255., gm) + .5, 1), 255); g[i] = (float)v; }
    /* turned over: any of the three axes, y and x changed over (H stays H, V stays V) */
    uint8_t *w = xm((size_t)S3), *t[5] = {c->t, c->t + S3, c->t + 2 * S3, c->w, c->z};
#define AT(z, y, x) (((int64_t)(fl & 4 ? S - 1 - (z) : (z)) * S + (sw ? (fl & 1 ? S - 1 - (x) : (x)) : (fl & 2 ? S - 1 - (y) : (y)))) * S + (sw ? (fl & 2 ? S - 1 - (y) : (y)) : (fl & 1 ? S - 1 - (x) : (x))))
    for (int z = 0; z < S; z++) for (int y = 0; y < S; y++) for (int x = 0; x < S; x++) { const float v = g[((int64_t)z * S + y) * S + x]; c->u[AT(z, y, x)] = (uint8_t)v, m += v, q += (double)v * v; }
    for (int e = 0; e < 5; e++) { memcpy(w, t[e], (size_t)S3); for (int z = 0; z < S; z++) for (int y = 0; y < S; y++) for (int x = 0; x < S; x++) t[e][AT(z, y, x)] = w[((int64_t)z * S + y) * S + x]; }
    free(w);
    m /= (double)S3, c->mean = (float)-m, c->inv = (float)(1 / fmax(sqrt(fmax(q / (double)S3 - m * m, 0)), 10));
}
static crop mk(void) { return (crop){.u = xm((size_t)S3), .t = xm(3 * (size_t)S3), .w = xm((size_t)S3), .z = xm((size_t)S3)}; }
static int cmd_damage(int argc, char **v)
{
    read_boxes(v[2]), mkdir(v[3], 0755);
    crop c = mk();
    for (int i = 0; i < (argc > 4 ? atoi(v[4]) : 12); i++) {
        const double t0 = secs();
        mkcrop(&c, &BX[0][i % NBX[0]], 1000003 * (uint64_t)(i + 1), 0, .3);
        char p[1100];
        const struct { const char *e; uint8_t *u; int64_t n; } O[] = {{"ct", c.u, S3}, {"t", c.t, 3 * S3}, {"w", c.w, S3}, {"z", c.z, S3}};
        for (int k = 0; k < 4; k++) { snprintf(p, sizeof p, "%s/d%02d.%s.u8", v[3], i, O[k].e); FILE *f = fopen(p, "wb"); if (!f || fwrite(O[k].u, 1, (size_t)O[k].n, f) != (size_t)O[k].n || fclose(f)) die("cannot write", p); }
        printf("d%02d: %s%s%s%s, made in %.2f s, %s\n", i, c.kind & 1 ? " crumpled" : "", c.kind & 2 ? " cracked" : "", c.kind & 4 ? " crumbled" : "", c.kind & 8 ? " faint" : "", secs() - t0, BX[0][i % NBX[0]].name);
    }
    return 0;
}
static crop *CQ;
static int NCQ;
static _Atomic int64_t NEXT, DONE;
static uint64_t SEED = 1;
static double CLEAN = .3, SHEET = .3;
static void *maker(void *a)
{
    (void)a;
    for (;;) {
        const int64_t i = atomic_fetch_add(&NEXT, 1);
        while (i >= atomic_load(&DONE) + NCQ) usleep(500);
        crop *c = &CQ[i % NCQ];
        uint64_t r = SEED * 1000003 + (uint64_t)i * 7919;
        mkcrop(c, &BX[0][rn(&r) % (uint64_t)NBX[0]], rn(&r), CLEAN, SHEET), atomic_store(&c->full, 1);
    }
    return nullptr;
}
/* the classes' cross entropy against the clean crop's own answer, fibres of either kind three times as heavy as ground; q: the answer */
static nt closs(crop **c, int B, nt *q)
{
    static uint8_t *u, *t, *w;
    if (!u) u = nt_host_alloc((size_t)(B * S3)), t = nt_host_alloc((size_t)(3 * B * S3)), w = nt_host_alloc((size_t)(B * S3));
    float mean[16], inv[16];
    for (int i = 0; i < B; i++) memcpy(u + i * S3, c[i]->u, (size_t)S3), memcpy(t + 3 * i * S3, c[i]->t, 3 * (size_t)S3), memcpy(w + i * S3, c[i]->w, (size_t)S3), mean[i] = c[i]->mean, inv[i] = c[i]->inv;
    const int64_t one[5] = {B, 1, 1, 1, 1}, sh[5] = {B, 1, S, S, S}, s3[5] = {B, 3, S, S, S};
    const heads h = net(nt_mul(nt_add(nt_cast(nt_input_ref(NT_U8, 5, sh, u), NT_F32), nt_input(NT_F32, 5, one, mean)), nt_input(NT_F32, 5, one, inv)));
    nt T = nt_muls(nt_cast(nt_input_ref(NT_U8, 5, s3, t), NT_F32), 1 / 255.), W = nt_muls(nt_cast(nt_input_ref(NT_U8, 5, sh, w), NT_F32), 1 / 255.), f = nt_sum(T, 2, 1), rest = nt_relu(nt_adds(nt_neg(f), 1)), lp = nt_log_softmax(h.seg, 1);
    W = nt_mul(W, nt_adds(nt_muls(f, 2), 1));
    if (q) *q = nt_softmax(h.seg, 1);
    return nt_div(nt_neg(nt_sum_all(nt_mul(nt_mul(nt_concat(2, (nt[]){rest, T}, 1), lp), W))), nt_adds(nt_sum_all(W), 1));
}
/* on the boxes to judge on, each damaged in two fixed ways and once left as it is: how much of the clean answer's H near the patch's sheet is there (P over .5 -> over .3), and how much H stands there where there was none */
static void judge(int64_t s, int B, FILE *lf)
{
    double a[2][5] = {{0}}, kd[4][2] = {{0}}, cv[2][2][20] = {0};   /* cv: the same at every threshold from .00 to .95, so that a bolder net can be told from a better one */
    crop *c = xm(sizeof *c * (size_t)B), **p = xm(sizeof *p * (size_t)B);
    float *q = xm(16 * (size_t)(B * S3));
    for (int i = 0; i < B; i++) c[i] = mk(), p[i] = &c[i];
    const int N = 3 * NBX[1];
    for (int i = 0; i < N; i += B) {
        for (int k = 0; k < B; k++) { const int j = (i + k) % N; mkcrop(&c[k], &BX[1][j / 3], 77 + (uint64_t)j * 104729, j % 3 == 2 ? 1 : 0, 0); }
        nt o;
        float l;
        nt_step_begin();
        nt_out(closs(p, B, &o), &l), nt_out(o, q);
        nt_step_end();
        for (int k = 0; k < B; k++) {
            const int d = c[k].kind == 0;
            const float *H = q + (4 * k + 2) * S3;
            a[d][4] += l / B, a[d][3] += 1. / B;
            for (int64_t j = 0; j < S3; j++) {
                if (c[k].w[j] < 200 || (!d && c[k].z[j] < 128)) continue;
                const uint8_t t = c[k].t[S3 + j];
                if (t > 127 || t < 26) cv[d][t < 26][H[j] >= 1 ? 19 : H[j] > 0 ? (int)(H[j] * 20) : 0]++;
                if (t > 127) { a[d][0]++, a[d][1] += H[j] > .3f; for (int e = 0; e < 4; e++) if (c[k].kind == 1 << e) kd[e][0]++, kd[e][1] += H[j] > .3f; }
                else if (t < 26) a[d][2] += H[j] > .3f;
            }
        }
    }
    printf("judge %lld: damaged: H found %.3f, H where none was %.3f of it; as it is: %.3f, %.3f\n", (long long)s, a[0][1] / fmax(a[0][0], 1), a[0][2] / fmax(a[0][0], 1), a[1][1] / fmax(a[1][0], 1), a[1][2] / fmax(a[1][0], 1));
    printf("  found where one thing alone is wrong: crumpled %.3f, cracked %.3f, crumbled %.3f, faint %.3f\n", kd[0][1] / fmax(kd[0][0], 1), kd[1][1] / fmax(kd[1][0], 1), kd[2][1] / fmax(kd[2][0], 1), kd[3][1] / fmax(kd[3][0], 1)), fflush(stdout);
    for (int d = 0; d < 2; d++) {
        double f = 0, g = 0;
        printf("  %s, at .95 .90 ..: found/added", d ? "as it is" : "damaged");
        for (int i = 19; i >= 1; i--) f += cv[d][0][i], g += cv[d][1][i], printf(" %.3f/%.3f", f / fmax(a[d][0], 1), g / fmax(a[d][0], 1));
        printf("\n");
    }
    fflush(stdout);
    if (lf) fprintf(lf, "judge\t%lld\t%.4f\t%.4f\t%.4f\t%.4f\n", (long long)s, a[0][1] / fmax(a[0][0], 1), a[0][2] / fmax(a[0][0], 1), a[1][1] / fmax(a[1][0], 1), a[1][2] / fmax(a[1][0], 1)), fflush(lf);
    for (int i = 0; i < B; i++) free(c[i].u), free(c[i].t), free(c[i].w), free(c[i].z);
    free(c), free(p), free(q);
}
static int cmd_train(int argc, char **v)
{
    int64_t steps = 20000, save = 2000, val = 1000;
    double lr = 5e-5;
    int B = 2, nw = 6;
    for (int i = 5; i + 1 < argc; i += 2) {
        const char *k = v[i], *x = v[i + 1];
        if (!strcmp(k, "--steps")) steps = atoll(x);
        else if (!strcmp(k, "--lr")) lr = atof(x);
        else if (!strcmp(k, "--batch")) B = atoi(x);
        else if (!strcmp(k, "--clean")) CLEAN = atof(x);
        else if (!strcmp(k, "--sheet")) SHEET = atof(x);
        else if (!strcmp(k, "--turn")) TURN = atoi(x) != 0;
        else if (!strcmp(k, "--save")) save = atoll(x);
        else if (!strcmp(k, "--val")) val = atoll(x);
        else if (!strcmp(k, "--threads")) nw = atoi(x);
        else if (!strcmp(k, "--seed")) SEED = (uint64_t)atoll(x);
        else die("option", k);
    }
    if (B < 1 || B > 16 || val < 1 || save < 1) die("--batch 1 .. 16, --val and --save from 1", nullptr);
    read_boxes(v[3]);
    if (!NBX[0]) die("no boxes in", v[3]);
    mkdir(v[4], 0755);
    char p[1200], tmp[1210];
    NCQ = 2 * B + 2 * nw, CQ = xm(sizeof *CQ * (size_t)NCQ);
    for (int i = 0; i < NCQ; i++) CQ[i] = mk(), atomic_store(&CQ[i].full, 0);
    { crop c = mk(), *q[16]; mkcrop(&c, &BX[0][0], 1, 1, 1); for (int i = 0; i < B; i++) q[i] = &c; float l; nt_step_begin(); nt_out(closs(q, B, nullptr), &l); load(v[2]); nt_step_end(); nt_sync(); printf("fibre train: %d boxes, %d to judge on; the net's own loss on a clean crop %.4f\n", NBX[0], NBX[1], (double)l); }
    nt P[NPAR], g[NPAR];
    int n = 0;
    for (int i = 0; i < NREG; i++) if (strncmp(REG[i].name, "direction", 9) && strncmp(REG[i].name, "centre", 6)) P[n++] = REG[i].p;   /* the tracer reads V and H only */
    nt_opt opt = {0};
    nt_opt_init(&opt, NT_ADAMW, n, P), opt.wd = 0;
    struct stat sb;
    int64_t s0 = 0;
    snprintf(p, sizeof p, "%s/last.nwc", v[4]);
    if (!stat(p, &sb)) { if (nt_load_opt(p, &opt)) die("cannot load", p); s0 = opt.t; }
    snprintf(tmp, sizeof tmp, "%s/train.tsv", v[4]);
    FILE *lf = fopen(tmp, "a");
    if (!lf) die("cannot write", tmp);
    if (NBX[1]) judge(s0, B, lf);
    if (steps <= s0) return fclose(lf) != 0;   /* --steps 0: only judged */
    atomic_store(&NEXT, s0 * B), atomic_store(&DONE, s0 * B);
    for (int i = 0; i < nw; i++) { pthread_t t; pthread_create(&t, nullptr, maker, nullptr), pthread_detach(t); }
    double av = 0, tl = secs(), tw = 0;
    for (int64_t s = s0; s < steps; s++) {
        crop *c[16];
        const double t0 = secs(), k = s < 200 ? (double)(s + 1) / 200 : .02 + .98 * .5 * (1 + cos(M_PI * (double)(s - 200) / fmax((double)steps - 200, 1)));
        for (int i = 0; i < B; i++) { c[i] = &CQ[(s * B + i) % NCQ]; while (!atomic_load(&c[i]->full)) usleep(200); }
        tw += secs() - t0, opt.lr = lr * k;
        float l = 0, gn = 0;
        nt_step_begin();
        nt L = closs(c, B, nullptr), s2 = nt_const(0);
        nt_grad(L, n, P, g);
        for (int i = 0; i < n; i++) if (g[i]) s2 = nt_add(s2, nt_sum_all(nt_square(g[i])));
        nt sc = nt_min(nt_const(1), nt_rsqrt(nt_adds(s2, 1e-12)));   /* the gradient's norm held to 1 */
        for (int i = 0; i < n; i++) if (g[i]) g[i] = nt_mul(g[i], sc);
        nt_opt_step(&opt, g), nt_out(L, &l), nt_out(s2, &gn), nt_step_end(), nt_sync();
        if (!isfinite(l + gn)) die("the loss is not a number", nullptr);
        for (int i = 0; i < B; i++) atomic_store(&c[i]->full, 0);
        atomic_fetch_add(&DONE, B), av += l;
        if (s == s0) { const nt_mem_info mi = nt_mem_last(); printf("fibre train: %d tensors, arena %.2f GB; the first step %.1f s\n", n, (double)mi.arena / 1e9, secs() - t0), tl = secs(), tw = 0; }
        fprintf(lf, "%lld\t%.5f\t%.3f\n", (long long)s + 1, (double)l, sqrt((double)gn));
        if ((s + 1) % 50 == 0) printf("step %lld loss %.4f | %.3f s a step (waits %.3f)\n", (long long)s + 1, av / 50, (secs() - tl) / 50, tw / 50), fflush(stdout), fflush(lf), av = 0, tw = 0, tl = secs();
        if ((s + 1) % save == 0 || s + 1 == steps) {
            snprintf(tmp, sizeof tmp, "%s/w-%06lld.nwc", v[4], (long long)s + 1);
            if (nt_save(tmp)) die("cannot write", tmp);
            snprintf(tmp, sizeof tmp, "%s.tmp", p);
            if (nt_save_opt(tmp, &opt) || rename(tmp, p)) die("cannot write", p);
        }
        if (NBX[1] && ((s + 1) % val == 0 || s + 1 == steps)) { const double a = secs(); judge(s + 1, B, lf), tl += secs() - a; }
    }
    return fclose(lf) != 0;
}
int main(int argc, char **argv)
{
    if (argc == 4 && !strcmp(argv[1], "ref")) return cmd_ref(argv);
    if ((argc == 8 || (argc == 9 && !strcmp(argv[8], "vh"))) && !strcmp(argv[1], "run")) return cmd_run(argc, argv);
    if (argc == 7 && !strcmp(argv[1], "many")) return cmd_many(argv);
    if (argc >= 5 && !strcmp(argv[1], "train")) return cmd_train(argc, argv);
    if ((argc == 4 || argc == 5) && !strcmp(argv[1], "damage")) return cmd_damage(argc, argv);
    return fprintf(stderr, "usage: fibre ref CKPT DIR | fibre run CKPT CT.u8 NZ NY NX OUT.u8 [vh] | fibre train CKPT LIST OUTDIR [..] | fibre damage LIST OUTDIR [N] (the head of src/fibre.c)\n"), 2;
}
