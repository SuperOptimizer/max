/* infer: a scan in, its 3D ink out, on the scan's own grid.

     infer CKPT VOLUME OUT --um UM [--box z,y,x,d,h,w] [--p P (256)] [--t T (192)] [--workers W (8)] [--floor F (0)] [--list FILE] [--net24 W/D/U[/N,W]] [--out 9.6|4.8|2.4] [--fine ZARR/0] [--q 2] [--holes 1] [--raw DIR] [--blend D [--mean p|l] [--windows mid|FILE]] [--at FILE] [--edge 1] [--turn 0|1|2]

   OUT is a zarr (u8) of VOLUME's shape: round(255 p(ink)); 0 where the scan is 0. --q Q: how it lies on disk (src/inkzarr.h): in volcomp at quality Q, 2 without it: 6 to 10 times smaller than plain. --q 0, or T no multiple of 128: v2, zstd, without loss. Its chunks are T^3 voxels, and each comes from ONE
   crop of P^3 at 9.6 um centred on it (at the volume's ends moved inwards, as in training: a crop half outside is nothing the net has seen), of
   which the outer part is thrown away; the footprint that a crop reads is (P - 1) 9.6 um + 1 scan voxel a side (P 256: < 2.5 mm).
   --edge 1: T up to the whole window, so windows lie side by side and nothing is thrown away: the fewest windows, and seams.
   --turn 1|2: a test, not for renders: every window is given to the net with its first axis exchanged with its second (1) or third (2), the answer brought back: does a net that was taught only with crops turned about the scroll's axis read otherwise lying papyrus as well?
   --at FILE: with --raw alone, windows where the file says, a line z y x each: the place of their first cell's centre in the scan's voxels (brought inside the volume as every window is); OUT is not written.
   --blend D: windows of P^3 every D scan voxels instead, and each voxel the weighted mean of what all windows over it say (--mean l: of their logits). A window reads its own crop and nothing else; the prize allows "simple blending of
   overlapping predictions from adjacent crops during inference (e.g. averaging or weighted tiling)". A window's weight: along each axis 0 within 8 cells of its rim, rising to 1 over the next 48, the three multiplied; no rim where the
   volume itself ends. Nothing is compared between windows, no window is levelled to another. Windows at D = T lie where they lie without --blend.
   --windows FILE: with --blend, only the windows FILE names, a line z y x each: window n is the one whose middle D voxels begin at voxel n D. --windows mid: only those whose middle D voxels hold a voxel of a chunk of --list (a
   surface's chunks): every voxel asked for then lies in some window's middle, with (P 9.6 um - D)/2 to that window's rim, and windows that touch the chunks with their outer part alone are not run. A voxel's mean is over the windows
   that were run; one that none speaks for is 0. Without --list, mid leaves out the windows whose middle holds no scan at all (8 % of a whole scroll's). Where every window over a chunk is run, its bytes are those of --blend alone. With FILE and no --list, the chunks that a named window touches are written, and no others.
   The CT is the only input. The crop is standardised by its own voxels > 0, as in training. Chunks that OUT holds are left alone (a run
   goes on where it stopped); all-zero ones are not run but written, so that a chunk that is missing was not predicted.
   The weights are the checkpoint's running average.
   --net24 W/D/U: a checkpoint of the 2.4 um net with these levels (as train's option); the crop at 9.6 um is brought to 2.4 um on the card. --out: the grid it answers on (first24: 2.4); what is written is
   the mean probability of a cell of 9.6 um.
   --pool max: the largest probability of the 4^3 small cells instead of the mean (ink one voxel thin keeps its strength; so does noise). --cells 4.8: OUT on a grid twice as fine as VOLUME's, 2^3 small cells each: for --fine scans with T = P, no --blend.
   --fine ZARR/0: VOLUME is level 2 of this scan, whose voxels are of 2.4 um: the crop is read from it as it is. The greys' mean and deviation are still those of the 9.6 um crop.
   --holes 1: as the trainer's: single zeros of the scan are dark papyrus or air (the output there stays 0).
   --raw DIR: every window's whole answer besides, its outer part too: DIR/z.y.x.u8, P^3 cells, 128 + 16 logits (0: no scan), and a line of DIR/windows.tsv: the chunk, the window's corner in scan voxels, the greys' mean and
   deviation, its share without scan and of greys to 56 (tools/ph2/winlevel.py lays neighbours side by side).
   --box: only the chunks that touch it. --floor F: values under F are written as 0 (13: p < .05; halves the size). --list: only the chunks in FILE, a line each: z y x, in chunks
   (tools/surfink.py writes one: those a surface passes through). */
#include <pthread.h>
#include <stdio.h>
#include <sys/stat.h>
#include <time.h>
#include <zstd.h>
#include "inkzarr.h"
#include "net24.h"
#include "nt_data.h"
#include "crop.h"

static int HOLES;   /* --holes */
typedef struct { uint8_t *ct, *fi; float *lg, gain, off; int st; } job;   /* st: 0 being read, 1 to run, 3 on the card, 2 run */
static pthread_mutex_t MU = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t CV = PTHREAD_COND_INITIALIZER;
static nt_arr *A, *FI;
static const char *OUT, *RAW;   /* RAW: --raw */
static int64_t N[3], P = 256, T = 192, B[6], c0[3], c1[3], NEXT, NC, NRUN, NAIR, NOUT;
static double S;
static int LEFT, FLOOR, LOGIT, EDGE, TURN;
static int64_t D;   /* --blend */
static double (*PL)[3];   /* --at */
static int64_t (*LIST)[3];
static job *J;

static _Noreturn void die(const char *m, const char *a) { fprintf(stderr, "infer: %s %s\n", m, a ? a : ""); exit(1); }
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (double)t.tv_sec + (double)t.tv_nsec * 1e-9; }
/* where the time goes: 0 the card waits for a window, 1 the net; and over all loaders together: 2 the 9.6 um window read and brought to scale, 3 its 2.4 um voxels read, 4 waiting for the card, 5 packing and writing */
static double TM[6];
static void spent(int k, double t) { pthread_mutex_lock(&MU), TM[k] += t, pthread_mutex_unlock(&MU); }
static void clocks(int64_t n, double t)   /* after n windows and t seconds; MU held */
{
    const double k = 1e3 / (double)n;
    fprintf(stderr, "infer: %lld crops, %.0f ms each; card: waits %.0f, net %.0f; a loader: scan %.0f, fine scan %.0f, waits %.0f, writes %.0f\n", (long long)n, t * k, TM[0] * k, TM[1] * k, TM[2] * k, TM[3] * k, TM[4] * k, TM[5] * k);
}
static iz FORM; static double Q = 2;   /* how OUT lies on disk */
static void place(const int64_t c[3], char *path, size_t n)   /* chunk c's file, and the directories to it */
{
    const char *s = FORM.vc ? "c/" : "";
    snprintf(path, n, "%s/%s%lld", OUT, s, (long long)c[0]), mkdir(path, 0777);
    snprintf(path, n, "%s/%s%lld/%lld", OUT, s, (long long)c[0], (long long)c[1]), mkdir(path, 0777);
    iz_path(&FORM, OUT, c[0], c[1], c[2], path, n);
}
static void put(const char *path, const uint8_t *u)
{
    const double t = now();
    const size_t n = (size_t)(T * T * T) * (N24_48 ? 8 : 1), cap = ZSTD_compressBound(n);
    size_t k = 0;
    void *z = FORM.vc ? iz_pack(u, FORM.t, (float)Q, &k) : malloc(cap);
    if (!z) die("cannot pack", path);
    if (!FORM.vc) k = ZSTD_compress(z, cap, u, n, 3);
    char tmp[1200];
    snprintf(tmp, sizeof tmp, "%s.tmp", path);
    FILE *f = ZSTD_isError(k) ? nullptr : fopen(tmp, "wb");
    if (!f || fwrite(z, 1, k, f) != k || fclose(f) || rename(tmp, path)) die("cannot write", path);
    free(z), spent(5, now() - t);
}
static void take(job *j, const double o[3], const char *path, int64_t hist[256], double *mu, double *sd)   /* the window at o, read and brought to 9.6 um */
{
    static const int id[3] = {0, 1, 2};
    int64_t lo[3], m[3];
    double t = now();
    uint8_t *src = malloc((size_t)crop_box(o, S, P, N, lo, m) + 1);
    if (nt_arr_read(A, (int64_t[]){lo[0], lo[1], lo[2], m[0], m[1], m[2]}, NT_D_U8, src)) die(nt_data_error(), path);
    if (HOLES) (void)crop_holes(src, m);
    crop_resample(src, nullptr, lo, m, o, S, id, 0, P, j->ct, nullptr, hist);
    free(src), spent(2, now() - t), t = now();
    if (FI) {
        const int64_t F = 4 * P;
        for (int a = 0; a < 3; a++) if (o[a] != floor(o[a])) die("--fine: a crop off the voxels of level 2", nullptr);
        if (nt_arr_read(FI, (int64_t[]){4 * (int64_t)o[0], 4 * (int64_t)o[1], 4 * (int64_t)o[2], F, F, F}, NT_D_U8, j->fi)) die(nt_data_error(), path);
        spent(3, now() - t);
    }
    crop_stats(hist, mu, sd), j->gain = (float)(1 / *sd), j->off = (float)(-*mu / *sd);
}
static void swapped(void *v, size_t w)   /* --turn: a window of P^3 values of w bytes, its first axis and axis TURN exchanged */
{
    const size_t p = (size_t)P, n = p * p * p * w;
    uint8_t *b = malloc(n), *a = v;
    if (!b) die("no memory", nullptr);
    for (size_t z = 0; z < p; z++) for (size_t y = 0; y < p; y++) {
        if (TURN == 1) memcpy(b + (y * p + z) * p * w, a + (z * p + y) * p * w, p * w);
        else for (size_t x = 0; x < p; x++) memcpy(b + ((x * p + y) * p + z) * w, a + ((z * p + y) * p + x) * w, w);
    }
    memcpy(a, b, n), free(b);
}
static void ask(job *j)   /* the net's answer into j->lg, by the main thread */
{
    if (TURN) swapped(j->ct, sizeof *j->ct);
    const double t = now();
    pthread_mutex_lock(&MU);
    j->st = 1, NRUN++, pthread_cond_broadcast(&CV);
    while (j->st != 2) pthread_cond_wait(&CV, &MU);
    j->st = 0, TM[4] += now() - t;
    pthread_mutex_unlock(&MU);
    if (TURN) swapped(j->ct, sizeof *j->ct), swapped(j->lg, sizeof *j->lg);
}
static void raw(const int64_t c[3], const job *j, const double o[3], double mu, double sd, const int64_t hist[256])   /* --raw */
{
    char rp[1200];
    snprintf(rp, sizeof rp, "%s/%lld.%lld.%lld.u8", RAW, (long long)c[0], (long long)c[1], (long long)c[2]);
    uint8_t *r = malloc((size_t)(P * P * P));
    int64_t air = 0;
    for (int64_t k = 0; k < P * P * P; k++) r[k] = j->ct[k] ? (uint8_t)fmin(fmax(128.5 + 16 * (double)j->lg[k], 1), 255) : 0, air += j->ct[k] && j->ct[k] <= 56;
    FILE *f = fopen(rp, "wb");
    if (!f || fwrite(r, 1, (size_t)(P * P * P), f) != (size_t)(P * P * P) || fclose(f)) die("cannot write", rp);
    free(r), snprintf(rp, sizeof rp, "%s/windows.tsv", RAW);
    pthread_mutex_lock(&MU);
    if (!(f = fopen(rp, "a"))) die("cannot write", rp);
    fprintf(f, "%lld\t%lld\t%lld\t%.2f\t%.2f\t%.2f\t%.3f\t%.3f\t%.4f\t%.4f\n", (long long)c[0], (long long)c[1], (long long)c[2], o[0], o[1], o[2], mu, sd, (double)hist[0] / (double)(P * P * P), (double)air / (double)(P * P * P));
    fclose(f), pthread_mutex_unlock(&MU);
}
/* --blend. Along an axis: the windows' first voxels, whether an end of theirs is no rim, and at each voxel the sum of their weights (the windows are a lattice, so the sum over all windows over a voxel is the product of the three) */
enum { RIM = 8, RAMP = 48 };
static double *WO[3];
static uint8_t *WE[3];
static float *SW[3];
static int64_t NW[3];
typedef struct { int64_t c[3]; int left, part; float *sum, *den, *miss; pthread_mutex_t mu; } chunk;   /* part: some window over it is not run, so the weights are summed in den; miss: the weights of windows left out as they were read (MID) */
static chunk *CK;
static int64_t NCK, (*WL)[3], NWL;
static const char *WF;   /* --windows */
static int MID;   /* --windows mid without --list: a window whose middle holds no scan is left out when it has been read */
static int64_t *WI[3];  /* the place in WO of the window whose middle begins at n D */
static uint8_t *SEL;    /* the windows to run; nullptr: all */
static int32_t *AT;   /* a chunk's place in CK by c - c0; -1: not asked for, or there already */
static float weight(int a, int64_t n, int64_t v)
{
    const double x = ((double)v - WO[a][n]) / S;
    if (x < 0 || x > (double)(P - 1)) return 0;
    const double lo = WE[a][n] & 1 ? RIM + RAMP : x + .5, hi = WE[a][n] & 2 ? RIM + RAMP : (double)P - .5 - x;
    return (float)fmin(fmax((fmin(lo, hi) - RIM) / RAMP, 0), 1);
}
static void touched(const int64_t w[3], int64_t lo[3], int64_t hi[3])   /* the chunks window w has a weight in: [lo, hi) */
{
    for (int a = 0; a < 3; a++) {
        int64_t p = (int64_t)fmax(ceil(WO[a][w[a]]), 0), q = (int64_t)fmin(floor(WO[a][w[a]] + S * (double)(P - 1)), (double)N[a] - 1);
        while (p < q && weight(a, w[a], p) <= 0) p++;
        while (q > p && weight(a, w[a], q) <= 0) q--;
        lo[a] = p / T, hi[a] = q / T + 1;
        lo[a] = lo[a] < c0[a] ? c0[a] : lo[a], hi[a] = hi[a] > c1[a] ? c1[a] : hi[a];
    }
}
static int32_t *at(int64_t z, int64_t y, int64_t x) { return &AT[((z - c0[0]) * (c1[1] - c0[1]) + y - c0[1]) * (c1[2] - c0[2]) + x - c0[2]]; }
static void pick(void)   /* --windows */
{
    SEL = calloc((size_t)(NW[0] * NW[1] * NW[2]), 1);
#define PICK(z, y, x) SEL[(WI[0][z] * NW[1] + WI[1][y]) * NW[2] + WI[2][x]] = 1
    if (!strcmp(WF, "mid")) {
        for (int64_t i = 0; i < NCK; i++) {
            int64_t lo[3], hi[3];
            for (int a = 0; a < 3; a++) lo[a] = CK[i].c[a] * T / D, hi[a] = ((CK[i].c[a] + 1) * T < N[a] ? (CK[i].c[a] + 1) * T : N[a]) - 1, hi[a] /= D;
            for (int64_t z = lo[0]; z <= hi[0]; z++) for (int64_t y = lo[1]; y <= hi[1]; y++) for (int64_t x = lo[2]; x <= hi[2]; x++) PICK(z, y, x);
        }
        return;
    }
    FILE *g = fopen(WF, "r");
    if (!g) die("cannot read", WF);
    for (long long z, y, x; fscanf(g, "%lld %lld %lld", &z, &y, &x) == 3;) {
        if (z < 0 || y < 0 || x < 0 || z * D >= N[0] || y * D >= N[1] || x * D >= N[2]) die("--windows: a window outside the volume", nullptr);
        PICK(z, y, x);
    }
    if (!feof(g)) die("--windows: not three numbers a line", WF);
    fclose(g);
}
static void lay(void)   /* the windows' places, the chunks that are missing, the windows they need */
{
    for (int a = 0; a < 3; a++) {
        const int64_t n = (N[a] + D - 1) / D;
        const double e = S * (double)(P - 1), top = (double)N[a] - 2 - e;
        WO[a] = malloc(sizeof(double) * (size_t)n), WE[a] = malloc((size_t)n), SW[a] = calloc((size_t)N[a], sizeof(float)), WI[a] = malloc(sizeof(int64_t) * (size_t)n), NW[a] = 0;
        for (int64_t i = 0; i < n; i++) {
            double o = (double)(i * D) + .5 * (double)(D - 1) - .5 * e;
            uint8_t end = 0;
            if (o >= top) o = top, end |= 2;
            if (o <= 0) o = 0, end |= 1;
            if (NW[a] && WO[a][NW[a] - 1] == o) { WE[a][NW[a] - 1] |= end, WI[a][i] = NW[a] - 1; continue; }
            WI[a][i] = NW[a], WE[a][NW[a]] = end, WO[a][NW[a]++] = o;
        }
        for (int64_t i = 0; i < NW[a]; i++) for (int64_t v = (int64_t)fmax(ceil(WO[a][i]), 0); v < N[a] && (double)v <= WO[a][i] + e; v++) SW[a][v] += weight(a, i, v);
        if (WE[a][NW[a] - 1] & 2) for (int64_t v = N[a] - 1; v >= 0 && SW[a][v] <= 0; v--) SW[a][v] = 1;   /* (the last voxel or two, past the last window's cells: they take its last cell's answer) */
    }
    const int64_t nb = (c1[0] - c0[0]) * (c1[1] - c0[1]) * (c1[2] - c0[2]);
    AT = malloc(sizeof *AT * (size_t)nb), CK = malloc(sizeof *CK * (size_t)NC);
    for (int64_t i = 0; i < nb; i++) AT[i] = -1;
    for (int64_t i = 0; i < NC; i++) {
        const int64_t ny = c1[1] - c0[1], nx = c1[2] - c0[2], c[3] = {LIST ? LIST[i][0] : c0[0] + i / (ny * nx), LIST ? LIST[i][1] : c0[1] + i / nx % ny, LIST ? LIST[i][2] : c0[2] + i % nx};
        char path[1100];
        struct stat sb;
        for (int a = 0; a < 3; a++) if (c[a] < c0[a] || c[a] >= c1[a]) die("--blend: a chunk of --list outside --box", nullptr);
        iz_path(&FORM, OUT, c[0], c[1], c[2], path, sizeof path);
        if (*at(c[0], c[1], c[2]) >= 0 || !stat(path, &sb)) continue;
        chunk *k = &CK[NCK];
        *k = (chunk){.c = {c[0], c[1], c[2]}}, pthread_mutex_init(&k->mu, nullptr), *at(c[0], c[1], c[2]) = (int32_t)NCK++;
    }
    if (WF && !MID) pick();
    for (int e = 0; e < 2; e++) {
        NWL = 0;
        for (int64_t z = 0; z < NW[0]; z++) for (int64_t y = 0; y < NW[1]; y++) for (int64_t x = 0; x < NW[2]; x++) {
            int64_t lo[3], hi[3], n = 0;
            const int off = SEL && !SEL[(z * NW[1] + y) * NW[2] + x];
            touched((int64_t[]){z, y, x}, lo, hi);
            for (int64_t i = lo[0]; i < hi[0]; i++) for (int64_t j = lo[1]; j < hi[1]; j++) for (int64_t k = lo[2]; k < hi[2]; k++) if (*at(i, j, k) >= 0) {
                if (off) CK[*at(i, j, k)].part = 1;
                else n++, CK[*at(i, j, k)].left += e;
            }
            if (n && e) WL[NWL][0] = z, WL[NWL][1] = y, WL[NWL][2] = x;
            NWL += n > 0;
        }
        if (!e) WL = malloc(sizeof *WL * (size_t)(NWL + 1));
    }
    int64_t none = 0;
    for (int64_t i = 0; i < NCK; i++) none += !CK[i].left;
    if (none && LIST) fprintf(stderr, "infer: %lld chunks of --list have no window and are not written\n", (long long)none);
}
static void whole(chunk *k, uint8_t *scan, uint8_t *u)   /* every window over chunk k has spoken */
{
    char path[1100];
    int64_t any = 0;
    place(k->c, path, sizeof path);
    if (nt_arr_read(A, (int64_t[]){k->c[0] * T, k->c[1] * T, k->c[2] * T, T, T, T}, NT_D_U8, scan)) die(nt_data_error(), path);
    memset(u, 0, (size_t)(T * T * T));
    for (int64_t z = 0, q = 0; z < T; z++) for (int64_t y = 0; y < T; y++) for (int64_t x = 0; x < T; x++, q++) {
        if (!scan[q]) continue;
        const float w = !k->part ? SW[0][k->c[0] * T + z] * SW[1][k->c[1] * T + y] * SW[2][k->c[2] * T + x] - (k->miss ? k->miss[q] : 0) : k->den ? k->den[q] : 0;
        if (w <= (k->miss ? 1e-5f : 0)) continue;   /* (no window that was run speaks for it) */
        const float v = k->sum ? k->sum[q] / w : LOGIT ? -99.f : 0;
        any++, u[q] = (uint8_t)(255 * (LOGIT ? 1 / (1 + expf(-v)) : v) + .5f);
        if (u[q] < FLOOR) u[q] = 0;
    }
    free(k->sum), free(k->den), free(k->miss), k->sum = k->den = k->miss = nullptr, put(path, u);
    if (!any) pthread_mutex_lock(&MU), NAIR++, pthread_mutex_unlock(&MU);
}
static int middle(const uint8_t *ct, const double o[3], const int64_t n[3])   /* does the middle of window n (its own D voxels, a cell more a side) hold scan? */
{
    int64_t a[3], b[3];
    for (int d = 0; d < 3; d++) {
        /* (at the volume's ends one window stands for several middles: from the first of them to the last) */
        int64_t i = 0, e = (N[d] + D - 1) / D - 1;
        while (WI[d][i] != n[d]) i++;
        while (WI[d][e] != n[d]) e--;
        a[d] = (int64_t)fmax(floor(((double)(i * D) - o[d]) / S) - 1, 0), b[d] = (int64_t)fmin(ceil(((double)((e + 1) * D) - o[d]) / S) + 1, (double)P);
    }
    for (int64_t z = a[0]; z < b[0]; z++) for (int64_t y = a[1]; y < b[1]; y++) for (int64_t x = a[2]; x < b[2]; x++) if (ct[(z * P + y) * P + x]) return 1;
    return 0;
}
static void *blender(void *v)
{
    job *j = v;
    uint8_t *scan = malloc((size_t)(T * T * T)), *u = malloc((size_t)(T * T * T));
    float *t = malloc(sizeof(float) * (size_t)(T * T * T));
    for (;;) {
        pthread_mutex_lock(&MU);
        const int64_t i = NEXT < NWL ? NEXT++ : -1;
        if (i < 0) { LEFT--, pthread_cond_broadcast(&CV), pthread_mutex_unlock(&MU); break; }
        pthread_mutex_unlock(&MU);
        const int64_t *n = WL[i];
        const double o[3] = {WO[0][n[0]], WO[1][n[1]], WO[2][n[2]]};
        double mu, sd;
        int64_t hist[256], lo[3], hi[3];
        char nm[64];
        snprintf(nm, sizeof nm, "window %lld %lld %lld", (long long)n[0], (long long)n[1], (long long)n[2]);
        take(j, o, nm, hist, &mu, &sd);
        const int any = hist[0] < P * P * P, some = any && (!MID || middle(j->ct, o, n));
        if (some) ask(j);
        else if (any) pthread_mutex_lock(&MU), NOUT++, pthread_mutex_unlock(&MU);
        touched(n, lo, hi);
        for (int64_t cz = lo[0]; cz < hi[0]; cz++) for (int64_t cy = lo[1]; cy < hi[1]; cy++) for (int64_t cx = lo[2]; cx < hi[2]; cx++) {
            const int64_t c[3] = {cz, cy, cx}, id = *at(cz, cy, cx);
            if (id < 0) continue;
            chunk *k = &CK[id];
            int64_t g[3][512], b[3][2];
            float w[3][512], h[3][512];
            for (int a = 0; a < 3; a++) {
                b[a][0] = T, b[a][1] = 0;
                for (int64_t q = 0; q < T; q++) {
                    const int64_t vx = c[a] * T + q;
                    const double x = fmin(fmax(((double)vx - o[a]) / S, 0), (double)P - 1.000001), f = floor(x);
                    g[a][q] = (int64_t)f, w[a][q] = (float)(x - f), h[a][q] = vx < N[a] ? weight(a, n[a], vx) : 0;
                    if (vx < N[a] && h[a][q] <= 0 && WE[a][n[a]] & 2 && (double)vx > o[a] + S * (double)(P - 1)) h[a][q] = 1;
                    if (h[a][q] > 0) b[a][0] = q < b[a][0] ? q : b[a][0], b[a][1] = q + 1;
                }
            }
            if (some) for (int64_t z = b[0][0]; z < b[0][1]; z++) for (int64_t y = b[1][0]; y < b[1][1]; y++) {
                const float *e = j->lg + (g[0][z] * P + g[1][y]) * P, fz = w[0][z], fy = w[1][y], hh = h[0][z] * h[1][y];
                float *tt = t + (z * T + y) * T;
                for (int64_t x = b[2][0]; x < b[2][1]; x++) {
                    const float *l = e + g[2][x], fx = w[2][x];
#define LB(d) (l[d] + (l[(d) + 1] - l[d]) * fx)
                    const float a0 = LB(0) + (LB(P) - LB(0)) * fy, a1 = LB(P * P) + (LB(P * P + P) - LB(P * P)) * fy, y1 = a0 + (a1 - a0) * fz;
                    tt[x] = hh * h[2][x] * (LOGIT ? y1 : 1 / (1 + expf(-y1)));
                }
            }
            pthread_mutex_lock(&k->mu);
            if (some && !k->sum) k->sum = calloc((size_t)(T * T * T), sizeof(float));
            if (some && k->part) {
                if (!k->den) k->den = calloc((size_t)(T * T * T), sizeof(float));
                for (int64_t z = b[0][0]; z < b[0][1]; z++) for (int64_t y = b[1][0]; y < b[1][1]; y++) for (int64_t x = b[2][0], q = (z * T + y) * T; x < b[2][1]; x++) k->den[q + x] += h[0][z] * h[1][y] * h[2][x];
            }
            if (some) for (int64_t z = b[0][0]; z < b[0][1]; z++) for (int64_t y = b[1][0]; y < b[1][1]; y++) for (int64_t x = b[2][0], q = (z * T + y) * T; x < b[2][1]; x++) k->sum[q + x] += t[q + x];
            if (any && !some) {
                if (!k->miss) k->miss = calloc((size_t)(T * T * T), sizeof(float));
                for (int64_t z = b[0][0]; z < b[0][1]; z++) for (int64_t y = b[1][0]; y < b[1][1]; y++) for (int64_t x = b[2][0], q = (z * T + y) * T; x < b[2][1]; x++) k->miss[q + x] += h[0][z] * h[1][y] * h[2][x];
            }
            const int left = --k->left;
            pthread_mutex_unlock(&k->mu);
            if (!left) whole(k, scan, u);
        }
    }
    free(scan), free(u), free(t);
    return nullptr;
}
static void *worker(void *v)
{
    job *j = v;
    const int64_t V = T * T * T;
    uint8_t *scan = malloc((size_t)V), *u = malloc((size_t)V * (N24_48 ? 8 : 1));
    for (;;) {
        pthread_mutex_lock(&MU);
        const int64_t i = NEXT < NC ? NEXT++ : -1;
        if (i < 0) { LEFT--, pthread_cond_broadcast(&CV), pthread_mutex_unlock(&MU); break; }
        pthread_mutex_unlock(&MU);
        const int64_t ny = c1[1] - c0[1], nx = c1[2] - c0[2], c[3] = {LIST ? LIST[i][0] : c0[0] + i / (ny * nx), LIST ? LIST[i][1] : c0[1] + i / nx % ny, LIST ? LIST[i][2] : c0[2] + i % nx};
        char path[1100];
        struct stat sb;
        if (PL) {
            double mu, sd;
            int64_t hist[256];
            snprintf(path, sizeof path, "window %lld", (long long)i), take(j, PL[i], path, hist, &mu, &sd), ask(j), raw((int64_t[]){i, 0, 0}, j, PL[i], mu, sd, hist);
            continue;
        }
        place(c, path, sizeof path);
        if (!stat(path, &sb)) continue;
        int64_t any = 0;
        if (nt_arr_read(A, (int64_t[]){c[0] * T, c[1] * T, c[2] * T, T, T, T}, NT_D_U8, scan)) die(nt_data_error(), path);
        for (int64_t k = 0; k < V; k++) any |= scan[k];
        memset(u, 0, (size_t)V * (N24_48 ? 8 : 1));
        if (any) {
            double o[3], mu, sd;
            int64_t hist[256];
            for (int a = 0; a < 3; a++) {
                const double e = S * (double)(P - 1);
                o[a] = (double)(c[a] * T) + .5 * (double)(T - 1) - .5 * e;
                if (o[a] > (double)N[a] - 2 - e) o[a] = (double)N[a] - 2 - e;
                if (o[a] < 0) o[a] = 0;
            }
            take(j, o, path, hist, &mu, &sd);
            ask(j);
            if (RAW) raw(c, j, o, mu, sd, hist);
            if (N24_48) {   /* as they are: S is 1 */
                int64_t d[3]; for (int a = 0; a < 3; a++) d[a] = c[a] * T - (int64_t)o[a];
                for (int64_t z = 0, q = 0; z < T; z++) for (int64_t y = 0; y < T; y++) for (int64_t x = 0; x < T; x++, q++) {
                    if (!scan[q] || z + d[0] >= P || y + d[1] >= P || x + d[2] >= P) continue;
                    for (int b = 0; b < 8; b++) { const uint8_t v = (uint8_t)(255 / (1 + expf(-j->lg[(((int64_t)b * P + z + d[0]) * P + y + d[1]) * P + x + d[2]])) + .5f); u[((2 * z + (b >> 2)) * 2 * T + 2 * y + (b >> 1 & 1)) * 2 * T + 2 * x + (b & 1)] = v < FLOOR ? 0 : v; }
                }
                put(path, u);
                continue;
            }
            /* back onto the scan's grid: the logits, trilinear */
            int64_t g[3][512];
            float w[3][512];
            for (int a = 0; a < 3; a++)
                for (int64_t k = 0; k < T; k++) {
                    const double x = fmin(fmax(((double)(c[a] * T + k) - o[a]) / S, 0), (double)P - 1.000001), f = floor(x);
                    g[a][k] = (int64_t)f, w[a][k] = (float)(x - f);
                }
            for (int64_t z = 0, q = 0; z < T; z++)
                for (int64_t y = 0; y < T; y++) {
                    const float *e = j->lg + (g[0][z] * P + g[1][y]) * P, fz = w[0][z], fy = w[1][y];
                    for (int64_t x = 0; x < T; x++, q++) {
                        if (!scan[q]) continue;
                        const float *h = e + g[2][x], fx = w[2][x];
#define LX(d) (h[d] + (h[(d) + 1] - h[d]) * fx)
                        const float a0 = LX(0) + (LX(P) - LX(0)) * fy, a1 = LX(P * P) + (LX(P * P + P) - LX(P * P)) * fy;
                        u[q] = (uint8_t)(255 / (1 + expf(-(a0 + (a1 - a0) * fz))) + .5f);
                        if (u[q] < FLOOR) u[q] = 0;
                    }
                }
        } else pthread_mutex_lock(&MU), NAIR++, pthread_mutex_unlock(&MU);
        put(path, u);
    }
    free(scan), free(u);
    return nullptr;
}

/* how the 2.4 um net computes when it only reads (docs/ink-train.md, "Reading the prize scans"): a convolution writes the map after it and adds up that map's norm, maps are held in bf16, and the convolutions whose maps have
   N24_8 (48) channels or more read them as 8-bit floats, a scale to 32 channels; the others, the joins and all weights bf16. N24_8=0: none in 8 bits, and so without being asked on a card before Blackwell: Ampere has no 8-bit products (it would round and gain nothing), Ada's are slower than Winograd's in bf16. The environment's own NWC_ACT, NWC_PREC or NWC_PREC_SET: as that says */
extern int nwc_gpu_arch(void);   /* (nwc: the card's compute capability times 100; sm_120: 1200) */
static void read24(void)
{
    if (getenv("NWC_ACT") || getenv("NWC_PREC") || getenv("NWC_PREC_SET")) return;
    static char t[512];
    const int w8 = getenv("N24_8") ? atoi(getenv("N24_8")) : nwc_gpu_arch() >= 1200 ? 48 : 0;
    size_t n = (size_t)snprintf(t, sizeof t, "=");
    for (int l = 0; l < 6; l++) if (w8 > 0 && N24.w[l] >= w8) n += (size_t)snprintf(t + n, sizeof t - n, "infer:?~act:mul:[1,%d,%lld, 8.8..;", N24.w[l], (long long)(2 * P >> l));
    if (n > 1) setenv("NWC_PREC", "auto", 1), setenv("NWC_ACT", "", 1), nt_prec_file(t);
    else setenv("NWC_ACT", "f32", 1);   /* (f32 values, bf16 products and stores) */
    setenv("NWC_GEMM", "bf16", 0), setenv("NWC_INF_MAT", "0", 0), nt_store16(NT_S16_MX);
}
int main(int argc, char **argv)
{
    int W = 8;
    const char *lf = nullptr, *af = nullptr;
    double um = 0;
    if (argc < 4) die("usage: infer CKPT VOLUME OUT --um UM [--box z,y,x,d,h,w] [--p P] [--t T] [--workers W] [--floor F] [--list FILE]", nullptr);
    if (!(A = nt_arr_open(argv[2]))) die(nt_data_error(), argv[2]);
    nt_arr_cache(A, 4ll << 30), nt_arr_shape(A, N), OUT = argv[3];
    for (int a = 0; a < 3; a++) B[3 + a] = N[a];
    for (int i = 4; i < argc; i += 2) {
        const char *a = argv[i], *v = i + 1 < argc ? argv[i + 1] : nullptr;
        if (!v) die("no value for", a);
        if (!strcmp(a, "--um")) um = atof(v);
        else if (!strcmp(a, "--p")) P = atoll(v);
        else if (!strcmp(a, "--t")) T = atoll(v);
        else if (!strcmp(a, "--workers")) W = atoi(v);
        else if (!strcmp(a, "--blend")) D = atoll(v);
        else if (!strcmp(a, "--windows")) WF = v;
        else if (!strcmp(a, "--at")) af = v;
        else if (!strcmp(a, "--edge")) EDGE = atoi(v);
        else if (!strcmp(a, "--q")) { Q = atof(v); if (!(Q == 0 || (Q >= 1 && Q <= 255))) die("--q 0 (plain) or 1 to 255, not", v); }
        else if (!strcmp(a, "--pool")) { if (strcmp(v, "max") && strcmp(v, "mean")) die("--pool mean or max, not", v); N24_MAX = !strcmp(v, "max"); }
        else if (!strcmp(a, "--cells")) { if (strcmp(v, "4.8") && strcmp(v, "9.6")) die("--cells 9.6 or 4.8, not", v); N24_48 = !strcmp(v, "4.8"); }
        else if (!strcmp(a, "--turn")) { TURN = atoi(v); if (TURN < 0 || TURN > 2) die("--turn: 0, 1 or 2", v); }
        else if (!strcmp(a, "--mean")) { if (strcmp(v, "p") && strcmp(v, "l")) die("--mean: p or l", v); LOGIT = *v == 'l'; }
        else if (!strcmp(a, "--floor")) FLOOR = atoi(v);
        else if (!strcmp(a, "--list")) lf = v;
        else if (!strcmp(a, "--holes")) HOLES = atoi(v);
        else if (!strcmp(a, "--raw")) RAW = v, mkdir(v, 0777);
        else if (!strcmp(a, "--fine")) { if (!(FI = nt_arr_open(v))) die(nt_data_error(), v); }
        else if (!strcmp(a, "--out")) { if (net24_out(v)) die("--net24 with a 4.8 um level first, then --out 9.6, 4.8 or 2.4", nullptr); }
        else if (!strcmp(a, "--net24")) { if (net24_parse(v)) die("--net24 W,../D,../U,..:", v); }
        else if (!strcmp(a, "--box")) {
            long long b[6];
            if (sscanf(v, "%lld,%lld,%lld,%lld,%lld,%lld", b, b + 1, b + 2, b + 3, b + 4, b + 5) != 6) die("--box:", v);
            for (int k = 0; k < 6; k++) B[k] = b[k];
        } else die("unknown option", a);
    }
    S = UM / um;
    if (!(S > .5 && S < 5)) die("--um: the scan's voxel size, 2 to 19", nullptr);
    if (FI) {
        int64_t m[3];
        nt_arr_shape(FI, m);
        for (int a = 0; a < 3; a++) if ((m[a] + 3) / 4 != N[a]) die("--fine: VOLUME is not its level 2", nullptr);
        if (S != 1 || T % 2 || !N24.w[1]) die("--fine: --um 9.6, --net24 and an even --t", nullptr);
        nt_arr_cache(FI, 0);
    }
    if (P % MAX_STRIDE || T < 16 || T > 512 || W < 1 || (double)T / S > (double)P - (EDGE ? 0 : 32)) die("--t: at least 16 crop voxels are thrown away a side", nullptr);
    if ((double)(P - 1) * UM + um > 2500) die("--p: the crop reads more than 2.5 mm", nullptr);
    if (D && (D < 16 || (double)D / S > (double)(P - 2 * RIM - 2) || RAW || (FI && D % 2))) die("--blend: a step of 16 voxels at least, no more than the window without its rim, even with --fine; not with --raw", nullptr);
    if (LOGIT && !D) die("--mean goes with --blend", nullptr);
    if (WF && !D) die("--windows goes with --blend", nullptr);
    if (TURN && FI) die("--turn: not with --fine", nullptr);
    MID = WF && !strcmp(WF, "mid") && !lf;
    for (int a = 0; a < 3; a++) {
        c0[a] = (B[a] > 0 ? B[a] : 0) / T, c1[a] = ((B[a] + B[3 + a] < N[a] ? B[a] + B[3 + a] : N[a]) + T - 1) / T;
        if (c1[a] <= c0[a]) die("--box: outside the volume", nullptr);
    }
    NC = (c1[0] - c0[0]) * (c1[1] - c0[1]) * (c1[2] - c0[2]);
    if (lf) {
        FILE *g = fopen(lf, "r");
        if (!g) die("cannot read", lf);
        NC = 0;
        for (long long z, y, x; fscanf(g, "%lld %lld %lld", &z, &y, &x) == 3; NC++) {
            if (z < 0 || y < 0 || x < 0 || z * T >= N[0] || y * T >= N[1] || x * T >= N[2]) die("--list: a chunk outside the volume", nullptr);
            if (!(NC & (NC - 1)) && !(LIST = realloc(LIST, sizeof *LIST * (size_t)(NC ? 2 * NC : 1)))) die("no memory", nullptr);
            LIST[NC][0] = z, LIST[NC][1] = y, LIST[NC][2] = x;
        }
        if (!feof(g)) die("--list: not three numbers a line", lf);
        fclose(g);
    }
    if (af) {
        FILE *g = fopen(af, "r");
        if (!g || !RAW || D || lf) die("--at: a file, with --raw, without --blend and --list", af);
        NC = 0;
        for (double z, y, x; fscanf(g, "%lf %lf %lf", &z, &y, &x) == 3; NC++) {
            if (!(NC & (NC - 1)) && !(PL = realloc(PL, sizeof *PL * (size_t)(NC ? 2 * NC : 1)))) die("no memory", nullptr);
            PL[NC][0] = z, PL[NC][1] = y, PL[NC][2] = x;
            for (int a = 0; a < 3; a++) PL[NC][a] = fmax(fmin(PL[NC][a], (double)N[a] - 2 - S * (double)(P - 1)), 0);
        }
        if (!feof(g)) die("--at: not three numbers a line", af);
        fclose(g);
    }
    char p[1100];
    FILE *f;
    if (!af) {
        for (int k = 0; k < 3; k++) FORM.n[k] = N[k] << N24_48;
        FORM.t = T << N24_48, FORM.sep = '/', FORM.vc = Q > 0 && FORM.t % IZ_C == 0;
        iz old;
        mkdir(OUT, 0777);
        if (iz_open(OUT, &old) != 1 && (old.vc != FORM.vc || old.t != FORM.t || old.n[0] != FORM.n[0])) die("holds a volume of another form (--q, --t, --cells):", OUT);
        if (FORM.vc) { snprintf(p, sizeof p, "%s/c", OUT), mkdir(p, 0777); if (iz_make(OUT, FORM.n, FORM.t, (float)Q)) die("cannot write into", OUT); }
        else {
        snprintf(p, sizeof p, "%s/.zarray", OUT);
        if (!(f = fopen(p, "w"))) die("cannot write", p);
        fprintf(f, "{\"zarr_format\":2,\"shape\":[%lld,%lld,%lld],\"chunks\":[%lld,%lld,%lld],\"dtype\":\"|u1\",\"compressor\":{\"id\":\"zstd\",\"level\":3},"
                "\"fill_value\":0,\"order\":\"C\",\"filters\":null,\"dimension_separator\":\"/\"}\n", (long long)N[0] << N24_48, (long long)N[1] << N24_48, (long long)N[2] << N24_48,
                (long long)T << N24_48, (long long)T << N24_48, (long long)T << N24_48);
        fclose(f);
        }
    }
    if (D) {
        snprintf(p, sizeof p, "%s/.zattrs", OUT);
        if (!(f = fopen(p, "w"))) die("cannot write", p);
        fprintf(f, "{\"blend\":{\"step\":%lld,\"rim\":%d,\"ramp\":%d,\"mean\":\"%s\"},\"window\":%lld,\"um\":%.3f}\n", (long long)D, RIM, RAMP, LOGIT ? "logits" : "probabilities", (long long)P, um), fclose(f), lay();
        fprintf(stderr, "infer: %lld windows every %lld voxels over %lld chunks\n", (long long)NWL, (long long)D, (long long)NCK);
    }
    const int64_t sh[5] = {1, 1, P, P, P};
    if (N24_48 && (!FI || D || T != P || fabs(S - 1) > 1e-6)) die("--cells 4.8 needs --fine, --t as --p, no --blend and a scan of 9.6 um", nullptr);
    if (N24_48 && N24.out != 2) die("--cells 4.8 needs --out 2.4", nullptr);
    if (N24.w[1]) read24();
    setenv("NWC_ACT", "bf16", 0), setenv("NWC_STORE_BF16", "0.1", 0);   /* (the default, unless the environment says: docs/ink-train.md, "Number formats") */
    if (!getenv("MAX_RAW")) PR.name = "ema";   /* (MAX_RAW=1: the last step's weights) */
    N24_READ = !getenv("N24_READ") || atoi(getenv("N24_READ"));
    nt_step_begin();   /* (builds the net only) */
    (void)net_run(nt_full(NT_F32, 5, sh, 0), nullptr, nt_const(1), nt_const(0));
    nt_step_end();
    if (nt_load(argv[1])) die("cannot load", argv[1]);
    formats("infer", 1);
    J = calloc((size_t)W, sizeof *J), LEFT = W;
    for (int i = 0; i < W; i++) {
        /* page-locked: the card takes the window (1 GB with --fine) from here without a copy by one thread between; nt_host_alloc falls back to malloc */
        J[i].ct = nt_host_alloc((size_t)(P * P * P)), J[i].fi = FI ? nt_host_alloc((size_t)(64 * P * P * P)) : nullptr, J[i].lg = nt_host_alloc(sizeof(float) * (size_t)(P * P * P) * (N24_48 ? 8 : 1));
        pthread_t t;
        pthread_create(&t, nullptr, D ? blender : worker, &J[i]), pthread_detach(t);
    }
    /* a window is launched while the one before it still runs: the card does not wait for the host between two windows; an answer lands when the next one is launched, or at nt_sync */
    const double t0 = now();
    int on = -1;   /* the window on the card */
    pthread_mutex_lock(&MU);
    for (int64_t n = 0;;) {
        int k = -1;
        for (int i = 0; i < W; i++) if (J[i].st == 1) k = i;
        if (k < 0 && on < 0) {
            if (!LEFT) break;
            const double t = now();
            pthread_cond_wait(&CV, &MU), TM[0] += now() - t;
            continue;
        }
        if (k >= 0) J[k].st = 3;
        pthread_mutex_unlock(&MU);
        const double t1 = now();
        if (k < 0) nt_sync();
        else {
            nt_step_begin();
            nt x = nt_cast(nt_input_ref(NT_U8, 5, sh, J[k].ct), NT_F32);
            nt_out(net_run(x, FI ? nt_input_ref(NT_U8, 5, (int64_t[]){1, 1, 4 * P, 4 * P, 4 * P}, J[k].fi) : nullptr, nt_input(NT_F32, 0, nullptr, &J[k].gain), nt_input(NT_F32, 0, nullptr, &J[k].off)), J[k].lg);
            nt_step_end_async();
        }
        const double t2 = now();
        pthread_mutex_lock(&MU);
        TM[1] += t2 - t1;
        if (on >= 0) {
            if (++n % 100 == 0) clocks(n, t2 - t0);
            J[on].st = 2, pthread_cond_broadcast(&CV);
        }
        on = k;
    }
    if (NRUN % 100) clocks(NRUN, now() - t0);
    pthread_mutex_unlock(&MU);
    fprintf(stderr, "infer: %lld chunks of %lld^3: %lld run, %lld empty, the others there already; %.1f s\n", (long long)NC, (long long)T, (long long)NRUN, (long long)NAIR, now() - t0);
    if (MID) fprintf(stderr, "infer: %lld windows left out, their middle without scan\n", (long long)NOUT);
    return 0;
}
