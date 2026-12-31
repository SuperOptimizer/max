/* tiny: 3D ink nets of 3 million weights or so, a net a resolution, from random weights, taught by a large 3D ink net's answers (soft targets), not by labels.
   The scan is read at its own voxels; the answer lies on cells of F voxels, 9 to 10 um whatever the scan: F 1 for scans of 9.6 um, 2 for 4.8, 4 for 2.4, 8 for 1.2, 16 for .55.

     tiny train LIST OUT --f F [--net W1,..W5/D1,..D5/U1,..U4] [--stem W,..] [--q 128] [--steps 20000] [--lr 1e-2] [--alr 3e-4] [--opt muon|adamw] [--warmup 300] [--seed 1] [--workers 8] [--save 1000] [--every 1000] [--valn 24]
                   [--dice .5] [--grey .2] [--noise 0] [--from CKPT] [--ema .999] [--minutes 0] [--align 1]
     tiny read CKPT SCAN[@K] OUT (--list FILE | --box z,y,x,d,h,w) [--rim 16] [--vol 2] [--threads 8]     a scan's ink with a trained net (its OUT/net.txt beside CKPT says which): OUT as infer writes it (src/inkzarr.h, cubes of 128 cells, in volcomp at --vol)
     tiny carry VOL REG OUT G nz ny nx [--threads 16]    a teacher's answers on one scan, brought onto another scan of the same papyrus: G voxels of that scan a cell
     tiny time --f F ..                       memory and ms a step on made numbers

   LIST: a line a volume: NAME SCAN[@K] TARGET KIND WEIGHT [KEEP [VAL]]
     SCAN: a level of the scan as a zarr; @K: averaged over K^3 voxels as it is read (a level that is not at hand).   TARGET: the teacher's zarr on cells of F voxels of that; KIND w: infer's (0: under the floor or no scan; crops stay inside one of its
     windows, 8 cells off its rim), k: carry's (0: not known, else 1 + 254 p).   KEEP, VAL: files of boxes z0 y0 x0 z1 y1 x1 in cells (- : none): no crop for training touches one of either; the scored crops lie in VAL's.
   Net: a U-Net, first a stem from the voxels to the cells (F folded 2^3 at a time, the last halvings strided convs, widths --stem), then levels of 9.6, 19, 38, 77 and 154 um; the greys at mean 0 and deviation 1 by the crop's own voxels that are not 0.
   Loss: cross-entropy with the teacher's probability, and --dice times one less the soft dice. Crops in the 48 orientations. Score: how the answers correlate with the teacher's, the AUC of its ink (over .5) against its blank (under .2), the dice at .5. */
#include <dirent.h>
#include <pthread.h>
#include <stdatomic.h>
#include <sys/stat.h>
#include <time.h>
#include "inkzarr.h"
#include "net24.h"
#include "nt_data.h"

static _Noreturn void die(const char *m, const char *a) { fflush(stdout), fprintf(stderr, "tiny: %s %s\n", m, a ? a : ""); exit(1); }
static void *xm(size_t n) { void *p = malloc(n ? n : 1); if (!p) die("out of memory", nullptr); return p; }
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (double)t.tv_sec + (double)t.tv_nsec * 1e-9; }
static uint64_t rn(uint64_t *s) { uint64_t z = *s += 0x9e3779b97f4a7c15ull; z = (z ^ z >> 30) * 0xbf58476d1ce4e5b9ull; z = (z ^ z >> 27) * 0x94d049bb133111ebull; return z ^ z >> 31; }
static double ru(uint64_t *s) { return (double)(rn(s) >> 11) * 0x1p-53; }

/* ---- the volumes ---- */
enum { MAXV = 64, MAXH = 64 };
typedef struct { char name[64], tp[600]; nt_arr *ct, *tg; iz iv; int64_t dim[3]; int k, known; double w; int64_t hold[2][MAXH][6]; int nh[2]; int32_t (*at)[3]; int64_t n; } volume;
static volume V[MAXV]; static int NV; static double WS;
static int64_t F = 4, Q = 128, AL = 1;   /* AL: crops start at multiples of so many cells (with 128 / F the scan's own cubes of 128^3: half as many to decode, or fewer) */
static double GREY = .2, NOISE = 0; static uint64_t SEED = 1;
static int boxes(const char *p, int64_t h[][6])
{
    if (!strcmp(p, "-")) return 0;
    FILE *f = fopen(p, "r"); if (!f) die("cannot read", p);
    char s[400]; long long b[6]; int n = 0;
    while (fgets(s, sizeof s, f)) if (sscanf(s, "%lld %lld %lld %lld %lld %lld", b, b + 1, b + 2, b + 3, b + 4, b + 5) == 6) { if (n == MAXH) die("too many boxes in", p); for (int i = 0; i < 6; i++) h[n][i] = b[i]; n++; }
    fclose(f);
    return n;
}
static void open_volume(volume *v, char *line)
{
    char ct[600], kind[8], keep[600] = "-", val[600] = "-";
    if (sscanf(line, "%63s %599s %599s %7s %lf %599s %599s", v->name, ct, v->tp, kind, &v->w, keep, val) < 5 || (*kind != 'w' && *kind != 'k')) die("LIST: NAME SCAN[@K] TARGET w|k WEIGHT [KEEP [VAL]], not", line);
    char *a = strrchr(ct, '@'); v->k = 1; if (a) *a = 0, v->k = atoi(a + 1);
    v->known = *kind == 'k';
    if (!(v->ct = nt_arr_open(ct))) die(nt_data_error(), ct);
    if (!(v->tg = nt_arr_open(v->tp)) || iz_open(v->tp, &v->iv)) die("cannot open the target", v->tp);
    nt_arr_cache(v->ct, 0), nt_arr_cache(v->tg, 1ll << 30), nt_arr_shape(v->tg, v->dim);
    v->nh[0] = boxes(keep, v->hold[0]), v->nh[1] = boxes(val, v->hold[1]);
    /* the target's cubes that are there and are more than nothing */
    int64_t g[3], cap = 0; for (int i = 0; i < 3; i++) g[i] = (v->dim[i] + v->iv.t - 1) / v->iv.t;
    for (int64_t z = 0; z < g[0]; z++) for (int64_t y = 0; y < g[1]; y++) for (int64_t x = 0; x < g[2]; x++) {
        char p[1300]; struct stat sb; iz_path(&v->iv, v->tp, z, y, x, p, sizeof p);
        if (stat(p, &sb) || sb.st_size < 20000) continue;
        if (v->n == cap) v->at = realloc(v->at, sizeof *v->at * (size_t)(cap = cap ? 2 * cap : 1024));
        v->at[v->n][0] = (int32_t)z, v->at[v->n][1] = (int32_t)y, v->at[v->n++][2] = (int32_t)x;
    }
    printf("%s: cells %lld %lld %lld, %lld cubes of %lld with answers, kept out %d, scored in %d\n", v->name, (long long)v->dim[0], (long long)v->dim[1], (long long)v->dim[2], (long long)v->n, (long long)v->iv.t, v->nh[0], v->nh[1]);
    if (!v->n) die("no answers in", v->tp);
    WS += v->w;
}

/* ---- a crop ---- */
typedef struct { uint8_t *ct, *t, *w; float mu, g; int ready, vol; int64_t o[3]; double ink; } crop;   /* the scan (F Q)^3; the target 0 .. 254 and whether it is known, Q^3 */
static void crop_alloc(crop *c) { const int64_t P = F * Q; c->ct = xm((size_t)(P * P * P)), c->t = xm((size_t)(Q * Q * Q)), c->w = xm((size_t)(Q * Q * Q)), c->ready = 0; }
static int touches(const volume *v, int which, const int64_t o[3], int64_t m)
{
    for (int i = 0; i < v->nh[which]; i++) { const int64_t *h = v->hold[which][i]; int t = 1; for (int k = 0; k < 3; k++) t &= o[k] - m < h[3 + k] && o[k] + Q + m > h[k]; if (t) return 1; }
    return 0;
}
/* a cube of n^3 into another: axis a of the new one runs along axis p[a] of the old one, backwards where f has bit a. In tiles of 32^2 over the new one's rows and the axis along the old one's rows, or each byte would be a cache miss of its own */
static void turned(uint8_t *d, const uint8_t *s, int64_t n, const int p[3], int f)
{
    const int64_t st[3] = {n * n, n, 1}; int64_t b = 0, e[3];
    for (int a = 0; a < 3; a++) { e[a] = st[p[a]]; if (f >> a & 1) b += (n - 1) * e[a], e[a] = -e[a]; }
    if (p[2] == 2) { for (int64_t z = 0; z < n; z++) for (int64_t y = 0; y < n; y++) { const uint8_t *q = s + b + z * e[0] + y * e[1]; uint8_t *r = d + (z * n + y) * n; if (e[2] == 1) memcpy(r, q, (size_t)n); else for (int64_t x = 0; x < n; x++) r[x] = q[-x]; } return; }
    const int u = p[0] == 2 ? 0 : 1; const int64_t eu = e[u], ew = e[1 - u], ex = e[2], du = st[u], dw = st[1 - u];
    for (int64_t w = 0; w < n; w++) for (int64_t i0 = 0; i0 < n; i0 += 32) for (int64_t x0 = 0; x0 < n; x0 += 32) for (int64_t i = i0; i < i0 + 32 && i < n; i++) {
        const uint8_t *q = s + b + w * ew + i * eu; uint8_t *r = d + w * dw + i * du; const int64_t x1 = x0 + 32 < n ? x0 + 32 : n;
        for (int64_t x = x0; x < x1; x++) r[x] = q[x * ex];
    }
}
static int scan(const volume *v, const int64_t o[3], int64_t P, uint8_t *d)   /* the scan's voxels o .. o + P, averaged by v->k */
{
    if (v->k == 1) return nt_arr_read(v->ct, (int64_t[]){o[0], o[1], o[2], P, P, P}, NT_D_U8, d);
    const int64_t k = v->k, n = k * P; uint8_t *r = xm((size_t)(n * n * n));
    if (nt_arr_read(v->ct, (int64_t[]){k * o[0], k * o[1], k * o[2], n, n, n}, NT_D_U8, r)) return free(r), 1;
    const uint32_t kk = (uint32_t)(k * k * k);
    for (int64_t z = 0; z < P; z++) for (int64_t y = 0; y < P; y++) for (int64_t x = 0; x < P; x++) {
        uint32_t s = 0; for (int64_t a = 0; a < k; a++) for (int64_t b = 0; b < k; b++) { const uint8_t *q = r + ((k * z + a) * n + k * y + b) * n + k * x; for (int64_t c = 0; c < k; c++) s += q[c]; }
        d[(z * P + y) * P + x] = (uint8_t)((s + kk / 2) / kk);
    }
    return free(r), 0;
}
static void crop_make(uint64_t i, int val, crop *c)
{
    const int64_t P = F * Q; static _Thread_local uint8_t *a, *b; if (!a) a = xm((size_t)(P * P * P)), b = xm((size_t)(Q * Q * Q));
    uint64_t r = (SEED * 2 + (uint64_t)val) * 0x9e3779b97f4a7c15ull ^ (i + 1) * 0xd1342543de82ef95ull;
    for (int t = 0;; t++) {
        if (t == 20000) die("no place for a crop: too much is kept back, or --q is too large", nullptr);
        double u = ru(&r) * WS; int s = 0;
        if (val) { do s = (int)(i % (uint64_t)NV); while (!V[s].nh[1] && (i++, 1)); }
        else while (s < NV - 1 && (u -= V[s].w) >= 0) s++;
        const volume *v = &V[s]; const int64_t T = v->iv.t; int64_t o[3];
        const int32_t *q = v->at[(int64_t)(ru(&r) * (double)v->n)];
        for (int k = 0; k < 3; k++) {
            const int64_t m = !v->known && Q + 16 <= T ? 8 : 0;
            o[k] = q[k] * T + (Q + 2 * m <= T ? m + (int64_t)(ru(&r) * (double)(T - Q - 2 * m + 1)) : (int64_t)(ru(&r) * (double)T) - Q / 2);
            if (AL > 1) { const int64_t g = AL; o[k] = q[k] * T + m <= (o[k] + g / 2) / g * g && (o[k] + g / 2) / g * g + Q + m <= (q[k] + 1) * T ? (o[k] + g / 2) / g * g : (o[k] + g / 2) / g * g + Q + m > (q[k] + 1) * T ? o[k] / g * g : (o[k] + g - 1) / g * g; }
            if (o[k] > v->dim[k] - Q) o[k] = v->dim[k] - Q;
            if (o[k] < 0) o[k] = 0;
        }
        if (val ? !touches(v, 1, o, -Q / 2) : touches(v, 1, o, 8) || touches(v, 0, o, 8)) continue;   /* (scored: its middle in the box) */
        if (nt_arr_read(v->tg, (int64_t[]){o[0], o[1], o[2], Q, Q, Q}, NT_D_U8, b)) { fprintf(stderr, "PASSED OVER: %s: %s\n", v->name, nt_data_error()); continue; }
        double ink = 0; int64_t kn = 0; for (int64_t j = 0; j < Q * Q * Q; j++) ink += v->known ? b[j] ? b[j] - 1 : 0 : b[j], kn += b[j] > 0;
        ink /= 255. * (double)(Q * Q * Q);
        if (v->known && kn < Q * Q * Q / 3) continue;
        if (ru(&r) > .25 + 30 * ink) continue;   /* (places with hardly any ink: a quarter of them) */
        if (scan(v, (int64_t[]){F * o[0], F * o[1], F * o[2]}, P, a)) { fprintf(stderr, "PASSED OVER: %s: %s\n", v->name, nt_data_error()); continue; }
        int64_t h[256] = {0}; for (int64_t j = 0; j < P * P * P; j += 7) h[a[j]]++;
        double sn = 0, sm = 0, sq = 0; for (int g = 1; g < 256; g++) sn += (double)h[g], sm += (double)h[g] * g, sq += (double)h[g] * g * g;
        if (sn < .3 * (double)(P * P * P / 7)) continue;
        sm /= sn, sq = sqrt(fmax(sq / sn - sm * sm, 1));
        static const int perm[6][3] = {{0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}}; const int *p = perm[val ? 0 : rn(&r) % 6], f = val ? 0 : (int)(rn(&r) & 7);
        turned(c->ct, a, P, p, f), turned(c->t, b, Q, p, f);
        const int64_t L = F * F * F;
        for (int64_t z = 0; z < Q; z++) for (int64_t y = 0; y < Q; y++) for (int64_t x = 0; x < Q; x++) {
            const int64_t j = (z * Q + y) * Q + x; int64_t n = 0;
            for (int64_t e = 0; e < F; e += F > 4 ? 2 : 1) for (int64_t g = 0; g < F; g += F > 4 ? 2 : 1) { const uint8_t *d = c->ct + ((F * z + e) * P + F * y + g) * P + F * x; for (int64_t l = 0; l < F; l++) n += d[l] > 0; }
            c->w[j] = 2 * n * (F > 4 ? 4 : 1) > L && (!v->known || c->t[j]); if (v->known && c->t[j]) c->t[j]--;
        }
        if (!val && NOISE > 0) { const int k = (int)(1 + ru(&r) * NOISE * sq); for (int64_t j = 0; j < P * P * P; j += 8) { uint64_t e = rn(&r); for (int l = 0; l < 8; l++, e >>= 8) if (c->ct[j + l]) { const int d = c->ct[j + l] + (int)(e & 255) * k / 128 - k; c->ct[j + l] = (uint8_t)(d < 1 ? 1 : d > 255 ? 255 : d); } } }
        c->g = (float)((val ? 1 : exp(GREY * (2 * ru(&r) - 1))) / sq), c->mu = (float)(sm + (val ? 0 : GREY * sq * (2 * ru(&r) - 1))), c->vol = s, c->ink = ink;
        for (int k = 0; k < 3; k++) c->o[k] = o[k];
        return;
    }
}
static struct { crop *c; uint64_t cap, head, next; pthread_mutex_t mu; pthread_cond_t cv; } LD = {.mu = PTHREAD_MUTEX_INITIALIZER, .cv = PTHREAD_COND_INITIALIZER};
static void *loader(void *)
{
    for (;;) {
        pthread_mutex_lock(&LD.mu);
        while (LD.next >= LD.head + LD.cap) pthread_cond_wait(&LD.cv, &LD.mu);
        const uint64_t i = LD.next++;
        pthread_mutex_unlock(&LD.mu);
        crop_make(i, 0, &LD.c[i % LD.cap]);
        pthread_mutex_lock(&LD.mu), LD.c[i % LD.cap].ready = 1, pthread_cond_broadcast(&LD.cv), pthread_mutex_unlock(&LD.mu);
    }
}

/* ---- the net ---- */
static int W[5] = {32, 48, 80, 112, 128}, D[5] = {1, 2, 1, 1, 1}, U[5] = {1, 1, 1, 0}, ST[4], NST;
static int numbers(const char **s, int *d, int n) { int i = 0; for (; i < n && **s && **s != '/'; i++) { char *e; d[i] = (int)strtol(*s, &e, 10); if (e == *s) return -1; *s = e + (*e == ','); } return i; }
static void net_parse(const char *net, const char *stem)
{
    const char *s = net;
    if (numbers(&s, W, 5) != 5 || *s++ != '/' || numbers(&s, D, 5) != 5 || *s++ != '/' || numbers(&s, U, 4) != 4 || *s) die("--net W1,..W5/D1,..D5/U1,..U4, not", net);
    s = stem, NST = *s ? numbers(&s, ST, 4) : 0;
    if (NST < 0 || *s || F >> NST < 1 || F % (1 << NST) || (F >> NST > 4)) die("--stem: a width a halving, F over 2^widths 1, 2 or 4, not", stem);
    for (int i = 0; i < 5; i++) if (W[i] < 8 || W[i] % 8) die("--net: widths are multiples of 8", nullptr);
    for (int i = 0; i < NST; i++) if (ST[i] < 8 || ST[i] % 8) die("--stem: widths are multiples of 8", nullptr);
}
/* x [1][1][(F Q)^3], greys at mean 0 and deviation 1, 0 where nothing was scanned -> logits [1][1][Q^3] */
static nt tiny_net(nt x)
{
    static const int r2[3] = {2, 2, 2};
    PR.k = 0, N24_MAC = 0;
    const int f0 = (int)(F >> NST); int m = 0;
    nt f = nt_cast(nt_gt(nt_abs(x), nt_const(0)), NT_F32);
    if (f0 > 1) f = nt_cast(nt_gt(nt_mean(nt_pixel_unshuffle(f, (int[]){f0, f0, f0}), 2u, 1), nt_const(0)), NT_F32);
    for (int l = 0; l < 7; l++) N24_MASK[l] = nullptr;
    /* by size: the stem's levels, then the net's five (the masks of the stem's first levels are not kept beyond seven) */
    nt mk[9]; int nm_ = 0; mk[nm_++] = f;
    for (int l = 0; l < NST + 4; l++) f = nt_cast(nt_gt(nt_mean(nt_pixel_unshuffle(f, r2), 2u, 1), nt_const(0)), NT_F32), mk[nm_++] = f;
    for (int l = nm_ > 7 ? nm_ - 7 : 0; l < nm_; l++) N24_MASK[m++] = mk[l];
    nt e[5], h = cv(f0 > 1 ? nt_pixel_unshuffle(x, (int[]){f0, f0, f0}) : x, NST ? ST[0] : W[0], 3, 1);
    for (int l = 0; l < NST; l++) h = cv(an(h), l + 1 < NST ? ST[l + 1] : W[0], 4, 2);
    for (int l = 0; l < 5; l++) {
        if (l) h = cv(an(h), W[l], 2, 2);
        for (int k = 0; k < D[l]; k++) h = rb24(h);
        e[l] = h;
    }
    for (int l = 3; l >= 0; l--) {
        h = cv(an(h), 8 * W[l], 1, 1), h = cv(an(nt_concat(2, (nt[]){nt_pixel_shuffle(h, r2), e[l]}, 1)), W[l], 1, 1);
        for (int k = 0; k < U[l]; k++) h = rb24(h);
    }
    return nt_cast(cv(an(h), 1, 3, 1), NT_F32);
}
static nt feed(const crop *c)
{
    const int64_t P = F * Q; nt u = nt_cast(nt_input_ref(NT_U8, 5, (int64_t[]){1, 1, P, P, P}, c->ct), NT_F32);
    return nt_where(nt_gt(u, nt_const(0)), nt_mul(nt_sub(u, nt_input(NT_F32, 0, nullptr, &c->mu)), nt_input(NT_F32, 0, nullptr, &c->g)), nt_const(0));
}
static double DICE = .5;
static nt loss_of(nt y, const crop *c, nt *parts)
{
    const int64_t s[5] = {1, 1, Q, Q, Q}; nt t = nt_muls(nt_cast(nt_input_ref(NT_U8, 5, s, c->t), NT_F32), 1. / 255), w = nt_cast(nt_input_ref(NT_U8, 5, s, c->w), NT_F32), n = nt_adds(nt_sum_all(w), 1), p = nt_sigmoid(y);
    nt l = nt_add(nt_sub(nt_max(y, nt_const(0)), nt_mul(y, t)), nt_log(nt_adds(nt_exp(nt_neg(nt_abs(y))), 1)));   /* the cross-entropy; what no net could take off it, the teacher's own entropy, is part of it */
    parts[0] = nt_div(nt_sum_all(nt_mul(l, w)), n);
    parts[1] = nt_sub(nt_const(1), nt_div(nt_adds(nt_muls(nt_sum_all(nt_mul(nt_mul(p, t), w)), 2), 1), nt_adds(nt_add(nt_sum_all(nt_mul(nt_square(p), w)), nt_sum_all(nt_mul(nt_square(t), w))), 1)));
    return nt_add(parts[0], nt_muls(parts[1], DICE));
}
/* the answers against the teacher's: counts by both, 256 x 256 */
static void count(const crop *c, const float *y, int64_t *h) { for (int64_t i = 0; i < Q * Q * Q; i++) if (c->w[i]) h[c->t[i] * 256 + (int)(255 / (1 + expf(-y[i])) + .5f)]++; }
static void score(const int64_t *h, double o[4])   /* r, AUC, dice, the teacher's share of ink */
{
    double n = 0, a = 0, b = 0, aa = 0, bb = 0, ab = 0, in[256] = {0}, no[256] = {0}, I = 0, B = 0, tp = 0, st = 0, sp = 0;
    for (int t = 0; t < 256; t++) for (int p = 0; p < 256; p++) { const double k = (double)h[t * 256 + p]; n += k, a += k * t, b += k * p, aa += k * t * t, bb += k * p * p, ab += k * t * p; if (t > 127) in[p] += k, I += k; else if (t < 51) no[p] += k, B += k; tp += t > 127 && p > 127 ? k : 0, st += t > 127 ? k : 0, sp += p > 127 ? k : 0; }
    o[0] = (n * ab - a * b) / sqrt(fmax((n * aa - a * a) * (n * bb - b * b), 1e-300)); double u = 0, lo = 0; for (int p = 0; p < 256; p++) u += in[p] * (lo + .5 * no[p]), lo += no[p]; o[1] = u / fmax(I * B, 1), o[2] = 2 * tp / fmax(st + sp, 1), o[3] = I / fmax(n, 1);
}

/* ---- read ---- */
static struct { const char *out; volume a; iz v; int32_t (*at)[3]; int64_t n, next, rim, dim[3]; double q; pthread_mutex_t mu; pthread_cond_t cv; } RD = {.mu = PTHREAD_MUTEX_INITIALIZER, .cv = PTHREAD_COND_INITIALIZER, .rim = 16, .q = 2};
typedef struct { crop c; float *y; int st; int64_t i, lo[3]; } slot;   /* st 0: to be read, 1: to run, 2: run; 3: no more */
static void *reader(void *p)
{
    slot *s = p; const int64_t P = F * Q; uint8_t *u = xm((size_t)IZ_V);
    for (;;) {
        pthread_mutex_lock(&RD.mu); const int64_t i = RD.next < RD.n ? RD.next++ : -1; if (i < 0) { s->st = 3, pthread_cond_broadcast(&RD.cv), pthread_mutex_unlock(&RD.mu); break; } pthread_mutex_unlock(&RD.mu);
        char path[1300]; struct stat sb; const int32_t *c = RD.at[i]; const char *v = "c/";
        snprintf(path, sizeof path, "%s/%s%d", RD.out, v, c[0]), mkdir(path, 0777), snprintf(path, sizeof path, "%s/%s%d/%d", RD.out, v, c[0], c[1]), mkdir(path, 0777), iz_path(&RD.v, RD.out, c[0], c[1], c[2], path, sizeof path);
        if (!stat(path, &sb)) continue;
        for (int k = 0; k < 3; k++) { s->lo[k] = c[k] * (int64_t)IZ_C - RD.rim; if (s->lo[k] > RD.v.n[k] - Q) s->lo[k] = RD.v.n[k] - Q; if (s->lo[k] < 0) s->lo[k] = 0; }
        if (scan(&RD.a, (int64_t[]){F * s->lo[0], F * s->lo[1], F * s->lo[2]}, P, s->c.ct)) die(nt_data_error(), path);
        int64_t h[256] = {0}; for (int64_t j = 0; j < P * P * P; j += 7) h[s->c.ct[j]]++;
        double sn = 0, sm = 0, sq = 0; for (int g = 1; g < 256; g++) sn += (double)h[g], sm += (double)h[g] * g, sq += (double)h[g] * g * g;
        memset(u, 0, IZ_V);
        if (sn > 0) {
            sm /= sn, sq = sqrt(fmax(sq / sn - sm * sm, 1)), s->c.mu = (float)sm, s->c.g = (float)(1 / sq);
            pthread_mutex_lock(&RD.mu), s->st = 1, pthread_cond_broadcast(&RD.cv); while (s->st == 1) pthread_cond_wait(&RD.cv, &RD.mu); pthread_mutex_unlock(&RD.mu);
            for (int64_t z = 0; z < IZ_C; z++) for (int64_t y = 0; y < IZ_C; y++) for (int64_t x = 0; x < IZ_C; x++) {
                const int64_t a = c[0] * (int64_t)IZ_C + z - s->lo[0], b = c[1] * (int64_t)IZ_C + y - s->lo[1], e = c[2] * (int64_t)IZ_C + x - s->lo[2]; if (a >= Q || b >= Q || e >= Q) continue;
                if (!s->c.ct[((F * a + F / 2) * P + F * b + F / 2) * P + F * e + F / 2]) continue;
                const uint8_t q = (uint8_t)(255 / (1 + expf(-s->y[(a * Q + b) * Q + e])) + .5f); u[(z * IZ_C + y) * IZ_C + x] = q < 13 ? 0 : q;
            }
        }
        size_t n = 0; uint8_t *z = iz_pack(u, IZ_C, (float)RD.q, &n); char tmp[1400]; snprintf(tmp, sizeof tmp, "%s.part", path); FILE *f = z ? fopen(tmp, "wb") : nullptr; if (!f || fwrite(z, 1, n, f) != n || fclose(f) || rename(tmp, path)) die("cannot write", path); free(z);
    }
    free(u);
    return nullptr;
}

/* ---- carry ---- */
static struct { iz v; const char *vol, *out; double A[3][4], B[3][3], org[3], sp; int fn[3]; float *D; int64_t g, n[3], gd[3], next, tot; uint8_t **pt; } CR;
static void shift(const double p[3], double d[3])   /* the field at a fixed point, x y z */
{
    int64_t i[3]; double f[3]; for (int k = 0; k < 3; k++) { double a = (p[k] - CR.org[k]) / CR.sp; a = fmin(fmax(a, 0), CR.fn[2 - k] - 1.000001); i[k] = (int64_t)a, f[k] = a - (double)i[k]; }
    d[0] = d[1] = d[2] = 0;
    for (int c = 0; c < 8; c++) { const double w = (c & 1 ? f[0] : 1 - f[0]) * (c & 2 ? f[1] : 1 - f[1]) * (c & 4 ? f[2] : 1 - f[2]); const float *q = CR.D + 3 * (((i[2] + (c >> 2)) * CR.fn[1] + i[1] + (c >> 1 & 1)) * CR.fn[2] + i[0] + (c & 1)); for (int k = 0; k < 3; k++) d[k] += w * q[k]; }
}
static void *fetch(void *)
{
    for (int64_t i; (i = __atomic_fetch_add(&CR.next, 1, __ATOMIC_RELAXED)) < CR.tot;) {
        char p[1300]; struct stat sb; iz_path(&CR.v, CR.vol, i / (CR.gd[1] * CR.gd[2]), i / CR.gd[2] % CR.gd[1], i % CR.gd[2], p, sizeof p); if (stat(p, &sb)) continue;
        uint8_t *u = xm((size_t)(CR.v.t * CR.v.t * CR.v.t)); if (iz_load(&CR.v, p, u) != 1) die("broken:", p); CR.pt[i] = u;
    }
    return nullptr;
}
static void *carried(void *)
{
    enum { N = IZ_C }; uint8_t *u = xm(IZ_V); const int64_t gn[3] = {(CR.n[0] + N - 1) / N, (CR.n[1] + N - 1) / N, (CR.n[2] + N - 1) / N}, T = CR.v.t;
    for (int64_t i; (i = __atomic_fetch_add(&CR.next, 1, __ATOMIC_RELAXED)) < CR.tot;) {
        const int64_t c[3] = {i / (gn[1] * gn[2]), i / gn[2] % gn[1], i % gn[2]}; int64_t in = 0; memset(u, 0, IZ_V);
        for (int far = 1; far >= 0; far--) { const int64_t st = far ? 21 : 1; if (!far && !in) break; if (!far) in = 0;   /* (first a look at 7^3 of its cells: is any where there are answers?) */
        for (int64_t z = 0; z < N; z += st) for (int64_t y = 0; y < N; y += st) for (int64_t x = 0; x < N; x += st) {
            const double m[3] = {(double)(CR.g * (c[2] * N + x)) + .5 * (double)(CR.g - 1), (double)(CR.g * (c[1] * N + y)) + .5 * (double)(CR.g - 1), (double)(CR.g * (c[0] * N + z)) + .5 * (double)(CR.g - 1)}; double t[3], p[3], d[3];
            for (int k = 0; k < 3; k++) p[k] = t[k] = CR.A[k][0] * m[0] + CR.A[k][1] * m[1] + CR.A[k][2] * m[2] + CR.A[k][3];
            for (int r = 0; r < 3; r++) { shift(p, d); for (int k = 0; k < 3; k++) p[k] = t[k] - d[k]; }
            int64_t a[3]; double f[3], s = 0; int ok = 1; for (int k = 0; k < 3; k++) { const double q = (p[2 - k] + .5) / 4 - .5; a[k] = (int64_t)floor(q), f[k] = q - floor(q), ok &= a[k] >= 0 && a[k] + 1 < CR.v.n[k]; }
            if (!ok) continue;
            for (int e = 0; e < 8 && ok; e++) { const int64_t b[3] = {a[0] + (e >> 2), a[1] + (e >> 1 & 1), a[2] + (e & 1)}; const uint8_t *q = CR.pt[(b[0] / T * CR.gd[1] + b[1] / T) * CR.gd[2] + b[2] / T]; if (!q) { ok = 0; break; } s += (e >> 2 ? f[0] : 1 - f[0]) * (e >> 1 & 1 ? f[1] : 1 - f[1]) * (e & 1 ? f[2] : 1 - f[2]) * q[(b[0] % T * T + b[1] % T) * T + b[2] % T]; }
            if (ok) u[(z * N + y) * N + x] = (uint8_t)(1.5 + s * 254 / 255), in++;
        }}
        if (!in) continue;
        const iz o = {.t = N, .sep = '/'}; char p[1300]; snprintf(p, sizeof p, "%s/%lld", CR.out, (long long)c[0]), mkdir(p, 0777), snprintf(p, sizeof p, "%s/%lld/%lld", CR.out, (long long)c[0], (long long)c[1]), mkdir(p, 0777), iz_path(&o, CR.out, c[0], c[1], c[2], p, sizeof p);
        const size_t cap = ZSTD_compressBound(IZ_V); uint8_t *b = xm(cap); const size_t k = ZSTD_compress(b, cap, u, IZ_V, 3); FILE *w = fopen(p, "wb"); if (!w || fwrite(b, 1, k, w) != k || fclose(w)) die("cannot write", p); free(b);
    }
    free(u);
    return nullptr;
}
static int carry(int argc, char **argv)
{
    if (argc < 9) die("carry VOL REG OUT G nz ny nx", nullptr);
    CR.vol = argv[2], CR.out = argv[4], CR.g = atoll(argv[5]); for (int k = 0; k < 3; k++) CR.n[k] = atoll(argv[6 + k]);
    if (iz_open(CR.vol, &CR.v)) die("cannot open", CR.vol);
    char p[1300]; snprintf(p, sizeof p, "%s/reg.txt", argv[3]); FILE *f = fopen(p, "r"); if (!f) die("cannot read", p);   /* the matrix (moving to fixed, x y z), the field's nodes (z y x), its origin (x y z), its spacing: tools/tiny/reg.py */
    for (int i = 0; i < 12; i++) if (fscanf(f, "%lf", &CR.A[i / 4][i % 4]) != 1) die("cut short:", p);
    if (fscanf(f, "%d %d %d %lf %lf %lf %lf", CR.fn, CR.fn + 1, CR.fn + 2, CR.org, CR.org + 1, CR.org + 2, &CR.sp) != 7) die("cut short:", p);
    fclose(f), snprintf(p, sizeof p, "%s/field.f32", argv[3]); const size_t n = (size_t)CR.fn[0] * (size_t)CR.fn[1] * (size_t)CR.fn[2] * 3; CR.D = xm(4 * n); if (!(f = fopen(p, "rb")) || fread(CR.D, 4, n, f) != n) die("cannot read", p); fclose(f);
    int nt_ = 16; for (int i = 9; i + 1 < argc; i += 2) if (!strcmp(argv[i], "--threads")) nt_ = atoi(argv[i + 1]);
    CR.tot = 1; for (int k = 0; k < 3; k++) CR.gd[k] = (CR.v.n[k] + CR.v.t - 1) / CR.v.t, CR.tot *= CR.gd[k];
    CR.pt = calloc((size_t)CR.tot, sizeof *CR.pt); pthread_t t[256]; for (int i = 0; i < nt_; i++) pthread_create(t + i, nullptr, fetch, nullptr); for (int i = 0; i < nt_; i++) pthread_join(t[i], nullptr);
    int64_t have = 0; for (int64_t i = 0; i < CR.tot; i++) have += CR.pt[i] != nullptr; printf("tiny: %lld cubes of answers\n", (long long)have);
    mkdir(CR.out, 0777), snprintf(p, sizeof p, "%s/.zarray", CR.out); if (!(f = fopen(p, "w"))) die("cannot write", p);
    fprintf(f, "{\"zarr_format\":2,\"shape\":[%lld,%lld,%lld],\"chunks\":[128,128,128],\"dtype\":\"|u1\",\"compressor\":{\"id\":\"zstd\",\"level\":3},\"fill_value\":0,\"order\":\"C\",\"filters\":null,\"dimension_separator\":\"/\"}\n", (long long)CR.n[0], (long long)CR.n[1], (long long)CR.n[2]), fclose(f);
    CR.next = 0, CR.tot = 1; for (int k = 0; k < 3; k++) CR.tot *= (CR.n[k] + IZ_C - 1) / IZ_C;
    for (int i = 0; i < nt_; i++) pthread_create(t + i, nullptr, carried, nullptr); for (int i = 0; i < nt_; i++) pthread_join(t[i], nullptr);
    return 0;
}

int main(int argc, char **argv)
{
    if (argc < 3) return fprintf(stderr, "usage: the head of src/tiny.c\n"), 2;
    const int tm = !strcmp(argv[1], "time"), rd = !strcmp(argv[1], "read");
    if (!strcmp(argv[1], "carry")) return carry(argc, argv);
    if (!tm && !rd && strcmp(argv[1], "train")) die("train, read, carry or time, not", argv[1]);
    char net[200] = "32,48,80,112,128/1,2,1,1,1/1,1,1,0", stem[100] = ""; const char *from = nullptr, *list = nullptr, *box = nullptr; int64_t steps = 20000, warm = 300, save = 1000, every = 1000, valn = 24, workers = 8; double lr = 1e-2, alr = 3e-4, ema = .999, minutes = 0; int muon = 1;
    char p[1400], tmp[1500];
    if (rd) {   /* the net as it was trained */
        snprintf(p, sizeof p, "%s", argv[2]); char *s = strrchr(p, '/'); snprintf(s ? s + 1 : p, 20, "net.txt"); FILE *f = fopen(p, "r"); long long a = 0, b = 0; stem[0] = 0;
        if (!f || fscanf(f, "f %lld q %lld net %199s stem %99s", &a, &b, net, stem) < 3) die("cannot read", p); fclose(f), F = a, Q = b; if (!strcmp(stem, "-")) stem[0] = 0; Q = IZ_C + 32;
    }
    for (int i = tm ? 2 : rd ? 5 : 4; i + 1 < argc; i += 2) {
        const char *k = argv[i], *v = argv[i + 1];
        if (!strcmp(k, "--f")) F = atoll(v); else if (!strcmp(k, "--q")) Q = atoll(v); else if (!strcmp(k, "--net")) snprintf(net, sizeof net, "%s", v); else if (!strcmp(k, "--stem")) snprintf(stem, sizeof stem, "%s", v); else if (!strcmp(k, "--steps")) steps = atoll(v); else if (!strcmp(k, "--lr")) lr = atof(v);
        else if (!strcmp(k, "--alr")) alr = atof(v); else if (!strcmp(k, "--opt")) muon = !strcmp(v, "muon"); else if (!strcmp(k, "--warmup")) warm = atoll(v); else if (!strcmp(k, "--seed")) SEED = (uint64_t)atoll(v); else if (!strcmp(k, "--workers") || !strcmp(k, "--threads")) workers = atoll(v); else if (!strcmp(k, "--save")) save = atoll(v);
        else if (!strcmp(k, "--every")) every = atoll(v); else if (!strcmp(k, "--valn")) valn = atoll(v); else if (!strcmp(k, "--dice")) DICE = atof(v); else if (!strcmp(k, "--grey")) GREY = atof(v); else if (!strcmp(k, "--noise")) NOISE = atof(v); else if (!strcmp(k, "--from")) from = v; else if (!strcmp(k, "--ema")) ema = atof(v);
        else if (!strcmp(k, "--minutes")) minutes = atof(v); else if (!strcmp(k, "--align")) AL = atoll(v); else if (!strcmp(k, "--list")) list = v; else if (!strcmp(k, "--box")) box = v; else if (!strcmp(k, "--rim")) RD.rim = atoll(v), Q = IZ_C + 2 * RD.rim; else if (!strcmp(k, "--vol")) RD.q = atof(v); else die("what is", k);
    }
    if (Q % 16 || Q < 32 || F < 1 || F > 16 || F & (F - 1)) die("--q: a multiple of 16; --f: 1, 2, 4, 8 or 16", nullptr);
    net_parse(net, stem);
    const int64_t P = F * Q, NQ = Q * Q * Q; const double T0 = now(); struct stat sb;
    if (!tm && !rd) {
        FILE *f = fopen(argv[2], "r"); if (!f) die("cannot read", argv[2]); char s[4000]; mkdir(argv[3], 0777);
        while (fgets(s, sizeof s, f)) if (*s != '#' && *s > ' ') { if (NV == MAXV) die("too many volumes", nullptr); open_volume(&V[NV++], s); }
        fclose(f); if (!NV) die("nothing in", argv[2]);
        snprintf(p, sizeof p, "%s/net.txt", argv[3]); if (!(f = fopen(p, "w")) || fprintf(f, "f %lld q %lld net %s stem %s\n", (long long)F, (long long)Q, net, *stem ? stem : "-") < 0 || fclose(f)) die("cannot write", p);
        fflush(stdout);
    }
    PR.name = "tiny", PR.seed = SEED << 20;
    crop z0; crop_alloc(&z0); memset(z0.ct, 0, (size_t)(P * P * P)), memset(z0.t, 0, (size_t)NQ), memset(z0.w, 0, (size_t)NQ), z0.mu = 0, z0.g = 1;
    if (tm) { uint64_t r = 1; for (int64_t i = 0; i < P * P * P; i += 8) { const uint64_t q = rn(&r) | 0x0101010101010101ull; memcpy(z0.ct + i, &q, 8); } for (int64_t i = 0; i < NQ; i++) z0.w[i] = 1, z0.t[i] = (uint8_t)(rn(&r) % 9 ? 0 : 200); z0.mu = 128, z0.g = 1.f / 74; }
    float dum; nt_step_begin(); { nt q = tiny_net(feed(&z0)); nt_out(nt_sum_all(q), &dum); } nt_step_end();
    int64_t np = 0; nt *av = xm(sizeof *av * (size_t)PR.n), *g = xm(sizeof *g * (size_t)PR.n);
    for (int i = 0; i < PR.n; i++) { char nm_[32]; int64_t d[8]; for (int k = 0; k < nt_rank(PR.p[i]); k++) d[k] = nt_dim(PR.p[i], k); snprintf(nm_, sizeof nm_, "ema.%d", PR.id[i]), av[i] = nt_state(nm_, nt_rank(PR.p[i]), d), np += nt_numel(PR.p[i]); }
    if (rd) {
        if (nt_load(argv[2])) die("cannot load", argv[2]);
        PR.p = av; char *at = strrchr(argv[3], '@'); RD.a.k = 1; if (at) *at = 0, RD.a.k = atoi(at + 1);
        if (!(RD.a.ct = nt_arr_open(argv[3]))) die(nt_data_error(), argv[3]);
        nt_arr_cache(RD.a.ct, 4ll << 30), nt_arr_shape(RD.a.ct, RD.dim), RD.out = argv[4], RD.v = (iz){.t = IZ_C, .vc = 1, .sep = '/'}; for (int k = 0; k < 3; k++) RD.v.n[k] = RD.dim[k] / (F * RD.a.k);
        mkdir(RD.out, 0777), snprintf(p, sizeof p, "%s/c", RD.out), mkdir(p, 0777); if (iz_make(RD.out, RD.v.n, IZ_C, (float)RD.q)) die("cannot write into", RD.out);
        int64_t cap = 0; long long b[6] = {0, 0, 0, RD.v.n[0], RD.v.n[1], RD.v.n[2]};
        if (list) { FILE *f = fopen(list, "r"); int c[3]; if (!f) die("cannot read", list); while (fscanf(f, "%d %d %d", c, c + 1, c + 2) == 3) { if (RD.n == cap) RD.at = realloc(RD.at, sizeof *RD.at * (size_t)(cap = cap ? 2 * cap : 1024)); memcpy(RD.at[RD.n++], c, sizeof c); } fclose(f); }
        else {
            if (box && sscanf(box, "%lld,%lld,%lld,%lld,%lld,%lld", b, b + 1, b + 2, b + 3, b + 4, b + 5) != 6) die("--box z,y,x,d,h,w in cells, not", box);
            for (int64_t z = b[0] / IZ_C; z * IZ_C < b[0] + b[3]; z++) for (int64_t y = b[1] / IZ_C; y * IZ_C < b[1] + b[4]; y++) for (int64_t x = b[2] / IZ_C; x * IZ_C < b[2] + b[5]; x++) { if (RD.n == cap) RD.at = realloc(RD.at, sizeof *RD.at * (size_t)(cap = cap ? 2 * cap : 1024)); RD.at[RD.n][0] = (int32_t)z, RD.at[RD.n][1] = (int32_t)y, RD.at[RD.n++][2] = (int32_t)x; }
        }
        slot *s = calloc((size_t)workers, sizeof *s); int64_t nr = 0; double tn = 0;
        for (int i = 0; i < workers; i++) { pthread_t t; crop_alloc(&s[i].c), s[i].y = xm(4 * (size_t)NQ); pthread_create(&t, nullptr, reader, &s[i]), pthread_detach(t); }
        for (;;) {
            int k = -1, left = 0; pthread_mutex_lock(&RD.mu);
            for (;;) { left = 0, k = -1; for (int i = 0; i < workers; i++) { left += s[i].st != 3; if (s[i].st == 1) k = i; } if (k >= 0 || !left) break; pthread_cond_wait(&RD.cv, &RD.mu); }
            pthread_mutex_unlock(&RD.mu); if (k < 0) break;
            const double a = now(); nt_step_begin(); nt_out(tiny_net(feed(&s[k].c)), s[k].y); nt_step_end(); tn += now() - a, nr++;
            pthread_mutex_lock(&RD.mu), s[k].st = 2, pthread_cond_broadcast(&RD.cv), pthread_mutex_unlock(&RD.mu);
        }
        return printf("tiny: %lld cubes of 128 cells, %lld run, %.1f ms each on the card, %.1f s in all\n", (long long)RD.n, (long long)nr, 1e3 * tn / fmax((double)nr, 1), now() - T0), 0;
    }
    nt_opt o = {0}; nt_opt_init(&o, muon ? NT_MUON : NT_ADAMW, PR.n, PR.p); o.wd = .01;
    int64_t s0 = 0; snprintf(p, sizeof p, "%s/last.nwc", tm ? "." : argv[3]), snprintf(tmp, sizeof tmp, "%s.tmp", p);
    if (!tm && !stat(p, &sb)) { if (nt_load_opt(p, &o)) die("cannot load", p); s0 = (int64_t)o.t; }
    else if (from) { if (nt_load(from)) die("cannot load", from); nt_step_begin(); for (int i = 0; i < PR.n; i++) nt_assign(PR.p[i], av[i]); nt_step_end(); }
    fprintf(stderr, "tiny: %.2f M parameters from %s, %lld voxels a cell, crops of %lld^3 voxels, %lld^3 cells, %.0f G multiply-adds forward, from step %lld\n", (double)np * 1e-6, from ? from : "random numbers", (long long)F, (long long)P, (long long)Q, N24_MAC * 1e-9, (long long)s0), formats("tiny", from || s0);
    FILE *lf = nullptr, *vf = nullptr; crop *vc = nullptr; float *y_ = xm(4 * (size_t)NQ); int64_t *hs = xm(8 * 65536);
    if (tm) steps = 12, save = every = 1 << 30;
    else {
        char q[1400]; snprintf(q, sizeof q, "%s/train.tsv", argv[3]), lf = fopen(q, "a"), snprintf(q, sizeof q, "%s/val.tsv", argv[3]), vf = fopen(q, "a"); if (!lf || !vf) die("cannot write into", argv[3]);
        LD.cap = (uint64_t)workers + 4, LD.head = LD.next = (uint64_t)s0, LD.c = calloc(LD.cap, sizeof *LD.c); for (uint64_t i = 0; i < LD.cap; i++) crop_alloc(&LD.c[i]);
        int any = 0; for (int i = 0; i < NV; i++) any |= V[i].nh[1] > 0; if (!any) valn = 0;
        vc = calloc((size_t)valn + 1, sizeof *vc); for (int i = 0; i < valn; i++) crop_alloc(&vc[i]), crop_make((uint64_t)i, 1, &vc[i]);
        for (int i = 0; i < workers; i++) { pthread_t t; pthread_create(&t, nullptr, loader, nullptr), pthread_detach(t); }
        if (valn) printf("%lld val places ready, %.0f s\n", (long long)valn, now() - T0), fflush(stdout);
    }
    double sum[3] = {0}, sn = 0, tw = 0;
    for (int64_t s = s0; s < steps; s++) {
        const double a = now(); crop *c = &z0;
        if (!tm) { pthread_mutex_lock(&LD.mu); c = &LD.c[LD.head % LD.cap]; while (!c->ready) pthread_cond_wait(&LD.cv, &LD.mu); pthread_mutex_unlock(&LD.mu); }
        const double b = now(); float loss, gn, pt[2];
        o.lr = lr * (s < warm ? (double)(s + 1) / (double)warm : .01 + .99 * .5 * (1 + cos(M_PI * (double)(s - warm) / fmax((double)(steps - warm), 1)))), o.adam_lr = muon ? alr * o.lr / lr : o.lr;
        const float da = (float)(1 - fmin(ema, (double)(s + 1) / (double)(s + 100)));
        nt_step_begin();
        nt y = tiny_net(feed(c)), pr[2], L = loss_of(y, c, pr);
        nt_grad(L, PR.n, PR.p, g);
        nt n2 = nullptr; for (int i = 0; i < PR.n; i++) { nt q = nt_sum_all(nt_square(nt_cast(g[i], NT_F32))); n2 = n2 ? nt_add(n2, q) : q; }
        nt G = nt_sqrt(n2), k = nt_min(nt_const(1), nt_div(nt_const(10), nt_adds(G, 1e-12))); for (int i = 0; i < PR.n; i++) g[i] = nt_mul(g[i], k);
        nt_opt_step(&o, g);
        nt dw = nt_input(NT_F32, 0, nullptr, &da); for (int i = 0; i < PR.n; i++) nt_assign(av[i], nt_add(av[i], nt_mul(nt_sub(PR.p[i], av[i]), dw)));
        nt_out(L, &loss), nt_out(G, &gn), nt_out(pr[0], &pt[0]), nt_out(pr[1], &pt[1]);
        nt_step_end();
        const double e = now(); if (!isfinite(loss) || !isfinite(gn)) die("loss or gradient not finite", nullptr);
        if (tm) { printf("step %lld loss %.4f, %.0f ms\n", (long long)s + 1, (double)loss, (e - b) * 1e3), fflush(stdout); continue; }
        fprintf(lf, "%lld\t%.4f\t%.4f\t%.4f\t%.0f\t%.0f\t%.3g\t%s\t%lld\t%lld\t%lld\t%.4f\n", (long long)s + 1, (double)loss, (double)pt[0], (double)pt[1], (e - b) * 1e3, (b - a) * 1e3, (double)gn, V[c->vol].name, (long long)c->o[0], (long long)c->o[1], (long long)c->o[2], c->ink);
        sum[0] += loss, sum[1] += pt[0], sum[2] += pt[1], tw += b - a, sn++;
        if ((s + 1) % 100 == 0) fflush(lf), printf("step %lld loss %.4f (ce %.4f, dice %.3f), %.0f ms, waited %.0f\n", (long long)s + 1, sum[0] / sn, sum[1] / sn, sum[2] / sn, (e - b) * 1e3, 1e3 * tw / sn), fflush(stdout), sum[0] = sum[1] = sum[2] = sn = tw = 0;
        pthread_mutex_lock(&LD.mu), c->ready = 0, LD.head++, pthread_cond_broadcast(&LD.cv), pthread_mutex_unlock(&LD.mu);
        const int stop = s + 1 == steps || (minutes > 0 && now() - T0 > 60 * minutes);
        if ((s + 1) % save == 0 || stop) if (nt_save_opt(tmp, &o) || rename(tmp, p)) die("cannot write", p);
        if (valn && ((s + 1) % every == 0 || stop)) {
            nt *q = PR.p; PR.p = av; printf("== val at %lld:", (long long)s + 1), fprintf(vf, "%lld", (long long)s + 1);
            float **ys = xm(sizeof *ys * (size_t)valn); for (int i = 0; i < valn; i++) { ys[i] = xm(4 * (size_t)NQ); nt_step_begin(); nt_out(tiny_net(feed(&vc[i])), ys[i]); nt_step_end(); }
            PR.p = q;
            for (int v = 0; v < NV; v++) if (V[v].nh[1]) { double r[4]; memset(hs, 0, 8 * 65536); for (int i = 0; i < valn; i++) if (vc[i].vol == v) count(&vc[i], ys[i], hs); score(hs, r); printf(" %s r %.3f AUC %.3f dice %.3f (ink %.3f);", V[v].name, r[0], r[1], r[2], r[3]), fprintf(vf, "\t%s\t%.4f\t%.4f\t%.4f\t%.4f", V[v].name, r[0], r[1], r[2], r[3]); }
            for (int i = 0; i < valn; i++) free(ys[i]); free(ys), printf("\n"), fflush(stdout), fputc('\n', vf), fflush(vf);
        }
        if (stop) break;
    }
    if (lf) fclose(lf), fclose(vf);
    (void)y_;
    return 0;
}
