/* wsm: the winding surface model v3 (wsmnet.h) over a scan at about 9.6 um: the phase that grows by one from each papyrus sheet to the next, up to a constant and a sign a tile.

     wsm ref CKPT DIR
        the net on DIR/ct.u8 (S^3) against tools/wsmref.py's PyTorch outputs there: max |d| and relative rms of each
     wsm tiles CKPT SRC NZ NY NX OUTDIR [--org Z,Y,X] [--side 192] [--overlap 38] [--shift Z,Y,X] [--batch 1] [--tta LIST] [--rope 0|1] [--grid 16] [--qscale 0] [--minfg .001] [--zt A,B] [--where MASK] [--dry N] [--mag SIDE] [--fine SRC2] [--only FILE] [--pack 0|1] [--sums 0|1]
               [--wide FILE@BYTES --wdim NZ,NY,NX --worg Z,Y,X]
        side^3 tiles, side - overlap apart, of the box NZ x NY x NX at --org of SRC (a u8 zarr's directory, or a raw u8 file that is the box; FILE@BYTES: the box begins so far into it). Tiles with less papyrus than
        --minfg are skipped, and with --where (a line "mask F NZ NY NX", then bytes: the scan's level F times smaller) those under 1/200 of the mask; tiles whose file is there are kept (a rerun goes on). --shift moves the grid's inner origins (0 .. side - overlap - 1 each).
        --tta: orientations to run, each a number 0..47 (k = 8 perm + flips; flips bit 0 z, 1 y, 2 x; perm 0 zyx 1 zxy 2 yzx 3 yxz 4 xzy 5 xyz), commas and a-b; default 0. The outputs are
        turned back. Orientation k goes to OUTDIR (k = 0) or OUTDIR/tKK.
        --mag SIDE (even, under --side): a tile is SIDE^3 of the scan, magnified to --side^3 for the net (trilinear), which cannot count sheets under some 13 voxels apart; --overlap and --shift are in the
        scan's voxels, and what is written is brought back to the scan: a tile of side SIDE for tools/uw. --fine: SRC2, the same scan at twice the
        resolution, is read in place of the magnified SRC (SIDE half of --side). --only: just the tiles whose idx FILE lists.
        --dry N: N tiles are run and nothing is written (timing).
        --wide: CKPT is v4's (wsm4net.h), which also sees what lies round a tile, twice as wide: FILE, raw u8, NZ x NY x NX of the same scan at twice the voxel; the box's first voxel lies at Z,Y,X
        of it (>= 48 of them before and after the box, or black is seen there). With --mag the surroundings are magnified alike. What is written is as v3's, the phase brought within half a turn of a mean of 0.
        A tile's file tNNNNNNN.bin, at half resolution, C order: the phase i16 (turns x 2048), the band u8 (255 x probability), u8 1 where any voxel of the 2^3 is not 0.
        --sums 1: at the end the largest sum every layer's products can reach on these tiles, a bound, beside f16's end (docs/unroll.md, the second rule for number formats)
        --pack 1: the same without loss at a third of the size (src/wsmtile.h); `uw vote` and `wsm fuse` read either, for other tools `wsm unpack` makes them plain.
        tiles.tsv: idx gz gy gx oz oy ox (box voxels), as tools/uw reads it.
     wsm serve CKPT
        many such jobs by one process, which loads the net and compiles once: each line it reads is "SRC NZ NY NX OUTDIR [options]" (no blanks in a name), as after `wsm tiles CKPT`, and the "wsm tiles:" line
        says that a job's files are all there. A job that fails ends the process. What is written is the same to the byte.
     wsm unpack DIR...
        the packed tiles in DIR made plain, in place
     wsm fuse HOW OUTDIR DIR...
        the same tiles in several orientations (DIR... of wsm tiles --tta) made one: each gets the sign and the offset that bring it onto the others (a phase is known up to both), then
        mean: the plain mean; circ: the mean modulo a turn, on the first one's turn; med: the median; vote: the mean modulo a turn, on the median's turn. The band is the mean.
     wsm cubes CKPT DIR N [--v4 1]
        the net on N cubes of 192^3 one after the other (DIR/ct.u8), for tests: DIR/v3.ph.f32 the phase and v3.bd.f32 the band's probability, both [N][96^3]. --v4 1: CKPT is v4's (wsm4net.h);
        DIR/ctx.u8 holds what lies round each cube at twice the voxel, 192^3 with the cube in its middle; v4.ph.f32, v4.bd.f32, and v4.co.f32, the coarse field over it, [N][48^3], in the phase's turns.
   A tile is standardised by its own voxels > 0, on the device. */
#include <dirent.h>
#include <pthread.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include "nt_data.h"
#include "wsmnet.h"
#include "wsm4net.h"
#include "wsmtile.h"

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (double)t.tv_sec + (double)t.tv_nsec * 1e-9; }
static _Noreturn void die(const char *m, const char *a) { fprintf(stderr, "wsm: %s %s\n", m, a ? a : ""); exit(1); }
static void *xm(size_t n) { void *p = malloc(n ? n : 1); if (!p) die("out of memory", nullptr); return p; }

/* a tile's standardisation over its voxels > 0 (vc_reader's Normalize("zscore", nonzero): the population's deviation): the share > 0; ms = mean, 1 / sd */
static double stats(const uint8_t *u, int64_t n, float ms[2])
{
    int64_t h[4][256] = {0};
    for (int64_t i = 0; i + 3 < n; i += 4) h[0][u[i]]++, h[1][u[i + 1]]++, h[2][u[i + 2]]++, h[3][u[i + 3]]++;   /* (n is a multiple of 4) */
    double c = 0, m = 0, q = 0;
    for (int v = 1; v < 256; v++) {
        const double k = (double)(h[0][v] + h[1][v] + h[2][v] + h[3][v]);
        c += k, m += k * v, q += k * v * v;
    }
    ms[0] = 0, ms[1] = 0;
    if (c <= 0) return 0;
    m /= c, ms[0] = (float)m, ms[1] = (float)(1 / fmax(sqrt(fmax(q / c - m * m, 0)), 1e-6));
    return c / (double)n;
}
/* the net's input from bytes: u [B][1][S^3], ms [B][2] */
static nt netin(const uint8_t *u, const float *ms, int64_t B, int64_t S, nt *fg)
{
    nt t = nt_input_ref(NT_U8, 5, (int64_t[]){B, 1, S, S, S}, u), m = nt_reshape(nt_input(NT_F32, 2, (int64_t[]){B, 2}, ms), 5, (int64_t[]){B, 2, 1, 1, 1});
    nt v = nt_cast(t, NT_F32);
    *fg = nt_cast(nt_gt(v, nt_const(0)), NT_F32);
    return nt_mul(nt_mul(nt_sub(v, wsl(m, 1, 0, 1)), wsl(m, 1, 1, 2)), *fg);
}

/* ---- ref ---- */
static float *rd(const char *dir, const char *nm, int64_t n)
{
    char p[1100];
    snprintf(p, sizeof p, "%s/%s.f32", dir, nm);
    FILE *f = fopen(p, "rb");
    if (!f) return nullptr;
    float *v = xm(4 * (size_t)n);
    const size_t r = fread(v, 4, (size_t)n, f);
    fclose(f);
    if (r != (size_t)n) die("short:", p);
    return v;
}
static int cmp(const char *dir, const char *nm, const float *a, int64_t n, double lim)
{
    float *r = rd(dir, nm, n);
    if (!r) return printf("  %-20s no reference\n", nm), 1;
    double md = 0, mr = 0, sd = 0, sr = 0;
    for (int64_t i = 0; i < n; i++) {
        const double d = fabs((double)a[i] - r[i]);
        md = fmax(md, d), mr = fmax(mr, fabs(r[i])), sd += d * d, sr += (double)r[i] * r[i];
    }
    free(r);
    const double rel = sqrt(sd / (sr > 0 ? sr : 1));
    printf("  %-20s max |d| %.3e (max |ref| %.3e)  rel rms %.3e %s\n", nm, md, mr, rel, rel < lim ? "ok" : "FAIL");
    return !(rel < lim);
}
/* v3's attention adds its products up in f16, not f32: a tile in 5 % less time, no further from full precision (docs/unroll.md; --sums tells how far its sums stay from f16's end).
   Not v4's, whose sums nobody has looked at. NWC_ATTN_F16 set by hand holds */
static void attn16(int v4)
{
    static int ours;
    if (getenv("NWC_ATTN_F16") && !ours) return;
    if (v4 || !strcmp(getenv("NWC_PREC"), "f32")) unsetenv("NWC_ATTN_F16"), ours = 0;
    else setenv("NWC_ATTN_F16", "1", 1), ours = 1;
}
static int cmd_ref(int argc, char **argv)
{
    if (argc < 4) return fprintf(stderr, "usage: wsm ref CKPT DIR\n"), 2;
    attn16(0);
    char p[1100];
    snprintf(p, sizeof p, "%s/ct.u8", argv[3]);
    FILE *f = fopen(p, "rb");
    if (!f) die("no", p);
    fseek(f, 0, SEEK_END);
    const int64_t N = ftell(f), S = llround(cbrt((double)N)), T = (S / 8) * (S / 8) * (S / 8), H3 = N / 8;
    rewind(f);
    uint8_t *u = xm((size_t)N);
    if (fread(u, 1, (size_t)N, f) != (size_t)N) die("short:", p);
    fclose(f);
    float ms[2], cs[2], *x = xm(4 * N), *tok = xm(4 * T * W_EMB), *feat = xm(4 * 32 * N), *band = xm(4 * N), *Q = xm(4 * 5 * N), *p96 = xm(4 * H3), *d96 = xm(4 * H3);
    stats(u, N, ms);
    nt_step_begin();
    nt fg, xi = netin(u, ms, 1, S, &fg);
    const wsm_trunk t = wsm_net(xi, 1);
    const wsm_heads h = wsm_out(&t, fg);
    nt q = wsm_q(&t);
    if (wsm_load(argv[2])) return 1;
    nt_out(xi, x), nt_out(nt_transpose(nt_reshape(t.tok, 3, (int64_t[]){1, W_EMB, T}), 1, 2), tok), nt_out(t.feat, feat), nt_out(h.band, band), nt_out(q, Q);
    nt_out(h.p96, p96), nt_out(h.d96, d96), nt_out(h.cs, cs);
    nt_step_end();
    const char *e = getenv("WSM_REFTOL");
    const double lim = e ? atof(e) : 1e-3;
    int bad = cmp(argv[3], "x", x, N, lim) + cmp(argv[3], "x_norm_patchtokens", tok, T * W_EMB, lim) + cmp(argv[3], "dec_feat", feat, 32 * N, lim) + cmp(argv[3], "band", band, N, lim) +
              cmp(argv[3], "Q", Q, 5 * N, lim) + cmp(argv[3], "phi_96", p96, H3, lim) + cmp(argv[3], "phasor_delta_96", d96, H3, lim);
    const double c = atan2(cs[1], cs[0]) / (2 * M_PI);
    for (int64_t i = 0; i < H3; i++) p96[i] = (float)(p96[i] - c + d96[i]);
    bad += cmp(argv[3], "phase", p96, H3, lim);
    printf("wsm ref: %s\n", bad ? "FAIL" : "ok");
    return bad != 0;
}

/* ---- orientations ---- */
static const int PERM[6][3] = {{0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}};
/* dst's voxel (a, b, c) reads src: axis PERM[k / 8][i] of src runs with axis i of dst, backwards where src's axis is flipped; inv: the other way round */
#define ORIENT(NAME, TYPE)                                                                                                          \
static void NAME(const TYPE *src, TYPE *dst, int64_t S, int k, int inv)                                                             \
{                                                                                                                                   \
    if (!k) { memcpy(dst, src, sizeof *src * (size_t)(S * S * S)); return; }                                                        \
    const int64_t st[3] = {S * S, S, 1};                                                                                            \
    int64_t o = 0, d[3];                                                                                                            \
    for (int i = 0; i < 3; i++) {                                                                                                   \
        const int a = PERM[k / 8][i], fl = k >> a & 1;                                                                              \
        d[i] = fl ? -st[a] : st[a];                                                                                                 \
        if (fl) o += st[a] * (S - 1);                                                                                               \
    }                                                                                                                               \
    for (int64_t a = 0, j = 0; a < S; a++)                                                                                          \
        for (int64_t b = 0; b < S; b++) {                                                                                           \
            int64_t i = o + a * d[0] + b * d[1];                                                                                    \
            if (inv) for (int64_t c = 0; c < S; c++, i += d[2]) dst[i] = src[j++];                                                  \
            else for (int64_t c = 0; c < S; c++, i += d[2]) dst[j++] = src[i];                                                      \
        }                                                                                                                           \
}
ORIENT(orient_u8, uint8_t)
ORIENT(orient_f, float)

/* ---- tiles ---- */
/* a cube of N^3 on another grid over the same space, linear between voxels' middles (a: the places a new voxel takes from) */
#define RESAMPLE(NAME, TYPE, ROUND)                                                                                                 \
static void NAME(const TYPE *u, int64_t N, TYPE *o, int64_t M)                                                                      \
{                                                                                                                                   \
    int64_t j[512];                                                                                                                 \
    float t[512], *a = xm(4 * (size_t)(M * N)), *b = xm(4 * (size_t)(N * M * M));                                                    \
    for (int64_t i = 0; i < M; i++) { const double c = fmin(fmax(((double)i + .5) * (double)N / (double)M - .5, 0), (double)N - 1.001); j[i] = (int64_t)c, t[i] = (float)(c - (double)j[i]); }   \
    for (int64_t z = 0; z < N; z++) {                                                                                               \
        for (int64_t y = 0; y < N; y++) for (int64_t x = 0; x < M; x++) { const TYPE *q = u + (z * N + y) * N + j[x]; a[y * M + x] = (float)q[0] + t[x] * ((float)q[1] - (float)q[0]); }              \
        for (int64_t y = 0; y < M; y++) for (int64_t x = 0; x < M; x++) { const float *q = a + j[y] * M + x; b[(z * M + y) * M + x] = q[0] + t[y] * (q[M] - q[0]); }                                   \
    }                                                                                                                               \
    for (int64_t z = 0; z < M; z++) for (int64_t i = 0; i < M * M; i++) { const float *q = b + j[z] * M * M + i; o[z * M * M + i] = (TYPE)(q[0] + t[z] * (q[M * M] - q[0]) + ROUND); }                  \
    free(a), free(b);                                                                                                               \
}
RESAMPLE(resample_u8, uint8_t, .5f)
RESAMPLE(resample_f, float, 0)
enum { SLOTS = 4, MAXB = 16 };
typedef struct { int64_t o[3], g[3], idx; int k; } tile;
typedef struct {
    int st, n;   /* 0 free, 1 read, 2 run; n tiles, 0: the end */
    tile t[MAXB];
    uint8_t *u, *w, *bd, *fg;
    float ms[2 * MAXB], m2[2 * MAXB], cs[2 * MAXB], *ph, sum[2 * W_MSUM];
} slot;
typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t cv;
    slot s[SLOTS];
    int fail, B, dry, pack;
    int64_t S, H, P, Q, n[3], org[3], nt, nrun, nskip, nkeep;
    tile *t;
    nt_arr *arr, *fine;
    const uint8_t *crop;
    const char *dir;
    const uint8_t *wide;   /* --wide */
    int64_t wn[3], wo[3];
    const uint8_t *mk;   /* --where */
    int64_t mf, mn[3];
    double minfg, tread, tprep, tpost;
    FILE *tsv[48];
} run;
static int wait_st(run *r, slot *s, int st)
{
    pthread_mutex_lock(&r->mu);
    while (s->st != st && !r->fail) pthread_cond_wait(&r->cv, &r->mu);
    const int ok = !r->fail;
    pthread_mutex_unlock(&r->mu);
    return ok;
}
static void set_st(run *r, slot *s, int st)
{
    pthread_mutex_lock(&r->mu);
    if (st < 0) r->fail = 1;
    else s->st = st;
    pthread_cond_broadcast(&r->cv), pthread_mutex_unlock(&r->mu);
}
static void tpath(const run *r, const tile *t, char *p, size_t n)
{
    if (t->k) snprintf(p, n, "%s/t%02d/t%07lld.bin", r->dir, t->k, (long long)t->idx);
    else snprintf(p, n, "%s/t%07lld.bin", r->dir, (long long)t->idx);
}
static void row(run *r, const tile *t)
{
    if (r->dry) return;
    fprintf(r->tsv[t->k], "%lld\t%lld\t%lld\t%lld\t%lld\t%lld\t%lld\n", (long long)t->idx, (long long)t->g[0], (long long)t->g[1], (long long)t->g[2], (long long)t->o[0], (long long)t->o[1], (long long)t->o[2]);
    fflush(r->tsv[t->k]);
}
/* the share of a tile inside the mask of --where is over 1/200 */
static int wanted(const run *r, const tile *t)
{
    if (!r->mk) return 1;
    int64_t a[3], b[3], c = 0, n = 0;
    for (int k = 0; k < 3; k++) a[k] = (r->org[k] + t->o[k]) / r->mf, b[k] = (r->org[k] + t->o[k] + r->S + r->mf - 1) / r->mf;
    for (int64_t z = a[0]; z < b[0]; z++) for (int64_t y = a[1]; y < b[1]; y++) for (int64_t x = a[2]; x < b[2]; x++)
        n++, c += z < r->mn[0] && y < r->mn[1] && x < r->mn[2] && r->mk[(z * r->mn[1] + y) * r->mn[2] + x];
    return 200 * c > n;
}
/* P^3 of the raw box at o, 0 past its ends (grid's last tile may read one plane past it) */
static void cut(const run *r, const int64_t *o, int64_t P, uint8_t *d)
{
    const int64_t *n = r->n, w = n[2] - o[2] < P ? n[2] - o[2] : P;
    for (int64_t a = 0; a < P; a++)
        for (int64_t b = 0; b < P; b++, d += P) {
            const int in = o[0] + a < n[0] && o[1] + b < n[1];
            if (in) memcpy(d, r->crop + ((o[0] + a) * n[1] + o[1] + b) * n[2] + o[2], (size_t)w);
            memset(d + (in ? w : 0), 0, (size_t)(in ? P - w : P));
        }
}
/* P^3 of the wide box round the tile at o, whose own P^3 voxels are its middle (P / 2)^3; black past its ends */
static void around(const run *r, const int64_t *o, int64_t P, uint8_t *d)
{
    const int64_t *n = r->wn, z0 = r->wo[0] + o[0] / 2 - P / 4, y0 = r->wo[1] + o[1] / 2 - P / 4, x0 = r->wo[2] + o[2] / 2 - P / 4, a = x0 < 0 ? -x0 : 0, b = x0 + P > n[2] ? n[2] - x0 : P;
    memset(d, 0, (size_t)(P * P * P));
    for (int64_t z = 0; z < P; z++)
        for (int64_t y = 0; y < P; y++)
            if (z0 + z >= 0 && z0 + z < n[0] && y0 + y >= 0 && y0 + y < n[1] && b > a) memcpy(d + (z * P + y) * P + a, r->wide + ((z0 + z) * n[1] + y0 + y) * n[2] + x0 + a, (size_t)(b - a));
}
static void *reader(void *v)
{
    run *r = v;
    const int64_t S = r->S, S3 = S * S * S, P = r->P;   /* (P: what is read; S: what the net sees) */
    uint8_t *raw = xm((size_t)S3), *own = P == S ? raw : xm((size_t)(P * P * P)), *wd = r->wide ? xm((size_t)S3) : nullptr, *wp = P == S || !wd ? wd : xm((size_t)(P * P * P));
    int64_t have = -1;
    double fgs = 0;
    float ms[2] = {0, 0}, m2[2] = {0, 0};
    int k = 0, n = 0;
    for (int64_t i = 0; i < r->nt && !(r->dry && r->nrun + n >= r->dry); i++) {
        const tile *t = r->t + i;
        if (!wanted(r, t)) { r->nskip++; continue; }
        slot *s = &r->s[k];
        if (!n && !wait_st(r, s, 0)) goto out;
        char p[1200];
        struct stat sb;
        tpath(r, t, p, sizeof p);
        if (!r->dry && !stat(p, &sb) && (sb.st_size == 4 * r->Q * r->Q * r->Q || r->pack)) { r->nkeep++, row(r, t); continue; }
        double t0 = now();
        if (have != t->idx) {
            if (r->fine) {
                if (nt_arr_read(r->fine, (int64_t[]){2 * (r->org[0] + t->o[0]), 2 * (r->org[1] + t->o[1]), 2 * (r->org[2] + t->o[2]), S, S, S}, NT_D_U8, raw)) { fprintf(stderr, "wsm: read: %s\n", nt_data_error()), set_st(r, s, -1); goto out; }
            } else if (r->arr) {
                if (nt_arr_read(r->arr, (int64_t[]){r->org[0] + t->o[0], r->org[1] + t->o[1], r->org[2] + t->o[2], P, P, P}, NT_D_U8, own)) { fprintf(stderr, "wsm: read: %s\n", nt_data_error()), set_st(r, s, -1); goto out; }
            } else cut(r, t->o, P, own);
            if (P != S && !r->fine) resample_u8(own, P, raw, S);
            have = t->idx, r->tread += now() - t0, t0 = now();
            fgs = stats(raw, S3, ms);
            if (wd && fgs > r->minfg) { around(r, t->o, P, wp); if (P != S) resample_u8(wp, P, wd, S); stats(wd, S3, m2); }
        }
        if (fgs <= r->minfg) { r->nskip++; continue; }
        if (wd) orient_u8(wd, s->w + n * S3, S, t->k, 0), s->m2[2 * n] = m2[0], s->m2[2 * n + 1] = m2[1];
        orient_u8(raw, s->u + n * S3, S, t->k, 0);
        s->ms[2 * n] = ms[0], s->ms[2 * n + 1] = ms[1], s->t[n++] = *t;
        r->tprep += now() - t0;
        if (n == r->B) s->n = n, set_st(r, s, 1), k = (k + 1) % SLOTS, n = 0;
    }
    if (n) r->s[k].n = n, set_st(r, &r->s[k], 1), k = (k + 1) % SLOTS;
    if (wait_st(r, &r->s[k], 0)) r->s[k].n = 0, set_st(r, &r->s[k], 1);
out:
    if (own != raw) free(own);
    if (wp != wd) free(wp);
    free(raw), free(wd);
    return nullptr;
}
static float SUM[2 * W_MSUM];   /* (--sums: the largest over the tiles) */
static _Atomic int NSUM;
static void *writer(void *v)
{
    run *r = v;
    const int64_t H = r->H, H3 = H * H * H, Q = r->Q, Q3 = Q * Q * Q;
    float *ph = xm(4 * (size_t)H3), *phq = xm(4 * (size_t)Q3);
    uint8_t *bq = xm((size_t)Q3), *fq = xm((size_t)Q3);
    int16_t *q = xm(2 * (size_t)H3);
    uint8_t *b = xm((size_t)H3), *f = xm((size_t)H3);
    char p[1200], tmp[1210];
    for (int k = 0;; k = (k + 1) % SLOTS) {
        slot *s = &r->s[k];
        if (!wait_st(r, s, 2) || !s->n) break;
        const double t0 = now();
        for (int i = 0; i < 2 * NSUM; i++) SUM[i] = s->sum[i] > SUM[i] || s->sum[i] != s->sum[i] ? s->sum[i] : SUM[i];
        for (int i = 0; i < s->n; i++) {
            const tile *t = s->t + i;
            float c = (float)(atan2(s->cs[2 * i + 1], s->cs[2 * i]) / (2 * M_PI));
            if (r->wide) { double m = 0; for (int64_t j = 0; j < H3; j++) m += s->ph[i * H3 + j]; c += (float)rint(m / (double)H3 - c); }   /* (v4's field has its zero in the wide cube: whole turns off, for the file's +-15.9) */
            orient_f(s->ph + i * H3, ph, H, t->k, 1), orient_u8(s->bd + i * H3, b, H, t->k, 1), orient_u8(s->fg + i * H3, f, H, t->k, 1);
            const float *po = ph;
            const uint8_t *bo = b, *fo = f;
            if (Q != H) resample_f(ph, H, phq, Q), resample_u8(b, H, bq, Q), resample_u8(f, H, fq, Q), po = phq, bo = bq, fo = fq;   /* (the mask's 0 and 1: 1 where half the cell or more) */
            for (int64_t j = 0; j < Q3; j++) q[j] = (int16_t)lrintf(fminf(fmaxf(po[j] - c, -15.9f), 15.9f) * 2048);
            r->nrun++;
            if (r->dry) continue;
            tpath(r, t, p, sizeof p), snprintf(tmp, sizeof tmp, "%s.tmp", p);
            FILE *o = fopen(tmp, "wb");
            uint8_t *z = nullptr;
            const size_t zn = r->pack ? wt_pack(q, bo, fo, (size_t)Q, &z) : 0;
            const int ok = o && (r->pack ? zn && fwrite(z, 1, zn, o) == zn : fwrite(q, 2, (size_t)Q3, o) == (size_t)Q3 && fwrite(bo, 1, (size_t)Q3, o) == (size_t)Q3 && fwrite(fo, 1, (size_t)Q3, o) == (size_t)Q3);
            free(z);
            if (!ok || fclose(o) || rename(tmp, p)) {
                fprintf(stderr, "wsm: cannot write %s\n", p), set_st(r, s, -1);
                goto out;
            }
            row(r, t);
        }
        r->tpost += now() - t0;
        set_st(r, s, 0);
    }
out:
    free(ph), free(q), free(b), free(f), free(phq), free(bq), free(fq);
    return nullptr;
}
/* a step on a slot's tiles (always B of them: a short last batch runs with what lay there) */
static void launch(const run *r, slot *s, const char *ckpt)
{
    static int loaded;
    const int64_t B = r->B, S = r->S;
    const int k2[3] = {2, 2, 2};
    nt_step_begin();
    W_NSUM = 0;
    nt fg, x = netin(s->u, s->ms, B, S, &fg), ph, band, cs;
    if (r->wide) {
        nt f2, x2 = netin(s->w, s->m2, B, S, &f2);
        const wsm4_heads h = wsm4_net(x, fg, wsm4_coarse(x2, nullptr), (int[]){(int)S / 32, (int)S / 32, (int)S / 32});
        ph = nt_avg_pool(h.phi, k2, k2, nullptr), band = h.band, cs = h.cs;
    } else {
        const wsm_trunk t = wsm_net(x, 1);
        const wsm_heads h = wsm_out(&t, fg);
        ph = nt_add(h.p96, h.d96), band = h.band, cs = h.cs;
    }
    if (W_NSUM) nt_out(nt_concat(2 * W_NSUM, W_SUMV, 0), s->sum), NSUM = W_NSUM;
    if (!loaded && strcmp(ckpt, "-") && wsm_load(ckpt)) exit(1);   /* (-: no weights, timing only) */
    loaded = 1;
    nt_out(ph, s->ph), nt_out(cs, s->cs);
    nt_out_u8(nt_cast(nt_adds(nt_muls(nt_avg_pool(nt_sigmoid(band), k2, k2, nullptr), 255), .5), NT_U8), s->bd);
    nt_out_u8(nt_gt(nt_avg_pool(fg, k2, k2, nullptr), nt_const(0)), s->fg);
    nt_step_end_async();
}
static int grid(int64_t n, int64_t S, int64_t st, int64_t sh, int64_t *o)
{
    int c = 0;
    o[c++] = 0;
    for (int64_t p = sh ? sh : st; p < n - S; p += st) o[c++] = p;
    if (n > S) o[c++] = n - S + ((n - S) & 1 & (st % 2 == 0));   /* (even origins: half-resolution voxels meet; the last tile may read one plane past the box) */
    return c;
}
static int cmd_tiles(int argc, char **argv)
{
    if (argc < 8) return fprintf(stderr, "usage: wsm tiles CKPT SRC NZ NY NX OUTDIR [options]: the head of src/wsm.c\n"), 2;
    run r = {.S = 192, .B = 1, .n = {atoll(argv[4]), atoll(argv[5]), atoll(argv[6])}, .dir = argv[7], .minfg = .001};
    int64_t ov = 38, sh[3] = {0}, za = 0, zb = 1 << 30;
    int ks[48] = {0}, nk = 1;
    const char *only = nullptr, *fine = nullptr, *wide = nullptr;
    for (int i = 8; i + 1 < argc; i += 2) {
        const char *a = argv[i], *v = argv[i + 1];
        long long q[3];
        if (!strcmp(a, "--side")) r.S = atoll(v);
        else if (!strcmp(a, "--mag")) r.P = atoll(v);
        else if (!strcmp(a, "--only")) only = v;
        else if (!strcmp(a, "--fine")) fine = v;
        else if (!strcmp(a, "--wide")) wide = v;
        else if (!strcmp(a, "--wdim") && sscanf(v, "%lld,%lld,%lld", q, q + 1, q + 2) == 3) for (int j = 0; j < 3; j++) r.wn[j] = q[j];
        else if (!strcmp(a, "--worg") && sscanf(v, "%lld,%lld,%lld", q, q + 1, q + 2) == 3) for (int j = 0; j < 3; j++) r.wo[j] = q[j];
        else if (!strcmp(a, "--overlap")) ov = atoll(v);
        else if (!strcmp(a, "--batch")) r.B = atoi(v);
        else if (!strcmp(a, "--rope")) W_ROPE = atoi(v);
        else if (!strcmp(a, "--sums")) W_SUMS = atoi(v);
        else if (!strcmp(a, "--qscale")) W_QS = (float)atof(v);
        else if (!strcmp(a, "--grid")) W_GRID = atoi(v);
        else if (!strcmp(a, "--minfg")) r.minfg = atof(v);
        else if (!strcmp(a, "--where")) {
            FILE *f = fopen(v, "rb");
            long long m[4];
            if (!f || fscanf(f, "mask %lld %lld %lld %lld", m, m + 1, m + 2, m + 3) != 4 || fgetc(f) != '\n') die("no mask", v);
            const size_t N = (size_t)(m[1] * m[2] * m[3]);
            uint8_t *b = xm(N);
            if (fread(b, 1, N, f) != N) die("short:", v);
            fclose(f), r.mk = b, r.mf = m[0];
            for (int j = 0; j < 3; j++) r.mn[j] = m[j + 1];
        }
        else if (!strcmp(a, "--dry")) r.dry = atoi(v);
        else if (!strcmp(a, "--pack")) r.pack = atoi(v);
        else if (!strcmp(a, "--org") && sscanf(v, "%lld,%lld,%lld", q, q + 1, q + 2) == 3) for (int j = 0; j < 3; j++) r.org[j] = q[j];
        else if (!strcmp(a, "--shift") && sscanf(v, "%lld,%lld,%lld", q, q + 1, q + 2) == 3) for (int j = 0; j < 3; j++) sh[j] = q[j];
        else if (!strcmp(a, "--zt") && sscanf(v, "%lld,%lld", q, q + 1) == 2) za = q[0], zb = q[1];
        else if (!strcmp(a, "--tta")) {
            nk = 0;
            for (const char *c = v; *c;) {
                char *e;
                long lo = strtol(c, &e, 10), hi = lo;
                if (*e == '-') hi = strtol(e + 1, &e, 10);
                if (e == c || lo < 0 || hi > 47 || nk + hi - lo >= 48) die("--tta", v);
                for (; lo <= hi; lo++) ks[nk++] = (int)lo;
                c = *e == ',' ? e + 1 : e;
            }
        } else die("option", a);
    }
    attn16(wide != nullptr);
    if (!r.P) r.P = r.S;
    r.Q = r.P / 2;
    const int64_t S = r.S, P = r.P, st = P - ov, H = r.H = S / 2, S3 = S * S * S, H3 = H * H * H;
    if (P % 2 || P > S || P < 32 || S > 512) die("--mag: even, 32 .. --side", nullptr);
    if (S % 16 || st <= 0 || r.B < 1 || r.B > MAXB || r.n[0] < P || r.n[1] < P || r.n[2] < P) die("the side (a multiple of 16) must fit the box, the batch 1..16", nullptr);
    if (S / 2 % (W_GRID ? W_GRID : 16) || W_GRID % 2) die("--grid: even, a divisor of half the side", nullptr);
    for (int a = 0; a < 3; a++) if (sh[a] < 0 || sh[a] >= st || sh[a] % 2) die("--shift: even, 0 .. side - overlap - 1", nullptr);
    struct stat sb;
    uint8_t *crop = nullptr;
    void *map = nullptr;
    size_t mapn = 0;
    char src[1200];
    snprintf(src, sizeof src, "%s", argv[3]);
    char *at = strrchr(src, '@');
    if (at && at[1] && at[1 + strspn(at + 1, "0123456789")]) at = nullptr;
    if (at) *at++ = 0;
    if (!stat(argv[3], &sb) && S_ISDIR(sb.st_mode)) {
        if (!(r.arr = nt_arr_open(argv[3]))) die(nt_data_error(), argv[3]);
        nt_arr_cache(r.arr, 6ll << 30);
    } else {
        const int64_t N = r.n[0] * r.n[1] * r.n[2], o = at ? atoll(at) : 0;
        FILE *f = fopen(src, "rb");
        if (!f || fstat(fileno(f), &sb)) die("cannot read", src);
        if (S_ISREG(sb.st_mode)) {   /* mapped: a slab's 12 GB are not copied for each of its layers */
            if (sb.st_size < o + N) die("short:", src);
            if ((map = mmap(nullptr, mapn = (size_t)(o + N), PROT_READ, MAP_SHARED, fileno(f), 0)) == MAP_FAILED) die("cannot map", src);
            r.crop = (const uint8_t *)map + o;
        } else {
            if (o) die("no place in a pipe:", argv[3]);
            crop = xm((size_t)N);
            for (int64_t z = 0; z < r.n[0]; z++) if (fread(crop + z * r.n[1] * r.n[2], 1, (size_t)(r.n[1] * r.n[2]), f) != (size_t)(r.n[1] * r.n[2])) die("short:", src);
            r.crop = crop;
        }
        fclose(f);
    }
    if (fine) {
        if (2 * P != S || !(r.fine = nt_arr_open(fine))) die("--fine: --mag must be half of --side, and SRC2 a zarr:", fine);
        nt_arr_cache(r.fine, 6ll << 30);
    }
    void *wmap = nullptr;
    size_t wmapn = 0;
    if (wide) {
        char f0[1200];
        snprintf(f0, sizeof f0, "%s", wide);
        char *e = strrchr(f0, '@');
        const int64_t o = e ? atoll(e + 1) : 0, N = r.wn[0] * r.wn[1] * r.wn[2];
        if (e) *e = 0;
        FILE *f = fopen(f0, "rb");
        if (!f || fstat(fileno(f), &sb) || N <= 0 || sb.st_size < o + N) die("--wide: with --wdim, and as long as that:", wide);
        if ((wmap = mmap(nullptr, wmapn = (size_t)(o + N), PROT_READ, MAP_SHARED, fileno(f), 0)) == MAP_FAILED) die("cannot map", f0);
        fclose(f), r.wide = (const uint8_t *)wmap + o;
        if (P % 4 || fine) die("--wide: the tile a multiple of 4, no --fine", nullptr);
    }
    static int64_t og[3][4096];
    int no[3];
    for (int a = 0; a < 3; a++) {
        if (r.n[a] / st > 4000) die("too many tiles", nullptr);
        no[a] = grid(r.n[a], P, st, sh[a], og[a]);
    }
    if (zb > no[0]) zb = no[0];
    uint8_t *want = nullptr;
    const int64_t all = (int64_t)no[0] * no[1] * no[2];
    if (only) {
        FILE *f = fopen(only, "r");
        long long q;
        char l[256];
        if (!f || !(want = calloc((size_t)all, 1))) die("cannot read", only);
        while (fgets(l, sizeof l, f)) if (sscanf(l, "%lld", &q) == 1 && q >= 0 && q < all) want[q] = 1;
        fclose(f);
    }
    r.t = xm(sizeof *r.t * (size_t)((zb > za ? zb - za : 0) * no[1] * no[2] * nk));
    for (int64_t z = za; z < zb; z++)
        for (int y = 0; y < no[1]; y++)
            for (int x = 0; x < no[2]; x++)
                for (int k = 0; k < nk; k++) if (!want || want[(z * no[1] + y) * no[2] + x]) r.t[r.nt++] = (tile){.o = {og[0][z], og[1][y], og[2][x]}, .g = {z, y, x}, .idx = (z * no[1] + y) * no[2] + x, .k = ks[k]};
    char p[1200];
    if (!r.dry) {
        mkdir(argv[7], 0755);
        for (int k = 0; k < nk; k++) {
            if (ks[k]) snprintf(p, sizeof p, "%s/t%02d", argv[7], ks[k]), mkdir(p, 0755);
            else snprintf(p, sizeof p, "%s", argv[7]);
            snprintf(p + strlen(p), sizeof p - strlen(p), "/tiles-z%03lld-%03lld.tsv", (long long)za, (long long)zb);
            if (!(r.tsv[ks[k]] = fopen(p, "w"))) die("cannot write", p);
            fprintf(r.tsv[ks[k]], "# idx gz gy gx oz oy ox (side %lld, overlap %lld, crop %lld %lld %lld, org %lld %lld %lld, i16)\n", (long long)P, (long long)ov, (long long)r.n[0], (long long)r.n[1],
                    (long long)r.n[2], (long long)r.org[0], (long long)r.org[1], (long long)r.org[2]);
        }
    }
    pthread_mutex_init(&r.mu, nullptr), pthread_cond_init(&r.cv, nullptr);
    for (int k = 0; k < SLOTS; k++) {
        static slot keep[SLOTS];   /* (a further job of `serve` takes them over; they never shrink) */
        static int64_t had[SLOTS];
        static int64_t hadw[SLOTS];
        slot *s = &r.s[k];
        if (wide && hadw[k] < r.B * S3) hadw[k] = r.B * S3, keep[k].w = nt_host_alloc((size_t)(r.B * S3));
        if (wide) memset(keep[k].w, 0, (size_t)(r.B * S3));
        s->w = keep[k].w;
        if (had[k] < r.B * S3)
            had[k] = r.B * S3, keep[k].u = nt_host_alloc((size_t)(r.B * S3)), keep[k].ph = nt_host_alloc(4 * (size_t)(r.B * H3)), keep[k].bd = nt_host_alloc((size_t)(r.B * H3)), keep[k].fg = nt_host_alloc((size_t)(r.B * H3));
        s->u = keep[k].u, s->ph = keep[k].ph, s->bd = keep[k].bd, s->fg = keep[k].fg;
        memset(s->u, 0, (size_t)(r.B * S3));
    }
    pthread_t rt, wt;
    const double t0 = now();
    if (pthread_create(&rt, nullptr, reader, &r) || pthread_create(&wt, nullptr, writer, &r)) die("no thread", nullptr);
    double t1 = 0, twait = 0;
    int64_t steps = 0;
    slot *fly = nullptr;
    for (int k = 0;; k = (k + 1) % SLOTS) {
        slot *s = &r.s[k];
        const double tw = now();
        if (!wait_st(&r, s, 1)) break;
        twait += steps ? now() - tw : 0;
        if (s->n) launch(&r, s, argv[2]);
        else nt_sync();
        if (fly) {
            nt_out_u8_done(fly->bd), nt_out_u8_done(fly->fg), set_st(&r, fly, 2);
            if (++steps == 1) t1 = now();   /* (the first step compiles) */
        }
        fly = s->n ? s : nullptr;
        if (!s->n) { set_st(&r, s, 2); break; }
    }
    const double t2 = now();
    pthread_join(rt, nullptr), pthread_join(wt, nullptr);
    if (r.fail) return 1;
    for (int k = 0; k < 48; k++) if (r.tsv[k]) { const int bad = ferror(r.tsv[k]); if (fclose(r.tsv[k]) || bad) die("cannot write all of a table: is the disk full?", nullptr); }
    const double tn = steps > 1 ? (t2 - t1) / (double)((steps - 1) * r.B) : 0;
    const nt_mem_info mi = nt_mem_last();
    printf("wsm memory: side %lld batch %d: arena %.2f GB + parameters %.2f GB (live peak %.2f, budget %.2f); recomputed %d, offloaded %d, compressed %d\n", (long long)S, r.B, (double)mi.arena / 1e9,
           (double)mi.params / 1e9, (double)mi.live / 1e9, (double)mi.budget / 1e9, mi.recompute, mi.offload, mi.compress);
    for (int i = 0; i < NSUM; i++)   /* (f16 ends at 65504) */
        printf("sum\t%s\t%.4g x %.4g = %.4g\tof 65504: %.3g times\n", W_SUMN[i], (double)SUM[2 * i], (double)SUM[2 * i + 1], (double)SUM[2 * i] * SUM[2 * i + 1], 65504 / ((double)SUM[2 * i] * SUM[2 * i + 1]));
    printf("wsm tiles: %lld run, %lld kept, %lld empty; %.1f s, the first step %.1f s, then %.4f s a tile (%.1f Mvox/s of new scan at stride %lld); the net waited %.1f s; read %.1f, prepare %.1f, finish %.1f s\n",
           (long long)r.nrun, (long long)r.nkeep, (long long)r.nskip, now() - t0, t1 - t0, tn, tn > 0 ? (double)(st * st * st) / tn / 1e6 : 0, (long long)st, twait, r.tread, r.tprep, r.tpost);
    if (r.arr) nt_arr_close(r.arr);
    if (r.fine) nt_arr_close(r.fine);
    fflush(stdout);
    if (map) munmap(map, mapn);
    if (wmap) munmap(wmap, wmapn);
    free(crop), free(r.t), free(want), free((void *)r.mk);
    return 0;
}
/* ---- serve ---- */
static int cmd_serve(int argc, char **argv)
{
    if (argc != 3) return fprintf(stderr, "usage: wsm serve CKPT: the head of src/wsm.c\n"), 2;
    const int rope = W_ROPE, gr = W_GRID;
    const float qs = W_QS;
    char l[8192];
    while (fgets(l, sizeof l, stdin)) {
        char *a[64] = {argv[0], (char *)"tiles", argv[2]}, *p = nullptr;
        int n = 3;
        for (char *w = strtok_r(l, " \t\r\n", &p); w && n < 63; w = strtok_r(nullptr, " \t\r\n", &p)) a[n++] = w;
        if (n == 3) continue;
        W_ROPE = rope, W_GRID = gr, W_QS = qs;
        const int e = cmd_tiles(n, a);
        if (e) return e;
    }
    return 0;
}
/* ---- fuse ---- */
enum { F_MEAN, F_CIRC, F_MED, F_VOTE };
static const char *const HOW[] = {"mean", "circ", "med", "vote"};
/* the sign and offset that bring q onto p, over cells with papyrus, by the band: the sign from their gradients, the offset the weighted median */
static void align(const float *p, const float *q, const uint8_t *b, const uint8_t *fg, int64_t H, int *sg, float *off)
{
    double dot = 0, sw = 0;
    const int64_t st[3] = {H * H, H, 1};
    for (int64_t z = 1; z < H - 1; z++)
        for (int64_t y = 1; y < H - 1; y++)
            for (int64_t x = 1; x < H - 1; x++) {
                const int64_t i = (z * H + y) * H + x;
                if (!fg[i] || b[i] < 90) continue;
                double d = 0;
                for (int a = 0; a < 3; a++) d += (double)(p[i + st[a]] - p[i - st[a]]) * (q[i + st[a]] - q[i - st[a]]);
                dot += d;
            }
    const int s = dot < 0 ? -1 : 1;
    enum { NB = 32 * 256 };   /* +-16 turns by 1/256 */
    static _Thread_local double h[NB];
    memset(h, 0, sizeof h);
    for (int64_t i = 0; i < H * H * H; i += 3)
        if (fg[i]) {
            const double w = b[i] + 8;
            h[(int)fmin(fmax((p[i] - s * q[i] + 16) * 256, 0), NB - 1)] += w, sw += w;
        }
    double c = 0;
    int m = 0;
    while (m < NB - 1 && (c += h[m]) < sw / 2) m++;
    *sg = s, *off = (float)((m + .5) / 256 - 16);
}
static void fuse(int K, const float *const *ph, const uint8_t *const *bd, const uint8_t *fg, int64_t H, int how, float *o, uint8_t *b)
{
    const int64_t N = H * H * H;
    int s[48];
    float c[48];
    for (int64_t i = 0; i < N; i++) {
        int t = 0;
        for (int k = 0; k < K; k++) t += bd[k][i];
        b[i] = (uint8_t)((t + K / 2) / K);
    }
    memcpy(o, ph[0], sizeof *o * (size_t)N);
    for (int pass = 0; pass < 2; pass++) {   /* onto the first, then onto what that gave */
        for (int k = 0; k < K; k++) align(o, ph[k], b, fg, H, s + k, c + k);
        const int hw = pass ? how : F_MED;
        for (int64_t i = 0; i < N; i++) {
            float v[48], m = 0;
            for (int k = 0; k < K; k++) v[k] = (float)s[k] * ph[k][i] + c[k], m += v[k];
            m /= (float)K;
            if (hw != F_MEAN) {
                if (hw == F_CIRC) m = v[0];
                else {
                    float u[48];
                    memcpy(u, v, sizeof *u * (size_t)K);
                    for (int j = 1; j < K; j++) { const float t = u[j]; int l = j; for (; l && u[l - 1] > t; l--) u[l] = u[l - 1]; u[l] = t; }
                    m = K & 1 ? u[K / 2] : (u[K / 2 - 1] + u[K / 2]) / 2;
                }
                if (hw != F_MED) {
                    float cs = 0, sn = 0;
                    for (int k = 0; k < K; k++) { const float a = (float)(2 * M_PI) * (v[k] - m); cs += cosf(a), sn += sinf(a); }
                    m += atan2f(sn, cs) / (float)(2 * M_PI);
                }
            }
            o[i] = m;
        }
    }
}
/* a fused tile's phase brought back to whole turns on its ridges, as a tile's own is */
static void relock(float *p, const uint8_t *b, const uint8_t *fg, int64_t N)
{
    double c = 0, s = 0;
    for (int64_t i = 0; i < N; i++)
        if (fg[i] && b[i] > 127) { const double w = (b[i] - 127.) * (b[i] - 127.), a = 2 * M_PI * p[i]; c += w * cos(a), s += w * sin(a); }
    const float k = c * c + s * s > 0 ? (float)(atan2(s, c) / (2 * M_PI)) : 0;
    for (int64_t i = 0; i < N; i++) p[i] -= k;
}
static int read_tile(const char *p, int64_t N, int16_t *q, float *ph, uint8_t *b, uint8_t *f)
{
    if (wt_read(p, (size_t)llrint(cbrt((double)N)), q, b, f)) return -1;
    for (int64_t i = 0; i < N; i++) ph[i] = (float)q[i] / 2048;
    return 0;
}
typedef struct { int nt, nd, how; long long *id; char **dir; const char *out; int64_t H; _Atomic int next, bad; } fjob;
static void *fuse_run(void *v)
{
    fjob *J = v;
    const int64_t H = J->H, N = H * H * H;
    float *ph[48], *o = xm(4 * (size_t)N);
    uint8_t *bd[48], *fg = xm((size_t)N), *b = xm((size_t)N);
    int16_t *q = xm(2 * (size_t)N);
    char p[1200];
    for (int k = 0; k < J->nd; k++) ph[k] = xm(4 * (size_t)N), bd[k] = xm((size_t)N);
    for (int i; (i = J->next++) < J->nt;) {
        int bad = 0;
        for (int k = 0; k < J->nd && !bad; k++) snprintf(p, sizeof p, "%s/t%07lld.bin", J->dir[k], J->id[i]), bad = read_tile(p, N, q, ph[k], bd[k], fg);
        if (bad) { fprintf(stderr, "wsm fuse: cannot read %s\n", p), J->bad = 1; break; }
        fuse(J->nd, (const float *const *)ph, (const uint8_t *const *)bd, fg, H, J->how, o, b), relock(o, b, fg, N);
        for (int64_t j = 0; j < N; j++) q[j] = (int16_t)lrintf(fminf(fmaxf(o[j], -15.9f), 15.9f) * 2048);
        snprintf(p, sizeof p, "%s/t%07lld.bin", J->out, J->id[i]);
        FILE *h = fopen(p, "wb");
        if (!h || fwrite(q, 2, (size_t)N, h) != (size_t)N || fwrite(b, 1, (size_t)N, h) != (size_t)N || fwrite(fg, 1, (size_t)N, h) != (size_t)N || fclose(h)) { fprintf(stderr, "wsm fuse: cannot write %s\n", p), J->bad = 1; break; }
    }
    for (int k = 0; k < J->nd; k++) free(ph[k]), free(bd[k]);
    free(o), free(fg), free(b), free(q);
    return nullptr;
}
static int cmd_fuse(int argc, char **argv)
{
    if (argc < 5 || argc > 52) return fprintf(stderr, "usage: wsm fuse mean|circ|med|vote OUTDIR DIR...\n"), 2;
    fjob J = {.nd = argc - 4, .dir = argv + 4, .out = argv[3], .how = -1};
    for (int i = 0; i < 4; i++) if (!strcmp(argv[2], HOW[i])) J.how = i;
    if (J.how < 0) die("no such way to fuse:", argv[2]);
    char p[1200], l[512];
    snprintf(p, sizeof p, "%s/tiles-z000-000.tsv", argv[4]);
    /* the first directory's table, copied */
    long long side = 0;
    mkdir(argv[3], 0755);
    FILE *f = nullptr, *o;
    for (int z = 0; z < 4096 && !f; z++) snprintf(p, sizeof p, "%s/tiles-z000-%03d.tsv", argv[4], z), f = fopen(p, "r");
    if (!f) die("no table of the whole box in", argv[4]);
    snprintf(p, sizeof p, "%s/tiles.tsv", argv[3]);
    if (!(o = fopen(p, "w"))) die("cannot write", p);
    int cap = 0;
    while (fgets(l, sizeof l, f)) {
        fputs(l, o);
        if (*l == '#') { sscanf(l, "# idx gz gy gx oz oy ox (side %lld", &side); continue; }
        if (J.nt == cap) J.id = realloc(J.id, sizeof *J.id * (size_t)(cap = cap ? 2 * cap : 256));
        J.id[J.nt++] = atoll(l);
    }
    fclose(f);
    { const int bad = ferror(o); if (fclose(o) || bad) die("cannot write all of", p); }
    if (!side) die("no side in the table of", argv[4]);
    J.H = side / 2;
    const char *e = getenv("NWC_THREADS");
    const int n = e && atoi(e) > 0 ? atoi(e) : 8;
    pthread_t t[64];
    const double t0 = now();
    for (int i = 0; i < n && i < 64; i++) pthread_create(t + i, nullptr, fuse_run, &J);
    for (int i = 0; i < n && i < 64; i++) pthread_join(t[i], nullptr);
    printf("wsm fuse %s: %d tiles of %d each, %.1f s on %d threads -> %s\n", argv[2], J.nt, J.nd, now() - t0, n, argv[3]);
    return J.bad;
}
/* ---- unpack ---- */
static int cmd_unpack(int argc, char **argv)
{
    int n = 0;
    for (int i = 2; i < argc; i++) {
        DIR *d = opendir(argv[i]);
        if (!d) die("cannot read", argv[i]);
        for (struct dirent *e; (e = readdir(d));) {
            const size_t l = strlen(e->d_name);
            char p[1200], t[1210];
            wt_head h;
            if (l < 5 || e->d_name[0] != 't' || strcmp(e->d_name + l - 4, ".bin")) continue;
            snprintf(p, sizeof p, "%s/%s", argv[i], e->d_name), snprintf(t, sizeof t, "%s.tmp", p);
            FILE *f = fopen(p, "rb");
            const int z = f && fread(&h, sizeof h, 1, f) == 1 && !memcmp(h.id, "WT1", 4) && h.H <= 256;
            if (f) fclose(f);
            if (!z) continue;
            const size_t N = (size_t)h.H * h.H * h.H;
            int16_t *q = xm(2 * N);
            uint8_t *b = xm(2 * N);
            if (wt_read(p, h.H, q, b, b + N)) die("damaged:", p);
            if (!(f = fopen(t, "wb")) || fwrite(q, 2, N, f) != N || fwrite(b, 1, 2 * N, f) != 2 * N || fclose(f) || rename(t, p)) die("cannot write", p);
            free(q), free(b), n++;
        }
        closedir(d);
    }
    return printf("wsm unpack: %d tiles\n", n), 0;
}
static int cmd_cubes(int argc, char **argv)
{
    if (argc < 5) return fprintf(stderr, "usage: wsm cubes CKPT DIR N [--v4 1]\n"), 2;
    enum { S = 192, S3 = S * S * S, H3 = S3 / 8, C3 = S3 / 64 };
    const int n = atoi(argv[4]), v4 = argc > 6 && !strcmp(argv[5], "--v4") && atoi(argv[6]);
    static const char *NM[5] = {"ct.u8", "ctx.u8", "ph.f32", "bd.f32", "co.f32"};
    attn16(v4);
    FILE *f[5] = {nullptr};
    char p[1100];
    for (int k = 0; k < (v4 ? 5 : 4); k++) {
        if (k == 1 && !v4) continue;
        snprintf(p, sizeof p, k < 2 ? "%s/%s" : v4 ? "%s/v4.%s" : "%s/v3.%s", argv[3], NM[k]);
        if (!(f[k] = fopen(p, k < 2 ? "rb" : "wb"))) die("cannot open", p);
    }
    uint8_t *u = nt_host_alloc(S3), *w = nt_host_alloc(S3);
    float *ph = nt_host_alloc(4 * H3), *bd = nt_host_alloc(4 * H3), *co = nt_host_alloc(4 * C3), ms[2], m2[2], cs[2], st[6];
    for (int i = 0; i < n; i++) {
        if (fread(u, 1, S3, f[0]) != S3 || (v4 && fread(w, 1, S3, f[1]) != S3)) die("short:", argv[3]);
        const double t0 = now();
        stats(u, S3, ms), nt_step_begin();
        nt fg, x = netin(u, ms, 1, S, &fg), f2, q[6] = {nullptr}, phase, band, csn;
        const int two[3] = {2, 2, 2};
        if (v4) {
            stats(w, S3, m2);
            nt x2 = netin(w, m2, 1, S, &f2), cf = wsm4_coarse(x2, nullptr);
            const wsm4_heads h = wsm4_net(x, fg, cf, (int[]){S / 32, S / 32, S / 32});
            phase = nt_avg_pool(h.phi, two, two, nullptr), band = nt_avg_pool(nt_sigmoid(h.band), two, two, nullptr), csn = h.cs, nt_out(h.coarse, co);
            q[0] = h.d24, q[1] = h.d48, q[2] = h.d96, q[3] = h.snap;
        } else {
            const wsm_trunk t = wsm_net(x, 1);
            const wsm_heads h = wsm_out(&t, fg);
            phase = nt_add(h.p96, h.d96), band = nt_avg_pool(nt_sigmoid(h.band), two, two, nullptr), csn = h.cs, q[2] = h.d96;
        }
        if (!i && wsm_load(argv[2])) return 1;
        nt_out(phase, ph), nt_out(band, bd), nt_out(csn, cs);
        for (int k = 0; k < 4; k++) if (q[k]) nt_out(nt_reshape(nt_sqrt(nt_mean(nt_square(q[k]), 31, 0)), 1, (int64_t[]){1}), st + k); else st[k] = 0;
        nt_step_end(), nt_sync();
        const float c = (float)(atan2(cs[1], cs[0]) / (2 * M_PI));
        for (int64_t j = 0; j < H3; j++) ph[j] -= c;
        for (int64_t j = 0; j < C3; j++) co[j] -= c;
        fwrite(ph, 4, H3, f[2]), fwrite(bd, 4, H3, f[3]);
        if (v4) fwrite(co, 4, C3, f[4]);
        printf("cube %d: steps' size: 24^3 %.3f, 48^3 %.3f, phasor %.3f, last %.3f; %.2f s\n", i, (double)st[0], (double)st[1], (double)st[2], (double)st[3], now() - t0), fflush(stdout);
    }
    for (int k = 0; k < 5; k++) if (f[k] && fclose(f[k])) die("cannot write all of it", nullptr);
    return 0;
}
int main(int argc, char **argv)
{
    /* mega's settings for this net: wide block-code stores, and bf16 stores of what bf16 readers alone read */
    setenv("NWC_PREC", "auto", 0), setenv("NWC_QCAT_WIDE", "1", 0);
    if (strcmp(getenv("NWC_PREC"), "f32")) setenv("NWC_STORE_BF16", "40", 0);   /* (f32 means f32: stored as bf16 the net is 1e-3 off the reference, not 1e-5) */
    if (argc > 1 && !strcmp(argv[1], "ref")) return cmd_ref(argc, argv);
    if (argc > 1 && !strcmp(argv[1], "tiles")) return cmd_tiles(argc, argv);
    if (argc > 1 && !strcmp(argv[1], "serve")) return cmd_serve(argc, argv);
    if (argc > 1 && !strcmp(argv[1], "cubes")) return cmd_cubes(argc, argv);
    if (argc > 2 && !strcmp(argv[1], "unpack")) return cmd_unpack(argc, argv);
    if (argc > 1 && !strcmp(argv[1], "fuse")) return cmd_fuse(argc, argv);
    return fprintf(stderr, "usage: wsm ref|tiles|serve|cubes|unpack|fuse ... (the head of src/wsm.c)\n"), 2;
}
