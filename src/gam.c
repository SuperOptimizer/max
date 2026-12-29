/* gam: the organisers' Paris 4 3D ink net (huggingface scrollprize/ink_paris4_3d_4.8um_gambiarra, MIT, "gambiarra") over a scan's 4.8 um level, block by block (tools/gam, docs/ink3d.md).

     gam box CKPT CT LEVEL Z Y X D H W OUT.u8 [--stride 64] [--ref NZ,NY,NX] [--batch 8]
        a box of answers as raw bytes. Z .. W count voxels of 4.8 um, the sides multiples of 64, the corner of 32. CT: a zarr's directory; LEVEL 0: it is the 2.4 um level, read as the net was trained; 1: the 4.8 um level itself, an eighth of the bytes.
        --stride 32: windows half over each other, blended with a gaussian of 8 voxels, as the authors do; --ref: at the authors' own places too, for a volume of this shape at 4.8 um.
     gam serve CKPT [--batch 8] [--q 8] [--threads T]
        lines "CT Z Y X D H W OUT": each a region of 2048^3 at most, its corner a multiple of 2048, at level 1, windows side by side. OUT/0/c/z/y/x and OUT/1/c/z/y/x are whole shards (1024^3 of 128^3 volcomp chunks) of the
        4.8 um answers and of their next coarser level; OUT/2 .. OUT/4/z.y.x single chunks of the levels after that. "DONE OUT windows seconds bytes" when a line's files are all there.

   A window is 64^3 at 4.8 um. Its greys are cut to the 1st and 99th percentile of the 128^3 round it (np.percentile, zeros count) and scaled to 0 .. 1; at level 0 the same at twice the size, then the mean of 2^3.
   Read at level 1 the percentiles are those of the 4.8 um voxels, 1 % of the span narrower: the answers stay the same (docs/ink3d.md).
   What is written: floor(10 logit) + 128, kept to 1 .. 255; 0: not read (no scan in the window's middle 64^3, or none in the voxel's 16^3). A coarser level is the mean of its voxels that were read, 0 if fewer than half were. */
#include <math.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include "nt.h"
#include "nt_data.h"
#include "../third_party/volcomp/volcomp.h"

enum { W = 64, SL = 512, C = 128, SH = 1024, RG = 2048, NLEV = 5 };
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (double)t.tv_sec + (double)t.tv_nsec * 1e-9; }
static _Noreturn void die(const char *m, const char *a) { fprintf(stderr, "gam: %s %s\n", m, a ? a : ""); exit(1); }
static void *xm(size_t n) { void *p = malloc(n ? n : 1); if (!p) die("out of memory", nullptr); return p; }

/* ---- the net: a residual U-Net of five levels ---- */
static const int FEAT[5] = {32, 64, 128, 256, 320}, NBLK[5] = {1, 2, 2, 2, 2};
static nt par(int rank, const int64_t *sh, const char *fmt, ...)
{
    static struct { char n[96]; nt p; } R[256];
    static int nr;
    char nm[96];
    va_list ap;
    va_start(ap, fmt), vsnprintf(nm, sizeof nm, fmt, ap), va_end(ap);
    for (int i = 0; i < nr; i++) if (!strcmp(R[i].n, nm)) return R[i].p;
    if (nr == 256) die("too many parameters", nullptr);
    strcpy(R[nr].n, nm);
    return R[nr++].p = nt_param(nm, rank, sh);
}
static nt conv(nt x, const char *pre, int64_t co, int k, int s, int bias)
{
    nt y = nt_conv(x, par(5, (int64_t[]){co, nt_dim(x, 1), k, k, k}, "%s.weight", pre), (int[]){s, s, s}, (int[]){k / 2, k / 2, k / 2}, nullptr, 1);
    return bias ? nt_add(y, nt_reshape(par(1, &co, "%s.bias", pre), 5, (int64_t[]){1, co, 1, 1, 1})) : y;
}
static nt cna(nt x, const char *pre, int64_t co, int k, int s, int bias, int act)   /* conv, instance norm, leaky ReLU */
{
    char a[96];
    snprintf(a, sizeof a, "%s.conv", pre);
    nt y = conv(x, a, co, k, s, bias);
    y = nt_group_norm(y, (int)co, par(1, &co, "%s.norm.weight", pre), par(1, &co, "%s.norm.bias", pre), 1e-5);
    return act ? nt_max(y, nt_muls(y, .01)) : y;
}
static nt net(nt x)
{
    char a[96], b[96];
    nt sk[5], y = x;
    for (int s = 0; s < 5; s++) {
        for (int k = 0; k < NBLK[s]; k++) {
            const int st = k || !s ? 1 : 2;
            snprintf(a, sizeof a, "shared_encoder.stages.%d.blocks.%d", s, k);
            snprintf(b, sizeof b, "%s.conv1", a);
            nt o = cna(y, b, FEAT[s], 3, st, 1, 1), r = st > 1 ? nt_avg_pool(y, (int[]){2, 2, 2}, (int[]){2, 2, 2}, nullptr) : y;
            snprintf(b, sizeof b, "%s.conv2", a), o = cna(o, b, FEAT[s], 3, 1, 1, 0);
            if (nt_dim(y, 1) != FEAT[s]) snprintf(b, sizeof b, "%s.skip.%d", a, st > 1), r = cna(r, b, FEAT[s], 1, 1, 0, 0);
            o = nt_add(o, r), y = nt_max(o, nt_muls(o, .01));
        }
        sk[s] = y;
    }
    for (int i = 0; i < 4; i++) {
        const int64_t ci = nt_dim(y, 1), co = FEAT[3 - i];
        nt w = par(5, (int64_t[]){ci, co, 2, 2, 2}, "shared_decoder.transpconvs.%d.weight", i);   /* ConvTranspose3d(2, 2): a 1^3 conv to 8 co, then the voxels spread out */
        y = nt_pixel_shuffle(nt_conv(y, nt_reshape(nt_permute(w, (int[]){1, 2, 3, 4, 0}), 5, (int64_t[]){8 * co, ci, 1, 1, 1}), nullptr, nullptr, nullptr, 1), (int[]){2, 2, 2});
        y = nt_add(y, nt_reshape(par(1, &co, "shared_decoder.transpconvs.%d.bias", i), 5, (int64_t[]){1, co, 1, 1, 1}));
        snprintf(a, sizeof a, "shared_decoder.stages.%d.convs.0", i), y = cna(nt_concat(2, (nt[]){y, sk[3 - i]}, 1), a, co, 3, 1, 1, 1);
    }
    return conv(y, "task_heads.ink", 1, 1, 1, 1);
}

/* ---- work over many threads ---- */
static int NTH = 8;
typedef struct { void (*f)(void *, int64_t); void *v; int64_t n, at; pthread_mutex_t mu; } many;
static void *manyw(void *p)
{
    many *m = p;
    for (;;) {
        pthread_mutex_lock(&m->mu);
        const int64_t i = m->at < m->n ? m->at++ : -1;
        pthread_mutex_unlock(&m->mu);
        if (i < 0) return nullptr;
        m->f(m->v, i);
    }
}
static void each(int64_t n, void (*f)(void *, int64_t), void *v)
{
    many m = {f, v, n, 0, PTHREAD_MUTEX_INITIALIZER};
    pthread_t t[256];
    const int k = (int)(n < NTH ? n : NTH);
    for (int i = 0; i < k; i++) if (pthread_create(&t[i], nullptr, manyw, &m)) die("no thread", nullptr);
    for (int i = 0; i < k; i++) pthread_join(t[i], nullptr);
}

/* ---- a slab of the scan: SL (or fewer) deep, with the rim the percentiles need ---- */
typedef struct {
    int64_t o[3], n[3];          /* the answers' box, in voxels of 4.8 um */
    int f;                       /* scan voxels a voxel: 1, or 2 at level 0 */
    int64_t m[3], c[3];          /* the scan's box with its rim, in scan voxels; its cells of (32 f)^3 */
    uint8_t *ct, *out;
    uint32_t (*h)[256];          /* a cell's histogram */
    float *num, *den;            /* --stride 32 */
    int st;                      /* 0 free, 1 read, 2 answered */
} slab;
static nt_arr *A;
static int some(const uint8_t *u, int64_t n) { uint8_t a = 0; for (int64_t i = 0; i < n; i++) a |= u[i]; return a != 0; }   /* anything but 0? */
static void cell(void *v, int64_t i)
{
    slab *s = v;
    const int64_t k = 32 * s->f, z = i / (s->c[1] * s->c[2]), y = i / s->c[2] % s->c[1], x = i % s->c[2];
    uint32_t *h = s->h[i];
    memset(h, 0, sizeof s->h[i]);
    for (int64_t a = z * k; a < (z + 1) * k; a++)
        for (int64_t b = y * k; b < (y + 1) * k; b++) {
            const uint8_t *u = s->ct + (a * s->m[1] + b) * s->m[2] + x * k;
            uint64_t w;
            for (int64_t c = 0; c < k; c += 8) { memcpy(&w, u + c, 8); if (!w) h[0] += 8; else for (int e = 0; e < 8; e++) h[u[c + e]]++; }
        }
}
static void rd(slab *s)
{
    int64_t b[6], nc = 1;
    for (int i = 0; i < 3; i++) s->m[i] = (s->n[i] + 64) * s->f, s->c[i] = s->n[i] / 32 + 2, b[i] = (s->o[i] - 32) * s->f, b[3 + i] = s->m[i], nc *= s->c[i];
    if (nt_arr_read(A, b, NT_D_U8, s->ct)) die("read:", nt_data_error());
    each(nc, cell, s);
}
static double pct(const uint64_t *h, int64_t n, double q)   /* np.percentile, linear, of n bytes given by their histogram */
{
    const double r = q / 100 * (double)(n - 1);
    const int64_t lo = (int64_t)floor(r);
    int64_t c = 0;
    int a = -1, b = -1;
    for (int v = 0; v < 256 && b < 0; v++) c += (int64_t)h[v], a = a < 0 && c > lo ? v : a, b = c > lo + 1 ? v : b;
    return b < 0 ? a : a + (r - (double)lo) * (b - a);
}
static void range(const slab *s, const int64_t t[3], float ms[2])   /* a window's cut: lo, 1 / (hi - lo) */
{
    const int64_t k = 32 * s->f, P = 4 * k;
    uint64_t h[256] = {0};
    if (!(t[0] % 32 || t[1] % 32 || t[2] % 32))
        for (int64_t z = t[0] / 32; z < t[0] / 32 + 4; z++)
            for (int64_t y = t[1] / 32; y < t[1] / 32 + 4; y++)
                for (int64_t x = t[2] / 32; x < t[2] / 32 + 4; x++) { const uint32_t *g = s->h[(z * s->c[1] + y) * s->c[2] + x]; for (int v = 0; v < 256; v++) h[v] += g[v]; }
    else
        for (int64_t z = t[0] * s->f; z < t[0] * s->f + P; z++)
            for (int64_t y = t[1] * s->f; y < t[1] * s->f + P; y++) { const uint8_t *u = s->ct + (z * s->m[1] + y) * s->m[2] + t[2] * s->f; for (int64_t x = 0; x < P; x++) h[u[x]]++; }
    const double lo = pct(h, P * P * P, 1), hi = pct(h, P * P * P, 99);
    ms[0] = (float)lo, ms[1] = hi - lo < 1e-6 ? 0 : (float)(1 / (hi - lo));
}
static int any(const slab *s, const int64_t t[3])   /* has the window's own 64^3 any scan? */
{
    const int64_t k = W * s->f;
    if (!(t[0] % 32 || t[1] % 32 || t[2] % 32)) {
        for (int i = 0; i < 8; i++) if (s->h[((t[0] / 32 + 1 + (i >> 2)) * s->c[1] + t[1] / 32 + 1 + (i >> 1 & 1)) * s->c[2] + t[2] / 32 + 1 + (i & 1)][0] < (uint32_t)(k * k * k / 8)) return 1;
        return 0;
    }
    for (int64_t z = 0; z < k; z++)
        for (int64_t y = 0; y < k; y++) if (some(s->ct + (((t[0] + 32) * s->f + z) * s->m[1] + (t[1] + 32) * s->f + y) * s->m[2] + (t[2] + 32) * s->f, k)) return 1;
    return 0;
}

/* ---- the card ---- */
typedef struct { uint8_t *u, *a; float ms[2 * 64], *l; int n; slab *s; int64_t t[64][3]; } slot;
static slot S[3];
static int B = 8, NS, STRIDE = W;
static const char *CK;
static int64_t NRUN;
static float G[W];
static void launch(slot *s, int f)
{
    static int loaded;
    const int64_t k = W * f;
    nt_step_begin();
    nt v = nt_cast(nt_input_ref(NT_U8, 5, (int64_t[]){B, 1, k, k, k}, s->u), NT_F32), m = nt_reshape(nt_input(NT_F32, 2, (int64_t[]){B, 2}, s->ms), 5, (int64_t[]){B, 2, 1, 1, 1});
    nt lo = nt_slice(m, (int64_t[]){0, 0, 0, 0, 0}, (int64_t[]){B, 1, 1, 1, 1}), sc = nt_slice(m, (int64_t[]){0, 1, 0, 0, 0}, (int64_t[]){B, 2, 1, 1, 1});
    nt x = nt_clamp(nt_mul(nt_sub(v, lo), sc), 0, 1);
    if (f == 2) x = nt_avg_pool(x, (int[]){2, 2, 2}, (int[]){2, 2, 2}, nullptr);
    nt y = net(x);
    if (!loaded && nt_load_safetensors(CK)) die("cannot load", CK);
    loaded = 1;
    if (STRIDE == W) nt_out_u8(nt_cast(nt_clamp(nt_adds(nt_floor(nt_muls(y, 10)), 128), 1, 255), NT_U8), s->a);
    else nt_out(y, s->l);
    nt_step_end_async();
}
static void land(slot *s)   /* a batch's answers into their slab */
{
    if (STRIDE == W) nt_out_u8_done(s->a);
    for (int i = 0; i < s->n; i++) {
        slab *q = s->s;
        const int64_t *t = s->t[i];
        for (int64_t z = 0; z < W; z++)
            for (int64_t y = 0; y < W; y++) {
                const int64_t o = ((t[0] + z) * q->n[1] + t[1] + y) * q->n[2] + t[2];
                if (STRIDE == W) { memcpy(q->out + o, s->a + ((i * W + z) * W + y) * W, W); continue; }
                if (t[0] + z < 0 || t[0] + z >= q->n[0] || t[1] + y < 0 || t[1] + y >= q->n[1]) continue;
                const float *l = s->l + ((i * W + z) * W + y) * W;
                for (int64_t x = 0; x < W; x++) if (t[2] + x >= 0 && t[2] + x < q->n[2]) { const float g = G[z] * G[y] * G[x]; q->num[o + x] += g * l[x], q->den[o + x] += g; }
            }
    }
    s->n = 0;
}
static slot *FLY;
static void fire(slot *s, int f)   /* runs a batch; the one before it has landed on return. s->n 0: only waits */
{
    if (s->n) launch(s, f), NRUN += s->n;
    else nt_sync();
    if (FLY) land(FLY);
    FLY = s->n ? s : nullptr;
}
static void put(slab *s, const int64_t t[3])   /* a window at t (from the slab's corner) joins the batch */
{
    slot *q = &S[NS];
    const int64_t k = W * s->f;
    range(s, t, q->ms + 2 * q->n);
    for (int64_t z = 0; z < k; z++)
        for (int64_t y = 0; y < k; y++) memcpy(q->u + ((q->n * k + z) * k + y) * k, s->ct + (((t[0] + 32) * s->f + z) * s->m[1] + (t[1] + 32) * s->f + y) * s->m[2] + (t[2] + 32) * s->f, (size_t)k);
    memcpy(q->t[q->n], t, sizeof q->t[0]), q->s = s;
    if (++q->n == B) fire(q, s->f), NS = (NS + 1) % 3;
}
static void rest(int f)   /* the last windows of a slab, and all answers home */
{
    slot *q = &S[NS];
    if (q->n) fire(q, f), NS = (NS + 1) % 3, q = &S[NS];
    fire(q, f);
}
static void slots(int f)
{
    const size_t v = (size_t)B * W * W * W;
    for (int i = 0; i < 3; i++) S[i].u = nt_host_alloc(v * (size_t)(f * f * f)), S[i].a = nt_host_alloc(v), S[i].l = STRIDE == W ? nullptr : nt_host_alloc(4 * v), memset(S[i].u, 0, v * (size_t)(f * f * f));
}
static void blank(void *v, int64_t i)   /* 0 where 16^3 of the scan are 0 */
{
    slab *s = v;
    const int64_t f = s->f, k = 16, z0 = i * k;
    for (int64_t y0 = 0; y0 < s->n[1]; y0 += k)
        for (int64_t x0 = 0; x0 < s->n[2]; x0 += k) {
            uint8_t a = 0;
            for (int64_t z = 0; z < k * f && !a; z++)
                for (int64_t y = 0; y < k * f && !a; y++) { const uint8_t *u = s->ct + (((z0 + 32) * f + z) * s->m[1] + (y0 + 32) * f + y) * s->m[2] + (x0 + 32) * f; for (int64_t x = 0; x < k * f; x++) a |= u[x]; }
            if (!a) for (int64_t z = z0; z < z0 + k; z++) for (int64_t y = y0; y < y0 + k; y++) memset(s->out + (z * s->n[1] + y) * s->n[2] + x0, 0, (size_t)k);
        }
}

/* ---- serve: shards of volcomp chunks, and the coarser levels ---- */
static float Q = 8;
static uint32_t CRC[256];
static uint32_t crc32c(const uint8_t *p, size_t n) { uint32_t c = ~0u; while (n--) c = CRC[(c ^ *p++) & 255] ^ c >> 8; return ~c; }
static void dirs(const char *p) { char b[1200]; snprintf(b, sizeof b, "%s", p); for (char *c = b + 1; *c; c++) if (*c == '/') *c = 0, mkdir(b, 0777), *c = '/'; }
static int64_t BYTES;
typedef struct { const uint8_t *u; int64_t n[3], o[3]; uint8_t *b[512]; size_t k[512]; } shard;   /* u: a whole box of n voxels; the shard's corner o in it */
static void enc(const uint8_t *u, const int64_t n[3], const int64_t o[3], uint8_t **b, size_t *k)   /* a chunk; what lies outside the box is 0 */
{
    const int64_t w = n[2] - o[2] < C ? n[2] - o[2] : C;
    int a = 0;
    *b = nullptr, *k = 0;
    if (w > 0) for (int64_t z = 0; !a && z < C && o[0] + z < n[0]; z++) for (int64_t y = 0; !a && y < C && o[1] + y < n[1]; y++) a = some(u + ((o[0] + z) * n[1] + o[1] + y) * n[2] + o[2], w);
    if (!a) return;
    uint8_t *t = xm(C * C * C), *e = xm(VOLCOMP_ENCODE_BOUND);
    memset(t, 0, C * C * C);
    for (int64_t z = 0; z < C && o[0] + z < n[0]; z++) for (int64_t y = 0; y < C && o[1] + y < n[1]; y++) memcpy(t + (z * C + y) * C, u + ((o[0] + z) * n[1] + o[1] + y) * n[2] + o[2], (size_t)w);
    if (volcomp_encode(t, Q, e, VOLCOMP_ENCODE_BOUND, k)) die("volcomp", nullptr);
    *b = xm(*k), memcpy(*b, e, *k);
    free(t), free(e);
}
static void shch(void *v, int64_t i) { shard *s = v; enc(s->u, s->n, (int64_t[]){s->o[0] + i / 64 * C, s->o[1] + i / 8 % 8 * C, s->o[2] + i % 8 * C}, &s->b[i], &s->k[i]); }
static void save(const char *path, uint8_t **b, const size_t *k, int n)   /* n > 1: a shard with its index at the end */
{
    char t[1300];
    uint64_t ix[2 * 512], at = 0;
    for (int i = 0; i < n; i++) ix[2 * i] = b[i] ? at : ~0ull, ix[2 * i + 1] = b[i] ? k[i] : ~0ull, at += k[i];
    if (!at) return;
    dirs(path), snprintf(t, sizeof t, "%s.part", path);
    FILE *f = fopen(t, "wb");
    if (!f) die("cannot write", t);
    int bad = 0;
    for (int i = 0; i < n; i++) if (b[i]) bad |= fwrite(b[i], 1, k[i], f) != k[i], free(b[i]);
    if (n > 1) { const uint32_t c = crc32c((void *)ix, sizeof ix); bad |= fwrite(ix, 1, sizeof ix, f) != sizeof ix || fwrite(&c, 1, 4, f) != 4, at += sizeof ix + 4; }
    if (bad | fclose(f) || rename(t, path)) die("cannot write", path);
    BYTES += (int64_t)at;
}
typedef struct { const uint8_t *u; int64_t n[3]; uint8_t *d; int64_t m[3]; } half;
static void halve(void *v, int64_t z)   /* a plane of the next coarser level */
{
    half *h = v;
    for (int64_t y = 0; y < h->m[1]; y++) {
        int a = 0;
        for (int i = 0; i < 4; i++) if (2 * z + (i >> 1) < h->n[0] && 2 * y + (i & 1) < h->n[1]) a |= some(h->u + ((2 * z + (i >> 1)) * h->n[1] + 2 * y + (i & 1)) * h->n[2], h->n[2]);
        if (!a) { memset(h->d + (z * h->m[1] + y) * h->m[2], 0, (size_t)h->m[2]); continue; }
        for (int64_t x = 0; x < h->m[2]; x++) {
            int s = 0, c = 0;
            for (int i = 0; i < 8; i++) { const int64_t a = 2 * z + (i >> 2), b = 2 * y + (i >> 1 & 1), e = 2 * x + (i & 1); if (a < h->n[0] && b < h->n[1] && e < h->n[2]) { const int q = h->u[(a * h->n[1] + b) * h->n[2] + e]; s += q, c += q > 0; } }
            h->d[(z * h->m[1] + y) * h->m[2] + x] = (uint8_t)(c >= 4 ? (s + c / 2) / c : 0);
        }
    }
}
static slab Q3[3];
static pthread_mutex_t MU = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t CV = PTHREAD_COND_INITIALIZER;
static void want(slab *s, int st) { pthread_mutex_lock(&MU); while (s->st != st) pthread_cond_wait(&CV, &MU); pthread_mutex_unlock(&MU); }
static void is(slab *s, int st) { pthread_mutex_lock(&MU), s->st = st, pthread_cond_broadcast(&CV), pthread_mutex_unlock(&MU); }
typedef struct { int64_t o[3], n[3]; const char *out; int ns; double tr, tw, tg; uint8_t *lev; } region;
static void deep(const region *r, int i, slab *s) { for (int a = 0; a < 3; a++) s->o[a] = r->o[a], s->n[a] = r->n[a]; s->o[0] += i * SL, s->n[0] = r->n[0] - i * SL < SL ? r->n[0] - i * SL : SL, s->f = 1; }
static void *reads(void *v)
{
    region *r = v;
    for (int i = 0; i < r->ns; i++) { slab *s = &Q3[i % 3]; want(s, 0); const double t = now(); deep(r, i, s), rd(s), r->tr += now() - t, is(s, 1); }
    return nullptr;
}
/* the shards at 4.8 um are 1024 deep, two slabs: a slab's chunks are packed at once and the shard is written when it is whole */
static void *writes(void *v)
{
    region *r = v;
    const int64_t sy = (r->n[1] + SH - 1) / SH, sx = (r->n[2] + SH - 1) / SH;
    shard *H = calloc((size_t)(sy * sx), sizeof *H);
    int64_t m[3];
    for (int a = 0; a < 3; a++) m[a] = (r->n[a] + 1) / 2;
    char p[1200];
    for (int i = 0; i < r->ns; i++) {
        slab *s = &Q3[i % 3];
        want(s, 2);
        const double t = now();
        each(s->n[0] / 16, blank, s);
        for (int64_t k = 0; k < sy * sx; k++) {
            shard h = {.u = s->out, .o = {0, k / sx * SH, k % sx * SH}};
            memcpy(h.n, s->n, sizeof h.n), each(256, shch, &h);
            memcpy(H[k].b + 256 * (i % 2), h.b, 256 * sizeof *h.b), memcpy(H[k].k + 256 * (i % 2), h.k, 256 * sizeof *h.k);
            if (i % 2 || i == r->ns - 1) {
                snprintf(p, sizeof p, "%s/0/c/%lld/%lld/%lld", r->out, (long long)(r->o[0] / SH + i / 2), (long long)(r->o[1] / SH + k / sx), (long long)(r->o[2] / SH + k % sx));
                save(p, H[k].b, H[k].k, 512), memset(&H[k], 0, sizeof H[k]);
            }
        }
        half h = {.u = s->out, .d = r->lev + i * (SL / 2) * m[1] * m[2], .m = {(s->n[0] + 1) / 2, m[1], m[2]}};
        memcpy(h.n, s->n, sizeof h.n), each(h.m[0], halve, &h);
        r->tw += now() - t, is(s, 0);
    }
    free(H);
    const double t = now();
    uint8_t *u = r->lev;
    for (int l = 1; l < NLEV; l++) {
        if (l == 1) {
            shard h = {.u = u};
            memcpy(h.n, m, sizeof m), each(512, shch, &h), snprintf(p, sizeof p, "%s/1/c/%lld/%lld/%lld", r->out, (long long)(r->o[0] / RG), (long long)(r->o[1] / RG), (long long)(r->o[2] / RG)), save(p, h.b, h.k, 512);
        } else
            for (int64_t z = 0; z * C < m[0]; z++) for (int64_t y = 0; y * C < m[1]; y++) for (int64_t x = 0; x * C < m[2]; x++) {
                uint8_t *b;
                size_t k;
                enc(u, m, (int64_t[]){z * C, y * C, x * C}, &b, &k);
                const int64_t g = RG / C >> l;   /* chunks a region */
                if (b) snprintf(p, sizeof p, "%s/%d/%lld.%lld.%lld", r->out, l, (long long)(r->o[0] / RG * g + z), (long long)(r->o[1] / RG * g + y), (long long)(r->o[2] / RG * g + x)), save(p, &b, &k, 1);
            }
        half h = {.u = u};
        for (int a = 0; a < 3; a++) h.n[a] = m[a], m[a] = h.m[a] = (m[a] + 1) / 2;
        h.d = xm((size_t)(m[0] * m[1] * m[2])), each(m[0], halve, &h), free(u), u = h.d;
    }
    free(u), r->tw += now() - t;
    return nullptr;
}
static int serve(void)
{
    char ln[4096], ct[1500], out[1000], was[1500] = "";
    const size_t n = (size_t)RG * RG * SL, m = (size_t)(RG + 64) * (RG + 64) * (SL + 64), h = (size_t)(RG / 32 + 2) * (RG / 32 + 2) * (SL / 32 + 2);
    for (int i = 0; i < 3; i++) Q3[i].ct = xm(m), Q3[i].out = xm(n), Q3[i].h = xm(h * sizeof *Q3[i].h);
    slots(1);
    while (fgets(ln, sizeof ln, stdin)) {
        region r = {.out = out};
        long long o[3], d[3];
        if (sscanf(ln, "%1499s %lld %lld %lld %lld %lld %lld %999s", ct, o, o + 1, o + 2, d, d + 1, d + 2, out) != 8) die("a line has 8 words:", ln);
        for (int a = 0; a < 3; a++) { r.o[a] = o[a], r.n[a] = d[a]; if (o[a] % RG || o[a] < 0 || d[a] < 1 || d[a] > RG || d[a] % W) die("a region begins at a multiple of 2048 and is at most so large, in steps of 64:", ln); }
        if (strcmp(ct, was)) { if (A) nt_arr_close(A); if (!(A = nt_arr_open(ct))) die(nt_data_error(), ct); nt_arr_cache(A, 2ll << 30), strcpy(was, ct); }
        r.ns = (int)((r.n[0] + SL - 1) / SL), r.lev = xm((size_t)(((r.n[0] + 1) / 2) * ((r.n[1] + 1) / 2) * ((r.n[2] + 1) / 2)));
        const double t0 = now();
        const int64_t n0 = NRUN;
        double idle = 0;
        BYTES = 0;
        pthread_t a, b;
        if (pthread_create(&a, nullptr, reads, &r) || pthread_create(&b, nullptr, writes, &r)) die("no thread", nullptr);
        for (int i = 0; i < r.ns; i++) {
            slab *s = &Q3[i % 3];
            double t = now();
            want(s, 1), idle += now() - t, t = now();
            memset(s->out, 0, (size_t)(s->n[0] * s->n[1] * s->n[2]));
            for (int64_t z = 0; z < s->n[0]; z += W) for (int64_t y = 0; y < s->n[1]; y += W) for (int64_t x = 0; x < s->n[2]; x += W) if (any(s, (int64_t[]){z, y, x})) put(s, (int64_t[]){z, y, x});
            rest(1), r.tg += now() - t, is(s, 2);
        }
        pthread_join(a, nullptr), pthread_join(b, nullptr);
        printf("DONE %s %lld %.1f %lld (read %.1f, card %.1f, idle %.1f, pack %.1f s)\n", out, (long long)(NRUN - n0), now() - t0, (long long)BYTES, r.tr, r.tg, idle, r.tw), fflush(stdout);
    }
    return 0;
}

static int64_t axis(int64_t size, int64_t i)   /* the authors' places along an axis of this size: 32 or a little less apart. -1: none */
{
    const int64_t c = (size - W + W / 2 - 1) / (W / 2) + 1;
    return i < c ? (int64_t)nearbyint((double)(size - W) / (double)(c - 1) * (double)i) : -1;
}
static int box(int f, const int64_t o[3], const int64_t n[3], const char *path, const int64_t *ref)
{
    slab s = {.f = f};
    int64_t m = 1, c = 1, v = 1;
    for (int a = 0; a < 3; a++) { s.o[a] = o[a], s.n[a] = n[a]; if (n[a] % W || o[a] % 32) die("a box's sides count in steps of 64, its corner in steps of 32", nullptr); }
    if (STRIDE != W) for (int a = 0; a < 3; a++) s.o[a] -= W, s.n[a] += 2 * W;   /* the windows that reach in */
    for (int a = 0; a < 3; a++) m *= (s.n[a] + 64) * f, c *= s.n[a] / 32 + 2, v *= s.n[a];
    s.ct = xm((size_t)m), s.h = xm((size_t)c * sizeof *s.h), s.out = xm((size_t)v), memset(s.out, 0, (size_t)v);
    if (STRIDE != W) s.num = calloc((size_t)v, 4), s.den = calloc((size_t)v, 4);
    double t0 = now();
    rd(&s), slots(f);
    const double t1 = now();
    int64_t *q[3], k[3] = {0};
    for (int a = 0; a < 3; a++) {
        q[a] = xm(sizeof(int64_t) * (size_t)(s.n[a] / 16 + 8));
        if (ref) { for (int64_t i = 0, x; (x = axis(ref[a], i)) >= 0; i++) if (x >= s.o[a] && x + W <= s.o[a] + s.n[a] && 2 * x >= W) q[a][k[a]++] = x - s.o[a]; }
        else for (int64_t x = 0; x + W <= s.n[a]; x += STRIDE) q[a][k[a]++] = x;
    }
    for (int64_t z = 0; z < k[0]; z++) for (int64_t y = 0; y < k[1]; y++) for (int64_t x = 0; x < k[2]; x++) { const int64_t t[3] = {q[0][z], q[1][y], q[2][x]}; if (any(&s, t)) put(&s, t); }
    rest(f);
    const double t2 = now();
    if (STRIDE != W) for (int64_t i = 0; i < v; i++) s.out[i] = s.den[i] > 0 ? (uint8_t)fmin(fmax(floor(10. * (s.num[i] / s.den[i])) + 128, 1), 255) : 0;
    each(s.n[0] / 16, blank, &s);
    FILE *g = fopen(path, "wb");
    if (!g) die("cannot write", path);
    const int64_t e = STRIDE == W ? 0 : W;
    for (int64_t z = 0; z < n[0]; z++) for (int64_t y = 0; y < n[1]; y++) if (fwrite(s.out + ((z + e) * s.n[1] + y + e) * s.n[2] + e, 1, (size_t)n[2], g) != (size_t)n[2]) die("cannot write", path);
    if (fclose(g)) die("cannot write", path);
    printf("gam box: %lld windows, read %.1f s, net %.1f s with its start, %.2f ms a window\n", (long long)NRUN, t1 - t0, t2 - t1, 1e3 * (t2 - t1) / (double)(NRUN ? NRUN : 1));
    return 0;
}
int main(int argc, char **argv)
{
    int k = 0;
    const char *v[16];
    int64_t ref[3] = {0};
    for (int i = 1; i < argc; i++) {
        if (strncmp(argv[i], "--", 2)) { if (k < 16) v[k++] = argv[i]; continue; }
        if (i + 1 == argc) die("no value for", argv[i]);
        const char *o = argv[i] + 2, *a = argv[++i];
        if (!strcmp(o, "stride")) STRIDE = atoi(a);
        else if (!strcmp(o, "batch")) B = atoi(a);
        else if (!strcmp(o, "q")) Q = (float)atof(a);
        else if (!strcmp(o, "threads")) NTH = atoi(a);
        else if (!strcmp(o, "ref")) { long long r[3]; if (sscanf(a, "%lld,%lld,%lld", r, r + 1, r + 2) != 3) die("--ref NZ,NY,NX", nullptr); for (int j = 0; j < 3; j++) ref[j] = r[j]; STRIDE = 32; }
        else die("what is", argv[i - 1]);
    }
    if ((STRIDE != W && STRIDE != 32) || B < 1 || B > 64 || NTH < 1 || NTH > 256) die("--stride 32 or 64, --batch 1 to 64, --threads 1 to 256", nullptr);
    for (int i = 0; i < W; i++) G[i] = (float)exp(-.5 * pow((i - W / 2) / 8., 2));   /* (the authors': its top at voxel 32) */
    for (uint32_t i = 0; i < 256; i++) { uint32_t c = i; for (int j = 0; j < 8; j++) c = c & 1 ? c >> 1 ^ 0x82f63b78u : c >> 1; CRC[i] = c; }
    if (k == 2 && !strcmp(v[0], "serve")) { CK = v[1], STRIDE = W; return serve(); }
    if (k != 11 || strcmp(v[0], "box")) return fprintf(stderr, "usage: gam box CKPT CT LEVEL Z Y X D H W OUT.u8 [options] | gam serve CKPT [options]\n"), 2;
    int64_t b[6];
    for (int i = 0; i < 6; i++) b[i] = atoll(v[4 + i]);
    CK = v[1];
    if (!(A = nt_arr_open(v[2]))) die(nt_data_error(), v[2]);
    return box(atoi(v[3]) ? 1 : 2, b, b + 3, v[10], ref[0] ? ref : nullptr);
}
