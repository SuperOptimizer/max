/* mend: a laid strip pulled back into its sheet (docs/fibre.md, 13, mending). Sheets wave over the fibres behind them, within .2 mm, and a strip laid through patches cuts straight through the waves: in most of the gaps in its fibres it hangs 2 voxels beside the papyrus.
     mend learn O CT.zarr GREYS THREADS [BLOCKS]   the profile of well-lying ground (grade 3), 9 greys, out of BLOCKS (48) blocks spread over the strip; written to GREYS
     mend run O CT.zarr GREYS THREADS              O.mend.i1 [H][W]: by how many 16ths of a voxel each node moves along its normal, outwards from the middle plus, 63 at most. Over 63 either way: the pull ran into its limit there, the shift is what is left after 63 is taken off (100: 37, and at the limit)
     mend draw O CT.zarr PIC THREADS [A B]         PIC [2 H][2 W] u8: the scan on the strip, a pixel every 4 voxels, the mean of the depths A .. B (-2 2; outwards plus, -4 .. 4); 0: nothing
     mend tight O CT.zarr OUT THREADS [STEP SEED]  how the strip lies in its sheet, for tools/tight.py: on one node by lot out of every STEP x STEP (40) the scan along the normal, -16 .. 16 voxels by halves, the mean of the place and four a voxel beside it; OUT: f4 records of 70: row, column, z, y, x, 65 greys (0: outside)
     mend flat O CT.zarr OUT THREADS             the scan on the strip at full size, a pixel a voxel (pixel i on node i / 8), for tools/flat: OUT.0 [8 H][8 W] u8, the mean of the depths -1 .. 1; OUT.1 .. OUT.4 [4 H][4 W], the means round 6, 3, -3 and -6 voxels outwards. 0: nothing there. MEND_SENSE (1, -1): which way is outwards, where O is only a part of a turn
     mend face O CT.zarr OUT THREADS [MID]       where the written face lies (section 15): OUT.face.i2 [H][W][4]: the way along the normal from the node to its place, in 1/64 voxel, outwards plus; the evidence of an edge there in thousandths (papyrus within less papyrus without, under 100: none of its own, laid by its neighbours);
                                                 the papyrus in the 4.5 voxels within, in thousandths, and from bit 10 on the most of it anywhere 8 voxels up or down, in 31sts; how far on the next and the last turn's surface lie, in quarters of a voxel (low byte, high byte; 255: none within 32). OUT.xyz.f4: the strip there. MID: how deep under the face the nodes shall lie; not given: as deep as the middle of this strip does now
   O.txt "H W .."; O.xyz.f4 [H][W][3] z y x in cells of 2 voxels (voxel = 2 cell - .5; nan: nothing), a node every 8 voxels; O.g.u8 [H][W] the grade. CT.zarr: the scan at the strip's own pitch, 8 to 10 um a voxel.
   How: at every half node (4 voxels) the scan's grey along the normal, -4 .. 4 voxels, the mean of four places, smoothed by one node along the height and half a node along the rows, is laid against GREYS at every shift of half a voxel, small shifts preferred (LAM); the best, smoothed again, moves the node. Grey alone; at most 4 voxels.
   The strip itself, its numbers of rows, columns and turns and its grades stay as they are: whoever wants the mended surface adds the layer (tools/mend.py). MEND_GB (4): the scan's unpacked pieces kept, a quarter as they are packed, the rest as they are used. The same as tools/bench/fib/flatmend.py, which drew the pictures the rule was judged by. */
#include <immintrin.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifndef _WIN32
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif
#include "nt_data.h"
enum { BR = 256, BC = 256, RIM = 12, FR = 20, K = 9, NS = 17, C = 64, MOST = 63 };
static const float LAM = 30;
static int64_t H, W, S[3];
static float *X, GREY[K], mid[3], sense = 1;
static uint8_t *G;
static int8_t *D;
static nt_arr *CT;
static _Atomic int64_t next, moved, nodes, pieces, limit, tread, tall;
typedef struct { int64_t r, c, key; } blk;
static blk *TODO;
static int64_t ntodo;
static _Noreturn void die(const char *a, const char *b) { fprintf(stderr, "mend: %s %s\n", a, b ? b : ""); exit(1); }
static void *xm(size_t n) { void *p = malloc(n ? n : 1); if (!p) die("no memory", nullptr); return p; }
static int64_t ns(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (int64_t)t.tv_sec * 1000000000 + t.tv_nsec; }
static void *slurp(const char *o, const char *e, size_t n)
{
    char p[1200];
    snprintf(p, sizeof p, "%s%s", o, e);
    FILE *h = fopen(p, "rb");
    void *b = xm(n);
    if (!h || fread(b, 1, n, h) != n) die("cannot read", p);
    fclose(h);
    return b;
}
/* a file as memory that the system may take back at any time: read (n bytes of it), or made new (n zeros) and written to */
static void *lay(const char *o, const char *e, size_t n, bool make)
{
#ifdef _WIN32
    if (!make) return slurp(o, e, n);
    void *b = xm(n);
    return memset(b, 0, n);
#else
    char p[1200];
    snprintf(p, sizeof p, "%s%s", o, e);
    const int h = open(p, make ? O_RDWR | O_CREAT | O_TRUNC : O_RDONLY, 0644);
    if (h < 0 || (make && ftruncate(h, (off_t)n)) || lseek(h, 0, SEEK_END) < (off_t)n) die("cannot read", p);
    void *b = mmap(nullptr, n, make ? PROT_READ | PROT_WRITE : PROT_READ, MAP_SHARED, h, 0);
    if (b == MAP_FAILED) die("cannot map", p);
    close(h);
    return b;
#endif
}
static void spill(const char *o, const char *e, const void *b, size_t n)
{
    char p[1200], q[1210];
    snprintf(p, sizeof p, "%s%s", o, e), snprintf(q, sizeof q, "%s.part", p);
    FILE *h = fopen(q, "wb");
    if (!h || fwrite(b, 1, n, h) != n || fclose(h)) die("cannot write", q);
    remove(p);
    if (rename(q, p)) die("cannot name", p);
}
/* the scan's pieces of 64^3 round a block: a table over them (-1: not asked for yet, 0: outside, else the number in the pool) */
typedef struct { int32_t *lut; int64_t lo[3], n[3], cl; uint8_t *pool; int cap, used; } scan;
static float ROOM = 6;   /* so far from the strip the scan is asked for, voxels */
static void frame(scan *s, const float *p, int64_t n)
{
    float a[3] = {1e9f, 1e9f, 1e9f}, b[3] = {-1e9f, -1e9f, -1e9f};
    for (int64_t i = 0; i < n; i++) if (!isnan(p[3 * i])) for (int d = 0; d < 3; d++) { const float v = p[3 * i + d]; a[d] = v < a[d] ? v : a[d], b[d] = v > b[d] ? v : b[d]; }
    for (int d = 0; d < 3; d++) s->lo[d] = ((int64_t)floorf(a[d] - ROOM) >> 6) - 1, s->n[d] = ((int64_t)floorf(b[d] + ROOM + 1) >> 6) + 2 - s->lo[d];
    const int64_t m = s->n[0] * s->n[1] * s->n[2];
    if (m > s->cl) free(s->lut), s->lut = xm((size_t)m * 4), s->cl = m;
    for (int64_t z = 0; z < s->n[0]; z++) for (int64_t y = 0; y < s->n[1]; y++) for (int64_t x = 0; x < s->n[2]; x++) {
        const int64_t q[3] = {z + s->lo[0], y + s->lo[1], x + s->lo[2]};
        s->lut[(z * s->n[1] + y) * s->n[2] + x] = !z || !y || !x || z == s->n[0] - 1 || y == s->n[1] - 1 || x == s->n[2] - 1 || q[0] < 0 || q[1] < 0 || q[2] < 0 || q[0] * C >= S[0] || q[1] * C >= S[1] || q[2] * C >= S[2] ? 0 : -1;
    }
    if (!s->pool) s->cap = 512, s->pool = xm((size_t)s->cap * C * C * C + 64), memset(s->pool, 0, C * C * C);   /* (piece 0, nothing, is read before any other where a block begins beside the papyrus) */
    s->used = 1;
}
/* the pieces as the threads want them, kept for all of them: neighbouring blocks and the turns through one place ask for each some seven times, and reading one out of the scan's own pieces of 128^3 (smoothed over their seams where they were packed coarsely) costs
   a millisecond, a copy a small part of that. Shelves of eight, the one longest unused goes */
typedef struct { pthread_mutex_t mu; int64_t key[8]; uint32_t used[8], now; } shelf;
static shelf *SHELF; static uint8_t *BANK; static int64_t NSHELF; static _Atomic int64_t found;
static void shelves(double bytes)
{
    NSHELF = (int64_t)(bytes / (8. * C * C * C));
    if (NSHELF < 1) { NSHELF = 0; return; }
    SHELF = xm((size_t)NSHELF * sizeof *SHELF), BANK = xm((size_t)NSHELF * 8 * C * C * C), memset(SHELF, 0, (size_t)NSHELF * sizeof *SHELF);
    for (int64_t i = 0; i < NSHELF; i++) pthread_mutex_init(&SHELF[i].mu, nullptr);
}
static void piece(int64_t z, int64_t y, int64_t x, uint8_t *o)
{
    const size_t n = C * C * C;
    const int64_t key = (z << 40 | y << 20 | x) + 1, at = NSHELF ? (int64_t)(((uint64_t)key * 0x9E3779B97F4A7C15u >> 20) % (uint64_t)NSHELF) : 0;
    shelf *f = SHELF + at;
    if (NSHELF) {
        pthread_mutex_lock(&f->mu);
        for (int i = 0; i < 8; i++) if (f->key[i] == key) { f->used[i] = ++f->now, memcpy(o, BANK + (size_t)(at * 8 + i) * n, n), pthread_mutex_unlock(&f->mu), found++; return; }
        pthread_mutex_unlock(&f->mu);
    }
    if (nt_arr_read(CT, (int64_t[]){z * C, y * C, x * C, C, C, C}, NT_D_U8, o)) die("the scan:", nt_data_error());
    if (!NSHELF) return;
    pthread_mutex_lock(&f->mu);
    int k = 0;
    for (int i = 0; i < 8; i++) { if (f->key[i] == key) { pthread_mutex_unlock(&f->mu); return; } if (f->used[i] < f->used[k]) k = i; }
    f->key[k] = key, f->used[k] = ++f->now, memcpy(BANK + (size_t)(at * 8 + k) * n, o, n);
    pthread_mutex_unlock(&f->mu);
}
static int32_t ask(scan *s, int64_t i)
{
    if (s->lut[i] >= 0) return s->lut[i];
    if (s->used >= 8191) die("a block touches too many pieces of the scan", nullptr);
    if (s->used >= s->cap) { s->cap *= 2; if (!(s->pool = realloc(s->pool, (size_t)s->cap * C * C * C + 64))) die("no memory", nullptr); }
    const int64_t t = ns(), z = i / s->n[2] / s->n[1] + s->lo[0], y = i / s->n[2] % s->n[1] + s->lo[1], x = i % s->n[2] + s->lo[2];
    piece(z, y, x, s->pool + (int64_t)s->used * C * C * C);
    pieces++, tread += ns() - t;
    return s->lut[i] = s->used++;
}
static void forget(scan *s) { s->used = 1; for (int64_t i = 0; i < s->n[0] * s->n[1] * s->n[2]; i++) if (s->lut[i] > 0) s->lut[i] = -1; }   /* the pieces read so far make room */
static float voxel(scan *s, int64_t z, int64_t y, int64_t x)
{
    int64_t q[3] = {(z >> 6) - s->lo[0], (y >> 6) - s->lo[1], (x >> 6) - s->lo[2]};
    for (int d = 0; d < 3; d++) if (q[d] < 0 || q[d] >= s->n[d]) return 0;
    const int64_t k = ask(s, (q[0] * s->n[1] + q[1]) * s->n[2] + q[2]);
    return k ? s->pool[k * C * C * C + ((z & 63) * C + (y & 63)) * C + (x & 63)] : 0;
}
static float one(scan *s, float pz, float py, float px)
{
    const float a = floorf(pz), b = floorf(py), c = floorf(px), f = pz - a, g = py - b, h = px - c;
    const int64_t z = (int64_t)a, y = (int64_t)b, x = (int64_t)c;
    float e[4];
    for (int i = 0; i < 4; i++) { const float u = voxel(s, z + (i >> 1), y + (i & 1), x), v = voxel(s, z + (i >> 1), y + (i & 1), x + 1); e[i] = u + h * (v - u); }
    e[0] += g * (e[1] - e[0]), e[2] += g * (e[3] - e[2]);
    return e[0] + f * (e[2] - e[0]);
}
static __m256 pair(const uint8_t *b, __m256i i, __m256 v)   /* two neighbours along x, blended */
{
    const __m256i g = _mm256_i32gather_epi32((const int *)(const void *)b, i, 1), m = _mm256_set1_epi32(255);
    const __m256 p = _mm256_cvtepi32_ps(_mm256_and_si256(g, m)), q = _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(g, 8), m));
    return _mm256_fmadd_ps(v, _mm256_sub_ps(q, p), p);
}
static __m256 eight(scan *s, __m256 pz, __m256 py, __m256 px)   /* the scan at eight places */
{
    const __m256 fz = _mm256_floor_ps(pz), fy = _mm256_floor_ps(py), fx = _mm256_floor_ps(px), t = _mm256_sub_ps(pz, fz), u = _mm256_sub_ps(py, fy), v = _mm256_sub_ps(px, fx);
    const __m256i z = _mm256_cvttps_epi32(fz), y = _mm256_cvttps_epi32(fy), x = _mm256_cvttps_epi32(fx), m = _mm256_set1_epi32(63), no = _mm256_setzero_si256();
#define PC(e, d) _mm256_max_epi32(no, _mm256_min_epi32(_mm256_set1_epi32((int)s->n[d] - 1), _mm256_sub_epi32(_mm256_srai_epi32(e, 6), _mm256_set1_epi32((int)s->lo[d]))))
    const __m256i li = _mm256_add_epi32(_mm256_mullo_epi32(_mm256_add_epi32(_mm256_mullo_epi32(PC(z, 0), _mm256_set1_epi32((int)s->n[1])), PC(y, 1)), _mm256_set1_epi32((int)s->n[2])), PC(x, 2)), zz = _mm256_and_si256(z, m), yy = _mm256_and_si256(y, m), xx = _mm256_and_si256(x, m);
    __m256i id = _mm256_i32gather_epi32(s->lut, li, 4);
    if (_mm256_movemask_ps(_mm256_castsi256_ps(id))) { int l[8]; _mm256_storeu_si256((__m256i *)(void *)l, li); for (int i = 0; i < 8; i++) ask(s, l[i]); id = _mm256_i32gather_epi32(s->lut, li, 4); }
    const __m256i at = _mm256_or_si256(_mm256_or_si256(_mm256_slli_epi32(id, 18), _mm256_slli_epi32(zz, 12)), _mm256_or_si256(_mm256_slli_epi32(yy, 6), xx));
    const int rim = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_or_si256(_mm256_or_si256(_mm256_cmpeq_epi32(zz, m), _mm256_cmpeq_epi32(yy, m)), _mm256_cmpeq_epi32(xx, m))));
    __m256 r = _mm256_setzero_ps();
    if (rim != 255) {
        const __m256i in = _mm256_andnot_si256(_mm256_or_si256(_mm256_or_si256(_mm256_cmpeq_epi32(zz, m), _mm256_cmpeq_epi32(yy, m)), _mm256_cmpeq_epi32(xx, m)), at);   /* (places at a piece's rim are read one by one) */
        const __m256 a = pair(s->pool, in, v), b = pair(s->pool + C, in, v), c = pair(s->pool + C * C, in, v), d = pair(s->pool + C * C + C, in, v), e = _mm256_fmadd_ps(u, _mm256_sub_ps(b, a), a), g = _mm256_fmadd_ps(u, _mm256_sub_ps(d, c), c);
        r = _mm256_fmadd_ps(t, _mm256_sub_ps(g, e), e);
    }
    if (rim) { float o[8], a[8], b[8], c[8]; _mm256_storeu_ps(o, r), _mm256_storeu_ps(a, pz), _mm256_storeu_ps(b, py), _mm256_storeu_ps(c, px); for (int i = 0; i < 8; i++) if (rim >> i & 1) o[i] = one(s, a[i], b[i], c[i]); r = _mm256_loadu_ps(o); }
    return r;
}
static int gauss(float s, float *k)
{
    const int r = (int)(4 * s + .5f);   /* (scipy's) */
    float t = 0;
    for (int i = -r; i <= r; i++) t += k[i + r] = expf(-.5f * (float)(i * i) / (s * s));
    for (int i = 0; i <= 2 * r; i++) k[i] /= t;
    return r;
}
static int64_t mir(int64_t i, int64_t n) { while (i < 0 || i >= n) i = i < 0 ? -1 - i : 2 * n - 1 - i; return i; }
static void add(float *o, const float *q, float c, int64_t n)
{
    const __m256 k = _mm256_set1_ps(c);
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) _mm256_storeu_ps(o + i, _mm256_fmadd_ps(k, _mm256_loadu_ps(q + i), _mm256_loadu_ps(o + i)));
    for (; i < n; i++) o[i] += c * q[i];
}
static void blur(float *a, float *t, int64_t h, int64_t w, float sy, float sx)   
{
    float k[64], *g = xm((size_t)(w + 128) * 4);
    int r = gauss(sy, k);
    memset(t, 0, (size_t)(h * w) * 4);
    for (int64_t y = 0; y < h; y++) for (int e = -r; e <= r; e++) add(t + y * w, a + mir(y + e, h) * w, k[e + r], w);
    r = gauss(sx, k), memset(a, 0, (size_t)(h * w) * 4);
    for (int64_t y = 0; y < h; y++) {
        memcpy(g + r, t + y * w, (size_t)w * 4);
        for (int e = 1; e <= r; e++) g[r - e] = t[y * w + mir(-e, w)], g[r + w - 1 + e] = t[y * w + mir(w - 1 + e, w)];
        for (int e = 0; e <= 2 * r; e++) add(a + y * w, g + e, k[e], w);
    }
    free(g);
}
/* the block's nodes with a rim, their normals (of positions smoothed over 5 x 5 nodes) */
static void normals(const float *p, float *n, int64_t h, int64_t w)
{
    float *m = xm((size_t)(h * w) * 16);
    for (int64_t y = 0; y < h; y++) for (int64_t x = 0; x < w; x++) {
        float s[4] = {};
        for (int64_t a = -2; a < 3; a++) for (int64_t b = -2; b < 3; b++) { const float *q = p + 3 * (mir(y + a, h) * w + mir(x + b, w)); if (!isnan(q[0])) s[0] += q[0], s[1] += q[1], s[2] += q[2], s[3]++; }
        const float d = s[3] > 0 ? 1 / s[3] : 0;
        for (int i = 0; i < 3; i++) m[4 * (y * w + x) + i] = s[i] * d;
    }
    for (int64_t y = 0; y < h; y++) for (int64_t x = 0; x < w; x++) {
        const float *a = m + 4 * ((y + 1 < h ? y + 1 : y) * w + x), *b = m + 4 * ((y ? y - 1 : y) * w + x), *c = m + 4 * (y * w + (x + 1 < w ? x + 1 : x)), *d = m + 4 * (y * w + (x ? x - 1 : x));
        const float u[3] = {a[0] - b[0], a[1] - b[1], a[2] - b[2]}, v[3] = {c[0] - d[0], c[1] - d[1], c[2] - d[2]}, q[3] = {u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]}, l = sqrtf(q[0] * q[0] + q[1] * q[1] + q[2] * q[2]);
        for (int i = 0; i < 3; i++) n[3 * (y * w + x) + i] = l > 1e-6f ? sense * q[i] / l : 0;
    }
    free(m);
}
static void smooth(const float *p, float *o, int64_t h, int64_t w)   /* the places' means over 5 x 5 nodes: normals of these do not turn at a hop */
{
    for (int64_t y = 0; y < h; y++) for (int64_t x = 0; x < w; x++) {
        float s[4] = {};
        const int64_t i = 3 * (y * w + x);
        for (int64_t a = y > 2 ? y - 2 : 0; a < h && a < y + 3; a++) for (int64_t b = x > 2 ? x - 2 : 0; b < w && b < x + 3; b++) { const float *q = p + 3 * (a * w + b); if (!isnan(q[0])) s[0] += q[0], s[1] += q[1], s[2] += q[2], s[3]++; }
        for (int d = 0; d < 3; d++) o[i + d] = isnan(p[i]) ? NAN : s[d] / s[3];
    }
}
static bool learning, drawing, rays, flat, facing, trying;
static uint8_t *FLAT[5];
static int64_t STEP = 40, SEED = 1;
static FILE *RAYS;
static pthread_mutex_t RLOCK = PTHREAD_MUTEX_INITIALIZER;
/* U [K][2 h][2 w]: the profiles; ok: there. A half node's four places lie at -1/8 and +1/8 node round it */
static float *profiles(scan *s, const float *p, const float *n, int64_t h, int64_t w, uint8_t *ok)
{
    const int64_t w2 = 2 * w, w4 = 4 * w, m = 2 * h * w2;
    float *U = xm((size_t)m * 4 * (K + 2)), *q = U + K * m, *t = q + m, *R = xm((size_t)(w4 + 8) * 4 * 6 + (size_t)w * 24), *N = R + 6 * (w4 + 8);
    memset(U, 0, (size_t)m * 4 * K), memset(ok, 1, (size_t)m);
    for (int64_t y = 0; y < 4 * h; y++) {
        if (s->used > 1024) forget(s);   /* (where the strip hops, a block touches more pieces than the table holds; and each thread keeps its own) */
        float yy = (float)y / 4 - .125f;
        yy = yy < 0 ? 0 : yy > (float)h - 1.001f ? (float)h - 1.001f : yy;
        const int64_t i = (int64_t)yy;
        const float f = yy - (float)i, *a = p + 3 * i * w, *b = n + 3 * i * w;
        for (int64_t j = 0; j < w; j++) for (int d = 0; d < 3; d++) N[6 * j + d] = (1 - f) * a[3 * j + d] + f * a[3 * (w + j) + d], N[6 * j + 3 + d] = (1 - f) * b[3 * j + d] + f * b[3 * (w + j) + d];
        for (int64_t x = 0; x < w4; x++) {
            float xx = (float)x / 4 - .125f;
            xx = xx < 0 ? 0 : xx > (float)w - 1.001f ? (float)w - 1.001f : xx;
            const int64_t j = (int64_t)xx;
            const float g = xx - (float)j, *e = N + 6 * j;
            const bool no = isnan(e[0]) || isnan(e[6]);
            for (int d = 0; d < 6; d++) R[d * (w4 + 8) + x] = no ? d < 3 ? -1000.f : 0.f : (1 - g) * e[d] + g * e[6 + d];
            if (no) ok[y / 2 * w2 + x / 2] = 0;
        }
        for (int d = 0; d < 6; d++) for (int64_t x = w4; x < w4 + 8; x++) R[d * (w4 + 8) + x] = d < 3 ? -1000.f : 0.f;
        for (int k = 0; k < K; k++) {
            float *u = U + k * m + y / 2 * w2;
            const __m256 o = _mm256_set1_ps((float)(k - 4)), fourth = _mm256_set1_ps(.25f);
            for (int64_t x = 0; x < w4; x += 8) {
                const float *r = R + x;
                const int64_t l = w4 + 8;
                const __m256 v = _mm256_mul_ps(fourth, eight(s, _mm256_fmadd_ps(o, _mm256_loadu_ps(r + 3 * l), _mm256_loadu_ps(r)), _mm256_fmadd_ps(o, _mm256_loadu_ps(r + 4 * l), _mm256_loadu_ps(r + l)), _mm256_fmadd_ps(o, _mm256_loadu_ps(r + 5 * l), _mm256_loadu_ps(r + 2 * l))));
                float e[8];
                _mm256_storeu_ps(e, v);
                for (int64_t i2 = 0; i2 < 4 && x / 2 + i2 < w2; i2++) u[x / 2 + i2] += e[2 * i2] + e[2 * i2 + 1];
            }
        }
    }
    free(R);
    if (drawing) return U;
    for (int64_t i = 0; i < m; i++) q[i] = ok[i];
    for (int k = 0; k < K; k++) { float *u = U + k * m; for (int64_t i = 0; i < m; i++) u[i] = ok[i] ? u[i] : 0; blur(u, t, 2 * h, w2, 2, 1); }
    blur(q, t, 2 * h, w2, 2, 1);
    for (int k = 0; k < K; k++) { float *u = U + k * m; for (int64_t i = 0; i < m; i++) u[i] /= q[i] + 1e-3f; }
    return U;
}
static float expect(const float g[K], float x)   /* the greys beyond their ends: air within, the next sheet's edge without */
{
    if (x <= -9) return 50;
    if (x < -4) return 50 + (g[0] - 50) * (x + 9) / 5;
    if (x >= 9) return 66;
    if (x >= 4) return g[K - 1] + (66 - g[K - 1]) * (x - 4) / 5;
    const int i = (int)(x + 4);
    return g[i] + (g[i + 1] - g[i]) * (x + 4 - (float)i);
}
static void fit(const float *U, int64_t m, const float T[NS][K], float *o, uint8_t *best)   /* at m places: the best shift, between the steps of half a voxel by a parabola; and its step */
{
    for (int64_t i = 0; i < m; i += 8) {
        const int n = m - i < 8 ? (int)(m - i) : 8;
        float u[K][8] = {}, c[NS][8];
        for (int k = 0; k < K; k++) memcpy(u[k], U + k * m + i, (size_t)n * 4);
        for (int s = 0; s < NS; s++) {
            const float d = .5f * (float)(s - 8);
            __m256 e = _mm256_setzero_ps();
            for (int k = 0; k < K; k++) { const __m256 v = _mm256_sub_ps(_mm256_loadu_ps(u[k]), _mm256_set1_ps(T[s][k])); e = _mm256_fmadd_ps(v, v, e); }
            _mm256_storeu_ps(c[s], _mm256_add_ps(_mm256_mul_ps(e, _mm256_set1_ps(1.f / K)), _mm256_set1_ps(LAM * d * d)));
        }
        for (int l = 0; l < n; l++) {
            int b = 0;
            for (int s = 1; s < NS; s++) if (c[s][l] < c[b][l]) b = s;
            best[i + l] = (uint8_t)b;
            if (!o) continue;
            const int j = b < 1 ? 1 : b > NS - 2 ? NS - 2 : b;
            const float q = c[j - 1][l] - 2 * c[j][l] + c[j + 1][l];
            float r = (c[j - 1][l] - c[j + 1][l]) / (q > 1e-3f ? q : 1e-3f);
            r = r < -1 ? -1 : r > 1 ? 1 : r, o[i + l] = .5f * (float)(j - 8) + .25f * r;
        }
    }
}
static void shifts(const float g[K], float T[NS][K]) { for (int s = 0; s < NS; s++) for (int k = 0; k < K; k++) T[s][k] = expect(g, (float)(k - 4) - .5f * (float)(s - 8)); }
static float *LU[4096]; static uint8_t *LO[4096]; static int64_t LM[4096];   /* learn: the blocks' profiles stay */
static uint8_t *PIC; static int DA, DB;   /* draw: the picture [2 H][2 W], the mean of the depths DA .. DB */
/* flat: one block's pixels, K of them a node, at the depths e[0 .. ne), into o [K H][K W] */
static void lie(scan *s, const float *p, const float *n, int64_t h, int64_t w, int64_t a, int64_t b, int64_t r0, int64_t r1, int64_t c0, int64_t c1, int k, const float *e, int ne, uint8_t *o)
{
    const float at = k == 8 ? 0 : .0625f;   /* (a pixel of half the size lies in the middle of its four) */
    const int64_t x0 = k * (c0 - b), x1 = k * (c1 - b), m = x1 - x0, l = (m + 7) / 8 * 8 + 8;
    float *R = xm((size_t)l * 4 * 6);
    const __m256 q = _mm256_set1_ps(1.f / (float)ne);
    for (int64_t y = k * (r0 - a); y < k * (r1 - a); y++) {
        float yy = (float)y / (float)k + at;
        yy = yy > (float)h - 1.001f ? (float)h - 1.001f : yy;
        const int64_t i = (int64_t)yy;
        const float f = yy - (float)i;
        for (int64_t x = 0; x < l; x++) {
            float xx = (float)(x0 + (x < m ? x : m - 1)) / (float)k + at;
            xx = xx > (float)w - 1.001f ? (float)w - 1.001f : xx;
            const int64_t j = (int64_t)xx, u = 3 * (i * w + j), v = u + 3 * w;
            const float g = xx - (float)j, A = (1 - f) * (1 - g), B = (1 - f) * g, D_ = f * (1 - g), E = f * g;
            const bool no = isnan(p[u]) || isnan(p[u + 3]) || isnan(p[v]) || isnan(p[v + 3]);
            for (int d = 0; d < 3; d++) R[d * l + x] = no ? -1000.f : A * p[u + d] + B * p[u + 3 + d] + D_ * p[v + d] + E * p[v + 3 + d], R[(3 + d) * l + x] = no ? 0 : A * n[u + d] + B * n[u + 3 + d] + D_ * n[v + d] + E * n[v + 3 + d];
        }
        uint8_t *t = o + (k * a + y) * k * W + k * b + x0;
        for (int64_t x = 0; x < m; x += 8) {
            const float *r = R + x;
            __m256 v = _mm256_setzero_ps();
            for (int j = 0; j < ne; j++) { const __m256 z = _mm256_set1_ps(e[j]); v = _mm256_add_ps(v, eight(s, _mm256_fmadd_ps(z, _mm256_loadu_ps(r + 3 * l), _mm256_loadu_ps(r)), _mm256_fmadd_ps(z, _mm256_loadu_ps(r + 4 * l), _mm256_loadu_ps(r + l)), _mm256_fmadd_ps(z, _mm256_loadu_ps(r + 5 * l), _mm256_loadu_ps(r + 2 * l)))); }
            float c[8];
            _mm256_storeu_ps(c, _mm256_mul_ps(v, q));
            for (int64_t j = 0; j < 8 && x + j < m; j++) t[x + j] = r[j] < -500 ? 0 : c[j] < 1 ? 1 : c[j] > 255 ? 255 : (uint8_t)(c[j] + .5f);
        }
    }
    free(R);
}
static void face(scan *s, const float *p, const float *n, int64_t h, int64_t w, int64_t a, int64_t b, int64_t r0, int64_t r1, int64_t c0, int64_t c1);
static void *work(void *arg)
{
    (void)arg;
    scan s = {};
    float T[NS][K];
    shifts(GREY, T);
    const int64_t t0 = ns();
    for (int64_t j; (j = next++) < ntodo;) {
        const int64_t rim = facing ? FR : RIM, r0 = TODO[j].r, c0 = TODO[j].c, r1 = r0 + BR < H ? r0 + BR : H, c1 = c0 + BC < W ? c0 + BC : W, a = r0 > rim ? r0 - rim : 0, b = c0 > rim ? c0 - rim : 0, a1 = r1 + rim < H ? r1 + rim : H, b1 = c1 + rim < W ? c1 + rim : W, h = a1 - a, w = b1 - b, m = 4 * h * w;
        float *p = xm((size_t)(h * w) * 24), *n = p + 3 * h * w;
        for (int64_t y = 0; y < h; y++) for (int64_t x = 0; x < w; x++) for (int d = 0; d < 3; d++) p[3 * (y * w + x) + d] = 2 * X[3 * ((a + y) * W + b + x) + d] - .5f;
        if (facing) smooth(p, n, h, w), normals(n, n, h, w); else normals(p, n, h, w);
        frame(&s, p, h * w);
        if (facing) { face(&s, p, n, h, w, a, b, r0, r1, c0, c1), free(p); continue; }
        if (rays) {   /* a node by lot out of every square of the strip */
            for (int64_t y = r0 / STEP; y * STEP < r1; y++) for (int64_t x = c0 / STEP; x * STEP < c1; x++) {
                uint64_t q = (uint64_t)(y * 1000003 + x) * 0x9E3779B97F4A7C15u + (uint64_t)SEED * 0xD1B54A32D192ED03u;
                q = (q ^ q >> 31) * 0xBF58476D1CE4E5B9u, q ^= q >> 29;
                const int64_t r = y * STEP + (int64_t)(q % (uint64_t)STEP), e = x * STEP + (int64_t)((q >> 32) % (uint64_t)STEP);
                if (r < r0 || r >= r1 || e < c0 || e >= c1) continue;
                const int64_t at = 3 * ((r - a) * w + e - b);
                const float *g0 = p + at, *z = n + at;
                if (isnan(g0[0]) || (z[0] == 0 && z[1] == 0 && z[2] == 0)) continue;
                const int k = fabsf(z[0]) < .6f ? 0 : 1;   /* two ways along the sheet */
                float u[3] = {-z[k] * z[0], -z[k] * z[1], -z[k] * z[2]}, o[70] = {(float)r, (float)e, g0[0], g0[1], g0[2]};
                u[k] += 1;
                const float l = 1 / sqrtf(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
                for (int d = 0; d < 3; d++) u[d] *= l;
                const float v[3] = {z[1] * u[2] - z[2] * u[1], z[2] * u[0] - z[0] * u[2], z[0] * u[1] - z[1] * u[0]};
                for (int i = 0; i < 65; i++) {
                    const float h2 = .5f * (float)(i - 32);
                    for (int j2 = 0; j2 < 5; j2++) { const float f = j2 == 1 ? 1 : j2 == 2 ? -1 : 0, g = j2 == 3 ? 1 : j2 == 4 ? -1 : 0; o[5 + i] += .2f * one(&s, g0[0] + h2 * z[0] + f * u[0] + g * v[0], g0[1] + h2 * z[1] + f * u[1] + g * v[1], g0[2] + h2 * z[2] + f * u[2] + g * v[2]); }
                }
                pthread_mutex_lock(&RLOCK);
                if (fwrite(o, 4, 70, RAYS) != 70) die("cannot write the rays", nullptr);
                nodes++;
                pthread_mutex_unlock(&RLOCK);
            }
            free(p);
            continue;
        }
        if (flat) {
            static const float e[5][3] = {{-1, 0, 1}, {5, 6, 7}, {2, 3, 4}, {-4, -3, -2}, {-7, -6, -5}};
            for (int64_t y = r0; y < r1; y += BR / 4) for (int64_t x = c0; x < c1; x += BC / 4) {   /* (in sixteen parts: where the strip hops, a whole block touches more pieces than a scan's table holds) */
                forget(&s);
                for (int i = 0; i < 5; i++) lie(&s, p, n, h, w, a, b, y, y + BR / 4 < r1 ? y + BR / 4 : r1, x, x + BC / 4 < c1 ? x + BC / 4 : c1, i ? 4 : 8, e[i], 3, FLAT[i]);
            }
            free(p);
            continue;
        }
        uint8_t *ok = xm((size_t)m);
        float *U = profiles(&s, p, n, h, w, ok);
        free(p);
        if (drawing) {
            for (int64_t y = 2 * (r0 - a); y < 2 * (r1 - a); y++) for (int64_t x = 2 * (c0 - b); x < 2 * (c1 - b); x++) {
                float g = 0;
                for (int k = DA + 4; k <= DB + 4; k++) g += U[(k * 2 * h + y) * 2 * w + x];
                g /= (float)(DB - DA + 1);
                PIC[(2 * a + y) * 2 * W + 2 * b + x] = !ok[y * 2 * w + x] ? 0 : g < 1 ? 1 : g > 255 ? 255 : (uint8_t)(g + .5f);
            }
            free(U), free(ok);
            continue;
        }
        if (learning) {
            for (int64_t y = 0; y < 2 * h; y++) for (int64_t x = 0; x < 2 * w; x++) ok[y * 2 * w + x] &= G[(a + y / 2) * W + b + x / 2] == 3;
            LU[j] = U, LO[j] = ok, LM[j] = m;
            continue;
        }
        float *d = xm((size_t)m * 16), *q = d + m, *e = q + m, *t = e + m;
        uint8_t *best = xm((size_t)m);
        fit(U, m, T, d, best);
        for (int64_t i = 0; i < m; i++) d[i] = ok[i] ? d[i] : 0, q[i] = ok[i], e[i] = ok[i] && (!best[i] || best[i] == NS - 1);
        blur(d, t, 2 * h, 2 * w, 1.5f, 1.3f), blur(q, t, 2 * h, 2 * w, 1.5f, 1.3f), blur(e, t, 2 * h, 2 * w, 1.5f, 1.3f);
        for (int64_t r = r0; r < r1; r++) for (int64_t c = c0; c < c1; c++) {
            const int64_t i = (r - a) * 2 * 2 * w + (c - b) * 2, k = r * W + c;
            if (isnan(X[3 * k])) continue;
            float v = rintf(16 * d[i] / (q[i] + 1e-3f));
            v = v < -MOST ? -MOST : v > MOST ? MOST : v, nodes++, moved += fabsf(v) > 16;
            if (e[i] > .5f * q[i] && v != 0) v += v < 0 ? -MOST : MOST, limit++;
            D[k] = (int8_t)v;
        }
        free(d), free(U), free(ok), free(best);
    }
    free(s.lut), free(s.pool), tall += ns() - t0;
    return nullptr;
}
/* face. A cell is half a node; NT places along its normal, half a voxel apart, the middle one on the strip; NJ of them (11 voxels to either side) may be the face. The rule is src/dense.c's: papyrus over the 4.5 voxels within, none over the 3.5 without, a steep rise between; near the strip; no papyrus on the way out to it; the turns
   before and after, 5 voxels off at the least, want faces of their own on the same ray. All smooth along the sheet (semi-global matching, eight ways), and smooth in space, not against the strip: where the strip hops, the levels of one side are the other's plus the hop */
enum { NT = 129, MID = 64, NJ = 45, J0 = MID - 22, SP = 10, PADJ = 20, NK = 88, NM = NJ + PADJ };
static float PRI = .025f, REACH = 8, P1 = .06f, P2 = .5f;
static float AIR = 90, DEEP, SOFT = 1.1f;   /* SOFT: how wide the last mean is, in half nodes */
static int16_t *FACE; static float *GONE;
static uint8_t *CUTS;   /* out of O.cut.u8 where it is there: 1: the step to the next column goes over to another sheet, 2: the step to the next row does, 4: no node */
static float *TRY; static _Atomic int64_t tried, SPENT[5];   /* SPENT (MEND_TIME=1): on the turns beside, the rays, the costs, the matching, the places */
/* every second node of every second row in a net of cells of 32 voxels, cell by cell (a chain through the strip itself cost nine tenths of the whole time): its place in voxels, its normal in 1/127, its column */
typedef struct { float p[3]; int8_t n[3], none; int32_t col; } knot;
static uint32_t *HD, NKN; static knot *KN; static int64_t HS[3];
static void normal(const float *p, int64_t h, int64_t w, int64_t y, int64_t x, int64_t e, float o[3])
{
    const int64_t a = y + e < h ? y + e : y, b = y >= e ? y - e : y, c = x + e < w ? x + e : x, d = x >= e ? x - e : x;
    const float *A = p + 3 * (a * w + x), *B = p + 3 * (b * w + x), *D_ = p + 3 * (y * w + c), *E = p + 3 * (y * w + d);
    o[0] = o[1] = o[2] = 0;
    if (a == b || c == d || isnan(A[0]) || isnan(B[0]) || isnan(D_[0]) || isnan(E[0])) return;
    const float u[3] = {A[0] - B[0], A[1] - B[1], A[2] - B[2]}, v[3] = {D_[0] - E[0], D_[1] - E[1], D_[2] - E[2]}, q[3] = {u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]}, l = sqrtf(q[0] * q[0] + q[1] * q[1] + q[2] * q[2]);
    if (l > 1e-6f) for (int i = 0; i < 3; i++) o[i] = sense * q[i] / l;
}
static void nets(void)
{
    for (int d = 0; d < 3; d++) HS[d] = (S[d] >> 5) + 1;
    const size_t cells = (size_t)(HS[0] * HS[1] * HS[2]);
    const int64_t hh = (H + 1) / 2, hw = (W + 1) / 2;
    HD = xm((cells + 1) * 4), memset(HD, 0, (cells + 1) * 4);
    uint32_t *at = xm((size_t)(hh * hw) * 4);
    int8_t *no = xm((size_t)(hh * hw) * 3);
    for (int64_t y = 0; y < hh; y++) for (int64_t x = 0; x < hw; x++) {
        const int64_t i = y * hw + x;
        const float *p = X + 3 * (2 * y * W + 2 * x);
        at[i] = UINT32_MAX;
        if (isnan(p[0])) continue;
        float n[3];
        normal(X, H, W, 2 * y, 2 * x, 3, n);
        if (n[0] == 0 && n[1] == 0 && n[2] == 0) continue;
        int64_t c[3];
        bool in = true;
        for (int d = 0; d < 3; d++) no[3 * i + d] = (int8_t)rintf(127 * n[d]), c[d] = (int64_t)(2 * p[d]) >> 5, in &= p[d] >= 0 && c[d] < HS[d];
        if (in) at[i] = (uint32_t)((c[0] * HS[1] + c[1]) * HS[2] + c[2]), HD[at[i] + 1]++;
    }
    for (size_t i = 0; i < cells; i++) HD[i + 1] += HD[i];
    NKN = HD[cells], KN = xm(((size_t)NKN + 1) * sizeof *KN);
    for (int64_t i = hh * hw - 1; i >= 0; i--) {   /* (from the end, so that a cell keeps the order of the strip; HD[c + 1] counts down to its cell's first) */
        if (at[i] == UINT32_MAX) continue;
        const float *p = X + 3 * (2 * (i / hw) * W + 2 * (i % hw));
        KN[--HD[at[i] + 1]] = (knot){{2 * p[0] - .5f, 2 * p[1] - .5f, 2 * p[2] - .5f}, {no[3 * i], no[3 * i + 1], no[3 * i + 2]}, 0, (int32_t)(2 * (i % hw))};
    }
    free(at), free(no);
}
static float beside(const float p[3], const float z[3], int64_t col, float sg)   /* how far along the normal (sg: 1 outwards, -1 inwards) another turn of the strip lies, 4 to 32 voxels; 99: none */
{
    float best = 99, miss = 1e9f;
    int64_t did[64];
    int nd = 0;
    for (float d = 8; d < 33; d += 8) {
        if (best < d - 12) break;
        int64_t k[3];
        for (int a = 0; a < 3; a++) k[a] = (int64_t)floorf((p[a] + sg * d * z[a] - 16) / 32);   /* (the eight cells nearest to the place) */
        for (int e = 0; e < 8; e++) {
            const int64_t q[3] = {k[0] + (e >> 2), k[1] + (e >> 1 & 1), k[2] + (e & 1)};
            if (q[0] < 0 || q[1] < 0 || q[2] < 0 || q[0] >= HS[0] || q[1] >= HS[1] || q[2] >= HS[2]) continue;
            const int64_t at = (q[0] * HS[1] + q[1]) * HS[2] + q[2];
            bool seen = false;
            for (int j = 0; j < nd; j++) seen |= did[j] == at;
            if (seen) continue;
            did[nd++] = at;
            const uint32_t end = (size_t)at + 1 < (size_t)(HS[0] * HS[1] * HS[2]) ? HD[at + 2] : NKN;
            for (uint32_t j = end; j-- > HD[at + 1];) {
                const knot *r = KN + j;
                const int64_t o = r->col - col;
                if (o < 64 && o > -64) continue;
                const float v[3] = {r->p[0] - p[0], r->p[1] - p[1], r->p[2] - p[2]}, s0 = (v[0] * z[0] + v[1] * z[1] + v[2] * z[2]) * sg, l2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2] - s0 * s0;
                if (s0 < 2 || s0 > 36 || l2 > 145) continue;
                const float m[3] = {(float)r->n[0] / 127, (float)r->n[1] / 127, (float)r->n[2] / 127}, c = m[0] * z[0] + m[1] * z[1] + m[2] * z[2];
                if (c < .7f && c > -.7f) continue;
                const float s = sg * (v[0] * m[0] + v[1] * m[1] + v[2] * m[2]) / c; /* (where the ray meets that node's plane) */
                if (s < 4 || s > 32) continue;
                if (s < best - 5 || (s < best + 5 && l2 < miss)) best = s, miss = l2;
            }
        }
    }
    return best;
}
static void evid(const float *v, float *ev, float *in)
{
    float cs[NT + 1];
    cs[0] = 0;
    for (int i = 0; i < NT; i++) { const float o = (v[i] - AIR + 30) / 50; cs[i + 1] = cs[i] + (o < 0 ? 0 : o > 1 ? 1 : o); }
    for (int i = 0; i < NT; i++) ev[i] = -1, in[i] = 0;
    for (int k = 8; k < NT - 10; k++) {
        const float e = (v[k + 1] + v[k + 2] + v[k + 3] + v[k + 4] - v[k - 1] - v[k - 2] - v[k - 3] - v[k - 4]) / 240;
        in[k] = (cs[k + 10] - cs[k + 1]) / 9, ev[k] = in[k] - (cs[k] - cs[k - 7]) / 7 + .4f * (e < -.5f ? -.5f : e > 1 ? 1 : e);
    }
}
static float ts(int l) { return .5f * (float)(l - MID); }
static float prior(float d) { return PRI * (d * d < 16 ? d * d : 16); }
static void path(const float *restrict p, const float *restrict c, float *restrict o, int j)   /* one step of the matching; j: this cell's level i is the last cell's i + j */
{
    const float m = p[NM], top = m + P2, *q = p + j;
    float least = 1e9f;
    for (int i = 0; i < NJ; i++) {
        float a = q[i] < top ? q[i] : top;
        const float b = (q[i - 1] < q[i + 1] ? q[i - 1] : q[i + 1]) + P1, d = (q[i - 2] < q[i + 2] ? q[i - 2] : q[i + 2]) + 2 * P1;
        a = a < b ? a : b, a = a < d ? a : d, a = c[i] + a - m, o[i] = a, least = a < least ? a : least;
    }
    o[NM] = least;
}
static void first1(const float *restrict c, float *restrict o)
{
    float least = 1e9f;
    for (int i = 0; i < NJ; i++) o[i] = c[i], least = c[i] < least ? c[i] : least;
    o[NM] = least;
}
/* P, N [h][w][3]: the cells' places and normals; on: there. D: costs, Q: their sums over the eight ways */
static void match(const float *D_, float *Q, const uint8_t *on, const float *P, const float *N, int64_t h, int64_t w)
{
    const size_t R = (size_t)w * NK;
    float *buf = xm(6 * R * 4), *row = xm(2 * NK * 4), *l = row + PADJ;
    memset(Q, 0, (size_t)(h * w) * NJ * 4);
    for (int back = 0; back < 2; back++) {
        for (size_t i = 0; i < 6 * R; i++) buf[i] = 1e9f;
        for (int i = 0; i < 2 * NK; i++) row[i] = 1e9f;
        float *a = buf + PADJ, *b = buf + PADJ + 3 * R;
        const int64_t q = back ? -1 : 1;
        for (int64_t i = 0; i < h; i++) {
            const int64_t y = back ? h - 1 - i : i;
            for (int64_t j = 0; j < w; j++) {
                const int64_t x = back ? w - 1 - j : j, at = y * w + x;
                if (!on[at]) continue;
                const float *c = D_ + at * NJ;
                float *s = Q + at * NJ, *o[4] = {l + (j & 1) * NK, b + x * NK, b + R + x * NK, b + 2 * R + x * NK};
                for (int d = 0; d < 4; d++) {
                    const int64_t px = d ? x - q * (int64_t[]){0, 1, -1}[d - 1] : x - q, py = d ? y - q : y, e = py * w + px;
                    if (px < 0 || px >= w || py < 0 || py >= h || !on[e]) { first1(c, o[d]); continue; }
                    float hop = 0;   /* how much farther out this cell lies than the last */
                    for (int k = 0; k < 3; k++) hop += (P[3 * at + k] - P[3 * e + k]) * (N[3 * at + k] + N[3 * e + k]) * .5f;
                    const int J = (int)rintf(2 * hop);
                    if (J > PADJ - 4 || J < 4 - PADJ) { first1(c, o[d]); continue; }
                    path(d ? a + (size_t)(d - 1) * R + px * NK : l + (~j & 1) * NK, c, o[d], J);
                }
                for (int d = 0; d < 4; d++) for (int k = 0; k < NJ; k++) s[k] += o[d][k];
            }
            float *t = a;
            a = b, b = t;
        }
    }
    free(buf), free(row);
}
static void face(scan *s, const float *p, const float *n, int64_t h, int64_t w, int64_t a, int64_t b, int64_t r0, int64_t r1, int64_t c0, int64_t c1)
{
    const int64_t h2 = 2 * h - 1, w2 = 2 * w - 1, m = h2 * w2, l = (w2 + 7) / 8 * 8, nv = NT / 2 + 1;
    float *P = xm((size_t)m * 24), *N = P + 3 * m, *V = xm((size_t)(h2 * l * nv) * 4), *D_ = xm((size_t)m * NJ * 4), *Q = xm((size_t)m * NJ * 4), *F = xm((size_t)m * 16), *E = F + m, *I = E + m, *I8 = I + m, *R = xm((size_t)l * 24);
    uint8_t *on = xm((size_t)m);
    float *near = xm((size_t)(h * w) * 8);
    int64_t t0 = ns(), t1, kn = 0, km = 0, kl = 0;
#define SPEND(i) (t1 = ns(), SPENT[i] += t1 - t0, t0 = t1)
    for (int64_t i = 0; i < h * w; i++) {
        near[2 * i] = near[2 * i + 1] = 99;
        const float *z = n + 3 * i;
        if (isnan(p[3 * i]) || (z[0] == 0 && z[1] == 0 && z[2] == 0)) continue;
        for (int e = 0; e < 2; e++) near[2 * i + e] = beside(p + 3 * i, z, b + i % w, e ? 1 : -1);
    }
    SPEND(0);
    for (int64_t y = 0; y < h2; y++) {
        if (!(y & 63) || s->used > 900) forget(s);   /* (so that a pool stays at 1,024 pieces, 270 MB a thread, where the strip is torn) */
        for (int64_t x = 0; x < w2; x++) {
            const int64_t i = y * w2 + x, u = (y / 2) * w + x / 2, dy = (y & 1) * w, dx = x & 1;
            const float *q[4] = {p + 3 * u, p + 3 * (u + dx), p + 3 * (u + dy), p + 3 * (u + dy + dx)}, *z[4] = {n + 3 * u, n + 3 * (u + dx), n + 3 * (u + dy), n + 3 * (u + dy + dx)};
            float v[3], e = 0;
            for (int d = 0; d < 3; d++) P[3 * i + d] = .25f * (q[0][d] + q[1][d] + q[2][d] + q[3][d]), v[d] = z[0][d] + z[1][d] + z[2][d] + z[3][d], e += v[d] * v[d];
            on[i] = !isnan(P[3 * i]) && e > .5f;
            if (CUTS) {   /* (a cell between two nodes of different sheets is none: nothing goes over it) */
                const int64_t g = (a + y / 2) * W + b + x / 2, gy = (y & 1) * W;
                const int k = CUTS[g] | CUTS[g + dx] | CUTS[g + gy] | CUTS[g + gy + dx], c1 = CUTS[g] | CUTS[g + gy], c2 = CUTS[g] | CUTS[g + dx];
                if ((k & 4) || (dx && (c1 & 1)) || ((y & 1) && (c2 & 2))) on[i] = 0;
            }
            e = on[i] ? 1 / sqrtf(e) : 0;
            for (int d = 0; d < 3; d++) N[3 * i + d] = v[d] * e;
        }
        for (int64_t x = 0; x < l; x++) for (int d = 0; d < 3; d++) { const bool k = x < w2 && on[y * w2 + x]; R[d * l + x] = k ? P[3 * (y * w2 + x) + d] : -1000.f, R[(3 + d) * l + x] = k ? N[3 * (y * w2 + x) + d] : 0; }
        for (int64_t k = 0; k < nv; k++) {
            const __m256 o = _mm256_set1_ps((float)(k - nv / 2));
            float *u = V + (y * nv + k) * l;
            for (int64_t x = 0; x < l; x += 8) { const float *r = R + x; _mm256_storeu_ps(u + x, eight(s, _mm256_fmadd_ps(o, _mm256_loadu_ps(r + 3 * l), _mm256_loadu_ps(r)), _mm256_fmadd_ps(o, _mm256_loadu_ps(r + 4 * l), _mm256_loadu_ps(r + l)), _mm256_fmadd_ps(o, _mm256_loadu_ps(r + 5 * l), _mm256_loadu_ps(r + 2 * l)))); }
        }
    }
    SPEND(1);
    for (int64_t y = 0; y < h2; y++) for (int64_t x = 0; x < w2; x++) {
        const int64_t i = y * w2 + x;
        if (!on[i]) continue;
        float v[NT], ev[NT], in[NT], *d = D_ + i * NJ, cr[NT] = {}, add[NJ] = {}, pa = 0;
        /* (the mean of the ray and half its four neighbours', so that single fibres weigh less) */
        float t[NT / 2 + 1], wt = 1;
        for (int64_t k = 0; k < nv; k++) t[k] = V[(y * nv + k) * l + x];
        for (int e = 0; e < 4; e++) {
            const int64_t yy = y + (e == 0) - (e == 1), xx = x + (e == 2) - (e == 3), j = yy * w2 + xx;
            if (yy < 0 || yy >= h2 || xx < 0 || xx >= w2 || !on[j]) continue;
            float hop = 0;
            for (int k = 0; k < 3; k++) hop += (P[3 * i + k] - P[3 * j + k]) * (N[3 * i + k] + N[3 * j + k]) * .5f;
            if (fabsf(hop) > .75f) continue;
            for (int64_t k = 0; k < nv; k++) t[k] += .5f * V[(yy * nv + k) * l + xx];
            wt += .5f;
        }
        for (int64_t k = 0; k < nv; k++) t[k] /= wt;
        for (int64_t k = 0; k < NT; k++) v[k] = k & 1 ? .5f * (t[k / 2] + t[k / 2 + 1]) : t[k / 2];
        evid(v, ev, in);
        for (int q = MID; q < NT; q++) { const int k = q - 7; if (k >= MID) { const float o = (v[k] - AIR + 30) / 50; pa += o < 0 ? 0 : o > 1 ? 1 : o; } cr[q] = pa < 4 ? pa / 4 : 1; }
        const float *nb = near + 2 * ((y / 2) * w + x / 2);
        for (int e = 0; e < 2; e++) {
            if (nb[e] > 32) continue;
            const float c = (e ? nb[e] : -nb[e]) - DEEP;
            float cb[NT], lo = 1.5f;
            for (int q = 0; q < NT; q++) { const float u = ts(q) - c; cb[q] = -ev[q] + prior(u) + (fabsf(u) > REACH ? 1.5f : 0), lo = cb[q] < lo ? cb[q] : lo; }
            if (!e) for (int q = 1; q < NT; q++) cb[q] = cb[q - 1] < cb[q] ? cb[q - 1] : cb[q];
            else for (int q = NT - 2; q >= 0; q--) cb[q] = cb[q + 1] < cb[q] ? cb[q + 1] : cb[q];
            for (int q = 0; q < NJ; q++) { const float u = cb[J0 + q + (e ? SP : -SP)]; add[q] += (u < 1.5f ? u : 1.5f) - lo; }
        }
        for (int q = 0; q < NJ; q++) { const float u = ts(J0 + q) + DEEP; d[q] = (fabsf(u) > REACH ? 1.5f : -ev[J0 + q] + prior(u) + cr[J0 + q]) + add[q]; }
    }
    SPEND(2);
    match(D_, Q, on, P, N, h2, w2);
    SPEND(3);
    for (int64_t y = 0; y < h2; y++) for (int64_t x = 0; x < w2; x++) {
        const int64_t i = y * w2 + x;
        if (!on[i]) { F[i] = E[i] = I[i] = I8[i] = 0; continue; }
        const float *q = Q + i * NJ;
        int c = 0;
        for (int k = 1; k < NJ; k++) if (q[k] < q[c]) c = k;
        c = c < 1 ? 1 : c > NJ - 2 ? NJ - 2 : c;
        const float u = q[c - 1] + q[c + 1] - 2 * q[c], g = .5f * (q[c - 1] - q[c + 1]) / (u > 1e-3f ? u : 1e-3f);
        F[i] = ts(J0 + c) + .5f * (g < -.5f ? -.5f : g > .5f ? .5f : g);
        float v[NT], ev[NT], in[NT];
        for (int64_t k = 0; k < NT; k++) { const float *o = V + (y * nv + k / 2) * l + x; v[k] = k & 1 ? .5f * (o[0] + o[l]) : o[0]; }
        evid(v, ev, in), E[i] = ev[J0 + c], I[i] = in[J0 + c], I8[i] = 0;
        for (int k = J0 + c - 16; k <= J0 + c + 16; k++) if (k >= 0 && k < NT && in[k] > I8[i]) I8[i] = in[k];
    }
    if (trying) {
        for (int64_t y = 2 * (r0 - a); y < 2 * (r1 - a) - 1; y += 2) for (int64_t x = 2 * (c0 - b); x < 2 * (c1 - b) - 1; x += 2) if (on[y * w2 + x] && E[y * w2 + x] > .4f) TRY[tried++] = F[y * w2 + x];
    } else for (int64_t r = r0; r < r1; r++) for (int64_t c = c0; c < c1; c++) {
        const int64_t y = 2 * (r - a), x = 2 * (c - b), i = y * w2 + x;
        if (!on[i]) continue;
        /* the place: the mean of the cells round it as they lie in space, those with an edge first */
        float g = 0, t = 0, ev = 0, in = 0, i8 = 0, k9 = 0;
        const int64_t wide = (int64_t)(2.2f * SOFT);
        for (int64_t e = -wide; e <= wide; e++) for (int64_t f = -wide; f <= wide; f++) {
            const int64_t yy = y + e, xx = x + f, j = yy * w2 + xx;
            if (yy < 0 || yy >= h2 || xx < 0 || xx >= w2 || !on[j] || !on[(y + e / 2) * w2 + x + f / 2]) continue;
            float u = 0;
            for (int d = 0; d < 3; d++) u += (P[3 * j + d] + F[j] * N[3 * j + d] - P[3 * i + d]) * N[3 * i + d];
            if (fabsf(u - F[i]) > 2.5f) continue;
            const float q = expf(-.5f * (float)(e * e + f * f) / (SOFT * SOFT)) * (E[j] > .3f ? 1 : E[j] < 0 ? .1f : .1f + 3 * E[j]);
            g += q * u, t += q;
            if (e * e < 2 && f * f < 2) ev += E[j], in += I[j], i8 += I8[j], k9++;
        }
        const float o = t > 0 ? g / t : F[i], *nb = near + 2 * ((r - a) * w + c - b);
        int16_t *u = FACE + 4 * (r * W + c);
        const float lim = 64 * (o + DEEP);
        u[0] = (int16_t)rintf(lim < -32000 ? -32000 : lim > 32000 ? 32000 : lim), u[1] = (int16_t)rintf(1000 * ev / (k9 > 0 ? k9 : 1)), u[2] = (int16_t)((int)rintf(1000 * in / (k9 > 0 ? k9 : 1)) | (int)rintf(31 * i8 / (k9 > 0 ? k9 : 1)) << 10);
        u[3] = (int16_t)((nb[1] > 32 ? 255 : (int)(4 * nb[1])) | (nb[0] > 32 ? 255 : (int)(4 * nb[0])) << 8);
        for (int d = 0; d < 3; d++) GONE[3 * (r * W + c) + d] = X[3 * (r * W + c) + d] + .5f * (o + DEEP) * N[3 * i + d];
        kn++, km += fabsf(o + DEEP) > 1, kl += u[1] < 100;
    }
    nodes += kn, moved += km, limit += kl;
    SPEND(4);
#undef SPEND
    free(P), free(V), free(D_), free(Q), free(F), free(R), free(on), free(near);
}
static void crew(int nt) { pthread_t t[256]; next = 0; nt = nt < 1 ? 1 : nt > 256 ? 256 : nt; for (int i = 0; i < nt; i++) pthread_create(t + i, nullptr, work, nullptr); for (int i = 0; i < nt; i++) pthread_join(t[i], nullptr); }
static int up(const void *a, const void *b) { const float x = *(const float *)a, y = *(const float *)b; return x < y ? -1 : x > y; }
static int first(const void *a, const void *b) { const blk *x = a, *y = b; return x->key != y->key ? x->key < y->key ? -1 : 1 : x->c != y->c ? x->c < y->c ? -1 : 1 : x->r < y->r ? -1 : x->r > y->r; }
int main(int c, char **v)
{
    if (c < 6 || (strcmp(v[1], "learn") && strcmp(v[1], "run") && strcmp(v[1], "draw") && strcmp(v[1], "tight") && strcmp(v[1], "flat") && strcmp(v[1], "face"))) die("flat O CT.zarr OUT THREADS | face O CT.zarr OUT THREADS [MID] | learn O CT.zarr GREYS THREADS [BLOCKS] | run O CT.zarr GREYS THREADS | draw O CT.zarr PIC THREADS [A B] | tight O CT.zarr OUT THREADS [STEP SEED]", nullptr);
    rays = v[1][0] == 't', flat = !strcmp(v[1], "flat"), facing = !strcmp(v[1], "face");
    learning = v[1][0] == 'l', drawing = v[1][0] == 'd', DA = c > 7 && drawing ? atoi(v[6]) : -2, DB = c > 7 && drawing ? atoi(v[7]) : 2;
    if (rays) ROOM = 18, STEP = c > 6 ? atoll(v[6]) : STEP, SEED = c > 7 ? atoll(v[7]) : SEED;
    if (flat) ROOM = 10;
    if (facing) ROOM = 34, AIR = getenv("MEND_AIR") ? (float)atof(getenv("MEND_AIR")) : AIR, P1 = getenv("MEND_P1") ? (float)atof(getenv("MEND_P1")) : P1, P2 = getenv("MEND_P2") ? (float)atof(getenv("MEND_P2")) : P2, PRI = getenv("MEND_PRI") ? (float)atof(getenv("MEND_PRI")) : PRI, REACH = getenv("MEND_REACH") ? (float)atof(getenv("MEND_REACH")) : REACH, SOFT = getenv("MEND_SOFT") ? (float)atof(getenv("MEND_SOFT")) : SOFT;
    if (DA < -4 || DB > 4 || DA > DB) die("draw: depths from -4 to 4", nullptr);
    char b[1200];
    long long h, w;
    snprintf(b, sizeof b, "%s.txt", v[2]);
    FILE *f = fopen(b, "r");
    if (!f || fscanf(f, "%lld %lld", &h, &w) != 2) die("cannot read", b);
    fclose(f), H = h, W = w, X = lay(v[2], ".xyz.f4", (size_t)(H * W) * 12, false);
    if (!getenv("NT_READ_THREADS")) putenv("NT_READ_THREADS=1");
    if (!(CT = nt_arr_open(v[3]))) die("the scan:", nt_data_error());
    nt_arr_shape(CT, S);
    const double room = atof(getenv("MEND_GB") ? getenv("MEND_GB") : "4") * 1e9;
    nt_arr_cache(CT, (int64_t)(room / 4)), shelves(room * 3 / 4);
    const int64_t t0 = ns();
    /* outwards from the strip's own middle: which way the normals of rows and columns point, by the most of a spread of nodes */
    double s[4] = {};
    for (int64_t i = 0; i < H * W; i += 97) if (!isnan(X[3 * i])) s[0] += X[3 * i], s[1] += X[3 * i + 1], s[2] += X[3 * i + 2], s[3]++;
    if (!(s[3] > 0)) die("an empty strip", nullptr);
    for (int i = 0; i < 3; i++) mid[i] = (float)(s[i] / s[3]);
    int64_t vote = 0;
    for (int64_t r = 2; r + 2 < H; r += 13) for (int64_t e = 2; e + 2 < W; e += 13) {
        const float *a = X + 3 * ((r + 2) * W + e), *d = X + 3 * ((r - 2) * W + e), *g = X + 3 * (r * W + e + 2), *k = X + 3 * (r * W + e - 2), *o = X + 3 * (r * W + e);
        const float x[3] = {a[0] - d[0], a[1] - d[1], a[2] - d[2]}, y[3] = {g[0] - k[0], g[1] - k[1], g[2] - k[2]}, q = (x[2] * y[0] - x[0] * y[2]) * (o[1] - mid[1]) + (x[0] * y[1] - x[1] * y[0]) * (o[2] - mid[2]);
        if (q > 0) vote++; else if (q < 0) vote--;
    }
    sense = getenv("MEND_SENSE") ? (float)atof(getenv("MEND_SENSE")) : vote < 0 ? -1 : 1;
    /* the blocks, those that lie in one part of the scan one after another: a piece is then unpacked once for all the turns through it */
    TODO = xm(sizeof *TODO * (size_t)((H / BR + 1) * (W / BC + 1)));
    for (int64_t e = 0; e < W; e += BC) for (int64_t r = 0; r < H; r += BR) {
        double q[4] = {};
        for (int64_t y = r; y < r + BR && y < H; y += 7) for (int64_t x = e; x < e + BC && x < W; x += 7) { const float *o = X + 3 * (y * W + x); if (!isnan(o[0])) q[0] += o[0], q[1] += o[1], q[2] += o[2], q[3]++; }
        if (!(q[3] > 0)) continue;
        const double an = atan2(q[1] / q[3] - mid[1], q[2] / q[3] - mid[2]) / 6.2831853 + .5;
        TODO[ntodo++] = (blk){r, e, (int64_t)(q[0] / q[3] / BR) * 1000 + (int64_t)(an * 24)};
    }
    if (learning) {
        G = slurp(v[2], ".g.u8", (size_t)(H * W));
        int64_t k = c > 6 ? atoll(v[6]) : 48;
        k = k > 4096 ? 4096 : k > ntodo ? ntodo : k;
        for (int64_t i = 0; i < k; i++) TODO[i] = TODO[(i * 2 + 1) * ntodo / (2 * k)];
        ntodo = k, crew(atoi(v[5]));
        int64_t (*hist)[4096] = xm(sizeof *hist * K);
        float T[NS][K];
        for (int round = 0; round < 4; round++) {   /* first as it lies, then laid against itself three times */
            memset(hist, 0, sizeof *hist * K);
            if (round) shifts(GREY, T);
            for (int64_t j = 0; j < ntodo; j++) {
                const int64_t m = LM[j];
                uint8_t *best = xm((size_t)m);
                if (round) fit(LU[j], m, T, nullptr, best); else memset(best, 8, (size_t)m);
                for (int64_t i = 0; i < m; i++) if (LO[j][i]) for (int q = 0; q < K; q++) { const int z = (int)rintf((float)q + .5f * (float)(best[i] - 8)); if (z >= 0 && z < K) hist[q][(int)(LU[j][z * m + i] * 16) & 4095]++; }
                free(best);
            }
            for (int q = 0; q < K; q++) {
                int64_t n = 0, e = 0;
                int i = 0;
                for (int z = 0; z < 4096; z++) n += hist[q][z];
                if (n < 1000) { if (round) continue; die("too little trusted ground", nullptr); }
                while ((e += hist[q][i]) * 2 < n) i++;
                GREY[q] = ((float)i + .5f) / 16;
            }
        }
        if (!(f = fopen(v[4], "w"))) die("cannot write", v[4]);
        for (int q = 0; q < K; q++) fprintf(f, "%.2f%c", GREY[q], q < K - 1 ? ' ' : '\n'), printf("%.0f ", GREY[q]);
        fclose(f), printf("\n");
        return 0;
    }
    qsort(TODO, (size_t)ntodo, sizeof *TODO, first);
    if (facing) {
        const int nt = atoi(v[5]);
        snprintf(b, sizeof b, "%s.cut.u8", v[2]);
        if ((f = fopen(b, "r"))) fclose(f), CUTS = slurp(v[2], ".cut.u8", (size_t)(H * W));
        nets();
        const double tn = 1e-9 * (double)(ns() - t0);
        if (c > 6) DEEP = (float)atof(v[6]); else {   /* two looks at blocks spread over the strip: how deep its middle lies */
            blk *all = TODO;
            const int64_t n = ntodo, k = n < 96 ? n : 96;
            TODO = xm(sizeof *TODO * (size_t)k), TRY = xm((size_t)(k * BR * BC) * 4), trying = true;
            for (int64_t i = 0; i < k; i++) TODO[i] = all[(i * 2 + 1) * n / (2 * k)];
            for (int q = 0; q < 2; q++) {
                ntodo = k, tried = 0, crew(nt);
                if (tried < 100) die("no face in sight", nullptr);
                qsort(TRY, (size_t)tried, 4, up), DEEP = -TRY[tried / 2];
            }
            free(TODO), free(TRY), TODO = all, ntodo = n, trying = false;
        }
        FACE = lay(v[4], ".face.i2", (size_t)(8 * H * W), true), GONE = lay(v[4], ".xyz.f4", (size_t)(12 * H * W), true);
        for (int64_t i = 0; i < 3 * H * W; i++) GONE[i] = X[i];
        pieces = 0, tread = tall = 0;
        crew(nt);
#ifdef _WIN32
        spill(v[4], ".face.i2", FACE, (size_t)(8 * H * W)), spill(v[4], ".xyz.f4", GONE, (size_t)(12 * H * W));
#endif
        printf("%.2f voxels deep; %lld nodes, %.3f of them go more than a voxel, %.3f without an edge of their own; %lld pieces of the scan; %.1f s, %.1f of them for the net, %.1f of all threads, %.1f of them for the scan\n", DEEP, (long long)nodes, nodes ? (double)moved / (double)nodes : 0, nodes ? (double)limit / (double)nodes : 0, (long long)pieces, 1e-9 * (double)(ns() - t0), tn, 1e-9 * (double)tall, 1e-9 * (double)tread);
        if (getenv("MEND_TIME")) printf("%lld of the pieces off the shelf\n", (long long)found), printf("spent, s: turns beside %.0f, rays %.0f, costs %.0f, matching %.0f, places %.0f\n", 1e-9 * (double)SPENT[0], 1e-9 * (double)SPENT[1], 1e-9 * (double)SPENT[2], 1e-9 * (double)SPENT[3], 1e-9 * (double)SPENT[4]);
        return 0;
    }
    if (flat) {
        for (int i = 0; i < 5; i++) snprintf(b, sizeof b, ".%d", i), FLAT[i] = lay(v[4], b, (size_t)((i ? 16 : 64) * H * W), true);
        crew(atoi(v[5]));
#ifdef _WIN32
        for (int i = 0; i < 5; i++) snprintf(b, sizeof b, ".%d", i), spill(v[4], b, FLAT[i], (size_t)((i ? 16 : 64) * H * W));
#endif
        printf("%lld x %lld pixels, %lld pieces of the scan, %.1f s, %.1f of all threads, %.1f of them for the scan\n", (long long)(8 * H), (long long)(8 * W), (long long)pieces, 1e-9 * (double)(ns() - t0), 1e-9 * (double)tall, 1e-9 * (double)tread);
        return 0;
    }
    if (drawing) {
        PIC = lay(v[4], "", (size_t)(4 * H * W), true);
        crew(atoi(v[5]));
#ifdef _WIN32
        spill(v[4], "", PIC, (size_t)(4 * H * W));
#endif
        printf("%lld x %lld pixels, %lld pieces of the scan, %.1f s, %.1f of all threads, %.1f of them for the scan\n", (long long)(2 * H), (long long)(2 * W), (long long)pieces, 1e-9 * (double)(ns() - t0), 1e-9 * (double)tall, 1e-9 * (double)tread);
        return 0;
    }
    if (rays) {
        if (STEP < 1 || !(RAYS = fopen(v[4], "wb"))) die("cannot write", v[4]);
        crew(atoi(v[5]));
        if (fclose(RAYS)) die("cannot write", v[4]);
        printf("%lld rays, %lld pieces of the scan, %.1f s\n", (long long)nodes, (long long)pieces, 1e-9 * (double)(ns() - t0));
        return 0;
    }
    if (!(f = fopen(v[4], "r"))) die("cannot read", v[4]);
    for (int q = 0; q < K; q++) if (fscanf(f, "%f", GREY + q) != 1) die("nine greys are wanted in", v[4]);
    fclose(f);
    D = xm((size_t)(H * W)), memset(D, 0, (size_t)(H * W));
    crew(atoi(v[5]));
    spill(v[2], ".mend.i1", D, (size_t)(H * W));
    printf("%lld nodes, %.3f of them moved by more than a voxel, %.4f at the limit; %lld pieces of the scan; %.1f s, %.1f of all threads, %.1f of them for the scan\n", (long long)nodes, nodes ? (double)moved / (double)nodes : 0, nodes ? (double)limit / (double)nodes : 0, (long long)pieces, 1e-9 * (double)(ns() - t0), 1e-9 * (double)tall, 1e-9 * (double)tread);
    return 0;
}
