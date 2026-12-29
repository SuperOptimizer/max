/* dense: a scroll's ink wound back into its volume (docs/labels.md): the unrolled strip's readings laid on the sheets they were read from, solid, some 40 um deep, for training on whole cubes.
     dense run DIR CT.zarr OUT THREADS < TILES       tiles "z y x" in chunks of 128: cubes of CORE (2) chunks a side; OUT/z.y.x: a chunk of the codes, volcomp q 0, and behind it in 3,072 bytes its counts (u16 [3][8][8][8]: papyrus with a word, ink over half, air); a line of counts a tile
     dense box DIR CT.zarr Z Y X N OUT.u8            one cube of N voxels, raw; FACES=FILE: also the faces found, f4 [][8] for every quarter of a node in the cube: row and column in nodes, the shift from the strip along its normal in voxels (plus: into the sheet, away from the written side),
                                                     the evidence of an edge there (papyrus within less papyrus without, -1 to 1, and up to .4 for the rise; about 0 and less: placed by the neighbours alone), the node's bits, the normal z y x
     dense faces DIR CT.zarr OUT THREADS < TILES     only where the written face and the back of every sheet lie: OUT, i16 [H][W][4], sums over the quarters of a node: the shift from the strip to the face in 1/32 voxel, the evidence there in hundredths, the way from the face to the first air behind it in eighths of a voxel; and how many
                                                     quarters (low byte), for how many of them such air was seen (high byte). No ink.u8 is asked for
   DIR (tools/dense.py prep): head.txt "H W air T"; nodes.f4 [H][W][3] z y x in the scan's voxels, nan: none; grade.u8 [H][W]: 1 there, 2 answers count, 4 trusted, 8 held out; wind.f4 [W]: how many times round; ink.u8 [4 H][4 W]: the readings' mean at every quarter of a node, 1 + 254 p, 0 not read;
   hold.txt: boxes z0 y0 x0 z1 y1 x1 that stay without a word.
   Codes: 0 nothing is known (papyrus not read, or of no sheet that was found; held-out ground); 1 blank (the sheet's body and back, behind ground that was read); 2 air (the scan under AIR, unless over AIR - 20 and smoothed by .7 voxels over AIR); 3..255 ink, (v - 1) / 254; (v - 3) & 3 says how deep the voxel lies under the face (0: up to 1 voxel, 1: up to 2, 2: up to 3, 3: to T, or nobody can tell: no edge shows at the face), so that who trains may take the ink thinner.
   How: on a grid of 2 voxels along the strip the scan is sampled along the normal, 32 voxels each way. A turn's written face is where papyrus begins behind air; the turn, the one before and the one after it are placed together on each ray, in their order, 5 voxels apart at the least, and all smooth along the sheet (semi-global
   matching over eight directions), twice: from the strip's own surfaces, then from the faces found. Each voxel then belongs to the last face passed on the way out from the core: ink from 1.5 voxels before it to T behind it, blank from there to the sheet's back, or on to the next turn's face where the two follow each other. */
#include <math.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#ifndef _WIN32
#include <fcntl.h>
#include <malloc.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>
#endif
#include "nt_data.h"
#include "../third_party/volcomp/volcomp.h"
enum { C = 128, PAD = 48, NT = 129, MID = 64, NJ = 45, J0 = MID - 22, ST = 4, SP = 10, BK = 16, SUB = 3 };
static const float PRI = .025f, REACH = 8, P1 = .06f, P2 = .5f;
static float CROSS = 1;
static float EDGE = .1f;   /* a face with evidence up to this counts as one without an edge of its own (PHerc1667, 24 cubes: 10 % of the read points; four in ten of those lie a voxel or more from half the fall, of the others one in twenty) */
static int ODD = 2;
enum { NOEDGE = 3 };
static inline uint8_t reading(uint8_t v, bool edge)   /* the reading in 63 steps (off by .008 at the most; over .98: .98); its last two bits: 3 where nobody can tell the depth */
{
    if (v < 3) return v;
    const int q = (v - 3) >> 2;
    return (uint8_t)(3 + 4 * (q > 62 ? 62 : q) + (edge ? 0 : NOEDGE));
}
static inline uint8_t deep(uint8_t v, float d)   /* .. or how deep the voxel lies: (v - 3) & 3 = 0 up to 1 voxel under the face (and before it), 1 up to 2, 2 up to 3, 3 deeper */
{
    return v < 3 || ((v - 3) & 3) == NOEDGE ? v : (uint8_t)(v + (d <= 1 ? 0 : d <= 2 ? 1 : d <= 3 ? 2 : 3));
}
static int64_t H, W;
static float AIR, T, *X, *WD;
static uint8_t *G, *INK;
static nt_arr *CT;
static float (*bb)[6];   /* the nodes' blocks: least and most */
static int64_t BH, BW, (*hold)[6];
static int nhold, CORE = 2;
static const char *OUT;
static FILE *FACES;
static _Atomic int16_t *FA;   /* faces: the sums, a file that all processes write to */
static int64_t (*TL)[3], ntl;
static _Atomic int64_t *NX, *BYTES, *CHUNKS, one[3];
static _Noreturn void die(const char *a, const char *b) { fprintf(stderr, "dense: %s %s\n", a, b ? b : ""); exit(1); }
/* A process's working memory is one stretch, a stack: what is asked for lies on top, what is given back goes as soon as nothing lies over it. From malloc's heap the blocks of a tile (a gigabyte in thirty pieces) came back full of holes, the processes grew to twice what they needed,
   and with the memory full every step took three to eight times as long (28 December 2026) */
typedef struct { size_t before; int64_t gone; char pad[48]; } blk;
static uint8_t *AR;
static size_t ATOP, ALAST, AMAX;
enum { AHUGE = 2 << 20 };
static const size_t ASIZE = (size_t)16 << 30;
static void arena(void)
{
#ifndef _WIN32
    void *p = mmap(nullptr, ASIZE + AHUGE, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (p == MAP_FAILED) die("no memory", nullptr);
    AR = (uint8_t *)(((uintptr_t)p + AHUGE - 1) / AHUGE * AHUGE), madvise(AR, ASIZE, MADV_HUGEPAGE), ATOP = 0, ALAST = SIZE_MAX;
#endif
}
static void *xm(size_t n)
{
    if (AR) {
        blk *b = (blk *)(AR + ATOP);
        if (ATOP + sizeof *b + n + 128 > ASIZE) die("a cube needs more memory than there is", nullptr);
        *b = (blk){.before = ALAST}, ALAST = ATOP, ATOP += sizeof *b + (n + 63) / 64 * 64, AMAX = ATOP > AMAX ? ATOP : AMAX;
        return b + 1;
    }
    void *p = malloc(n ? n : 1);
    if (!p) die("no memory", nullptr);
    return p;
}
static void fr(void *p)
{
    if (!AR || (uint8_t *)p < AR || (uint8_t *)p >= AR + ASIZE) { free(p); return; }
    ((blk *)p - 1)->gone = 1;
    while (ALAST != SIZE_MAX && ((blk *)(AR + ALAST))->gone) ATOP = ALAST, ALAST = ((blk *)(AR + ALAST))->before;
}
static void *xc(size_t n) { return memset(xm(n), 0, n); }
static void *slurp(const char *d, const char *f, size_t n)
{
    char p[1200];
    snprintf(p, sizeof p, "%s/%s", d, f);
    FILE *h = fopen(p, "rb");
    if (!h) die("cannot open", p);
#ifndef _WIN32
    void *b = mmap(nullptr, n, PROT_READ, MAP_SHARED | MAP_POPULATE, fileno(h), 0);   /* (shared, so that a fork has no page tables to copy) */
    struct stat st;
    if (b == MAP_FAILED || fstat(fileno(h), &st) || (size_t)st.st_size < n) die("too short:", p);
#else
    void *b = xm(n);
    if (fread(b, 1, n, h) != n) die("too short:", p);
#endif
    fclose(h);
    return b;
}
/* a gaussian over a grid along both axes, edges mirrored as scipy's (d c b a | a b c d | d c b a) */
static int gauss(float s, float *k)
{
    const int r = (int)(4 * s + .5f);
    float t = 0;
    for (int i = -r; i <= r; i++) t += k[i + r] = expf(-.5f * (float)(i * i) / (s * s));
    for (int i = 0; i <= 2 * r; i++) k[i] /= t;
    return r;
}
static int64_t mir(int64_t i, int64_t n) { while (i < 0 || i >= n) i = i < 0 ? -1 - i : 2 * n - 1 - i; return i; }
static void blur(float *a, float *t, int64_t h, int64_t w, const float *k, int r)
{
    memset(t, 0, (size_t)(h * w) * 4);
    for (int64_t y = 0; y < h; y++) for (int d = -r; d <= r; d++) {
        const float *s = a + mir(y + d, h) * w, g = k[d + r];
        float *o = t + y * w;
        for (int64_t x = 0; x < w; x++) o[x] += g * s[x];
    }
    for (int64_t y = 0; y < h; y++) {
        const float *s = t + y * w;
        float *o = a + y * w;
        memset(o, 0, (size_t)w * 4);
        for (int d = -r; d <= r; d++) {
            const float g = k[d + r];
            const int64_t x0 = d < 0 ? -d : 0, x1 = d > 0 ? w - d : w;
            for (int64_t x = 0; x < x0 && x < w; x++) o[x] += g * s[mir(x + d, w)];
            for (int64_t x = x0; x < x1; x++) o[x] += g * s[x + d];
            for (int64_t x = x1 > x0 ? x1 : x0; x < w; x++) o[x] += g * s[mir(x + d, w)];
        }
    }
}
static double sec(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec; }
#define TOOK(k) (st[k] += (int64_t)(1000 * (sec() - t0)), t0 = sec())
typedef struct { int64_t h, w, r0, c0, at; float mu, thick; } win;   /* a stretch of the strip in the cube, a cell every 2 voxels */
typedef struct { uint8_t a, b, ink, lim; uint16_t wa, wb; } vox;     /* the last face passed: depth + 1.5 in quarters, its ink's code, how deep its body goes (and 128: doubt); the next face: how far; both turns' numbers in 64ths */
static float med(float *v, int64_t n, float none)
{
    if (n < 1) return none;
    int64_t lo = 0, hi = n - 1;
    const int64_t k = n / 2;
    while (lo < hi) {
        const float p = v[(lo + hi) / 2];
        int64_t i = lo, j = hi;
        while (i <= j) {
            while (v[i] < p) i++;
            while (v[j] > p) j--;
            if (i <= j) { const float t = v[i]; v[i++] = v[j], v[j--] = t; }
        }
        if (k <= j) hi = j; else if (k >= i) lo = i; else break;
    }
    return v[k];
}
static void evid(const uint8_t *v, float *ev)   /* papyrus over the 4.5 voxels within, none over the 3.5 without, and a steep rise between */
{
    float cs[NT + 1];
    cs[0] = 0;
    for (int i = 0; i < NT; i++) { const float o = ((float)v[i] - AIR + 30) / 50; cs[i + 1] = cs[i] + (o < 0 ? 0 : o > 1 ? 1 : o); }
    for (int i = 0; i < NT; i++) ev[i] = -1;
    for (int k = 8; k < NT - 10; k++) {
        const float e = (float)(v[k + 1] + v[k + 2] + v[k + 3] + v[k + 4] - v[k - 1] - v[k - 2] - v[k - 3] - v[k - 4]) / 240;
        ev[k] = (cs[k + 10] - cs[k + 1]) / 9 - (cs[k] - cs[k - 7]) / 7 + .4f * (e < -.5f ? -.5f : e > 1 ? 1 : e);
    }
}
/* the strip lies in its own sheet, some 2 voxels behind the face; where that sheet is pressed on the one before there is no edge between them, and the next edge that shows is the next sheet's, beyond a gap. A face over there costs what papyrus the way to it leaves behind (28 December 2026: such strokes lay on the next sheet, .8 % of them, and their own sheet was taught blank) */
static void cross(const uint8_t *v, float *cr)
{
    float pa = 0;
    for (int i = 0; i < NT; i++) cr[i] = 0;
    for (int l = MID; l < NT; l++) {   /* papyrus from the strip on up to 3.5 voxels before the face (there the face itself asks for none) */
        const int k = l - 7;
        if (k >= MID) { const float o = ((float)v[k] - AIR + 30) / 50; pa += o < 0 ? 0 : o > 1 ? 1 : o; }
        cr[l] = CROSS * (pa < 4 ? pa / 4 : 1);
    }
}
static float ts(int l) { return .5f * (float)(l - MID); }
static float prior(float d) { return PRI * (d * d < 16 ? d * d : 16); }
/* a step of the matching: the levels of the cell before, this one's cost. Rows of levels lie NK floats apart, two high ones on either side of the NJ and the least of them behind (copied aside, every step read what it had just written across the seams of its stores, and waited) */
enum { NK = 56, NM = NJ + 2 };
static inline void path(const float *restrict p, const float *restrict c, float *restrict o)
{
    const float m = p[NM], top = m + P2;
    float least = 1e9f;
    for (int i = 0; i < NJ; i++) {
        float a = p[i] < top ? p[i] : top;
        const float b = (p[i - 1] < p[i + 1] ? p[i - 1] : p[i + 1]) + P1, d = (p[i - 2] < p[i + 2] ? p[i - 2] : p[i + 2]) + 2 * P1;
        a = a < b ? a : b, a = a < d ? a : d, a = c[i] + a - m, o[i] = a, least = a < least ? a : least;
    }
    o[NM] = least;
}
static inline void first(const float *restrict c, float *restrict o)
{
    float least = 1e9f;
    for (int i = 0; i < NJ; i++) o[i] = c[i], least = c[i] < least ? c[i] : least;
    o[NM] = least;
}
static void match(const float *D, float *S, const uint8_t *on, int64_t h, int64_t w)   /* the eight ways in two sweeps, four at a time: the costs cross the memory bus twice, not eight times; a cell that bears no strip (more than half of a window) costs nothing at any level, and neither its costs nor its sums are touched */
{
    const size_t R = (size_t)w * NK;
    static const float none[NJ];
    float *buf = xm(6 * R * 4 + 64), row[2 * NK], *l = row + 2;
    for (size_t i = 0; i < 6 * R; i++) buf[i] = 1e9f;
    for (int i = 0; i < 2 * NK; i++) row[i] = 1e9f;
    for (int back = 0; back < 2; back++) {
        float *a = buf + 2, *b = buf + 2 + 3 * R;
        const int64_t q = back ? -1 : 1;
        for (int64_t i = 0; i < h; i++) {
            const int64_t y = back ? h - 1 - i : i;
            for (int64_t j = 0; j < w; j++) {
                const int64_t x = back ? w - 1 - j : j;
                const bool is = on[y * w + x] & 1;
                const float *c = is ? D + (y * w + x) * NJ : none;
                float *restrict s = S + (y * w + x) * NJ, *o[4] = {l + (j & 1) * NK, b + x * NK, b + R + x * NK, b + 2 * R + x * NK};
                if (j) path(l + (~j & 1) * NK, c, o[0]); else first(c, o[0]);
                for (int d = 0; d < 3; d++) {
                    const int64_t px = x - q * (int64_t[]){0, 1, -1}[d];
                    if (i && px >= 0 && px < w) path(a + (size_t)d * R + px * NK, c, o[d + 1]); else first(c, o[d + 1]);
                }
                const float *restrict u0 = o[0], *restrict u1 = o[1], *restrict u2 = o[2], *restrict u3 = o[3];
                if (!is) continue;
                if (back) for (int k = 0; k < NJ; k++) s[k] = s[k] + u0[k] + u1[k] + u2[k] + u3[k]; else for (int k = 0; k < NJ; k++) s[k] = u0[k] + u1[k] + u2[k] + u3[k];
            }
            float *t = a;
            a = b, b = t;
        }
    }
    fr(buf);
}
static uint8_t *paper(const uint8_t *u, int64_t S)   /* the air rule */
{
    float k[16];
    const int r = gauss(.7f, k), nr = 2 * r + 1;
    const int64_t A = S * S;
    uint8_t *o = xm((size_t)(A * S));
    float *q = xm((size_t)(A * nr) * 4), *t = xm((size_t)A * 4), *p[16];
    for (int i = 0; i < nr; i++) p[i] = q + i * A;
    for (int64_t z = -r; z < S + r; z++) {
        const uint8_t *s = u + mir(z, S) * A;
        float *n = p[0];
        for (int i = 0; i < nr - 1; i++) p[i] = p[i + 1];
        p[nr - 1] = n;
        for (int64_t i = 0; i < A; i++) n[i] = s[i];
        blur(n, t, S, S, k, r);
        const int64_t c = z - r;
        if (c < 0) continue;
        memset(t, 0, (size_t)A * 4);
        for (int i = 0; i < nr; i++) for (int64_t j = 0; j < A; j++) t[j] += k[i] * p[i][j];
        const uint8_t *g = u + c * A;
        for (int64_t j = 0; j < A; j++) o[c * A + j] = (float)g[j] >= AIR || ((float)g[j] >= AIR - 20 && t[j] >= AIR);
    }
    fr(q), fr(t);
    return o;
}
static bool okq(const uint8_t *g, uint8_t bit, int64_t wn, int64_t y, int64_t x)   /* do all nodes that a cell is mixed from bear the bit? */
{
    const int64_t i = y / ST * wn + x / ST;
    const bool a = y % ST, b = x % ST;
    return g[i] & bit && (!a || g[i + wn] & bit) && (!b || g[i + 1] & bit) && (!a || !b || g[i + wn + 1] & bit);
}
/* the cube of n voxels at o into V; the counts: rays of sure ink on trusted ground (word, hole, not read, papyrus of another turn, nobody's), on likely ground at 8; 16: papyrus, with a word, with ink's, over .56, blank, air told; all rays at 24; milliseconds at 5, 6, 7, 13, 14, 15: the scan's profiles, neighbours, faces, rays, codes, reading; 22 all of these, 23 packing */
static int64_t cube(const int64_t o[3], int64_t n, uint8_t *V, int64_t st[32])
{
    double t0 = sec();
    const int64_t S = n + 2 * PAD, c0[3] = {o[0] - PAD, o[1] - PAD, o[2] - PAD};
    /* the stretches: blocks of nodes that touch the cube, joined where they touch each other */
    int64_t nb = 0, nw = 0, tot = 0, *L = xm((size_t)(BH * BW) * 8);
    for (int64_t i = 0; i < BH * BW; i++) {
        bool in = bb[i][0] <= bb[i][3];
        for (int k = 0; in && k < 3; k++) in = bb[i][k] < (float)(c0[k] + S - 8) && bb[i][k + 3] > (float)(c0[k] + 8);
        L[i] = in ? -1 : 0, nb += in;
    }
    if (!nb) { fr(L); return 0; }
    uint8_t *U = xm((size_t)(S * S * S));
    if (nt_arr_read(CT, (int64_t[]){c0[0], c0[1], c0[2], S, S, S}, NT_D_U8, U)) die("the scan:", nt_data_error());
    /* outside the scan's mask all is 0 (and a grey or two of the codec's): strip that runs there is no sheet, and there may be a dozen turns of it in one cube (PHerc1447: 428,000 nodes in a cube, 11,000 of them read) */
    const int64_t mz = S / 8;
    uint8_t *M = xc((size_t)(mz * mz * mz));
    for (int64_t z = 0; z < mz * 8; z++) for (int64_t y = 0; y < mz * 8; y++) for (int64_t x = 0; x < mz; x++) {
        const uint8_t *u = U + (z * S + y) * S + 8 * x;
        uint8_t v = 0;
        for (int e = 0; e < 8; e++) v |= u[e] > 20;
        M[(z / 8 * mz + y / 8) * mz + x] |= v;
    }
    win *wi = nullptr;
    int64_t *q = xm((size_t)nb * 8);
#define INSIDE(x) (!isnan((x)[0]) && (x)[0] > (float)(c0[0] + 8) && (x)[0] < (float)(c0[0] + S - 8) && (x)[1] > (float)(c0[1] + 8) && (x)[1] < (float)(c0[1] + S - 8) && (x)[2] > (float)(c0[2] + 8) && (x)[2] < (float)(c0[2] + S - 8))
    for (int64_t i = 0; i < BH * BW; i++) if (L[i] < 0) {
        bool any = false;
        for (int64_t r = i / BW * BK; !any && r < (i / BW + 1) * BK && r < H; r++) for (int64_t c = i % BW * BK; !any && c < (i % BW + 1) * BK && c < W; c++) {
            const float *x = X + 3 * (r * W + c);
            if (!INSIDE(x)) continue;
            const int64_t k[3] = {((int64_t)x[0] - c0[0]) / 8, ((int64_t)x[1] - c0[1]) / 8, ((int64_t)x[2] - c0[2]) / 8};
            for (int64_t e = 0; !any && e < 27; e++) { const int64_t z = k[0] + e / 9 - 1, y = k[1] + e / 3 % 3 - 1, u = k[2] + e % 3 - 1; any = z >= 0 && y >= 0 && u >= 0 && z < mz && y < mz && u < mz && M[(z * mz + y) * mz + u]; }
        }
        if (!any) L[i] = 0;
    }
    fr(M);
    for (int64_t i = 0; i < BH * BW; i++) if (L[i] < 0) {
        int64_t a = 0, b = 0, r0 = BH, r1 = 0, k0 = BW, k1 = 0;
        q[b++] = i, L[i] = 1;
        while (a < b) {
            const int64_t y = q[a] / BW, x = q[a++] % BW;
            r0 = y < r0 ? y : r0, r1 = y > r1 ? y : r1, k0 = x < k0 ? x : k0, k1 = x > k1 ? x : k1;
            for (int64_t dy = -1; dy < 2; dy++) for (int64_t dx = -1; dx < 2; dx++) {
                const int64_t e = (y + dy) * BW + x + dx;
                if (y + dy >= 0 && y + dy < BH && x + dx >= 0 && x + dx < BW && L[e] < 0) L[e] = 1, q[b++] = e;
            }
        }
        int64_t R0 = H, R1 = -1, K0 = W, K1 = -1;   /* the nodes in the cube bound it closer */
        for (int64_t r = r0 * BK; r < (r1 + 1) * BK && r < H; r++) for (int64_t c = k0 * BK; c < (k1 + 1) * BK && c < W; c++) {
            const float *x = X + 3 * (r * W + c);
            if (INSIDE(x)) R0 = r < R0 ? r : R0, R1 = r > R1 ? r : R1, K0 = c < K0 ? c : K0, K1 = c > K1 ? c : K1;
        }
        if (R1 - R0 < 2 || K1 - K0 < 2) continue;
        wi = realloc(wi, sizeof *wi * (size_t)(nw + 1));
        wi[nw] = (win){.h = (R1 - R0) * ST + 1, .w = (K1 - K0) * ST + 1, .r0 = R0, .c0 = K0, .at = tot, .mu = -2.3f}, tot += wi[nw].h * wi[nw].w, nw++;
    }
    fr(L), fr(q);
    if (!nw) { fr(wi), fr(U); return 0; }
    TOOK(15);
    float *P = xm((size_t)tot * 12), *N = xm((size_t)tot * 12), *F = xm((size_t)tot * 4), *I = xm((size_t)tot * 4), *WN = xm((size_t)tot * 4);
    uint8_t *f = xc((size_t)tot), *V1 = xm((size_t)tot * NT);   /* f: 1 sampled, 2 read, 4 trusted, 8 held; V1: the scan along the normal */
    for (int64_t t = 0; t < nw; t++) {
        const win *w = wi + t;
        const int64_t h = w->h, l = w->w, hn = (h - 1) / ST + 1, ln = (l - 1) / ST + 1, m = h * l;
        uint8_t *g = xc((size_t)(hn * ln)), *bad = xc((size_t)(hn * ln)), *qs = f + w->at;
        float *p = P + 3 * w->at, *nn = N + 3 * w->at, *a = xm((size_t)m * 4), *b = xm((size_t)m * 4), *k1 = xm((size_t)m * 4), *ps = xm((size_t)m * 12), *tp = xm((size_t)m * 4), k[64];
#define NODE(r, c) (X + 3 * ((w->r0 + (r)) * W + w->c0 + (c)))
        for (int64_t r = 0; r < hn; r++) for (int64_t c = 0; c < ln; c++) { const uint8_t e = G[(w->r0 + r) * W + w->c0 + c]; g[r * ln + c] = INSIDE(NODE(r, c)) && e & 1 ? e : 0; }
        for (int64_t r = 0; r < hn; r++) for (int64_t c = 0; c < ln; c++) for (int e = 0; e < 2; e++) {   /* a jump to another turn: both its ends go */
            const int64_t r2 = r + !e, c2 = c + e;
            if (r2 >= hn || c2 >= ln || !g[r * ln + c] || !g[r2 * ln + c2]) continue;
            const float *x = NODE(r, c), *y = NODE(r2, c2);
            if ((x[0] - y[0]) * (x[0] - y[0]) + (x[1] - y[1]) * (x[1] - y[1]) + (x[2] - y[2]) * (x[2] - y[2]) > 24 * 24) bad[r * ln + c] = bad[r2 * ln + c2] = 1;
        }
        for (int64_t i = 0; i < hn * ln; i++) if (bad[i]) g[i] = 0;
        for (int64_t y = 0; y < h; y++) for (int64_t x = 0; x < l; x++) {
            const int64_t i = y * l + x, r = y / ST, c = x / ST;
            const float fy = (float)(y % ST) / ST, fx = (float)(x % ST) / ST;
            qs[i] = okq(g, 1, ln, y, x), WN[w->at + i] = WD[w->c0 + c] * (1 - fx) + (fx > 0 ? WD[w->c0 + c + 1] * fx : 0);
            for (int d = 0; d < 3; d++) p[3 * i + d] = 0;
            if (qs[i]) for (int e = 0; e < 4; e++) {
                const float v = (e & 2 ? fy : 1 - fy) * (e & 1 ? fx : 1 - fx);
                if (v > 0) for (int d = 0; d < 3; d++) p[3 * i + d] += v * NODE(r + (e >> 1), c + (e & 1))[d];
            }
        }
        const int r3 = gauss(3, k);   /* the normals from a surface smoothed by 6 voxels; into the sheet: the written side is -n */
        for (int64_t i = 0; i < m; i++) k1[i] = qs[i];
        blur(k1, tp, h, l, k, r3);
        for (int d = 0; d < 3; d++) {
            for (int64_t i = 0; i < m; i++) a[i] = qs[i] ? p[3 * i + d] - (float)c0[d] : 0;
            blur(a, tp, h, l, k, r3);
            for (int64_t i = 0; i < m; i++) ps[3 * i + d] = a[i] / (k1[i] > 1e-3f ? k1[i] : 1e-3f);
        }
        for (int64_t y = 0; y < h; y++) for (int64_t x = 0; x < l; x++) {
            const int64_t i = y * l + x;
            float u[3], v[3], *z = nn + 3 * i;
            z[0] = z[1] = z[2] = 0;
            if (!qs[i]) continue;
            const int64_t y0 = y && qs[i - l] ? i - l : i, y1 = y + 1 < h && qs[i + l] ? i + l : i, x0 = x && qs[i - 1] ? i - 1 : i, x1 = x + 1 < l && qs[i + 1] ? i + 1 : i;
            for (int d = 0; d < 3; d++) u[d] = ps[3 * x1 + d] - ps[3 * x0 + d], v[d] = ps[3 * y1 + d] - ps[3 * y0 + d];
            z[0] = u[1] * v[2] - u[2] * v[1], z[1] = u[2] * v[0] - u[0] * v[2], z[2] = u[0] * v[1] - u[1] * v[0];
            const float s = sqrtf(z[0] * z[0] + z[1] * z[1] + z[2] * z[2]);
            bool in = s > 1e-9f;
            for (int d = 0; d < 3; d++) z[d] /= s > 1e-9f ? s : 1, in &= p[3 * i + d] - (float)c0[d] > 20 && p[3 * i + d] - (float)c0[d] < (float)(S - 20);
            if (!in) qs[i] |= 128;   /* (not sampled: marked, so that its neighbours still see it) */
        }
        for (int64_t i = 0; i < m; i++) if (qs[i] & 128) qs[i] = 0;
        for (int64_t i = 0; i < m; i++) b[i] = qs[i];
        const int r1 = gauss(1, k);
        enum { BAND = 32, COLS = 96 };   /* (a patch of the strip at a time, with the rim its smoothing needs: its slab of the scan, a megabyte, stays in the cache for all 129 depths; whole rows at a time, the slab came from the memory 129 times) */
        uint8_t *pl = xm(BAND * COLS * NT);
        blur(b, tp, h, l, k, r1);
        for (int64_t y0 = 0; y0 < h; y0 += BAND) for (int64_t x0 = 0; x0 < l; x0 += COLS) {
            const int64_t y1 = y0 + BAND < h ? y0 + BAND : h, x1 = x0 + COLS < l ? x0 + COLS : l, ya = y0 > r1 ? y0 - r1 : 0, yb = y1 + r1 < h ? y1 + r1 : h, xa = x0 > r1 ? x0 - r1 : 0, xb = x1 + r1 < l ? x1 + r1 : l, pw = xb - xa, cw = x1 - x0;
            bool any = false;
            for (int64_t y = y0; !any && y < y1; y++) any = memchr(qs + y * l + x0, 1, (size_t)cw);
            if (!any) continue;   /* (nobody asks what stands in V1 where no strip is) */
            for (int e = 0; e < NT; e++) {
                const float d = ts(e);
                for (int64_t v = ya; v < yb; v++) for (int64_t c = xa; c < xb; c++) {
                    const int64_t i = v * l + c, j = (v - ya) * pw + c - xa;
                    a[j] = 0;
                    if (!qs[i]) continue;
                    const float z = p[3 * i] - (float)c0[0] + d * nn[3 * i], y = p[3 * i + 1] - (float)c0[1] + d * nn[3 * i + 1], x = p[3 * i + 2] - (float)c0[2] + d * nn[3 * i + 2];
                    if (z < 0 || y < 0 || x < 0 || z >= (float)(S - 1) || y >= (float)(S - 1) || x >= (float)(S - 1)) continue;
                    const int64_t zi = (int64_t)z, yi = (int64_t)y, xi = (int64_t)x;
                    const float fz = z - (float)zi, fy = y - (float)yi, fx = x - (float)xi;
                    const uint8_t *u = U + (zi * S + yi) * S + xi;
#define LX(q) ((float)(u + (q))[0] * (1 - fx) + (float)(u + (q))[1] * fx)
                    a[j] = (LX(0) * (1 - fy) + LX(S) * fy) * (1 - fz) + (LX(S * S) * (1 - fy) + LX(S * S + S) * fy) * fz;
                }
                blur(a, tp, yb - ya, pw, k, r1);
                for (int64_t y = y0; y < y1; y++) for (int64_t x = x0; x < x1; x++) {
                    const int64_t i = y * l + x;
                    const float v = qs[i] ? a[(y - ya) * pw + x - xa] / (b[i] > 1e-3f ? b[i] : 1e-3f) : 0;
                    pl[e * cw * BAND + (y - y0) * cw + x - x0] = (uint8_t)(v > 254 ? 255 : v + .5f);
                }
            }
            for (int64_t y = y0; y < y1; y++) for (int64_t x = x0; x < x1; x += 32) if (memchr(qs + y * l + x, 1, (size_t)(x1 - x < 32 ? x1 - x : 32)))
                for (int e = 0; e < NT; e++) for (int64_t c = x; c < x + 32 && c < x1; c++) V1[(w->at + y * l + c) * NT + e] = pl[e * cw * BAND + (y - y0) * cw + c - x0];
        }
        fr(pl);
        for (int64_t y = 0; y < h; y++) for (int64_t x = 0; x < l; x++) {   /* the readers' mean */
            const int64_t i = y * l + x;
            I[w->at + i] = 0;
            if (!qs[i]) continue;
            const uint8_t v = !INK ? 0 : INK[(w->r0 * ST + y) * W * ST + w->c0 * ST + x];
            if (g[y / ST * ln + x / ST] & 8) qs[i] |= 8;
            if (v) { I[w->at + i] = ((float)v - 1) / 254; if (okq(g, 2, ln, y, x)) qs[i] |= 2; }
            if (okq(g, 4, ln, y, x)) qs[i] |= 4;
        }
        fr(g), fr(bad), fr(a), fr(b), fr(k1), fr(ps), fr(tp);
    }
    TOOK(5);
    st[30] += tot;
    for (int64_t i = 0; i < tot; i++) st[31] += f[i] & 1;
    /* the turns before and after on every ray: the nearest cell of that turn, no more than 4 voxels to the side */
    enum { GR = 4 };
    const int64_t gs = S / GR + 1;
    int32_t *hd = xm((size_t)(gs * gs * gs) * 4), *nxt = xm((size_t)tot * 4), *nbr[2] = {xm((size_t)tot * 4), xm((size_t)tot * 4)};
    memset(hd, -1, (size_t)(gs * gs * gs) * 4);
#define CELL(a, d) ((int64_t)((a) - (float)c0[d]) / GR)
    for (int64_t i = 0; i < tot; i++) {
        nbr[0][i] = nbr[1][i] = -1;
        if (f[i] & 1) { const int64_t k = (CELL(P[3 * i], 0) * gs + CELL(P[3 * i + 1], 1)) * gs + CELL(P[3 * i + 2], 2); nxt[i] = hd[k], hd[k] = (int32_t)i; }
    }
    for (int64_t t = 0; t < nw; t++) for (int64_t y = 0; y < wi[t].h; y += 2) for (int64_t x = 0; x < wi[t].w; x += 2) {
        const int64_t i = wi[t].at + y * wi[t].w + x;
        if (!(f[i] & 1)) continue;
        for (int e = 0; e < 2; e++) {
            const float sg = e ? 1 : -1, *p = P + 3 * i, *z = N + 3 * i;
            float best = 1600;
            for (float d = -8; d < 41 && (d < 0 || d * d < best + 40); d += 3) {
                int64_t k[3];
                bool in = true;
                for (int a = 0; a < 3; a++) { const float v = p[a] + sg * d * z[a] - (float)c0[a]; in &= v >= 0 && v < (float)S, k[a] = (int64_t)v / GR; }
                if (!in) continue;
                for (int64_t a = k[0] ? k[0] - 1 : 0; a < gs && a < k[0] + 2; a++) for (int64_t b = k[1] ? k[1] - 1 : 0; b < gs && b < k[1] + 2; b++) for (int64_t c = k[2] ? k[2] - 1 : 0; c < gs && c < k[2] + 2; c++)
                    for (int32_t j = hd[(a * gs + b) * gs + c]; j >= 0; j = nxt[j]) {
                        const float dw = (WN[j] - WN[i]) * sg;
                        if (dw < .5f || dw > 1.5f) continue;
                        const float *r = P + 3 * j, u[3] = {r[0] - p[0], r[1] - p[1], r[2] - p[2]}, d2 = u[0] * u[0] + u[1] * u[1] + u[2] * u[2], s = u[0] * z[0] + u[1] * z[1] + u[2] * z[2];
                        if (d2 < best && d2 - s * s < 16) best = d2, nbr[e][i] = j;
                    }
            }
        }
    }
    for (int64_t t = 0; t < nw; t++) for (int64_t y = 0; y < wi[t].h; y++) for (int64_t x = 0; x < wi[t].w; x++) if (y & 1 || x & 1) {   /* (sought at every other cell) */
        const int64_t i = wi[t].at + y * wi[t].w + x, j = wi[t].at + (y & ~1ll) * wi[t].w + (x & ~1ll);
        if (f[i] & 1) for (int e = 0; e < 2; e++) nbr[e][i] = f[j] & 1 ? nbr[e][j] : -1;
    }
    fr(hd), fr(nxt);
    TOOK(6);
    /* the faces */
    float *Fn = xm((size_t)tot * 4), *md = xm((size_t)tot * 4), *gp = xm((size_t)nw * 4);
    for (int pass = 0; pass < 2; pass++) {
        for (int64_t t = 0; t < nw; t++) {
            const win *w = wi + t;
            const int64_t m = w->h * w->w;
            float *D = xm((size_t)m * NJ * 4), *Q = xm((size_t)m * NJ * 4), *a = xm((size_t)m * 4), *b = xm((size_t)m * 4), *tp = xm((size_t)m * 4), k[16];
            for (int64_t i = 0; i < m; i++) {
                const int64_t ii = w->at + i;
                float *d = D + i * NJ, ev[NT], cr[NT], add[NJ] = {};
                if (!(f[ii] & 1)) continue;
                evid(V1 + ii * NT, ev), cross(V1 + ii * NT, cr);
                for (int e = 0; e < 2; e++) {
                    const int32_t j = nbr[e][ii];
                    if (j < 0) continue;
                    const float *z = N + 3 * ii;
                    float s = pass ? 0 : -2.3f, cb[NT], lo = 1.5f;
                    for (int c = 0; c < 3; c++) s += z[c] * (P[3 * j + c] + (pass ? F[j] * N[3 * j + c] : 0) - P[3 * ii + c]);
                    for (int l = 0; l < NT; l++) { const float u = ts(l) - s; cb[l] = -ev[l] + prior(u) + (fabsf(u) > REACH ? 1.5f : 0), lo = cb[l] < lo ? cb[l] : lo; }
                    if (!e) for (int l = 1; l < NT; l++) cb[l] = cb[l - 1] < cb[l] ? cb[l - 1] : cb[l];
                    else for (int l = NT - 2; l >= 0; l--) cb[l] = cb[l + 1] < cb[l] ? cb[l + 1] : cb[l];
                    for (int l = 0; l < NJ; l++) { const float v = cb[J0 + l + (e ? SP : -SP)]; add[l] += (v < 1.5f ? v : 1.5f) - lo; }
                }
                for (int l = 0; l < NJ; l++) { const float u = ts(J0 + l) - w->mu; d[l] = (fabsf(u) > REACH ? 1.5f : -ev[J0 + l] + prior(u) + cr[J0 + l]) + add[l]; }
            }
            match(D, Q, f + w->at, w->h, w->w);
            for (int64_t i = 0; i < m; i++) {
                if (!(f[w->at + i] & 1)) { a[i] = b[i] = 0; continue; }
                const float *s = Q + i * NJ;
                int c = 0;
                for (int l = 1; l < NJ; l++) if (s[l] < s[c]) c = l;
                c = c < 1 ? 1 : c > NJ - 2 ? NJ - 2 : c;
                const float u = s[c - 1] + s[c + 1] - 2 * s[c], v = .5f * (s[c - 1] - s[c + 1]) / (u > 1e-3f ? u : 1e-3f);
                b[i] = 1, a[i] = (ts(J0 + c) + .5f * (v < -.5f ? -.5f : v > .5f ? .5f : v));
            }
            const int r = gauss(.8f, k);
            blur(a, tp, w->h, w->w, k, r), blur(b, tp, w->h, w->w, k, r);
            for (int64_t i = 0; i < m; i++) Fn[w->at + i] = a[i] / (b[i] > 1e-3f ? b[i] : 1e-3f);
            fr(D), fr(Q), fr(a), fr(b), fr(tp);
        }
        memcpy(F, Fn, (size_t)tot * 4);
        for (int64_t t = 0; t < nw; t++) {
            int64_t c = 0;
            for (int64_t i = wi[t].at; i < wi[t].at + wi[t].h * wi[t].w; i++) if (f[i] & 1) md[c++] = F[i];
            wi[t].mu = med(md, c, -2.3f);
        }
    }
    if (FACES) for (int64_t t = 0; t < nw; t++) for (int64_t i = 0; i < wi[t].h * wi[t].w; i++) {   /* the faces themselves, for those that lie in the cube */
        const int64_t ii = wi[t].at + i;
        float q[8] = {(float)wi[t].r0 + (float)(i / wi[t].w) / ST, (float)wi[t].c0 + (float)(i % wi[t].w) / ST, F[ii], 0, 0, N[3 * ii], N[3 * ii + 1], N[3 * ii + 2]}, ev[NT];
        bool in = f[ii] & 1;
        for (int d = 0; in && d < 3; d++) { const float v = P[3 * ii + d] - (float)o[d]; in = v >= 0 && v < (float)n; }
        if (!in) continue;
        evid(V1 + ii * NT, ev);
        const int l = MID + (int)lrintf(2 * F[ii]);
        q[3] = ev[l > 0 && l < NT ? l : MID], q[4] = (float)(f[ii] & 15);
        if (fwrite(q, 4, 8, FACES) != 8) die("cannot write the faces", nullptr);
    }
    /* where the scan shows no edge at the face (sheets pressed together; only the neighbours place it), the depth is nobody's */
    float *ED = xm((size_t)tot * 4);
    for (int64_t t = 0; t < nw; t++) for (int64_t i = wi[t].at; i < wi[t].at + wi[t].h * wi[t].w; i++) {
        float ev[NT];
        ED[i] = 0;
        if (!(f[i] & 1)) continue;
        evid(V1 + i * NT, ev);
        const int l = MID + (int)lrintf(2 * F[i]);
        ED[i] = ev[l > 0 && l < NT ? l : MID];
    }
    /* each sheet's back, and how far its turn lies from the next */
    float *B = Fn;
    int64_t ngp = 0;
    for (int64_t t = 0; t < nw; t++) {
        const int64_t a = wi[t].at, z = a + wi[t].h * wi[t].w;
        int64_t c = 0;
        for (int64_t i = a; i < z; i++) {
            B[i] = 30;
            if (f[i] & 1) for (int l = 0; l < NT; l++) if ((float)V1[i * NT + l] < AIR && ts(l) - F[i] > 3) { B[i] = ts(l) - F[i]; break; }
            if (B[i] < 30) md[c++] = B[i];
        }
        wi[t].thick = med(md, c, 8), c = 0;
        for (int64_t i = a; i < z; i++) if (f[i] & 1 && nbr[1][i] >= 0) {
            const int32_t j = nbr[1][i];
            float s = -F[i];
            for (int d = 0; d < 3; d++) s += N[3 * i + d] * (P[3 * j + d] + F[j] * N[3 * j + d] - P[3 * i + d]);
            md[c++] = s;
        }
        if (c > 99) gp[ngp++] = med(md, c, 14);
    }
    const float far = 1.6f * med(gp, ngp, 14);
    fr(V1);
    if (FA) {
        for (int64_t t = 0; t < nw; t++) for (int64_t i = 0; i < wi[t].h * wi[t].w; i++) {
            const int64_t ii = wi[t].at + i, r = wi[t].r0 + i / wi[t].w / ST, e = wi[t].c0 + i % wi[t].w / ST;
            bool in = f[ii] & 1;
            for (int d = 0; in && d < 3; d++) { const float v = P[3 * ii + d] - (float)o[d]; in = v >= 0 && v < (float)n; }
            if (!in) continue;
            _Atomic int16_t *a = FA + 4 * (r * W + e);
            const bool sh = B[ii] < 30;
            a[0] += (int16_t)lrintf(32 * F[ii]), a[1] += (int16_t)lrintf(100 * ED[ii]), a[2] += sh ? (int16_t)lrintf(8 * B[ii]) : 0, a[3] += sh ? 257 : 1;
        }
        fr(ED), fr(wi), fr(U), fr(P), fr(N), fr(F), fr(I), fr(WN), fr(f), fr(nbr[0]), fr(nbr[1]), fr(Fn), fr(md), fr(gp);
        return tot;
    }
    TOOK(7);
    /* every point of the surfaces, two thirds of a voxel apart, sends its ray through the cube */
    enum { MG = 17 };   /* (only voxels that can still speak for the cube are kept: a ray asks 8 voxels to either side of its face, and marks as far) */
    const int64_t R = n + 2 * MG, sh = PAD - MG;
    const float lo = (float)sh, hi = (float)(sh + R);
    vox *O = xm((size_t)(R * R * R) * sizeof *O);
    for (int64_t i = 0; i < R * R * R; i++) O[i] = (vox){.a = 255, .b = 255};
    uint8_t *ps = paper(U, S), *pp = xm((size_t)(R * R * R));
    for (int64_t z = 0; z < R; z++) for (int64_t y = 0; y < R; y++) memcpy(pp + (z * R + y) * R, ps + ((z + sh) * S + y + sh) * S + sh, (size_t)R);
    fr(ps);
    for (int pass = 0; pass < 2; pass++) for (int64_t t = 0; t < nw; t++) {
        const win *w = wi + t;
        const float cap = 1.3f * w->thick < 24 ? 1.3f * w->thick : 24, top = far > cap + 1 ? far : cap + 1;
        const int ea = top < 27.5f ? (int)(2 * (top + 1.25f)) + 1 : 59, eb = far < 24 ? (int)(2 * (far - 4.5f)) : 41;   /* (no farther than a word reaches: to the sheet's back, or where depth and way to the next face stay under FAR) */
        for (int64_t by = 0; by + 1 < w->h; by += 16) for (int64_t bx = 0; bx + 1 < w->w; bx += 16) for (int64_t y = by; y < by + 16 && y + 1 < w->h; y++) for (int64_t x = bx; x < bx + 16 && x + 1 < w->w; x++) {   /* (patches of 32 voxels: the voxels round one stay in the cache) */
            const int64_t i0 = w->at + y * w->w + x, i[4] = {i0, i0 + 1, i0 + w->w, i0 + w->w + 1};
            const uint8_t al = f[i[0]] & f[i[1]] & f[i[2]] & f[i[3]], an = f[i[0]] | f[i[1]] | f[i[2]] | f[i[3]];
            if (!(al & 1)) continue;
            const uint16_t wn = (uint16_t)(WN[i0] * 64 + .5f);
            const int sub = pass ? 2 : SUB;
            for (int a = 0; a < sub; a++) for (int b = 0; b < sub; b++) {
                const float fy = ((float)a + .5f) / (float)sub, fx = ((float)b + .5f) / (float)sub, z[4] = {(1 - fy) * (1 - fx), (1 - fy) * fx, fy * (1 - fx), fy * fx};
                float p[3] = {}, v[3] = {}, ink = 0, bk = 0, fa = 0, ed = 0;
                for (int k = 0; k < 4; k++) {
                    const float *q1 = P + 3 * i[k], *n1 = N + 3 * i[k];
                    for (int d = 0; d < 3; d++) p[d] += z[k] * (q1[d] + F[i[k]] * n1[d]), v[d] += z[k] * n1[d];
                    ink += z[k] * I[i[k]], bk += z[k] * B[i[k]], fa += z[k] * F[i[k]], ed += z[k] * ED[i[k]];
                }
                float off = 0;   /* how far it lies outside the cube */
                for (int d = 0; d < 3; d++) { p[d] = p[d] - (float)c0[d] + .5f; const float u = p[d] < PAD ? PAD - p[d] : p[d] - (float)(PAD + n); off = u > off ? u : off; }
                if (off > (pass ? 15 : 48)) continue;
                /* a face found far ahead of where this stretch's faces lie, and ink read there: whether it is this sheet's or the next one's nobody can say */
                const bool lost = fa > w->mu + 5 && ink >= .3f;
                const uint8_t ic = (uint8_t)(1 + 254 * ink + .5f), code = an & 8 ? 0 : !(al & 2) || lost ? 2 : ic < 3 ? 1 : reading(ic, ed > EDGE);
#define AT(d, k) const float k##z = p[0] + (d) * v[0], k##y = p[1] + (d) * v[1], k##x = p[2] + (d) * v[2]; const bool k##in = k##z >= lo && k##y >= lo && k##x >= lo && k##z < hi && k##y < hi && k##x < hi; const int64_t k = k##in ? (((int64_t)k##z - sh) * R + (int64_t)k##y - sh) * R + (int64_t)k##x - sh : 0;
                if (!pass) {
                    const uint8_t lim = (uint8_t)(4 * ((bk < cap ? bk : cap) + 1));
                    for (int e = 0; e < ea; e++) {   /* from 1.25 before the face on: the last face passed wins */
                        const float d = -1.25f + .5f * (float)e;
                        const uint8_t q1 = (uint8_t)(1 + 2 * e);
                        AT(d, k)
                        if (kin && O[k].a > q1) O[k].a = q1, O[k].ink = code, O[k].lim = lim, O[k].wa = wn;
                    }
                    for (int e = 0; e < eb; e++) { const uint8_t q1 = (uint8_t)(7 + 2 * e); AT(-.25f * (float)q1, k) if (kin && O[k].b > q1) O[k].b = q1, O[k].wb = wn; }
                    continue;
                }
                /* the second time every ray is asked what its slab holds; where the readers saw ink but no sheet was found, the papyrus near it is no blank */
                const bool mine = off <= 0 && p[0] < (float)(PAD + n) && p[1] < (float)(PAD + n) && p[2] < (float)(PAD + n), rd = al & 2 && !(an & 8);
                int got = 0, own = 0, pa = 0, ot = 0, fr = 0;
                for (int e = -8; e < 9; e++) {
                    AT((float)e, k)
                    if (!kin || !pp[k]) continue;
                    pa++;
                    const int dw = (int)O[k].wa - (int)wn;
                    if (O[k].a == 255 || (float)O[k].a * .25f - 1.5f > T) fr++; else if (dw < 26 && dw > -26) got += e >= -2 && e <= 5, own += e >= -2 && e <= 5 && O[k].ink > 2; else ot++;
                }
                const int why = !rd ? 2 : got ? 0 : pa < 3 ? 1 : ot >= fr ? 3 : 4;
                if (mine) { st[24 + why]++; if (ink >= .56f && !(an & 8)) st[(al & 4 ? 0 : 8) + why]++; }
                if (lost) for (int e = -8; e < 4; e++) { AT((float)e - fa, k) if (kin && O[k].a != 255 && (float)O[k].a * .25f - 1.5f > T) O[k].ink = 2; }
                if (rd && own < ODD && ink >= .3f) for (int e = 0; e < 24; e++) {   /* ink that found no place of its own (a hole, another sheet's papyrus, a face too far): no papyrus from 8 before to 5 behind the strip, and from 4 before to 5 behind the face, is blank by anybody's word */
                    AT(e < 14 ? (float)(e - 8) - fa : (float)(e - 18), k)
                    if (kin && O[k].a != 255 && (O[k].ink == 1 || (float)O[k].a * .25f - 1.5f > T)) O[k].ink = 2;
                }
                if (why >= 3 && ink >= .3f) for (int e = -16; e < 17; e++) { AT(.5f * (float)e, k) if (kin) O[k].lim |= 128; }
            }
        }
    }
    TOOK(13);
    /* the codes */
    int64_t told = 0;
    for (int64_t z = 0; z < n; z++) for (int64_t y = 0; y < n; y++) for (int64_t x = 0; x < n; x++) {
        const int64_t k = ((z + MG) * R + y + MG) * R + x + MG;
        const vox v = O[k];
        uint8_t c = 2;
        if (v.a != 255) {
            const float d = (float)v.a * .25f - 1.5f;
            const int dw = (int)v.wb - (int)v.wa;
            if (d <= T || !v.ink) c = deep(v.ink, d);
            else if (v.ink != 2 && !(v.lim & 128)) c = 4 * d <= (float)v.lim || (v.b != 255 && dw > 32 && dw < 96 && d + (float)v.b * .25f < far) ? 1 : 2;
        }
        const bool pq = pp[k];
        c = !pq ? (c ? 2 : 0) : c == 2 ? 0 : c, V[(z * n + y) * n + x] = c, told += c == 1 || c > 2;
        st[16] += pq, st[17] += pq && c, st[18] += pq && c > 2, st[19] += pq && c >= 143, st[20] += pq && c == 1, st[21] += c == 2;
    }
    for (int i = 0; i < nhold; i++) {
        int64_t a[3], b[3];
        bool in = true;
        for (int d = 0; d < 3; d++) a[d] = hold[i][d] > o[d] ? hold[i][d] - o[d] : 0, b[d] = hold[i][d + 3] - o[d] < n ? hold[i][d + 3] - o[d] : n, in &= a[d] < b[d];
        if (in) for (int64_t z = a[0]; z < b[0]; z++) for (int64_t y = a[1]; y < b[1]; y++) memset(V + (z * n + y) * n + a[2], 0, (size_t)(b[2] - a[2]));
    }
    TOOK(14);
    fr(ED), fr(wi), fr(U), fr(P), fr(N), fr(F), fr(I), fr(WN), fr(f), fr(nbr[0]), fr(nbr[1]), fr(Fn), fr(md), fr(gp), fr(O), fr(pp);
    return told;
}
static void work(const char *ct)
{
    if (!(CT = nt_arr_open(ct))) die("the scan:", nt_data_error());
    nt_arr_cache(CT, 0);   /* (its store of decoded chunks grew to a gigabyte a process, and the next cube shares none of them) */
    const int64_t n = CORE * C;
    uint8_t *V = xm((size_t)(n * n * n)), *t = xm(C * C * C), *e = xm(VOLCOMP_ENCODE_BOUND);
    for (int64_t j; (j = (*NX)++) < ntl;) {
        int64_t st[32] = {}, nc = 0, by = 0;
        const double t1 = sec();
        const int64_t o[3] = {TL[j][0] * C, TL[j][1] * C, TL[j][2] * C}, told = cube(o, n, V, st);
        const double t2 = sec();
        if (told && !FA) for (int64_t i = 0; i < CORE * CORE * CORE; i++) {
            const int64_t a = i / CORE / CORE, b = i / CORE % CORE, c = i % CORE;
            bool any = false;
            uint16_t nn[3][8][8][8] = {};
            for (int64_t z = 0; z < C; z++) for (int64_t y = 0; y < C; y++) {
                uint8_t *d = t + (z * C + y) * C;
                memcpy(d, V + ((a * C + z) * n + b * C + y) * n + c * C, C);
                for (int x = 0; x < C; x++) { const uint8_t q = d[x]; uint16_t *w = &nn[0][z / 16][y / 16][x / 16]; const bool g = q == 1 || q > 2; any |= g, w[0] += g, w[512] += q > 127, w[1024] += q == 2; }
            }
            if (!any) continue;   /* nobody has a word in it: left out */
            size_t k;
            if (volcomp_encode(t, VOLCOMP_Q_LOSSLESS, e, VOLCOMP_ENCODE_BOUND, &k)) die("volcomp", nullptr);
            char p[1200], q[1220];
            snprintf(p, sizeof p, "%s/%lld.%lld.%lld", OUT, (long long)(TL[j][0] + a), (long long)(TL[j][1] + b), (long long)(TL[j][2] + c)), snprintf(q, sizeof q, "%s.part", p);
            FILE *h = fopen(q, "wb");
            if (!h || fwrite(e, 1, k, h) != k || fwrite(nn, 1, sizeof nn, h) != sizeof nn || fclose(h) || rename(q, p)) die("cannot write", p);
            nc++, by += (int64_t)k;
        }
        *CHUNKS += nc, *BYTES += by, st[22] = (int64_t)(1000 * (t2 - t1)), st[23] = (int64_t)(1000 * (sec() - t2)), st[29] = (int64_t)(AMAX >> 20);
#ifndef _WIN32
        if (AMAX > (size_t)1 << 30) madvise(AR + ((size_t)1 << 30), (AMAX - ((size_t)1 << 30) + AHUGE - 1) / AHUGE * AHUGE, MADV_DONTNEED);   /* (one great tile is not to keep its memory for good) */
#endif
        AMAX = ATOP;
        char l[1024];
        int m = snprintf(l, sizeof l, "%lld %lld %lld %lld %lld", (long long)TL[j][0], (long long)TL[j][1], (long long)TL[j][2], (long long)nc, (long long)by);
        for (int i = 0; i < 32; i++) m += snprintf(l + m, sizeof l - (size_t)m, " %lld", (long long)st[i]);
        l[m++] = '\n', fwrite(l, 1, (size_t)m, stdout), fflush(stdout);   /* (a line is one write) */
    }
    fr(V), fr(t), fr(e);
}
int main(int c, char **v)
{
    if (c < 6) die("usage: dense run DIR CT.zarr OUT THREADS < TILES, or dense box DIR CT.zarr Z Y X N OUT.u8", nullptr);
    if (getenv("ODD")) ODD = atoi(getenv("ODD"));
    if (getenv("CROSS")) CROSS = strtof(getenv("CROSS"), nullptr);
    if (getenv("CORE")) CORE = atoi(getenv("CORE"));
    char b[1200];
    long long q[6];
    snprintf(b, sizeof b, "%s/head.txt", v[2]);
    FILE *h = fopen(b, "r");
    float sc[2] = {1, 0};   /* (head.txt may go on "SCALE SHIFT": voxel = nodes.f4 x SCALE + SHIFT) */
    if (!h || fscanf(h, "%lld %lld %f %f %f %f", q, q + 1, &AIR, &T, sc, sc + 1) < 4) die("cannot read", b);
    fclose(h), H = q[0], W = q[1];
    X = slurp(v[2], "nodes.f4", (size_t)(H * W) * 12), G = slurp(v[2], "grade.u8", (size_t)(H * W)), WD = slurp(v[2], "wind.f4", (size_t)W * 4);
    if (sc[0] != 1 || sc[1] != 0) {
        float *x = malloc((size_t)(H * W) * 12);
        if (!x) die("no memory", nullptr);
        for (int64_t i = 0; i < 3 * H * W; i++) x[i] = X[i] * sc[0] + sc[1];
        X = x;
    }
    if (strcmp(v[1], "faces")) INK = slurp(v[2], "ink.u8", (size_t)(H * W) * ST * ST);
    snprintf(b, sizeof b, "%s/hold.txt", v[2]);
    if (!(h = fopen(b, "r"))) die("no list of held-out boxes (an empty one will do):", b);
    hold = xm(sizeof *hold * 100000);
    while (nhold < 100000 && fscanf(h, "%lld %lld %lld %lld %lld %lld", q, q + 1, q + 2, q + 3, q + 4, q + 5) == 6) { for (int i = 0; i < 6; i++) hold[nhold][i] = q[i]; nhold++; }
    fclose(h);
    BH = (H + BK - 1) / BK, BW = (W + BK - 1) / BK, bb = xm(sizeof *bb * (size_t)(BH * BW));
    for (int64_t i = 0; i < BH * BW; i++) {
        for (int k = 0; k < 3; k++) bb[i][k] = 1e9f, bb[i][k + 3] = -1e9f;
        for (int64_t r = i / BW * BK; r < (i / BW + 1) * BK && r < H; r++) for (int64_t e = i % BW * BK; e < (i % BW + 1) * BK && e < W; e++) {
            const float *x = X + 3 * (r * W + e);
            if (!isnan(x[0])) for (int k = 0; k < 3; k++) bb[i][k] = x[k] < bb[i][k] ? x[k] : bb[i][k], bb[i][k + 3] = x[k] > bb[i][k + 3] ? x[k] : bb[i][k + 3];
        }
    }
    setvbuf(stdout, nullptr, _IOFBF, 1 << 16);
    if (!strcmp(v[1], "box") && c > 8) {
        if (!(CT = nt_arr_open(v[3]))) die("the scan:", nt_data_error());
        const int64_t o[3] = {atoll(v[4]), atoll(v[5]), atoll(v[6])}, n = atoll(v[7]);
        int64_t st[32] = {};
        uint8_t *V = xc((size_t)(n * n * n));
        if (getenv("FACES") && !(FACES = fopen(getenv("FACES"), "wb"))) die("cannot write", getenv("FACES"));
        arena(), cube(o, n, V, st);
        if (FACES && fclose(FACES)) die("cannot write the faces", nullptr);
        if (!(h = fopen(v[8], "wb")) || fwrite(V, 1, (size_t)(n * n * n), h) != (size_t)(n * n * n) || fclose(h)) die("cannot write", v[8]);
        for (int i = 0; i < 32; i++) printf("%lld ", (long long)st[i]);
        printf("\n");
        return 0;
    }
    if (!strcmp(v[1], "faces")) {
#ifdef _WIN32
        die("faces: not on Windows", nullptr);
#else
        const size_t m = (size_t)(H * W) * 8;
        const int fd = open(v[4], O_RDWR | O_CREAT, 0644);   /* (a file that is there is added to: only tiles that are not in it yet) */
        if (fd < 0 || ftruncate(fd, (off_t)m) || (FA = mmap(nullptr, m, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0)) == MAP_FAILED) die("cannot write", v[4]);
        close(fd);
#endif
    } else OUT = v[4], mkdir(OUT, 0777);
    int nt = atoi(v[5]);
    nt = nt < 1 ? 1 : nt > 512 ? 512 : nt;
    TL = xm(sizeof *TL * (1 << 20));
    for (; ntl < 1 << 20 && scanf("%lld %lld %lld", q, q + 1, q + 2) == 3; ntl++) for (int i = 0; i < 3; i++) TL[ntl][i] = q[i];
    NX = one, BYTES = one + 1, CHUNKS = one + 2;
    int bad = 0;
#ifdef _WIN32
    (void)nt, work(v[3]);
#else   /* processes, not threads: a tile takes and gives back a gigabyte in some thirty pieces, and 200 threads on one address space do nothing but wait for each other there (28 December 2026: 106 s a tile for 20) */
    if ((NX = mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0)) == MAP_FAILED) die("no memory", nullptr);
    BYTES = NX + 1, CHUNKS = NX + 2;
    for (int i = 0; i < nt; i++) if (!fork()) {   /* each on a core of its own with its memory beside it, and the memory of a tile kept for the next (given back, 3 TB of pages were cleared anew for 3,000 tiles, and the kernel moved 225 GB from one processor to the other) */
        cpu_set_t c1;
        CPU_ZERO(&c1), CPU_SET((size_t)i % (size_t)sysconf(_SC_NPROCESSORS_ONLN), &c1), sched_setaffinity(0, sizeof c1, &c1), syscall(238, 4, nullptr, 0);   /* (set_mempolicy on x86-64, MPOL_LOCAL) */
        mallopt(M_MMAP_MAX, 0), mallopt(M_TRIM_THRESHOLD, 2000000000), mallopt(M_TOP_PAD, 64 << 20), arena(), work(v[3]);
        exit(0);
    }
    for (int w; wait(&w) > 0;) bad += w != 0;
#endif
    fprintf(stderr, "ALLDENSE %lld tiles, %lld chunks, %lld bytes\n", (long long)ntl, (long long)*CHUNKS, (long long)*BYTES);
    return bad != 0;
}
