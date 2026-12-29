/* geocheck.c: what in an unwrapped surface no papyrus could do. geocheck DIR THREADS: DIR/dim.txt "h w sign(recto along du x dv)", xyz.i4 (h w 3; z y x in 1/16 voxel, whole numbers; 0 0 0: nothing), g.u8 (3 trusted, 2 likely, 1 bridged, 0 nothing),
   core.f4 (y x in voxels for each voxel z), thick.f4 (tiles of 64 x 64 nodes: the bound under which two sheets cannot lie, then the middle thickness; voxels). Writes imp.u32 (a bit a kind, geocheck.py KINDS), turn.f4 (turns about the core, along the strip),
   cuts.u32 (pairs of squares that cut one another), left.f4 (turns left out: z, angle, r inside, r outside, how many, node inside, node outside as floats of their row and column), and prints the counts. The bounds stand below and were fixed on 29 December 2026 before a real strip was read. */
#define _GNU_SOURCE
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <time.h>
typedef int64_t i64;
typedef int32_t i32;
typedef uint32_t u32;
typedef float f32;
typedef double f64;
enum { U = 16 };                          /* units a voxel */
static const f64 NOM = 8;                 /* voxels from node to node on the flat side */
static const f64 LONGE = 16, SHORTE = 2;  /* an edge over twice, under a quarter of that */
static const f64 NEEDLE = .15;            /* a triangle's least height over its longest edge (8.5 degrees) */
static const f64 DOUBLED = -.866;         /* cosine: neighbours folded on each other, 150 degrees */
static const f64 ZIG = 6;                 /* second difference of a zigzag, voxels: each node 1.5 voxels to the other side */
enum { ZIGRUN = 4, FARN = 4, RAYS = 2048, ZSTEP = 16, BS = 256, CS = 16, NC = BS / CS };
enum { K_OUT = 1, K_LONG = 2, K_SHORT = 4, K_NEEDLE = 8, K_DOUBLE = 16, K_CREASE = 32, K_RADIUS = 64, K_ZIGZAG = 128, K_CUT = 256, K_CLOSE = 512, K_PRESSED = 1024, K_ORDER = 2048, K_SIDE = 4096, K_LEFT = 8192, K_CORE = 1 << 14 };
static i64 h, w;
static int recto, NT, out_;
static const i32 *P;
static const uint8_t *G;
static _Atomic u32 *F;
static f32 *T, *TH;
static int16_t *N;
static f32 *CORE;
static i64 ncore, tw, ns_;
static void die(const char *m) { fprintf(stderr, "geocheck: %s\n", m), exit(1); }
static f64 now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
static inline int kn(i64 i) { return G[i] && (P[3 * i] | P[3 * i + 1] | P[3 * i + 2]); }
static inline void mark(i64 i, u32 b) { if (!(atomic_load_explicit(&F[i], memory_order_relaxed) & b)) atomic_fetch_or_explicit(&F[i], b, memory_order_relaxed); }
typedef struct { f64 x, y, z; } v3;
static inline v3 at(i64 i) { return (v3){P[3 * i] / (f64)U, P[3 * i + 1] / (f64)U, P[3 * i + 2] / (f64)U}; }
static inline v3 sub(v3 a, v3 b) { return (v3){a.x - b.x, a.y - b.y, a.z - b.z}; }
static inline v3 add(v3 a, v3 b) { return (v3){a.x + b.x, a.y + b.y, a.z + b.z}; }
static inline f64 dot(v3 a, v3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static inline v3 crs(v3 a, v3 b) { return (v3){a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
static inline f64 len(v3 a) { return sqrt(dot(a, a)); }
typedef struct { void (*fn)(i64, int); i64 n; _Atomic i64 next; _Atomic int id; } job;
static void *go(void *p) { job *j = p; const int t = atomic_fetch_add(&j->id, 1); for (i64 i; (i = atomic_fetch_add(&j->next, 1)) < j->n;) j->fn(i, t); return nullptr; }
static void par(i64 n, void (*fn)(i64, int)) { job j = {fn, n, 0, 0}; pthread_t th[64]; for (int t = 0; t < NT; t++) pthread_create(&th[t], nullptr, go, &j); for (int t = 0; t < NT; t++) pthread_join(th[t], nullptr); }
static void *mapf(const char *d, const char *f, i64 n, int wr)
{
    char p[1200]; snprintf(p, sizeof p, "%s/%s", d, f); const int h_ = open(p, wr ? O_RDWR | O_CREAT | O_TRUNC : O_RDONLY, 0644); if (h_ < 0) die(p); if (wr && ftruncate(h_, n)) die("no room"); struct stat s; fstat(h_, &s); if (s.st_size < n) die(p);
    void *m = mmap(nullptr, n ? n : 1, wr ? PROT_READ | PROT_WRITE : PROT_READ, MAP_SHARED, h_, 0); if (m == MAP_FAILED) die("mmap"); close(h_); return m;
}
static void *room(i64 n) { void *p = calloc(n ? n : 1, 1); if (!p) die("memory"); return p; }
static inline f32 bound(i64 i, int mid) { return TH[2 * (i / w / 64 * tw + i % w / 64) + mid]; }

/* ---- 1, 2: edges, triangles, bending, zigzag; the nodes' normals */
static _Atomic i64 nnode, ntri, ntorn;
static f64 quadn(i64 i, v3 *n) { const v3 a = at(i), b = at(i + 1), c = at(i + w), d = at(i + w + 1); *n = crs(sub(d, a), sub(c, b)); const f64 l = len(*n); if (l > 0) *n = (v3){n->x / l, n->y / l, n->z / l}; return l; }   /* length: twice the area */
static inline int quadk(i64 v, i64 u) { if (v < 0 || u < 0 || v + 1 >= h || u + 1 >= w) return 0; const i64 i = v * w + u; return kn(i) && kn(i + 1) && kn(i + w) && kn(i + w + 1); }
enum { TORN = 64 };   /* a square with an edge over so many voxels is a hole drawn over, no surface: it is called LONG and not asked whether it cuts or in which order it lies */
static inline int whole(i64 v, i64 u) { if (!quadk(v, u)) return 0; const i64 i = v * w + u, e[4][2] = {{i, i + 1}, {i, i + w}, {i + 1, i + w + 1}, {i + w, i + w + 1}}; for (int k = 0; k < 4; k++) for (int d = 0; d < 3; d++) if (labs((long)P[3 * e[k][0] + d] - P[3 * e[k][1] + d]) > TORN * U) return 0; return 1; }
static inline v3 mid(i64 i) { const v3 s = add(add(at(i), at(i + 1)), add(at(i + w), at(i + w + 1))); return (v3){s.x / 4, s.y / 4, s.z / 4}; }
static void tri(i64 a, i64 b, i64 c)
{
    const v3 p = sub(at(b), at(a)), q = sub(at(c), at(a)), r = sub(at(c), at(b)); const f64 l = fmax(len(p), fmax(len(q), len(r))), n = len(crs(p, q)); atomic_fetch_add_explicit(&ntri, 1, memory_order_relaxed);
    if (n < NEEDLE * l * l) mark(a, K_NEEDLE), mark(b, K_NEEDLE), mark(c, K_NEEDLE);
}
static void shape(i64 v, int t_)
{
    i64 n = 0;
    for (i64 u = 0; u < w; u++) {
        const i64 i = v * w + u; if (!G[i]) continue; n++;
        if (!kn(i)) { mark(i, K_OUT); continue; }
        for (int k = 0; k < 2; k++) if (k ? v + 1 < h : u + 1 < w) { const i64 j = i + (k ? w : 1); if (kn(j)) { const f64 l = len(sub(at(j), at(i))); if (l > LONGE) mark(i, K_LONG), mark(j, K_LONG); if (l < SHORTE) mark(i, K_SHORT), mark(j, K_SHORT); } }
        if (v + 1 < h && u + 1 < w) {
            const int a = 1, b = kn(i + 1), c = kn(i + w), d = kn(i + w + 1); if (a && b && c) tri(i, i + 1, i + w); if (b && c && d) tri(i + w + 1, i + w, i + 1);
            if (b && c && d) {
                const v3 A = at(i), B = at(i + 1), C = at(i + w), D = at(i + w + 1), n1 = crs(sub(B, A), sub(C, A)), n2 = crs(sub(C, D), sub(B, D));
                if (len(n1) > 4 && len(n2) > 4 && dot(n1, n2) < 0) mark(i, K_DOUBLE), mark(i + 1, K_DOUBLE), mark(i + w, K_DOUBLE), mark(i + w + 1, K_DOUBLE);
                v3 q; const f64 l = quadn(i, &q);
                if (l > 8) for (int k = 0; k < 2; k++) {
                    const i64 st = k ? w : 1; v3 c0 = mid(i); f64 s = 0;
                    for (int m = 1; m <= 3; m++) {
                        if (!(k ? quadk(v + m, u) : quadk(v, u + m))) break;
                        const i64 j = i + m * st; const v3 c1 = mid(j), e0 = at(j), e1 = at(j + (k ? 1 : w)), em = {(e0.x + e1.x) / 2, (e0.y + e1.y) / 2, (e0.z + e1.z) / 2}; s += len(sub(em, c0)) + len(sub(c1, em)); c0 = c1; v3 r; if (quadn(j, &r) <= 8) break;
                        const f64 cs = dot(q, r);
                        if (m == 1) { const i64 e = i + st, f = e + (k ? 1 : w); if (cs < 0) mark(e, K_CREASE), mark(f, K_CREASE); if (cs < DOUBLED) mark(e, K_DOUBLE), mark(f, K_DOUBLE); }
                        else if (cs < 0 && recto * dot(sub(r, q), sub(c1, mid(i))) > 0 && acos(fmax(cs, -1)) > s / bound(i, 0)) for (int e = 1; e <= m; e++) mark(i + e * st, K_RADIUS), mark(i + e * st + (k ? 1 : w), K_RADIUS);   /* bent round its back, tighter than the outside of a sheet folded flat: radius its thickness */
                    }
                }
            }
        }
        const i64 ul = u && kn(i - 1) ? i - 1 : i, ur = u + 1 < w && kn(i + 1) ? i + 1 : i, vl = v && kn(i - w) ? i - w : i, vr = v + 1 < h && kn(i + w) ? i + w : i; v3 m = crs(sub(at(ur), at(ul)), sub(at(vr), at(vl))); const f64 l = len(m);
        if (l > 1e-6) N[3 * i] = (int16_t)lrint(m.x / l * 32000), N[3 * i + 1] = (int16_t)lrint(m.y / l * 32000), N[3 * i + 2] = (int16_t)lrint(m.z / l * 32000);
    }
    i64 k = 0; if (v + 1 < h) for (i64 u = 0; u + 1 < w; u++) k += quadk(v, u) && !whole(v, u); atomic_fetch_add(&ntorn, k); atomic_fetch_add(&nnode, n); (void)t_;
}
static void zigline(i64 i0, i64 st, i64 n)
{
    int run = 0; v3 o = {0};
    for (i64 k = 1; k + 1 < n; k++) {
        const i64 i = i0 + k * st; v3 d = {0}; int ok = kn(i - st) && kn(i) && kn(i + st);
        if (ok) { const v3 a = at(i - st), b = at(i), c = at(i + st); d = (v3){a.x - 2 * b.x + c.x, a.y - 2 * b.y + c.y, a.z - 2 * b.z + c.z}; }
        const f64 l = len(d); if (!ok || l < ZIG) { run = 0; continue; }
        run = run && dot(d, o) < -.5 * l * len(o) ? run + 1 : 1; o = d;
        if (run >= ZIGRUN) for (int m = run == ZIGRUN ? ZIGRUN - 1 : 0; m >= 0; m--) mark(i - m * st, K_ZIGZAG);
    }
}
static void zigu(i64 v, int t_) { zigline(v * w, 1, w); (void)t_; }
static void zigv(i64 u, int t_) { zigline(u, w, h); (void)t_; }

/* ---- 4: turns about the core */
static f32 *A;   /* angle in turns, [0, 1) */
static u32 *up;
static int16_t *of;
static void angle(i64 v, int t_)
{
    for (i64 u = 0; u < w; u++) { const i64 i = v * w + u; A[i] = -1; if (!kn(i)) continue; const v3 p = at(i); i64 z = (i64)p.x; z = z < 0 ? 0 : z >= ncore ? ncore - 1 : z; const f64 a = atan2(p.y - CORE[2 * z], p.z - CORE[2 * z + 1]) / 6.283185307179586; A[i] = (f32)(a - floor(a)); }
    (void)t_;
}
static u32 root(u32 i, int *o) { u32 r = i; int s = 0; while (up[r] != r) s += of[r], r = up[r]; int q = s; while (up[i] != r && i != r) { const u32 n = up[i]; const int d = of[i]; up[i] = r, of[i] = (int16_t)q, q -= d, i = n; } *o = s; return r; }   /* turn(i) = turn(root) + o */
typedef struct { u32 a, b; i32 k; f32 w; } lk;   /* x[b] = x[a] + k, by w votes */
static int cmpl(const void *a, const void *b) { const lk *p = a, *q = b; return p->a != q->a ? (p->a > q->a) - (p->a < q->a) : p->b != q->b ? (p->b > q->b) - (p->b < q->b) : (p->k > q->k) - (p->k < q->k); }
static int cmpw(const void *a, const void *b) { const lk *p = a, *q = b; return (p->w < q->w) - (p->w > q->w); }
static int link_(i64 i, int k, int *s) { const i64 j = i + (k ? w : 1); if ((k ? i / w + 1 >= h : i % w + 1 >= w) || !kn(i) || !kn(j)) return 0; f64 d = A[j] - A[i]; *s = -(int)lrint(d); d += *s; return len(sub(at(j), at(i))) < 2 * LONGE && fabs(d) < .2 ? 2 : 1; }   /* 0 none, 1 a poor one, 2 a good one */
static u32 *lt; static i32 *lo_;
static u32 lroot(u32 i, i32 *o) { u32 r = i; i32 s = 0; while (lt[r] != r) s += lo_[r], r = lt[r]; i32 q = s; while (lt[i] != r && i != r) { const u32 n = lt[i]; const i32 d = lo_[i]; lt[i] = r, lo_[i] = q, q -= d, i = n; } *o = s; return r; }
enum { TILE = 32, FINE = 4, CO = 128 };
static i64 turns(void)   /* whole turns: every link between neighbours votes for the step it sees, and the steps that go against the fewest votes are taken (least sum of |x[b] - x[a] - k| w). Joining row by row would let one wrong step in the ragged first row run down the whole strip */
{
    for (i64 i = 0; i < h * w; i++) up[i] = (u32)i;
    i64 n = 0, cap = 1 << 20; lk *L = malloc(cap * sizeof *L); if (!L) die("memory"); int s, oi, oj;
    const i64 tc = (w + TILE - 1) / TILE; uint8_t *split = room((h + TILE - 1) / TILE * tc);   /* a tile whose links contradict one another is taken apart, so that a cut ends where it must */
    for (int pass = 0; pass < 3; pass++) {
        if (pass == 1) for (i64 i = 0; i < h * w; i++) if (split[i / w / TILE * tc + i % w / TILE]) up[i] = (u32)i, of[i] = 0;
        for (i64 i = 0; i < h * w; i++) for (int k = 0; k < 2; k++) {
            const i64 j = i + (k ? w : 1), v = i / w, u = i % w, t = v / TILE * tc + u / TILE; if (pass == 1 && !split[t]) continue; const int q = link_(i, k, &s); if (!q) continue;
            const int g = split[t] ? FINE : TILE, in = q == 2 && v / TILE == j / w / TILE && u / TILE == j % w / TILE && v / g == j / w / g && u / g == j % w / g; if (in != (pass < 2)) continue;
            const u32 a = root((u32)i, &oi), b = root((u32)j, &oj); if (a == b) { if (!pass && oj - oi != s) split[t] = 1; continue; }
            if (in) { if (a < b) up[b] = a, of[b] = (int16_t)(oi + s - oj); else up[a] = b, of[a] = (int16_t)(oj - s - oi); continue; }
            if (n == cap) { cap *= 2; L = realloc(L, cap * sizeof *L); if (!L) die("memory"); } const f32 e = q == 1 ? .02f : G[i] == 1 || G[j] == 1 ? .3f : 1; const int d = oi + s - oj; L[n++] = a < b ? (lk){a, b, d, e} : (lk){b, a, -d, e};
        }
    }
    free(split);
    qsort(L, n, sizeof *L, cmpl); i64 m = 0; for (i64 i = 0; i < n; i++) if (m && !cmpl(&L[m - 1], &L[i])) L[m - 1].w += L[i].w; else L[m++] = L[i];
    u32 *id = room(h * w * 4); i64 P_ = 0; for (i64 e = 0; e < m; e++) { if (!id[L[e].a]) id[L[e].a] = (u32)++P_; if (!id[L[e].b]) id[L[e].b] = (u32)++P_; }
    u32 *of_ = room((P_ + 1) * 4); for (i64 i = 0; i < h * w; i++) if (id[i]) of_[id[i] - 1] = (u32)i; for (i64 e = 0; e < m; e++) L[e].a = id[L[e].a] - 1, L[e].b = id[L[e].b] - 1; free(id);
    /* first the tree of the strongest links, then the least sum by weighted squares and conjugate gradients, then whole numbers, each piece moved to its links' best */
    lt = room((P_ + 1) * 4), lo_ = room((P_ + 1) * 4); f64 *x = room((P_ + 1) * 8), *r = room((P_ + 1) * 8), *p = room((P_ + 1) * 8), *q = room((P_ + 1) * 8), *D = room((P_ + 1) * 8), *c = room((m + 1) * 8), *deg = room((P_ + 1) * 8), *pin = room((P_ + 1) * 8); for (i64 i = 0; i < P_; i++) lt[i] = (u32)i;
    qsort(L, m, sizeof *L, cmpw); for (i64 e = 0; e < m; e++) { i32 oa, ob; const u32 a = lroot(L[e].a, &oa), b = lroot(L[e].b, &ob); if (a != b) lt[b] = a, lo_[b] = oa + L[e].k - ob; deg[L[e].a] += L[e].w, deg[L[e].b] += L[e].w; }
    for (i64 i = 0; i < P_; i++) { i32 d; lroot((u32)i, &d); x[i] = d; }
    /* Conjugate gradients; beside each piece's own weight a coarse grid of blocks of 4 x 4 tiles is solved outright each round (banded Cholesky, up the strip first), for the strip is long and news of a turn would else take thousands of rounds from end to end */
    const i64 rh = (h + CO - 1) / CO, cn = rh * ((w + CO - 1) / CO), bw = rh + 2; u32 *co = room((P_ + 1) * 4); for (i64 i = 0; i < P_; i++) co[i] = (u32)(of_[i] % w / CO * rh + of_[i] / w / CO); f64 *B = room(cn * bw * 8), *cr = room(cn * 8), *z = room((P_ + 1) * 8);
    i64 its = 0; f64 eps = 1; for (int it = 0; it < 14; it++, eps = fmax(eps * .6, .02)) {
        memset(r, 0, P_ * 8), memset(D, 0, P_ * 8), memset(B, 0, cn * bw * 8);
        for (i64 e = 0; e < m; e++) { const u32 a = L[e].a, b = L[e].b; const f64 d = x[b] - x[a] - L[e].k; c[e] = L[e].w / sqrt(d * d + eps * eps); D[a] += c[e], D[b] += c[e], r[a] += c[e] * d, r[b] -= c[e] * d; const i64 g = co[a] > co[b] ? co[a] : co[b], l = co[a] + co[b] - g; if (g != l && g - l < bw) B[g * bw] += c[e], B[l * bw] += c[e], B[g * bw + g - l] -= c[e]; }
        for (i64 i = 0; i < cn; i++) { B[i * bw] = B[i * bw] * (1 + 1e-7) + 1e-9; for (i64 k = i - bw + 1 < 0 ? 0 : i - bw + 1; k <= i; k++) { f64 t = B[i * bw + i - k]; for (i64 q_ = i - bw + 1 < 0 ? 0 : i - bw + 1; q_ < k; q_++) if (k - q_ < bw) t -= B[i * bw + i - q_] * B[k * bw + k - q_]; B[i * bw + i - k] = k < i ? t / B[k * bw] : sqrt(fmax(t, 1e-12)); } }
        f64 rz = 0, r0 = 0; for (int k = 0; k < 1500; k++) {
            memset(cr, 0, cn * 8); for (i64 i = 0; i < P_; i++) cr[co[i]] += r[i]; for (i64 i = 0; i < cn; i++) { for (i64 q_ = 1; q_ < bw && q_ <= i; q_++) cr[i] -= B[i * bw + q_] * cr[i - q_]; cr[i] /= B[i * bw]; } for (i64 i = cn - 1; i >= 0; i--) { cr[i] /= B[i * bw]; for (i64 q_ = 1; q_ < bw && q_ <= i; q_++) cr[i - q_] -= B[i * bw + q_] * cr[i]; }
            f64 y = 0; for (i64 i = 0; i < P_; i++) z[i] = r[i] / D[i] + cr[co[i]], y += r[i] * z[i]; if (!k) r0 = y; if (!(y > 1e-8 * r0 && y > 1e-12)) break; const f64 be = k ? y / rz : 0; rz = y; for (i64 i = 0; i < P_; i++) p[i] = z[i] + be * p[i]; its++;
            memset(q, 0, P_ * 8); for (i64 e = 0; e < m; e++) { const u32 a = L[e].a, b = L[e].b; const f64 d = c[e] * (p[b] - p[a]); q[b] += d, q[a] -= d; }
            f64 pq = 0; for (i64 i = 0; i < P_; i++) pq += p[i] * q[i]; if (!(pq > 0)) break; const f64 al = rz / pq; for (i64 i = 0; i < P_; i++) x[i] += al * p[i], r[i] -= al * q[i];
        }
    }
    free(co), free(B), free(cr), free(z); printf("  %lld pieces, %lld links between them, %lld rounds\n", (long long)P_, (long long)m, (long long)its);
    i32 *X = room((P_ + 1) * 4), d_; u32 *hv = room((P_ + 1) * 4); for (i64 i = 0; i < P_; i++) { const u32 a = lroot((u32)i, &d_); if (deg[i] > pin[a]) pin[a] = deg[i], hv[a] = (u32)i; } for (i64 i = 0; i < P_; i++) X[i] = (i32)lrint(x[i] - x[hv[lroot((u32)i, &d_)]]);
    i64 *at_ = room((P_ + 2) * 8), *f = room((P_ + 2) * 8); u32 *le = room((m + 1) * 8); for (i64 e = 0; e < m; e++) at_[L[e].a + 1]++, at_[L[e].b + 1]++; for (i64 i = 0; i < P_; i++) at_[i + 1] += at_[i]; memcpy(f, at_, (P_ + 1) * 8); for (i64 e = 0; e < m; e++) le[f[L[e].a]++] = (u32)e, le[f[L[e].b]++] = (u32)e;
    #define SEES(y) (L[le[y]].a == i ? X[L[le[y]].b] - L[le[y]].k : X[L[le[y]].a] + L[le[y]].k)
    for (int it = 0; it < 40; it++) {
        i64 mv = 0; for (i64 i = 0; i < P_; i++) { f64 bc = 0; i32 bx_ = X[i]; for (i64 y = at_[i] - 1; y < at_[i + 1]; y++) { const i32 z = y < at_[i] ? X[i] : SEES(y); if (y >= at_[i] && z == X[i]) continue; f64 cs = 0; for (i64 g = at_[i]; g < at_[i + 1]; g++) cs += L[le[g]].w * abs(SEES(g) - z); if (y < at_[i] || cs < bc - 1e-6) bc = cs, bx_ = z; } if (bx_ != X[i]) X[i] = bx_, mv++; }
        if (!mv) break;
    }
    #undef SEES
    for (i64 i = 0; i < P_; i++) { const u32 a = lroot((u32)i, &d_); if (a != i) up[of_[i]] = of_[a], of[of_[i]] = (int16_t)(X[i] - X[a]); }
    free(L), free(of_), free(lt), free(lo_), free(x), free(r), free(p), free(q), free(D), free(c), free(deg), free(pin), free(hv), free(X), free(at_), free(f), free(le);
    i64 bad = 0; for (i64 i = 0; i < h * w; i++) for (int k = 0; k < 2; k++) if (link_(i, k, &s) == 2) { const i64 j = i + (k ? w : 1); if (root((u32)i, &oi) == root((u32)j, &oj) && oj - oi != s) bad++, mark(i, K_CORE), mark(j, K_CORE); }
    return bad;
}
static void setT(i64 v, int t_) { for (i64 u = 0; u < w; u++) { const i64 i = v * w + u; if (A[i] < 0) { T[i] = NAN; continue; } int o; u32 r = (u32)i; o = 0; while (up[r] != r) o += of[r], r = up[r]; T[i] = A[i] + o; } (void)t_; }
static i64 islands(void)   /* bits that hang together with the main piece nowhere: their whole turns are taken from the main piece's nearest columns */
{
    u32 *n = room(h * w * 4), big = 0; for (i64 i = 0; i < h * w; i++) if (A[i] >= 0) { int o; const u32 r = root((u32)i, &o); if (++n[r] > n[big]) big = r; }
    f64 *s = room(w * 8), *q = room(w * 8); for (i64 i = 0; i < h * w; i++) if (A[i] >= 0) { int o; if (root((u32)i, &o) == big) s[i % w] += A[i] + o, q[i % w]++; }
    f64 l = NAN; for (i64 u = 0; u < w; u++) l = q[u] ? s[u] / q[u] : l, s[u] = l; l = NAN; for (i64 u = w - 1; u >= 0; u--) if (s[u] == s[u]) l = s[u]; else s[u] = l;
    f64 *d = room(h * w * 8); i64 isl = 0; for (i64 i = 0; i < h * w; i++) if (A[i] >= 0) { int o; const u32 r = root((u32)i, &o); if (r != big) d[r] += s[i % w] - A[i] - o; }
    for (i64 i = 0; i < h * w; i++) if (A[i] >= 0 && up[i] == i && i != big) { up[i] = big, of[i] = (int16_t)lrint(d[i] / n[i]); isl++; }
    free(n), free(s), free(q), free(d); return isl;
}

/* ---- 3: the surface against itself, by blocks of 256 voxels */
static i64 bz, by, bx, *first; static u32 *list; static _Atomic i64 *cnt; static int phase; static f64 MARG;
static inline int bl(f64 a, i64 n) { const i64 b = (i64)floor(a / BS); return (int)(b < 0 ? 0 : b >= n ? n - 1 : b); }
static void deal(i64 v, int t_)   /* phase 0, 1: squares counted, dealt; 2, 3: nodes with MARG round them */
{
    if (phase < 2 && v + 1 >= h) return;
    for (i64 u = 0; u < w - (phase < 2); u++) {
        const i64 i = v * w + u; v3 lo, hi;
        if (phase < 2) { if (!whole(v, u)) continue; lo = hi = at(i); for (int k = 1; k < 4; k++) { const v3 p = at(i + (k & 1) + (k >> 1) * w); lo = (v3){fmin(lo.x, p.x), fmin(lo.y, p.y), fmin(lo.z, p.z)}; hi = (v3){fmax(hi.x, p.x), fmax(hi.y, p.y), fmax(hi.z, p.z)}; } }
        else { if (!kn(i)) continue; lo = at(i), hi = lo; lo = (v3){lo.x - MARG, lo.y - MARG, lo.z - MARG}; hi = (v3){hi.x + MARG, hi.y + MARG, hi.z + MARG}; }
        for (int a = bl(lo.x, bz); a <= bl(hi.x, bz); a++) for (int b = bl(lo.y, by); b <= bl(hi.y, by); b++) for (int c = bl(lo.z, bx); c <= bl(hi.z, bx); c++) { const i64 k = ((i64)a * by + b) * bx + c, at_ = atomic_fetch_add_explicit(&cnt[k], 1, memory_order_relaxed); if (phase & 1) list[first[k] + at_] = (u32)i; }
    }
    (void)t_;
}
static void dealall(int nodes)
{
    const i64 nb = bz * by * bx; memset((void *)cnt, 0, nb * sizeof *cnt); phase = nodes ? 2 : 0; par(h, deal); first[0] = 0; for (i64 k = 0; k < nb; k++) first[k + 1] = first[k] + cnt[k]; free(list); list = room(first[nb] * 4 + 4); memset((void *)cnt, 0, nb * sizeof *cnt); phase++; par(h, deal);
}
typedef struct { i64 x, y, z; } l3;
static inline l3 li(i64 i) { return (l3){P[3 * i], P[3 * i + 1], P[3 * i + 2]}; }
static inline int side(l3 a, l3 b, l3 c, l3 d)   /* on which side of a b c lies d, exactly; on it: 1 */
{
    const i64 ax = b.x - a.x, ay = b.y - a.y, az = b.z - a.z, bx_ = c.x - a.x, by_ = c.y - a.y, bz_ = c.z - a.z, cx = d.x - a.x, cy = d.y - a.y, cz = d.z - a.z;
    return (ax * (by_ * cz - bz_ * cy) - ay * (bx_ * cz - bz_ * cx) + az * (bx_ * cy - by_ * cx)) >= 0 ? 1 : -1;
}
static int stab(l3 p, l3 q, l3 a, l3 b, l3 c) { if (side(a, b, c, p) == side(a, b, c, q)) return 0; const int s = side(p, q, a, b); return s == side(p, q, b, c) && s == side(p, q, c, a); }
static int cuts(const l3 a[3], const l3 b[3])
{
    const int s0 = side(a[0], a[1], a[2], b[0]), s1 = side(a[0], a[1], a[2], b[1]), s2 = side(a[0], a[1], a[2], b[2]); if (s0 == s1 && s1 == s2) return 0;
    const int r0 = side(b[0], b[1], b[2], a[0]), r1 = side(b[0], b[1], b[2], a[1]), r2 = side(b[0], b[1], b[2], a[2]); if (r0 == r1 && r1 == r2) return 0;
    for (int k = 0; k < 3; k++) if (stab(b[k], b[(k + 1) % 3], a[0], a[1], a[2]) || stab(a[k], a[(k + 1) % 3], b[0], b[1], b[2])) return 1;
    return 0;
}
static FILE *cf; static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER; static _Atomic i64 ncut, nclose, ndouble; static i64 cutg[4][4];
static void block(i64 k, int t_)
{
    const i64 n = cnt[k]; if (n < 2) return; const u32 *L = list + first[k]; const f64 o[3] = {(f64)(k / (by * bx) * BS), (f64)(k / bx % by * BS), (f64)(k % bx * BS)};
    typedef struct { i32 lo[3], hi[3]; } bx6; bx6 *b = malloc(n * sizeof *b); i64 *c = calloc(NC * NC * NC + 1, 8);
    for (i64 i = 0; i < n; i++) { for (int d = 0; d < 3; d++) { i32 lo = INT32_MAX, hi = INT32_MIN; for (int q = 0; q < 4; q++) { const i32 p = P[3 * ((i64)L[i] + (q & 1) + (q >> 1) * w) + d]; if (p < lo) lo = p; if (p > hi) hi = p; } b[i].lo[d] = lo, b[i].hi[d] = hi; } }
#define CL(p, d) ({ i64 q_ = (i64)floor(((p) / (f64)U - o[d]) / CS); (int)(q_ < 0 ? 0 : q_ >= NC ? NC - 1 : q_); })
    u32 *m = nullptr;
    for (int ps = 0; ps < 2; ps++) {
        for (i64 i = 0; i < n; i++) for (int z = CL(b[i].lo[0], 0); z <= CL(b[i].hi[0], 0); z++) for (int y = CL(b[i].lo[1], 1); y <= CL(b[i].hi[1], 1); y++) for (int x = CL(b[i].lo[2], 2); x <= CL(b[i].hi[2], 2); x++) { const i64 q = (z * NC + y) * NC + x; if (ps) m[--c[q]] = (u32)i; else c[q]++; }
        if (!ps) { for (i64 q = 1; q <= NC * NC * NC; q++) c[q] += c[q - 1]; m = malloc(c[NC * NC * NC] * 4 + 4); }
    }
    u32 out[512]; int no = 0; i64 hit = 0, gg[4][4] = {0};
    for (int q = 0; q < NC * NC * NC; q++) for (i64 e = c[q]; e < c[q + 1]; e++) for (i64 f = e + 1; f < c[q + 1]; f++) {
        const bx6 *p = &b[m[e]], *r = &b[m[f]]; i32 g[3]; int ok = 1; for (int d = 0; d < 3 && ok; d++) { g[d] = p->lo[d] > r->lo[d] ? p->lo[d] : r->lo[d]; ok = g[d] <= (p->hi[d] < r->hi[d] ? p->hi[d] : r->hi[d]); } if (!ok) continue;
        const f64 gx = g[0] / (f64)U, gy = g[1] / (f64)U, gz = g[2] / (f64)U; if (bl(gx, bz) != k / (by * bx) || bl(gy, by) != k / bx % by || bl(gz, bx) != k % bx || (CL(g[0], 0) * NC + CL(g[1], 1)) * NC + CL(g[2], 2) != q) continue;
        const i64 i = L[m[e]], j = L[m[f]]; if (llabs(i / w - j / w) <= 1 && llabs(i % w - j % w) <= 1) continue;
        const l3 A_[2][3] = {{li(i), li(i + 1), li(i + w)}, {li(i + w + 1), li(i + w), li(i + 1)}}, B_[2][3] = {{li(j), li(j + 1), li(j + w)}, {li(j + w + 1), li(j + w), li(j + 1)}};
        if (cuts(A_[0], B_[0]) || cuts(A_[0], B_[1]) || cuts(A_[1], B_[0]) || cuts(A_[1], B_[1])) {
            hit++; int g1 = 3, g2 = 3; for (int d = 0; d < 4; d++) { const i64 a = i + (d & 1) + (d >> 1) * w, a2 = j + (d & 1) + (d >> 1) * w; mark(a, K_CUT), mark(a2, K_CUT); if (G[a] < g1) g1 = G[a]; if (G[a2] < g2) g2 = G[a2]; } gg[g1 < g2 ? g1 : g2][g1 < g2 ? g2 : g1]++;
            out[no++] = (u32)i, out[no++] = (u32)j; if (no == 512) { pthread_mutex_lock(&mu), fwrite(out, 4, no, cf), pthread_mutex_unlock(&mu); no = 0; }
        }
    }
    pthread_mutex_lock(&mu); fwrite(out, 4, no, cf); for (int a = 0; a < 4; a++) for (int d = 0; d < 4; d++) cutg[a][d] += gg[a][d]; pthread_mutex_unlock(&mu); atomic_fetch_add(&ncut, hit); free(b), free(c), free(m); (void)t_;
}
static void near_(i64 k, int t_)
{
    const i64 n = cnt[k]; if (n < 2) return; const u32 *L = list + first[k]; const f64 o[3] = {(f64)(k / (by * bx) * BS) - MARG, (f64)(k / bx % by * BS) - MARG, (f64)(k % bx * BS) - MARG}; const int M = (int)ceil((BS + 2 * MARG) / CS); i64 *c = calloc((i64)M * M * M + 1, 8); u32 *m = malloc(n * 4); i32 *cl = malloc(n * 4);
    for (i64 i = 0; i < n; i++) { const v3 p = at(L[i]); int q[3] = {(int)((p.x - o[0]) / CS), (int)((p.y - o[1]) / CS), (int)((p.z - o[2]) / CS)}; for (int d = 0; d < 3; d++) q[d] = q[d] < 0 ? 0 : q[d] >= M ? M - 1 : q[d]; cl[i] = (q[0] * M + q[1]) * M + q[2]; c[cl[i]]++; }
    for (i64 q = 1; q <= (i64)M * M * M; q++) c[q] += c[q - 1]; for (i64 i = n - 1; i >= 0; i--) m[--c[cl[i]]] = L[i];
    i64 nc = 0, nd = 0;
    for (i64 i_ = 0; i_ < n; i_++) {
        const i64 i = L[i_]; const v3 p = at(i); if (bl(p.x, bz) != k / (by * bx) || bl(p.y, by) != k / bx % by || bl(p.z, bx) != k % bx) continue;
        const f64 tb = bound(i, 0), tm = bound(i, 1), R = sqrt(tm * tm + NOM * NOM); int lo[3], hi[3]; const f64 e[3] = {p.x, p.y, p.z}; for (int d = 0; d < 3; d++) { lo[d] = (int)floor((e[d] - R - o[d]) / CS), hi[d] = (int)floor((e[d] + R - o[d]) / CS); if (lo[d] < 0) lo[d] = 0; if (hi[d] >= M) hi[d] = M - 1; }
        f64 other = 1e9, same = 1e9;
        for (int z = lo[0]; z <= hi[0]; z++) for (int y = lo[1]; y <= hi[1]; y++) for (i64 q = c[((i64)z * M + y) * M + lo[2]]; q < c[((i64)z * M + y) * M + hi[2] + 1]; q++) {
            const i64 j = m[q]; const v3 d = sub(at(j), p); const f64 dd = dot(d, d); if (dd > R * R) continue;
            const i64 dv = i / w - j / w, du = i % w - j % w; if (dv * dv + du * du <= FARN * FARN) continue;
            if ((i64)N[3 * i] * N[3 * j] + (i64)N[3 * i + 1] * N[3 * j + 1] + (i64)N[3 * i + 2] * N[3 * j + 2] < 512000000) continue;   /* the same way round */
            const f64 dn = fabs(d.x * N[3 * j] + d.y * N[3 * j + 1] + d.z * N[3 * j + 2]) / 32000; if (dd - dn * dn > .5 * NOM * NOM) continue;
            if (fabsf(T[i] - T[j]) > .5f) other = fmin(other, dn); else same = fmin(same, dn);
        }
        if (other < tb) mark(i, K_CLOSE), nc++; else if (other < tm) mark(i, K_PRESSED); if (same < tb) mark(i, K_DOUBLE), nd++;
    }
    atomic_fetch_add(&nclose, nc), atomic_fetch_add(&ndouble, nd); free(c), free(m), free(cl); (void)t_;
}

/* ---- 4: order along rays from the core */
typedef struct { f64 r; i32 ray, t; int8_t s; uint8_t g; u32 i; } hitr;
static i64 np; static i64 *pf; static u32 *pl; static _Atomic i64 *pc; static int hand; static FILE *lf; static _Atomic i64 nhit, nrayf, nside, nleft;
static void planes(i64 v, int t_) { if (v + 1 >= h) return; for (i64 u = 0; u + 1 < w; u++) { if (!whole(v, u)) continue; const i64 i = v * w + u; f64 lo = 1e9, hi = -1e9; for (int k = 0; k < 4; k++) { const f64 z = P[3 * (i + (k & 1) + (k >> 1) * w)] / (f64)U; lo = fmin(lo, z), hi = fmax(hi, z); } for (i64 q = (i64)ceil(lo / ZSTEP); q * ZSTEP <= hi && q < np; q++) if (q >= 0) { const i64 a = atomic_fetch_add_explicit(&pc[q], 1, memory_order_relaxed); if (phase) pl[pf[q] + a] = (u32)i; } } (void)t_; }
static int cmph(const void *a, const void *b) { const hitr *p = a, *q = b; return p->ray != q->ray ? (p->ray > q->ray) - (p->ray < q->ray) : (p->r > q->r) - (p->r < q->r); }
static void plane(i64 q, int t_)
{
    const i64 n = pc[q]; if (!n) return; const f64 zp = (f64)q * ZSTEP; i64 z_ = (i64)zp; if (z_ >= ncore) z_ = ncore - 1; const f64 cy = CORE[2 * z_], cx = CORE[2 * z_ + 1]; hitr *H = nullptr; i64 nh = 0, cap = 0;
    for (i64 e = 0; e < n; e++) for (int k = 0; k < 2; k++) {
        const i64 i = pl[pf[q] + e], tr[3] = {k ? i + w + 1 : i, k ? i + w : i + 1, k ? i + 1 : i + w}; v3 pt[2]; f64 tt[2]; int m = 0;
        for (int d = 0; d < 3 && m < 2; d++) { const i64 a0 = tr[d], b0 = tr[(d + 1) % 3], a = a0 < b0 ? a0 : b0, b = a0 < b0 ? b0 : a0; const v3 A_ = at(a), B_ = at(b); if ((A_.x < zp) == (B_.x < zp)) continue; const f64 s = (zp - A_.x) / (B_.x - A_.x); pt[m] = (v3){zp, A_.y + s * (B_.y - A_.y) - cy, A_.z + s * (B_.z - A_.z) - cx}; const f64 an = atan2(pt[m].y, pt[m].z) / 6.283185307179586, ti = T[a] + s * (T[b] - T[a]); tt[m++] = an + rint(ti - an); }
        if (m < 2 || !(fabs(tt[0] - tt[1]) < .25)) continue;
        const v3 nn = crs(sub(at(tr[1]), at(tr[0])), sub(at(tr[2]), at(tr[0]))); const f64 lo = fmin(tt[0], tt[1]), hi = fmax(tt[0], tt[1]);
        for (i64 r = (i64)ceil(lo * RAYS); r < hi * RAYS; r++) {
            const f64 a = 6.283185307179586 * r / RAYS, dy = sin(a), dx = cos(a), ex = pt[1].z - pt[0].z, ey = pt[1].y - pt[0].y, de = dx * ey - dy * ex; if (fabs(de) < 1e-9) continue; const f64 R = (pt[0].z * ey - pt[0].y * ex) / de; if (!(R > 0)) continue;
            if (nh == cap) { cap = cap ? 2 * cap : 1 << 16; H = realloc(H, cap * sizeof *H); if (!H) die("memory"); }
            const int g0 = G[tr[0]], g1 = G[tr[1]], g2 = G[tr[2]], g = g0 < g1 ? (g0 < g2 ? g0 : g2) : (g1 < g2 ? g1 : g2); const i64 tn = r >= 0 ? r / RAYS : -((-r + RAYS - 1) / RAYS);
            H[nh++] = (hitr){R, (i32)(r - tn * RAYS), (i32)(hand * tn), (int8_t)((nn.y * dy + nn.z * dx) * out_ > 0 ? 1 : -1), (uint8_t)g, (u32)tr[0]};
        }
    }
    /* A turn that goes round the core line is crossed outwards once, all in all, on every ray; a loop the line lies outside of, not once: it has no order along these rays. From the core out, all up to the first turn crossed so on half the rays is left out here and noted */
    if (nh) {
        i32 lo = INT32_MAX, hi = INT32_MIN; for (i64 e = 0; e < nh; e++) lo = H[e].t < lo ? H[e].t : lo, hi = H[e].t > hi ? H[e].t : hi; const i64 nt = (i64)hi - lo + 1; i32 *net = room(nt * 4), *on = room(nt * 4); qsort(H, nh, sizeof *H, cmph);
        for (i64 a = 0, b; a < nh; a = b) { for (b = a; b < nh && H[b].ray == H[a].ray; b++) net[H[b].t - lo] += H[b].s; for (i64 e = a; e < b; e++) { i32 *c = &net[H[e].t - lo]; on[H[e].t - lo] += *c > 0; *c = 0; } }
        i64 t0 = 0, m = 0; while (t0 < nt && on[t0] < RAYS / 2) t0++; free(net), free(on); for (i64 e = 0; e < nh; e++) if (H[e].t - lo > t0) H[m++] = H[e]; else mark(H[e].i, K_CORE); nh = m;
    }
    atomic_fetch_add(&nhit, nh); f32 lb[7 * 64]; int nl = 0;
    f64 step = 0; { i64 *d = room(1024 * 8), c = 0; for (i64 e = 0; e + 1 < nh; e++) if (H[e].ray == H[e + 1].ray && H[e].s > 0 && H[e + 1].s > 0 && H[e + 1].t == H[e].t + 1 && H[e + 1].r - H[e].r < 256) d[(int)(4 * (H[e + 1].r - H[e].r))]++, c++; i64 a = 0; for (int i = 0; i < 1024 && c; i++) if ((a += d[i]) * 2 >= c) { step = (i + 1) / 4.; break; } free(d); }   /* the usual way from turn to turn at this height */
    static _Thread_local f64 best[4096]; static _Thread_local int from[4096]; static _Thread_local char keep[4096]; static _Thread_local int seen[4096];
    for (i64 a = 0, b; a < nh; a = b) {
        for (b = a; b < nh && H[b].ray == H[a].ray; b++); const int m = (int)(b - a < 4096 ? b - a : 4096); hitr *R = H + a; int bi = 0;
        /* The longest row in order, the graded first, the fewest left out. In order: a crossing outwards takes up at or above where the last one ended. Below it only where a fold comes back: a crossing inwards, or a turn that has been crossed outwards before (its way back was not laid); each turn so left out on a way back costs .25 */
        for (int i = 0; i < m; i++) { seen[i] = i; for (int j = 0; j < i; j++) if (R[j].t == R[i].t && R[j].s > 0) { seen[i] = j; break; } }
        for (int i = 0; i < m; i++) { const f64 g = R[i].g == 3 ? 1.2 : R[i].g == 2 ? 1 : .3; const int in = R[i].s > 0 ? R[i].t - 1 : R[i].t; best[i] = g, from[i] = -1; for (int j = 0; j < i; j++) { const int o = R[j].s > 0 ? R[j].t : R[j].t - 1; if (in < o && R[i].s > 0 && seen[i] > j) continue; const f64 v = best[j] + g - (in >= o ? .01 * (in - o) : .25 * (o - in)); if (v > best[i]) best[i] = v, from[i] = j; } if (best[i] > best[bi]) bi = i; }
        memset(keep, 0, m); for (int i = bi; i >= 0; i = from[i]) keep[i] = 1;
        for (int i = 0; i < m; i++) if (!keep[i]) { mark(R[i].i, K_ORDER); mark(R[i].i + 1 < h * w ? R[i].i + 1 : R[i].i, K_ORDER); atomic_fetch_add_explicit(&nrayf, 1, memory_order_relaxed); }
        for (int i = 0, l = -1; i < m; i++) if (keep[i]) { if (l >= 0) { const int o = R[l].s > 0 ? R[l].t : R[l].t - 1, in = R[i].s > 0 ? R[i].t - 1 : R[i].t; int away = in - o; for (int q_ = o + 1; q_ <= in; q_++) for (int j = 0; j < m; j++) if (R[j].t == q_) { away--; break; }   /* (there, but out of order or the wrong way round: not left out) */
            if (away > 0) { atomic_fetch_add_explicit(&nleft, 1, memory_order_relaxed); const f32 e[7] = {(f32)zp, (f32)R[i].ray / RAYS, (f32)R[l].r, (f32)R[i].r, (f32)away, (f32)R[l].i, (f32)R[i].i}; memcpy(lb + 7 * nl++, e, 28); u32 ij[2] = {R[l].i, R[i].i}; memcpy(lb + 7 * nl - 2, ij, 8); if (nl == 64) { pthread_mutex_lock(&mu), fwrite(lb, 28, nl, lf), pthread_mutex_unlock(&mu); nl = 0; } } } l = i; }
        for (int i = 0; i < m; i++) if (R[i].s < 0 && keep[i]) { int s = 0, a_ = i - 1, b_ = i + 1; for (int j = 0; j < m; j++) if (R[j].t == R[i].t) s += R[j].s; while (a_ >= 0 && !keep[a_]) a_--; while (b_ < m && !keep[b_]) b_++; if (s < 0 && (a_ < 0 || R[a_].t < R[i].t) && (b_ >= m || R[b_].t > R[i].t)) { mark(R[i].i, K_SIDE); atomic_fetch_add_explicit(&nside, 1, memory_order_relaxed); } }   /* (on a fold's way back the turns fall; here they rise, and one of them looks the wrong way) */
        /* A stack laid mirrored: three sheets or more after one another, crossed inwards while their turns rise, each so near the next that the ways out of folds between them would find no room (d turns apart: a mirrored stack has d - 1 sheets between, a fold d + 1) */
        for (int i = 0; i < m;) { if (!keep[i] || R[i].s > 0) { i++; continue; } int n_ = 1, l = i, e = i + 1; for (; e < m; e++) { if (!keep[e]) continue; const int d = R[e].t - R[l].t; if (R[e].s > 0 || d < 1 || d > 4 || R[e].r - R[l].r >= (d + 1) * step) break; l = e, n_++; } if (n_ >= 3) for (int j = i; j <= l; j++) if (keep[j]) mark(R[j].i, K_SIDE), atomic_fetch_add_explicit(&nside, 1, memory_order_relaxed); i = l + 1; }
    }
    pthread_mutex_lock(&mu), fwrite(lb, 28, nl, lf), pthread_mutex_unlock(&mu); free(H); (void)t_;
}
/* A connected piece of the strip whose face looks inwards, a fifth of it marked SIDE or more, is mirrored as a whole; a fold's way back carries no such marks */
static uint8_t *IN; static void inward(i64 v, int t_) { if (v + 1 >= h) return; for (i64 u = 0; u + 1 < w; u++) if (whole(v, u)) { const i64 i = v * w + u; const v3 q = at(i), n = crs(sub(at(i + 1), q), sub(at(i + w), q)); i64 z = (i64)q.x; z = z < 0 ? 0 : z >= ncore ? ncore - 1 : z; IN[i] = (n.y * (q.y - CORE[2 * z]) + n.z * (q.z - CORE[2 * z + 1])) * out_ < 0; } (void)t_; }
static i64 mirrored(void)
{
    IN = room(h * w); par(h, inward); u32 *st = malloc(h * w * 4); if (!st) die("memory"); i64 add = 0;
    for (i64 a = 0; a < h * w; a++) if (IN[a] == 1) {
        i64 e = 0, n = 1, k = 0; st[0] = (u32)a, IN[a] = 2;
        while (e < n) { const i64 i = st[e++], u = i % w, nb[4] = {u ? i - 1 : i, u + 1 < w ? i + 1 : i, i >= w ? i - w : i, i + w < h * w ? i + w : i}; k += (F[i] & K_SIDE) > 0; for (int d = 0; d < 4; d++) if (IN[nb[d]] == 1) IN[nb[d]] = 2, st[n++] = (u32)nb[d]; }
        if (k >= 8 && 5 * k >= n) for (e = 0; e < n; e++) if (!(F[st[e]] & K_SIDE)) mark(st[e], K_SIDE), add++;
    }
    free(st), free(IN); return add;
}
int main(int c, char **v)
{
    if (c < 3) die("DIR THREADS"); const char *D = v[1]; NT = atoi(v[2]); if (NT < 1 || NT > 64) die("threads"); char p[1200]; snprintf(p, sizeof p, "%s/dim.txt", D); FILE *f = fopen(p, "r"); long long a, b; if (!f || fscanf(f, "%lld %lld %d", &a, &b, &recto) != 3) die(p); fclose(f); h = a, w = b; if (h * w >= UINT32_MAX) die("too many nodes");
    P = mapf(D, "xyz.i4", h * w * 12, 0), G = mapf(D, "g.u8", h * w, 0), F = mapf(D, "imp.u32", h * w * 4, 1), T = mapf(D, "turn.f4", h * w * 4, 1); tw = (w + 63) / 64; TH = mapf(D, "thick.f4", (h + 63) / 64 * tw * 8, 0); snprintf(p, sizeof p, "%s/core.f4", D); struct stat s; if (stat(p, &s)) die(p); ncore = s.st_size / 8; CORE = mapf(D, "core.f4", ncore * 8, 0); f64 t = now();
#define SAY(...) printf(__VA_ARGS__), printf(" [%.0f s]\n", now() - t), fflush(stdout)
    f64 nr = 0; for (i64 i = 0; i < h * w; i += 7) if (quadk(i / w, i % w)) { v3 n; const f64 l = quadn(i, &n); const v3 q = at(i); i64 z = (i64)q.x; z = z < 0 ? 0 : z >= ncore ? ncore - 1 : z; const f64 y = q.y - CORE[2 * z], x = q.z - CORE[2 * z + 1], r = hypot(y, x); if (l > 8 && r > 1) nr += (n.y * y + n.z * x) / r > 0 ? 1 : -1, ns_++; }
    out_ = nr > 0 ? 1 : -1; if (!recto) recto = -out_;   /* the written face looks to the core */
    N = room(h * w * 6); par(h, shape); par(h, zigu); par(w, zigv); SAY("SHAPE nodes %lld triangles %lld, squares torn over 64 voxels %lld", (long long)nnode, (long long)ntri, (long long)ntorn);
    A = room(h * w * 4), up = room(h * w * 4), of = room(h * w * 2); par(h, angle); const i64 bad = turns(), isl = islands(); par(h, setT); free(A), free(up), free(of); f64 du = 0; for (i64 i = 0; i < h * w; i += 7) if (kn(i) && i % w + 1 < w && kn(i + 1) && fabsf(T[i + 1] - T[i]) < .2f) du += T[i + 1] - T[i]; hand = du > 0 ? 1 : -1;
    SAY("TURNS steps against the count %lld, islands %lld, hand %d, du x dv looks %s, share %.3f", (long long)bad, (long long)isl, hand, out_ > 0 ? "outwards" : "to the core", fabs(nr) / (ns_ + 1));
    f64 m[3] = {0}; for (i64 i = 0; i < h * w; i++) if (kn(i)) for (int d = 0; d < 3; d++) { const f64 q = P[3 * i + d] / (f64)U; if (q > m[d]) m[d] = q; if (q < 0) mark(i, K_OUT); } f64 tm = 0; for (i64 i = 0; i < (h + 63) / 64 * tw; i++) tm = fmax(tm, TH[2 * i + 1]); MARG = sqrt(tm * tm + NOM * NOM) + 1; bz = (i64)(m[0] / BS) + 1, by = (i64)(m[1] / BS) + 1, bx = (i64)(m[2] / BS) + 1; first = room((bz * by * bx + 1) * 8), cnt = room(bz * by * bx * 8);
    snprintf(p, sizeof p, "%s/cuts.u32", D); cf = fopen(p, "wb"); dealall(0); par(bz * by * bx, block); fclose(cf); SAY("CUT pairs %lld, by the grades of both (worse first): 1-1 %lld 1-2 %lld 1-3 %lld 2-2 %lld 2-3 %lld 3-3 %lld", (long long)ncut, (long long)cutg[1][1], (long long)cutg[1][2], (long long)cutg[1][3], (long long)cutg[2][2], (long long)cutg[2][3], (long long)cutg[3][3]);
    dealall(1); par(bz * by * bx, near_); SAY("CLOSE nodes too close to another turn %lld, to the same turn %lld", (long long)nclose, (long long)ndouble); free(list), list = nullptr;
    np = (i64)(m[0] / ZSTEP) + 1; pf = room((np + 1) * 8), pc = room(np * 8); phase = 0; par(h, planes); for (i64 k = 0; k < np; k++) pf[k + 1] = pf[k] + pc[k]; pl = room(pf[np] * 4 + 4); memset((void *)pc, 0, np * 8); phase = 1; par(h, planes); snprintf(p, sizeof p, "%s/left.f4", D); lf = fopen(p, "wb"); par(np, plane); fclose(lf);
    const i64 more = mirrored(); SAY("ORDER crossings %lld, out of order %lld, wrong side %lld, places with turns left out %lld, nodes added as mirrored %lld", (long long)nhit, (long long)nrayf, (long long)nside, (long long)nleft, (long long)more); return 0;
}
