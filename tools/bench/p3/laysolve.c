/* laysolve.c: what laysheet.py, bridge.py and levels.py count by threads. First laysheet.py's two systems of equations, solved with levels (smoothed aggregation) and conjugate gradients, by threads. laysheet.py takes bin/laysolve.so if it is there, else it does the same with scipy
   (some ten times slower). Built as levvote.c is, against the C library Python has loaded:
     mcc -std=c23 -O2 -march=native -ffp-contract=off -fno-math-errno -nostdlib -shared -fPIC -o bin/laysolve.so tools/bench/p3/laysolve.c
   Two kinds, both on two numbers a point:
   - cx 0: the places. Two columns (along, up) with the same links w: sum_j w (x_i - x_j) + e x_i, e a column's own. Said in differences, so that 32 bits are enough: e is 1e-8 of the links' weight and would be lost beside it in a diagonal;
   - cx 1: the upright direction, a complex number: d_i x_i - sum_j W_ij x_j, W_ji = conj W_ij.
   The steps are done in 32 bits on what is still missing, which is then worked out anew in 64. The answer does not depend on the number of threads: sums are made by chunks of rows, and lots are numbered by their first point.
   Every function with a thread number t is called by all nt threads at once */
#include <stdint.h>
#include <stddef.h>
#include <stdatomic.h>
extern void *malloc(size_t), *realloc(void *, size_t);
extern void free(void *);
extern long syscall(long, ...);
#define LV 10
typedef struct {
    int64_t n, nc, tc;   /* rows; chunks of them; chunks of the next level's rows */
    uint32_t *p, *pp, *tp;   /* rows of the links, of P (what a point takes from the next level's lots) and of its transpose */
    int32_t *j, *pj, *tj;
    float *v, *pv, *tv, *e, *di;   /* e: cx 0 each column's own hold, cx 1 the diagonal (twice); di: the smoother's step over the diagonal */
    float *r, *a, *b, *z;
    double *d, *m, *x;   /* the diagonal without e; how many points a lot stands for; places. While the levels are made */
    int64_t *cut, *tcut;
    double rho;
} level;
typedef struct { int32_t *col; double *val; int64_t n, cap; } part;
typedef struct {
    int nt, cx, nl, steps;
    _Atomic int here, turn, asleep;
    _Atomic int64_t next;
    level L[LV];
    double h, weak, ev[2], om;
    int64_t lots, *cnt, most;
    double *sum[2];
    int32_t *lot;
    _Atomic uint32_t *par, *fill;
    uint64_t *key;
    float *q, *q2, *P, *Q, *Z, *R, *D;
    part *buf;
    struct { int64_t n; const int32_t *pr, *pc; const int64_t *lp, *up; const int32_t *lj, *uj; const double *lv, *uv, *ud; double *w; } lu[2];
    double left[2];
} solver;
/* --- threads --- */
static void meet(solver *s)   /* all wait for all; the counter of chunks starts again */
{
    const int g = atomic_load(&s->turn);
    if (atomic_fetch_add(&s->here, 1) + 1 == s->nt) {
        atomic_store(&s->here, 0), atomic_store(&s->next, 0), atomic_store(&s->turn, g + 1);
        if (atomic_load(&s->asleep)) syscall(202, &s->turn, 129, 1 << 30, nullptr, nullptr, 0);   /* futex wake */
        return;
    }
    for (int i = 0; i < 1500; i++) {
        if (atomic_load_explicit(&s->turn, memory_order_acquire) != g) return;
        __asm__ volatile("pause");
    }
    atomic_fetch_add(&s->asleep, 1);
    while (atomic_load(&s->turn) == g) syscall(202, &s->turn, 128, g, nullptr, nullptr, 0);   /* futex wait */
    atomic_fetch_sub(&s->asleep, 1);
}
#define EACH(NC) for (int64_t c; (c = atomic_fetch_add_explicit(&s->next, 1, memory_order_relaxed)) < (NC);)
#define ROWS(L) EACH((L)->nc) for (int64_t i = (L)->cut[c], end_ = (L)->cut[c + 1]; i < end_; i++)
static void add(const solver *s, int w, int64_t nc, int k, double *o) { for (int q = 0; q < k; q++) o[q] = 0; for (int64_t c = 0; c < nc; c++) for (int q = 0; q < k; q++) o[q] += s->sum[w][c * 4 + q]; }
static int64_t *cuts(const uint32_t *p, int64_t n, int64_t *nc)   /* rows in chunks of about the same work */
{
    const int64_t all = (int64_t)p[n] + 4 * n, k = all / 80000 + 1;
    int64_t *c = malloc((size_t)(k + 1) * 8), i = 0;
    for (int64_t q = 0; q < k; q++) { c[q] = i; while (i < n && (int64_t)p[i] + 4 * i < all / k * (q + 1)) i++; }
    c[k] = n, *nc = k;
    return c;
}
/* --- the links' sum --- */
static inline void about(const level *L, int cx, int64_t i, const float *x, float *y)
{
    const float a = x[2 * i], b = x[2 * i + 1], *v = L->v;
    const int32_t *J = L->j;
    float s = L->e[2 * i] * a, t = L->e[2 * i + 1] * b;
    const uint32_t end = L->p[i + 1];
    if (cx) for (uint32_t k = L->p[i]; k < end; k++) { const float *o = x + 2 * (int64_t)J[k], r = v[2 * (size_t)k], m = v[2 * (size_t)k + 1]; s -= r * o[0] - m * o[1], t -= r * o[1] + m * o[0]; }
    else for (uint32_t k = L->p[i]; k < end; k++) { const float *o = x + 2 * (int64_t)J[k], w = v[k]; s += w * (a - o[0]), t += w * (b - o[1]); }
    y[0] = s, y[1] = t;
}
/* --- making the levels --- */
static void sorted(uint32_t *p, int32_t *j, float *v, int two, int64_t i)   /* a row by its columns, the same whoever wrote first */
{
    for (size_t k = (size_t)p[i] + 1; k < p[i + 1]; k++) {
        const int32_t J = j[k];
        const float a = v[k << two], b = two ? v[2 * k + 1] : 0;
        size_t q = k;
        for (; q > p[i] && (j[q - 1] > J || (j[q - 1] == J && v[(q - 1) << two] > a)); q--) { j[q] = j[q - 1], v[q << two] = v[(q - 1) << two]; if (two) v[2 * q + 1] = v[2 * q - 1]; }
        j[q] = J, v[q << two] = a;
        if (two) v[2 * q + 1] = b;
    }
}
static uint32_t root(_Atomic uint32_t *P, uint32_t i)
{
    for (;;) {
        uint32_t p = atomic_load_explicit(P + i, memory_order_relaxed);
        if (p == i) return i;
        const uint32_t g = atomic_load_explicit(P + p, memory_order_relaxed);
        if (g != p) atomic_compare_exchange_weak(P + i, &p, g);
        i = g;
    }
}
static void unite(_Atomic uint32_t *P, uint32_t a, uint32_t b)   /* the smaller number stays: a lot's root is its first point */
{
    for (;;) {
        a = root(P, a), b = root(P, b);
        if (a == b) return;
        if (a < b) { const uint32_t q = a; a = b, b = q; }
        uint32_t was = a;
        if (atomic_compare_exchange_strong(P + a, &was, b)) return;
    }
}
typedef struct { int32_t *slot, *col, *at; double *val; int64_t cap, n; } lots;   /* one row being summed: cap places, half of them filled at most */
static void lots_new(lots *A, int64_t cap) { A->cap = cap, A->n = 0, A->slot = malloc((size_t)cap * 4), A->col = malloc((size_t)cap * 2), A->at = malloc((size_t)cap * 2), A->val = malloc((size_t)cap * 8); for (int64_t i = 0; i < cap; i++) A->slot[i] = -1; }
static void lots_free(lots *A) { free(A->slot), free(A->col), free(A->at), free(A->val); }
static double *of(lots *A, int32_t col)
{
    uint32_t h = (uint32_t)col * 0x9e3779b1u;
    h = (h ^ h >> 15) & (uint32_t)(A->cap - 1);
    for (; A->slot[h] >= 0; h = (h + 1) & (uint32_t)(A->cap - 1)) if (A->col[A->slot[h]] == col) return A->val + 2 * A->slot[h];
    if (2 * (A->n + 1) > A->cap) {
        lots B;
        lots_new(&B, 2 * A->cap);
        for (int64_t i = 0; i < A->n; i++) { double *q = of(&B, A->col[i]); q[0] = A->val[2 * i], q[1] = A->val[2 * i + 1]; }
        lots_free(A), *A = B;
        return of(A, col);
    }
    A->slot[h] = (int32_t)A->n, A->col[A->n] = col, A->at[A->n] = (int32_t)h;
    double *q = A->val + 2 * A->n++;
    q[0] = q[1] = 0;
    return q;
}
static void lots_clear(lots *A) { for (int64_t i = 0; i < A->n; i++) A->slot[A->at[i]] = -1; A->n = 0; }
static void put(part *B, int32_t col, double a, double b)
{
    if (B->n == B->cap) B->cap = B->cap ? 2 * B->cap : 4096, B->col = realloc(B->col, (size_t)B->cap * 4), B->val = realloc(B->val, (size_t)B->cap * 16);
    B->col[B->n] = col, B->val[2 * B->n] = a, B->val[2 * B->n + 1] = b, B->n++;
}
static void gather(solver *s, int t, int64_t n, int64_t nc, const int64_t *cut, uint32_t *p, int32_t **j, float **v)   /* the chunks' rows put together: p holds each row's length at i + 1 */
{
    if (t == 0) { p[0] = 0; for (int64_t i = 0; i < n; i++) p[i + 1] += p[i]; *j = malloc((size_t)p[n] * 4 + 64), *v = malloc(((size_t)p[n] * 4 << s->cx) + 64); }
    meet(s);
    EACH(nc) {
        part *B = s->buf + c;
        const size_t o = p[cut[c]];
        for (size_t k = 0; k < (size_t)B->n; k++) { (*j)[o + k] = B->col[k]; if (s->cx) (*v)[2 * (o + k)] = (float)B->val[2 * k], (*v)[2 * (o + k) + 1] = (float)B->val[2 * k + 1]; else (*v)[o + k] = (float)B->val[2 * k]; }
        free(B->col), free(B->val), *B = (part){};
    }
    meet(s);
}
static void room(solver *s, int64_t nc)
{
    if (nc <= s->most) return;
    free(s->sum[0]), free(s->sum[1]), free(s->cnt), free(s->buf);
    s->most = nc, s->sum[0] = malloc((size_t)nc * 32), s->sum[1] = malloc((size_t)nc * 32), s->cnt = malloc((size_t)nc * 8), s->buf = malloc((size_t)nc * sizeof(part));
    for (int64_t i = 0; i < nc; i++) s->buf[i] = (part){};
}
#define GET(A, I) atomic_load_explicit((A) + (I), memory_order_relaxed)
#define SET(A, I, V) atomic_store_explicit((A) + (I), (V), memory_order_relaxed)
#define ONE(A, I) atomic_fetch_add_explicit((A) + (I), 1, memory_order_relaxed)
static uint32_t begins(solver *s, int64_t n, uint32_t *p)   /* counts to where each row begins; fill: where the next of a row goes */
{
    uint32_t o = 0;
    for (int64_t i = 0; i <= n; i++) { const uint32_t k = i < n ? GET(s->fill, i) : 0; p[i] = o, SET(s->fill, i, o), o += k; }
    return o;
}
/* the first level from the links a - b: w (cx 1: two numbers, what a's row says of b) */
void links(solver *s, int t, int64_t ne, const int32_t *a, const int32_t *b, const float *w)
{
    level *L = s->L;
    const int64_t n = L->n, nk = ne / 65536 + 1, ni = n / 65536 + 1;
    const int cx = s->cx;
    if (t == 0) s->fill = malloc((size_t)(n + 1) * 4), L->p = malloc((size_t)(n + 1) * 4), L->j = malloc((size_t)ne * 8 + 64), L->v = malloc(((size_t)ne * 8 << cx) + 64), room(s, ni > nk ? ni : nk);
    meet(s);
    EACH(ni) for (int64_t i = c * 65536; i < (c + 1) * 65536 && i <= n; i++) SET(s->fill, i, 0);
    meet(s);
    EACH(nk) for (int64_t k = c * 65536; k < (c + 1) * 65536 && k < ne; k++) ONE(s->fill, a[k]), ONE(s->fill, b[k]);
    meet(s);
    if (t == 0) begins(s, n, L->p);
    meet(s);
    EACH(nk) for (int64_t k = c * 65536; k < (c + 1) * 65536 && k < ne; k++) {
        const size_t x = ONE(s->fill, a[k]), y = ONE(s->fill, b[k]);
        L->j[x] = b[k], L->j[y] = a[k];
        if (cx) L->v[2 * x] = L->v[2 * y] = w[2 * k], L->v[2 * x + 1] = w[2 * k + 1], L->v[2 * y + 1] = -w[2 * k + 1];
        else L->v[x] = L->v[y] = w[k];
    }
    meet(s);
    if (t == 0) free((void *)s->fill), L->cut = cuts(L->p, n, &L->nc), room(s, L->nc);
    meet(s);
    ROWS(L) {
        sorted(L->p, L->j, L->v, cx, i);
        if (!cx) { double d = 0; for (uint32_t k = L->p[i]; k < L->p[i + 1]; k++) d += (double)L->v[k]; L->d[i] = __builtin_fmax(d, 1e-9), L->m[i] = 1; }
    }
    meet(s);
}
static double noise(uint64_t i) { i = (i + 1) * 0x9e3779b97f4a7c15u, i = (i ^ i >> 30) * 0xbf58476d1ce4e5b9u, i = (i ^ i >> 27) * 0x94d049bb133111ebu; return (double)((i ^ i >> 31) >> 11) * 0x1p-52 - 1; }
static void ends(solver *s, int t, level *L)   /* what the steps need of a level beside its links */
{
    const size_t n = (size_t)L->n * 8 + 64;
    if (t == 0) L->e = malloc(n), L->di = malloc(n), L->r = malloc(n), L->a = malloc(n), L->b = malloc(n), L->z = malloc(n);
    meet(s);
    ROWS(L) for (int q = 0; q < 2; q++) {
        const double e = s->cx ? L->d[i] : s->ev[q] * L->m[i];
        L->e[2 * i + q] = (float)e, L->di[2 * i + q] = (float)(1 / (s->cx ? e : L->d[i] + e)), L->r[2 * i + q] = L->a[2 * i + q] = L->b[2 * i + q] = L->z[2 * i + q] = 0;
    }
    meet(s);
}
/* points gathered to lots by cubes where they hang together; then P = (1 - om / d A) of each lot's own constant (cx 1: turned point by point), and the next level Pt A P */
static int coarser(solver *s, int t, level *L)
{
    const int64_t n = L->n;
    const int cx = s->cx;
    double S[4];
    for (;;) {
        if (n <= 12000 || s->nl > 8 || s->h >= 1e7) return 0;
        ROWS(L) { uint64_t k = 0; for (int q = 0; q < 3; q++) { const double f = L->x[3 * i + q] / s->h + 1048576; k = k << 21 | ((uint64_t)f & 0x1fffff); } s->key[i] = k, SET(s->par, i, (uint32_t)i); }
        meet(s);
        ROWS(L) for (size_t k = L->p[i]; k < L->p[i + 1]; k++) {
            const int32_t j = L->j[k];
            if (j >= i || s->key[j] != s->key[i]) continue;
            const double w = s->weak * s->weak * L->d[i] * L->d[j], v = (double)L->v[k << cx], u = cx ? (double)L->v[2 * k + 1] : 0;
            if (cx ? v * v + u * u > w : v > 0 && v * v > w) unite(s->par, (uint32_t)i, (uint32_t)j);
        }
        meet(s);
        EACH(L->nc) { int64_t k = 0; for (int64_t i = L->cut[c]; i < L->cut[c + 1]; i++) { const uint32_t r = root(s->par, (uint32_t)i); k += r == (uint32_t)i, s->lot[i] = (int32_t)r; } s->cnt[c] = k; }
        meet(s);
        if (t == 0) { int64_t k = 0; for (int64_t c = 0; c < L->nc; c++) { const int64_t q = s->cnt[c]; s->cnt[c] = k, k += q; } s->lots = k; }
        meet(s);
        EACH(L->nc) { int64_t k = s->cnt[c]; for (int64_t i = L->cut[c]; i < L->cut[c + 1]; i++) if (s->lot[i] == i) SET(s->par, i, (uint32_t)k++); }
        meet(s);
        ROWS(L) s->lot[i] = (int32_t)GET(s->par, s->lot[i]);   /* a root's par is its lot's number now */
        meet(s);
        const int few = (double)s->lots > .4 * (double)n;   /* under this a level is worth its cost: at .8 PHerc0268's sixth kept 12706 of 17970 rows, with rows so long that the next Pt A P was not done in two hours */
        meet(s);
        if (t == 0) { s->weak /= 2; if (few) s->h *= 2; }
        meet(s);
        if (!few) break;
    }
    const int64_t nk = s->lots;
    const int32_t *lot = s->lot;
    if (cx) {   /* each lot settles among itself: one turn for its points */
        ROWS(L) s->q[2 * i] = 1, s->q[2 * i + 1] = 0;
        meet(s);
        for (int r = 0; r < 20; r++) {
            const float *q = r & 1 ? s->q2 : s->q;
            float *o = r & 1 ? s->q : s->q2;
            ROWS(L) {
                double a = .05 * L->d[i] * (double)q[2 * i], b = .05 * L->d[i] * (double)q[2 * i + 1];
                for (size_t k = L->p[i]; k < L->p[i + 1]; k++) { const int64_t j = L->j[k]; if (lot[j] != lot[i]) continue; const double x = (double)L->v[2 * k], y = (double)L->v[2 * k + 1], u = (double)q[2 * j], w = (double)q[2 * j + 1]; a += x * u - y * w, b += x * w + y * u; }
                const double g = 1 / __builtin_fmax(__builtin_sqrt(a * a + b * b), 1e-300);
                o[2 * i] = (float)(a * g), o[2 * i + 1] = (float)(b * g);
            }
            meet(s);
        }
    }
    /* the largest step the smoother may take. L->a, L->b hold the trial */
    ROWS(L) L->a[2 * i] = (float)noise((uint64_t)(2 * i)), L->a[2 * i + 1] = cx ? (float)noise((uint64_t)(2 * i + 1)) : 0;
    meet(s);
    double rho = 1;
    for (int r = 0; r < 12; r++) {
        const float *x = r & 1 ? L->b : L->a, g = (float)(1 / rho);
        float *y = r & 1 ? L->a : L->b;
        double *sum = s->sum[r & 1];
        EACH(L->nc) {
            double q = 0;
            for (int64_t i = L->cut[c]; i < L->cut[c + 1]; i++) {
                float o[2];
                about(L, cx, i, x, o);
                for (int k = 0; k < 2; k++) { y[2 * i + k] = o[k] * L->di[2 * i + k] * g; q += (double)y[2 * i + k] * (double)y[2 * i + k]; }
            }
            sum[4 * c] = q;
        }
        meet(s), add(s, r & 1, L->nc, 1, S), rho = __builtin_sqrt(S[0]);
    }
    const double om = 1.25 / (1.05 * rho);
    meet(s);
    if (t == 0) { L->rho = rho; L->pp = malloc((size_t)(n + 1) * 4), L->tp = malloc((size_t)(nk + 1) * 4), s->fill = malloc((size_t)(nk + 1) * 4); for (int64_t i = 0; i <= nk; i++) SET(s->fill, i, 0); }
    meet(s);
    ROWS(L) L->di[2 * i] *= (float)om, L->di[2 * i + 1] *= (float)om;
    meet(s);
    lots A;
    lots_new(&A, 256);
    EACH(L->nc) for (int64_t i = L->cut[c]; i < L->cut[c + 1]; i++) {
        lots_clear(&A);
        const double f = om / L->d[i];
        double *o = of(&A, lot[i]), away = 0;
        if (cx) o[0] = (1 - om) * (double)s->q[2 * i], o[1] = (1 - om) * (double)s->q[2 * i + 1];
        for (size_t k = L->p[i]; k < L->p[i + 1]; k++) {
            const int64_t j = L->j[k];
            if (cx) { const double x = (double)L->v[2 * k] * f, y = (double)L->v[2 * k + 1] * f, u = (double)s->q[2 * j], w = (double)s->q[2 * j + 1]; o = of(&A, lot[j]), o[0] += x * u - y * w, o[1] += x * w + y * u; }
            else if (lot[j] != lot[i]) { const double x = (double)L->v[k] * f; away += x, of(&A, lot[j])[0] += x; }
        }
        if (!cx) of(&A, lot[i])[0] = 1 - away;
        for (int64_t k = 0; k < A.n; k++) put(s->buf + c, A.col[k], A.val[2 * k], A.val[2 * k + 1]), ONE(s->fill, A.col[k]);
        L->pp[i + 1] = (uint32_t)A.n;
    }
    meet(s);
    gather(s, t, n, L->nc, L->cut, L->pp, &L->pj, &L->pv);
    if (t == 0) { const size_t o = begins(s, nk, L->tp); L->tj = malloc(o * 4 + 64), L->tv = malloc((o * 4 << cx) + 64); }
    meet(s);
    ROWS(L) for (size_t k = L->pp[i]; k < L->pp[i + 1]; k++) { const size_t o = ONE(s->fill, L->pj[k]); L->tj[o] = (int32_t)i; if (cx) L->tv[2 * o] = L->pv[2 * k], L->tv[2 * o + 1] = -L->pv[2 * k + 1]; else L->tv[o] = L->pv[k]; }
    meet(s);
    level *N = L + 1;
    if (t == 0) { free((void *)s->fill); L->tcut = cuts(L->tp, nk, &L->tc), room(s, L->tc); N->n = nk, N->p = malloc((size_t)(nk + 1) * 4), N->d = malloc((size_t)nk * 8), N->m = malloc((size_t)nk * 8), N->x = malloc((size_t)nk * 24); }
    meet(s);
    EACH(L->tc) for (int64_t K = L->tcut[c]; K < L->tcut[c + 1]; K++) {
        sorted(L->tp, L->tj, L->tv, cx, K), lots_clear(&A);
        double m = 0, x[3] = {}, k1 = 0;
        for (size_t q = L->tp[K]; q < L->tp[K + 1]; q++) {
            const int64_t i = L->tj[q];
            const double a = (double)L->tv[q << cx], b = cx ? (double)L->tv[2 * q + 1] : 0;   /* conj P_iK */
            if (!cx) m += a * L->m[i];
            if (lot[i] == K) { k1++; for (int g = 0; g < 3; g++) x[g] += L->x[3 * i + g]; }
            for (size_t k = L->p[i]; k <= L->p[i + 1]; k++) {   /* the last: the diagonal */
                const int own = k == L->p[i + 1];
                const int64_t j = own ? i : L->j[k];
                double u, w = 0;
                if (own) u = L->d[i] * a, w = L->d[i] * b;
                else if (cx) { const double r = (double)L->v[2 * k], g = (double)L->v[2 * k + 1]; u = -(a * r - b * g), w = -(a * g + b * r); }
                else u = -a * (double)L->v[k];
                for (size_t z = L->pp[j]; z < L->pp[j + 1]; z++) {
                    double *o = of(&A, L->pj[z]);
                    if (cx) { const double r = (double)L->pv[2 * z], g = (double)L->pv[2 * z + 1]; o[0] += u * r - w * g, o[1] += u * g + w * r; }
                    else o[0] += u * (double)L->pv[z];
                }
            }
        }
        double d = 0;
        uint32_t len = 0;
        for (int64_t k = 0; k < A.n; k++) {
            if (A.col[k] == K) { if (cx) d = A.val[2 * k]; continue; }
            if (!cx) d -= A.val[2 * k];
            put(s->buf + c, A.col[k], -A.val[2 * k], -A.val[2 * k + 1]), len++;
        }
        N->p[K + 1] = len, N->d[K] = cx ? d : __builtin_fmax(d, 1e-9), N->m[K] = m;
        for (int g = 0; g < 3; g++) N->x[3 * K + g] = x[g] / __builtin_fmax(k1, 1);
    }
    meet(s);
    lots_free(&A);
    gather(s, t, nk, L->tc, L->tcut, N->p, &N->j, &N->v);
    if (t == 0) N->cut = cuts(N->p, nk, &N->nc), room(s, N->nc), s->h *= 3, s->nl++;
    meet(s);
    ends(s, t, N);
    return 1;
}
/* what hangs together: n points, ne links; each one's part in o, the parts numbered by their first points, as scipy's connected_components does. One thread */
int64_t hang(int64_t n, int64_t ne, const int64_t *a, const int64_t *b, int32_t *o)
{
    for (int64_t i = 0; i < n; i++) o[i] = (int32_t)i;
    for (int64_t k = 0; k < ne; k++) {
        int32_t x = (int32_t)a[k], y = (int32_t)b[k];
        while (o[x] != x) x = o[x] = o[o[x]];
        while (o[y] != y) y = o[y] = o[o[y]];
        if (x < y) o[y] = x; else o[x] = y;
    }
    int32_t m = 0;
    for (int64_t i = 0; i < n; i++) o[i] = o[i] == i ? m++ : o[o[i]];   /* a root comes before its points, and has its number by then */
    return m;
}
/* n points at x; e: what holds each column (cx 0), d: the diagonal (cx 1) */
solver *begin(int nt, int cx, int64_t n, const double *x, const double *e, const double *d)
{
    solver *s = malloc(sizeof *s);
    *s = (solver){.nt = nt, .cx = cx, .nl = 1, .h = 48, .weak = .05};
    level *L = s->L;
    L->n = n, L->x = malloc((size_t)n * 24), L->d = malloc((size_t)n * 8), L->m = malloc((size_t)n * 8);
    for (int64_t i = 0; i < 3 * n; i++) L->x[i] = x[i];
    if (cx) for (int64_t i = 0; i < n; i++) L->d[i] = d[i];
    else s->ev[0] = e[0], s->ev[1] = e[1];
    s->lot = malloc((size_t)n * 4), s->par = malloc((size_t)n * 4), s->key = malloc((size_t)n * 8), s->q = malloc((size_t)n * 8), s->q2 = malloc((size_t)n * 8);
    return s;
}
void levels(solver *s, int t)
{
    ends(s, t, s->L);
    for (level *L = s->L; coarser(s, t, L); L++);
    if (t == 0) {
        for (int l = 0; l < s->nl; l++) { level *L = s->L + l; free(L->x), free(L->m), L->x = L->m = nullptr; if (l + 1 < s->nl) free(L->d), L->d = nullptr; }
        free(s->lot), free((void *)s->par), free(s->key), free(s->q2);
        const size_t n = (size_t)s->L->n * 8 + 64;
        s->P = malloc(n), s->Q = malloc(n), s->Z = malloc(n), s->R = malloc(n), s->D = malloc(n), free(s->q);
    }
    meet(s);
}
int64_t last(solver *s, uint32_t **p, int32_t **j, float **v, double **d, float **e) { level *L = s->L + s->nl - 1; *p = L->p, *j = L->j, *v = L->v, *d = L->d, *e = L->e; return L->n; }
int64_t told(solver *s, int l, double *o) { level *L = s->L + l; if (l >= s->nl) return 0; o[0] = L->rho, o[1] = L->p[L->n]; return L->n; }
/* the last level's factors: rows below and above the diagonal, ud 1 / the diagonal, pr pc the orders. cx 1: complex numbers, column 0 only */
void factors(solver *s, int q, int64_t n, const int32_t *pr, const int32_t *pc, const int64_t *lp, const int32_t *lj, const double *lv, const int64_t *up, const int32_t *uj, const double *uv, const double *ud)
{
    s->lu[q].n = n, s->lu[q].pr = pr, s->lu[q].pc = pc, s->lu[q].lp = lp, s->lu[q].lj = lj, s->lu[q].lv = lv, s->lu[q].up = up, s->lu[q].uj = uj, s->lu[q].uv = uv, s->lu[q].ud = ud, s->lu[q].w = malloc((size_t)n * 16);
}
static void straight(solver *s, int q, const float *r, float *z)
{
    const int64_t n = s->lu[q].n;
    const int32_t *pr = s->lu[q].pr, *pc = s->lu[q].pc, *lj = s->lu[q].lj, *uj = s->lu[q].uj;
    const int64_t *lp = s->lu[q].lp, *up = s->lu[q].up;
    const double *lv = s->lu[q].lv, *uv = s->lu[q].uv, *ud = s->lu[q].ud;
    double *w = s->lu[q].w;
    if (!s->cx) {
        for (int64_t i = 0; i < n; i++) w[pr[i]] = (double)r[2 * i + q];
        for (int64_t i = 0; i < n; i++) { double a = w[i]; for (int64_t k = lp[i]; k < lp[i + 1]; k++) a -= lv[k] * w[lj[k]]; w[i] = a; }
        for (int64_t i = n; i-- > 0;) { double a = w[i]; for (int64_t k = up[i]; k < up[i + 1]; k++) a -= uv[k] * w[uj[k]]; w[i] = a * ud[i]; }
        for (int64_t i = 0; i < n; i++) z[2 * i + q] = (float)w[pc[i]];
        return;
    }
    for (int64_t i = 0; i < n; i++) w[2 * pr[i]] = (double)r[2 * i], w[2 * pr[i] + 1] = (double)r[2 * i + 1];
    for (int64_t i = 0; i < n; i++) {
        double a = w[2 * i], b = w[2 * i + 1];
        for (int64_t k = lp[i]; k < lp[i + 1]; k++) { const double *o = w + 2 * lj[k], x = lv[2 * k], y = lv[2 * k + 1]; a -= x * o[0] - y * o[1], b -= x * o[1] + y * o[0]; }
        w[2 * i] = a, w[2 * i + 1] = b;
    }
    for (int64_t i = n; i-- > 0;) {
        double a = w[2 * i], b = w[2 * i + 1];
        for (int64_t k = up[i]; k < up[i + 1]; k++) { const double *o = w + 2 * uj[k], x = uv[2 * k], y = uv[2 * k + 1]; a -= x * o[0] - y * o[1], b -= x * o[1] + y * o[0]; }
        w[2 * i] = a * ud[2 * i] - b * ud[2 * i + 1], w[2 * i + 1] = a * ud[2 * i + 1] + b * ud[2 * i];
    }
    for (int64_t i = 0; i < n; i++) z[2 * i] = (float)w[2 * pc[i]], z[2 * i + 1] = (float)w[2 * pc[i] + 1];
}
/* --- the steps --- */
static void cycle(solver *s, int t, int l, const float *r, float *z)   /* z about what solves level l for r */
{
    level *L = s->L + l;
    const int cx = s->cx;
    float *a = L->a, *b = L->b;
    const float *di = L->di;
    if (l == s->nl - 1) {
        if (!s->lu[0].n) { ROWS(L) z[2 * i] = r[2 * i] * di[2 * i], z[2 * i + 1] = r[2 * i + 1] * di[2 * i + 1]; }
        else EACH(cx ? 1 : 2) straight(s, (int)c, r, z);
        meet(s);
        return;
    }
    float o[2];
    ROWS(L) a[2 * i] = di[2 * i] * r[2 * i], a[2 * i + 1] = di[2 * i + 1] * r[2 * i + 1];
    meet(s);
    ROWS(L) about(L, cx, i, a, o), b[2 * i] = a[2 * i] + di[2 * i] * (r[2 * i] - o[0]), b[2 * i + 1] = a[2 * i + 1] + di[2 * i + 1] * (r[2 * i + 1] - o[1]);
    meet(s);
    ROWS(L) about(L, cx, i, b, o), a[2 * i] = r[2 * i] - o[0], a[2 * i + 1] = r[2 * i + 1] - o[1];
    meet(s);
    level *N = L + 1;
    EACH(L->tc) for (int64_t i = L->tcut[c]; i < L->tcut[c + 1]; i++) {
        float x = 0, y = 0;
        if (cx) for (size_t k = L->tp[i]; k < L->tp[i + 1]; k++) { const float *q = a + 2 * (int64_t)L->tj[k], u = L->tv[2 * k], w = L->tv[2 * k + 1]; x += u * q[0] - w * q[1], y += u * q[1] + w * q[0]; }
        else for (size_t k = L->tp[i]; k < L->tp[i + 1]; k++) { const float *q = a + 2 * (int64_t)L->tj[k], u = L->tv[k]; x += u * q[0], y += u * q[1]; }
        N->r[2 * i] = x, N->r[2 * i + 1] = y;
    }
    meet(s);
    cycle(s, t, l + 1, N->r, N->z);
    ROWS(L) {
        float x = b[2 * i], y = b[2 * i + 1];
        if (cx) for (size_t k = L->pp[i]; k < L->pp[i + 1]; k++) { const float *q = N->z + 2 * (int64_t)L->pj[k], u = L->pv[2 * k], w = L->pv[2 * k + 1]; x += u * q[0] - w * q[1], y += u * q[1] + w * q[0]; }
        else for (size_t k = L->pp[i]; k < L->pp[i + 1]; k++) { const float *q = N->z + 2 * (int64_t)L->pj[k], u = L->pv[k]; x += u * q[0], y += u * q[1]; }
        b[2 * i] = x, b[2 * i + 1] = y;
    }
    meet(s);
    ROWS(L) about(L, cx, i, b, o), a[2 * i] = b[2 * i] + di[2 * i] * (r[2 * i] - o[0]), a[2 * i + 1] = b[2 * i + 1] + di[2 * i + 1] * (r[2 * i + 1] - o[1]);
    meet(s);
    ROWS(L) about(L, cx, i, a, o), z[2 * i] = a[2 * i] + di[2 * i] * (r[2 * i] - o[0]), z[2 * i + 1] = a[2 * i + 1] + di[2 * i + 1] * (r[2 * i + 1] - o[1]);
    meet(s);
}
#define BOTH(S) if (cx) (S)[0] += (S)[1], (S)[1] = (S)[0]   /* a complex number has one length */
/* X so that what is left is under tol of B, in at most its steps. steps() tells */
void solve(solver *s, int t, const double *B, double *X, double tol, int its)
{
    level *L = s->L;
    const int cx = s->cx;
    float *P = s->P, *Q = s->Q, *Z = s->Z, *R = s->R, *D = s->D;
    double S[4], b0[2] = {}, l0[2] = {};
    int n = 0, w = 0;
    for (int again = 0; again < 6; again++) {
        EACH(L->nc) {
            double q[4] = {};
            for (int64_t i = L->cut[c]; i < L->cut[c + 1]; i++) {
                const double a = X[2 * i], b = X[2 * i + 1];
                double u = (double)L->e[2 * i] * a, v = (double)L->e[2 * i + 1] * b;
                for (size_t k = L->p[i]; k < L->p[i + 1]; k++) {
                    const double *o = X + 2 * (int64_t)L->j[k];
                    if (cx) { const double r = (double)L->v[2 * k], m = (double)L->v[2 * k + 1]; u -= r * o[0] - m * o[1], v -= r * o[1] + m * o[0]; }
                    else { const double f = (double)L->v[k]; u += f * (a - o[0]), v += f * (b - o[1]); }
                }
                u = B[2 * i] - u, v = B[2 * i + 1] - v;
                R[2 * i] = (float)u, R[2 * i + 1] = (float)v, P[2 * i] = P[2 * i + 1] = Q[2 * i] = Q[2 * i + 1] = D[2 * i] = D[2 * i + 1] = 0;
                q[0] += u * u, q[1] += v * v, q[2] += B[2 * i] * B[2 * i], q[3] += B[2 * i + 1] * B[2 * i + 1];
            }
            for (int k = 0; k < 4; k++) s->sum[w][4 * c + k] = q[k];
        }
        meet(s), add(s, w, L->nc, 4, S), w ^= 1;
        BOTH(S);
        BOTH(S + 2);
        for (int k = 0; k < 2; k++) b0[k] = __builtin_fmax(__builtin_sqrt(S[2 + k]), 1e-30), l0[k] = __builtin_sqrt(S[k]) / b0[k];
        if ((l0[0] < tol && l0[1] < tol) || n >= its) break;
        double rz[2] = {1, 1}, al[2] = {};
        int on[2] = {l0[0] >= tol, l0[1] >= tol};
        while (n < its) {
            cycle(s, t, 0, R, Z);
            EACH(L->nc) {
                double q[4] = {};
                for (int64_t i = L->cut[c]; i < L->cut[c + 1]; i++) for (int k = 0; k < 2; k++) q[k] += (double)R[2 * i + k] * (double)Z[2 * i + k], q[2 + k] += (double)Q[2 * i + k] * (double)Z[2 * i + k];
                for (int k = 0; k < 4; k++) s->sum[w][4 * c + k] = q[k];
            }
            meet(s), add(s, w, L->nc, 4, S), w ^= 1;
            BOTH(S);
            BOTH(S + 2);
            const float be[2] = {(float)(-al[0] * S[2] / rz[0]), (float)(-al[1] * S[3] / rz[1])};
            rz[0] = __builtin_fmax(S[0], 1e-300), rz[1] = __builtin_fmax(S[1], 1e-300);
            ROWS(L) P[2 * i] = Z[2 * i] + be[0] * P[2 * i], P[2 * i + 1] = Z[2 * i + 1] + be[1] * P[2 * i + 1];
            meet(s);
            EACH(L->nc) {
                double q[2] = {};
                for (int64_t i = L->cut[c]; i < L->cut[c + 1]; i++) { about(L, cx, i, P, Q + 2 * i); for (int k = 0; k < 2; k++) q[k] += (double)P[2 * i + k] * (double)Q[2 * i + k]; }
                s->sum[w][4 * c] = q[0], s->sum[w][4 * c + 1] = q[1];
            }
            meet(s), add(s, w, L->nc, 2, S), w ^= 1;
            BOTH(S);
            for (int k = 0; k < 2; k++) al[k] = on[k] ? rz[k] / __builtin_fmax(S[k], 1e-300) : 0;
            const float f[2] = {(float)al[0], (float)al[1]};
            EACH(L->nc) {
                double q[2] = {};
                for (int64_t i = L->cut[c]; i < L->cut[c + 1]; i++) for (int k = 0; k < 2; k++) { D[2 * i + k] += f[k] * P[2 * i + k]; const float r = R[2 * i + k] - f[k] * Q[2 * i + k]; R[2 * i + k] = r, q[k] += (double)r * (double)r; }
                s->sum[w][4 * c] = q[0], s->sum[w][4 * c + 1] = q[1];
            }
            meet(s), add(s, w, L->nc, 2, S), w ^= 1;
            BOTH(S);
            n++;
            for (int k = 0; k < 2; k++) if (__builtin_sqrt(S[k]) < .9 * tol * b0[k]) on[k] = 0;
            if (!on[0] && !on[1]) break;
        }
        ROWS(L) X[2 * i] += (double)D[2 * i], X[2 * i + 1] += (double)D[2 * i + 1];
        meet(s);
    }
    if (t == 0) s->steps = n, s->left[0] = l0[0], s->left[1] = l0[1];
    meet(s);
}
/* what the places are asked: along each link its length as its two ends' directions E (2 x 3 a point) see it, and H, held with each column's own e */
void ask(solver *s, int t, const double *x, const double *E, const double *H, double *B)
{
    const level *L = s->L;
    ROWS(L) {
        const double *A = E + 6 * i;
        double u = 0, v = 0;
        for (size_t k = L->p[i]; k < L->p[i + 1]; k++) {
            const int64_t j = L->j[k];
            const double *C = E + 6 * j, w = .5 * (double)L->v[k], d[3] = {x[3 * j] - x[3 * i], x[3 * j + 1] - x[3 * i + 1], x[3 * j + 2] - x[3 * i + 2]};
            u += w * ((A[0] + C[0]) * d[0] + (A[1] + C[1]) * d[1] + (A[2] + C[2]) * d[2]), v += w * ((A[3] + C[3]) * d[0] + (A[4] + C[4]) * d[1] + (A[5] + C[5]) * d[2]);
        }
        B[2 * i] = s->ev[0] * H[2 * i] - u, B[2 * i + 1] = s->ev[1] * H[2 * i + 1] - v;
    }
    meet(s);
}
/* far: how many links are off their own length and direction by 2e-5 of it, 4e-5, .. (nf counts, zero at first). And new directions, if N is given: each point's own turned so that its links in space go best with those in the plane
   (X), in the sheet's own plane (normal n), held to E0 with hold of its links' weight */
void turns(solver *s, int t, const double *x, const double *n, const double *E, const double *X, const double *E0, double hold, double *N, _Atomic int64_t *far, int64_t nf)
{
    const level *L = s->L;
    int64_t *own = malloc((size_t)nf * 8);
    for (int64_t i = 0; i < nf; i++) own[i] = 0;
    ROWS(L) {
        const double *A = E + 6 * i;
        double M[6] = {}, c1 = 0;
        for (size_t k = L->p[i]; k < L->p[i + 1]; k++) {
            const int64_t j = L->j[k];
            const double *C = E + 6 * j, w = (double)L->v[k], d[3] = {x[3 * j] - x[3 * i], x[3 * j + 1] - x[3 * i + 1], x[3 * j + 2] - x[3 * i + 2]}, d2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2], U[2] = {X[2 * j] - X[2 * i], X[2 * j + 1] - X[2 * i + 1]};
            if (j > i) {
                const double g = U[0] - .5 * ((A[0] + C[0]) * d[0] + (A[1] + C[1]) * d[1] + (A[2] + C[2]) * d[2]), h = U[1] - .5 * ((A[3] + C[3]) * d[0] + (A[4] + C[4]) * d[1] + (A[5] + C[5]) * d[2]);
                const double q = __builtin_sqrt((g * g + h * h) / __builtin_fmax(d2, 1)) * 5e4;
                own[q < (double)(nf - 1) ? (int64_t)q : nf - 1]++;
            }
            const double f = w / __builtin_fmax(d2, 1);
            c1 += w;
            for (int q = 0; q < 6; q++) M[q] += f * U[q / 3] * d[q % 3];
        }
        if (!N) continue;
        const double *o = n + 3 * i;
        for (int q = 0; q < 6; q++) M[q] += hold * (c1 * .5) * E0[6 * i + q];
        for (int r = 0; r < 6; r += 3) { const double q = M[r] * o[0] + M[r + 1] * o[1] + M[r + 2] * o[2]; for (int g = 0; g < 3; g++) M[r + g] -= q * o[g]; }
        const double *v = M + 3, g[3] = {M[0] + (v[1] * o[2] - v[2] * o[1]), M[1] + (v[2] * o[0] - v[0] * o[2]), M[2] + (v[0] * o[1] - v[1] * o[0])}, l = 1 / __builtin_fmax(__builtin_sqrt(g[0] * g[0] + g[1] * g[1] + g[2] * g[2]), 1e-9);
        double *u = N + 6 * i;
        u[0] = g[0] * l, u[1] = g[1] * l, u[2] = g[2] * l, u[3] = o[1] * u[2] - o[2] * u[1], u[4] = o[2] * u[0] - o[0] * u[2], u[5] = o[0] * u[1] - o[1] * u[0];
    }
    for (int64_t i = 0; i < nf; i++) if (own[i]) atomic_fetch_add(far + i, own[i]);
    free(own);
    meet(s);
}
/* --- levels.py: a round --- */
solver *team(int nt) { solver *s = malloc(sizeof *s); *s = (solver){.nt = nt}; return s; }   /* threads alone */
static inline float len3(const float *a) { return __builtin_sqrtf(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]); }
/* n points ix of the map X: how far off their count tp (th: their angle), read from the field M (dims nodes, S cells apart, the first at off nodes), and the step along the field's slope that would mend it: ee, by point; nm the slope's
   direction, rq the step, by the map's place. The same bytes as levels.py's look() */
void look(solver *s, int t, int64_t n, const int64_t *ix, const float *X, const float *M, const int64_t *dims, const int64_t *off, int S, const float *th, const float *tp, float *ee, float *nm, float *rq)
{
    const int64_t nk = n / 16384 + 1;
    EACH(nk) for (int64_t k = c * 16384; k < (c + 1) * 16384 && k < n; k++) {
        const float *P = X + 3 * ix[k];
        int64_t i[3];
        float f[3], v[2][2][2], vz[2][2], vy[2], g[3], st[3];
        for (int q = 0; q < 3; q++) {
            const double a = (double)(P[q] / (float)S) - (double)off[q], b = __builtin_floor(a);
            i[q] = (int64_t)b, f[q] = (float)(a - b), i[q] = i[q] < 0 ? 0 : i[q] > dims[q] - 2 ? dims[q] - 2 : i[q];
        }
        const float *m = M + (i[0] * dims[1] + i[1]) * dims[2] + i[2], z = f[0], y = f[1], x = f[2], z1 = 1 - z, y1 = 1 - y, x1 = 1 - x;
        for (int a = 0; a < 2; a++) for (int b = 0; b < 2; b++) for (int d = 0; d < 2; d++) v[a][b][d] = m[(a * dims[1] + b) * dims[2] + d];
        for (int b = 0; b < 2; b++) for (int d = 0; d < 2; d++) vz[b][d] = v[0][b][d] * z1 + v[1][b][d] * z;
        for (int d = 0; d < 2; d++) vy[d] = vz[0][d] * y1 + vz[1][d] * y;
        const float at = vy[0] * x1 + vy[1] * x;
        g[0] = (((v[1][0][0] - v[0][0][0]) * y1 + (v[1][1][0] - v[0][1][0]) * y) * x1 + ((v[1][0][1] - v[0][0][1]) * y1 + (v[1][1][1] - v[0][1][1]) * y) * x) / (float)S;
        g[1] = ((vz[1][0] - vz[0][0]) * x1 + (vz[1][1] - vz[0][1]) * x) / (float)S, g[2] = (vy[1] - vy[0]) / (float)S;
        const float e = at + th[k] - __builtin_rintf(tp[k] + th[k]), l = len3(g), ln = l > .04f ? l : .04f, by = -(e / ln), ae = __builtin_fabsf(e), lm = l > 1e-6f ? l : 1e-6f;
        for (int q = 0; q < 3; q++) st[q] = by * g[q] / ln;
        const float n1 = len3(st);
        const double most = (ae > 1.5f ? 80. : 8.) / (double)(n1 > 1e-6f ? n1 : 1e-6f), cut = most < 1 ? most : 1;
        ee[k] = ae;
        for (int q = 0; q < 3; q++) nm[3 * ix[k] + q] = g[q] / lm, rq[3 * ix[k] + q] = (float)((double)st[q] * cut);
    }
    meet(s);
}
/* ng gaps, box: y0 y1 x0 x1 of each, lb: number k + 1 (lab) at gap k's points on a map w wide: each spread as evenly as it can lie (least squares of the steps to the next points, the rims fixed), its points held (hold) to their level along
   the field's slope; known ones (g over 1) keep their steps to each other. d: the shifts. As levels.py's solve(), to rounding */
void gaps(solver *s, int t, int64_t ng, const int64_t *box, const int32_t *lab, int64_t w, const int32_t *lb, const float *X, const uint8_t *g, const uint8_t *kn, const float *nm, const float *rq, double hold, float *d)
{
    int64_t cap = 0;
    double *mem = nullptr;
    int32_t *in = nullptr;
    EACH(ng) {
        const int64_t y0 = box[4 * c], y1 = box[4 * c + 1], x0 = box[4 * c + 2], x1 = box[4 * c + 3], bw = x1 - x0, bh = y1 - y0;
        const int32_t l = lab[c];
        if (bw * bh > cap) cap = 2 * bw * bh, free(mem), free(in), mem = malloc((size_t)(cap + 1) * 8 * 23), in = malloc((size_t)cap * 4 * 6);
        int32_t *ii = in, *at = in + cap, *nb = in + 2 * cap;   /* number of a point of the box; its place; its four neighbours */
        double *x = mem, *b = x + 3 * (cap + 1), *R = b + 3 * (cap + 1), *z = R + 3 * (cap + 1), *p = z + 3 * (cap + 1), *q = p + 3 * (cap + 1), *N = q + 3 * (cap + 1), *dg = N + 3 * (cap + 1), *hd = dg + (cap + 1);
        int64_t n = 0;
        for (int64_t y = 0; y < bh; y++) for (int64_t u = 0; u < bw; u++) if (lb[(y0 + y) * w + x0 + u] == l) at[n] = (int32_t)(y * bw + u), ii[y * bw + u] = (int32_t)n++; else ii[y * bw + u] = -1;
        for (int64_t k = 0; k < n; k++) {
            const int64_t y = at[k] / bw, u = at[k] % bw, o = (y0 + y) * w + x0 + u;
            const int own = g[o] > 1;
            const double iso = own ? 2 : 0;
            double tg = 0, B[3], dd = 0;
            hd[k] = own ? 0 : hold;
            for (int r = 0; r < 3; r++) N[3 * k + r] = (double)nm[3 * o + r], x[3 * k + r] = (double)X[3 * o + r], B[r] = x[3 * k + r] + (double)rq[3 * o + r], tg += hd[k] * N[3 * k + r] * B[r];
            for (int r = 0; r < 3; r++) B[r] = N[3 * k + r] * tg + iso * B[r];
            for (int r = 0; r < 4; r++) {   /* above, below, left, right */
                const int64_t yy = y + (r == 0 ? -1 : r == 1), uu = u + (r == 2 ? -1 : r == 3), oo = (y0 + yy) * w + x0 + uu;
                nb[4 * k + r] = (int32_t)n;   /* none: a point of zeros */
                if (yy < 0 || yy >= bh || uu < 0 || uu >= bw) continue;
                const int32_t j = ii[yy * bw + uu];
                if (j >= 0) { nb[4 * k + r] = j, dd++; if (own && g[oo] > 1) for (int e = 0; e < 3; e++) B[e] += r & 1 ? (double)(X[3 * o + e] - X[3 * oo + e]) : -(double)(X[3 * oo + e] - X[3 * o + e]); }
                else if (kn[oo]) { dd++; for (int e = 0; e < 3; e++) B[e] += (double)X[3 * (own ? o : oo) + e]; }
            }
            dg[k] = dd + 1e-3 + iso;
            for (int r = 0; r < 3; r++) b[3 * k + r] = B[r] + 1e-3 * x[3 * k + r];
        }
        for (int r = 0; r < 3; r++) x[3 * n + r] = p[3 * n + r] = 0;
#define TIMES(Y, OUT) const double *a0 = (Y) + 3 * (int64_t)nb[4 * k], *a1 = (Y) + 3 * (int64_t)nb[4 * k + 1], *a2 = (Y) + 3 * (int64_t)nb[4 * k + 2], *a3 = (Y) + 3 * (int64_t)nb[4 * k + 3], *y_ = (Y) + 3 * k, *n_ = N + 3 * k; \
        const double to = hd[k] * (n_[0] * y_[0] + n_[1] * y_[1] + n_[2] * y_[2]); for (int r = 0; r < 3; r++) (OUT)[r] = dg[k] * y_[r] - (a0[r] + a1[r] + a2[r] + a3[r]) + n_[r] * to
        double rz = 0, rr = 0;
#define PRE(V, OUT) const double f = hd[k] / (dg[k] + hd[k]) * (N[3 * k] * (V)[0] + N[3 * k + 1] * (V)[1] + N[3 * k + 2] * (V)[2]), i = 1 / dg[k]; for (int r = 0; r < 3; r++) (OUT)[r] = ((V)[r] - N[3 * k + r] * f) * i   /* exact for a point by itself */
        for (int64_t k = 0; k < n; k++) {
            double o[3];
            { TIMES(x, o); }
            double *v = R + 3 * k;
            for (int r = 0; r < 3; r++) v[r] = b[3 * k + r] - o[r], rr += v[r] * v[r];
            { PRE(v, z + 3 * k); }
            for (int r = 0; r < 3; r++) p[3 * k + r] = z[3 * k + r], rz += v[r] * z[3 * k + r];
        }
        const double r0 = __builtin_fmax(__builtin_sqrt(rr), 1e-9);
        for (int turn = 0; turn < 400 && __builtin_sqrt(rr) >= 2e-3 * r0; turn++) {
            double pq = 0, r2 = 0;
            for (int64_t k = 0; k < n; k++) { double *o = q + 3 * k; TIMES(p, o); for (int r = 0; r < 3; r++) pq += p[3 * k + r] * o[r]; }
            const double al = rz / __builtin_fmax(pq, 1e-30);
            rr = 0;
            for (int64_t k = 0; k < n; k++) {
                double *v = R + 3 * k;
                for (int r = 0; r < 3; r++) x[3 * k + r] += al * p[3 * k + r], v[r] -= al * q[3 * k + r], rr += v[r] * v[r];
                PRE(v, z + 3 * k);
                for (int r = 0; r < 3; r++) r2 += v[r] * z[3 * k + r];
            }
            const double be = r2 / __builtin_fmax(rz, 1e-30);
            for (int64_t k = 0; k < 3 * n; k++) p[k] = z[k] + be * p[k];
            rz = r2;
        }
        for (int64_t k = 0; k < n; k++) { const int64_t o = (y0 + at[k] / bw) * w + x0 + at[k] % bw; for (int r = 0; r < 3; r++) d[3 * o + r] = (float)(x[3 * k + r] - (double)X[3 * o + r]); }
    }
    free(mem), free(in);
    meet(s);
}
void shift(solver *s, int t, int64_t n, const int32_t *lb, const float *d, float *X, float *sh)   /* the shifts put on */
{
    const int64_t nk = n / 65536 + 1;
    EACH(nk) for (int64_t k = c * 65536; k < (c + 1) * 65536 && k < n; k++) if (lb[k]) for (int r = 0; r < 3; r++) X[3 * k + r] += d[3 * k + r], sh[3 * k + r] += d[3 * k + r];
    meet(s);
}
int steps(solver *s, double *left) { left[0] = s->left[0], left[1] = s->left[1]; return s->steps; }
void end(solver *s)
{
    for (int l = 0; l < s->nl; l++) { level *L = s->L + l; free(L->p), free(L->j), free(L->v), free(L->pp), free(L->pj), free(L->pv), free(L->tp), free(L->tj), free(L->tv), free(L->e), free(L->di), free(L->r), free(L->a), free(L->b), free(L->z), free(L->d), free(L->cut), free(L->tcut); }
    free(s->lu[0].w), free(s->lu[1].w), free(s->sum[0]), free(s->sum[1]), free(s->cnt), free(s->buf), free(s->P), free(s->Q), free(s->Z), free(s->R), free(s->D), free(s);
}
