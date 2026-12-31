/* uw sheets S.npy ZA ZB OUT.npy [--sense -1] [--same .35] [--veto .02] [--far 40] [--wrad 1] [--moves 30] [--min 1]
   the winding from pieces of sheet. S.npy: a field on the polar grid (tools/wsmfull.py: [973][1024][601], z 616 + 8 i, S = phase + SENSE angle / 2 pi) of which only the phase's part of a
   turn is used (another scroll's grid: UW_GRID, uwgrid.h). Nodes: where a ray from the centre line crosses a sheet (the phase passes a whole turn outwards). Links: the same sheet on the next ray in angle and in z (mutually the
   nearest crossing, the phase there within --same turns). Links are joined strongest first into pieces; a joint that would put a piece twice on one ray at one unwound angle is refused:
   there two sheets touch. Each piece then has one unknown whole number c: S = c + SENSE x unwound angle / 2 pi, so a piece that runs round the centre line closes by itself.
   Between pieces: refused joints say 0, neighbours on a ray say 1 (--wrad; .3 of it over --far voxels). Pieces are joined pair by pair on what most of their common links say, the
   clearest pair first (unless over --veto of the smaller one's nodes would lie twice), then single pieces move by whole turns while that lowers the weight of links not met.
   --level 1: a link goes first to the crossing of the same turn in the field as given (its steps from ray to ray are the tiles' own), --near times weaker to the nearest one, if another.
   --norm FILE (tools/unroll/ctnormals.py's dt, dz, c as three float arrays of this very section), --ctw: links to where the CT's sheet direction leads, as strong as it is sure; the turn's own
   link counts less where the CT leads elsewhere. The directions choose links only: no slope goes into the field.
   --patch N: pieces cut into patches of N z nodes by 4 N angles with a number each (from the pieces' numbers), and the turns by which links are missed, by weight, made the least possible;
   --wsame: the weight of same-sheet links there. So a piece is cut where its own links are outvoted.
   --sectors N[,M]: that least sum sought by N sectors of angle in parallel, then by M wider ones, rather than at once (the cut at once takes hours on a wide scroll); --then 1: and then at once.
   --also FILE.npy (up to 4): another grid's field alone (uw field on its tiles), a witness: a same-sheet link weighs up to 1 + --agree if its phase stays the same along it, 1 - --against if it steps by a sheet; and
   what it counts from a crossing to the next one out is a link of its own (--alsor times --wrad).
   --up W (0: off): what it costs, beyond --wrad's, a turn that the next crossing out does not rise (two surfaces a sheet apart with one number), where the gap is .5 of the usual one around it and more; skipping a number costs what it did.
   --room W (1: off): the step to the next crossing out weighs W times as much where the gap is .5 to 1.4 of the usual one around it on the ray, and .3 where it is over 1.8.
   --stack 1: patches joined the fragments' way first (stackup), the pieces then numbered whole; 2: and then cut as patches from there. --conf .01.
   --nodes FILE: the crossings with their numbers (what uw turns makes surfaces of). OUT.npy `-`: no field.
   OUT.npy: S on the same grid, between a ray's crossings shaped as the phase given (--shape 0: straight). */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "uwout.h"
#include "uwgrid.h"
#include "uwpar.h"
#define NT GNT
#define NR GNR
#define NZA GNZ
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec; }
static void *xa(size_t n) { void *p = calloc(n ? n : 1, 1); if (!p) fprintf(stderr, "uw sheets: no memory for %.2f GB\n", (double)n / 1e9), exit(1); return uw_got(p, n); }
static int64_t NZ, NN;
static float *F, *R;        /* the phase; a node's radius */
static int64_t *RAY;        /* [NZ NT + 1]: a ray's first node */
static int *UP, *NXT, *TAIL, *SZ, *M;   /* pieces: union-find, member lists, size, a node's turns of unwound angle against its root's */
static double SENSE = -1;
typedef struct { int a, b; float w; int8_t m; } link_;   /* node b lies on a's sheet, its angle m turns on (across angle 0) */
typedef struct { int a, b, k; float w; } edge;           /* c[b] - c[a] = k, pieces */
static float wr(float a) { return a - rintf(a); }
static int find(int a, int *m) { int s = 0, r = a; while (UP[r] != r) s += M[r], r = UP[r]; *m = s; for (int t = s; UP[a] != a;) { const int n = UP[a], q = M[a]; UP[a] = r, M[a] = t, t -= q, a = n; } return r; }
static int near_(int64_t ray, float r)   /* the crossing nearest to r on a ray, -1: none */
{
    int64_t a = RAY[ray], b = RAY[ray + 1];
    const int64_t e = b, s = a;
    while (a < b) { const int64_t c = (a + b) / 2; if (R[c] < r) a = c + 1; else b = c; }
    if (a < e && (a == s || R[a] - r < r - R[a - 1])) return (int)a;
    return a > s ? (int)a - 1 : -1;
}
static float phase_at(int64_t ray, float r)
{
    const float q = r / 3;
    const int k = (int)fminf(q, NR - 2);
    const float a = F[ray * NR + k], d = wr(F[ray * NR + k + 1] - a);
    return a + d * (q - (float)k);
}
static int by_w(const void *a, const void *b) { const link_ *x = a, *y = b; return x->w != y->w ? (x->w < y->w ? 1 : -1) : x->a != y->a ? (x->a > y->a) - (x->a < y->a) : (x->b > y->b) - (x->b < y->b); }
static int by_e(const void *a, const void *b) { const edge *x = a, *y = b; return x->a != y->a ? (x->a > y->a) - (x->a < y->a) : x->b != y->b ? (x->b > y->b) - (x->b < y->b) : (x->k > y->k) - (x->k < y->k); }
static int by_ew(const void *a, const void *b) { const edge *x = a, *y = b; return x->w != y->w ? (x->w < y->w ? 1 : -1) : by_e(a, b); }
static int64_t *NRAY;       /* a node's ray */
static int *LV;             /* the whole turn it crosses in the field as given */
static int same_level(int64_t ray, float r, int lv)   /* the crossing of that turn nearest to r on a ray, -1: none */
{
    int b = -1;
    for (int64_t p = RAY[ray]; p < RAY[ray + 1]; p++) if (LV[p] == lv && (b < 0 || fabsf(R[p] - r) < fabsf(R[b] - r))) b = (int)p;
    return b;
}
static float *DN[2], *CN;    /* CT sheet directions: the radius' change to the next ray in angle, in z; how sure, 0 .. 1 */
static float lerp(const float *v, int64_t ray, float r) { const float q = fminf(r / 3, NR - 1.001f); const int k = (int)q; return v[ray * NR + k] + (q - (float)k) * (v[ray * NR + k + 1] - v[ray * NR + k]); }
static float spacing(int p) { const int64_t a = RAY[NRAY[p]], b = RAY[NRAY[p] + 1]; const float u = p > a ? R[p] - R[p - 1] : 1e9f, v = p + 1 < b ? R[p + 1] - R[p] : 1e9f, m = fminf(u, v); return m < 1e8f ? fmaxf(m, 5) : 20; }
/* nodes of the piece of small that would share a ray and an unwound angle with a node of big, when small's angles move by m turns (stops above lim) */
static int64_t clash(int small, int big, int m, int64_t lim)
{
    int64_t n = 0;
    for (int p = small; p >= 0; p = NXT[p]) {
        int mp, mq;
        find(p, &mp);
        for (int64_t q = RAY[NRAY[p]]; q < RAY[NRAY[p] + 1]; q++) if (find((int)q, &mq) == big && mq == mp + m) { if (++n > lim) return n; break; }
    }
    return n;
}
/* pairs refused before (roots, turns): they stay so, as pieces only grow and a joined piece keeps the larger one's root and angles */
enum { NOH = 1 << 22 };
static struct { int a, b, m; } *NO;
static int refused(int a, int b, int m, int put)
{
    if (a > b) { const int t = a; a = b, b = t, m = -m; }
    const uint64_t h = ((uint64_t)a * 0x9E3779B97F4A7C15u ^ (uint64_t)b * 0xC2B2AE3D27D4EB4Fu ^ (uint64_t)(int64_t)m * 0x165667B19E3779F9u) >> 20 & (NOH - 1);
    if (put) { NO[h].a = a, NO[h].b = b, NO[h].m = m; return 1; }
    return NO[h].b && NO[h].a == a && NO[h].b == b && NO[h].m == m;
}
static void unite(int big, int small, int m) { UP[small] = big, M[small] = m, SZ[big] += SZ[small], NXT[TAIL[big]] = small, TAIL[big] = TAIL[small]; }
/* clusters of pieces: union-find again, C a piece's number against its root's */
static int *CU, *CC;
static int cfind(int a, int *c) { int s = 0, r = a; while (CU[r] != r) s += CC[r], r = CU[r]; *c = s; for (int t = s; CU[a] != a;) { const int n = CU[a], q = CC[a]; CU[a] = r, CC[a] = t, t -= q, a = n; } return r; }
/* links by (a, b, k), equal ones added up. Sorted by counting: the C library's qsort takes minutes on links nearly in order, as they come out of a round of joining */
static int64_t squash(edge *E, int64_t n)
{
    int mx = 0;
    for (int64_t i = 0; i < n; i++) if (E[i].b > mx) mx = E[i].b;   /* a < b */
    if (n > 64) {
        int64_t *at = xa(8 * ((size_t)mx + 2));
        edge *T = xa(sizeof *T * (size_t)n);
        for (int64_t i = 0; i < n; i++) at[E[i].b + 1]++;
        for (int v = 0; v < mx; v++) at[v + 1] += at[v];
        for (int64_t i = 0; i < n; i++) T[at[E[i].b]++] = E[i];
        memset(at, 0, 8 * ((size_t)mx + 2));
        for (int64_t i = 0; i < n; i++) at[T[i].a + 1]++;
        for (int v = 0; v < mx; v++) at[v + 1] += at[v];
        for (int64_t i = 0; i < n; i++) E[at[T[i].a]++] = T[i];
        free(at), free(T);
    } else qsort(E, (size_t)n, sizeof *E, by_e);
    int64_t k = 0;
    for (int64_t i = 0; i < n;) {   /* a pair's few numbers in order */
        const int64_t k0 = k;
        const int a = E[i].a, b = E[i].b;
        for (; i < n && E[i].a == a && E[i].b == b; i++) {
            const edge e = E[i];
            int64_t q = k;
            while (q > k0 && E[q - 1].k > e.k) q--;
            if (q > k0 && E[q - 1].k == e.k) { E[q - 1].w += e.w; continue; }
            for (int64_t t = k; t > q; t--) E[t] = E[t - 1];
            E[q] = e, k++;
        }
    }
    return k;
}
static edge mk(int a, int b, int k, float w) { return a < b ? (edge){a, b, k, w} : (edge){b, a, -k, w}; }
/* the least sum of w |c_b - c_a - k| over whole numbers c, exactly: moves of any set by one turn, each the best there is by a minimum cut (Bioucas-Dias and Valadao's phase unwrapping), up and
   down until neither helps. */
/* the least cut by two search trees kept between augmentations (Boykov and Kolmogorov 2004). An arc has what the way back can still take beside it, a node all of its own, so that a search stays in few lines of memory */
typedef struct { int to, sis, cap, back; } arc;            /* sis: the arc the other way */
typedef struct { int pa, ts, di, tr, at; uint8_t sk, inq; } fnode;   /* pa: the arc to the node it hangs on; tr > 0: capacity from the source, < 0: to the sink; at: its first arc (the next node's: past its last); sk: in the sink's tree */
typedef struct { fnode *V; arc *A; int *q, *o, n, qn, q0, q1, on, oc, now; } flow;
enum { PNONE = -1, PTERM = -2, PORPH = -3 };
static inline void act(flow *F, int v) { if (!F->V[v].inq) F->V[v].inq = 1, F->q[F->q1] = v, F->q1 = F->q1 + 1 == F->qn ? 0 : F->q1 + 1; }
static inline void orph(flow *F, int v) { if (F->on == F->oc) { F->oc *= 2; F->o = realloc(F->o, 4 * (size_t)F->oc); if (!F->o) exit(1); } F->V[v].pa = PORPH, F->o[F->on++] = v; }
static void adopt(flow *F, int i)
{
    fnode *const V = F->V, *const v = V + i;
    const arc *const A = F->A;
    const int sink = v->sk, e = v[1].at, time = F->now;
    int best = PNONE, dm = INT32_MAX;
    for (int a = v->at; a < e; a++) if (sink ? A[a].cap : A[a].back) {
        int j = A[a].to, b = V[j].pa, d = 0;
        if (V[j].sk != sink || b == PNONE) continue;
        for (;;) {   /* does j hang on its terminal? */
            if (V[j].ts == time) { d += V[j].di; break; }
            b = V[j].pa, d++;
            if (b == PTERM) { V[j].ts = time, V[j].di = 1; break; }
            if (b == PORPH || b == PNONE) { d = INT32_MAX; break; }
            j = A[b].to;
        }
        if (d == INT32_MAX) continue;
        if (d < dm) best = a, dm = d;
        for (j = A[a].to; V[j].ts != time; j = A[V[j].pa].to) V[j].ts = time, V[j].di = d--;
    }
    v->pa = best;
    if (best != PNONE) { v->ts = time, v->di = dm + 1; return; }
    for (int a = v->at; a < e; a++) {
        const int j = A[a].to, b = V[j].pa;
        if (V[j].sk != sink || b == PNONE) continue;
        if (sink ? A[a].cap : A[a].back) act(F, j);
        if (b >= 0 && A[b].to == i) orph(F, j);
    }
}
static void bk(flow *F)   /* after it a node with pa != PNONE and not sk is one the source still reaches */
{
    fnode *const V = F->V;
    arc *const A = F->A;
    F->q0 = F->q1 = F->on = F->now = 0;
    for (int v = 0; v < F->n; v++) V[v].ts = 0, V[v].inq = 0, V[v].sk = V[v].tr < 0, V[v].di = V[v].tr != 0, V[v].pa = V[v].tr ? PTERM : PNONE;
    for (int v = 0; v < F->n; v++) if (V[v].tr) act(F, v);
    for (int cur = -1;;) {
        int i = cur;
        if (i < 0 || V[i].pa == PNONE) {
            for (i = -1; F->q0 != F->q1;) { const int v = F->q[F->q0]; F->q0 = F->q0 + 1 == F->qn ? 0 : F->q0 + 1, V[v].inq = 0; if (V[v].pa != PNONE) { i = v; break; } }
            if (i < 0) break;
        }
        int mid = -1;
        const int sink = V[i].sk, e = V[i + 1].at;
        for (int a = V[i].at; a < e; a++) if (sink ? A[a].back : A[a].cap) {
            const int j = A[a].to;
            if (V[j].pa == PNONE) V[j].sk = (uint8_t)sink, V[j].pa = A[a].sis, V[j].ts = V[i].ts, V[j].di = V[i].di + 1, act(F, j);
            else if (V[j].sk != sink) { mid = sink ? A[a].sis : a; break; }
            else if (V[j].ts <= V[i].ts && V[j].di > V[i].di) V[j].pa = A[a].sis, V[j].ts = V[i].ts, V[j].di = V[i].di + 1;
        }
        F->now++;
        if (mid < 0) { cur = -1; continue; }
        cur = i;
        const int far = A[mid].sis;   /* mid: from the source's tree to the sink's */
        int f = A[mid].cap, v;
        for (v = A[far].to; V[v].pa >= 0; v = A[V[v].pa].to) if (A[V[v].pa].back < f) f = A[V[v].pa].back;
        if (V[v].tr < f) f = V[v].tr;
        for (v = A[mid].to; V[v].pa >= 0; v = A[V[v].pa].to) if (A[V[v].pa].cap < f) f = A[V[v].pa].cap;
        if (-V[v].tr < f) f = -V[v].tr;
        A[mid].cap -= f, A[mid].back += f, A[far].cap += f, A[far].back -= f, F->on = 0;
        for (v = A[far].to; V[v].pa >= 0;) { const int a = V[v].pa, b = A[a].sis; A[a].cap += f, A[b].back += f, A[b].cap -= f; if (!(A[a].back -= f)) orph(F, v); v = A[a].to; }
        if (!(V[v].tr -= f)) orph(F, v);
        for (v = A[mid].to; V[v].pa >= 0;) { const int a = V[v].pa, b = A[a].sis; A[a].back += f, A[b].cap += f, A[b].back -= f; if (!(A[a].cap -= f)) orph(F, v); v = A[a].to; }
        if (!(V[v].tr += f)) orph(F, v);
        for (int q = 0; q < F->on; q++) adopt(F, F->o[q]);
    }
}
static double cost(const edge *E, int64_t n, const int *c) { double s = 0; for (int64_t i = 0; i < n; i++) s += E[i].w * abs(c[E[i].b] - c[E[i].a] - E[i].k); return s; }
static int VERB = 0;
static int WIDE = 0;   /* uw solve --wide 1, for the joint count of all slabs (units.py), whose numbers start far from their end: a set that gains by a turn goes on by twice as many for as long as it gains, and shrink() lets a node be joined by many neighbours in a round, not by one. The least cost is the same; which of several equally good answers comes out may differ */
static thread_local int HOLD = -1;   /* a node that stays: its links are costs of their other ends alone (a sector's surroundings as one node: too many links for the search) */
/* A flow is kept from step to step: X[i], what link i carries from a to b. A link that is not met carries all it can, one way or the other; a met one anything up to that, and a step that moves one of its ends leaves
   it where the link's new state wants it. So a step begins from the last one's flow, and the other direction from the same flow turned round: the first search is long, the others short. The nodes the source still
   reaches are the same whichever greatest flow was found, so the numbers are those of searches from nothing. */
static int puma(const edge *E, int64_t ne, int n, int *c, int *X)   /* nodes 0 .. n - 1; X: any flow to begin with, and the last one */
{
    int *W = xa(4 * (size_t)ne), *P = xa(4 * (size_t)ne), idle = 0, step = 0, last = 1;   /* W: what a link can carry; P: its arc from a, -1: none */
    int64_t *u = xa(8 * (size_t)n);
    flow F = {.V = xa(sizeof(fnode) * (size_t)(n + 1)), .n = n, .qn = n + 1, .q = xa(4 * (size_t)(n + 1)), .oc = 1024, .o = xa(4 * 1024)};
    const double t00 = now();
    double c0 = cost(E, ne, c);
    int na = 0;
    for (int64_t i = 0; i < ne; i++) { W[i] = (int)lrintf(fminf(E[i].w, 1e6f) * 64), P[i] = W[i] && E[i].a != HOLD && E[i].b != HOLD ? 0 : -1; if (!P[i]) F.V[E[i].a].at++, F.V[E[i].b].at++; }
    for (int v = 0; v <= n; v++) { const int k = F.V[v].at; F.V[v].at = na, na += k; }
    F.A = xa(sizeof(arc) * (size_t)na);
    for (int64_t i = 0; i < ne; i++) if (!P[i]) {
        const int a = F.V[E[i].a].at++, b = F.V[E[i].b].at++;
        F.A[a] = (arc){.to = E[i].b, .sis = b}, F.A[b] = (arc){.to = E[i].a, .sis = a}, P[i] = a;
        X[i] = X[i] > W[i] ? W[i] : X[i] < -W[i] ? -W[i] : X[i];
    }
    for (int v = n; v > 0; v--) F.V[v].at = F.V[v - 1].at;
    F.V[0].at = 0;
    for (int dir = 1; idle < 2 && step < 400; dir = -dir) for (;; step++) {
        last = dir, memset(u, 0, 8 * (size_t)n);
        for (int64_t i = 0; i < ne; i++) {
            const int d = dir * (c[E[i].b] - c[E[i].a] - E[i].k), w = W[i];
            if (!w) continue;
            if (P[i] < 0) { u[E[i].a == HOLD ? E[i].b : E[i].a] += !d || (d > 0) == (E[i].a == HOLD) ? w : -w; continue; }
            if (d) X[i] = d > 0 ? dir * w : -dir * w;   /* met: w if the two part, whichever moves */
            const int x = dir * X[i], fw = d ? 0 : w - x, bw = d ? 0 : w + x, a = P[i], b = F.A[a].sis;
            F.A[a].cap = F.A[b].back = fw, F.A[a].back = F.A[b].cap = bw, u[E[i].a] -= x, u[E[i].b] += x;
        }
        for (int v = 0; v < n; v++) F.V[v].tr = (int)(u[v] > INT32_MAX ? INT32_MAX : u[v] < -INT32_MAX ? -INT32_MAX : u[v]);
        if (HOLD >= 0) F.V[HOLD].tr = INT32_MAX;
        bk(&F);
        for (int64_t i = 0; i < ne; i++) if (P[i] >= 0 && c[E[i].b] - c[E[i].a] == E[i].k) X[i] = dir * (W[i] - F.A[P[i]].cap);
        int moved = 0;   /* what the source still reaches stays */
        for (int v = 0; v < n; v++) if (F.V[v].pa == PNONE || F.V[v].sk) c[v] += dir, moved++;
        double c1 = cost(E, ne, c);
        if (WIDE && c1 < c0 - 1e-6 * (1 + c0)) {   /* the cost is convex along the way: on by 2, 4, .. more turns while that gains. Only links between the set and the rest change */
            int64_t m = 0;
            int *L = xa(4 * (size_t)ne);
            for (int64_t i = 0; i < ne; i++) { const int a = F.V[E[i].a].pa == PNONE || F.V[E[i].a].sk, b = F.V[E[i].b].pa == PNONE || F.V[E[i].b].sk; if (a != b) L[m++] = (int)i; }
            for (int by = 2 * dir;; by *= 2) {
                double g = 0;
                for (int64_t q = 0; q < m; q++) { const edge e = E[L[q]]; const int d = c[e.b] - c[e.a] - e.k, y = F.V[e.b].pa == PNONE || F.V[e.b].sk ? by : -by; g += (double)e.w * (abs(d + y) - abs(d)); }
                if (g >= -1e-6 * (1 + c0)) break;
                for (int v = 0; v < n; v++) if (F.V[v].pa == PNONE || F.V[v].sk) c[v] += by;
                c1 += g;
            }
            free(L);
        }
        if (VERB && (VERB > 2 || (n > 50000 && VERB < 2) || n > 3000000)) printf("  cut %d dir %+d: %.7g -> %.7g, %d nodes would move (%.1f s)\n", step, dir, c0, c1, moved, now() - t00), fflush(stdout);
        if (c1 >= c0 - 1e-6 * (1 + c0)) { for (int v = 0; v < n; v++) if (F.V[v].pa == PNONE || F.V[v].sk) c[v] -= dir; idle++; break; }
        c0 = c1, idle = 0;
    }
    for (int64_t i = 0; i < ne; i++) if (P[i] < 0 && W[i]) {   /* the links of the node that stays gave all they could: less what was left over beyond them */
        const int out = E[i].a == HOLD, d = c[E[i].b] - c[E[i].a] - E[i].k;
        int *t = &F.V[out ? E[i].b : E[i].a].tr;
        const int back = d || *t <= 0 ? 0 : *t > 2 * W[i] ? 2 * W[i] : *t;
        *t -= back, X[i] = d ? (d > 0 ? W[i] : -W[i]) : (out ? last : -last) * (W[i] - back);
    }
    free(F.V), free(F.A), free(F.q), free(F.o), free(u), free(W), free(P);
    return step;
}
/* shrink's joining where few nodes join in a round, out of many rounds: only the links of those nodes and their neighbours are gone over. The same joins and the same sums, added in the same order, as squash()
   over all links. A node's links: the other node, the number (c of the larger node - c of the smaller), in that order */
typedef struct { int o, k; float w; } half;
typedef struct { half h; int a, b, k; } moved;   /* h, and where it stood in the list before: links that become one are added in that order */
typedef struct { half *h; int n, cap; } halves;
static int by_moved(const void *p, const void *q)
{
    const moved *x = p, *y = q;
    if (x->h.o != y->h.o) return x->h.o < y->h.o ? -1 : 1;
    if (x->h.k != y->h.k) return x->h.k < y->h.k ? -1 : 1;
    if (x->a != y->a) return x->a < y->a ? -1 : 1;
    if (x->b != y->b) return x->b < y->b ? -1 : 1;
    return (x->k > y->k) - (x->k < y->k);
}
static int by_int(const void *p, const void *q) { const int x = *(const int *)p, y = *(const int *)q; return (x > y) - (x < y); }
static int heaviest(const halves *l, float part)   /* the link a node may be joined over, -1: none weighs enough */
{
    float s = 0, t = 0;
    int j = -1;
    for (int i = 0; i < l->n; i++) { s += l->h[i].w; if (l->h[i].w > t) t = l->h[i].w, j = i; }
    return s > 0 && t >= part * s ? j : -1;
}
static int64_t few(edge *E, int64_t ne, int n, int *up, int *k, float part, int least, int round, int left)   /* E: as squash() leaves it, before and after */
{
    halves *L = xa(sizeof *L * (size_t)n);
    half *first = xa(sizeof *first * (size_t)(2 * ne)), *out = nullptr;
    int *best = xa(4 * (size_t)n), *used = xa(4 * (size_t)n), *seen = xa(4 * (size_t)n), *child = xa(4 * (size_t)n), *C = xa(4 * (size_t)n), *D = xa(4 * (size_t)n), *J = xa(4 * (size_t)n), *A = xa(4 * (size_t)n), nc = 0;
    moved *M = nullptr;
    int64_t mcap = 0, ocap = 0;
    uint8_t *own = xa((size_t)n);
    for (int64_t i = 0; i < ne; i++) L[E[i].a].cap++, L[E[i].b].cap++;
    { half *p = first; for (int v = 0; v < n; v++) L[v].h = p, p += L[v].cap; }
    for (int64_t i = 0; i < ne; i++) { const edge e = E[i]; L[e.a].h[L[e.a].n++] = (half){e.b, e.k, e.w}, L[e.b].h[L[e.b].n++] = (half){e.a, e.k, e.w}; }   /* those from smaller nodes come first: in order */
    for (int v = 0; v < n; v++) if ((best[v] = heaviest(L + v, part)) >= 0) C[nc++] = v;
    for (; round < 60 && left > least; round++) {
        const int now_ = round + 1;
        int nj = 0, na = 0;
        for (int i = 0; i < nc; i++) {
            const int v = C[i];
            if (used[v] == now_) continue;
            const half h = L[v].h[best[v]];
            if (used[h.o] == now_) continue;
            up[v] = h.o, k[v] = v > h.o ? h.k : -h.k, used[v] = used[h.o] = now_, child[h.o] = v + 1, J[nj++] = v;   /* c[v] = c[o] + k[v] */
        }
        if (!nj) break;
        left -= nj;
        for (int j = 0; j < nj; j++) {
            const int v = J[j], o = up[v];
            if (seen[o] != now_) seen[o] = now_, A[na++] = o;
            for (int i = 0; i < L[v].n; i++) { const int y = up[L[v].h[i].o]; if (seen[y] != now_) seen[y] = now_, A[na++] = y; }
        }
        for (int q = 0; q < na; q++) {
            const int x = A[q], v = child[x] - 1;
            halves *l = L + x;
            const int64_t most = l->n + (v >= 0 ? L[v].n : 0);
            if (most > ocap) free(out), free(M), ocap = mcap = 2 * most + 64, out = xa(sizeof *out * (size_t)ocap), M = xa(sizeof *M * (size_t)mcap);
            int64_t m = 0, r = 0;
            for (int s = 0; s < 2; s++) {
                const int h = s ? v : x;
                if (h < 0) break;
                for (int i = 0; i < L[h].n; i++) {
                    const half e = L[h].h[i];
                    const int y = up[e.o];
                    if (y == x || (!s && y == e.o)) continue;
                    const int d = (e.o > h ? e.k : -e.k) + (s ? k[h] : 0) - (y != e.o ? k[e.o] : 0);   /* c[y] - c[x] */
                    M[m++] = (moved){{y, y > x ? d : -d, e.w}, h < e.o ? h : e.o, h < e.o ? e.o : h, e.k};
                }
            }
            if (m > 1) qsort(M, (size_t)m, sizeof *M, by_moved);
            int64_t j = 0;
            for (int i = 0; i < l->n || j < m;) {
                while (i < l->n && up[l->h[i].o] != l->h[i].o) i++;
                if (i >= l->n && j >= m) break;
                half e;
                if (j >= m) e = l->h[i++];
                else if (i >= l->n) e = M[j++].h;
                else {
                    const half u = l->h[i];
                    const moved w = {u, x < u.o ? x : u.o, x < u.o ? u.o : x, u.k};
                    e = by_moved(&w, M + j) <= 0 ? (i++, u) : M[j++].h;
                }
                if (r && out[r - 1].o == e.o && out[r - 1].k == e.k) out[r - 1].w += e.w; else out[r++] = e;
            }
            if (r > l->cap) { if (own[x]) free(l->h); l->cap = (int)(r + r / 2 + 8), l->h = xa(sizeof(half) * (size_t)l->cap), own[x] = 1; }
            memcpy(l->h, out, sizeof *out * (size_t)r), l->n = (int)r;
        }
        for (int j = 0; j < nj; j++) child[up[J[j]]] = 0, L[J[j]].n = 0;
        int nd = 0, ng = 0, c = 0;   /* who may join next: those not touched as before, the others anew */
        for (int q = 0; q < na; q++) if ((best[A[q]] = heaviest(L + A[q], part)) >= 0) A[ng++] = A[q];
        qsort(A, (size_t)ng, 4, by_int);
        for (int i = 0; i < nc; i++) { const int v = C[i]; if (seen[v] == now_ || up[v] != v) continue; while (c < ng && A[c] < v) D[nd++] = A[c++]; D[nd++] = v; }
        while (c < ng) D[nd++] = A[c++];
        int *t = C;
        C = D, D = t, nc = nd;
    }
    ne = 0;
    for (int v = 0; v < n; v++) for (int i = 0; i < L[v].n; i++) if (L[v].h[i].o > v) E[ne++] = (edge){v, L[v].h[i].o, L[v].h[i].k, L[v].h[i].w};
    for (int v = 0; v < n; v++) if (own[v]) free(L[v].h);
    free(L), free(first), free(out), free(best), free(used), free(seen), free(child), free(C), free(D), free(J), free(A), free(M), free(own);
    return ne;
}
/* flows of the links E0 as flows of the links E they became (or, back: E's flows given out among E0's, each keeping what it had as far as it can). at: a link's place in E, the other way round if under 0 (-1 - place), NOWHERE: joined over */
enum { NOWHERE = INT32_MIN };
static void places(const edge *E0, int64_t n0, const int *id, const int *k, const edge *E, int64_t ne, int n, int *at)   /* id: a node's node in E, k: its number against that one's (nullptr: 0) */
{
    int64_t *row = xa(8 * (size_t)(n + 1));
    for (int64_t i = 0; i < ne; i++) row[E[i].a + 1]++;
    for (int v = 0; v < n; v++) row[v + 1] += row[v];
    for (int64_t i = 0; i < n0; i++) {
        const int a = id ? id[E0[i].a] : E0[i].a, b = id ? id[E0[i].b] : E0[i].b;
        if (a == b) { at[i] = NOWHERE; continue; }
        const edge e = mk(a, b, E0[i].k + (k ? k[E0[i].a] - k[E0[i].b] : 0), 0);
        int64_t lo = row[e.a], hi = row[e.a + 1];
        while (lo < hi) { const int64_t q = (lo + hi) / 2; if (E[q].b < e.b || (E[q].b == e.b && E[q].k < e.k)) lo = q + 1; else hi = q; }
        at[i] = a < b ? (int)lo : -1 - (int)lo;
    }
    free(row);
}
static void flows_to(const int *at, const int *X0, int64_t n0, int *X) { for (int64_t i = 0; i < n0; i++) if (at[i] != NOWHERE) { if (at[i] < 0) X[-1 - at[i]] -= X0[i]; else X[at[i]] += X0[i]; } }
static void flows_back(const edge *E0, const int *at, int *X0, int64_t n0, int *X)   /* X is used up */
{
    for (int64_t i = 0; i < n0; i++) if (at[i] != NOWHERE) { if (at[i] < 0) X[-1 - at[i]] += X0[i]; else X[at[i]] -= X0[i]; }
    for (int64_t i = 0; i < n0; i++) if (at[i] != NOWHERE) {
        const int w = (int)lrintf(fminf(E0[i].w, 1e6f) * 64), j = at[i] < 0 ? -1 - at[i] : at[i], want = X0[i] + (at[i] < 0 ? -X[j] : X[j]), x = want > w ? w : want < -w ? -w : want;
        X[j] -= at[i] < 0 ? X0[i] - x : x - X0[i], X0[i] = x;
    }
}
/* a smaller graph with the same least cost: a node with a link that weighs as much as all its others together has a best place that meets that link (the weighted median of what its links ask for), whatever the
   others do: joined to its neighbour, over and over. Nothing of the numbers goes into it. */
typedef struct {
    const edge *E0;
    int64_t ne0;
    int n, least;   /* joins no more than leave that many nodes */
    float part;     /* of a node's weight, what a link must have to be joined over: a half and more is exact, less a guess */
    edge *E;        /* what is left: r nodes, ne links; to, kt: a node's node there, and its number against that one's; at: places() */
    int64_t ne;
    int r, *to, *kt, *at, *root;   /* root: the node here whose number a node there has */
} shrunk;
static void shrink(shrunk *G)
{
    const int n = G->n;
    int64_t ne = G->ne0;
    int *up = xa(4 * (size_t)n), *k = xa(4 * (size_t)n), *best = xa(4 * (size_t)n), left = n, r = 0;
    float *w = xa(4 * (size_t)n), *top = xa(4 * (size_t)n);
    edge *E = xa(sizeof *E * (size_t)(ne ? ne : 1));
    memcpy(E, G->E0, sizeof *E * (size_t)ne);
    for (int i = 0; i < n; i++) up[i] = i;
    for (int round = 0; round < 60 && left > G->least; round++) {
        memset(w, 0, 4 * (size_t)n), memset(top, 0, 4 * (size_t)n);
        for (int64_t i = 0; i < ne; i++) for (int s = 0; s < 2; s++) { const int v = s ? E[i].b : E[i].a; w[v] += E[i].w; if (E[i].w > top[v]) top[v] = E[i].w, best[v] = (int)i; }
        int joined = 0;
        for (int v = 0; v < n; v++) if (up[v] == v && w[v] > 0 && top[v] >= G->part * w[v]) {   /* v is still a root nobody joined in this round, or its links are not what they were */
            const edge *e = E + best[v];
            const int o = e->a == v ? e->b : e->a;
            if (up[o] != o || (w[o] < 0 && !(WIDE && w[o] == -2))) continue;
            up[v] = o, k[v] = e->a == v ? -e->k : e->k, w[o] = WIDE ? -2 : -1, w[v] = -1, joined++;   /* c[v] = c[o] + k[v] (WIDE: o, which stays, may be joined by more) */
            if (WIDE && left - joined <= G->least) break;
        }
        if (!joined) break;
        left -= joined;
        int64_t m = 0;
        for (int64_t i = 0; i < ne; i++) {   /* (at most one step up: a node joined this round has a root above it) */
            const int a = up[E[i].a], b = up[E[i].b], ka = a == E[i].a ? 0 : k[E[i].a], kb = b == E[i].b ? 0 : k[E[i].b];
            if (a != b) E[m++] = mk(a, b, E[i].k + ka - kb, E[i].w);
        }
        ne = squash(E, m);
        if (joined < left / 32) { ne = few(E, ne, n, up, k, G->part, G->least, round + 1, left); break; }
    }
    free(w), free(top);
    int *id = best, *to = xa(4 * (size_t)n), *kt = xa(4 * (size_t)n);
    for (int v = 0; v < n; v++) r += up[v] == v;
    int *root = xa(4 * (size_t)r);
    r = 0;
    for (int v = 0; v < n; v++) if (up[v] == v) root[r] = v, id[v] = r++;
    for (int64_t i = 0; i < ne; i++) E[i].a = id[E[i].a], E[i].b = id[E[i].b];
    for (int v = 0; v < n; v++) { int o = v, t = 0; while (up[o] != o) t += k[o], o = up[o]; to[v] = id[o], kt[v] = t; }
    free(up), free(k), free(best);
    G->E = realloc(E, sizeof *E * (size_t)(ne ? ne : 1)), G->ne = ne, G->r = r, G->root = root, G->to = to, G->kt = kt, G->at = xa(4 * (size_t)G->ne0);
    places(G->E0, G->ne0, to, kt, G->E, ne, r, G->at);
}
static void dropped(shrunk *G) { free(G->E), free(G->to), free(G->kt), free(G->at), free(G->root), G->E = nullptr; }
static int solved(const shrunk *G, int *c, int *X0, int say)   /* puma there, and its answer here */
{
    int *d = xa(4 * (size_t)G->r), *X = xa(4 * (size_t)G->ne);
    for (int v = 0; v < G->r; v++) d[v] = c[G->root[v]];
    if (say) printf("uw sheets: %d patches, %lld links down to %d, %lld\n", G->n, (long long)G->ne0, G->r, (long long)G->ne), fflush(stdout);
    flows_to(G->at, X0, G->ne0, X);
    const int held = HOLD;
    if (held >= 0) HOLD = G->to[held];
    const int st = G->ne ? puma(G->E, G->ne, G->r, d, X) : 0;
    HOLD = held;
    for (int v = 0; v < G->n; v++) c[v] = d[G->to[v]] + G->kt[v];
    flows_back(G->E0, G->at, X0, G->ne0, X), free(d), free(X);
    return st;
}
/* from coarse to fine: the same graph with ever fewer links joined over, each solved from the one before (or from where it stood, if that is no better), the last one exact. Without it a wide region that must move is a long search.
   settled: it was solved before and little changed: the exact one first. Where that moves nothing, no coarse one could be better, and that is most of them; where it does, its answer stands unless a coarse one beats the start */
static int COARSE = 1, SPARE = 1;   /* SPARE: threads a cut may have for itself: its small graphs are made at the same time */
static shrunk coarser(const edge *E, int64_t ne, int n, int l) { return (shrunk){.E0 = E, .ne0 = ne, .n = n, .part = l == 0 ? .1f : l == 1 ? .2f : l == 2 ? .33f : .50001f, .least = l == 0 ? n / 200 + 100 : l == 1 ? n / 40 : l == 2 ? n / 8 : 0}; }
static void shrink_(int64_t i, void *v) { shrink((shrunk *)v + i); }
static int cut(const edge *E, int64_t ne, int n, int *c, int *X, int say, int settled)   /* X: the links' flow, from which it starts and which it leaves (puma) */
{
    int st = 0, *first = nullptr, *Xf = nullptr;
    const size_t cb = 4 * (size_t)n, xb = 4 * (size_t)ne;
    shrunk G[4];
    for (int l = 0; l < 4; l++) G[l] = coarser(E, ne, n, l);
    if (COARSE && n > 5000) {
        if (settled) {
            first = xa(cb), Xf = xa(xb), memcpy(first, c, cb), memcpy(Xf, X, xb), shrink(G + 3), st = solved(G + 3, first, Xf, say);
            if (!memcmp(first, c, cb)) { memcpy(X, Xf, xb), free(first), free(Xf), dropped(G + 3); return st; }
        }
        int *t = xa(cb), *Xt = xa(xb), better = 0;
        double c0 = cost(E, ne, c);
        if (SPARE > 1) uw_par_on(SPARE < 4 ? SPARE : 4, settled ? 3 : 4, shrink_, G);
        for (int l = 0; l < 3; l++) {
            const double t0 = now();
            if (!G[l].E) shrink(G + l);
            memcpy(t, c, cb), memcpy(Xt, X, xb), st += solved(G + l, t, Xt, 0), dropped(G + l);
            const double c1 = cost(E, ne, t);
            if (VERB) printf("  coarse %d: %.7g -> %.7g (%.1f s)\n", l, c0, c1, now() - t0), fflush(stdout);
            if (c1 < c0) c0 = c1, better = 1, memcpy(c, t, cb), memcpy(X, Xt, xb);
        }
        free(t), free(Xt);
        if (first && !better) memcpy(c, first, cb), memcpy(X, Xf, xb);
        free(first), free(Xf);
        if (settled && !better) { dropped(G + 3); return st; }
    }
    if (!G[3].E) shrink(G + 3);
    st += solved(G + 3, c, X, say), dropped(G + 3);
    return st;
}
static int cut0(const edge *E, int64_t ne, int n, int *c, int say) { int *X = xa(4 * (size_t)ne); const int st = cut(E, ne, n, c, X, say, 0); free(X); return st; }
static int64_t *SA, *SE;   /* a sector's links */
/* the same cost lowered sector by sector: SEC sectors of angle, every second one at a time and in parallel, each solved exactly by puma against its neighbours as they stand (contracted into one node), then
   sectors half a width on, until a round gains under 1 in 1000. Not the least there is over all sets, but each step lowers the same cost. */
typedef struct { const edge *E; int64_t ne; const int *slot; int *c, *X, nsec, first; int64_t *a0; int *lst; int *loc; const int *sec, *old; int *chg, *last, now; char *due; } sjob;   /* old: the numbers as they stood before this half's sectors: some of them are linked to each other, and must not read what the other is just writing */
static void due(int64_t i, void *v)   /* did anything in it, or beside it, change since it was solved? What it changed itself then, no: it was at its best */
{
    const sjob *J = v;
    const int s = J->first + 2 * (int)i, before = J->last[s];
    J->due[s] = J->a0[s + 1] - J->a0[s] > 1 && !before;
    for (int64_t j = SA[s]; j < SA[s + 1] && !J->due[s]; j++) for (int e = 0; e < 2; e++) { const int q = e ? J->E[SE[j]].b : J->E[SE[j]].a; if (J->chg[q] > before || (J->chg[q] == before && J->sec[q] != s)) J->due[s] = 1; }
}
static void sector(int64_t i, void *v)
{
    const sjob *J = v;
    const int s = J->first + 2 * (int)i, n = (int)(J->a0[s + 1] - J->a0[s]);
    const int *V = J->lst + J->a0[s];
    const int before = J->last[s];
    if (n < 2 || !J->due[s]) return;
    J->last[s] = J->now;
    int64_t m = 0, cap = 1024;
    edge *H = xa(sizeof *H * (size_t)cap);
    int *c = xa(4 * (size_t)(n + 1));
    for (int k = 0; k < n; k++) c[k] = J->c[V[k]];
    for (int64_t j = SA[s]; j < SA[s + 1]; j++) {
        const edge *e = J->E + SE[j];
        const int ia = J->sec[e->a] == s, ib = J->sec[e->b] == s;
        if (m == cap) { cap *= 2; H = realloc(H, sizeof *H * (size_t)cap); if (!H) exit(1); }
        H[m++] = ia && ib ? mk(J->loc[e->a], J->loc[e->b], e->k, e->w) : ia ? mk(J->loc[e->a], n, e->k - J->old[e->b], e->w) : mk(n, J->loc[e->b], e->k + J->old[e->a], e->w);
    }
    double sh[65] = {0}, tot = 0, half = 0;   /* all of it by one whole number first, the one its border asks for: the cut would find it, slowly */
    for (int64_t j = 0; j < m; j++) if (H[j].b == n || H[j].a == n) { const int d = (H[j].b == n ? c[n] - H[j].k - c[H[j].a] : c[n] + H[j].k - c[H[j].b]); sh[d < -32 ? 0 : d > 32 ? 64 : d + 32] += H[j].w, tot += H[j].w; }
    int by = 0;
    for (int k = 0; k < 65; k++) { half += sh[k]; if (half >= .5 * tot) { by = k - 32; break; } }
    if (tot > 0 && by) for (int k = 0; k < n; k++) c[k] += by;
    const int64_t m0 = m;
    edge *H0 = xa(sizeof *H * (size_t)m0);
    memcpy(H0, H, sizeof *H * (size_t)m0), m = squash(H, m);
    int *at = xa(4 * (size_t)m0), *x0 = xa(4 * (size_t)m0), *X = xa(4 * (size_t)m);
    for (int64_t j = 0; j < m0; j++) { const edge *e = J->E + SE[SA[s] + j]; const int ia = J->sec[e->a] == s, ib = J->sec[e->b] == s; x0[j] = (ia && ib ? J->loc[e->a] < J->loc[e->b] : ia) ? J->X[SE[SA[s] + j]] : -J->X[SE[SA[s] + j]]; }
    places(H0, m0, nullptr, nullptr, H, m, n + 1, at), flows_to(at, x0, m0, X);
    HOLD = n, cut(H, m, n + 1, c, X, 0, before > 0), HOLD = -1;
    flows_back(H0, at, x0, m0, X);
    for (int64_t j = 0; j < m0; j++) { const edge *e = J->E + SE[SA[s] + j]; const int ia = J->sec[e->a] == s, ib = J->sec[e->b] == s; J->X[SE[SA[s] + j]] = (ia && ib ? J->loc[e->a] < J->loc[e->b] : ia) ? x0[j] : -x0[j]; }
    free(H0), free(at), free(x0), free(X);
    for (int k = 0; k < n; k++) if (J->c[V[k]] != c[k] - c[n]) J->c[V[k]] = c[k] - c[n], J->chg[V[k]] = J->now;
    free(H), free(c);
}
static int sectors(const edge *E, int64_t ne, int n, const int *slot, int slots, int *c, int *X, int S)   /* slot: a node's place round the centre line */
{
    SPARE = uw_threads() / (S / 2) > 1 ? uw_threads() / (S / 2) : 1;
    int *sec = xa(4 * (size_t)n), *loc = xa(4 * (size_t)n), *lst = xa(4 * (size_t)n), rounds = 0, *chg = xa(4 * (size_t)n), *last = xa(8 * (size_t)S), *old = xa(4 * (size_t)n), tick = 1;
    char *todo = xa((size_t)S);
    const double t1 = now();
    for (int i = 0; i < n; i++) chg[i] = 1;
    int64_t *a0 = xa(8 * (size_t)(S + 2));
    double c0 = cost(E, ne, c);
    for (; rounds < 12; rounds++) {
        const double was = c0;
        for (int half = 0; half < 2; half++) {
            for (int i = 0; i < n; i++) sec[i] = (int)(((int64_t)slot[i] * 2 * S / slots + half) / 2 % S);
            memset(a0, 0, 8 * (size_t)(S + 2));
            for (int i = 0; i < n; i++) a0[sec[i] + 1]++;
            for (int k = 0; k < S; k++) a0[k + 1] += a0[k];
            int64_t *f = xa(8 * (size_t)(S + 1));
            memcpy(f, a0, 8 * (size_t)S);
            for (int i = 0; i < n; i++) loc[i] = (int)(f[sec[i]] - a0[sec[i]]), lst[f[sec[i]]++] = i;
            SA = xa(8 * (size_t)(S + 2));
            for (int64_t j = 0; j < ne; j++) { SA[sec[E[j].a] + 1]++; if (sec[E[j].b] != sec[E[j].a]) SA[sec[E[j].b] + 1]++; }
            for (int k = 0; k < S; k++) SA[k + 1] += SA[k];
            SE = xa(8 * (size_t)SA[S]), memcpy(f, SA, 8 * (size_t)S);
            for (int64_t j = 0; j < ne; j++) { SE[f[sec[E[j].a]]++] = j; if (sec[E[j].b] != sec[E[j].a]) SE[f[sec[E[j].b]]++] = j; }
            free(f);
            for (int o = 0; o < 2; o++) { sjob J = {E, ne, slot, c, X, S, o, a0, lst, loc, sec, old, chg, last + half * S, ++tick, todo}; memcpy(old, c, 4 * (size_t)n), uw_par_for(S / 2, due, &J), uw_par_for(S / 2, sector, &J); }
            free(SA), free(SE);
        }
        c0 = cost(E, ne, c);
        printf("uw sheets: %d sectors, round %d: weight times turns %.6g -> %.6g (%.1f s)\n", S, rounds, was, c0, now() - t1), fflush(stdout);
        if (was - c0 < 1e-3 * was) break;
    }
    free(sec), free(loc), free(lst), free(a0), free(chg), free(last), free(old), free(todo), SPARE = 1;
    return rounds + 1;
}
/* further grids' phases (--also), each a witness: what does it count between two places a short way apart? The steps along the way are its own, each under half a turn */
static float *G[4], AGREE = .5f, AGAINST = .8f, ALSOR = 1;
static int NG;
static int8_t *KG[4];   /* sheets it counts from a crossing to the next one out */
static double along(const float *g, int64_t ray, float a, float b)   /* turns from radius a to b on a ray */
{
    const float *q = g + ray * NR;
    const float lo = fminf(a, b) / 3, hi = fmaxf(a, b) / 3;
    const int i0 = (int)lo, i1 = (int)fminf(hi, NR - 2);
    if (i1 + 1 >= NR) return NAN;
    double s = 0;
    for (int i = i0; i <= i1; i++) { const double d = wr(q[i + 1] - q[i]), u = fmax(lo, i), v = fmin(hi, i + 1); if (v > u) s += d * (v - u); }
    return b > a ? s : -s;
}
static float ROOM = 1, *GAPM;   /* the usual distance to the next crossing, around a crossing on its ray */
static void usual(int64_t r, void *v)
{
    (void)v;
    for (int64_t p = RAY[r]; p + 1 < RAY[r + 1]; p++) {
        float g[17];
        int n = 0;
        for (int64_t q = p - 7 < RAY[r] ? RAY[r] : p - 7; q <= p + 7 && q + 1 < RAY[r + 1]; q++) if (q != p) { const float d = R[q + 1] - R[q]; int k = n++; while (k && g[k - 1] > d) g[k] = g[k - 1], k--; g[k] = d; }
        GAPM[p] = n > 3 ? g[n / 2] : 0;
    }
}
static float UPW = 0;
/* what the step to the next crossing out weighs: more where the gap is a usual one (no room for a sheet between), less where another sheet would fit */
static float stepw(int64_t p, float wrad, float far)
{
    const float d = R[p + 1] - R[p], w = d > far ? .3f * wrad : wrad;
    if (ROOM == 1 || !GAPM || !(GAPM[p] > 0)) return w;
    const float x = d / GAPM[p];
    return x > .5f && x < 1.4f ? w * ROOM : x > 1.8f && d <= far ? .3f * w : w;
}
static link_ *GL;
static int64_t GN;
static void witness(int64_t c, void *v)
{
    (void)v;
    const int64_t e = (c + 1) * 65536 < GN ? (c + 1) * 65536 : GN;
    for (int64_t i = c * 65536; i < e; i++) for (int k = 0; k < NG; k++) {
        link_ *l = GL + i;
        const int64_t a = NRAY[l->a], b = NRAY[l->b];
        const float *g = G[k], q = R[l->a] / 3;
        const int j = (int)fminf(q, NR - 2);
        const float u = g[a * NR + j] + (q - (float)j) * wr(g[a * NR + j + 1] - g[a * NR + j]), w = g[b * NR + j] + (q - (float)j) * wr(g[b * NR + j + 1] - g[b * NR + j]);
        const double d = fabs(wr(w - u) + along(g, b, R[l->a], R[l->b]));   /* over to the next ray at one radius, then along it: 0 on a sheet that goes on, 1 if it is another */
        if (isfinite(d)) l->w *= d < .25 ? 1 + AGREE * (float)(1 - 4 * d) : d > .6 ? 1 - AGAINST : 1 - AGAINST * (float)((d - .25) / .35);
    }
}
static void counts(int64_t r, void *v)
{
    (void)v;
    for (int k = 0; k < NG; k++) for (int64_t p = RAY[r]; p + 1 < RAY[r + 1]; p++) { const double d = along(G[k], r, R[p], R[p + 1]); KG[k][p] = isfinite(d) && fabs(d - rint(d)) < .3 && fabs(d) < 9 ? (int8_t)lrint(d) : -99; }
}
typedef struct { int64_t k; int i; } keyed;
static int by_k(const void *a, const void *b) { const keyed *x = a, *y = b; return x->k != y->k ? (x->k > y->k) - (x->k < y->k) : (x->i > y->i) - (x->i < y->i); }
/* how far the phase has come at r between crossings a and b, 0 .. 1 (steep in papyrus, flat in a gap) */
static float gat(const float *g, float r) { const float q = fminf(r / 3, NR - 1.001f); const int k = (int)q; return g[k] + (q - (float)k) * (g[k + 1] - g[k]); }
static float between(const float *g, float a, float b, float r)
{
    const float x = gat(g, a), y = gat(g, b);
    return y - x > .5f ? fminf(fmaxf((gat(g, r) - x) / (y - x), 0), 1) : (r - a) / (b - a);
}
int cmd_sheets(int argc, char **argv);
/* the fragments' way (--stack): patches joined to pieces, the pair with the most weight for one number (its votes less all others) first, the votes added up as the pieces grow; refused for good where on more than CONF of the smaller piece's
   crossings the joined piece would lie twice on a ray with one number, or its numbers run against the radius. pt: a crossing's patch, mm: its own part of the number. Leaves CU, CC (cfind) as the pieces; returns their count. */
static float CONF = .01f;
static int64_t NREF;
static int *PH, *PN, *PT_, *MM_;   /* a piece's patches */
static int64_t *PA_, *PL_;
static int against(int a, int b, int k, int64_t lim)   /* b's numbers + k in a's: do more than lim of b's crossings contradict a's? */
{
    int64_t bad = 0;
    for (int q = PH[b]; q >= 0; q = PN[q]) {
        int cq;
        cfind(q, &cq);
        for (int64_t j = PA_[q]; j < PA_[q + 1]; j++) {
            const int64_t p = PL_[j], r = NRAY[p];
            const int no = k + cq + MM_[p];
            int wrong = 0;
            for (int d = -1; d <= 1 && !wrong; d += 2) for (int64_t o = p + d, n = 0; o >= RAY[r] && o < RAY[r + 1] && n < 6; o += d, n++) {
                int co;
                if (cfind(PT_[o], &co) != a) continue;
                wrong = d * (co + MM_[o] - no) <= 0;
                break;
            }
            if (wrong && ++bad > lim) return 1;
        }
    }
    return 0;
}
static int stackup(const edge *H, int64_t h, int n, int *pt, int *mm)
{
    PT_ = pt, MM_ = mm, PA_ = xa(8 * (size_t)(n + 1)), PL_ = xa(8 * (size_t)NN), PH = xa(4 * (size_t)n), PN = xa(4 * (size_t)n);
    int64_t *sz = xa(8 * (size_t)n), *fl = xa(8 * (size_t)n);
    int *tail = xa(4 * (size_t)n), *best = xa(4 * (size_t)n), *st = xa(4 * (size_t)n), left = n, rounds = 0;
    for (int64_t i = 0; i < NN; i++) PA_[pt[i] + 1]++;
    for (int i = 0; i < n; i++) sz[i] = PA_[i + 1], PA_[i + 1] += PA_[i], PH[i] = tail[i] = CU[i] = i, CC[i] = 0, PN[i] = -1;
    for (int64_t i = 0; i < NN; i++) PL_[PA_[pt[i]] + fl[pt[i]]++] = i;
    edge *E = xa(sizeof *E * (size_t)h), *B = xa(sizeof *B * (size_t)h);
    int64_t ne = h;
    memcpy(E, H, sizeof *E * (size_t)h);
    for (; rounds < 1000; rounds++) {
        int64_t nb = 0, done = 0;
        for (int64_t i = 0; i < ne;) {
            int64_t j = i, b = i;
            double all = 0;
            int no = 0;
            for (; j < ne && E[j].a == E[i].a && E[j].b == E[i].b; j++) { all += E[j].w; no |= abs(E[j].k) == 1 << 20; if (E[j].w > E[b].w) b = j; }
            B[nb] = E[b], B[nb].w = no ? -1 : (float)(2. * E[b].w - all);
            if (B[nb].w > 0) nb++;
            i = j;
        }
        if (!nb) break;
        qsort(B, (size_t)nb, sizeof *B, by_ew);
        for (int i = 0; i < n; i++) best[i] = -1;
        for (int64_t i = 0; i < nb; i++) { if (best[B[i].a] < 0) best[B[i].a] = (int)i; if (best[B[i].b] < 0) best[B[i].b] = (int)i; }
        int64_t nr = 0;
        for (int i = 0; i < n; i++) st[i] = 0;
        for (int64_t i = 0; i < nb; i++) if (best[B[i].a] == i || best[B[i].b] == i) {   /* the best of one of them: that one goes into the other, which may take any number a round */
            int a = B[i].a, b = B[i].b, k = B[i].k;   /* c_b = c_a + k */
            if (best[b] != i || (best[a] == i && sz[a] < sz[b])) { const int t = a; a = b, b = t, k = -k; }
            if (st[b] || st[a] == 2) continue;
            if (against(a, b, k, (int64_t)(CONF * (float)(sz[a] < sz[b] ? sz[a] : sz[b])) > 2 ? (int64_t)(CONF * (float)(sz[a] < sz[b] ? sz[a] : sz[b])) : 2)) { B[nr++] = mk(a, b, 1 << 20, 1e12f), NREF++; continue; }
            CU[b] = a, CC[b] = k, sz[a] += sz[b], PN[tail[a]] = PH[b], tail[a] = tail[b], PH[b] = -1, st[a] = 1, st[b] = 2, done++, left--;
        }
        if (!done && !nr) break;
        int64_t k = 0;
        for (int64_t i = 0; i < ne; i++) { int ca, cb; const int a = cfind(E[i].a, &ca), b = cfind(E[i].b, &cb); if (a != b) E[k++] = mk(a, b, E[i].k == 1 << 20 || E[i].k == -(1 << 20) ? E[i].k : E[i].k + ca - cb, E[i].w); }
        /* a refusal: a vote for a number no one can take, heavier than all */
        E = realloc(E, sizeof *E * (size_t)(k + nr + 1)), B = nr + k > h ? realloc(B, sizeof *B * (size_t)(k + nr + 1)) : B;
        if (!E || !B) exit(1);
        for (int64_t i = 0; i < nr; i++) { int ca, cb; const int a = cfind(B[i].a, &ca), b = cfind(B[i].b, &cb); if (a != b) E[k++] = mk(a, b, 1 << 20, 1e12f); }
        ne = squash(E, k);
        if (VERB) printf("  round %d: %d pieces, %lld joined, %lld refused, %lld links\n", rounds, left, (long long)done, (long long)nr, (long long)ne), fflush(stdout);
    }
    free(E), free(B), free(PA_), free(PL_), free(PH), free(PN), free(sz), free(fl), free(tail), free(best), free(st);
    printf("uw sheets: stack: %d patches to %d pieces in %d rounds, %lld joins refused\n", n, left, rounds, (long long)NREF), fflush(stdout);
    return left;
}
int cmd_sheets(int argc, char **argv)
{
    if (argc < 6) return fprintf(stderr, "usage: uw sheets S.npy ZA ZB OUT.npy [options]: the head of uwsheets.c\n"), 2;
    if (!uw_grid()) return 2;
    float SAME = .35f, WRAD = 1, FAR = 40;
    int moves = 30, MIN = 1, LEVEL = 1;
    int BLK = 0, SHAPE = 1;
    float WSAME = 1;
    float NEARW = .5f, CTW = 1;
    const char *norm = nullptr, *nodes = nullptr, *graph = nullptr, *also[4];
    int SECT = 0, SEC2 = 0, POL = 0, STACK = 0;
    for (int i = 6; i + 1 < argc; i += 2) {
        const char *a = argv[i], *v = argv[i + 1];
        if (!strcmp(a, "--sense")) SENSE = atof(v);
        else if (!strcmp(a, "--same")) SAME = (float)atof(v);
        else if (!strcmp(a, "--far")) FAR = (float)atof(v);
        else if (!strcmp(a, "--wrad")) WRAD = (float)atof(v);
        else if (!strcmp(a, "--moves")) moves = atoi(v);
        else if (!strcmp(a, "--min")) MIN = atoi(v);
        else if (!strcmp(a, "--level")) LEVEL = atoi(v);
        else if (!strcmp(a, "--norm")) norm = v;
        else if (!strcmp(a, "--nodes")) nodes = v;
        else if (!strcmp(a, "--graph")) graph = v;
        else if (!strcmp(a, "--also") && NG < 4) also[NG++] = v;
        else if (!strcmp(a, "--agree")) AGREE = (float)atof(v);
        else if (!strcmp(a, "--against")) AGAINST = (float)atof(v);
        else if (!strcmp(a, "--alsor")) ALSOR = (float)atof(v);
        else if (!strcmp(a, "--sectors")) { SECT = atoi(v); const char *q = strchr(v, ','); SEC2 = q ? atoi(q + 1) : 0; }
        else if (!strcmp(a, "--then")) POL = atoi(v);
        else if (!strcmp(a, "--verb")) VERB = atoi(v);
        else if (!strcmp(a, "--stack")) STACK = atoi(v);
        else if (!strcmp(a, "--up")) UPW = (float)atof(v);
        else if (!strcmp(a, "--room")) ROOM = (float)atof(v);
        else if (!strcmp(a, "--conf")) CONF = (float)atof(v);
        else if (!strcmp(a, "--coarse")) COARSE = atoi(v);
        else if (!strcmp(a, "--shape")) SHAPE = atoi(v);
        else if (!strcmp(a, "--patch")) BLK = atoi(v);
        else if (!strcmp(a, "--wsame")) WSAME = (float)atof(v);
        else if (!strcmp(a, "--ctw")) CTW = (float)atof(v);
        else if (!strcmp(a, "--near")) NEARW = (float)atof(v);
        else return fprintf(stderr, "uw sheets: option %s\n", a), 2;
    }
    const double t0 = now();
    const int64_t z0 = (atoll(argv[3]) - GZ0) / 8, z1 = (atoll(argv[4]) - GZ0) / 8;
    NZ = z1 - z0 + 1;
    if (z0 < 0 || z1 >= NZA || NZ < 1) return fprintf(stderr, "uw sheets: z outside the grid\n"), 2;
    const int64_t RN = NZ * NT, NC = RN * NR;
    F = xa(4 * (size_t)NC);
    FILE *f = fopen(argv[2], "rb");
    unsigned char hd[10];
    if (!f || fread(hd, 1, 10, f) != 10 || fseeko(f, 10 + hd[8] + 256 * hd[9] + z0 * NT * NR * 4, SEEK_SET) || fread(F, 4, (size_t)NC, f) != (size_t)NC) return fprintf(stderr, "uw sheets: cannot read %s\n", argv[2]), 1;
    fclose(f);
    for (int64_t i = 0; i < NC; i++) F[i] -= (float)(SENSE * (double)(i / NR % NT) / NT);
    for (int k = 0; k < NG; k++) {
        G[k] = xa(4 * (size_t)NC);
        if (!(f = fopen(also[k], "rb")) || fread(hd, 1, 10, f) != 10 || fseeko(f, 10 + hd[8] + 256 * hd[9] + z0 * NT * NR * 4, SEEK_SET) || fread(G[k], 4, (size_t)NC, f) != (size_t)NC) return fprintf(stderr, "uw sheets: cannot read %s\n", also[k]), 1;
        fclose(f);
        for (int64_t i = 0; i < NC; i++) G[k][i] -= (float)(SENSE * (double)(i / NR % NT) / NT);
    }
    if (norm) {
        float **to[3] = {&DN[0], &DN[1], &CN};
        if (!(f = fopen(norm, "rb"))) return fprintf(stderr, "uw sheets: no %s\n", norm), 1;
        for (int k = 0; k < 3; k++) if (*to[k] = xa(4 * (size_t)NC), fread(*to[k], 4, (size_t)NC, f) != (size_t)NC) return fprintf(stderr, "uw sheets: %s does not hold 3 x %lld floats\n", norm, (long long)NC), 1;
        fclose(f);
    }
    /* crossings */
    RAY = xa(8 * (size_t)(RN + 1));
    for (int pass = 0; pass < 2; pass++) {
        int64_t n = 0;
        for (int64_t r = 0; r < RN; r++) {
            RAY[r] = n;
            for (int k = 1; k + 1 < NR; k++) {
                const float a = F[r * NR + k], d = wr(F[r * NR + k + 1] - a), u = a - floorf(a);
                if (d > 0 && u + d >= 1) { if (pass) R[n] = 3 * ((float)k + (1 - u) / d), NRAY[n] = r, LV[n] = (int)floorf(a) + 1; n++; }
            }
        }
        RAY[RN] = n;
        if (!pass) NN = n, R = xa(4 * (size_t)n), NRAY = xa(8 * (size_t)n), LV = xa(4 * (size_t)n);
    }
    UP = xa(4 * (size_t)NN), NXT = xa(4 * (size_t)NN), TAIL = xa(4 * (size_t)NN), SZ = xa(4 * (size_t)NN), M = xa(4 * (size_t)NN);
    for (int i = 0; i < NN; i++) UP[i] = TAIL[i] = i, NXT[i] = -1, SZ[i] = 1;
    /* same-sheet links */
    link_ *L = xa(sizeof *L * (size_t)(6 * NN));
    int64_t nl = 0;
    for (int64_t p = 0; p < NN; p++) for (int a = 0; a < 2; a++) {
        const int64_t ray = NRAY[p], z = ray / NT, t = ray % NT;
        if (a && z + 1 >= NZ) continue;
        const int64_t o = a ? ray + NT : z * NT + (t + 1) % NT;
        const int wrap_ = !a && t == NT - 1, l = LEVEL > 0 ? same_level(o, R[p], LV[p] + (wrap_ ? (SENSE < 0 ? -1 : 1) : 0)) : -1;
        const float sure = CN ? CTW * fminf(1, lerp(CN, ray, R[p]) / .4f) : 0, go = CN ? lerp(DN[a], ray, R[p]) : 0;   /* the CT's word: the sheet goes to R + go */
        int n = -1;
        float wn = 0;
        if (sure > .1f) {
            n = near_(o, R[p] + go);
            if (n >= 0 && near_(ray, R[n] - go) != p) n = -1;
            if (n >= 0) wn = sure * (1 - 2.5f * fabsf(R[n] - R[p] - go) / (.5f * (spacing((int)p) + spacing(n))));
            if (!(wn > 0)) n = -1;
        }
        if (l >= 0) {   /* the turn goes on in the field as given (the tiles' own steps, unwrapped): surer the less the radius strays from where the CT sends it (as far as that is sure), against the spacing */
            const float j = fabsf(R[l] - R[p] - fminf(1, sure) * go) / (.5f * (spacing((int)p) + spacing(l)));
            float w = 1 / (1 + j);
            if (n == l) w += wn, n = -1;
            else if (n >= 0) w *= 1 - fminf(.9f, wn);
            if (j < 3) L[nl++] = (link_){(int)p, l, w, (int8_t)wrap_};
        }
        if (n >= 0) L[nl++] = (link_){(int)p, n, wn, (int8_t)wrap_};
        const int q = NEARW > 0 || LEVEL <= 0 ? near_(o, R[p]) : -1;
        if (q < 0 || q == l || near_(ray, R[q]) != p) continue;
        const float e = fmaxf(fabsf(wr(phase_at(o, R[p]))), fabsf(wr(phase_at(ray, R[q]))));
        if (!(e < SAME)) continue;
        L[nl++] = (link_){(int)p, q, (1 - 2 * e) * (LEVEL > 0 ? NEARW : 1), (int8_t)wrap_};
    }
    if (ROOM != 1 || UPW > 0) GAPM = xa(4 * (size_t)NN), uw_par_for(RN, usual, nullptr);
    if (NG) {
        GL = L, GN = nl, uw_par_for((nl + 65535) / 65536, witness, nullptr);
        for (int k = 0; k < NG; k++) KG[k] = xa((size_t)NN);
        uw_par_for(RN, counts, nullptr);
        int64_t one = 0, un = 0, all = 0;
        for (int64_t r = 0; r < RN; r++) for (int64_t p = RAY[r]; p + 1 < RAY[r + 1]; p++) for (int k = 0; k < NG; k++) all++, one += KG[k][p] == 1, un += KG[k][p] == -99;
        printf("uw sheets: %d further grids; from a crossing to the next they count one sheet at %.2f %%, something else at %.2f %%, unclear %.2f %%\n", NG, 100. * (double)one / (double)all, 100. * (double)(all - one - un) / (double)all, 100. * (double)un / (double)all);
    }
    qsort(L, (size_t)nl, sizeof *L, by_w);
    printf("uw sheets: %lld crossings on %lld rays, %lld same-sheet links (%.1f s)\n", (long long)NN, (long long)RN, (long long)nl, now() - t0), fflush(stdout);
    NO = xa(sizeof *NO * NOH);
    int64_t nv = 0, loops = 0;
    for (int64_t i = 0; i < nl; i++) {
        int ma, mb;
        const int a = find(L[i].a, &ma), b = find(L[i].b, &mb);   /* b's unwound turn: ma + L.m = mb + shift */
        if (a == b) { if (mb != ma + L[i].m) loops++; else L[i].w = -L[i].w; continue; }
        const int s = ma + L[i].m - mb, sb = SZ[a] >= SZ[b];
        if (refused(a, b, s, 0)) { nv++; continue; }
        if (clash(sb ? b : a, sb ? a : b, sb ? s : -s, 0)) { refused(a, b, s, 1), nv++; continue; }
        unite(sb ? a : b, sb ? b : a, sb ? s : -s), L[i].w = -L[i].w;
    }
    int64_t np = 0, big = 0;
    int *id = xa(4 * (size_t)NN), mx = 0, m;
    for (int i = 0; i < NN; i++) if (UP[i] == i) { np++; if (SZ[i] > mx) mx = SZ[i]; if (SZ[i] >= 1000) big += SZ[i]; }
    printf("uw sheets: %lld pieces, the largest %d nodes, %.1f %% of nodes in pieces of 1000 and more; %lld joints refused, %lld loops that do not close (%.1f s)\n", (long long)np, mx, 100. * (double)big / (double)NN, (long long)nv, (long long)loops, now() - t0), fflush(stdout);
    /* links between pieces: S_b - S_a = k with S = c + SENSE (t / NT + m) -> c_b - c_a = k - SENSE (m_b - m_a [- 1 across angle 0 for the raw angle]) */
    edge *E = xa(sizeof *E * (size_t)(nl + (1 + NG) * NN + 1));
    int64_t ne = 0;
    for (int i = 0; i < NN; i++) id[i] = find(i, &m);
    const int sg = SENSE < 0 ? -1 : 1;
    for (int64_t i = 0; i < nl; i++) if (L[i].w > 0) {
        int ma, mb;
        const int a = find(L[i].a, &ma), b = find(L[i].b, &mb);
        if (a != b) E[ne++] = mk(a, b, -sg * (mb - ma - L[i].m), L[i].w);   /* the same sheet: S goes on evenly, angle ma + L.m */
    }
    for (int64_t r = 0; r < RN; r++) for (int64_t p = RAY[r]; p + 1 < RAY[r + 1]; p++) {
        int ma, mb;
        const int a = find((int)p, &ma), b = find((int)p + 1, &mb);
        if (a != b) E[ne++] = mk(a, b, 1 - sg * (mb - ma), stepw(p, WRAD, FAR));
        for (int k = 0; k < NG && a != b; k++) if (KG[k][p] != -99) E[ne++] = mk(a, b, KG[k][p] - sg * (mb - ma), ALSOR * (R[p + 1] - R[p] > FAR ? .3f * WRAD : WRAD));
    }
    int64_t npair = nl;
    ne = squash(E, ne);
    edge *E0 = xa(sizeof *E * (size_t)ne);
    const int64_t ne0 = ne;
    memcpy(E0, E, sizeof *E * (size_t)ne);
    CU = xa(4 * (size_t)NN), CC = xa(4 * (size_t)NN);
    for (int i = 0; i < NN; i++) CU[i] = i;
    int *seen = xa(4 * (size_t)NN), rounds = 0, loose = 0;
    edge *B = xa(sizeof *B * (size_t)ne);
    for (;; rounds++) {   /* the clearest pairs of a round, each cluster once */
        int64_t nb = 0, done = 0;
        for (int64_t i = 0; i < ne;) {
            int64_t j = i, b = i;
            float all = 0;
            for (; j < ne && E[j].a == E[i].a && E[j].b == E[i].b; j++) { all += E[j].w; if (E[j].w > E[b].w) b = j; }
            B[nb] = E[b], B[nb].w = 2 * E[b].w - all;
            if (B[nb].w > 0 || loose) nb++;
            i = j;
        }
        if (!nb && !loose) { loose = 1; continue; }   /* no clear pair left: on the best vote there is, or the clusters would have no number against each other */
        if (!nb) break;
        loose = 0;
        qsort(B, (size_t)nb, sizeof *B, by_ew);
        for (int64_t i = 0; i < nb; i++) {   /* seen: 2 round + 1: took others in, + 2: went into another. A cluster takes any number a round, and goes only if it took none */
            const int r1 = 2 * rounds + 1, r2 = r1 + 1;
            int a = B[i].a, b = B[i].b, k = B[i].k;
            if (seen[a] == r2 || seen[b] == r2 || (seen[a] == r1 && seen[b] == r1)) continue;
            if (seen[b] == r1) { const int t = a; a = b, b = t, k = -k; }
            seen[a] = r1, seen[b] = r2, CU[b] = a, CC[b] = k, done++;
        }
        int64_t k = 0;
        for (int64_t i = 0; i < ne; i++) { int ca, cb; const int a = cfind(E[i].a, &ca), b = cfind(E[i].b, &cb); if (a != b) E[k++] = mk(a, b, E[i].k + ca - cb, E[i].w); }
        ne = squash(E, k);
        if (!done || rounds > 400) break;
    }
    int *c = xa(4 * (size_t)NN);
    int64_t ncl = 0;
    for (int i = 0; i < NN; i++) if (UP[i] == i) { cfind(i, &c[i]); ncl += CU[i] == i; }
    double bad = 0, all = 0;
    for (int64_t i = 0; i < ne0; i++) all += E0[i].w, bad += E0[i].w * (c[E0[i].b] - c[E0[i].a] != E0[i].k);
    printf("uw sheets: %lld links between pieces; %lld clusters after %d rounds, %.2f %% of the weight not met (%.1f s)\n", (long long)ne0, (long long)ncl, rounds, 100 * bad / all, now() - t0), fflush(stdout);
    /* single pieces move */
    int64_t *at = xa(8 * (size_t)(NN + 1));
    for (int64_t i = 0; i < ne0; i++) at[E0[i].a + 1]++, at[E0[i].b + 1]++;
    for (int64_t i = 0; i < NN; i++) at[i + 1] += at[i];
    int64_t *adj = xa(8 * (size_t)(2 * ne0)), *fi = xa(8 * (size_t)NN), nm = 0;
    for (int64_t i = 0; i < ne0; i++) adj[at[E0[i].a] + fi[E0[i].a]++] = i, adj[at[E0[i].b] + fi[E0[i].b]++] = i;
    int s = 0;
    for (; s < moves; s++) {
        int64_t mv = 0;
        for (int i = 0; i < NN; i++) if (UP[i] == i && at[i + 1] > at[i]) {
            float h[9] = {0};
            for (int64_t q = at[i]; q < at[i + 1]; q++) { const edge *e = E0 + adj[q]; const int d = (e->a == i ? c[e->b] - e->k : c[e->a] + e->k) - c[i]; if (abs(d) <= 4) h[d + 4] += e->w; }
            int b = 4;
            for (int k = 0; k < 9; k++) if (h[k] > h[b] * 1.0001f) b = k;
            if (b != 4) c[i] += b - 4, mv++;
        }
        nm += mv;
        if (!mv) break;
    }
    bad = 0;
    for (int64_t i = 0; i < ne0; i++) bad += E0[i].w * (c[E0[i].b] - c[E0[i].a] != E0[i].k);
    printf("uw sheets: %lld moves in %d sweeps, %.2f %% of the weight not met (%.1f s)\n", (long long)nm, s, 100 * bad / all, now() - t0), fflush(stdout);
    /* patches: a piece's nodes of BLK z nodes by 4 BLK angles, each its own number; every link counts, those inside a piece too */
    int *pt = nullptr, *cp = nullptr;
    if (BLK > 0) {
        keyed *K = xa(sizeof *K * (size_t)NN);
        for (int64_t i = 0; i < NN; i++) {
            int mi;
            const int a = find((int)i, &mi);
            const int64_t z = NRAY[i] / NT / BLK, u = ((NRAY[i] % NT) + (int64_t)(mi + 512) * NT) / (4 * BLK);
            K[i] = (keyed){((int64_t)a << 32) ^ (z << 20) ^ u, (int)i};
        }
        /* (the key's parts do not overlap: z under 2^11 blocks, u under 2^20) */
        qsort(K, (size_t)NN, sizeof *K, by_k);
        pt = xa(4 * (size_t)NN);
        int n = 0;
        for (int64_t i = 0; i < NN; i++) n += i && K[i].k != K[i - 1].k, pt[K[i].i] = n;
        n++, cp = xa(4 * (size_t)n);
        for (int i = 0; i < NN; i++) cp[pt[i]] = c[find(i, &m)];
        free(K);
        edge *H = xa(sizeof *H * (size_t)(npair + (UPW > 0 ? 3 + NG : 1 + NG) * NN));
        int64_t h = 0;
        for (int64_t i = 0; i < npair; i++) {
            int ma, mb;
            find(L[i].a, &ma), find(L[i].b, &mb);
            if (pt[L[i].a] != pt[L[i].b]) H[h++] = mk(pt[L[i].a], pt[L[i].b], -sg * (mb - ma - L[i].m), WSAME * fabsf(L[i].w));
        }
        for (int64_t r = 0; r < RN; r++) for (int64_t p = RAY[r]; p + 1 < RAY[r + 1]; p++) {
            int ma, mb;
            find((int)p, &ma), find((int)p + 1, &mb);
            if (pt[p] != pt[p + 1]) H[h++] = mk(pt[p], pt[p + 1], 1 - sg * (mb - ma), stepw(p, WRAD, FAR));
            if (UPW > 0 && pt[p] != pt[p + 1] && !(GAPM && GAPM[p] > 0 && R[p + 1] - R[p] < .5f * GAPM[p])) {   /* UP max(0, k - d) for d = c_b - c_a, of links only: |d - k| + |d - k - 6| is 6 between, so half of |d - k| less a slope, up to 6 turns skipped */
                const int k1 = 1 - sg * (mb - ma);
                H[h++] = mk(pt[p], pt[p + 1], k1, UPW / 2), H[h++] = mk(pt[p], pt[p + 1], k1 + 6, UPW / 2);
            }
            for (int k = 0; k < NG && pt[p] != pt[p + 1]; k++) if (KG[k][p] != -99) H[h++] = mk(pt[p], pt[p + 1], KG[k][p] - sg * (mb - ma), ALSOR * (R[p + 1] - R[p] > FAR ? .3f * WRAD : WRAD));
        }
        h = squash(H, h);
        double tot = 0;
        for (int64_t i = 0; i < h; i++) tot += H[i].w;
        const double b0 = cost(H, h, cp);
        int st;
        if (STACK) {
            int *mm = xa(4 * (size_t)NN), *q = xa(4 * (size_t)n), *pc = xa(4 * (size_t)n), *cq = xa(4 * (size_t)n);
            int64_t *pz = xa(8 * (size_t)n), g = 0;
            for (int64_t i = 0; i < NN; i++) find((int)i, &mm[i]), mm[i] *= (int)SENSE, pz[pt[i]]++;
            stackup(H, h, n, pt, mm);
            for (int i = 0; i < n; i++) q[i] = -1;
            for (int i = 0; i < n; i++) { int o; const int r = cfind(i, &o); if (q[r] < 0 || pz[i] > pz[q[r]]) q[r] = i; }
            edge *J = xa(sizeof *J * (size_t)h);
            for (int64_t i = 0; i < h; i++) {
                int oa, ob;
                const int a = cfind(H[i].a, &oa), b = cfind(H[i].b, &ob);
                if (a != b) J[g++] = mk(a, b, H[i].k + oa - ob, H[i].w);
            }
            g = squash(J, g);
            for (int i = 0; i < n; i++) if (q[i] >= 0) { int o; cfind(q[i], &o), pc[i] = cp[q[i]] - o; }
            printf("uw sheets: pieces' numbers: off by weight %.4f", cost(J, g, pc) / tot);
            st = cut0(J, g, n, pc, 1);
            printf(" -> %.4f\n", cost(J, g, pc) / tot);
            for (int i = 0; i < n; i++) { int o; const int r = cfind(i, &o); cp[i] = pc[r] + o; }
            if (STACK == 2) st += cut0(H, h, n, cp, 1);
            free(mm), free(q), free(pc), free(cq), free(pz), free(J);
        } else if (SECT > 1) {
            int *slot = xa(4 * (size_t)n), *X = xa(4 * (size_t)h);
            for (int64_t i = 0; i < NN; i++) slot[pt[i]] = (int)(NRAY[i] % NT);
            st = sectors(H, h, n, slot, NT, cp, X, SECT & ~1);
            if (SEC2 > 1) st += sectors(H, h, n, slot, NT, cp, X, SEC2 & ~1);
            free(slot);
            if (POL) { const double t1 = now(); st += cut(H, h, n, cp, X, 1, 0), printf("uw sheets: all at once from there: %.6g (%.1f s)\n", cost(H, h, cp), now() - t1); }
            free(X);
        } else st = cut0(H, h, n, cp, 1);
        printf("uw sheets: %d patches, %lld links; turns off by weight %.4f -> %.4f in %d cuts (%.1f s)\n", n, (long long)h, b0 / tot, cost(H, h, cp) / tot, st, now() - t0), fflush(stdout);
        if (graph) {   /* for uw join: "uwg1 patches links crossings", the links (a, b, k: int32, w: float), a crossing's patch (int32) and its own part of the number (int8) */
            int8_t *mm = xa((size_t)NN);
            for (int64_t i = 0; i < NN; i++) find((int)i, &m), mm[i] = (int8_t)((int)SENSE * m);
            if (!(f = fopen(graph, "wb")) || fprintf(f, "uwg1 %d %lld %lld\n", n, (long long)h, (long long)NN) < 0 || fwrite(H, sizeof *H, (size_t)h, f) != (size_t)h || fwrite(pt, 4, (size_t)NN, f) != (size_t)NN || fwrite(mm, 1, (size_t)NN, f) != (size_t)NN || fclose(f)) return fprintf(stderr, "uw sheets: cannot write %s\n", graph), 1;
            free(mm);
        }
        free(H);
    }
    if (nodes) {   /* the crossings themselves: "uwx1 ZA NZ NT SENSE", [NZ NT + 1] int64 first node of a ray, a node's radius f32, its sheet's number i32: S there = number + SENSE angle / 2 pi */
        int *no = xa(4 * (size_t)NN);
        for (int64_t i = 0; i < NN; i++) { const int a = find((int)i, &m); no[i] = (cp ? cp[pt[i]] : c[a]) + (int)SENSE * m; }
        if (!(f = fopen(nodes, "wb")) || fprintf(f, "uwx1 %lld %lld %d %d\n", (long long)(GZ0 + 8 * z0), (long long)NZ, NT, (int)SENSE) < 0 || fwrite(RAY, 8, (size_t)RN + 1, f) != (size_t)RN + 1 || fwrite(R, 4, (size_t)NN, f) != (size_t)NN || fwrite(no, 4, (size_t)NN, f) != (size_t)NN || fclose(f))
            return fprintf(stderr, "uw sheets: cannot write %s\n", nodes), 1;
        free(no);
    }
    if (!strcmp(argv[5], "-")) return printf("uw sheets: %.1f s in all\n", now() - t0), 0;
    /* the field */
    for (int64_t r = 0; r < RN; r++) {
        float *o = F + r * NR, pr = -1, pS = 0, g[NR];
        int k = 0;
        g[0] = 0;
        for (int i = 1; i < NR; i++) { const float d = wr(o[i] - o[i - 1]); g[i] = g[i - 1] + (d == d ? d : 0); }   /* the net's phase along the ray, unwrapped */
        for (int64_t p = RAY[r]; p < RAY[r + 1]; p++) {
            int mp;
            const int a = find((int)p, &mp);
            if (SZ[a] < MIN) continue;
            const float S = (float)((cp ? cp[pt[p]] : c[a]) + SENSE * ((double)(r % NT) / NT + mp));
            for (; k < NR && 3.f * (float)k <= R[p]; k++) o[k] = pr < 0 ? S - (R[p] - 3.f * (float)k) * .04f : pS + (S - pS) * (SHAPE ? between(g, pr, R[p], 3.f * (float)k) : (3.f * (float)k - pr) / (R[p] - pr));
            pr = R[p], pS = S;
        }
        for (; k < NR; k++) o[k] = pr < 0 ? NAN : pS + (3.f * (float)k - pr) * .04f;
    }
    if (!(f = fopen(argv[5], "wb"))) return fprintf(stderr, "uw sheets: cannot write %s\n", argv[5]), 1;
    char h[128] = "\x93NUMPY\x01\x00v\x00";
    const int hl = snprintf(h + 10, 118, "{'descr': '<f4', 'fortran_order': False, 'shape': (%d, %d, %d), }", NZA, NT, NR);
    memset(h + 10 + hl, ' ', (size_t)(118 - hl)), h[127] = '\n';
    fwrite(h, 1, 128, f);
    float *e = xa(4 * (size_t)NT * (size_t)NR);
    for (int i = 0; i < NT * NR; i++) e[i] = NAN;
    for (int64_t z = 0; z < NZA; z++) fwrite(z >= z0 && z <= z1 ? F + (z - z0) * NT * NR : e, 4, (size_t)NT * (size_t)NR, f);
    uw_end(f, argv[5]);
    printf("uw sheets: %s: %.1f s in all\n", argv[5], now() - t0);
    return 0;
}

/* uw solve GRAPH NUMBERS [--verb 1] [--still NODE] [--wide 1]: the least cut alone, NODE never moving (the rest moves about it: the same least cost, and a node tied to all others does not slow the search), for patches made elsewhere (tools/bench/vsheet.py). GRAPH: "uwv1 patches links\n", the numbers to start from (int32), the links (a, b, k: int32, w: float: number b - number a = k). NUMBERS: int32 */
int cmd_solve(int argc, char **argv);
int cmd_solve(int argc, char **argv)
{
    if (argc < 4) return fprintf(stderr, "usage: uw solve GRAPH NUMBERS [--verb 1] [--still NODE] [--slot FILE --sect 128,32,8 [--all 1]]\n"), 2;
    int still = -1, all = 1;
    const char *slf = nullptr, *sect = nullptr;   /* --slot: int32 a node, its place round the centre line in 4096ths: first sectors of angle, wide and wider, in parallel (sectors()), then all at once from there unless --all 0 */
    for (int i = 4; i + 1 < argc; i += 2) if (!strcmp(argv[i], "--verb")) VERB = atoi(argv[i + 1]); else if (!strcmp(argv[i], "--still")) still = atoi(argv[i + 1]); else if (!strcmp(argv[i], "--slot")) slf = argv[i + 1]; else if (!strcmp(argv[i], "--sect")) sect = argv[i + 1]; else if (!strcmp(argv[i], "--all")) all = atoi(argv[i + 1]); else if (!strcmp(argv[i], "--wide")) WIDE = atoi(argv[i + 1]);
    FILE *f = fopen(argv[2], "rb");
    int n;
    long long ne;
    if (!f || fscanf(f, "uwv1 %d %lld", &n, &ne) != 2 || fgetc(f) != '\n' || n < 1 || ne < 0) return fprintf(stderr, "uw solve: cannot read %s\n", argv[2]), 1;
    int *c = xa(4 * (size_t)n);
    edge *E = xa(sizeof *E * (size_t)ne);
    if (fread(c, 4, (size_t)n, f) != (size_t)n || fread(E, sizeof *E, (size_t)ne, f) != (size_t)ne) return fprintf(stderr, "uw solve: %s is short\n", argv[2]), 1;
    fclose(f);
    double tot = 0;
    for (long long i = 0; i < ne; i++) {
        if (E[i].a < 0 || E[i].b < 0 || E[i].a >= n || E[i].b >= n || E[i].a == E[i].b) return fprintf(stderr, "uw solve: a link between no two patches\n"), 1;
        E[i] = mk(E[i].a, E[i].b, E[i].k, E[i].w), tot += E[i].w;
    }
    const int64_t m = squash(E, ne);
    const double t0 = now(), b0 = cost(E, m, c);
    if (still >= n) return fprintf(stderr, "uw solve: no node %d\n", still), 2;
    int st = 0, *X = xa(4 * (size_t)m);
    if (slf && sect && still < 0) {
        int *sl = xa(4 * (size_t)n);
        if (!(f = fopen(slf, "rb")) || fread(sl, 4, (size_t)n, f) != (size_t)n) return fprintf(stderr, "uw solve: cannot read %s\n", slf), 1;
        fclose(f);
        for (int i = 0; i < n; i++) if (sl[i] < 0 || sl[i] > 4095) return fprintf(stderr, "uw solve: a place out of 0 .. 4095\n"), 1;
        int *t = xa(4 * (size_t)n), *Xt = xa(4 * (size_t)m);   /* what is off over a wide region first: the two coarsest graphs of all of it (cut()); sectors alone stay at several times their cost */
        shrunk G[4] = {coarser(E, m, n, 0), coarser(E, m, n, 1)};
        int took = 0;
        uw_par_on(2, 2, shrink_, G);
        for (int l = 0; l < (took ? 2 : 4); l++) {   /* neither better: finer ones too. PHerc1542's slab -12 stayed at .0597 with sectors alone and comes to .0537 so (30 December 2026) */
            if (l > 1) G[l] = coarser(E, m, n, l), shrink(G + l);
            memcpy(t, c, 4 * (size_t)n), memcpy(Xt, X, 4 * (size_t)m), st += solved(G + l, t, Xt, 0), dropped(G + l);
            const double c1 = cost(E, m, t), c0 = cost(E, m, c);
            printf("uw solve: coarse %d: %.6g -> %.6g (%.1f s)\n", l, c0, c1, now() - t0), fflush(stdout);
            if (c1 < c0) took = 1, memcpy(c, t, 4 * (size_t)n), memcpy(X, Xt, 4 * (size_t)m);
        }
        free(t), free(Xt);
        for (const char *p = sect; p && *p; p = strchr(p, ','), p += !!p) if (atoi(p) > 1) st += sectors(E, m, n, sl, 4096, c, X, atoi(p) & ~1);
        free(sl);
        printf("uw solve: after the sectors %.4f -> %.4f (%.1f s)\n", b0 / tot, cost(E, m, c) / tot, now() - t0), fflush(stdout);
        if (all) { char q[1300]; snprintf(q, sizeof q, "%s.sect", argv[3]); if (!(f = uw_new(q, "wb"))) return 1; fwrite(c, 4, (size_t)n, f), uw_end(f, q); }   /* what stands if the last step is stopped */
    } else all = 1;
    HOLD = still, SPARE = uw_threads();
    if (all) st += cut(E, m, n, c, X, 1, 0);
    HOLD = -1;
    printf("uw solve: %d patches, %lld links, off by weight %.4f -> %.4f (%.1f s)\n", n, (long long)m, b0 / tot, cost(E, m, c) / tot, now() - t0);
    if (st < 0 || !(f = uw_new(argv[3], "wb"))) return 1;
    fwrite(c, 4, (size_t)n, f), uw_end(f, argv[3]);
    return 0;
}

/* uw join OUTPREFIX BLOCK... [--tie 1] [--windows 1 [--then 0]] [--verb 1]: BLOCK: a file of uw sheets --nodes, its --graph beside it as BLOCK.g; blocks in the order of z, neighbours sharing slices.
   One number a block cannot mend a slip that two blocks put in different places. So: all blocks' patches and links in one graph, a crossing both blocks have (within 2 voxels on its ray) a link of --tie between its two patches, and the least
   cut over all of it, from the blocks' own numbers (--windows 1: first two blocks at a time, in parallel; --then 0: no cut over all after it). OUTPREFIX0, 1, ...: the blocks again, in one numbering. */
typedef struct { long long za, nz; int nt, sg, n, base; int64_t nn, h; int64_t *ray; float *r; int *no, *pt; int8_t *mm; edge *H; } jblk;
int cmd_join(int argc, char **argv);
int cmd_join(int argc, char **argv)
{
    float TIE = 1;
    int nb = 0, WIN = 0, THEN = 1, st = 0;
    char *bf[400];
    for (int i = 3; i < argc; i++) if (!strcmp(argv[i], "--tie") && i + 1 < argc) TIE = (float)atof(argv[++i]); else if (!strcmp(argv[i], "--verb") && i + 1 < argc) VERB = atoi(argv[++i]); else if (!strcmp(argv[i], "--windows") && i + 1 < argc) WIN = atoi(argv[++i]); else if (!strcmp(argv[i], "--then") && i + 1 < argc) THEN = atoi(argv[++i]); else if (nb < 400) bf[nb++] = argv[i];
    if (nb < 2) return fprintf(stderr, "usage: uw join OUTPREFIX BLOCK BLOCK... [--tie 1]\n"), 2;
    const double t0 = now();
    jblk *B = xa(sizeof *B * (size_t)nb);
    int64_t ne = 0, cap = 0;
    int n = 0;
    char p[1300];
    for (int b = 0; b < nb; b++) {
        jblk *K = B + b;
        long long h, nn;
        FILE *f = fopen(bf[b], "rb");
        if (!f || fscanf(f, "uwx1 %lld %lld %d %d", &K->za, &K->nz, &K->nt, &K->sg) != 4 || fgetc(f) != '\n') return fprintf(stderr, "uw join: cannot read %s\n", bf[b]), 1;
        const size_t rn = (size_t)(K->nz * K->nt) + 1;
        K->ray = xa(8 * rn);
        if (fread(K->ray, 8, rn, f) != rn) return fprintf(stderr, "uw join: %s is short\n", bf[b]), 1;
        const size_t q = (size_t)(K->nn = K->ray[rn - 1]);
        K->r = xa(4 * q), K->no = xa(4 * q), K->pt = xa(4 * q), K->mm = xa(q);
        if (fread(K->r, 4, q, f) != q || fread(K->no, 4, q, f) != q) return fprintf(stderr, "uw join: %s is short\n", bf[b]), 1;
        fclose(f);
        snprintf(p, sizeof p, "%s.g", bf[b]);
        if (!(f = fopen(p, "rb")) || fscanf(f, "uwg1 %d %lld %lld", &K->n, &h, &nn) != 3 || fgetc(f) != '\n' || nn != K->nn) return fprintf(stderr, "uw join: cannot read %s\n", p), 1;
        K->h = h, K->H = xa(sizeof(edge) * (size_t)h);
        if (fread(K->H, sizeof(edge), (size_t)h, f) != (size_t)h || fread(K->pt, 4, q, f) != q || fread(K->mm, 1, q, f) != q) return fprintf(stderr, "uw join: %s is short\n", p), 1;
        fclose(f);
        K->base = n, n += K->n, cap += h;
        if (b) cap += K->nn < B[b - 1].nn ? K->nn : B[b - 1].nn;
    }
    int *c = xa(4 * (size_t)n), *c0 = xa(4 * (size_t)n);
    edge *E = xa(sizeof *E * (size_t)cap);
    for (int b = 0, off = 0; b < nb; b++) {
        jblk *K = B + b;
        for (int64_t i = 0; i < K->h; i++) { const edge e = K->H[i]; E[ne++] = mk(e.a + K->base, e.b + K->base, e.k, e.w); }
        free(K->H), K->H = nullptr;
        for (int64_t i = 0; i < K->nn; i++) c[K->base + K->pt[i]] = K->no[i] - K->mm[i];
        if (b) {
            const jblk *P = K - 1;
            static int64_t V[4001];
            memset(V, 0, sizeof V);
            const int64_t a = K->za / 8, e = P->za / 8 + P->nz;
            int64_t all = 0;
            if (K->nt != P->nt || K->sg != P->sg || a <= P->za / 8 || a >= e) return fprintf(stderr, "uw join: %s does not follow the one before\n", bf[b]), 1;
            for (int64_t z = a; z < e; z++) for (int t = 0; t < K->nt; t++) {
                const int64_t u = (z - P->za / 8) * K->nt + t, k = (z - a) * K->nt + t;
                int64_t j = K->ray[k];
                for (int64_t i = P->ray[u]; i < P->ray[u + 1]; i++) {
                    while (j + 1 < K->ray[k + 1] && fabsf(K->r[j + 1] - P->r[i]) <= fabsf(K->r[j] - P->r[i])) j++;
                    if (j >= K->ray[k + 1] || !(fabsf(K->r[j] - P->r[i]) < 2)) continue;
                    const int d = P->no[i] - K->no[j];
                    all++;
                    if (abs(d) <= 2000) V[d + 2000]++;
                    E[ne++] = mk(P->base + P->pt[i], K->base + K->pt[j], P->mm[i] - K->mm[j], TIE);   /* one number: c_K + mm_K = c_P + mm_P */
                }
            }
            int m = 0;
            for (int i = 0; i < 4001; i++) if (V[i] > V[m]) m = i;
            off += m - 2000;
            printf("uw join: %s: %.1f %% of %lld shared crossings have one number before\n", bf[b], 100. * (double)V[m] / (double)(all ? all : 1), (long long)all);
        }
        for (int i = 0; i < K->n; i++) c[K->base + i] += off;
    }
    if (ne > cap) return fprintf(stderr, "uw join: more links than room\n"), 1;
    memcpy(c0, c, 4 * (size_t)n), ne = squash(E, ne);
    double tot = 0;
    for (int64_t i = 0; i < ne; i++) tot += E[i].w;
    const double b0 = cost(E, ne, c);
    printf("uw join: %d patches, %lld links (%.1f s)\n", n, (long long)ne, now() - t0), fflush(stdout);
    if (WIN && nb >= 4) {   /* two blocks at a time, their borders held, and then the pairs one block on: many threads */
        int *slot = xa(4 * (size_t)n);
        for (int b = 0; b < nb; b++) for (int i = 0; i < B[b].n; i++) slot[B[b].base + i] = b;
        int *X = xa(4 * (size_t)ne);
        st = sectors(E, ne, n, slot, nb, c, X, (nb / 2 + 1) & ~1), free(slot), free(X);
    }
    printf("uw join: off by weight %.4f after the windows (%.1f s)\n", cost(E, ne, c) / tot, now() - t0), fflush(stdout);
    if (!WIN || nb < 4 || THEN) st += cut0(E, ne, n, c, 1);
    int64_t mv = 0;
    for (int i = 0; i < n; i++) mv += c[i] != c0[i];
    printf("uw join: off by weight %.4f -> %.4f in %d cuts; %.1f %% of the patches moved (%.1f s)\n", b0 / tot, cost(E, ne, c) / tot, st, 100. * (double)mv / n, now() - t0);
    for (int b = 0; b < nb; b++) {
        jblk *K = B + b;
        for (int64_t i = 0; i < K->nn; i++) K->no[i] = c[K->base + K->pt[i]] + K->mm[i];
        snprintf(p, sizeof p, "%s%d", argv[2], b);
        FILE *f = fopen(p, "wb");
        const size_t rn = (size_t)(K->nz * K->nt) + 1, q = (size_t)K->nn;
        if (!f || fprintf(f, "uwx1 %lld %lld %d %d\n", K->za, K->nz, K->nt, K->sg) < 0 || fwrite(K->ray, 8, rn, f) != rn || fwrite(K->r, 4, q, f) != q || fwrite(K->no, 4, q, f) != q || fclose(f)) return fprintf(stderr, "uw join: cannot write %s\n", p), 1;
    }
    return 0;
}
