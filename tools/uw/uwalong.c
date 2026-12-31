/* Papyrus the strip did not read, by its own sheet (uw fill --along 1, uw dense --along 1).
   Air says nothing of a sheet's turn; the sheet itself does. Papyrus is cut into blocks of 8 cells; what hangs together in one (6 neighbours; read and unread apart) is a bit, and only as thick as THIN / 254 of a turn: by v3's phase, or by its winding if read.
   Bits that touch over a block's side, or a read and an unread one inside, have a tie: along a sheet the winding grows by sense x angle / 2 pi round the centre line, through its thickness as v3's phase does from cell to cell (never its whole turns), and the tie weighs what they touch over. Read bits are given, unread ones sought: first the
   nearest read bit's, then rounds of least squares whose weights fall with what a tie is off, at the end as 1 / (r^2 + e^2): so a contradiction is not spread out but put where the least papyrus touches.
   A tie off by over CUT is broken. A bit is taken when less than .15 of the ties about it (six steps far) are broken, its value fits its place in the sheet within FIT, and it hangs together with read papyrus over ties that hold. Kind 7.
   All else stays for the fill (kinds 2 to 4): on papyrus its whole turn is not sure. */
#include <math.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "uwpar.h"
#include "uwalong.h"
enum { B = 8, B3 = 512, THIN = 40 }; static const float CUT = .25f, FIT = .2f, NEARC = 5;   /* cells about the centre line where an angle says little */
typedef struct { float y, x, z, th, w, ph; int32_t n; bool read, has; } bit;   /* ph: how far through its sheet it lies, turns; has: v3 says so */ typedef struct { int32_t a, b; float d; int32_t area; } tie; typedef struct { tie *e; int64_t n, cap; } ties;
static uwalong *A; static int64_t N[3], NB; static int32_t *FIRST; static uint8_t *CNT, *NEED; static bit *BT; static ties *TE;
static _Noreturn void die(const char *a) { fprintf(stderr, "uw along: %s\n", a), exit(1); }
static void *xm(size_t n) { void *p = calloc(n ? n : 1, 1); if (!p) die("no memory"); return uw_got(p, n); }
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec; }
static inline bool pap(int64_t z, int64_t y, int64_t x)
{
    for (int q = 0; q < 2; q++) if (A->pap[q]) { const int64_t c = z - A->at[q][0], b = y - A->at[q][1], a = x - A->at[q][2]; if (c < 0 || c >= A->pn[q][0] || b < 0 || b >= A->pn[q][1] || a < 0 || a >= A->pn[q][2]) continue; if (A->pap[q][(c * A->pn[q][1] + b) * ((A->pn[q][2] + 7) / 8) + (a >> 3)] >> (7 - (a & 7)) & 1) return true; }
    return false;
}
static inline int64_t cell(int64_t z, int64_t y, int64_t x) { return (z * A->n[1] + y) * A->n[2] + x; }
static inline float wrap(float t) { return t - rintf(t); }
typedef struct { double y, x; } mid; static inline mid mid_(float z) { mid c; A->axis(A->o[0] + 2. * z + .5, &c.y, &c.x); return c; }   /* the centre line at a plane; the angle about it */
/* (a call of its own, so that it is rounded to a float: fused into the subtraction after it, it moved some values by 1 / 65536 of a turn, and thresholds with them) */
[[gnu::noinline]] static float turn_(mid c, float y, float x, float *r) { const float dy = (float)(A->o[1] + 2. * y + .5 - c.y), dx = (float)(A->o[2] + 2. * x + .5 - c.x); if (r) *r = hypotf(dy, dx) / 2; return atan2f(dy, dx) * (float)(.5 / M_PI); }
static float angle(float z, float y, float x, float *r) { return turn_(mid_(z), y, x, r); }
/* The work is shared out by rows of blocks along x (row: plane of blocks x N[1] + which): a slab has 47 planes of them, too few for many threads. Lists are kept a row and joined in the rows' order, so the bits and ties come out in the same order whoever made them */
/* first: which blocks hold unread papyrus; those and their neighbours are looked at. k: 254 unread papyrus, 255 read, then the bit's number in its block */
static void sort_(int64_t row, void *v)
{
    (void)v; const int64_t bz = row / N[1], by = row % N[1]; for (int64_t bx = 0; bx < N[2]; bx++) {
        bool un = false; for (int64_t z = bz * B; z < bz * B + B && z < A->n[0]; z++) for (int64_t y = by * B; y < by * B + B && y < A->n[1]; y++) for (int64_t x = bx * B; x < bx * B + B && x < A->n[2]; x++) { const int64_t i = cell(z, y, x); if (!pap(z, y, x)) { A->k[i] = 0; continue; } const bool rd = A->w[i] != INT32_MIN; A->k[i] = rd ? 255 : 254; un |= !rd; }
        if (un) CNT[(bz * N[1] + by) * N[2] + bx] = 1;
    }
}
/* of the read papyrus only what touches unread papyrus matters (the unread bytes stay as they are here, so rows may be done side by side) */
static void rim_(int64_t row, void *v)
{
    (void)v; const int64_t bz = row / N[1], by = row % N[1], P = A->n[1] * A->n[2]; for (int64_t z = bz * B; z < bz * B + B && z < A->n[0]; z++) for (int64_t y = by * B; y < by * B + B && y < A->n[1]; y++) for (int64_t x = 0; x < A->n[2]; x++) {
        uint8_t *k = A->k + cell(z, y, x); if (*k != 255) continue; if (!((x && k[-1] == 254) || (x + 1 < A->n[2] && k[1] == 254) || (y && k[-A->n[2]] == 254) || (y + 1 < A->n[1] && k[A->n[2]] == 254) || (z && k[-P] == 254) || (z + 1 < A->n[0] && k[P] == 254))) *k = 0; }
}
static void need_(int64_t bz, void *v) { (void)v; for (int64_t by = 0; by < N[1]; by++) for (int64_t bx = 0; bx < N[2]; bx++) { const int64_t b = (bz * N[1] + by) * N[2] + bx; NEED[b] = CNT[b] || (bz && CNT[b - N[1] * N[2]]) || (bz + 1 < N[0] && CNT[b + N[1] * N[2]]) || (by && CNT[b - N[2]]) || (by + 1 < N[1] && CNT[b + N[2]]) || (bx && CNT[b - 1]) || (bx + 1 < N[2] && CNT[b + 1]); } }
static bit **BZ; static int64_t *BN; typedef struct { int64_t i; int32_t z, y, x; } spot;
static void bits_(int64_t row, void *v)
{
    (void)v; const int64_t bz = row / N[1], by = row % N[1], st[3] = {A->n[1] * A->n[2], A->n[2], 1}; int64_t cap = 512, n = 0; bit *o = xm(sizeof *o * (size_t)cap); spot Q[B3]; mid cz[B]; for (int k = 0; k < B; k++) cz[k] = mid_((float)(bz * B + k));
    for (int64_t bx = 0; bx < N[2]; bx++) {
        const int64_t b = (bz * N[1] + by) * N[2] + bx; const int64_t z0 = bz * B, y0 = by * B, x0 = bx * B, z1 = z0 + B < A->n[0] ? z0 + B : A->n[0], y1 = y0 + B < A->n[1] ? y0 + B : A->n[1], x1 = x0 + B < A->n[2] ? x0 + B : A->n[2]; int c = 0; float r; angle((float)z0 + 3.5f, (float)y0 + 3.5f, (float)x0 + 3.5f, &r); const bool go = NEED[b] && r > NEARC;
        if (n + 254 > cap) { cap *= 2; o = realloc(o, sizeof *o * (size_t)cap); if (!o) die("no memory"); }
        if (go) for (int64_t z = z0; z < z1; z++) for (int64_t y = y0; y < y1; y++) for (int64_t x = x0; x < x1; x++) {
            const int64_t i = cell(z, y, x); const uint8_t t = A->k[i]; if (t < 254 || c == 253) continue; int e = 0, g = 0; Q[e++] = (spot){i, (int32_t)z, (int32_t)y, (int32_t)x}; c++; A->k[i] = (uint8_t)c; float sz = 0, sy = 0, sx = 0;
            while (g < e) {
                const spot s0 = Q[g++]; const int64_t j = s0.i, jz = s0.z, jy = s0.y, jx = s0.x; sz += (float)(jz - z0), sy += (float)(jy - y0), sx += (float)(jx - x0);
                for (int d = 0; d < 6; d++) { const int a = d / 2, s = d & 1 ? 1 : -1; const int64_t p = (a == 0 ? jz : a == 1 ? jy : jx) + s; if (p < (a == 0 ? z0 : a == 1 ? y0 : x0) || p >= (a == 0 ? z1 : a == 1 ? y1 : x1)) continue; const int64_t m = j + s * st[a]; if (A->k[m] != t || (t == 255 && llabs((int64_t)A->w[m] - A->w[i]) > 65536 / 254 * THIN)) continue; if (t == 254 && A->phase) { const int f = A->phase[m], g0 = A->phase[i]; if (!f != !g0) continue; int d1 = abs(f - g0); if (d1 > 127) d1 = 254 - d1; if (d1 > THIN) continue; } A->k[m] = (uint8_t)c; spot q = {m, s0.z, s0.y, s0.x}; *(a == 0 ? &q.z : a == 1 ? &q.y : &q.x) += s; Q[e++] = q; }
            }
            bit *q = o + n++; *q = (bit){.z = (float)z0 + sz / (float)e, .y = (float)y0 + sy / (float)e, .x = (float)x0 + sx / (float)e, .n = e, .read = t == 255}; q->th = angle(q->z, q->y, q->x, nullptr);
            { float s = 0; int m = 0; const int p0 = A->phase ? A->phase[i] : 0; if (p0) for (int j = 0; j < e; j++) { const int f = A->phase[Q[j].i]; if (f) s += wrap((float)(f - p0) / 254), m++; } q->has = m > 0; q->ph = m ? wrap((float)p0 / 254 + s / (float)m) : 0; }
            if (q->read) { double s = 0; for (int j = 0; j < e; j++) { const spot m = Q[j]; s += A->w[m.i] / 65536. - A->sense * wrap(turn_(cz[m.z - z0], (float)m.y, (float)m.x, nullptr) - q->th); } q->w = (float)(s / e); if (!q->has) q->ph = wrap(q->w - A->sense * q->th), q->has = true; }
        }
        for (int64_t z = z0; z < z1; z++) for (int64_t y = y0; y < y1; y++) for (int64_t x = x0; x < x1; x++) { const int64_t i = cell(z, y, x); if (A->k[i] >= 254) A->k[i] = 0; }
        CNT[b] = (uint8_t)c;
    }
    if (n < cap) { bit *s = realloc(o, sizeof *o * (size_t)(n ? n : 1)); if (s) o = s; } BZ[row] = o, BN[row] = n;
}
static void join_(int64_t row, void *v) { (void)v; const int64_t at = FIRST[row * N[2]]; if (FIRST[(row + 1) * N[2]] - at != BN[row]) die("the bits do not add up"); memcpy(BT + at, BZ[row], sizeof *BT * (size_t)BN[row]), free(BZ[row]); }
static void tie_(int64_t row, void *v)
{
    (void)v; const int64_t bz = row / N[1], by = row % N[1]; ties *T = TE + row; const int64_t st[3] = {A->n[1] * A->n[2], A->n[2], 1}; T->cap = 1024, T->e = xm(sizeof *T->e * (size_t)T->cap); const int64_t bs[3] = {N[1] * N[2], N[2], 1};
    for (int64_t bx = 0; bx < N[2]; bx++) {
        const int64_t b = (bz * N[1] + by) * N[2] + bx, z0 = bz * B, y0 = by * B, x0 = bx * B; if (!CNT[b]) continue;
        for (int a = 0; a < 4; a++) {   /* over the three sides outwards, and inside (3) */
            int64_t other = b; if (a < 3) { if ((a == 0 ? bz : a == 1 ? by : bx) + 1 >= N[a] || !CNT[b + bs[a]]) continue; other = b + bs[a]; } const int64_t from = T->n;
            for (int64_t z = a == 0 ? z0 + B - 1 : z0; z < z0 + B && z < A->n[0]; z++) for (int64_t y = a == 1 ? y0 + B - 1 : y0; y < y0 + B && y < A->n[1]; y++) for (int64_t x = a == 2 ? x0 + B - 1 : x0; x < x0 + B && x < A->n[2]; x++) {
                const int64_t i = cell(z, y, x); if (!A->k[i]) continue; const int32_t p = FIRST[b] + A->k[i] - 1;
                for (int d = a < 3 ? a : 0; d < (a < 3 ? a + 1 : 3); d++) {
                    if (a == 3 && (d == 0 ? z - z0 : d == 1 ? y - y0 : x - x0) == B - 1) continue; if ((d == 0 ? z : d == 1 ? y : x) + 1 >= A->n[d]) continue; const uint8_t l = A->k[i + st[d]]; if (!l) continue; const int32_t q = FIRST[other] + l - 1; if (p == q || (BT[p].read && BT[q].read)) continue;
                    int64_t e = T->n - 1; while (e >= from && !((T->e[e].a == p && T->e[e].b == q) || (T->e[e].a == q && T->e[e].b == p))) e--; if (e >= from) { T->e[e].area++; continue; }
                    if (T->n == T->cap) { T->cap *= 2; T->e = realloc(T->e, sizeof *T->e * (size_t)T->cap); if (!T->e) die("no memory"); } T->e[T->n++] = (tie){p, q, A->sense * wrap(BT[q].th - BT[p].th) + (BT[p].has && BT[q].has ? wrap(BT[q].ph - BT[p].ph) : 0), 1};
                }
            }
        }
    }
    if (T->n < T->cap) { tie *s = realloc(T->e, sizeof *s * (size_t)(T->n ? T->n : 1)); if (s) T->e = s; }
}
/* the solve: a list of ties for each bit. Read bits stand still: the steps of a round go over the unread ones alone (MU of them, UI: whose they are), and the ties to read bits are in the sum of the weights (DG) */
typedef struct { int32_t to; float d, a; } arm; typedef struct { int32_t to; float w; } link; static int64_t *P, M, MU, *P2; static arm *G; static link *G2; static int32_t *UI, *IU; static float *X, *R, *Z, *D, *Y, *DG, *BB; static double *SA, *SB; enum { LOT = 4096 };
/* each bit's arms, in the order of the ties: a row's bits have theirs from the row a plane before, the row before and their own. F null: counted only */
static int64_t *F; static void arms_(int64_t row, void *v)
{
    (void)v; const int64_t lo = FIRST[row * N[2]], hi = FIRST[(row + 1) * N[2]], from[3] = {row >= N[1] ? row - N[1] : -1, row % N[1] ? row - 1 : -1, row}; if (F) for (int64_t i = lo; i < hi; i++) F[i] = P[i];
    for (int k = 0; k < 3; k++) if (from[k] >= 0 && lo < hi) { const ties *T = TE + from[k]; for (const tie *e = T->e, *end = e + T->n; e < end; e++) { if (e->a >= lo && e->a < hi) { if (F) G[F[e->a]++] = (arm){e->b, e->d, (float)e->area}; else P[e->a + 1]++; } if (e->b >= lo && e->b < hi) { if (F) G[F[e->b]++] = (arm){e->a, -e->d, (float)e->area}; else P[e->b + 1]++; } } }
}
static void drop_(int64_t row, void *v) { (void)v; free(TE[row].e); }
static int ROUND; int uwgpu_ties(int round, long long n, const long long *p, const void *g, const float *dg, const float *r, float *b, int steps, double tol, double *left, double *first);   /* uwgpu.cu */
static void weigh_(int64_t l, void *v)
{
    (void)v; for (int64_t c = l * LOT; c < (l + 1) * LOT && c < MU; c++) { const int64_t i = UI[c]; double s = 0, t = 0; link *q = G2 + P2[c];
        for (int64_t e = P[i]; e < P[i + 1]; e++) { const arm *g = G + e; const float r = X[g->to] - X[i] - g->d, ep = ROUND < 3 ? .1f : .05f, w = g->a * (ROUND == 0 ? 1 : ROUND < 3 ? ep / sqrtf(r * r + ep * ep) : ep * ep / (r * r + ep * ep)) + 1e-6f; s += w, t += w * r; if (IU[g->to] >= 0) *q++ = (link){IU[g->to], w}; }
        DG[c] = s > 0 ? (float)s : 1, R[c] = (float)t; }   /* what is left over at the present place: only the change is sought */
}
static void mul_(int64_t l, void *v) { (void)v; double s = 0; for (int64_t i = l * LOT; i < (l + 1) * LOT && i < MU; i++) { float t = DG[i] * D[i]; for (int64_t e = P2[i]; e < P2[i + 1]; e++) t -= G2[e].w * D[G2[e].to]; Y[i] = t, s += (double)t * D[i]; } SA[l] = s; }
static float AL; static void step_(int64_t l, void *v) { (void)v; double s = 0; for (int64_t i = l * LOT; i < (l + 1) * LOT && i < MU; i++) { BB[i] += AL * D[i], R[i] -= AL * Y[i], Z[i] = R[i] / DG[i], s += (double)R[i] * Z[i]; } SB[l] = s; }
static float BE; static void dir_(int64_t l, void *v) { (void)v; for (int64_t i = l * LOT; i < (l + 1) * LOT && i < MU; i++) D[i] = Z[i] + BE * D[i]; }
static void add_(int64_t l, void *v) { (void)v; for (int64_t i = l * LOT; i < (l + 1) * LOT && i < MU; i++) X[UI[i]] += BB[i]; }
static void uu_(int64_t l, void *v) { (void)v; for (int64_t c = l * LOT; c < (l + 1) * LOT && c < MU; c++) { int64_t n = 0; for (int64_t e = P[UI[c]]; e < P[UI[c] + 1]; e++) n += IU[G[e].to] >= 0; P2[c + 1] = n; } }
static double all(const double *s, int64_t n) { double t = 0; for (int64_t i = 0; i < n; i++) t += s[i]; return t; }
static float *VAL; static uint8_t *OK; static float *GO[4];   /* area of ties that hold and of broken ones about a bit, carried on a few steps */
static void torn_(int64_t l, void *v) { (void)v; for (int64_t i = l * LOT; i < (l + 1) * LOT && i < M; i++) for (int64_t e = P[i]; e < P[i + 1]; e++) GO[fabsf(X[G[e].to] - X[i] - G[e].d) > CUT][i] += G[e].a; }
static void round_(int64_t l, void *v) { (void)v; for (int64_t i = l * LOT; i < (l + 1) * LOT && i < M; i++) { float s = 1, a = GO[0][i], b = GO[1][i]; for (int64_t e = P[i]; e < P[i + 1]; e++) if (!BT[G[e].to].read) a += GO[0][G[e].to], b += GO[1][G[e].to], s++; GO[2][i] = a / s, GO[3][i] = b / s; } }
static void put_(int64_t row, void *v)
{
    const int64_t bz = row / N[1], by = row % N[1]; int64_t *cnt = v, n = 0; for (int64_t z = bz * B; z < bz * B + B && z < A->n[0]; z++) { const mid c = mid_((float)z); for (int64_t y = by * B; y < by * B + B && y < A->n[1]; y++) for (int64_t x = 0; x < A->n[2]; x++) {
        const int64_t i = cell(z, y, x); const uint8_t l = A->k[i]; if (!l) continue; A->k[i] = 0; const int32_t p = FIRST[(bz * N[1] + y / B) * N[2] + x / B] + l - 1; if (BT[p].read || !OK[p]) continue;
        const float th = turn_(c, (float)y, (float)x, nullptr); double w = VAL[p] + A->sense * wrap(th - BT[p].th) + (A->phase && A->phase[i] && BT[p].has ? wrap(A->phase[i] / 254.f - BT[p].ph) : 0); if (A->phase && A->phase[i]) { const double a = A->sense * (double)th + A->phase[i] / 254., k = rint(w - a); if (fabs(w - a - k) < .3) w = k + a; } A->w[i] = (int32_t)lrint(65536 * w), A->k[i] = 7, n++;   /* v3's phase says the fine place, the sheet the turn */
    } }
    cnt[row] = n;
}
enum { PARTS = 64 }; static double PS[PARTS][20]; static uint8_t *HAD;
static void hist_(int64_t j, void *v)   /* v null: the read bits by their own winding; else the unread ones by what was found */
{
    double h[20] = {0}; for (int64_t i = M * j / PARTS; i < M * (j + 1) / PARTS; i++) { if (v ? BT[i].read || !HAD[i] : !BT[i].read) continue; const float f = (v ? X[i] : BT[i].w) - A->sense * BT[i].th - BT[i].ph; h[((int)floorf((f - floorf(f)) * 20)) % 20] += BT[i].n; } memcpy(PS[j], h, sizeof h);
}
static void pick_(int64_t j, void *v)
{
    (void)v; double c[20] = {0}; for (int64_t i = M * j / PARTS; i < M * (j + 1) / PARTS; i++) if (!BT[i].read) { const float w = BT[i].n; int q = 0; if (!HAD[i]) q = 1; else if (GO[1][i] > .15f * (GO[0][i] + GO[1][i])) q = 2; else if (BT[i].has && fabsf(wrap(X[i] - A->sense * BT[i].th - BT[i].ph)) > FIT) q = 3; OK[i] = !q; c[q] += w; } memcpy(PS[j], c, sizeof c);
}
static void parts(void (*fn)(int64_t, void *), void *v, double *h, int n) { uw_par_for(PARTS, fn, v); for (int j = 0; j < PARTS; j++) for (int q = 0; q < n; q++) h[q] += PS[j][q]; }
void uw_along(uwalong *a)
{
    int64_t NR; const double t0 = now(); A = a; for (int k = 0; k < 3; k++) N[k] = (a->n[k] + B - 1) / B; NB = N[0] * N[1] * N[2]; CNT = xm((size_t)NB), NEED = xm((size_t)NB), FIRST = xm(4 * (size_t)(NB + 1)), NR = N[0] * N[1], BZ = xm(sizeof *BZ * (size_t)NR), BN = xm(8 * (size_t)NR), TE = xm(sizeof *TE * (size_t)NR);
    const bool ti = getenv("UW_TIME") != nullptr; bool card = true; 
    #define TOOK(s) do { if (ti) printf("uw along: %s: %.2f s\n", s, now() - t0), fflush(stdout); } while (0)
    uw_par_for(NR, sort_, nullptr); TOOK("papyrus"); uw_par_for(NR, rim_, nullptr), uw_par_for(N[0], need_, nullptr), uw_par_for(NR, bits_, nullptr); TOOK("bits"); M = 0; for (int64_t b = 0; b < NB; b++) FIRST[b] = (int32_t)M, M += CNT[b]; FIRST[NB] = (int32_t)M; if (M > 2000000000) die("too many bits"); BT = xm(sizeof *BT * (size_t)M), uw_par_for(NR, join_, nullptr);
    uw_par_for(NR, tie_, nullptr); TOOK("ties"); P = xm(8 * (size_t)(M + 2)); int64_t nt = 0; for (int64_t z = 0; z < NR; z++) nt += TE[z].n; F = nullptr, uw_par_for(NR, arms_, nullptr); for (int64_t i = 0; i < M; i++) P[i + 1] += P[i];
    G = xm(sizeof *G * (size_t)P[M]), F = xm(8 * (size_t)M), uw_par_for(NR, arms_, nullptr), uw_par_for(NR, drop_, nullptr), free(F), F = nullptr;
    { double h[20] = {0}, s = 0; parts(hist_, nullptr, h, 20); for (int q = 0; q < 20; q++) s += h[q]; printf("uw along: read cells by the part of a turn past a whole one:"); for (int q = 0; q < 20; q++) printf(" %.3f", h[q] / s); puts(""); }
    TOOK("arms");
    /* the nearest read bit's, from bit to bit: the first guess. What no read bit reaches is left out */
    X = xm(4 * (size_t)M); uint8_t *had = HAD = xm((size_t)M); int32_t *Q = xm(4 * (size_t)M); int64_t e = 0, g = 0, un = 0, far = 0, cu = 0; for (int64_t i = 0; i < M; i++) if (BT[i].read) X[i] = BT[i].w, had[i] = 1, Q[e++] = (int32_t)i; else un++, cu += BT[i].n;
    while (g < e) { const int32_t i = Q[g++]; for (int64_t j = P[i]; j < P[i + 1]; j++) { const int32_t t = G[j].to; if (!had[t]) had[t] = 1, X[t] = X[i] + G[j].d, Q[e++] = t; } } for (int64_t i = 0; i < M; i++) far += !had[i];
    printf("uw along: %lld bits, %lld of them unread (%lld cells), %lld without any way to a read one, %lld ties; %.1f s\n", (long long)M, (long long)un, (long long)cu, (long long)far, (long long)nt, now() - t0), fflush(stdout);
    IU = xm(4 * (size_t)M), UI = xm(4 * (size_t)un + 4); MU = 0; for (int64_t i = 0; i < M; i++) if (BT[i].read || !had[i]) IU[i] = -1; else IU[i] = (int32_t)MU, UI[MU++] = (int32_t)i;
    const size_t b4 = 4 * (size_t)M, u4 = 4 * (size_t)MU; const int64_t L = (M + LOT - 1) / LOT, LU = (MU + LOT - 1) / LOT; P2 = xm(8 * (size_t)(MU + 2)); uw_par_for(LU, uu_, nullptr); for (int64_t i = 0; i < MU; i++) P2[i + 1] += P2[i]; G2 = xm(sizeof *G2 * (size_t)P2[MU]); { const int64_t s = (MU + 1023) / 1024 * 1024 + 176; float *b = xm(4 * 6 * (size_t)s); R = b, Z = b + s, D = b + 2 * s, Y = b + 3 * s, DG = b + 4 * s, BB = b + 5 * s; }   /* (in one block, each 704 bytes further into its page: six blocks of their own once lay a round 1 GB apart, and step_ took 8 times as long) */
    SA = xm(8 * (size_t)LU + 8), SB = xm(8 * (size_t)LU + 8); TOOK("the unread by themselves");
    for (ROUND = 0; ROUND < a->rounds; ROUND++) {
        uw_par_for(LU, weigh_, nullptr); memset(BB, 0, u4); double rz = 0, rz0 = 0; int it = card ? uwgpu_ties(ROUND, MU, (const long long *)P2, G2, DG, R, BB, a->steps, 1e-6, &rz, &rz0) : -1; card = it >= 0;
        if (!card) {   /* the same steps on the processor */
            memset(BB, 0, u4), memset(D, 0, u4), memset(Y, 0, u4); AL = 0; uw_par_for(LU, step_, nullptr); rz = rz0 = all(SB, LU); BE = 0; uw_par_for(LU, dir_, nullptr);
            for (it = 0; it < a->steps && rz > 1e-6 * rz0; it++) { uw_par_for(LU, mul_, nullptr); const double q = all(SA, LU); if (!(q > 0)) break; AL = (float)(rz / q); uw_par_for(LU, step_, nullptr); const double r2 = all(SB, LU); BE = (float)(r2 / rz), rz = r2; uw_par_for(LU, dir_, nullptr); }
        }
        uw_par_for(LU, add_, nullptr); if (ti) printf("uw along: round %d: %d steps%s, left %.2e of %.2e; %.1f s\n", ROUND, it, card ? " on the card" : "", rz, rz0, now() - t0), fflush(stdout);
    }
    double none; uwgpu_ties(0, 0, nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, &none, &none);
    free(R), free(P2), free(G2), free(UI), free(IU), free(SA), free(SB);
    { double h[20] = {0}, s = 0; parts(hist_, a, h, 20); for (int q = 0; q < 20; q++) s += h[q]; printf("uw along: unread cells likewise:"); for (int q = 0; q < 20; q++) printf(" %.3f", h[q] / s); puts(""); }
    /* what may be taken: a bit about which few ties are broken, whose place in its sheet fits, and that hangs together with read cells over ties that hold */
    OK = xm((size_t)M); VAL = X; float *g1 = xm(b4), *b1 = xm(b4), *g2 = xm(b4), *b2 = xm(b4); GO[0] = g1, GO[1] = b1, GO[2] = g2, GO[3] = b2; uw_par_for(L, torn_, nullptr); for (int k = 0; k < 6; k++) { uw_par_for(L, round_, nullptr); float *s = GO[0]; GO[0] = GO[2], GO[2] = s, s = GO[1], GO[1] = GO[3], GO[3] = s; }
    double c[6] = {0}; parts(pick_, nullptr, c, 6);
    memset(had, 0, (size_t)M); e = g = 0; for (int64_t i = 0; i < M; i++) if (BT[i].read) had[i] = 1, Q[e++] = (int32_t)i; while (g < e) { const int32_t i = Q[g++]; for (int64_t j = P[i]; j < P[i + 1]; j++) { const arm *q = G + j; if (had[q->to] || !OK[q->to] || fabsf(X[q->to] - X[i] - q->d) > CUT) continue; had[q->to] = 1, Q[e++] = q->to; } } for (int64_t i = 0; i < M; i++) if (!BT[i].read && OK[i] && !had[i]) OK[i] = 0, c[0] -= BT[i].n, c[4] += BT[i].n;
    { const double s = 1 / ((double)cu + 1e-9); printf("uw along: of the unread papyrus' cells %.4f taken; %.4f no read cell reaches, %.4f in torn ground, %.4f do not fit their place in the sheet, %.4f hang on nothing that holds; %.1f s\n", c[0] * s, c[1] * s, c[2] * s, c[3] * s, c[4] * s, now() - t0); } free(g1), free(b1), free(g2), free(b2);
    int64_t *cnt = xm(8 * (size_t)NR), n = 0; uw_par_for(NR, put_, cnt); for (int64_t z = 0; z < NR; z++) n += cnt[z]; printf("uw along: %lld cells by their sheet; %.1f s\n", (long long)n, now() - t0), fflush(stdout);
    free(cnt), free(OK), free(X), free(had), free(Q), free(G), free(P), free(BT), free(FIRST), free(CNT), free(NEED), free(BZ), free(BN), free(TE);
}
