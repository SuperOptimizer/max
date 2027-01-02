/* solve UW DIR: uw solve and uw quick against the true least cost. The least sum of w |x_b - x_a - k| over whole numbers (for a rule, w < 0: of |w| max(k - (x_b - x_a), 0)) is, by duality, the greatest sum of f k over
   flows f that leave nothing over at any node, |f| <= w (rule: 0 <= f <= |w|): worked out here by shortest ways from where too much flows in to where too little does, in whole numbers, without a line of uw's own.
   Random graphs: small and larger, chains with heavy links (joined over before the cuts), one in sectors, graphs with rules, with blocks that hold on to one another, and with rules that must hold. sh tests/solve.sh */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef struct { int32_t a, b, k; float w; } edge;
static const char *UW, *DIR; static uint64_t S = 24; static int bad;
static uint32_t rnd(void) { S ^= S << 13, S ^= S >> 7, S ^= S << 17; return (uint32_t)(S * 0x9E3779B97F4A7C15u >> 32); }
static int in(int lo, int hi) { return lo + (int)(rnd() % (uint32_t)(hi - lo)); }   /* lo .. hi - 1 */
static double un(void) { return rnd() / 4294967296.; }
static void *must(void *p) { if (!p) { fprintf(stderr, "solve: no memory\n"); exit(2); } return p; }
static double cost(const edge *E, int m, const int32_t *x) { double s = 0; for (int i = 0; i < m; i++) { double d = (double)x[E[i].b] - x[E[i].a] - E[i].k, w = E[i].w; s += w < 0 ? -w * fmax(-d, 0) : w * fabs(d); } return s; }
/* the least cost there is; weights are whole multiples of 1 / one */
typedef struct { int64_t d; int v; } hp;
static double least(const edge *E, int m, int n, double one)
{
    int64_t *cap = must(malloc(2 * m * sizeof *cap)), *ex = must(calloc(n, 8)), *pi = must(calloc(n, 8)), *D = must(malloc(n * 8)), sum = 0; int *to = must(malloc(2 * m * sizeof(int))), *co = must(malloc(2 * m * sizeof(int))), *at = must(calloc(n + 2, sizeof(int))), *li = must(malloc(2 * m * sizeof(int))), *by = must(malloc(n * sizeof(int)));
    hp *H = must(malloc((4 * (size_t)m + n + 2) * sizeof *H));
    for (int i = 0; i < m; i++) { int64_t w = llround(fabs((double)E[i].w) * one), lo = E[i].w < 0 ? 0 : -w, f = E[i].k > 0 ? w : E[i].k < 0 ? lo : 0; sum += f * E[i].k, ex[E[i].b] += f, ex[E[i].a] -= f;
        to[2 * i] = E[i].b, co[2 * i] = -E[i].k, cap[2 * i] = w - f; to[2 * i + 1] = E[i].a, co[2 * i + 1] = E[i].k, cap[2 * i + 1] = f - lo; at[E[i].a + 1]++, at[E[i].b + 1]++; }
    for (int i = 0; i < n; i++) at[i + 1] += at[i];
    int *q = must(malloc((n + 1) * sizeof(int))); memcpy(q, at, (n + 1) * sizeof(int)); for (int i = 0; i < m; i++) li[q[E[i].a]++] = 2 * i, li[q[E[i].b]++] = 2 * i + 1;
    for (;;) { size_t h = 0; int end = -1; 
#define UP(dd, vv) do { size_t c = ++h; hp t = {dd, vv}; while (c > 1 && H[c / 2].d > t.d) H[c] = H[c / 2], c /= 2; H[c] = t; } while (0)
        for (int i = 0; i < n; i++) D[i] = INT64_MAX, by[i] = -1; for (int i = 0; i < n; i++) if (ex[i] > 0) { D[i] = -pi[i]; UP(D[i], i); } if (!h) break;
        /* (sources start at the price of their own potential, as from one node before them all) */
        while (h) { hp t = H[1], l = H[h--]; size_t c = 1; while (2 * c <= h) { size_t j = 2 * c; if (j < h && H[j + 1].d < H[j].d) j++; if (H[j].d >= l.d) break; H[c] = H[j], c = j; } H[c] = l;
            if (t.d > D[t.v]) continue; if (ex[t.v] < 0) { end = t.v; break; }
            for (int j = at[t.v]; j < at[t.v + 1]; j++) { int e = li[j], u = to[e]; if (!cap[e]) continue; int64_t d = t.d + co[e] + pi[t.v] - pi[u]; if (d < D[u]) { D[u] = d, by[u] = e; UP(d, u); } } }
        if (end < 0) { fprintf(stderr, "solve: no way from too much to too little\n"); exit(2); }
        for (int i = 0; i < n; i++) pi[i] += D[i] < D[end] ? D[i] : D[end];
        int64_t f = -ex[end]; int s = end; while (by[s] >= 0) { if (cap[by[s]] < f) f = cap[by[s]]; s = to[by[s] ^ 1]; } if (ex[s] < f) f = ex[s];
        for (int v = end; by[v] >= 0; v = to[by[v] ^ 1]) cap[by[v]] -= f, cap[by[v] ^ 1] += f, sum -= f * co[by[v]]; ex[s] -= f, ex[end] += f; }
    free(cap), free(ex), free(pi), free(D), free(to), free(co), free(at), free(li), free(by), free(H), free(q); return sum / one;
}
static int32_t *run(const char *cmd, const edge *E, int m, int n, const int32_t *x0, const char *more)
{
    char g[700], o[700], c[3000]; snprintf(g, sizeof g, "%s/g", DIR), snprintf(o, sizeof o, "%s/n", DIR); remove(o); FILE *f = fopen(g, "wb"); int32_t *x = must(calloc(n, 4));
    if (!f || fprintf(f, "uwv1 %d %d\n", n, m) < 0 || fwrite(x0 ? x0 : x, 4, n, f) != (size_t)n || fwrite(E, sizeof *E, m, f) != (size_t)m || fclose(f)) { fprintf(stderr, "solve: cannot write\n"); exit(2); }
    snprintf(c, sizeof c, "%s %s %s %s %s > %s/log 2>&1", UW, cmd, g, o, more, DIR); if (system(c)) { fprintf(stderr, "solve: FAILED: %s (see its log)\n", c); exit(1); }
    if (!(f = fopen(o, "rb")) || fread(x, 4, n, f) != (size_t)n) { fprintf(stderr, "solve: no answer\n"); exit(1); } fclose(f); return x;
}
static int graph(edge *E, int n, int m, int heavy)
{
    int32_t *t = must(malloc(n * 4)); int c = 0; for (int i = 0; i < n; i++) t[i] = in(-3, 4);
    for (int i = 0; i < m; i++) { int a = in(0, n), b = (a + 1 + (heavy ? in(0, 9) : in(0, n - 1))) % n; if (a == b) continue; double w = heavy ? fmin(6400, (pow(1 - un(), -1) - 1) * 64) : un() * 192; E[c++] = (edge){a, b, t[b] - t[a] + (un() < .35 ? in(-2, 3) : 0), (float)(fmax(1, rint(w)) / 64)}; }
    free(t); return c;
}
static void same(const char *what, int i, int n, int m, double got, double best) { if (fabs(got - best) > 2e-6 * (1 + best)) printf("%s %d: %d nodes, %d links: cost %.6f, the least is %.6f\n", what, i, n, m, got, best), bad++; }
int main(int c, char **v)
{
    if (c != 3) { fprintf(stderr, "solve UW DIR\n"); return 2; } UW = v[1], DIR = v[2]; static edge E[30000]; int32_t *x;
    edge e3[] = {{0, 1, 2, 1}, {1, 2, 2, 1}, {0, 2, 1, 5}}; if (least(e3, 3, 3, 1) != 3) { printf("the test's own solver is wrong: %g for 3\n", least(e3, 3, 3, 1)); return 2; }   /* (by hand: 2 + 2 against 1, the cheaper links give way by 3) */
    static const int N[][3] = {{2, 3, 1}, {3, 6, 1}, {9, 30, 1}, {40, 160, 12}, {400, 1500, 12}, {1500, 6000, 4}, {6000, 12000, 1}}; int i = 0;
    for (int k = 0; k < 7; k++) for (int r = 0; r < N[k][2]; r++, i++) { int n = N[k][0], m = graph(E, n, N[k][1], i % 4 == 3 || n > 5000); int32_t *s = must(malloc(n * 4)); for (int j = 0; j < n; j++) s[j] = in(-2, 3); x = run("solve", E, m, n, s, ""); same("solve, graph", i, n, m, cost(E, m, x), least(E, m, n, 64)); free(s), free(x); }
    { int n = 11000, m = 0; int32_t *t = must(malloc(n * 4)), *sl = must(malloc(n * 4)); for (int j = 0; j < n; j++) t[j] = in(-3, 4), sl[j] = (int)(4096. * j / n); for (int j = 0; j < 24000; j++) { int a = in(0, n), b = (a + in(1, 200)) % n; E[m++] = (edge){a, b, t[b] - t[a] + (un() < .2 ? in(-1, 2) : 0), in(1, 200) / 64.f}; }
      char p[700], o[900]; snprintf(p, sizeof p, "%s/s", DIR); FILE *f = fopen(p, "wb"); fwrite(sl, 4, n, f), fclose(f); int32_t *z = must(calloc(n, 4)); double q0 = cost(E, m, z), q1, q2, b = least(E, m, n, 64);
      snprintf(o, sizeof o, "--slot %s --sect 4,2 --all 0", p); x = run("solve", E, m, n, nullptr, o), q1 = cost(E, m, x), free(x); snprintf(o, sizeof o, "--slot %s --sect 4,2", p); x = run("solve", E, m, n, nullptr, o), q2 = cost(E, m, x), free(x);
      printf("in sectors: %.0f -> %.0f, then all at once %.3f, the least %.3f\n", q0, q1, q2, b); if (q1 > q0) bad++; same("solve in sectors", 0, n, m, q2, b); free(t), free(sl), free(z); }
    for (int t = 0; t < 40; t++) { int n = in(5, 400), m0 = (int)(n * (1.5 + 4.5 * un())), m = 0; int32_t *T = must(malloc(n * 4)); for (int j = 0; j < n; j++) T[j] = in(0, 12);
        for (int j = 0; j < m0; j++) { int a = in(0, n), b = un() < .7 ? (a + in(1, 6)) % n : in(0, n); if (a == b) continue; edge e = {a, b, T[b] - T[a] + (un() < .3 ? in(-3, 4) : 0), (float)(rint((.5 + 59.5 * un()) * 4) / 4)};
            if (un() < .3) e.w = -e.w, e.k -= in(0, 3); else if (t % 2 && a / 20 == b / 20) e.w *= 8; E[m++] = e; }   /* (blocks that hold on to one another: single moves do not help) */
        x = run("quick", E, m, n, nullptr, ""); double g = cost(E, m, x), b = least(E, m, n, 4); if (fabs(g - b) > 1e-3 * fmax(1, b)) same("quick, graph", t, n, m, g, b); free(x), free(T); }
    for (int t = 0; t < 6; t++) { enum { n = 60, m = 240 }; int32_t T[n]; static edge L[m], K[m]; for (int j = 0; j < n; j++) T[j] = in(0, 12); int held = 1;   /* rules that must hold (-1e10) beside links that weigh more in all than such a rule may be weighed against: the answer holds every rule and is the best of those that do */
        for (int j = 0; j < m; j++) { int a = in(0, n), b = (a + in(1, 10)) % n, u = j < 12; double w = rint(1 + 59 * un()); L[j] = (edge){a, b, T[b] - T[a] + (!u && un() < .3 ? in(-3, 4) : 0), u ? -1e10f : (float)(w * 4e6)}, K[j] = L[j], K[j].w = u ? -1e9f : (float)w; }
        x = run("quick", L, m, n, nullptr, ""); for (int j = 0; j < 12; j++) held &= x[L[j].b] - x[L[j].a] >= L[j].k; double g = cost(K, m, x), b = least(K, m, n, 1); if (!held) printf("heavy graph %d: a rule is broken\n", t), bad++; else if (fabs(g - b) > 1e-3 * fmax(1, b)) same("quick, heavy graph", t, n, m, g, b); free(x); }
    printf("uw solve and quick: %s\n", bad ? "FAILED" : "every cost is the least there is"); return bad != 0;
}
