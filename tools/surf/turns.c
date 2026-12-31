/* turns: how often a laid strip has gone round the scroll at each of its points.   turns XYZ.npy CENTRE.txt UM OUT.i16 [--cut DEG (0)]
   XYZ.npy: readmap.py's places, float32 (rows, columns, 3), z y x in cells of 2 voxels (voxel = 2 cell - .5), nan where nothing lies, columns as asked for. CENTRE: lines "z y x" in voxels. UM: a voxel.
   OUT.i16: rows x columns of int16: the number of the turn, 1 the innermost; 0 where nothing lies. A turn is once round the centre line from the ray at DEG (0: +x, towards +y) to itself.
   The angle is carried from point to point (steps under half a turn) along each unbroken stretch of a row, so the strip's own order counts and a jump of the count between two pieces does not break it. The stretches are set by all their
   neighbours, along rows over the gaps by the angle that the gap would take at that distance from the centre, along columns by the same angle. Prints: turns, points, pieces, how many joins were guesses and how many neighbours differ by more than half a turn (they should not). */
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>
static _Noreturn void die(const char *a, const char *b) { fprintf(stderr, "turns: %s %s\n", a, b); exit(1); }
typedef struct { int32_t a, b, k; float w; } vote;
static int byk(const void *x, const void *y) { const vote *a = x, *b = y; return a->a != b->a ? (a->a > b->a) - (a->a < b->a) : a->b != b->b ? (a->b > b->b) - (a->b < b->b) : (a->k > b->k) - (a->k < b->k); }
static int byw(const void *x, const void *y) { const vote *a = x, *b = y; return (b->w > a->w) - (b->w < a->w); }
int main(int argc, char **argv)
{
    if (argc < 5) return fprintf(stderr, "usage: turns XYZ.npy CENTRE.txt UM OUT.i16 [--cut DEG]\n"), 2;
    double cut = 0; for (int i = 5; i + 1 < argc; i += 2) { if (!strcmp(argv[i], "--cut")) cut = atof(argv[i + 1]) / 360; else die("what is", argv[i]); }
    int f = open(argv[1], O_RDONLY); if (f < 0) die("cannot open", argv[1]); const int64_t sz = lseek(f, 0, SEEK_END); const char *h = mmap(0, (size_t)sz, PROT_READ, MAP_PRIVATE, f, 0); if (h == MAP_FAILED) die("cannot map", argv[1]);
    const int hl = (uint8_t)h[6] == 1 ? 10 + ((uint8_t)h[8] | (uint8_t)h[9] << 8) : 12 + (int)*(const uint32_t *)(h + 8); char hd[1024] = {0}; memcpy(hd, h + 10, (size_t)(hl - 10 < 1000 ? hl - 10 : 1000)); const char *s = strstr(hd, "'shape'"); long long a, b, c;
    if (!strstr(hd, "<f4") || !s || sscanf(strchr(s, '('), "(%lld, %lld, %lld)", &a, &b, &c) != 3 || c != 3 || hl + a * b * 12 != sz) die("not (rows, columns, 3) of float32:", hd);
    const int64_t R = a, C = b, N = R * C; const float *X = (const float *)(h + hl); static double cz[1 << 16], cy[1 << 16], cx[1 << 16]; int nc = 0; FILE *g = fopen(argv[2], "r"); if (!g) die("cannot open", argv[2]); char line[512]; while (nc < 1 << 16 && fgets(line, sizeof line, g)) if (sscanf(line, "%lf %lf %lf", cz + nc, cy + nc, cx + nc) == 3) nc++; fclose(g); if (nc < 1) die("no centre line in", argv[2]);
    float *T = malloc((size_t)N * 4), *D = malloc((size_t)N * 4); int32_t *L = calloc((size_t)N, 4); if (!T || !D || !L) die("no memory", "");
#pragma omp parallel for schedule(dynamic, 16)
    for (int64_t r = 0; r < R; r++) { int k = 0; for (int64_t i = r * C; i < (r + 1) * C; i++) {
        const float *p = X + 3 * i; if (!(p[0] == p[0])) { T[i] = NAN; continue; } const double z = 2 * p[0] - .5; while (k + 2 < nc && cz[k + 1] < z) k++; while (k > 0 && cz[k] > z) k--; double w = nc > 1 ? (z - cz[k]) / (cz[k + 1] - cz[k]) : 0; w = w < 0 ? 0 : w > 1 ? 1 : w; const int m = nc > 1 ? k + 1 : k;
        const double y = 2 * p[1] - .5 - (cy[k] + w * (cy[m] - cy[k])), x = 2 * p[2] - .5 - (cx[k] + w * (cx[m] - cx[k])); double t = atan2(y, x) / (2 * M_PI) - cut; T[i] = (float)(t - floor(t)); D[i] = (float)sqrt(x * x + y * y);
    } }
    /* pieces: the unbroken stretches of a row, each with its own running angle. (Never over the whole surface at once: where the centre line goes through the sheet the count depends on the way taken, and the jump that must lie somewhere
       would run across the rows; so it lies between two rows) */
    int32_t nl = 0; int64_t *S = nullptr;
    for (int64_t r = 0; r < R; r++) for (int64_t x = 0; x < C;) { int64_t i = r * C + x; if (!(T[i] == T[i])) { x++; continue; } if (!(nl & (nl + 1))) { S = realloc(S, sizeof *S * (size_t)(2 * nl + 4)); if (!S) die("no memory", ""); } L[i] = ++nl; int64_t n = 1;
        for (x++; x < C && T[i + 1] == T[i + 1]; x++, i++, n++) { float d = T[i + 1] - T[i]; d -= roundf(d); T[i + 1] = T[i] + d; L[i + 1] = nl; } S[nl - 1] = n; }
    int64_t pts = 0; int32_t big = 0; for (int32_t l = 0; l < nl; l++) { pts += S[l]; if (S[l] > S[big]) big = l; }
    /* which way it grows: the turn number rises away from the centre */
    double sn = 0, st = 0, sd = 0, stt = 0, std_ = 0; for (int64_t i = 0; i < N; i += 7) if (L[i] == big + 1) sn++, st += T[i], sd += D[i], stt += (double)T[i] * T[i], std_ += (double)T[i] * D[i]; const double slope = (sn * std_ - st * sd) / fmax(1e-9, sn * stt - st * st); const float sg = slope < 0 ? -1 : 1;
    if (sg < 0) for (int64_t i = 0; i < N; i++) T[i] = -T[i];
    /* the columns run with or against the angle: from the largest piece's rows */
    double way = 0; for (int64_t i = 0; i + 1 < N; i++) if (L[i] == big + 1 && L[i + 1] == big + 1 && (i + 1) % C) way += T[i + 1] - T[i]; const double w = way < 0 ? -1 : 1;
    /* pieces are joined over the gaps along rows and columns: every pair of neighbours says how many turns lie between their angles, near ones louder; the pairs with the clearest answer join first */
    int32_t *O = calloc((size_t)nl, 4); int64_t guess = 0; double hs[256] = {0}; for (int64_t i = 0; i + 1 < N; i += 13) if (L[i] && L[i] == L[i + 1] && (i + 1) % C) { const float *q = X + 3 * i; const double d = 2 * sqrt((q[3] - q[0]) * (double)(q[3] - q[0]) + (q[4] - q[1]) * (double)(q[4] - q[1]) + (q[5] - q[2]) * (double)(q[5] - q[2])); hs[d < 63.9 ? (int)(d * 4) : 255]++; }
    double ht = 0, hc = 0, step = 8; for (int i = 0; i < 256; i++) ht += hs[i]; for (int i = 0; i < 256; i++) if ((hc += hs[i]) >= ht / 2) { step = (i + .5) / 4; break; }
    vote *V = nullptr; int64_t vc = 0, nv = 0;
    for (int e = 0; e < 2; e++) for (int64_t u = 0; u < (e ? C : R); u++) { int64_t k = -1; for (int64_t v = 0; v < (e ? R : C); v++) { const int64_t i = e ? v * C + u : u * C + v; if (!L[i]) continue; if (k >= 0 && L[k] != L[i] && (!e || !(u & 7) || S[L[i] - 1] < 64 || S[L[k] - 1] < 64)) {
        const int64_t gap = e ? (i - k) / C : i - k; const double d = fmax(30, .5 * (D[k] + D[i])), want = T[k] + (e ? 0 : w * step * (double)gap / (2 * M_PI * d)), t = want - T[i]; const int32_t m = (int32_t)lround(t); const double c = fabs(t - m); const int f = L[k] < L[i];
        if (nv == vc) { V = realloc(V, sizeof *V * (size_t)(vc = vc ? 2 * vc : 1 << 16)); if (!V) die("no memory", ""); } V[nv++] = (vote){f ? L[k] - 1 : L[i] - 1, f ? L[i] - 1 : L[k] - 1, f ? m : -m, (float)((1 - 1.6 * c) / (3 + (double)gap))}; } k = i; } }
    qsort(V, (size_t)nv, sizeof *V, byk); int64_t n = 0; for (int64_t i = 0; i < nv;) { int64_t j = i; double sum = 0; for (; j < nv && V[j].a == V[i].a && V[j].b == V[i].b && V[j].k == V[i].k; j++) sum += V[j].w; V[n] = V[i], V[n++].w = (float)sum, i = j; }
    int64_t m = 0; for (int64_t i = 0; i < n;) { int64_t j = i, best = i; double all = 0; for (; j < n && V[j].a == V[i].a && V[j].b == V[i].b; j++) { all += V[j].w; if (V[j].w > V[best].w) best = j; } vote x = V[best]; x.w = (float)(2 * x.w - all); V[m++] = x, i = j; }   /* the best answer less all the others */
    qsort(V, (size_t)m, sizeof *V, byw); int32_t *U = malloc(4 * (size_t)nl); for (int32_t l = 0; l < nl; l++) U[l] = l;
    for (int64_t i = 0; i < m; i++) { int32_t x = V[i].a, y = V[i].b, ox = 0, oy = 0; while (U[x] != x) ox += O[x], x = U[x]; while (U[y] != y) oy += O[y], y = U[y]; if (x == y) continue; guess += V[i].w < .3f; /* T_b + k = T_a + .. : offset of b over a is k */ if (S[x] >= S[y]) U[y] = x, O[y] = ox + V[i].k - oy, S[x] += S[y]; else U[x] = y, O[x] = oy - V[i].k - ox, S[y] += S[x]; }
    { int32_t *F = malloc(4 * (size_t)nl), *P = malloc(4 * (size_t)nl); for (int32_t l = 0; l < nl; l++) { int32_t x = l, o = 0; while (U[x] != x) o += O[x], x = U[x]; F[l] = o, P[l] = x; } int32_t main_ = P[big]; for (int32_t l = 0; l < nl; l++) if (P[l] != main_) guess++; memcpy(O, F, 4 * (size_t)nl); free(F), free(P); }
    for (int64_t i = 0; i < N; i++) if (L[i]) T[i] += (float)O[L[i] - 1];
    float lo = 1e9f, up = -1e9f; for (int64_t i = 0; i < N; i++) if (L[i]) { if (T[i] < lo) lo = T[i]; if (T[i] > up) up = T[i]; } const int nt = (int)(floorf(up) - floorf(lo)) + 1; int64_t *H = calloc((size_t)nt, 8); const float b0 = floorf(lo); for (int64_t i = 0; i < N; i++) if (L[i]) H[(int)(floorf(T[i]) - b0)]++;
    int k0 = 0, k1 = nt - 1; const int64_t few = 2000; while (k0 < k1 && H[k0] < few) k0++; while (k1 > k0 && H[k1] < few) k1--;   /* a sliver of under 2,000 points at an end belongs to the turn beside it */
    const double base = b0 + k0; int64_t half = 0; for (int64_t i = 0; i < N; i++) if (L[i]) { if ((i + 1) % C && L[i + 1] && fabsf(T[i + 1] - T[i]) > .5f) half++; if (i + C < N && L[i + C] && fabsf(T[i + C] - T[i]) > .5f) half++; }
    int16_t *W = calloc((size_t)N, 2); int hi = 0; for (int64_t i = 0; i < N; i++) if (L[i]) { int v = (int)(floor(T[i]) - base) + 1; v = v < 1 ? 1 : v > k1 - k0 + 1 ? k1 - k0 + 1 : v; W[i] = (int16_t)v; if (v > hi) hi = v; } FILE *o = fopen(argv[4], "wb"); if (!o || fwrite(W, 2, (size_t)N, o) != (size_t)N || fclose(o)) die("cannot write", argv[4]);
    printf("{\"rows\":%lld,\"columns\":%lld,\"points\":%lld,\"turns\":%d,\"pieces\":%d,\"largest\":%.4f,\"doubtful_joins\":%lld,\"steps_over_half\":%lld,\"step_voxels\":%.3f,\"grows_with_columns\":%s,\"angle_grows_outwards\":%s}\n", (long long)R, (long long)C, (long long)pts, hi, nl, nl ? (double)S[big] / (double)pts : 0, (long long)guess, (long long)half, step, w > 0 ? "true" : "false", sg > 0 ? "true" : "false"); (void)argc; return 0;
}
