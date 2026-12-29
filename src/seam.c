/* seam: which nodes of a laid strip lie on the sheet that runs through there (docs/wsm.md, "The saw"; the cure is pick.c, before the map: the cutting here is right only 8 to 4 and goes into no strip, its count of the flicker is the measure). surfmap.py takes each place of the flat sheet from the patch lying nearest; where the count gave one turn to two sheets pressed together, the strip leaps to and fro between them from node to node.
   Here one sheet is kept and the nodes on the other are taken out. Nothing is moved and nothing foretold: a node keeps its place or is a hole; only holes with the sheet all round them within 3 nodes (.2 mm) are closed.
     seam run IN OUT THREADS [AREA .1]
   IN.xyz, IN.g, IN.air (.npy as map/readmap.py writes them, or .f4 / .u8 with IN.txt "H W"): z y x in cells of 2 voxels (nan: nothing), a node every 8 voxels; the grades; air. Out: OUT.xyz.f4 the same rows and columns; OUT.hop.u8: 1 the step to the next column goes over to another sheet, 2 the step to the next row,
   4 the node was taken out: it lay on another sheet than the ground round it, or hung with nothing, 16 and it is a hole now (4 without 16: closed), 8 a step to another sheet within 4 nodes; OUT.moved.u8: how far a closed node lies from its old place out of the sheet, 1/16 voxel, 254: 15.9 voxels and more. UM: a voxel (9.362).
   How: 1. two neighbours hang together if the step is flat (under 9.5 voxels, 8 is flat) or like the one before or after it: down a crease the strip is stretched, but goes on evenly. Where 18 and more of the steps in 7 x 7 nodes are broken, the strip flickers. The rest, in pieces of AREA cm2 and over that hang together, is sound and stays.
   2. For each other node: does it lie on one sheet with each of the 28 nodes round it (up to 3 away)? By the depth between them off the mean slope of the unbroken steps of 7 x 7 nodes, held against how much those steps differ among themselves (a crease). Like one sheet: the two want the same answer; apart: not both stay.
   The answers spread from the sound ground until they stand. 3. What stayed but hangs with no sound piece over unbroken steps, and is under AREA itself, goes too. */
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
static int64_t H, W, N, NF;
static int NT = 8;
static float *M[3], *TX[3], *TY[3], *VX, *VY, *CX, *CY, *BA, *BT, *SG[2];
static uint8_t *G, *CUT, *BIG;   // G: 0 nothing, 1 bridged or air, 2, 3; CUT bits as in OUT.hop; BIG: 1 sound, 2 kept, 3 closed
static int32_t *PAR, *AT;
static int8_t (*EW)[28];
static double DOT[256][4];
static _Noreturn void die(const char *a, const char *b) { fprintf(stderr, "seam: %s %s\n", a, b ? b : ""); exit(1); }
static void *xm(size_t n) { void *p = malloc(n ? n : 1); if (!p) die("no memory", nullptr); return p; }
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec; }
static double take(int j) { double s = 0; for (int i = 0; i < 256; i++) s += DOT[i][j], DOT[i][j] = 0; return s; }
/* rows in bands of 16, by threads */
typedef void band(int64_t, int64_t, int, void *);
static band *JF; static void *JA; static _Atomic int64_t NX;
static void *work(void *p) { int t = (int)(intptr_t)p; for (int64_t b; (b = atomic_fetch_add(&NX, 1)) * 16 < H;) JF(b * 16, b * 16 + 16 < H ? b * 16 + 16 : H, t, JA); return nullptr; }
static void rows(band *f, void *a)
{
    pthread_t th[256]; JF = f; JA = a; atomic_store(&NX, 0);
    for (int i = 0; i < NT; i++) if (pthread_create(&th[i], nullptr, work, (void *)(intptr_t)i)) die("no thread", nullptr);
    for (int i = 0; i < NT; i++) pthread_join(th[i], nullptr);
}
static FILE *open_(const char *o, const char *e, const char *raw, int64_t *hh, int64_t *ww)
{
    char p[1200], b[256]; long long h, w; snprintf(p, sizeof p, "%s.%s.npy", o, e); FILE *f = fopen(p, "rb");
    if (f) {
        if (fread(b, 1, 10, f) != 10 || memcmp(b, "\x93NUMPY", 6)) die("no npy file", p);
        size_t n = (uint8_t)b[8] | (size_t)(uint8_t)b[9] << 8; if (n > 250 || fread(b, 1, n, f) != n) die("odd head", p);
        b[n] = 0; char *s = strstr(b, "shape"); if (!s || !(s = strchr(s, '(')) || sscanf(s, "(%lld, %lld", &h, &w) != 2 || strstr(b, "'fortran_order': True")) die("odd head", p);
        *hh = h; *ww = w; return f;
    }
    snprintf(p, sizeof p, "%s.%s.%s", o, e, raw); f = fopen(p, "rb"); if (!f) return nullptr;
    snprintf(b, sizeof b, "%s.txt", o); FILE *t = fopen(b, "r"); if (!t || fscanf(t, "%lld %lld", &h, &w) != 2) die("no size in", b);
    fclose(t); *hh = h; *ww = w; return f;
}
static uint8_t *bytes(const char *o, const char *e)
{
    int64_t h, w; FILE *f = open_(o, e, "u8", &h, &w); if (!f) return nullptr;
    if (h != H || w != W) die("another size:", e);
    uint8_t *p = xm((size_t)N); if (fread(p, 1, (size_t)N, f) != (size_t)N) die("short:", e);
    fclose(f); return p;
}
static int link(int64_t i, int64_t o, int64_t c, int64_t n)   // do i and i + o hang together? A flat step, or one up to 20 voxels long like the step before or after it: down a crease the strip is stretched, but it goes on evenly; where it flickers no step is like the next. c, n: i's place in its line of n nodes
{
    float d[3], s = 0; for (int k = 0; k < 3; k++) d[k] = M[k][i + o] - M[k][i], s += d[k] * d[k];
    if (s < 90) return 1;
    if (s > 400) return 0;
    if (c && G[i - o] > 1) { float e = 0; for (int k = 0; k < 3; k++) { float x = M[k][i] - M[k][i - o] - d[k]; e += x * x; } if (e < 16) return 1; }
    if (c + 2 < n && G[i + 2 * o] > 1) { float e = 0; for (int k = 0; k < 3; k++) { float x = M[k][i + 2 * o] - M[k][i + o] - d[k]; e += x * x; } if (e < 16) return 1; }
    return 0;
}
static int32_t root(int32_t i) { while (PAR[i] != i) { PAR[i] = PAR[PAR[i]]; i = PAR[i]; } return i; }
static void tie(int64_t a, int64_t b) { int32_t x = root((int32_t)a), y = root((int32_t)b); if (x < y) PAR[y] = x; else PAR[x] = y; }
/* the mean step along and up over 7 x 7 nodes, of those that hang together, and how much they differ */
static void steps(int64_t a, int64_t b, int t, void *p)
{
    (void)t; (void)p;
    for (int64_t r = a; r < b; r++) for (int64_t c = 0, i = r * W; c < W; c++, i++) {
        int x = G[i] > 1 && c + 1 < W && G[i + 1] > 1 && link(i, 1, c, W), y = G[i] > 1 && r + 1 < H && G[i + W] > 1 && link(i, W, r, H); float sx = 0, sy = 0;
        for (int k = 0; k < 3; k++) { float u = x ? M[k][i + 1] - M[k][i] : 0, v = y ? M[k][i + W] - M[k][i] : 0; TX[k][i] = u; TY[k][i] = v; sx += u * u; sy += v * v; }
        VX[i] = sx; VY[i] = sy; CX[i] = (float)x; CY[i] = (float)y;
    }
}
enum { RB = 3 };
static void bh(int64_t a, int64_t b, int t, void *p)
{
    (void)t; (void)p;
    for (int64_t r = a; r < b; r++) { const float *q = BA + r * W; float *o = BT + r * W; double s = 0; for (int64_t c = 0; c < RB && c < W; c++) s += q[c]; for (int64_t c = 0; c < W; c++) { if (c + RB < W) s += q[c + RB]; if (c > RB) s -= q[c - RB - 1]; o[c] = (float)s; } }
}
static void bv(int64_t a, int64_t b, int t, void *p)
{
    (void)t; (void)p;
    for (int64_t r = a; r < b; r++) { float *o = BA + r * W; memset(o, 0, (size_t)W * 4); for (int64_t q = r < RB ? 0 : r - RB; q <= r + RB && q < H; q++) { const float *s = BT + q * W; for (int64_t c = 0; c < W; c++) o[c] += s[c]; } }
}
static void means(int64_t a, int64_t b, int t, void *p)
{
    (void)t; (void)p;
    for (int64_t i = a * W; i < b * W; i++) {
        float n = CX[i] > .5f ? 1 / CX[i] : 0, m = CY[i] > .5f ? 1 / CY[i] : 0, x = 0, y = 0; for (int k = 0; k < 3; k++) { TX[k][i] *= n; TY[k][i] *= m; x += TX[k][i] * TX[k][i]; y += TY[k][i] * TY[k][i]; }
        VX[i] = sqrtf(fmaxf(VX[i] * n - x, 0) + fmaxf(VY[i] * m - y, 0));   // the spread of a step, voxels
    }
}
/* the ties of a node: 100 one sheet, -100 not both */
static const int8_t OF[28][2] = {{0, 1}, {0, -1}, {1, 0}, {-1, 0}, {1, 1}, {1, -1}, {-1, 1}, {-1, -1}, {0, 2}, {0, -2}, {2, 0}, {-2, 0}, {1, 2}, {1, -2}, {-1, 2}, {-1, -2}, {2, 1}, {2, -1}, {-2, 1}, {-2, -1}, {0, 3}, {0, -3}, {3, 0}, {-3, 0}, {2, 2}, {2, -2}, {-2, 2}, {-2, -2}};
static float SLOPE = 1.5f;
static void ties(int64_t a, int64_t b, int t, void *p)
{
    (void)t; (void)p;
    for (int64_t r = a; r < b; r++) for (int64_t c = 0, i = r * W; c < W; c++, i++) {
        if (AT[i] < 0) continue; int8_t *w = EW[AT[i]]; float n[3], nn; const float ax = TX[0][i], ay = TX[1][i], az = TX[2][i], bx = TY[0][i], by = TY[1][i], bz = TY[2][i];
        n[0] = ay * bz - az * by; n[1] = az * bx - ax * bz; n[2] = ax * by - ay * bx; nn = sqrtf(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
        for (int e = 0; e < 28; e++) {
            int dr = OF[e][0], dc = OF[e][1]; int64_t y = r + dr, x = c + dc, j = y * W + x; w[e] = 0; if (y < 0 || y >= H || x < 0 || x >= W || G[j] < 2) continue;
            float d = sqrtf((float)(dr * dr + dc * dc)), v = 0;
            if (nn > 12) {   // sin of the angle between the two over .2
                float h = 0; for (int k = 0; k < 3; k++) h += n[k] * (M[k][j] - M[k][i] - (float)dc * TX[k][i] - (float)dr * TY[k][i]); h = fabsf(h / nn);
                float q = h / (SLOPE + .5f * VX[i] * d); v = q < 1 ? 100 * (1 - q) : q > 1.5f && h > 4 ? -fminf(100, 40 * (q - 1.5f) + 20) : 0; v /= sqrtf(d);
            }
            if (e < 4) { int64_t s = dr < 0 || dc < 0 ? j : i, o = dr ? W : 1; int l = link(s, o, dr ? s / W : s % W, dr ? H : W); v = l ? fmaxf(v, 70) : fminf(v, -40); }
            w[e] = (int8_t)v;
        }
    }
}
static int PH; static float W0 = 60;
static void spread(int64_t a, int64_t b, int t, void *p)   // SG[PH] to SG[1 - PH], over the list
{
    (void)p; const float *s = SG[PH]; float *z = SG[1 - PH]; double ch = 0;
    for (int64_t i = a * W; i < b * W; i++) {
        int32_t f = AT[i]; if (f < 0) continue; const int8_t *w = EW[f]; float u = 0, v = W0;
        for (int e = 0; e < 28; e++) { if (!w[e]) continue; float x = s[i + OF[e][0] * W + OF[e][1]], g = (float)w[e]; if (g < 0 && x < 0) g *= .3f; u += g * x; v += fabsf(g * x); }
        u = 1.6f * u / v; u = u > 1 ? 1 : u < -1 ? -1 : u; u = .5f * (s[i] + u); ch += fabsf(u - s[i]); z[i] = u;
    }
    DOT[t][0] += ch;
}
static void close_(int64_t a, int64_t b, int t, void *p)   // holes with the sheet round them
{
    float *z = p; int64_t n = 0;
    for (int64_t r = a; r < b; r++) for (int64_t c = 0, i = r * W; c < W; c++, i++) {
        if (G[i] < 2 || BIG[i]) continue; double A[3][3] = {{0}}, Y[3][3] = {{0}}, m = 0; int quad = 0;
        for (int64_t y = r < 3 ? 0 : r - 3; y <= r + 3 && y < H; y++) for (int64_t x = c < 3 ? 0 : c - 3; x <= c + 3 && x < W; x++) {
            int64_t j = y * W + x; int dc = (int)(x - c), dr = (int)(y - r), d2 = dc * dc + dr * dr; if (d2 > 10 || (BIG[j] != 1 && BIG[j] != 2)) continue;
            double w = exp(-.3 * d2), q[3] = {1, dc, dr}; for (int e = 0; e < 3; e++) { for (int f = 0; f < 3; f++) A[e][f] += w * q[e] * q[f]; for (int k = 0; k < 3; k++) Y[e][k] += w * q[e] * M[k][j]; }
            m++; quad |= dr >= abs(dc) ? 1 : 0; quad |= -dr >= abs(dc) ? 2 : 0; quad |= dc >= abs(dr) ? 4 : 0; quad |= -dc >= abs(dr) ? 8 : 0;
        }
        if (m < 6 || (quad & 3) == 0 || (quad & 12) == 0 || __builtin_popcount((unsigned)quad) < 3) continue;
        double a_ = A[0][0], b_ = A[0][1], d = A[0][2], f = A[1][1], g = A[1][2], l = A[2][2], c0 = f * l - g * g, c1 = d * g - b_ * l, c2 = b_ * g - d * f, D = a_ * c0 + b_ * c1 + d * c2, o[3], u[3], v[3]; if (!(D > 1e-6 * a_ * a_ * a_)) continue;
        for (int k = 0; k < 3; k++) { o[k] = (c0 * Y[0][k] + c1 * Y[1][k] + c2 * Y[2][k]) / D; u[k] = (c1 * Y[0][k] + (a_ * l - d * d) * Y[1][k] + (b_ * d - a_ * g) * Y[2][k]) / D; v[k] = (c2 * Y[0][k] + (b_ * d - a_ * g) * Y[1][k] + (a_ * f - b_ * b_) * Y[2][k]) / D; }
        double e2 = 0, sw = 0;   // do they lie in one plane?
        for (int64_t y = r < 3 ? 0 : r - 3; y <= r + 3 && y < H; y++) for (int64_t x = c < 3 ? 0 : c - 3; x <= c + 3 && x < W; x++) { int64_t j = y * W + x; int dc = (int)(x - c), dr = (int)(y - r), d2 = dc * dc + dr * dr; if (d2 > 10 || (BIG[j] != 1 && BIG[j] != 2)) continue; double w = exp(-.3 * d2); sw += w; for (int k = 0; k < 3; k++) { double h = M[k][j] - o[k] - u[k] * dc - v[k] * dr; e2 += w * h * h; } }
        if (e2 > 2.5 * 2.5 * sw) continue;
        z[3 * i] = (float)o[0]; z[3 * i + 1] = (float)o[1]; z[3 * i + 2] = (float)o[2]; CUT[i] = 1; n++;
    }
    DOT[t][1] += (double)n;
}
static void put(const char *o, const char *e, const void *p, size_t n) { char b[1200]; snprintf(b, sizeof b, "%s.%s", o, e); FILE *f = fopen(b, "wb"); if (!f || fwrite(p, 1, n, f) != n || fclose(f)) die("cannot write", b); }
static void tell(int64_t a, int64_t b, int t, void *p)   // steps over 1.35 of their flat length, .3 mm apart; p: of what stands now alone
{
    int64_t n = 0, h = 0;
    for (int64_t r = a; r < b; r++) if (r % 4 == 1 && r + 4 < H) for (int64_t c = 1; c + 4 < W; c += 4) { int64_t i = r * W + c; if (G[i] < 2 || (p && !BIG[i])) continue; for (int q = 0; q < 2; q++) { int64_t j = q ? i + 4 * W : i + 4; if (G[j] < 2 || (p && !BIG[j])) continue; float d = 0; for (int k = 0; k < 3; k++) { float e = M[k][i] - M[k][j]; d += e * e; } n++; h += d > 32 * 32 * 1.35f * 1.35f; } }
    DOT[t][2] += (double)n; DOT[t][3] += (double)h;
}
static void join(int32_t *sz)   // pieces: what of BIG hangs together over unbroken steps
{
    for (int64_t i = 0; i < N; i++) PAR[i] = (int32_t)i, sz[i] = 0;
    for (int64_t r = 0; r < H; r++) for (int64_t q = 0, i = r * W; q < W; q++, i++) { if (!BIG[i]) continue; if (q && BIG[i - 1] && link(i - 1, 1, q - 1, W)) tie(i, i - 1); if (r && BIG[i - W] && link(i - W, W, r - 1, H)) tie(i, i - W); }
    for (int64_t i = 0; i < N; i++) if (BIG[i]) sz[root((int32_t)i)]++;
}
int main(int c, char **v)
{
    if (c < 5 || strcmp(v[1], "run")) die("run IN OUT THREADS [AREA .1]", nullptr);
    NT = atoi(v[4]); if (NT < 1 || NT > 250) die("threads?", v[4]);
    double um = getenv("UM") ? atof(getenv("UM")) : 9.362, t0 = now(), px = um * 8e-4 * um * 8e-4, m = um * 8e-6, area = c > 5 ? atof(v[5]) : .1; char b[1200]; if (getenv("SLOPE")) SLOPE = (float)atof(getenv("SLOPE"));
    FILE *f = open_(v[2], "xyz", "f4", &H, &W); if (!f) die("no surface at", v[2]);
    N = H * W; if (N > INT32_MAX) die("too many nodes", nullptr);
    size_t fl = (size_t)N * 4; for (int k = 0; k < 3; k++) M[k] = xm(fl);
    float *row = xm((size_t)W * 12); G = bytes(v[2], "g"); if (!G) die("no grades", nullptr);
    uint8_t *air = bytes(v[2], "air"); int64_t known = 0, nb = 0, np = 0, ns = 0;
    for (int64_t r = 0; r < H; r++) { if (fread(row, 12, (size_t)W, f) != (size_t)W) die("short surface", nullptr); for (int64_t q = 0, i = r * W; q < W; q++, i++) { int ok = isfinite(row[3 * q]) && G[i]; if (!ok) G[i] = 0; else if (air && air[i] && G[i] > 1) G[i] = 1; known += G[i] > 1; for (int k = 0; k < 3; k++) M[k][i] = ok ? 2 * row[3 * q + k] - .5f : 0; } }
    fclose(f); free(air); fprintf(stderr, "seam: %lld x %lld nodes, %.0f cm2 known, read in %.0f s\n", (long long)H, (long long)W, (double)known * px, now() - t0);
    PAR = xm(fl); int32_t *sz = xm(fl); BIG = xm((size_t)N); CUT = xm((size_t)N); memset(CUT, 0, (size_t)N); int64_t shaky = 0;
    {   // broken steps in 7 x 7 nodes: running sums
        uint16_t *col = xm((size_t)W * 2); uint8_t *br = xm((size_t)N); for (int64_t r = 0; r < H; r++) for (int64_t q = 0, i = r * W; q < W; q++, i++) br[i] = (uint8_t)((q + 1 < W && G[i] > 1 && G[i + 1] > 1 && !link(i, 1, q, W)) + (r + 1 < H && G[i] > 1 && G[i + W] > 1 && !link(i, W, r, H)));
        memset(col, 0, (size_t)W * 2); for (int64_t r = 0; r < 3 && r < H; r++) for (int64_t q = 0; q < W; q++) col[q] = (uint16_t)(col[q] + br[r * W + q]);
        for (int64_t r = 0; r < H; r++) { if (r + 3 < H) for (int64_t q = 0; q < W; q++) col[q] = (uint16_t)(col[q] + br[(r + 3) * W + q]); if (r > 3) for (int64_t q = 0; q < W; q++) col[q] = (uint16_t)(col[q] - br[(r - 4) * W + q]); int s = 0; for (int64_t q = 0; q < 3 && q < W; q++) s += col[q]; for (int64_t q = 0, i = r * W; q < W; q++, i++) { if (q + 3 < W) s += col[q + 3]; if (q > 3) s -= col[q - 4]; BIG[i] = G[i] > 1 && s < 18; shaky += G[i] > 1 && s >= 18; } }
        free(col); free(br);
    }
    join(sz); int32_t lim = (int32_t)(area / px); for (int64_t i = 0; i < N; i++) { np += sz[i] > 0; ns += sz[i] >= lim; }
    for (int64_t i = 0; i < N; i++) { BIG[i] = BIG[i] && sz[root((int32_t)i)] >= lim; nb += BIG[i]; }
    fprintf(stderr, "seam: flickering ground %.4f of the known; %lld pieces beside it, %lld of them %.2f cm2 and over with %.4f of the known ground, %.0f s\n", (double)shaky / (double)known, (long long)np, (long long)ns, area, (double)nb / (double)known, now() - t0);
    for (int k = 0; k < 3; k++) TX[k] = xm(fl), TY[k] = xm(fl);
    VX = xm(fl); VY = xm(fl); CX = xm(fl); CY = xm(fl); BT = xm(fl); rows(steps, nullptr); float *bx[10] = {TX[0], TX[1], TX[2], TY[0], TY[1], TY[2], VX, VY, CX, CY};
    for (int k = 0; k < 10; k++) { BA = bx[k]; rows(bh, nullptr); rows(bv, nullptr); }
    rows(means, nullptr); free(BT); free(VY); free(CX); free(CY);
    AT = xm(fl); for (int64_t i = 0; i < N; i++) AT[i] = G[i] > 1 && !BIG[i] ? (int32_t)NF++ : -1;
    EW = xm((size_t)NF * 28); rows(ties, nullptr); for (int k = 0; k < 2; k++) { SG[k] = xm(fl); for (int64_t i = 0; i < N; i++) SG[k][i] = BIG[i] ? 1 : 0; }
    int it = 0; double ch = 1; for (; it < 1000 && ch > 2e-5; it++) { rows(spread, nullptr); PH = 1 - PH; ch = take(0) / (double)(NF ? NF : 1); }
    int64_t kept = 0, un = 0, back = 0; for (int64_t i = 0; i < N; i++) if (AT[i] >= 0) { float s = SG[PH][i]; un += fabsf(s) < .3f; if (s > .3f) BIG[i] = 2, kept++; }
    join(sz); uint8_t *snd = xm((size_t)N); memset(snd, 0, (size_t)N); for (int64_t i = 0; i < N; i++) if (BIG[i] == 1) snd[root((int32_t)i)] = 1;
    for (int64_t i = 0; i < N; i++) if (BIG[i] == 2) { int32_t q = root((int32_t)i); if (!snd[q] && sz[q] < lim) BIG[i] = 0, back++; }
    fprintf(stderr, "seam: %lld nodes beside the sound ground, %.4f of the known: %d rounds, %.4f stay, %.4f of them hung with nothing and go too, %.4f undecided go; %.0f s\n", (long long)NF, (double)NF / (double)known, it, (double)kept / (double)known, (double)back / (double)known, (double)un / (double)known, now() - t0);
    for (int k = 0; k < 3; k++) free(TX[k]), free(TY[k]);
    rows(tell, nullptr); double n0 = take(2), h0 = take(3); float *z = xm((size_t)N * 12); take(1); rows(close_, z); int64_t shut = (int64_t)take(1), gone = 0; uint8_t *mv = xm((size_t)N); memset(mv, 0, (size_t)N);
    int64_t far3 = 0, far6 = 0;
    for (int64_t i = 0; i < N; i++) {
        if (G[i] < 2) { CUT[i] = 0; continue; }
        if (BIG[i]) { CUT[i] = 0; continue; }
        if (CUT[i]) { double d = 0; for (int k = 0; k < 3; k++) { double e = z[3 * i + k] - M[k][i]; d += e * e; M[k][i] = z[3 * i + k]; } d = sqrt(d); mv[i] = (uint8_t)(d * 16 > 254 ? 254 : d * 16 + .5); far3 += d > 3; far6 += d > 6; BIG[i] = 3; CUT[i] = 4; } else CUT[i] = 20, gone++;
    }
    free(z); int64_t cutn = 0; double hist[4] = {0};
    for (int64_t r = 0; r < H; r++) for (int64_t q = 0, i = r * W; q < W; q++, i++) {   // steps that still go over
        if (!BIG[i]) continue; for (int j = 0; j < 2; j++) { int64_t e = j ? i + W : i + 1; if ((j ? r + 1 >= H : q + 1 >= W) || !BIG[e] || link(i, e - i, j ? r : q, j ? H : W)) continue; CUT[i] |= (uint8_t)(1 << j); cutn++; double d = 0; for (int k = 0; k < 3; k++) { double x = M[k][e] - M[k][i]; d += x * x; } hist[d < 144 ? 0 : d < 400 ? 1 : d < 1600 ? 2 : 3] += m; }
    }
    for (int64_t r = 0; r < H; r++) for (int64_t q = 0, i = r * W; q < W; q++, i++) if (CUT[i] & 3) for (int64_t y = r < 4 ? 0 : r - 4; y <= r + 4 && y < H; y++) for (int64_t x = q < 4 ? 0 : q - 4; x <= q + 4 && x < W; x++) CUT[y * W + x] |= 8;
    rows(tell, BIG); double n1 = take(2), h1 = take(3);
    fprintf(stderr, "seam: taken out %.4f of the known ground = %.0f cm2; closed of it %.4f = %.0f cm2 (%.4f over 3 voxels from the old place, %.4f over 6), holes %.4f = %.0f cm2; .3 mm steps over 1.35 of their flat length: %.4f before, %.4f after\n", (double)(shut + gone) / (double)known, (double)(shut + gone) * px, (double)shut / (double)known, (double)shut * px, (double)far3 / (double)known, (double)far6 / (double)known, (double)gone / (double)known, (double)gone * px, h0 / n0, h1 / n1);
    fprintf(stderr, "seam: steps that still go over to another sheet: %.1f m; by the length of the step under 12 voxels %.1f, to 20 %.1f, to 40 %.1f, more %.1f\n", (double)cutn * m, hist[0], hist[1], hist[2], hist[3]);
    snprintf(b, sizeof b, "%s.xyz.f4", v[3]); f = fopen(b, "wb"); if (!f) die("cannot write", b);
    for (int64_t r = 0; r < H; r++) { for (int64_t q = 0, i = r * W; q < W; q++, i++) for (int k = 0; k < 3; k++) row[3 * q + k] = G[i] == 1 || BIG[i] ? (M[k][i] + .5f) / 2 : NAN; if (fwrite(row, 12, (size_t)W, f) != (size_t)W) die("cannot write", b); }
    if (fclose(f)) die("cannot write", b);
    put(v[3], "hop.u8", CUT, (size_t)N); put(v[3], "moved.u8", mv, (size_t)N); snprintf(b, sizeof b, "%s.txt", v[3]); f = fopen(b, "w"); if (!f) die("cannot write", b);
    fprintf(f, "%lld %lld 0 0 4\n", (long long)H, (long long)W); fclose(f); fprintf(stderr, "SEAM DONE %.0f s\n", now() - t0); return 0;
}
