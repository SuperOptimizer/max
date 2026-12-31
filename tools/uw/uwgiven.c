/* Known good patches as they come: folders in the tifxyz form (x.tif, y.tif, z.tif, float32, -1 or less where there is nothing; mask.tif, 0: nothing, if it is there) and a table of what is known of their turns.
   A patch is laid on squares of some 8 voxels, as a strip's are: a coarser grid is cut finer on its own bilinear surface, so that its points stay what they are, a finer one is thinned as far as its points then lie within half a voxel of the squares.
   Neighbours under 16 voxels apart hang together and the angle about the centre line runs on between them; what hangs together is a part. Where that does not close (the centre line runs through the patch, or it is folded back upon itself round it) the patch cannot be right. */
#include <dirent.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <zlib.h>
#include "uwgiven.h"
#include "uwpar.h"
static _Noreturn void die(const char *a, const char *b) { fprintf(stderr, "uw given: %s %s\n", a, b), exit(1); }
static void *xm(size_t n) { void *p = calloc(n ? n : 1, 1); if (!p) die("no memory", ""); return uw_got(p, n); }
/* ---- TIFF ---- */
static uint64_t le(const uint8_t *b, int n) { uint64_t v = 0; for (int i = n - 1; i >= 0; i--) v = v << 8 | b[i]; return v; }
static bool lzw(const uint8_t *s, size_t n, uint8_t *o, size_t want)   /* TIFF's: high bit first, a code longer one entry early */
{
    static _Thread_local struct { int pre, len; uint8_t c; } T[4097]; int bits = 9, next = 258, old = -1; uint32_t acc = 0; int have = 0; size_t at = 0, i = 0;
    for (;;) {
        while (have < bits && i < n) acc = acc << 8 | s[i++], have += 8; if (have < bits) return at == want; const int c = (int)(acc >> (have - bits) & ((1u << bits) - 1)); have -= bits;
        if (c == 257) return at == want; if (c == 256) { bits = 9, next = 258, old = -1; continue; }
        #define LEN(k) ((k) < 256 ? 1 : T[k].len)
        if (c > next || (c == next && old < 0)) return false; const int src = c < next || c < 256 ? c : old, l = LEN(src); if (at + (size_t)l + (src != c) > want) return false; int k = src; for (int j = l - 1; j >= 0; j--) { if (k < 256) o[at + (size_t)j] = (uint8_t)k; else o[at + (size_t)j] = T[k].c, k = T[k].pre; }
        const uint8_t first = o[at]; at += (size_t)l; if (src != c) o[at++] = first; if (old >= 0 && next < 4096) T[next].pre = old, T[next].len = LEN(old) + 1, T[next].c = first, next++; old = c; if (next + 1 >= 1 << bits && bits < 12) bits++;
    }
}
float *uw_tiff(const char *path, int64_t *h, int64_t *w)
{
    FILE *f = fopen(path, "rb"); if (!f) return nullptr; fseeko(f, 0, SEEK_END); const size_t L = (size_t)ftello(f); rewind(f); uint8_t *b = xm(L + 16); if (fread(b, 1, L, f) != L) die("cannot read", path); fclose(f);
    if (L < 16 || b[0] != 'I' || b[1] != 'I' || (b[2] != 42 && b[2] != 43)) die("not a little-endian TIFF:", path); const bool big = b[2] == 43; const int es = big ? 20 : 12, os = big ? 8 : 4; const uint64_t ifd = le(b + (big ? 8 : 4), os); if (ifd + 8 > L) die("broken:", path); const uint64_t ne = le(b + ifd, big ? 8 : 2);
    uint64_t W = 0, H = 0, bps = 1, comp = 1, spp = 1, rps = 0, pred = 1, fmt = 1, tw = 0, th = 0, no = 0, nc = 0; const uint8_t *of = nullptr, *cn = nullptr; int ot = 4, ct = 4;
    for (uint64_t i = 0; i < ne; i++) {
        const uint64_t at = ifd + (big ? 8 : 2) + i * (uint64_t)es; if (at + (uint64_t)es > L) die("broken:", path); const uint8_t *e = b + at; const int tag = (int)le(e, 2), ty = (int)le(e + 2, 2), sz = ty == 3 ? 2 : ty == 16 ? 8 : ty == 1 ? 1 : 4; const uint64_t n = le(e + 4, os); const uint8_t *q = e + 4 + os; if (n > L) die("broken:", path); if (n * (uint64_t)sz > (uint64_t)os) { const uint64_t p = le(q, os); if (p + n * (uint64_t)sz > L) { if (tag >= 32768 || ty == 2) continue; die("broken:", path); } q = b + p; } const uint64_t v = le(q, sz);
        if (tag == 256) W = v; else if (tag == 257) H = v; else if (tag == 258) bps = v; else if (tag == 259) comp = v; else if (tag == 277) spp = v; else if (tag == 278) rps = v; else if (tag == 317) pred = v; else if (tag == 339) fmt = v; else if (tag == 322) tw = v; else if (tag == 323) th = v; else if (tag == 273 || tag == 324) of = q, no = n, ot = sz; else if (tag == 279 || tag == 325) cn = q, nc = n, ct = sz;
    }
    const size_t B = (size_t)bps / 8; if (!W || !H || W > 1 << 24 || H > 1 << 24 || !of || !cn || no != nc || spp != 1 || (bps != 8 && bps != 16 && bps != 32)) die("one channel of 8, 16 or 32 bits is needed:", path); if (comp != 1 && comp != 5 && comp != 8 && comp != 32946) die("packed in a way that is not read (plain, LZW and deflate are):", path);
    const bool tiles = tw && th; const uint64_t cw = tiles ? tw : W, ch = tiles ? th : rps && rps < H ? rps : H, nx = (W + cw - 1) / cw, ny = (H + ch - 1) / ch; if (no < nx * ny) die("parts are missing in", path); float *o = xm(4 * (size_t)(W * H)); uint8_t *t = xm((size_t)(cw * ch) * B + 8), *u = xm((size_t)cw * B + 8);
    for (uint64_t k = 0; k < nx * ny; k++) {
        const uint64_t p = le(of + k * (uint64_t)ot, ot), n = le(cn + k * (uint64_t)ct, ct), y0 = k / nx * ch, x0 = k % nx * cw, rows = tiles ? ch : y0 + ch < H ? ch : H - y0; const size_t want = (size_t)(cw * rows) * B; if (!n) { memset(t, 0, want); continue; } if (p + n > L) die("broken:", path);
        if (comp == 1) { if (n < want) die("short:", path); memcpy(t, b + p, want); } else if (comp == 5) { if (!lzw(b + p, (size_t)n, t, want)) die("LZW does not unpack:", path); } else { uLongf g = (uLongf)want; if (uncompress(t, &g, b + p, (uLong)n) != Z_OK || g != want) die("deflate does not unpack:", path); }
        for (uint64_t y = 0; y < rows; y++) {
            uint8_t *r = t + (size_t)(y * cw) * B; if (pred == 2) { for (uint64_t x = 1; x < cw; x++) { const uint64_t v = le(r + x * B, (int)B) + le(r + (x - 1) * B, (int)B); for (size_t q = 0; q < B; q++) r[x * B + q] = (uint8_t)(v >> 8 * q); } }
            else if (pred == 3) { for (size_t x = 1; x < (size_t)cw * B; x++) r[x] = (uint8_t)(r[x] + r[x - 1]); memcpy(u, r, (size_t)cw * B); for (uint64_t x = 0; x < cw; x++) for (size_t q = 0; q < B; q++) r[x * B + q] = u[(B - 1 - q) * (size_t)cw + x]; } else if (pred != 1) die("foretold in a way that is not read:", path);
            if (y0 + y < H) for (uint64_t x = 0; x < cw && x0 + x < W; x++) { float v; if (fmt == 3 && B == 4) memcpy(&v, r + 4 * x, 4); else v = (float)le(r + x * B, (int)B); o[(y0 + y) * W + x0 + x] = v; }
        }
    }
    free(t), free(u), free(b); *h = (int64_t)H, *w = (int64_t)W; return o;
}
/* ---- a patch on squares ---- */
static int *PA, *MM;
static int top(int i) { int r = i, s = 0; while (PA[r] != r) s += MM[r], r = PA[r]; while (PA[i] != r && i != r) { const int n = PA[i], m = MM[i]; PA[i] = r, MM[i] = s, s -= m, i = n; } return r; }
static bool tie(int a, int b, int k) { const int p = top(a), q = top(b), d = (p == a ? 0 : MM[a]) + k - (q == b ? 0 : MM[b]); if (p == q) return d != 0; if (p < q) PA[q] = p, MM[q] = d; else PA[p] = q, MM[p] = -d; return false; }
static int fc(const void *a, const void *b) { const float x = *(const float *)a, y = *(const float *)b; return (x > y) - (x < y); }
static float dist(const float *a, const float *b) { return sqrtf((a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]) + (a[2] - b[2]) * (a[2] - b[2])); }
typedef struct { int64_t i; float f; } pos;   /* a line of the new grid: old line i and f of the way to the next */
static pos *lines(int64_t n, float step, int64_t thin, int64_t *m)
{
    pos *o = xm(sizeof *o * (size_t)(n * 32 + 2)); *m = 0; const int cut = step > 11 ? (int)fminf(32, rintf(step / 8)) : 1;
    if (cut > 1) { for (int64_t i = 0; i + 1 < n; i++) for (int k = 0; k < cut; k++) o[(*m)++] = (pos){i, (float)k / (float)cut}; o[(*m)++] = (pos){n - 1, 0}; return o; }
    int64_t i = 0; for (; i < n; i += thin) o[(*m)++] = (pos){i, 0}; i -= thin; if (*m > 1 && (float)(n - 1 - i) * step >= 3.3f) o[(*m)++] = (pos){n - 1, 0}; return o;   /* (the rim: a last line where a square as small as that still counts as one) */
}
static bool at(const float *P, int64_t h, int64_t w, pos r, pos c, float far, float *o)
{
    const int64_t i1 = r.f > 0 ? r.i + 1 : r.i, j1 = c.f > 0 ? c.i + 1 : c.i; if (i1 >= h || j1 >= w) return false; const float *q[4] = {P + 3 * (r.i * w + c.i), P + 3 * (r.i * w + j1), P + 3 * (i1 * w + c.i), P + 3 * (i1 * w + j1)}; for (int k = 0; k < 4; k++) if (isnan(q[k][0])) return false;
    if (far > 0 && (dist(q[0], q[1]) > far || dist(q[2], q[3]) > far || dist(q[0], q[2]) > far || dist(q[1], q[3]) > far)) return false;   /* torn */
    for (int a = 0; a < 3; a++) o[a] = (1 - r.f) * ((1 - c.f) * q[0][a] + c.f * q[1][a]) + r.f * ((1 - c.f) * q[2][a] + c.f * q[3][a]); return true;
}
static float middling(const float *P, int64_t h, int64_t w, int64_t di, int64_t dj)
{
    const int64_t N = (h - di) * (w - dj), st = N / 20000 + 1; float *v = xm(4 * (size_t)(N / st + 2)); int64_t n = 0; for (int64_t k = 0; k < N; k += st) { const float *a = P + 3 * (k / (w - dj) * w + k % (w - dj)), *b = a + 3 * (di * w + dj); if (!isnan(a[0]) && !isnan(b[0])) v[n++] = dist(a, b); }
    qsort(v, (size_t)n, 4, fc); const float m = n ? v[n / 2] : 0; free(v); return m;
}
typedef struct { char name[200], group[64]; int how, num; bool has, used; float at[3]; } row;
static int byname(const void *a, const void *b) { return strcmp(*(char *const *)a, *(char *const *)b); }
static int bycr(const void *a, const void *b) { const gnode *x = a, *y = b; return x->c != y->c ? (x->c > y->c) - (x->c < y->c) : (x->r > y->r) - (x->r < y->r); }
int64_t uw_patches(const char *dir, const char *table, double scale, int sense, int hand, void (*axis)(double, double *, double *), int col0, gnode **nodes, gpart **parts, int *np, int *bad)
{
    char p[1400], l[1024]; char **nm = xm(8 * 100000); int nn = 0, nr = 0; DIR *d = opendir(dir); if (!d) die("no folder", dir);
    for (struct dirent *e; (e = readdir(d));) { if (*e->d_name == '.' || nn == 100000) continue; snprintf(p, sizeof p, "%s/%s/x.tif", dir, e->d_name); FILE *f = fopen(p, "rb"); if (!f) continue; fclose(f); if (strlen(e->d_name) > 199) die("too long a name:", e->d_name); nm[nn++] = strdup(e->d_name); } closedir(d); if (!nn) die("no folder with an x.tif in", dir); qsort(nm, (size_t)nn, sizeof *nm, byname);
    row *R = xm(sizeof *R * 100000); if (strcmp(table, "-")) {
        FILE *f = fopen(table, "r"); if (!f) die("cannot read", table);
        for (int ln = 1; fgets(l, sizeof l, f); ln++) {
            char w[8][200] = {0}; const int n = sscanf(l, "%199s %199s %199s %199s %199s %199s %199s %199s", w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7]); if (n < 1 || w[0][0] == '#') continue; if (nr == 100000) die("too many lines:", table); row *r = R + nr++; snprintf(r->name, sizeof r->name, "%s", w[0]); int k = 1; char *e = nullptr; bool ok = true;
            if (n > k && !strcmp(w[k], "abs")) r->how = 1, r->num = (int)strtol(w[k + 1], &e, 10), ok = w[k + 1][0] && !*e, k += 2; else if (n > k && !strcmp(w[k], "rel")) { ok = strlen(w[k + 1]) < sizeof r->group && w[k + 1][0]; if (ok) memcpy(r->group, w[k + 1], strlen(w[k + 1]) + 1); r->how = 2, r->num = (int)strtol(w[k + 2], &e, 10), ok = ok && w[k + 2][0] && !*e, k += 3; }
            if (ok && n == k + 3) { r->has = true; for (int a = 0; a < 3; a++) { r->at[a] = strtof(w[k + a], &e); ok = ok && !*e; } } else ok = ok && n == k; if (!ok) { snprintf(p, sizeof p, "%s, line %d: NAME [abs N | rel GROUP K] [z y x] (whole numbers N and K), not: %s", table, ln, l); die("the table", p); }
            for (int q = 0; q < nr - 1; q++) if (!strcmp(R[q].name, r->name)) die("twice in the table:", r->name);
        } fclose(f);
    }
    int64_t n = 0, cap = 1 << 16, lone = 0; gnode *N = xm(sizeof *N * (size_t)cap); int cp = 64, m = 0, without = 0; gpart *Q = xm(sizeof *Q * (size_t)cp); *bad = 0; int col = col0;
    for (int k = 0; k < nn; k++) {
        float *T[4]; int64_t h[4], w[4]; const char *E[4] = {"z", "y", "x", "mask"}; for (int a = 0; a < 4; a++) { snprintf(p, sizeof p, "%s/%s/%s.tif", dir, nm[k], E[a]); T[a] = uw_tiff(p, h + a, w + a); if (a < 3 && (!T[a] || h[a] != h[0] || w[a] != w[0])) die("missing, or of another size than the others:", p); }
        const int64_t H = h[0], W = w[0]; float *P = xm(12 * (size_t)(H * W)); int64_t good = 0; for (int64_t i = 0; i < H * W; i++) {
            float v[3]; bool ok = true, zero = true; for (int a = 0; a < 3; a++) v[a] = T[a][i], ok = ok && isfinite(v[a]) && v[a] > -1, zero = zero && v[a] == 0; if (T[3]) ok = ok && T[3][(i / W * h[3] + h[3] / 2) / H * w[3] + (i % W * w[3] + w[3] / 2) / W] != 0; good += ok = ok && !zero; for (int a = 0; a < 3; a++) P[3 * i + a] = ok ? (float)(((double)v[a] + .5) * scale - .5) : NAN; }
        for (int a = 0; a < 4; a++) free(T[a]); if (H < 2 || W < 2 || good < 4) die("next to nothing in", nm[k]);
        row *r = nullptr; for (int q = 0; q < nr; q++) if (!strcmp(R[q].name, nm[k])) r = R + q, r->used = true; without += !r;
        const float sr = middling(P, H, W, 1, 0), sc = middling(P, H, W, 0, 1); if (!(sr > 0) || !(sc > 0)) die("no neighbours in", nm[k]); int64_t tr = sr > 11 ? 1 : (int64_t)fmaxf(1, floorf(8.5f / sr)), tc = sc > 11 ? 1 : (int64_t)fmaxf(1, floorf(8.5f / sc)), nh = 0, nw = 0; const float far = fmaxf(16, 3 * fmaxf(sr, sc)); pos *rl = nullptr, *cl = nullptr; float dev = 0, *G = nullptr;
        for (;;) {   /* thinned less where the squares would leave the patch's own points by over half a voxel */
            free(rl), free(cl), free(G); rl = lines(H, sr, tr, &nh), cl = lines(W, sc, tc, &nw); G = xm(12 * (size_t)(nh * nw)); for (int64_t i = 0; i < nh * nw; i++) if (!at(P, H, W, rl[i / nw], cl[i % nw], rl[i / nw].f > 0 || cl[i % nw].f > 0 ? far : 0, G + 3 * i)) G[3 * i] = NAN;
            dev = 0; if (tr > 1 || tc > 1) for (int64_t a = 0; a + 1 < nh; a++) for (int64_t b = 0; b + 1 < nw; b++) { const float *q[4] = {G + 3 * (a * nw + b), G + 3 * (a * nw + b + 1), G + 3 * ((a + 1) * nw + b), G + 3 * ((a + 1) * nw + b + 1)}; if (isnan(q[0][0]) || isnan(q[1][0]) || isnan(q[2][0]) || isnan(q[3][0])) continue; float u[3], v[3]; for (int c = 0; c < 3; c++) u[c] = q[1][c] + q[3][c] - q[0][c] - q[2][c], v[c] = q[2][c] + q[3][c] - q[0][c] - q[1][c]; float e[3] = {u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]}; const float el = sqrtf(e[0] * e[0] + e[1] * e[1] + e[2] * e[2]) + 1e-9f;
                for (int64_t i = rl[a].i; i <= rl[a + 1].i; i++) for (int64_t j = cl[b].i; j <= cl[b + 1].i; j++) { const float *x = P + 3 * (i * W + j); if (isnan(x[0])) continue; const float f = (float)(i - rl[a].i) / (float)(rl[a + 1].i - rl[a].i), g = (float)(j - cl[b].i) / (float)(cl[b + 1].i - cl[b].i); float o = 0; for (int c = 0; c < 3; c++) o += e[c] / el * (x[c] - ((1 - f) * ((1 - g) * q[0][c] + g * q[1][c]) + f * ((1 - g) * q[2][c] + g * q[3][c]))); if (fabsf(o) > dev) dev = fabsf(o); } }
            const bool a = tr > 1 && (float)(tr / 2) * sr >= 3.3f, b = tc > 1 && (float)(tc / 2) * sc >= 3.3f; if (dev <= .5f || (!a && !b)) break; if (a) tr /= 2; if (b) tc /= 2;
        }
        /* what hangs together; the angle carried along */
        const int64_t M = nh * nw; if (M > INT32_MAX / 2) die("too large:", nm[k]); PA = xm(4 * (size_t)M), MM = xm(4 * (size_t)M); float *th = xm(4 * (size_t)M); int64_t off = 0; float where[3] = {0};
        for (int64_t i = 0; i < M; i++) {
            PA[i] = (int)i; const float *q = G + 3 * i; if (isnan(q[0])) continue; double y, x; axis(q[0], &y, &x); th[i] = (float)atan2(q[1] - y, q[2] - x);
            for (int s = 0; s < 2; s++) { if (s ? i % nw == 0 : i < nw) continue; const int64_t j = s ? i - 1 : i - nw; if (isnan(G[3 * j]) || dist(q, G + 3 * j) >= 16) continue; if (tie((int)j, (int)i, (int)lrintf((th[j] - th[i]) / (float)(2 * M_PI)))) { if (!off++) memcpy(where, q, 12); } }
        }
        if (off) { fprintf(stderr, "uw given: CONTRADICTION: %s does not close round the centre line: carried round one of its own loops the count of turns ends on another number, first seen at z y x %.1f %.1f %.1f (%lld places). The centre line runs through the patch there, or the patch leads from one turn to another.\n", nm[k], where[0], where[1], where[2], (long long)off); ++*bad; }
        /* squares: how many a part has, and which way they face */
        int *sq = xm(4 * (size_t)M), *ou = xm(4 * (size_t)M), *id = xm(4 * (size_t)M); int64_t all = 0, faces = 0;
        for (int64_t i = 0; i < M - nw; i++) { if (i % nw + 1 == nw || isnan(G[3 * i]) || isnan(G[3 * i + 3]) || isnan(G[3 * (i + nw)]) || isnan(G[3 * (i + nw) + 3])) continue; const int t = top((int)i); if (t != top((int)i + 1) || t != top((int)(i + nw)) || t != top((int)(i + nw + 1))) continue; float u[3], v[3]; for (int c = 0; c < 3; c++) u[c] = G[3 * i + 3 + c] + G[3 * (i + nw) + 3 + c] - G[3 * i + c] - G[3 * (i + nw) + c], v[c] = G[3 * (i + nw) + c] + G[3 * (i + nw) + 3 + c] - G[3 * i + c] - G[3 * i + 3 + c]; double y, x; axis(G[3 * i], &y, &x); const float e1 = u[2] * v[0] - u[0] * v[2], e2 = u[0] * v[1] - u[1] * v[0]; const bool o = e1 * (G[3 * i + 1] - (float)y) + e2 * (G[3 * i + 2] - (float)x) > 0; sq[t]++, ou[t] += o, all++, faces += o; }
        if (!all) die("no whole square of 8 voxels in", nm[k]); const bool turn = (2 * faces >= all) != (hand > 0); const int first = m; int64_t named = -1; float best = 1e30f;
        for (int64_t i = 0; i < M; i++) if (!isnan(G[3 * i]) && sq[top((int)i)]) { if (r && r->has) { float g[3]; for (int a = 0; a < 3; a++) g[a] = (float)(((double)r->at[a] + .5) * scale - .5); const float e = dist(g, G + 3 * i); if (e < best) best = e, named = i; } else if (named < 0) named = i; }
        if (r && r->has && best > 32) { snprintf(p, sizeof p, "%s: the point its number belongs to lies %.0f voxels off the patch", nm[k], best); die(p, ""); }
        const int nt = top((int)named); id[nt] = ++m; for (int64_t i = 0; i < M; i++) if (PA[i] == i && sq[i] && !id[i]) id[i] = ++m; while (m > cp) if (!(Q = realloc(Q, sizeof *Q * (size_t)(cp *= 2)))) die("no memory", ""); memset(Q + first, 0, sizeof *Q * (size_t)(m - first));
        if (n + M > cap) { cap = 2 * (n + M); if (!(N = realloc(N, sizeof *N * (size_t)cap))) die("no memory", ""); } const int64_t n0 = n;
        for (int64_t j = 0; j < nw; j++) for (int64_t i = 0; i < nh; i++) { const int64_t g = i * nw + (turn ? nw - 1 - j : j); if (isnan(G[3 * g])) continue; const int t = top((int)g); if (!sq[t]) { lone++; continue; } N[n++] = (gnode){{G[3 * g], G[3 * g + 1], G[3 * g + 2]}, th[g], id[t] - 1, sense * (g == t ? 0 : MM[g]), col + (int)j, (int)i}; if (g == named) Q[first].at = n - 1; }
        for (int q = first; q < m; q++) { gpart *g = Q + q; snprintf(g->name, sizeof g->name, "%s", nm[k]); g->patch = k, g->part = q - first, g->parts = m - first, g->dev = dev, g->a = n0, g->b = n; if (q == first && r) g->how = r->how, g->num = r->num, memcpy(g->group, r->group, sizeof g->group); }
        for (int64_t i = 0; i < M; i++) if (sq[i]) Q[id[i] - 1].out = (float)(turn ? sq[i] - ou[i] : ou[i]) / (float)sq[i] ;
        for (int q = first + 1; q < m; q++) { int64_t i = n0; while (N[i].part != q) i++; Q[q].at = i; } int *m0 = xm(4 * (size_t)(m - first)); for (int q = first; q < m; q++) m0[q - first] = N[Q[q].at].m; for (int64_t i = n0; i < n; i++) N[i].m -= m0[N[i].part - first]; free(m0);
        if (m - first > 1) printf("uw given: %s lies in %d parts that do not hang together: %s only for the part with the point z y x %.1f %.1f %.1f; the others count as patches without a number\n", nm[k], m - first, r && r->how ? "its number is" : "one unknown number each; the first is", N[Q[first].at].p[0], N[Q[first].at].p[1], N[Q[first].at].p[2]);
        col += (int)nw + 2; free(P), free(G), free(rl), free(cl), free(PA), free(MM), free(th), free(sq), free(ou), free(id);
    }
    for (int q = 0; q < nr; q++) if (!R[q].used) die("in the table, but there is no such folder:", R[q].name); qsort(N, (size_t)n, sizeof *N, bycr); 
    printf("uw given: %d patches in %d parts, %lld nodes%s", nn, m, (long long)n, without ? "" : "\n"); if (without) printf("; %d of them have no line in the table: taken without a number\n", without); if (lone) printf("uw given: %lld points left out: they make no square of some 8 voxels with their neighbours\n", (long long)lone);
    *nodes = N, *parts = Q, *np = m; free(R), free(nm); return n;
}
