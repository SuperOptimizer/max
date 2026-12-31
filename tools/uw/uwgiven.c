/* Known good patches as they come: folders in the tifxyz form (x.tif, y.tif, z.tif, float32, -1 or less where there is nothing; mask.tif, 0: nothing, if it is there), on the disk or in zip files as they are, and a table of what is known of their turns.
   A patch is laid on squares of some 8 voxels, as a strip's are: a coarser grid is cut finer on its own bilinear surface, so that its points stay what they are, a finer one is thinned as far as its points then lie within half a voxel of the squares.
   Neighbours under 16 voxels apart hang together and the angle about the centre line runs on between them; what hangs together is a part. Where that does not close (the centre line runs through the patch, or it is folded back upon itself round it) the patch cannot be right. */
#include <dirent.h>
#include <math.h>
#include <stdarg.h>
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
static float *tiff(uint8_t *b, size_t L, const char *path, int64_t *h, int64_t *w)   /* b: the file, 16 bytes of room behind it; given back here */
{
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
static uint8_t *file_(const char *path, size_t *L)
{
    FILE *f = fopen(path, "rb"); if (!f) return nullptr; fseeko(f, 0, SEEK_END); *L = (size_t)ftello(f); rewind(f); uint8_t *b = xm(*L + 16); if (fread(b, 1, *L, f) != *L) die("cannot read", path); fclose(f); return b;
}
float *uw_tiff(const char *path, int64_t *h, int64_t *w) { size_t L; uint8_t *b = file_(path, &L); return b ? tiff(b, L, path, h, w) : nullptr; }
/* ---- where the patches lie: folders, or folders in zip files, which are read where they are ---- */
typedef struct { uint64_t at, packed, size; int how; } entry;
typedef struct { char name[200]; const char *zip; entry e[4]; } item;   /* z, y, x, mask */
typedef struct { char *dir; int which; entry e; } inzip;
static int byitem(const void *a, const void *b) { return strcmp(((const item *)a)->name, ((const item *)b)->name); }
static int byinzip(const void *a, const void *b) { const inzip *x = a, *y = b; const int c = strcmp(x->dir, y->dir); return c ? c : x->which - y->which; }
static const char *const FILES[4] = {"z.tif", "y.tif", "x.tif", "mask.tif"};
static item *add(item **I, int *n, int *cap, const char *name, const char *zip) { if (*n == *cap && !(*I = realloc(*I, sizeof **I * (size_t)(*cap = *cap ? 2 * *cap : 1024)))) die("no memory", ""); item *q = *I + (*n)++; memset(q, 0, sizeof *q); if (strlen(name) >= sizeof q->name) die("too long a name:", name); memcpy(q->name, name, strlen(name) + 1), q->zip = zip; return q; }
static void unlist(const char *path, item **I, int *n, int *cap)   /* the folders in a zip file */
{
    FILE *f = fopen(path, "rb"); if (!f) die("cannot read", path); fseeko(f, 0, SEEK_END); const int64_t L = ftello(f), t = L < 65557 ? L : 65557; uint8_t *b = xm((size_t)t + 4); fseeko(f, L - t, SEEK_SET); if (fread(b, 1, (size_t)t, f) != (size_t)t) die("cannot read", path);
    int64_t i = t - 22; while (i >= 0 && le(b + i, 4) != 0x06054b50) i--; if (i < 0) die("not a zip file, or not whole:", path); const uint64_t ne = le(b + i + 10, 2), cs = le(b + i + 12, 4), co = le(b + i + 16, 4); free(b); if (ne == 65535 || co == 0xffffffff || co + cs > (uint64_t)L) die("a zip file of over 65,534 files or 4 GB is not read:", path);
    b = xm(cs + 64); fseeko(f, (off_t)co, SEEK_SET); if (fread(b, 1, cs, f) != cs) die("cannot read", path); fclose(f); inzip *Z = xm(sizeof *Z * (ne + 1)); size_t m = 0; const uint8_t *p = b; char s[1024], *zip = strdup(path);
    for (uint64_t k = 0; k < ne; k++) {
        if (p + 46 > b + cs || le(p, 4) != 0x02014b50) die("broken zip file:", path); const size_t nl = le(p + 28, 2), ol = le(p + 30, 2) + le(p + 32, 2); if (p + 46 + nl + ol > b + cs) die("broken zip file:", path);
        if (nl < sizeof s) { memcpy(s, p + 46, nl), s[nl] = 0; char *e = strrchr(s, '/'); for (int a = 0; e && a < 4; a++) if (!strcmp(e + 1, FILES[a])) { *e = 0; Z[m++] = (inzip){strdup(s), a, {le(p + 42, 4), le(p + 20, 4), le(p + 24, 4), (int)le(p + 10, 2)}}; if (Z[m - 1].e.how && Z[m - 1].e.how != 8) die("packed in a way that is not read (plain and deflate are):", path); break; } }
        p += 46 + nl + ol;
    }
    qsort(Z, m, sizeof *Z, byinzip); item *q = nullptr; for (size_t k = 0; k < m; k++) { if (!k || strcmp(Z[k].dir, Z[k - 1].dir)) { const char *e = strrchr(Z[k].dir, '/'); q = add(I, n, cap, e ? e + 1 : Z[k].dir, zip); } q->e[Z[k].which] = Z[k].e; } for (size_t k = 0; k < m; k++) free(Z[k].dir); free(Z), free(b);
}
static float *layer(const gask *A, const item *I, int a, int64_t *h, int64_t *w)
{
    char p[1400]; if (!I->zip) { snprintf(p, sizeof p, "%s/%s/%s", A->dir, I->name, FILES[a]); return uw_tiff(p, h, w); } const entry *e = I->e + a; snprintf(p, sizeof p, "%s in %s", I->name, I->zip); if (!e->size) return nullptr;
    FILE *f = fopen(I->zip, "rb"); uint8_t l[30]; if (!f) die("cannot read", I->zip); fseeko(f, (off_t)e->at, SEEK_SET); if (fread(l, 1, 30, f) != 30 || le(l, 4) != 0x04034b50) die("broken zip file:", p); fseeko(f, (off_t)(le(l + 26, 2) + le(l + 28, 2)), SEEK_CUR); uint8_t *b = xm(e->packed + 16); if (fread(b, 1, e->packed, f) != e->packed) die("cannot read", p); fclose(f);
    if (e->how == 8) { uint8_t *o = xm(e->size + 16); z_stream z = {.next_in = b, .avail_in = (uInt)e->packed, .next_out = o, .avail_out = (uInt)e->size}; if (inflateInit2(&z, -15) != Z_OK || inflate(&z, Z_FINISH) != Z_STREAM_END || z.total_out != e->size) die("does not unpack:", p); inflateEnd(&z), free(b), b = o; }
    return tiff(b, (size_t)e->size, p, h, w);
}
/* ---- a patch on squares ---- */
static _Thread_local int *PA, *MM;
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
typedef struct { char name[200], group[64]; int how, num, line; bool has, used; float at[3]; } row;
static int byrow(const void *a, const void *b) { return strcmp(((const row *)a)->name, ((const row *)b)->name); }
static row *rows_(const char *table, int *n)
{
    char l[1024], p[1400]; *n = 0; int cap = 1024; row *R = xm(sizeof *R * (size_t)cap); if (!strcmp(table, "-")) return R; FILE *f = fopen(table, "r"); if (!f) die("cannot read", table);
    for (int ln = 1; fgets(l, sizeof l, f); ln++) {
        char w[8][200] = {0}; const int m = sscanf(l, "%199s %199s %199s %199s %199s %199s %199s %199s", w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7]); if (m < 1 || w[0][0] == '#') continue; if (*n == cap && !(R = realloc(R, sizeof *R * (size_t)(cap *= 2)))) die("no memory", ""); row *r = R + (*n)++; memset(r, 0, sizeof *r), memcpy(r->name, w[0], sizeof r->name), r->line = ln; int k = 1; char *e = nullptr; bool ok = true;
        if (m > k && !strcmp(w[k], "abs")) r->how = 1, r->num = (int)strtol(w[k + 1], &e, 10), ok = w[k + 1][0] && !*e, k += 2; else if (m > k && !strcmp(w[k], "rel")) { ok = strlen(w[k + 1]) < sizeof r->group && w[k + 1][0]; if (ok) memcpy(r->group, w[k + 1], strlen(w[k + 1]) + 1); r->how = 2, r->num = (int)strtol(w[k + 2], &e, 10), ok = ok && w[k + 2][0] && !*e, k += 3; }
        if (ok && m == k + 3) { r->has = true; for (int a = 0; a < 3; a++) { r->at[a] = strtof(w[k + a], &e); ok = ok && !*e; } } else ok = ok && m == k; if (!ok) { snprintf(p, sizeof p, "%s, line %d: NAME [abs N | rel GROUP K] [z y x] (whole numbers N and K), not: %s", table, ln, l); die("the table", p); }
    } fclose(f); qsort(R, (size_t)*n, sizeof *R, byrow); for (int i = 1; i < *n; i++) if (!strcmp(R[i].name, R[i - 1].name)) die("twice in the table:", R[i].name); return R;
}
static void onto(const double M[12], const float p[3], float o[3]) { for (int a = 0; a < 3; a++) o[a] = (float)(M[4 * a] * (double)p[0] + M[4 * a + 1] * (double)p[1] + M[4 * a + 2] * (double)p[2] + M[4 * a + 3]); }
/* one patch: read, laid on squares, in parts, its turns followed */
typedef struct { gnode *N; int64_t n, lone; gpart *Q; int m, cols; gaway *W; int nw, open; bool none, empty; char why[300]; } laid;
typedef struct { const gask *A; const item *I; row *R; int nr; laid *L; _Atomic int64_t bytes; } layjob;
static void lay(int64_t k, void *v)
{
    layjob *J = v; const gask *A = J->A; const item *I = J->I + k; laid *o = J->L + k; float *T[4] = {0}, *P = nullptr, *G = nullptr; int64_t h[4] = {0}, w[4] = {0}; pos *rl = nullptr, *cl = nullptr; row *r = J->nr ? bsearch(I->name, J->R, (size_t)J->nr, sizeof *J->R, byrow) : nullptr; if (r) r->used = true; o->none = !r; if (!r && A->listed) { o->empty = true; return; }
    #define NOT(...) do { snprintf(o->why, sizeof o->why, __VA_ARGS__); goto out; } while (0)
    const bool cut = A->zlo > -1e29f || A->zhi < 1e29f; for (int a = 0; a < 4; a++) {
        T[a] = layer(A, I, a, h + a, w + a); if (a < 3 && (!T[a] || h[a] != h[0] || w[a] != w[0])) NOT("%s missing, or of another size than the others", FILES[a]);
        if (!a && cut && fabs(A->map[1]) + fabs(A->map[2]) < 1e-3) { bool in = false; for (int64_t i = 0; i < h[0] * w[0] && !in; i++) { const double z = A->map[0] * (double)T[0][i] + A->map[3]; in = T[0][i] > -1 && z > A->zlo - 48 && z < A->zhi + 48; } if (!in) { o->empty = true; goto out; } }   /* (all of it lies in other planes) */
    }
    const int64_t H = h[0], W = w[0]; P = xm(12 * (size_t)(H * W)); int64_t good = 0; for (int64_t i = 0; i < H * W; i++) {
        float q[3]; bool ok = true, zero = true; for (int a = 0; a < 3; a++) q[a] = T[a][i], ok = ok && isfinite(q[a]) && q[a] > -1, zero = zero && q[a] == 0; if (T[3]) ok = ok && T[3][(i / W * h[3] + h[3] / 2) / H * w[3] + (i % W * w[3] + w[3] / 2) / W] != 0; good += ok = ok && !zero; if (ok) onto(A->map, q, P + 3 * i); else P[3 * i] = P[3 * i + 1] = P[3 * i + 2] = NAN; }
    for (int a = 0; a < 4; a++) free(T[a]), T[a] = nullptr; if (H < 2 || W < 2 || good < 4) NOT("next to nothing in it");
    const float sr = middling(P, H, W, 1, 0), sc = middling(P, H, W, 0, 1); if (!(sr > 0) || !(sc > 0)) NOT("its points have no neighbours"); int64_t tr = sr > 11 ? 1 : (int64_t)fmaxf(1, floorf(8.5f / sr)), tc = sc > 11 ? 1 : (int64_t)fmaxf(1, floorf(8.5f / sc)), nh = 0, nw = 0; const float far = fmaxf(16, 3 * fmaxf(sr, sc)); float dev = 0;
    for (;;) {   /* thinned less where the squares would leave the patch's own points by over half a voxel (--thin) */
        free(rl), free(cl), free(G); rl = lines(H, sr, tr, &nh), cl = lines(W, sc, tc, &nw); G = xm(12 * (size_t)(nh * nw)); for (int64_t i = 0; i < nh * nw; i++) if (!at(P, H, W, rl[i / nw], cl[i % nw], rl[i / nw].f > 0 || cl[i % nw].f > 0 ? far : 0, G + 3 * i)) G[3 * i] = NAN;
        dev = 0; if (tr > 1 || tc > 1) for (int64_t a = 0; a + 1 < nh; a++) for (int64_t b = 0; b + 1 < nw; b++) { const float *q[4] = {G + 3 * (a * nw + b), G + 3 * (a * nw + b + 1), G + 3 * ((a + 1) * nw + b), G + 3 * ((a + 1) * nw + b + 1)}; if (isnan(q[0][0]) || isnan(q[1][0]) || isnan(q[2][0]) || isnan(q[3][0])) continue; float u[3], x3[3]; for (int c = 0; c < 3; c++) u[c] = q[1][c] + q[3][c] - q[0][c] - q[2][c], x3[c] = q[2][c] + q[3][c] - q[0][c] - q[1][c]; float e[3] = {u[1] * x3[2] - u[2] * x3[1], u[2] * x3[0] - u[0] * x3[2], u[0] * x3[1] - u[1] * x3[0]}; const float el = sqrtf(e[0] * e[0] + e[1] * e[1] + e[2] * e[2]) + 1e-9f;
            for (int64_t i = rl[a].i; i <= rl[a + 1].i; i++) for (int64_t j = cl[b].i; j <= cl[b + 1].i; j++) { const float *x = P + 3 * (i * W + j); if (isnan(x[0])) continue; const float f = (float)(i - rl[a].i) / (float)(rl[a + 1].i - rl[a].i), g = (float)(j - cl[b].i) / (float)(cl[b + 1].i - cl[b].i); float d = 0; for (int c = 0; c < 3; c++) d += e[c] / el * (x[c] - ((1 - f) * ((1 - g) * q[0][c] + g * q[1][c]) + f * ((1 - g) * q[2][c] + g * q[3][c]))); if (fabsf(d) > dev) dev = fabsf(d); } }
        const bool a = tr > 1 && (float)(tr / 2) * sr >= 3.3f, b = tc > 1 && (float)(tc / 2) * sc >= 3.3f; if (dev <= A->thin || (!a && !b)) break; if (a) tr /= 2; if (b) tc /= 2;
    }
    /* what hangs together; the angle carried along */
    const int64_t M = nh * nw; if (M > INT32_MAX / 2) NOT("too large"); PA = xm(4 * (size_t)M), MM = xm(4 * (size_t)M); float *th = xm(4 * (size_t)M); int *rip = xm(4 * (size_t)M), nrip = 0;
    for (int64_t i = 0; i < M; i++) {
        PA[i] = (int)i; const float *q = G + 3 * i; if (isnan(q[0])) continue; double y, x; A->axis(q[0], &y, &x); th[i] = (float)atan2(q[1] - y, q[2] - x);
        for (int s = 0; s < 2; s++) { if (s ? i % nw == 0 : i < nw) continue; const int64_t j = s ? i - 1 : i - nw; if (isnan(G[3 * j]) || dist(q, G + 3 * j) >= 16) continue; if (tie((int)j, (int)i, (int)lrintf((th[j] - th[i]) / (float)(2 * M_PI)))) rip[nrip++ % M] = (int)i; }
    }
    int *open_ = xm(4 * (size_t)M), *firsto = xm(4 * (size_t)M); for (int i = 0; i < nrip && i < M; i++) { const int t = top(rip[i]); if (!open_[t]++) firsto[t] = rip[i]; } free(rip);
    /* squares: how many a part has, and which way they face; the point the number belongs to is found before anything is cut off */
    int *sq = xm(4 * (size_t)M), *ou = xm(4 * (size_t)M), *id = xm(4 * (size_t)M), nroot = -1, nturn = 0; int64_t all = 0, faces = 0, left = 0, named = -1; float best = 1e30f, want[3] = {0}; if (r && r->has) onto(A->map, r->at, want);
    for (int pass = 0; pass < 1 + cut; pass++) {
        if (pass) { all = faces = 0, memset(sq, 0, 4 * (size_t)M), memset(ou, 0, 4 * (size_t)M); for (int64_t i = 0; i < M; i++) if (!isnan(G[3 * i]) && !(G[3 * i] >= A->zlo && G[3 * i] < A->zhi)) G[3 * i] = NAN; }
        for (int64_t i = 0; i < M - nw; i++) { if (i % nw + 1 == nw || isnan(G[3 * i]) || isnan(G[3 * i + 3]) || isnan(G[3 * (i + nw)]) || isnan(G[3 * (i + nw) + 3])) continue; const int t = top((int)i); if (t != top((int)i + 1) || t != top((int)(i + nw)) || t != top((int)(i + nw + 1))) continue; float u[3], x3[3]; for (int c = 0; c < 3; c++) u[c] = G[3 * i + 3 + c] + G[3 * (i + nw) + 3 + c] - G[3 * i + c] - G[3 * (i + nw) + c], x3[c] = G[3 * (i + nw) + c] + G[3 * (i + nw) + 3 + c] - G[3 * i + c] - G[3 * i + 3 + c]; double y, x; A->axis(G[3 * i], &y, &x); const float e1 = u[2] * x3[0] - u[0] * x3[2], e2 = u[0] * x3[1] - u[1] * x3[0]; const bool f = e1 * (G[3 * i + 1] - (float)y) + e2 * (G[3 * i + 2] - (float)x) > 0; sq[t]++, ou[t] += f, all++, faces += f; }
        if (!pass) { for (int64_t i = 0; i < M; i++) if (!isnan(G[3 * i]) && sq[top((int)i)]) { if (r && r->has) { const float e = dist(want, G + 3 * i); if (e < best) best = e, named = i; } else if (named < 0) named = i; } if (named >= 0) nroot = top((int)named), nturn = named == nroot ? 0 : MM[named]; }
    }
    const bool wide = r && r->has && best > 32; for (int64_t i = 0; i < M; i++) left += !isnan(G[3 * i]);
    if (wide) snprintf(o->why, sizeof o->why, "the point its number belongs to lies %.0f voxels off the patch", best); else if (!all && cut) o->empty = true; else if (!all) snprintf(o->why, sizeof o->why, "no whole square of 8 voxels in it");
    if (all && !wide) {
        const bool turn = (2 * faces >= all) != (A->hand > 0); const bool kept = nroot >= 0 && sq[nroot]; int64_t first = kept && !isnan(G[3 * named]) ? named : -1, m = 0; for (int64_t i = 0; i < M && first < 0; i++) if (!isnan(G[3 * i]) && (kept ? top((int)i) == nroot : sq[top((int)i)] > 0)) first = i;
        const int nt = top((int)first); id[nt] = (int)++m; for (int64_t i = 0; i < M; i++) if (PA[i] == i && sq[i] && !id[i]) id[i] = (int)++m;
        o->Q = xm(sizeof *o->Q * (size_t)m), o->m = (int)m, o->cols = (int)nw + 2, o->N = xm(sizeof *o->N * (size_t)(left + 1)); int64_t n = 0;
        for (int64_t j = 0; j < nw; j++) for (int64_t i = 0; i < nh; i++) { const int64_t g = i * nw + (turn ? nw - 1 - j : j); if (isnan(G[3 * g])) continue; const int t = top((int)g); if (!sq[t]) { o->lone++; continue; } o->N[n++] = (gnode){{G[3 * g], G[3 * g + 1], G[3 * g + 2]}, th[g], id[t] - 1, A->sense * (g == t ? 0 : MM[g]), (int)j, (int)i}; if (g == first) o->Q[0].at = n - 1; }
        o->n = n; if (!(o->N = realloc(o->N, sizeof *o->N * (size_t)(n + 1)))) die("no memory", "");
        for (int q = 0; q < m; q++) { gpart *g = o->Q + q; memcpy(g->name, I->name, sizeof g->name); g->part = q, g->parts = (int)m, g->dev = dev, g->a = 0, g->b = n; if (!q && r) { g->how = r->how, g->num = r->num; memcpy(g->group, r->group, sizeof g->group); if (kept) g->num += A->sense * ((first == nroot ? 0 : MM[first]) - nturn); else g->how = 0; } }   /* (the named point cut off: the number is carried on to the first that is left) */
        for (int64_t i = 0; i < M; i++) if (sq[i]) o->Q[id[i] - 1].out = (float)(turn ? sq[i] - ou[i] : ou[i]) / (float)sq[i];
        int *m0 = xm(4 * (size_t)m), got = 1; m0[0] = o->N[o->Q[0].at].m; bool *seen = xm((size_t)m); seen[0] = true; for (int64_t i = 0; i < n && got < m; i++) { const int q = o->N[i].part; if (!seen[q]) seen[q] = true, got++, o->Q[q].at = i, m0[q] = o->N[i].m; } for (int64_t i = 0; i < n; i++) o->N[i].m -= m0[o->N[i].part]; free(m0), free(seen);
        for (int64_t i = 0; i < M; i++) if (id[i] && open_[i]) { if (!(o->W = realloc(o->W, sizeof *o->W * (size_t)(o->nw + 1)))) die("no memory", ""); gaway *g = o->W + o->nw++; memset(g, 0, sizeof *g); memcpy(g->name, I->name, sizeof g->name); g->part = id[i] - 1, g->parts = (int)m, g->nodes = sq[i]; const int f = firsto[i]; double y, x; float c = G[3 * f]; if (isnan(c)) c = G[3 * i]; A->axis(isnan(c) ? 0 : c, &y, &x); for (int a = 0; a < 3; a++) g->at[a] = G[3 * f + a];
            snprintf(g->why, sizeof g->why, "does not close round the centre line: carried round one of its own loops the count of turns ends on another number (%d places). The centre line runs through the patch there, or the patch leads from one turn to another", open_[i]); }
    }
    free(th), free(sq), free(ou), free(id), free(open_), free(firsto);
out:
    for (int a = 0; a < 4; a++) free(T[a]); free(P), free(G), free(rl), free(cl), free(PA), free(MM), PA = MM = nullptr;
}
int64_t uw_patches(const gask *A, gnode **nodes, gpart **parts, int *np, int *bad, gaway **away, int *naway)
{
    char p[1400]; item *I = nullptr; int ni = 0, ci = 0, nz = 0, nr; DIR *d = opendir(A->dir); if (!d) die("no folder", A->dir);
    for (struct dirent *e; (e = readdir(d));) { if (*e->d_name == '.') continue; const size_t l = strlen(e->d_name); if (l > 4 && !strcmp(e->d_name + l - 4, ".zip")) { snprintf(p, sizeof p, "%s/%s", A->dir, e->d_name), unlist(p, &I, &ni, &ci), nz++; continue; } snprintf(p, sizeof p, "%s/%s/x.tif", A->dir, e->d_name); FILE *f = fopen(p, "rb"); if (!f) continue; fclose(f), add(&I, &ni, &ci, e->d_name, nullptr); } closedir(d);
    if (!ni) die("no folder with an x.tif in", A->dir); qsort(I, (size_t)ni, sizeof *I, byitem); for (int i = 1; i < ni; i++) if (!strcmp(I[i].name, I[i - 1].name)) die("twice there:", I[i].name);
    layjob J = {.A = A, .I = I, .L = xm(sizeof(laid) * (size_t)ni)}; J.R = rows_(A->table, &nr), J.nr = nr; uw_par_for(ni, lay, &J);
    int64_t n = 0, lone = 0, col = A->col0; int m = 0, without = 0, here = 0, na = 0, many = 0; *bad = 0; for (int k = 0; k < ni; k++) { const laid *L = J.L + k; n += L->n, m += L->m, na += L->nw + (*L->why != 0); if (*L->why && !A->aside) snprintf(p, sizeof p, "%s: %s", I[k].name, L->why), die(p, ""); } for (int q = 0; q < nr; q++) if (!J.R[q].used) die("in the table, but there is no such folder:", J.R[q].name);
    gnode *N = xm(sizeof *N * (size_t)(n + 1)); gpart *Q = xm(sizeof *Q * (size_t)(m + 1)); gaway *V = xm(sizeof *V * (size_t)(na + 1)); n = 0, m = 0, na = 0; int one = 0;
    for (int k = 0; k < ni; k++) {
        laid *L = J.L + k; if (*L->why) { gaway *g = V + na++; memcpy(g->name, I[k].name, sizeof g->name); memcpy(g->why, L->why, sizeof g->why); g->part = -1, g->parts = 1; g->at[0] = NAN; } if (!L->m) continue; here++, without += L->none, one += L->m;
        for (int i = 0; i < L->nw; i++) { V[na] = L->W[i]; if (!A->aside) { fprintf(stderr, "uw given: CONTRADICTION: %s %s, first seen at z y x %.1f %.1f %.1f.\n", V[na].name, V[na].why, V[na].at[0], V[na].at[1], V[na].at[2]); ++*bad; } na++; }
        for (int64_t i = 0; i < L->n; i++) { gnode g = L->N[i]; g.part += m, g.c += (int)col, N[n + i] = g; } for (int q = 0; q < L->m; q++) { gpart g = L->Q[q]; g.patch = k, g.a += n, g.b += n, g.at += n, Q[m + q] = g; }
        if (L->m > 1 && many++ < 20) printf("uw given: %s lies in %d parts that do not hang together: %s only for the part with the point z y x %.1f %.1f %.1f; the others count as patches without a number\n", I[k].name, L->m, Q[m].how ? "its number is" : "one unknown number each; the first is", N[Q[m].at].p[0], N[Q[m].at].p[1], N[Q[m].at].p[2]);
        n += L->n, m += L->m, col += L->cols, lone += L->lone; if (col > INT32_MAX / 2) die("too many columns", ""); free(L->N), free(L->Q), free(L->W);
    }
    if (many > 20) printf("uw given: and %d more in several parts\n", many - 20); if (nz) printf("uw given: %d zip files\n", nz); if (here < ni) printf("uw given: %d of %d patches are not looked at: %s\n", ni - here, ni, A->listed ? "not in the table, or not in these planes, or not to be used" : "not in these planes, or not to be used");
    printf("uw given: %d patches in %d parts, %lld nodes%s", here, m, (long long)n, without ? "" : "\n"); if (without) printf("; %d of them have no line in the table: taken without a number\n", without); if (lone) printf("uw given: %lld points left out: they make no square of some 8 voxels with their neighbours\n", (long long)lone);
    free(J.L), free(J.R), free(I); *nodes = N, *parts = Q, *np = m, *away = V, *naway = na; return n;
}
