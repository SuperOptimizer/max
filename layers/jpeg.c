/* jpeg.c: the grey of a baseline JPEG at half its size: of each 8 x 8 block the lowest 4 x 4 frequencies, turned back into 4 x 4 pixels. An ink picture is 27,000 x 12,000 pixels; an ink net's answer is far smoother than that */
#include "app.h"
typedef struct { const u8 *p, *e; u64 acc; int n; } Bits;
typedef struct { u16 fast[512]; int lo[18], hi[18], at[18]; u8 val[256]; } Huff;   /* fast: length << 8 | value for codes of up to 9 bits */
static void fill(Bits *b) { while (b->n <= 56) { int v = 0; if (b->p < b->e) { if (*b->p != 0xff) v = *b->p++; else if (b->p + 1 < b->e && !b->p[1]) v = 0xff, b->p += 2; } b->acc |= (u64)v << (56 - b->n), b->n += 8; } }
static int sym(Bits *b, const Huff *h) { if (b->n < 32) fill(b); const unsigned f = h->fast[b->acc >> 55]; if (f) { b->acc <<= f >> 8, b->n -= (int)(f >> 8); return (int)(f & 255); } for (int l = 10; l <= 16; l++) { const int c = (int)(b->acc >> (64 - l)); if (h->hi[l] >= 0 && c <= h->hi[l] && c >= h->lo[l]) { b->acc <<= l, b->n -= l; return h->val[h->at[l] + c - h->lo[l]]; } } b->acc <<= 16, b->n -= 16; return 0; }
static int bits(Bits *b, int s) { if (!s) return 0; if (b->n < 32) fill(b); const int v = (int)(b->acc >> (64 - s)); b->acc <<= s, b->n -= s; return v < 1 << (s - 1) ? v - (1 << s) + 1 : v; }
static const u8 zig[64] = {0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63};
u8 *jpeg_half(const u8 *b, size_t n, int *w, int *h, int *fw, int *fh) {
  static _Thread_local Huff H[2][4]; u16 Q[4][64] = {0}; int W = 0, Ht = 0, nc = 0, ri = 0, cid[4] = {0}, hs[4] = {0}, vs[4] = {0}, tq[4] = {0}, td[4] = {0}, ta[4] = {0}; const u8 *p = b + 2, *e = b + n; if (n < 4 || b[0] != 0xff || b[1] != 0xd8) return 0;
  for (;;) {
    if (p + 4 > e || p[0] != 0xff) return 0;
    const int m = p[1]; if (m == 0xff) { p++; continue; } const int len = p[2] << 8 | p[3]; const u8 *q = p + 4, *z = p + 2 + len; if (z > e) return 0;
    if (m == 0xdb) while (q < z) { const int k = *q++; for (int i = 0; i < 64; i++) { Q[k & 3][zig[i]] = (u16)(k >> 4 ? q[0] << 8 | q[1] : q[0]); q += k >> 4 ? 2 : 1; } }
    else if (m == 0xc4) while (q < z) { const int k = *q++; Huff *t = &H[k >> 4 & 1][k & 3]; memset(t, 0, sizeof *t); const u8 *c = q; q += 16; int code = 0, at = 0; for (int l = 1; l <= 16; l++) { t->lo[l] = code, t->at[l] = at; for (int i = 0; i < c[l - 1]; i++, code++, at++) { t->val[at & 255] = q[at]; if (l <= 9) for (int j = 0; j < 1 << (9 - l); j++) t->fast[(code << (9 - l) | j) & 511] = (u16)(l << 8 | q[at]); } t->hi[l] = c[l - 1] ? code - 1 : -1; code <<= 1; } q += at; }
    else if (m == 0xc0 || m == 0xc1) { Ht = q[1] << 8 | q[2], W = q[3] << 8 | q[4], nc = q[5]; if (nc < 1 || nc > 4 || q[0] != 8) return 0; for (int i = 0; i < nc; i++) cid[i] = q[6 + 3 * i], hs[i] = q[7 + 3 * i] >> 4, vs[i] = q[7 + 3 * i] & 15, tq[i] = q[8 + 3 * i] & 3; }
    else if (m == 0xc2 || (m > 0xc4 && m < 0xd0 && m != 0xc8 && m != 0xcc)) return 0;   /* (not baseline) */
    else if (m == 0xdd) ri = q[0] << 8 | q[1];
    else if (m == 0xda) { for (int i = 0; i < q[0]; i++) for (int j = 0; j < nc; j++) if (cid[j] == q[1 + 2 * i]) td[j] = q[2 + 2 * i] >> 4 & 3, ta[j] = q[2 + 2 * i] & 3; p = z; break; }
    p = z;
  }
  if (!W || !Ht) return 0;
  if (nc == 1) hs[0] = vs[0] = 1;
  int hm = 1, vm = 1; for (int i = 0; i < nc; i++) hm = MAX(hm, hs[i]), vm = MAX(vm, vs[i]);
  const int mx = (W + 8 * hm - 1) / (8 * hm), my = (Ht + 8 * vm - 1) / (8 * vm), bw = mx * hs[0] * 4, bh = my * vs[0] * 4, ow = MIN((W + 1) / 2, bw), oh = MIN((Ht + 1) / 2, bh); if (hs[0] != hm || vs[0] != vm) return 0;
  u8 *o = malloc((size_t)bw * (size_t)bh + 1); Bits r = {p, e, 0, 0}; int dc[4] = {0}, left = ri; static const float C[4][4] = {{.5f, .6532815f, .5f, .2705981f}, {.5f, .2705981f, -.5f, -.6532815f}, {.5f, -.2705981f, -.5f, .6532815f}, {.5f, -.6532815f, .5f, -.2705981f}};   /* (4 points back from 4 frequencies) */
  for (int y = 0; y < my; y++) for (int x = 0; x < mx; x++) {
    if (ri && !left) { const u8 *s = r.p; while (s > p && s + 1 < e && !(s[0] == 0xff && s[1] >= 0xd0 && s[1] <= 0xd7)) s++; r = (Bits){s + 2, e, 0, 0}; memset(dc, 0, sizeof dc); left = ri; } left--;
    for (int c = 0; c < nc; c++) for (int v = 0; v < vs[c]; v++) for (int u = 0; u < hs[c]; u++) {
      float k[16] = {0}; bool any = false; const Huff *D = &H[0][td[c]], *A = &H[1][ta[c]]; dc[c] += bits(&r, sym(&r, D)); k[0] = (float)dc[c] * Q[tq[c]][0];
      for (int i = 1; i < 64;) { const int s = sym(&r, A), z = s >> 4; if (!(s & 15)) { if (z < 15) break; i += 16; continue; } i += z; const int t = bits(&r, s & 15); if (i < 64) { const int g = zig[i]; if ((g & 7) < 4 && g < 32) k[(g >> 3) * 4 + (g & 7)] = (float)t * Q[tq[c]][g], any = true; } i++; }
      if (c) continue;
      u8 *d = o + (size_t)((y * vs[0] + v) * 4) * (size_t)bw + (x * hs[0] + u) * 4;
      if (!any) { const int g = (int)clampf(k[0] * .125f + 128.5f, 0, 255); for (int j = 0; j < 4; j++) memset(d + j * bw, g, 4); continue; }
      float t[16]; for (int j = 0; j < 4; j++) for (int i = 0; i < 4; i++) t[j * 4 + i] = k[j * 4] * C[i][0] + k[j * 4 + 1] * C[i][1] + k[j * 4 + 2] * C[i][2] + k[j * 4 + 3] * C[i][3];
      for (int j = 0; j < 4; j++) for (int i = 0; i < 4; i++) d[j * bw + i] = (u8)clampf((t[i] * C[j][0] + t[4 + i] * C[j][1] + t[8 + i] * C[j][2] + t[12 + i] * C[j][3]) * .5f + 128.5f, 0, 255);
    }
  }
  if (ow < bw) for (int y = 1; y < oh; y++) memmove(o + (size_t)y * (size_t)ow, o + (size_t)y * (size_t)bw, (size_t)ow);
  *w = ow, *h = oh, *fw = W, *fh = Ht; return o;
}
