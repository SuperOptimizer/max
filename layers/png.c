/* png.c: a picture as it is, unpacked, in a PNG */
#include "app.h"
static u32 crc(const u8 *p, size_t n, u32 c) { static u32 t[256]; if (!t[1]) for (u32 i = 0; i < 256; i++) { u32 v = i; for (int k = 0; k < 8; k++) v = v & 1 ? 0xedb88320u ^ v >> 1 : v >> 1; t[i] = v; } while (n--) c = t[(c ^ *p++) & 255] ^ c >> 8; return c; }
static void be(u8 *p, u32 v) { p[0] = (u8)(v >> 24), p[1] = (u8)(v >> 16), p[2] = (u8)(v >> 8), p[3] = (u8)v; }
static void part(FILE *f, const char *t, const u8 *d, size_t n) { u8 h[8]; be(h, (u32)n); memcpy(h + 4, t, 4); fwrite(h, 1, 8, f); fwrite(d, 1, n, f); const u32 c = ~crc(d, n, crc(h + 4, 4, ~0u)); be(h, c); fwrite(h, 1, 4, f); }
void png_write(const char *path, const u8 *px, int w, int h) {
  FILE *f = fopen(path, "wb"); if (!f) { fprintf(stderr, "%s cannot be written\n", path); return; } const size_t row = (size_t)w * 3 + 1, n = row * (size_t)h; u8 *r = malloc(n), *z = malloc(n + n / 65535 * 5 + 16), *o = z; for (int y = 0; y < h; y++) { r[(size_t)y * row] = 0; for (int x = 0; x < w; x++) memcpy(r + (size_t)y * row + 1 + 3 * x, px + ((size_t)y * (size_t)w + (size_t)x) * 4, 3); }
  *o++ = 0x78, *o++ = 1; u32 a = 1, b = 0; for (size_t i = 0; i < n; i++) { a = (a + r[i]) % 65521, b = (b + a) % 65521; } for (size_t i = 0; i < n;) { const size_t k = MIN(65535, n - i); *o++ = i + k == n, *o++ = (u8)k, *o++ = (u8)(k >> 8), *o++ = (u8)~k, *o++ = (u8)(~k >> 8); memcpy(o, r + i, k); o += k, i += k; } be(o, b << 16 | a); o += 4;
  u8 d[13] = {0, 0, 0, 0, 0, 0, 0, 0, 8, 2, 0, 0, 0}; be(d, (u32)w), be(d + 4, (u32)h); fwrite("\x89PNG\r\n\x1a\n", 1, 8, f); part(f, "IHDR", d, 13); part(f, "IDAT", z, (size_t)(o - z)); part(f, "IEND", d, 0); fclose(f); free(r), free(z);
}
