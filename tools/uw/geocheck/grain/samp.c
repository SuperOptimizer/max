#include <stdint.h>
// the scan at p0 + n (h + x g) for every pixel and every x, between voxels; mask 0: left 0
void samp(const uint8_t *B, const int64_t *sh, const double *lo, const double *p0, const double *n, const double *h, const double *g, const uint8_t *m, int64_t np, const double *xs, int64_t ns, float *out) {
  int64_t sy = sh[2], sz = sh[1] * sh[2];
  for (int64_t s = 0; s < ns; s++) for (int64_t i = 0; i < np; i++) {
    if (!m[i]) { out[s * np + i] = 0; continue; }
    double t = h[i] + xs[s] * g[i], z = p0[3 * i] + n[0] * t - lo[0], y = p0[3 * i + 1] + n[1] * t - lo[1], x = p0[3 * i + 2] + n[2] * t - lo[2];
    int64_t a = (int64_t)z, b = (int64_t)y, c = (int64_t)x;
    if (z < 0 || y < 0 || x < 0 || a + 1 >= sh[0] || b + 1 >= sh[1] || c + 1 >= sh[2]) { out[s * np + i] = 0; continue; }
    float fz = z - a, fy = y - b, fx = x - c; const uint8_t *q = B + a * sz + b * sy + c;
#define L(p) ((p)[0] + fx * ((p)[1] - (p)[0]))
    float u = L(q), v = L(q + sy), w = L(q + sz), k = L(q + sz + sy); u += fy * (v - u); w += fy * (k - w); out[s * np + i] = u + fz * (w - u);
  }
}
