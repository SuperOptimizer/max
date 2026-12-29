/* up24.h: a smooth field sampled at 9.362 um comes back at 2.4 um where it should, on the graph as by hand, for each kernel; a line an axis's own direction, so that a swapped or shifted axis shows */
#include <stdio.h>
#include <stdlib.h>
#include "../src/up24.h"
static double fd(double z, double y, double x) { return 120 + 30 * sin(.21 * z + 1) + 25 * sin(.33 * y) + 20 * cos(.27 * x + .1 * z); }   /* scan voxels: waves of 19 to 60 */
int main(void)
{
    enum { N = 40, P = 96 };
    const double s = 2.4 / 9.362, at[3] = {6.3, 7.9, 5.1};
    static float x[N * N * N], W[3][P * N], o[P * P * P];
    for (int z = 0; z < N; z++) for (int y = 0; y < N; y++) for (int i = 0; i < N; i++) x[(z * N + y) * N + i] = (float)fd(z, y, i);
    const int taps[4] = {1, 2, 4, 6};
    const double lim[4] = {12, 1, .05, .6};
    int bad = 0;
    for (int t = 0; t < 4; t++) {
        for (int a = 0; a < 3; a++) up24_axis(W[a], P, N, at[a], s, taps[t]);
        nt_step_begin();
        nt w[3];
        for (int a = 0; a < 3; a++) w[a] = nt_input(NT_F32, 2, (int64_t[]){P, N}, W[a]);
        nt_out(up24_apply(nt_input(NT_F32, 3, (int64_t[]){N, N, N}, x), w), o);
        nt_step_end();
        double e = 0, h = 0;
        for (int z = 0; z < P; z++) for (int y = 0; y < P; y++) for (int i = 0; i < P; i++) {
            const double v = o[(z * P + y) * P + i];
            e = fmax(e, fabs(v - fd(at[0] + s * z, at[1] + s * y, at[2] + s * i)));
            if (z % 19 || y % 17 || i % 13) continue;
            double q = 0;
            for (int a = 0; a < N; a++) for (int b = 0; b < N; b++) { const double k = (double)W[0][z * N + a] * W[1][y * N + b]; if (k != 0) for (int c = 0; c < N; c++) q += k * W[2][i * N + c] * x[(a * N + b) * N + c]; }
            h = fmax(h, fabs(q - v));
        }
        printf("%d taps: off the field by %.3f at most (limit %.2f), off the sum by hand %.5f\n", taps[t], e, lim[t], h);
        bad |= !(e < lim[t]) || !(h < 2e-3);
    }
    /* past the ends the last voxel stands, and every row sums to 1 */
    up24_axis(W[0], P, N, -3, s, 4), up24_axis(W[1], P, N, N - 8, s, 4);
    for (int k = 0; k < 2; k++) for (int i = 0; i < P; i++) { double q = 0; for (int j = 0; j < N; j++) q += W[k][i * N + j]; bad |= fabs(q - 1) > 1e-5; }
    printf("%s\n", bad ? "FAILED" : "ok");
    return bad;
}
