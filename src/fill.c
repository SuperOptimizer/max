/* fill.c: the inner loop of tools/ens/better/fill.py, a worker on pipes. In: S (i32, 0 ends), n (i32), S^3 label bytes, n quads of 15 floats (four corners z y x in the block's voxels: (r,c) (r,c+1) (r+1,c) (r+1,c+1); the unit normal into the sheet).
   From a grid of 9 x 9 points on every quad a ray along the normal; where the point's own face is labelled (1 or 3.. at -3..+1 voxels), voxels without a label at 2..7 in and 5..8 out become 2, up to 3 voxels before the next labelled face on the ray.
   Out: S^3 bytes, then i64: rays with a face, voxels asked behind them without a word, of these filled. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif
enum { IN0 = 2, IN1 = 7, AIR0 = 5, AIR1 = 8, NEXT = 4, LO = -(AIR1 + NEXT), HI = IN1 + NEXT, ND = HI - LO + 1, G = 9 };
static int get(void *p, size_t n) { return fread(p, 1, n, stdin) == n; }
int main(void)
{
#ifdef _WIN32
    _setmode(0, _O_BINARY); _setmode(1, _O_BINARY);
#endif
    int32_t h[2]; uint8_t *V = 0, *F = 0; float *q = 0; size_t cv = 0, cq = 0;
    while (get(h, 8) && h[0] > 0) {
        long S = h[0], n = h[1]; size_t N = (size_t)S * S * S; int64_t st[3] = {0};
        if (N > cv) { V = realloc(V, N); F = realloc(F, N); cv = N; }
        if ((size_t)n > cq) { q = realloc(q, (size_t)n * 60); cq = n; }
        if (!V || !F || !q || !get(V, N) || !get(q, (size_t)n * 60)) return 1;
        memcpy(F, V, N);
        for (long k = 0; k < n; k++) {
            const float *x = q + 15 * k, *m = x + 12;
            for (int i = 0; i < G; i++) for (int j = 0; j < G; j++) {
                float a = (i + .5f) / G, b = (j + .5f) / G, p[3]; long at[ND]; uint8_t face[ND]; int own = 0;
                for (int d = 0; d < 3; d++) p[d] = (x[d] * (1 - b) + x[3 + d] * b) * (1 - a) + (x[6 + d] * (1 - b) + x[9 + d] * b) * a;
                for (int o = 0; o < ND; o++) {
                    long z = lrintf(p[0] + (o + LO) * m[0]), y = lrintf(p[1] + (o + LO) * m[1]), w = lrintf(p[2] + (o + LO) * m[2]);
                    if (z < 0 || y < 0 || w < 0 || z >= S || y >= S || w >= S) { at[o] = -1; face[o] = 0; continue; }
                    at[o] = (z * S + y) * S + w; face[o] = V[at[o]] == 1 || V[at[o]] > 2;
                }
                for (int o = -3; o <= 1; o++) own |= face[o - LO];
                if (!own) continue;
                st[0]++; int nb = 99, nf = 99;
                for (int o = NEXT; o <= HI; o++) if (face[o - LO]) { nb = o; break; }
                for (int o = NEXT + 2; o <= -LO; o++) if (face[-o - LO]) { nf = o; break; }
                for (int o = IN0; o <= IN1; o++) if (at[o - LO] >= 0 && !V[at[o - LO]]) { st[1]++; if (o <= nb - NEXT) { F[at[o - LO]] = 2; st[2]++; } }
                for (int o = AIR0; o <= AIR1; o++) if (o <= nf - NEXT && at[-o - LO] >= 0 && !V[at[-o - LO]]) F[at[-o - LO]] = 2;
            }
        }
        if (fwrite(F, 1, N, stdout) != N || fwrite(st, 8, 3, stdout) != 3 || fflush(stdout)) return 1;
    }
    return 0;
}
