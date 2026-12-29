/* dump17 BANK > planes: the 17 layers the readers read, papyrus first, a plane after another, of a bank of 256 x 256 pieces (what max's `flat2d dump` writes; no nwc needed) */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "volcomp.h"
int main(int c, char **a)
{
    char p[1200]; long long h[6]; if (c != 2) return 2;
    snprintf(p, sizeof p, "%s.idx", a[1]); FILE *x = fopen(p, "rb"); snprintf(p, sizeof p, "%s.vc", a[1]); FILE *f = fopen(p, "rb");
    if (!x || !f || fread(h, 8, 6, x) != 6 || h[0] != 0x3230443254414c46LL || h[1] != 256 || h[2] != 256 || h[4] != h[3]) return fprintf(stderr, "not such a bank\n"), 1;
    long long *av = malloc(8 * (size_t)(h[4] + 1)); if (fread(av, 8, (size_t)h[4] + 1, x) != (size_t)h[4] + 1) return 1;
    unsigned char *v = malloc(128 * 128 * 128), *o = malloc(17 * 65536), *e = malloc(1 << 23);
    for (long long i = 0; i < h[3]; i++) {
        size_t n = (size_t)(av[i + 1] - av[i]); if (n > 1 << 23 || fread(e, 1, n, f) != n || volcomp_decode(e, n, v, 128 * 128 * 128)) return fprintf(stderr, "broken chunk\n"), 1;
        for (int s = 0; s < 4; s++) for (int y = 0; y < 128; y++) for (int r = 0; r < 128; r++) for (int l = 0; l < 17; l++) o[l * 65536 + (s / 2 * 128 + y) * 256 + s % 2 * 128 + r] = v[(y * 128 + r) * 128 + s * 32 + l + 8];
        if (fwrite(o, 1, 17 * 65536, stdout) != 17 * 65536) return 1;
    }
    return fflush(stdout) != 0;
}
