/* stk ct CROSS.crs CT/0: the CT at every crossing, a byte each, to CROSS.crs.ct: what tells the packing's film from papyrus (even along its surface; stk sheets --film). */
#include "stk.h"
#include "nt_data.h"
typedef struct { nt_arr *a; int64_t z0, nz, nx, bx, *off; float *Y; uint8_t *o; int bad; } fjob;
enum { BL = 32 };   /* lines a block: 128 voxels */
static void fblock(int64_t q, void *v)
{
    fjob *J = v;
    const int64_t i0 = q / J->bx * BL, j0 = q % J->bx * BL, i1 = i0 + BL < J->nz ? i0 + BL : J->nz, j1 = j0 + BL < J->nx ? j0 + BL : J->nx;
    float lo = 1e9f, hi = -1;
    for (int64_t i = i0; i < i1; i++) { const int64_t *o = J->off + i * J->nx; for (int64_t a = o[j0]; a < o[j1]; a++) { if (J->Y[a] < lo) lo = J->Y[a]; if (J->Y[a] > hi) hi = J->Y[a]; } }
    if (hi < 0) return;
    const int64_t y0 = (int64_t)lo, W = 4 * BL;
    for (int64_t yb = y0; yb <= (int64_t)hi + 1; yb += 128) {
        uint8_t *u = xa((size_t)(W * 128 * W));
        if (nt_arr_read(J->a, (int64_t[]){J->z0 + 4 * i0, yb, 4 * j0, W, 128, W}, NT_D_U8, u)) { J->bad = 1; free(u); return; }
        for (int64_t i = i0; i < i1; i++) for (int64_t j = j0; j < j1; j++) for (int64_t a = J->off[i * J->nx + j]; a < J->off[i * J->nx + j + 1]; a++) {
            const int64_t y = (int64_t)J->Y[a] - yb;
            if (y >= 0 && y < 128) J->o[a] = u[(4 * (i - i0) * 128 + y) * W + 4 * (j - j0)];
        }
        free(u);
    }
}
int cmd_ct(int argc, char **argv);
int cmd_ct(int argc, char **argv)
{
    if (argc != 4) return fprintf(stderr, "usage: stk ct CROSS.crs CT/0\n"), 2;
    const double t0 = now();
    long long h[3];
    FILE *f = fopen(argv[2], "rb");
    if (!f || fscanf(f, "crs1 %lld %lld %lld 4", h, h + 1, h + 2) != 3 || fgetc(f) != '\n') die("no crossings in", argv[2]);
    fjob J = {.z0 = h[0], .nz = h[1], .nx = h[2], .bx = (h[2] + BL - 1) / BL, .off = xa(8 * (size_t)(h[1] * h[2] + 1)), .a = nt_arr_open(argv[3])};
    if (!J.a) die("cannot open", argv[3]);
    if (fread(J.off, 8, (size_t)(J.nz * J.nx + 1), f) != (size_t)(J.nz * J.nx + 1)) die("short:", argv[2]);
    nt_arr_cache(J.a, 6ll << 30);
    const size_t n = (size_t)J.off[J.nz * J.nx];
    J.Y = xa(4 * n), J.o = xa(n);
    if (fread(J.Y, 4, n, f) != n) die("short:", argv[2]);
    fclose(f);
    uw_par_for((J.nz + BL - 1) / BL * J.bx, fblock, &J);
    if (J.bad) die("cannot read", nt_data_error());
    char p[1300];
    snprintf(p, sizeof p, "%s.ct", argv[2]);
    if (!(f = fopen(p, "wb")) || fwrite(J.o, 1, n, f) != n || fclose(f)) die("cannot write", p);
    printf("stk ct: %.1f M crossings, %.0f s\n", (double)n / 1e6, now() - t0);
    return 0;
}
