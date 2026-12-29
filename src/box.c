/* box: a box of a zarr as raw u8:  box ZARR z y x d h w OUT.raw   (nt_arr's codecs, volcomp and vc-delta3d included; for the python tools)
   BOX_HOLES=1: chunks that do not decode are 0 (volget.py's files hold only the chunks that were asked for), their number goes to stderr; without it such a box fails.
   A first read takes 32 voxels more, for the deblocking at q 8 and up: NT_VC_DEBLOCK=0 where only the box itself was fetched */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "nt_data.h"
int main(int c, char **v)
{
    if (c != 9) return fprintf(stderr, "usage: box ZARR z y x d h w OUT.raw\n"), 2;
    nt_arr *a = nt_arr_open(v[1]);
    int64_t b[6], k[3], q[3], no = 0;
    for (int i = 0; i < 6; i++) b[i] = atoll(v[2 + i]);
    const size_t n = (size_t)(b[3] * b[4] * b[5]);
    uint8_t *u = malloc(n), *t;
    FILE *f = nullptr;
    if (!a) return fprintf(stderr, "box: %s\n", nt_data_error()), 1;
    if (nt_arr_read(a, b, NT_D_U8, u)) {
        if (!getenv("BOX_HOLES")) return fprintf(stderr, "box: %s\n", nt_data_error()), 1;
        nt_arr_chunks(a, k), memset(u, 0, n);
        for (int i = 0; i < 3; i++) if (k[i] > 128) k[i] = 128;   /* (a shard's own chunks) */
        t = malloc((size_t)(k[0] * k[1] * k[2]));
        for (q[0] = b[0] / k[0]; q[0] * k[0] < b[0] + b[3]; q[0]++)
            for (q[1] = b[1] / k[1]; q[1] * k[1] < b[1] + b[4]; q[1]++)
                for (q[2] = b[2] / k[2]; q[2] * k[2] < b[2] + b[5]; q[2]++) {
                    int64_t r[6];
                    for (int i = 0; i < 3; i++) {
                        const int64_t lo = q[i] * k[i] > b[i] ? q[i] * k[i] : b[i], hi = (q[i] + 1) * k[i] < b[i] + b[3 + i] ? (q[i] + 1) * k[i] : b[i] + b[3 + i];
                        r[i] = lo, r[3 + i] = hi - lo;
                    }
                    if (nt_arr_read(a, r, NT_D_U8, t)) { no++; continue; }
                    for (int64_t z = 0; z < r[3]; z++)
                        for (int64_t y = 0; y < r[4]; y++) memcpy(u + (((r[0] - b[0] + z) * b[4] + r[1] - b[1] + y) * b[5] + r[2] - b[2]), t + (z * r[4] + y) * r[5], (size_t)r[5]);
                }
        fprintf(stderr, "box: %lld chunks do not decode: 0\n", (long long)no);
    }
    if (!(f = fopen(v[8], "wb")) || fwrite(u, 1, n, f) != n || fclose(f)) return fprintf(stderr, "box: cannot write %s\n", v[8]), 1;
}
