/* max's 3D ink net, first sketch: a convolutional U-Net at 9.6 um whose full-resolution level does most of the work.
   Input [1][1][P^3]: the raw CT crop, straight from the volume (never flattened sheets).
   Full resolution: a stem of MAX_STEM residual blocks before the first fold and MAX_TAIL after the last unfold, all at MAX_W0
   channels. Down: space-to-depth, then a conv (nothing averaged away: ink is 1-2 voxels thick). Up: conv, depth-to-space.
   Block: x + conv3(SiLU(GN(conv3(SiLU(GN(x)))))). Heads (1^3): ink logit, sheet. */
#define NET_NAME "max_ink"
#include "net.h"
static int ev(const char *n, int d) { return getenv(n) ? atoi(getenv(n)) : d; }
static net_cfg net_main(void)
{
    const int64_t P = patch(256);
    return (net_cfg){5, {1, 1, P, P, P}, 0, "256^3 B1 (2.458 mm at 9.6 um)", 1e-3};
}
static nt rb(nt x)
{
    const int64_t c = nt_dim(x, 1);
    nt h = conv(nt_silu(gn8(x)), c, 3, 1, 1);
    return nt_add(x, conv(nt_silu(gn8(h)), c, 3, 1, 1));
}
static nt net_forward(nt x, int train)
{
    (void)train;
    static const int r2[3] = {2, 2, 2};
    const int w[5] = {ev("MAX_W0", 32), 64, 128, 192, 256}, nb[5] = {ev("MAX_STEM", 3), 2, 2, 2, 4};
    nt e[5], h = conv(x, w[0], 3, 1, 1);
    for (int l = 0; l < 5; l++) {
        if (l) h = conv(nt_pixel_unshuffle(h, r2), w[l], 1, 1, 1);
        for (int k = 0; k < nb[l]; k++) h = rb(h);
        e[l] = h;
    }
    for (int l = 3; l >= 0; l--) {
        h = nt_pixel_shuffle(conv(h, 8 * w[l], 1, 1, 1), r2);
        h = conv(nt_concat(2, (nt[]){h, e[l]}, 1), w[l], 1, 1, 1);
        for (int k = 0, n = l ? 1 : ev("MAX_TAIL", 4); k < n; k++) h = rb(h);
    }
    return conv(nt_silu(gn8(h)), 2, 1, 1, 1);
}
