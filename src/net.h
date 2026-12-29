/* max's 3D ink net (docs/design.md): a conv U-Net on the raw CT crop at 9.6 um. Full resolution holds most of the convolutions: ink is
   1 to 2 voxels thick. Down is space-to-depth, up is depth-to-space: nothing is pooled. x [1][1][D][H][W], sides multiples of 16 ->
   ink logits of the same shape. Parameters are made in build order on the first call and found again in that order. */
#ifndef MAX_NET_H
#define MAX_NET_H
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "nt.h"

enum { MAX_STRIDE = 16 };
static struct { nt *p; int *id, n, k, cap, add, nadd, na[5]; uint64_t seed; const char *name; } PR = {.name = "ink"};   /* name: "ema" to run the averaged weights */
enum { PAR_ADD = 10000 };   /* add = 1 to 4: blocks that may be given to a trained net or left out number their parameters from add times this, each kind for itself, so that all others keep the names they have in its file */
static nt par(int rank, const int64_t *sh, double he)   /* he > 0: He normal of that fan-in; 0: zeros; -1: ones */
{
    if (PR.k < PR.n) return PR.p[PR.k++];
    char name[32];
    const int id = PR.add ? PR.add * PAR_ADD + PR.na[PR.add]++ : PR.n - PR.nadd;
    PR.nadd += PR.add != 0;
    snprintf(name, sizeof name, "%s.%d", PR.name, id);
    nt p = nt_param(name, rank, sh);
    if (he > 0) nt_init_he(p, (int64_t)he, ++PR.seed);
    else if (he < 0) nt_init_uniform(p, 1, 1, 0);
    if (PR.n == PR.cap) PR.p = realloc(PR.p, (size_t)(PR.cap = PR.cap ? 2 * PR.cap : 256) * sizeof *PR.p), PR.id = realloc(PR.id, (size_t)PR.cap * sizeof *PR.id);
    PR.id[PR.n] = id, PR.p[PR.n++] = p, PR.k++;
    return p;
}
/* the number formats this run computes and stores in, a line on stderr at its start: they are nwc's environment, and p4-1 and the four arms
   were trained in fp8 with nobody having noticed. from: a checkpoint was loaded, whose own training format nwc keeps in the file */
extern char **environ;
const char *nwc_ckpt_trained(void);   /* (nwc's ckpt.c: the loaded file's own; nt_prec_trained gives this process's setting first) */
static void formats(const char *who, int from)
{
    const char *a = getenv("NWC_ACT"), *sr = getenv("NWC_ACT_SR"), *st = getenv("NWC_STORE_BF16"), *p = getenv("NWC_PREC"), *g = getenv("NWC_GEMM");
    const int low = a && (!strcmp(a, "fp8") || !strcmp(a, "mx4"));
    fprintf(stderr, "%s: formats: convolutions %s, their gradients rounded %s, f32 tensors %s%s", who, a && *a ? a : p && *p ? p : g && *g ? g : "nwc's default (NWC_ACT unset)",
            !low ? "to nearest" : sr && *sr && strcmp(sr, "0") ? "stochastically" : "TO NEAREST (NWC_ACT_SR unset)",
            st && *st && strcmp(st, "0") ? "stored as bf16 from MB " : "stored as f32", st && *st && strcmp(st, "0") ? st : "");
    if (from) fprintf(stderr, "; the weights loaded were trained in %s", nwc_ckpt_trained());
    fprintf(stderr, "; set:");
    for (char **e = environ; *e; e++)
        if (!strncmp(*e, "NWC_", 4) && strncmp(*e, "NWC_CACHE=", 10) && strncmp(*e, "NWC_MCC=", 8)) fprintf(stderr, " %s", *e);
    fprintf(stderr, "\n");
}
static nt conv(nt x, int64_t co, int k)
{
    const int64_t ci = nt_dim(x, 1);
    const int q = k / 2;
    nt w = par(5, (int64_t[]){co, ci, k, k, k}, (double)(ci * k * k * k));
    return nt_add(nt_conv(x, w, nullptr, (int[]){q, q, q}, nullptr, 1), nt_reshape(par(1, &co, 0), 5, (int64_t[]){1, co, 1, 1, 1}));
}
static int NGROUP = 8;   /* 0: a group a channel (instance norm) */
static nt act(nt x)   /* GN(8), SiLU */
{
    const int64_t c = nt_dim(x, 1);
    nt g = par(1, &c, -1), b = par(1, &c, 0);
    return nt_silu(nt_group_norm(x, NGROUP ? NGROUP : (int)c, g, b, 1e-5));
}
/* trials (train --fnoise, --cdrop): while on, each channel's mean and spread over the crop times 1 + s N(0, 1) of their own ("normalization perturbation"), or a channel dropped with chance p */
static struct { int on; double s, p, g; uint64_t r; } FN;
static double fn_u(void) { FN.r ^= FN.r << 13, FN.r ^= FN.r >> 7, FN.r ^= FN.r << 17; return (double)(FN.r >> 11) * 0x1p-53; }
static nt fnoise(nt x)
{
    if (!FN.on) return x;
    const int64_t c = nt_dim(x, 1), sh[5] = {1, c, 1, 1, 1};
    float a[1024], b[1024];
    if (FN.s > 0) {
        for (int i = 0; i < c; i++) { const double g = sqrt(-2 * log(1 - fn_u())), h = 2 * M_PI * fn_u(); a[i] = (float)fmax(1 + FN.s * g * cos(h), .1), b[i] = (float)(FN.s * g * sin(h)); }
        nt k = nt_input(NT_F32, 5, sh, a);
        for (int i = 0; i < c; i++) b[i] += 1 - a[i];
        x = nt_add(nt_mul(x, k), nt_mul(nt_mean(x, 28u, 1), nt_input(NT_F32, 5, sh, b)));
    }
    if (FN.p > 0) {
        for (int i = 0; i < c; i++) a[i] = fn_u() < FN.p ? 0 : (float)(1 / (1 - FN.p));
        x = nt_mul(x, nt_input(NT_F32, 5, sh, a));
    }
    return x;
}
static nt res(nt x)
{
    const int64_t c = nt_dim(x, 1);
    nt h = conv(act(x), c, 3);
    return nt_add(x, conv(act(h), c, 3));
}
/* --gin P: in that share of the crops the scan goes through a small net of random weights first (four convolutions, 1^3 or 3^3 by chance through the weights' own middle, 2 channels, leaky; "global intensity non-linear", Ouyang et al. 2111.12525), mixed with the scan by a random share, its mean and spread kept */
static nt fn_gin(nt x)
{
    if (!FN.on || FN.g <= 0) return x;
    const int go = fn_u() < FN.g;
    const float al = go ? (float)fn_u() : 0;
    nt h = x;
    for (int l = 0; l < 4; l++) {
        const int ci = l ? 2 : 1, co = l < 3 ? 2 : 1, one = fn_u() < .5;
        float w[2 * 2 * 27], b[2];
        for (int i = 0; i < co * ci * 27; i++) { const double g = sqrt(-2 * log(1 - fn_u())) * cos(2 * M_PI * fn_u()); w[i] = one && i % 27 != 13 ? 0 : (float)(one ? g : g / sqrt(27)); }
        for (int i = 0; i < 2; i++) b[i] = (float)(.5 * (2 * fn_u() - 1));
        h = nt_add(nt_conv(h, nt_input(NT_F32, 5, (int64_t[]){co, ci, 3, 3, 3}, w), nullptr, (int[]){1, 1, 1}, nullptr, 1), nt_input(NT_F32, 5, (int64_t[]){1, co, 1, 1, 1}, b));
        if (l < 3) h = nt_max(h, nt_muls(h, .01));
    }
    h = nt_cast(h, NT_F32);
    nt a = nt_input(NT_F32, 0, nullptr, &al), m = nt_add(nt_mul(h, a), nt_mul(x, nt_sub(nt_const(1), a)));
    nt c = nt_sub(m, nt_mean_all(m)), y = nt_sub(x, nt_mean_all(x)), s = nt_sqrt(nt_div(nt_mean_all(nt_square(y)), nt_adds(nt_mean_all(nt_square(c)), 1e-6)));
    return nt_detach(nt_add(nt_mul(c, s), nt_mean_all(x)));
}
static struct { int w[5], down[5], up[4]; } N96 = {{32, 64, 128, 192, 256}, {3, 2, 2, 2, 4}, {4, 1, 1, 1}};   /* widths, blocks down, blocks up (the design's; train --net: another size, for the bench) */
static nt ink_net(nt x)
{
    static const int r2[3] = {2, 2, 2};
    const int *w = N96.w, *down = N96.down, *up = N96.up;
    PR.k = 0;
    nt e[5], h = conv(fn_gin(x), w[0], 3);
    for (int l = 0; l < 5; l++) {
        if (l) h = conv(nt_pixel_unshuffle(h, r2), w[l], 1);
        if (l < 2) h = fnoise(h);
        for (int k = 0; k < down[l]; k++) h = res(h);
        if (l < 3) h = fnoise(h);
        e[l] = h;
    }
    for (int l = 3; l >= 0; l--) {
        h = nt_pixel_shuffle(conv(h, 8 * w[l], 1), r2);
        h = conv(nt_concat(2, (nt[]){h, e[l]}, 1), w[l], 1);
        for (int k = 0; k < up[l]; k++) h = res(h);
    }
    return conv(act(h), 1, 1);
}
#endif
