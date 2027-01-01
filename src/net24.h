/* max's ink net on the 2.4 um grid (docs/design.md, decided 2026-12-25): a standard U-Net. x [1][1][P^3] at 2.4 um -> ink logits
   [1][1][(P / 4)^3] at 9.6 um. The first layer is strided, so no map is ever kept at 2.4 um. Widths and blocks by level: 4.8, 9.6, 19, 38, 77, 154 um. */
#ifndef MAX_NET24_H
#define MAX_NET24_H
#include "net.h"
#include "up24.h"

/* up[l]: blocks on the way up, levels 4 to 1; att: attention blocks over all cells of the lowest level, their width; out: the answer's grid, 0: 9.6 um, 1: 4.8, 2: 2.4 (one step more up, without
   blocks; at 2.4 um the eight voxels of a 4.8 um cell are its eight channels, so nothing is held at 1024^3 but the loss's own) */
typedef struct { int w[6], down[6], up[6], att[3], in96[3], out; } net24_cfg;   /* in96: width, blocks on the way down, on the way up of the stages added at 9.6 um */
static nt N24_P[64];   /* the last net's stages, for src/probe24.c */
static const char *N24_NM[64];
static int N24_NP;
static nt probe(nt x, const char *n) { return N24_P[N24_NP & 63] = x, N24_NM[N24_NP++ & 63] = n, x; }
static double N24_MAC;   /* multiply-adds of the convolutions built, forward */
static int N24_READ;   /* 1: the net only reads (infer, wind96 score) */
/* a map, and what a convolution adds to each of its channels, kept apart (MP): the norm below takes the added numbers into its own small sums, so that in training no map is read once more for a bias's gradient alone. x: the two together, for whoever
   asks for it; a and b: the map's sums over the cells that hold scan, a channel each, once somebody has added them up */
typedef struct { nt x, raw, off, a, b; } mp24;
static mp24 MP[512];
static int NMP, N24_NORM = 1;   /* 0: the norm by groups, as until 1 January 2027 (the same numbers but for rounding, slower) */
static mp24 *mp_of(nt x) { for (int i = NMP; i-- > 0;) if (MP[i].x == x) return &MP[i]; return nullptr; }
static nt mp_new(nt raw, nt off)   /* off [c] */
{
    nt x = nt_add(raw, nt_reshape(off, 5, (int64_t[]){1, nt_dim(raw, 1), 1, 1, 1}));
    if (NMP < 512) MP[NMP++] = (mp24){.x = x, .raw = raw, .off = off};
    return x;
}
static nt plus(nt x, nt y)   /* two maps' sum */
{
    const mp24 *a = mp_of(x), *b = mp_of(y);
    if (N24_READ || !N24_NORM || !(a || b)) return nt_add(x, y);   /* (reading, a convolution writes the sum itself, and adds up its norm) */
    return mp_new(nt_add(a ? a->raw : x, b ? b->raw : y), a && b ? nt_add(a->off, b->off) : a ? a->off : b->off);
}
static nt cv(nt x, int64_t co, int k, int s)
{
    if (!PR.k) NMP = 0;   /* (a net begins: nothing of the last step's is known any more) */
    const int64_t ci = nt_dim(x, 1);
    const int q = (k - s + 1) / 2;
    nt w = par(5, (int64_t[]){co, ci, k, k, k}, (double)(ci * k * k * k));
    nt y = mp_new(nt_conv(x, w, (int[]){s, s, s}, (int[]){q, q, q}, nullptr, 1), par(1, &co, 0));
    return N24_MAC += (double)(nt_numel(y) * ci * k * k * k), y;
}
static nt N24_MASK[7];   /* by level, [1][1][n^3]: 1 where a cell holds scan (made by ink_net24) */
/* the norm below when the net only reads: the same sums in the shape that a conv's epilogue adds up as it writes its map (nwc, docs/internals.md), so no map is read once more for them. x: the maps; or with y and e the up way's
   nt_concat(nt_pixel_shuffle(y), e): its first four groups' sums are taken over y as its conv writes it (the cells' mask folded as the shuffle folds), its last four are pairs of e's eight, added up when e was normed on the way down.
   In reading only: a training step's plan is another matter */
static struct { nt x, a, b; } N24_SUM[64];
static int N24_NSUM;
static void sums24(nt x, nt M, int g, nt *a, nt *b)
{
    const int64_t s[3] = {1, g, nt_numel(x) / g};
    *a = nt_sum(nt_reshape(nt_mul(x, M), 3, s), 4u, 1), *b = nt_sum(nt_reshape(nt_mul(nt_square(x), M), 3, s), 4u, 1);
}
static nt mask24(int64_t n)   /* [1][1][n^3] */
{
    for (int l = 0; l < 7; l++) if (N24_MASK[l] && nt_dim(N24_MASK[l], 2) == n) return N24_MASK[l];
    return nt_full(NT_F32, 5, (int64_t[]){1, 1, n, n, n}, 1);
}
static nt nm_read(nt x, nt y, nt e)
{
    const int64_t c = nt_dim(x, 1), n = nt_dim(x, 2), g5[5] = {1, c, 1, 1, 1}, o[3] = {8, 1, 1}, w[3] = {8, c / 8, 1};
    nt M = mask24(n), k = nt_muls(nt_max(nt_sum_all(nt_reshape(M, 3, (int64_t[]){1, 1, n * n * n})), nt_const(1)), (double)(c / 8)), a, b;
    int i = 0;
    while (y && i < N24_NSUM && N24_SUM[i].x != e) i++;
    if (!y || i == N24_NSUM) sums24(x, M, 8, &a, &b);
    else {
        const int64_t h = n / 2, s6[6] = {1, 1, 8, h, h, h}, e6[6] = {1, c / 2, 8, h, h, h}, s5[5] = {1, 4 * c, h, h, h}, s2[3] = {1, 4, 2};
        nt ya, yb, ea = nt_sum(nt_reshape(N24_SUM[i].a, 3, s2), 4u, 1), eb = nt_sum(nt_reshape(N24_SUM[i].b, 3, s2), 4u, 1);
        sums24(y, nt_reshape(nt_expand(nt_reshape(nt_pixel_unshuffle(M, (int[]){2, 2, 2}), 6, s6), 6, e6), 5, s5), 4, &ya, &yb);
        a = nt_concat(2, (nt[]){ya, ea}, 1), b = nt_concat(2, (nt[]){yb, eb}, 1);
    }
    if (!y && N24_NSUM < 64) N24_SUM[N24_NSUM].x = x, N24_SUM[N24_NSUM].a = a, N24_SUM[N24_NSUM++].b = b;
    nt m = nt_div(a, k), r = nt_rsqrt(nt_adds(nt_max(nt_sub(nt_div(b, k), nt_square(m)), nt_const(0)), 1e-5));
    m = nt_reshape(nt_expand(nt_reshape(m, 3, o), 3, w), 5, g5), r = nt_reshape(nt_expand(nt_reshape(r, 3, o), 3, w), 5, g5);
    return nt_mul(nt_sub(x, m), r);
}
/* the norm (nm below says over what) by sums of each channel. A group's mean and deviation come from its channels' sums A = sum x M, B = sum x^2 M, with the convolution's own number o a channel put in there (A + o n, B + 2 o A + o^2 n over n cells); the map is then
   x s + t with s and t a number a channel, all of the affine in them. So a training step reads a map for two sums a channel on the way forward, and its gradient for two on the way back: by groups, by channels and for the bias it was three times.
   x: a map [1][c][n^3]; its sums */
static void mp_sums(nt raw, nt M, nt *a, nt *b)
{
    const int64_t s[3] = {1, nt_dim(raw, 1), nt_numel(raw) / nt_dim(raw, 1)};
    *a = nt_sum(nt_reshape(nt_mul(raw, M), 3, s), 4u, 1), *b = nt_sum(nt_reshape(nt_mul(nt_square(raw), M), 3, s), 4u, 1);
}
/* of h channels' sums a, b [1][c][1] over cn cells each (one number, or [1][c][1]), their own numbers o [1][c][1]: m and r, mean and one over the deviation, of g groups: [1][c][1]. k: cells x channels of a group */
static void mp_stats(nt a, nt b, nt o, nt cn, nt k, int64_t g, nt *m, nt *r)
{
    const int64_t c = nt_dim(a, 1), g2[2] = {g, c / g}, o2[2] = {g, 1}, s[3] = {1, c, 1};
    if (o) b = nt_add(b, nt_mul(o, nt_add(nt_muls(a, 2), nt_mul(o, cn)))), a = nt_add(a, nt_mul(o, cn));
    nt u = nt_div(nt_sum(nt_reshape(a, 2, g2), 2u, 1), k), v = nt_sub(nt_div(nt_sum(nt_reshape(b, 2, g2), 2u, 1), k), nt_square(u));
    v = nt_rsqrt(nt_adds(nt_max(v, nt_const(0)), 1e-5));
    *m = nt_reshape(nt_expand(nt_reshape(u, 2, o2), 2, g2), 3, s), *r = nt_reshape(nt_expand(nt_reshape(v, 2, o2), 2, g2), 3, s);
}
/* x in g groups, each of k channels' cells; then x gain + bias (both [c], or none), SiLU if silu */
static nt mp_norm(nt x, int64_t g, nt gain, nt bias, int silu)
{
    const int64_t c = nt_dim(x, 1), n = nt_dim(x, 2), s3[3] = {1, c, 1}, f3[3] = {1, c, n * n * n}, f5[5] = {1, c, n, n, n};
    nt M = mask24(n), cn = nt_sum_all(M), k = nt_muls(nt_max(cn, nt_const(1)), (double)(c / g)), m, r;
    mp24 *p = mp_of(x), *q = p;
    if (!q && NMP < 512) q = &MP[NMP++], *q = (mp24){.x = x, .raw = x};
    nt raw = q ? q->raw : x, off = q && q->off ? nt_reshape(q->off, 3, s3) : nullptr, a, b;
    if (q && q->a) a = q->a, b = q->b; else mp_sums(raw, M, &a, &b);
    if (q) q->a = a, q->b = b;
    mp_stats(a, b, off, cn, k, g, &m, &r);
    nt s = gain ? nt_mul(r, nt_reshape(gain, 3, s3)) : r, t = nt_mul(off ? nt_sub(off, m) : nt_neg(m), s);
    if (bias) t = nt_add(t, nt_reshape(bias, 3, s3));
    nt y = nt_add(nt_mul(nt_reshape(raw, 3, f3), s), t);
    return nt_reshape(silu ? nt_silu(y) : y, 5, f5);
}
/* the up way's join, nt_concat(nt_pixel_shuffle(y), e), normed in 8 groups: none of them has channels of both, so each side is normed by itself, 4 groups each: y as its convolution wrote it, eight channels a channel (the cells' mask folded as the
   shuffle folds), e by the sums that its norm on the way down has added up already */
static nt mp_join(nt y, nt e, nt gain, nt bias)
{
    const int64_t c8 = nt_dim(y, 1), c = c8 / 8, h = nt_dim(y, 2), H = h * h * h, n = 2 * h, e3[3] = {1, c, 8}, c3[3] = {1, c, 1}, s3[3] = {1, c8, 1}, f3[3] = {1, c8, H};
    nt M = mask24(n), F = nt_pixel_unshuffle(M, (int[]){2, 2, 2}), cn = nt_sum_all(M), k = nt_muls(nt_max(cn, nt_const(1)), (double)(c / 4)), a, b, m, r;
    nt M8 = nt_reshape(nt_expand(nt_reshape(F, 4, (int64_t[]){1, 1, 8, H}), 4, (int64_t[]){1, c, 8, H}), 5, (int64_t[]){1, c8, h, h, h});
    nt n8 = nt_reshape(nt_expand(nt_reshape(nt_sum(nt_reshape(F, 3, (int64_t[]){1, 8, H}), 4u, 1), 3, (int64_t[]){1, 1, 8}), 3, e3), 3, s3);   /* the cells with scan at each of the eight places */
    const mp24 *p = mp_of(y);
    nt raw = p ? p->raw : y, o = p ? nt_reshape(p->off, 3, s3) : nullptr;
    mp_sums(raw, M8, &a, &b), mp_stats(a, b, o, n8, k, 4, &m, &r);
    #define PLACES(q) nt_reshape(nt_expand(nt_reshape(q, 3, c3), 3, e3), 3, s3)
    nt s = nt_mul(r, PLACES(nt_slice(gain, (int64_t[]){0}, (int64_t[]){c}))), t = nt_add(nt_mul(o ? nt_sub(o, m) : nt_neg(m), s), PLACES(nt_slice(bias, (int64_t[]){0}, (int64_t[]){c})));
    #undef PLACES
    nt u = nt_reshape(nt_silu(nt_add(nt_mul(nt_reshape(raw, 3, f3), s), t)), 5, (int64_t[]){1, c8, h, h, h});
    nt v = mp_norm(e, 4, nt_slice(gain, (int64_t[]){c}, (int64_t[]){2 * c}), nt_slice(bias, (int64_t[]){c}, (int64_t[]){2 * c}), 1);
    return nt_concat(2, (nt[]){nt_pixel_shuffle(u, (int[]){2, 2, 2}), v}, 1);
}
/* group normalisation (8 groups), then SiLU, its means and deviations over the cells that hold scan alone: over all of them (nt_group_norm) a crop with a third blank gave the rest of itself other answers, by .065 on the
   average where the mean ink was .10, at any distance from the blank; a window half a side further on, .009. (Norms of a voxel by its own channels alone, which no window can touch, learnt nothing in 600 steps.) */
static nt nm(nt x)
{
    const int64_t c = nt_dim(x, 1), n = nt_dim(x, 2), N = n * n * n;
    nt M = nullptr;
    for (int l = 0; l < 7; l++) if (N24_MASK[l] && nt_dim(N24_MASK[l], 2) == n) M = nt_reshape(N24_MASK[l], 3, (int64_t[]){1, 1, N});
    if (!M) M = nt_full(NT_F32, 3, (int64_t[]){1, 1, N}, 1);
    if (N24_READ) return nm_read(x, nullptr, nullptr);
    if (N24_NORM) return mp_norm(x, 8, nullptr, nullptr, 0);
    nt h = nt_reshape(x, 3, (int64_t[]){8, c / 8, N}), k = nt_muls(nt_max(nt_sum_all(M), nt_const(1)), (double)(c / 8));
    nt m = nt_div(nt_sum(nt_mul(h, M), 6u, 1), k), v = nt_sub(nt_div(nt_sum(nt_mul(nt_square(h), M), 6u, 1), k), nt_square(m));
    return nt_reshape(nt_mul(nt_sub(h, m), nt_rsqrt(nt_adds(nt_max(v, nt_const(0)), 1e-5))), 5, (int64_t[]){1, c, n, n, n});
}
static nt an2(nt x, nt y, nt e)   /* (y, e: x is nt_concat(nt_pixel_shuffle(y), e), the same number of channels from both) */
{
    const int64_t c = nt_dim(x, 1), s[5] = {1, c, 1, 1, 1};
    if (!PR.k) NMP = 0;
    nt g = par(1, &c, -1), b = par(1, &c, 0);
    if (N24_NORM && !N24_READ) return y && nt_dim(e, 1) == c / 2 && c % 16 == 0 ? mp_join(y, e, g, b) : mp_norm(x, 8, g, b, 1);
    return nt_silu(nt_add(nt_mul(N24_READ ? nm_read(x, y, e) : nm(x), nt_reshape(g, 5, s)), nt_reshape(b, 5, s)));
}
static nt an(nt x) { return an2(x, nullptr, nullptr); }
static nt rb24(nt x)
{
    const int64_t c = nt_dim(x, 1);
    return plus(x, cv(an(cv(an(x), c, 3, 1)), c, 3, 1));
}
/* n blocks of attention of width w (a multiple of 48) over all cells of the lowest level, 4,096 at 1024^3: only through them does a cell see the whole crop, and from the first of them on
   (the winding net's, synth src/bignet.c). What they add starts at zero: given to a trained net (its file has no such parameters: PR.add), it begins as that net.
   even: the lowest level's maps are brought to mean 0, deviation 1 (by group, as before every layer) before it is added. Without that the maps there had grown to a size of 100, what the attention adds stayed near 1, and phase 1's net was the same to four digits
   without it (docs/ink-train.md, 2026-12-26). All that reads this level normalises first, so a net trained without it goes on as it was */
static nt att24(nt x, int n, int w, int even)
{
    static float *pos;
    static int64_t at;
    const int64_t c = nt_dim(x, 1), D = nt_dim(x, 2), T = D * D * D, C = w, F = 2 * C;
    if (at != D) pos = malloc(12 * (size_t)T), nt_grid_pos(pos, 0, (int)D, (int)D, (int)D), at = D;   /* (never freed: a step may still read the old one) */
    PR.add = 1;
    nt t = nt_transpose(nt_reshape(cv(an(x), C, 1, 1), 3, (int64_t[]){1, C, T}), 1, 2);
    for (int k = 0; k < n; k++) {
        nt_attn_block_p p = {.heads = w / 48, .pos = pos, .base = 100};
#define V1(f, m, i) p.f = par(1, (int64_t[]){m}, i)
        V1(ln1g, C, -1), V1(ln1b, C, 0), V1(bqkv, 3 * C, 0), V1(qg, C, -1), V1(kg, C, -1), V1(bo, C, 0), V1(ln2g, C, -1), V1(ln2b, C, 0), V1(b1, 2 * F, 0), V1(b2, C, 0);
#undef V1
        p.wqkv = par(2, (int64_t[]){C, 3 * C}, 2. * (double)C), p.wo = par(2, (int64_t[]){C, C}, 22. * (double)C);   /* (standard deviations of 1 and .3 / sqrt(fan-in)) */
        p.w1 = par(2, (int64_t[]){C, 2 * F}, 2. * (double)C), p.w2 = par(2, (int64_t[]){F, C}, 22. * (double)F);
        t = nt_attn_block(t, &p), N24_MAC += (double)T * (double)(4 * C * C + 3 * F * C) + 2 * (double)T * (double)T * (double)C;
    }
    nt y = nt_reshape(nt_transpose(t, 1, 2), 5, (int64_t[]){1, C, D, D, D});
    y = nt_mul(y, nt_rsqrt(nt_adds(nt_mean(nt_square(y), 2u, 1), 1e-5)));   /* (each cell by its own channels) */
    y = nt_conv(y, par(5, (int64_t[]){c, C, 1, 1, 1}, 0), (int[]){1, 1, 1}, (int[]){0, 0, 0}, nullptr, 1);
    PR.add = 0;
    return nt_add(even ? nm(x) : x, y);
}
/* in the attention's place, one level more, cells of 307 um (8^3 of them at 1024^3): n plain blocks of width w, each cell reading its neighbours within n x .6 mm. Like the attention it starts at nothing, on maps of an even size */
static nt deep24(nt x, int n, int w)
{
    static const int r2[3] = {2, 2, 2};
    const int64_t c = nt_dim(x, 1);
    PR.add = 1;
    nt h = cv(an(x), w, 2, 2);
    for (int k = 0; k < n; k++) h = rb24(h);
    h = nt_pixel_shuffle(nt_conv(an(h), par(5, (int64_t[]){8 * c, w, 1, 1, 1}, 0), (int[]){1, 1, 1}, (int[]){0, 0, 0}, nullptr, 1), r2);
    PR.add = 0;
    return nt_add(nm(x), h);
}
/* n more blocks of width w at 9.6 um, beside the way through: what they add starts at nothing, so a trained net begins as it was */
static nt more96(nt x, int w, int n)
{
    const int64_t c = nt_dim(x, 1);
    PR.add = 3;
    nt h = cv(an(x), w, 1, 1);
    for (int k = 0; k < n; k++) h = rb24(h);
    h = nt_conv(an(h), par(5, (int64_t[]){c, w, 1, 1, 1}, 0), (int[]){1, 1, 1}, (int[]){0, 0, 0}, nullptr, 1);
    PR.add = 0;
    return nt_add(x, h);
}
/* the way through the net: a norm and SiLU stand before every layer that changes the level or joins the ways, as in the blocks. The first design (the race's lean, 2026-12-25) had 13 linear layers there with nothing
   between: its maps grew to 5e10 and it died. Maps divided by the size they have had lately lived, but kept their constant part, which grew 1,000 times over what varies: from 38 um up the gradients fell to 1e-9 and
   less, and all the net's coarse half stood still while the loss fell (tools/ph1/floor.py).
   N24_HEADS: in training the levels of 19 to 154 um answer too, each its own cells' ink (N24_HEAD[l], logits [1][1][n^3]); parameters of their own, which a net in use does not have */
static int N24_HEADS;
static nt N24_HEAD[6];
static int N24_FACED;    /* in training the 9.6 um maps say, beside the ink, where the written face lies (N24_FACE, logits [1][1][(P / 4)^3]): the second target, first24 --face; a net in use does not have it */
static nt N24_FACE;
static nt ink_net24(nt x, const net24_cfg *c)
{
    static const int r2[3] = {2, 2, 2};
    PR.k = 0, N24_MAC = 0, N24_NP = 0, N24_NSUM = 0, (void)probe(x, "in");
    nt f = nt_cast(nt_gt(nt_abs(x), nt_const(0)), NT_F32);
    for (int l = 0; l < 6; l++) N24_MASK[l] = f = nt_cast(nt_gt(nt_mean(nt_pixel_unshuffle(f, r2), 2u, 1), nt_const(0)), NT_F32);
    N24_MASK[6] = c->att[2] == 2 ? nt_cast(nt_gt(nt_mean(nt_pixel_unshuffle(f, r2), 2u, 1), nt_const(0)), NT_F32) : nullptr;
    nt e[6], H[6] = {}, h = c->w[0] ? cv(nt_pixel_unshuffle(x, r2), c->w[0], 3, 1) : cv(nt_pixel_unshuffle(x, (int[]){4, 4, 4}), c->w[1], 3, 1);
    /* (strided layers of 6^3 by 2, or w[0] = 0: of 12^3 by 4 straight to 9.6 um, their input kept folded: one channel at 2.4 um is stored as four) */
    for (int l = !c->w[0]; l < 6 && c->w[l]; l++) {
        if (l > !c->w[0]) h = cv(an(h), c->w[l], l == 1 ? 4 : 2, 2);
        for (int k = 0; k < c->down[l]; k++) h = rb24(h);
        if (l == 1 && c->in96[1]) h = more96(h, c->in96[0], c->in96[1]);
        if (c->att[0] && l == (c->w[5] ? 5 : 4)) h = c->att[2] == 2 ? deep24(h, c->att[0], c->att[1]) : att24(h, c->att[0], c->att[1], c->att[2]);
        e[l] = probe(h, "down");
    }
    for (int l = c->w[5] ? 4 : 3; l >= 1; l--) {
        h = cv(an(h), 8 * c->w[l], 1, 1);
        h = cv(an2(nt_concat(2, (nt[]){nt_pixel_shuffle(h, r2), e[l]}, 1), h, e[l]), c->w[l], 1, 1);
        for (int k = 0; k < c->up[l]; k++) h = rb24(h);
        if (l == 1 && c->in96[2]) h = more96(h, c->in96[0], c->in96[2]);
        H[l] = h = probe(h, "up");
    }
    if (N24_HEADS) {
        PR.add = 2;
        for (int l = 2; l < 6; l++) N24_HEAD[l] = c->w[l] ? cv(an(l == (c->w[5] ? 5 : 4) ? e[l] : H[l]), 1, 1, 1) : nullptr;
        PR.add = 0;
    }
    if (N24_FACED) PR.add = 4, N24_FACE = cv(an(h), 1, 1, 1), PR.add = 0;
    if (!c->out) return probe(cv(an(h), 1, 1, 1), "out");
    h = cv(nt_concat(2, (nt[]){nt_pixel_shuffle(cv(an(h), 8 * c->w[0], 1, 1), r2), e[0]}, 1), c->w[0], 1, 1);   /* (no norm here: 16 maps of 512^3 more do not fit) */
    return cv(an(h), c->out == 2 ? 8 : 1, 3, 1);   /* [1][8][(P / 2)^3] (nt_pixel_unshuffle's order) or [1][1][(P / 2)^3] */
}
/* the ink of an answer at 4.8 or 2.4 um on the 9.6 um grid: the mean probability of a cell, as a logit */
static int N24_MAX, N24_48;   /* infer --pool max: a cell's largest small one instead; --cells 4.8: the cells of 4.8 um, eight channels on the 9.6 um grid (nt_pixel_unshuffle's order) */
static nt pool24(nt y, const net24_cfg *c)
{
    if (!c->out) return y;
    nt p = nt_sigmoid(y);
    p = nt_pixel_unshuffle(N24_MAX ? nt_amax(p, 2u, 1) : nt_mean(p, 2u, 1), (int[]){2, 2, 2});
    if (!N24_48) p = N24_MAX ? nt_amax(p, 2u, 1) : nt_mean(p, 2u, 1);
    p = nt_min(nt_max(p, nt_const(1e-6)), nt_const(1 - 1e-6));
    return nt_sub(nt_log(p), nt_log(nt_sub(nt_const(1), p)));
}
static net24_cfg N24;   /* w[1] = 0: the 9.6 um net */
/* "W,W,W,W,W,W/D,../U,..[/N,W[,E][/W,D,U]]" (last: stages added at 9.6 um, width, blocks down, blocks up): widths (4.8 to 154 um; 0 first: no 4.8 um level, 0 last: no 154), blocks down, blocks up; N blocks of attention of width W over the lowest level, E = 1: added to that level's maps at an even size; E = 2: no attention, N plain blocks of width W one level further down */
static const char *N24_WHAT = "W,../D,../U,..[/N,W[,E][/W,D,U]], --out 9.6, 4.8 or 2.4";
static int net24_out(const char *s) { return N24.out = !strcmp(s, "2.4") ? 2 : !strcmp(s, "4.8") ? 1 : 0, (N24.out && !N24.w[0]) || !(N24.out || !strcmp(s, "9.6")); }
static int net24_parse(const char *s)
{
    int *const d[5] = {N24.w, N24.down, N24.up, N24.att, N24.in96};
    const int out = N24.out;
    memset(&N24, 0, sizeof N24), N24.out = out;
    for (int k = 0; k < 5; k++, s++) {
        for (int i = 0; i < (k < 3 ? 6 : 3) && *s && *s != '/'; i++) { char *e; d[k][i] = (int)strtol(s, &e, 10); if (e == s) return -1; s = e + (*e == ','); }
        if (k >= 2 && !*s) break;
        if (*s != '/' || k == 4) return -1;
    }
    if (N24.att[0] < 0 || (N24.att[0] && (N24.att[1] < 48 || N24.att[1] % 48))) return -1;
    for (int l = 1; l < 5; l++) if (N24.w[l] < 1) return -1;
    if (N24.in96[1] + N24.in96[2] && (N24.in96[0] < 8 || N24.in96[0] % 8)) return -1;
    return 0;
}
/* the run's net on a crop x [1][1][P^3] of greys at 9.6 um (0: no scan), P a multiple of 16: logits of the same shape. The 2.4 um net gets it brought up on the card by a cubic,
   the places without scan at the crop's mean */
static nt net_run(nt x, nt fine, nt gain, nt off)   /* fine: the same cube's scan at 2.4 um, u8 [1][1][4 P ^3], if there is one */
{
    const int64_t P = nt_dim(x, 2), F = 4 * P;
    nt y = nt_add(nt_mul(x, gain), off);
    if (!N24.w[1]) return ink_net(y);
    if (fine) {
        nt f = nt_cast(fine, NT_F32);
        return pool24(ink_net24(nt_where(nt_gt(f, nt_const(0)), nt_add(nt_mul(f, gain), off), nt_const(0)), &N24), &N24);
    }
    static float *W;
    static int64_t at;
    if (at != P) W = realloc(W, sizeof *W * (size_t)(F * P)), up24_axis(W, (int)F, (int)P, -.375, .25, 4), at = P;   /* (voxel i of 2.4 um lies at (i + .5) / 4 - .5) */
    nt w = nt_input(NT_F32, 2, (int64_t[]){F, P}, W);
    y = nt_reshape(nt_where(nt_gt(x, nt_const(0)), y, nt_const(0)), 3, (int64_t[]){P, P, P});
    return pool24(ink_net24(nt_reshape(up24_apply(y, (nt[]){w, w, w}), 5, (int64_t[]){1, 1, F, F, F}), &N24), &N24);
}
#endif
