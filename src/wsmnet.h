/* wsmnet: the winding surface model v3 in nwc (huggingface scrollprize/winding_surface_model_v3; ScrollPrize/villa atlas_surface/model.py
   AtlasV9Model), lifted from mega's src/resenc.c. Names are the checkpoint's; tools/wsmextract.py makes the file nt_load_pt reads.
   Backbone: DINOvol's conv stem (32) and stages 32 64 128 256 at strides 1 2 2 2, channel LN; 1^3 to 480; CLS + 4 registers; 10 EVA blocks (10 x 48 heads, RMS-normed q and k,
   mixed RoPE, SwiGLU 3456). Decoder: 24^3 (256), 48^3 (128), 96^3 (64), 192^3 (32), trilinear up, GN(8) + SiLU blocks. Heads: band, Q, the phase as a pyramid to 96^3, and the
   pooled phasor's slow correction of it. */
#ifndef MAX_WSMNET_H
#define MAX_WSMNET_H
#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "nt.h"

/* ---- parameters, made on first use, found by name after ---- */
static struct { nt p; char *name; } *W_REG;
static int W_NREG, W_CREG;
static nt wparam(int rank, const int64_t *sh, const char *fmt, ...)
{
    char nm[256];
    va_list ap;
    va_start(ap, fmt), vsnprintf(nm, sizeof nm, fmt, ap), va_end(ap);
    for (int i = 0; i < W_NREG; i++)
        if (!strcmp(W_REG[i].name, nm)) return W_REG[i].p;
    if (W_NREG == W_CREG) W_REG = realloc(W_REG, sizeof *W_REG * (size_t)(W_CREG = W_CREG ? 2 * W_CREG : 512));
    W_REG[W_NREG].name = strdup(nm);
    return W_REG[W_NREG++].p = nt_param(nm, rank, sh);
}
static const char *wj(const char *a, const char *b)
{
    static char buf[16][256];
    static int i;
    char *o = buf[i++ & 15];
    snprintf(o, 256, "%s%s", a, b);
    return o;
}
static nt wvec(int64_t c, const char *name, int rank)   /* a channel vector: [c], or [1][c][1][1][1] */
{
    nt v = wparam(1, (int64_t[]){c}, "%s", name);
    return rank == 1 ? v : nt_reshape(v, 5, (int64_t[]){1, c, 1, 1, 1});
}

/* tiles over the training side (192). W_ROPE 0: a token's coordinates are normalised to the tile, as the backbone's own code does it (-1..1, tokens closer together than in
   training); 1: tokens as far apart as in training, coordinates past +-1 at the rim. W_GRID: the phasor's cells an axis; 0: 16, the trained count (cells of S / 16 voxels) */
static int W_ROPE, W_GRID;
static float W_QS;   /* the queries scaled (0: not); 1: by log tokens over log of the trained 13824, against attention spread thinner over more tokens */
/* ---- layers ---- */
static nt wsl(nt x, int axis, int64_t lo, int64_t hi)
{
    int64_t a[NT_MAXDIM] = {0}, b[NT_MAXDIM];
    const int r = nt_rank(x);
    if (axis < 0) axis += r;
    for (int i = 0; i < r; i++) b[i] = nt_dim(x, i);
    a[axis] = lo, b[axis] = hi;
    return nt_slice(x, a, b);
}
/* W_SUMS: how large a layer's sums can get (wsm tiles --sums), before one is added up in f16: a sum over any part of a product's length is at most the two rows' lengths multiplied
   (Cauchy-Schwarz), whatever the kernel's tiles. A pair of numbers a layer: the longest row of the input over the batch, the longest of the weights */
enum { W_MSUM = 160 };
static int W_SUMS, W_NSUM;
static char W_SUMN[W_MSUM][80];
static nt W_SUMV[2 * W_MSUM];
static nt wlong(nt x) { nt n = nt_sqrt(nt_amax(nt_sum(nt_square(x), 1u << (nt_rank(x) - 1), 0), (1u << (nt_rank(x) - 1)) - 1, 0)); return nt_reshape(n, 1, (int64_t[]){1}); }
static void wsum(const char *pre, const char *what, nt a, nt b)
{
    if (!W_SUMS || W_NSUM == W_MSUM) return;
    snprintf(W_SUMN[W_NSUM], sizeof *W_SUMN, "%s%s", pre, what), W_SUMV[2 * W_NSUM] = a, W_SUMV[2 * W_NSUM + 1] = b, W_NSUM++;
}
static nt wconv(nt x, const char *pre, int64_t co, int k, int stride, int bias)   /* zero padding */
{
    nt w = wparam(5, (int64_t[]){co, nt_dim(x, 1), k, k, k}, "%s.weight", pre);
    if (W_SUMS && k == 3 && stride == 1)   /* (Winograd along two axes: its blocks are sums of the input's voxels with weights of 4 in all, its taps at most the sum of the 27) */
        wsum(pre, " (Winograd)", nt_muls(wlong(nt_permute(x, (int[]){0, 2, 3, 4, 1})), 4),
             nt_reshape(nt_amax(nt_sum(nt_sqrt(nt_sum(nt_square(w), 2, 0)), 14, 0), 1, 0), 1, (int64_t[]){1}));
    nt y = nt_conv(x, w, (int[]){stride, stride, stride}, (int[]){k / 2, k / 2, k / 2}, nullptr, 1);
    return bias ? nt_add(y, wvec(co, wj(pre, ".bias"), 5)) : y;
}
static nt wcln(nt x, const char *pre)   /* LayerNorm over channels, eps 1e-5 */
{
    const int64_t C = nt_dim(x, 1);
    nt c = nt_sub(x, nt_mean(x, 2, 1));
    nt y = nt_mul(c, nt_rsqrt(nt_adds(nt_mean(nt_square(c), 2, 1), 1e-5)));
    return nt_add(nt_mul(y, wvec(C, wj(pre, ".weight"), 5)), wvec(C, wj(pre, ".bias"), 5));
}
static nt wconv_norm(nt x, const char *pre, int64_t co, int k, int stride, int bias, int relu)
{
    nt y = wcln(wconv(x, wj(pre, ".conv"), co, k, stride, bias), wj(pre, ".norm"));
    return relu ? nt_relu(y) : y;
}
static nt wbasic(nt x, const char *pre, int64_t co, int stride)   /* BasicBlockD */
{
    nt r = x;
    if (stride > 1) r = nt_avg_pool(r, (int[]){2, 2, 2}, nullptr, nullptr);
    if (nt_dim(x, 1) != co) r = wconv_norm(r, wj(pre, stride > 1 ? ".skip.1" : ".skip.0"), co, 1, 1, 0, 0);
    nt y = wconv_norm(wconv_norm(x, wj(pre, ".conv1"), co, 3, stride, 0, 1), wj(pre, ".conv2"), co, 3, 1, 0, 0);
    return nt_relu(nt_add(y, r));
}
enum { W_EMB = 480, W_NH = 10, W_HD = 48, W_MLP = 3456, W_DEPTH = 10, W_NPRE = 5 };
static nt wlin(nt x, const char *pre, int64_t out, int bias)
{
    nt w = wparam(2, (int64_t[]){out, nt_dim(x, -1)}, "%s.weight", pre), y = nt_matmul(x, nt_transpose(w, 0, 1));
    if (W_SUMS) wsum(pre, "", wlong(x), wlong(w));
    return bias ? nt_add(y, wvec(out, wj(pre, ".bias"), 1)) : y;
}
static nt wln(nt x, const char *pre)
{
    const int64_t C = nt_dim(x, -1);
    return nt_layer_norm(x, wvec(C, wj(pre, ".weight"), 1), wvec(C, wj(pre, ".bias"), 1), 1e-5);
}
static nt wrms(nt q, const char *name)   /* RMSNorm over the last axis, eps 1e-6 */
{
    return nt_mul(nt_mul(q, nt_rsqrt(nt_adds(nt_mean(nt_mul(q, q), 1u << 3, 1), 1e-6))), wvec(W_HD, name, 1));
}
static nt weva(nt x, int b, nt c)
{
    char pre[64];
    snprintf(pre, sizeof pre, "backbone.blocks.%d", b);
    const int64_t B = nt_dim(x, 0), N = nt_dim(x, 1);
    nt qkv = nt_permute(nt_reshape(wlin(wln(x, wj(pre, ".norm1")), wj(pre, ".attn.qkv"), 3 * W_EMB, 0), 5, (int64_t[]){B, N, 3, W_NH, W_HD}), (int[]){2, 0, 3, 1, 4});
    const int64_t hs[4] = {B, W_NH, N, W_HD};
    nt q = nt_reshape(wsl(qkv, 0, 0, 1), 4, hs), k = nt_reshape(wsl(qkv, 0, 1, 2), 4, hs), v = nt_reshape(wsl(qkv, 0, 2, 3), 4, hs);
    q = wrms(q, wj(pre, ".attn.q_norm.weight")), k = wrms(k, wj(pre, ".attn.k_norm.weight"));
    nt mix = wparam(3, (int64_t[]){W_NH, W_HD / 2, 3}, "%s.rope_embed.mix_frequencies", pre);
    nt ph = nt_muls(nt_matmul(c, nt_transpose(mix, 1, 2)), 2 * M_PI);
    ph = nt_concat(2, (nt[]){ph, ph}, 2);
    nt sn = nt_sin(ph), cs = nt_cos(ph);
    q = nt_rope_apply(q, sn, cs, W_NPRE), k = nt_rope_apply(k, sn, cs, W_NPRE);
    if (W_QS > 0) q = nt_muls(q, W_QS == 1 ? log((double)(N - W_NPRE)) / log(13824) : (double)W_QS);
    if (W_SUMS) wsum(pre, ".attn q k", wlong(q), wlong(k)), wsum(pre, ".attn p v (64 keys)", nt_reshape(nt_amax(nt_abs(v), 15, 0), 1, (int64_t[]){1}), nt_full(NT_F32, 1, (int64_t[]){1}, 64));
    nt a = wlin(nt_reshape(nt_transpose(nt_attention(q, k, v, nullptr), 1, 2), 3, (int64_t[]){B, N, W_EMB}), wj(pre, ".attn.proj"), W_EMB, 1);
    x = nt_add(x, nt_mul(wvec(W_EMB, wj(pre, ".gamma_1"), 1), a));
    nt m = wlin(wln(x, wj(pre, ".norm2")), wj(pre, ".mlp.fc1"), 2 * W_MLP, 1);
    m = wlin(nt_mul(nt_silu(wsl(m, -1, 0, W_MLP)), wsl(m, -1, W_MLP, 2 * W_MLP)), wj(pre, ".mlp.fc2"), W_EMB, 1);
    return nt_add(x, nt_mul(wvec(W_EMB, wj(pre, ".gamma_2"), 1), m));
}
static int W_GROUPS;   /* 0: 8 */
static nt wgn(nt x, const char *pre, int silu)   /* GroupNorm(8), eps 1e-5 (+ SiLU) */
{
    const int64_t C = nt_dim(x, 1);
    nt y = nt_group_norm(x, W_GROUPS ? W_GROUPS : 8, wvec(C, wj(pre, ".weight"), 1), wvec(C, wj(pre, ".bias"), 1), 1e-5);
    return silu ? nt_silu(y) : y;
}
static nt wproj(nt x, const char *pre, int64_t co) { return wgn(wconv(x, wj(pre, ".0"), co, 1, 1, 0), wj(pre, ".1"), 1); }
static nt wblock(nt x, const char *pre, int64_t co)
{
    nt y = wgn(wconv(x, wj(pre, ".first"), co, 3, 1, 0), wj(pre, ".norm_first"), 1);
    nt z = wgn(wconv(y, wj(pre, ".second"), co, 3, 1, 0), wj(pre, ".norm_second"), 0);
    return nt_silu(nt_add(z, nt_dim(x, 1) != co ? wconv(x, wj(pre, ".skip"), co, 1, 1, 0) : x));
}
static nt wup2(nt x) { return nt_upsample_linear(x, (int64_t[]){2 * nt_dim(x, 2), 2 * nt_dim(x, 3), 2 * nt_dim(x, 4)}, 0); }   /* align_corners false */

/* ---- the net ---- */
typedef struct { nt x, tok, sk[3], y24, y48, y96, feat; } wsm_trunk;
/* x [B][1][S^3], standardised; full 0: no 192^3 decoder level (feat null) */
/* W_HINT: null, or what is already known of the phase, [B][4][(S/2)^3]: cos and sin of 2 pi phase, the phase less its mean over 4, the confidence (0: nothing known there, and
   the other three 0 too). It joins beside the stride-2 stage's own features through two conv3s of 64 channels, times 0 when the window is told nothing at all, then 1^3s from ZERO onto
   that stage and the decoder's skip from it: an untrained net told anything, and any net told nothing, is v3 bit for bit (from mega, src/resenc.c) */
static nt W_HINT;
static nt whconv(nt x, const char *pre, int64_t co, int k, int zero)
{
    const int64_t ci = nt_dim(x, 1);
    const int n0 = W_NREG;
    nt w = wparam(5, (int64_t[]){co, ci, k, k, k}, "%s.weight", pre);
    if (W_NREG > n0 && !zero) { const double b = sqrt(3 / (double)(ci * k * k * k)); nt_init_uniform(w, -b, b, 77 + (uint64_t)n0); }
    nt y = nt_conv(x, w, nullptr, (int[]){k / 2, k / 2, k / 2}, nullptr, 1);
    return zero ? y : nt_add(y, wvec(co, wj(pre, ".bias"), 5));
}
/* the backbone: patch tokens on their grid [B][480][g^3]; sk: the conv stages' features; hint: W_HINT's own (null: none); add: added to every token before the blocks (null: nothing) */
static nt wsm_tokens(nt x, nt sk[4], nt *hint, int depth, nt add)
{
    nt hh = nullptr;
    const int64_t B = nt_dim(x, 0);
    static const int CH[4] = {32, 64, 128, 256}, ST[4] = {1, 2, 2, 2}, DEP[4] = {1, 2, 2, 1};
    nt h = wconv_norm(x, "backbone.down_projection.stem.convs.0", 32, 3, 1, 1, 1);
    for (int s = 0; s < 4; s++) {
        for (int b = 0; b < DEP[s]; b++) {
            char pre[128];
            snprintf(pre, sizeof pre, "backbone.down_projection.stages.%d.blocks.%d", s, b);
            h = wbasic(h, pre, CH[s], b == 0 ? ST[s] : 1);
        }
        if (s == 1 && W_HINT) {
            nt told = nt_min(nt_sum_all(wsl(W_HINT, 1, 3, 4)), nt_const(1));
            hh = nt_mul(nt_relu(whconv(nt_relu(whconv(nt_concat(2, (nt[]){W_HINT, h}, 1), "hint.c0", 64, 3, 0)), "hint.c1", 64, 3, 0)), told);
            h = nt_add(h, whconv(hh, "hint.in", CH[1], 1, 1));
        }
        sk[s] = h;
    }
    h = wconv(h, "backbone.down_projection.final_proj", W_EMB, 1, 1, 1);
    const int64_t g = nt_dim(h, 2), T = g * g * g;
    nt t = nt_transpose(nt_reshape(h, 3, (int64_t[]){B, W_EMB, T}), 1, 2);
    nt pre = nt_concat(2, (nt[]){wparam(3, (int64_t[]){1, 1, W_EMB}, "backbone.cls_token"), wparam(3, (int64_t[]){1, 4, W_EMB}, "backbone.reg_token")}, 1);
    t = nt_concat(2, (nt[]){nt_expand(pre, 3, (int64_t[]){B, W_NPRE, W_EMB}), t}, 1);
    if (add) t = nt_add(t, add);
    float *co = malloc(sizeof(float) * 3 * (size_t)T);
    nt_rope_grid_coords(co, g, g, g);
    if (W_ROPE) for (int64_t i = 0; i < 3 * T; i++) co[i] *= (float)g / 24;
    nt c = nt_input(NT_F32, 2, (int64_t[]){T, 3}, co);
    free(co);
    for (int b = 0; b < depth; b++) t = weva(t, b, c);
    t = wln(t, "backbone.norm");
    *hint = hh;
    return nt_reshape(nt_transpose(wsl(t, 1, W_NPRE, W_NPRE + T), 1, 2), 5, (int64_t[]){B, W_EMB, g, g, g});
}
static wsm_trunk wsm_net(nt x, int full)
{
    nt sk[4], hh, tok = wsm_tokens(x, sk, &hh, W_DEPTH, nullptr);
    wsm_trunk r = {.x = x, .sk = {sk[0], sk[1], sk[2]}, .tok = tok};
    r.y24 = wblock(wblock(wproj(r.tok, "decoder.tokens_proj", 256), "decoder.bottom1", 256), "decoder.bottom2", 256);
    r.y48 = wblock(nt_concat(2, (nt[]){wup2(wproj(r.y24, "decoder.proj_24", 128)), wproj(sk[2], "decoder.skip2_proj", 128)}, 1), "decoder.block_48", 128);
    nt s1 = wproj(sk[1], "decoder.skip1_proj", 64);
    if (hh) s1 = nt_add(s1, whconv(hh, "hint.skip", 64, 1, 1));
    r.y96 = wblock(nt_concat(2, (nt[]){wup2(wproj(r.y48, "decoder.proj_48", 64)), s1}, 1), "decoder.block_96", 64);
    if (!full) return r;
    nt s0 = wproj(nt_concat(2, (nt[]){sk[0], x}, 1), "decoder.skip0_proj", 32);
    r.feat = wblock(nt_concat(2, (nt[]){wup2(wproj(r.y96, "decoder.proj_96", 32)), s0}, 1), "decoder.block_192", 32);
    return r;
}
static nt wsum3(nt x) { return nt_sum(x, 7u << 2, 1); }
static nt wmean3(nt x) { return nt_mean(x, 7u << 2, 1); }
static nt wgrad(nt x, int a)   /* torch.gradient along axis a */
{
    const int64_t n = nt_dim(x, a);
    return nt_concat(3, (nt[]){nt_sub(wsl(x, a, 1, 2), wsl(x, a, 0, 1)), nt_muls(nt_sub(wsl(x, a, 2, n), wsl(x, a, 0, n - 2)), 0.5),
                               nt_sub(wsl(x, a, n - 1, n), wsl(x, a, n - 2, n - 1))}, a);
}
static nt wspline(nt x)   /* the cardinal cubic B-spline at the knots, ends replicated */
{
    for (int a = 2; a < 5; a++) {
        const int64_t n = nt_dim(x, a);
        nt lo = nt_concat(2, (nt[]){wsl(x, a, 0, 1), wsl(x, a, 0, n - 1)}, a), hi = nt_concat(2, (nt[]){wsl(x, a, 1, n), wsl(x, a, n - 1, n)}, a);
        x = nt_muls(nt_add(nt_add(lo, hi), nt_muls(x, 4)), 1.0 / 6);
    }
    return x;
}
typedef struct { nt band, p96, d96, cs, cb, sb, u; } wsm_heads;   /* (cb, sb, u: cos and sin of 2 pi (u - c), and p96 at full size, for v4's last head) */
static wsm_heads wsm_phasor(const wsm_trunk *t, nt fg, nt bd, nt p96);
/* band logits [B][1][S^3]; p96 phi_96 (mean-free) and d96 the phasor's correction [B][1][(S/2)^3]; cs [B][2] = (cos, sin) of 2 pi c, the ridges' mean phase: the phase is
   p96 - c + d96, whole on the sheets' ridges (nwc has no atan2: the demodulation uses the angle-difference identities, the caller takes c). fg: CT > 0 [B][1][S^3] */
static wsm_heads wsm_out(const wsm_trunk *t, nt fg)
{
    nt bd = wconv(t->feat, "heads.band", 1, 1, 1, 1);
    nt p48 = nt_add(wup2(wconv(t->y24, "heads.phi_24", 1, 1, 1, 0)), wconv(t->y48, "heads.delta_phi_48", 1, 1, 1, 0));
    nt p96 = nt_add(wup2(p48), wconv(t->y96, "heads.delta_phi_96", 1, 1, 1, 0));
    return wsm_phasor(t, fg, bd, nt_sub(p96, wmean3(p96)));
}
/* the pooled phasor on a base phase p96 */
static wsm_heads wsm_phasor(const wsm_trunk *t, nt fg, nt bd, nt p96)
{
    wsm_heads o = {.band = bd, .p96 = p96};
    nt feat = t->feat, x = t->x;
    const int64_t B = nt_dim(feat, 0), S = nt_dim(feat, 2), G = W_GRID ? W_GRID : 16, s = S / G;
    nt bp = nt_sigmoid(bd), u = wup2(p96), w = nt_square(nt_relu(nt_adds(bp, -0.5)));
    nt ang = nt_muls(u, 2 * M_PI), cu = nt_cos(ang), su = nt_sin(ang);
    nt sm = wsum3(nt_mul(w, su)), cm = wsum3(nt_mul(w, cu)), r = nt_sqrt(nt_add(nt_square(sm), nt_square(cm)));
    const int64_t s1[5] = {B, 1, 1, 1, 1};
    nt ok = nt_gt(nt_min(nt_adds(wsum3(w), -1e-4), r), nt_full(NT_F32, 5, s1, 0));
    nt rr = nt_recip(nt_max(r, nt_full(NT_F32, 5, s1, 1e-30)));
    nt cc = nt_where(ok, nt_mul(cm, rr), nt_full(NT_F32, 5, s1, 1)), ss = nt_where(ok, nt_mul(sm, rr), nt_full(NT_F32, 5, s1, 0));
    o.cs = nt_reshape(nt_concat(2, (nt[]){cc, ss}, 1), 2, (int64_t[]){B, 2});
    nt cb = nt_add(nt_mul(cu, cc), nt_mul(su, ss)), sb = nt_sub(nt_mul(su, cc), nt_mul(cu, ss));   /* cos, sin 2 pi (u - c) */
    o.cb = cb, o.sb = sb, o.u = u;
    const int pk[3] = {(int)s, (int)s, (int)s};
    nt evb = nt_concat(3, (nt[]){w, bp, x}, 1), one = nt_full(NT_F32, 5, (int64_t[]){B, 1, G, G, G}, 1);
    nt reb = nt_concat(2, (nt[]){nt_avg_pool(nt_mul(evb, cb), pk, pk, nullptr), nt_avg_pool(cb, pk, pk, nullptr)}, 1);
    nt imb = nt_concat(2, (nt[]){nt_avg_pool(nt_mul(evb, sb), pk, pk, nullptr), nt_avg_pool(sb, pk, pk, nullptr)}, 1);
    nt mb = nt_concat(2, (nt[]){nt_avg_pool(evb, pk, pk, nullptr), one}, 1), fgp = nt_avg_pool(fg, pk, pk, nullptr);
    nt evk = wconv(feat, "heads.phasor.ev_proj", 12, 1, 1, 1);
    nt rek = nt_avg_pool(nt_mul(evk, cb), pk, pk, nullptr), imk = nt_avg_pool(nt_mul(evk, sb), pk, pk, nullptr);
    const int ak[3] = {(int)(S / 2 / G), (int)(S / 2 / G), (int)(S / 2 / G)};
    nt bg = nt_avg_pool(p96, ak, ak, nullptr);
    nt gg = nt_muls(nt_concat(3, (nt[]){wgrad(bg, 2), wgrad(bg, 3), wgrad(bg, 4)}, 1), (double)G * 192 / (double)S / 24);   /* (turns a voxel at the trained scale, whatever the side and grid) */
    nt magb = nt_sqrt(nt_adds(nt_add(nt_square(reb), nt_square(imb)), 1e-6)), magk = nt_sqrt(nt_adds(nt_add(nt_square(rek), nt_square(imk)), 1e-6));
    nt ib = nt_recip(nt_adds(magb, 0.05)), ik = nt_recip(nt_adds(magk, 0.05));
    nt in = nt_concat(9, (nt[]){nt_mul(reb, ib), nt_mul(imb, ib), magb, nt_mul(rek, ik), nt_mul(imk, ik), magk, mb, gg, fgp}, 1);
    nt h0 = wblock(in, "heads.phasor.e0", 48);
    nt h1 = wblock(nt_avg_pool(h0, (int[]){2, 2, 2}, (int[]){2, 2, 2}, nullptr), "heads.phasor.e1", 96);
    h1 = nt_add(h1, wmean3(h1));
    nt u0 = wblock(nt_concat(2, (nt[]){wup2(h1), h0}, 1), "heads.phasor.u0", 48);
    o.d96 = nt_upsample_linear(wspline(nt_muls(nt_tanh(wconv(u0, "heads.phasor.out_proj", 1, 1, 1, 1)), 0.55)), (int64_t[]){S / 2, S / 2, S / 2}, 0);
    return o;
}
static nt wsm_q(const wsm_trunk *t)   /* the orientation tensor Q [B][5][S^3] */
{
    return wconv(wgn(wconv(t->feat, "heads.Q.0", 32, 3, 1, 0), "heads.Q.1", 1), "heads.Q.3", 5, 1, 1, 1);
}
static int wsm_load(const char *ckpt)   /* tools/wsmextract.py's file, or a .nwc of wsmtrain's, into what the net made so far; 0, or -1 */
{
    const size_t l = strlen(ckpt);
    int hints = 0;
    if (l > 4 && !strcmp(ckpt + l - 4, ".nwc")) return nt_load(ckpt);
    for (int i = 0; i < W_NREG; i++) hints += !strncmp(W_REG[i].name, "hint.", 5);
    const int a = nt_load_pt(ckpt, "teacher", nullptr), b = nt_load_pt(ckpt, "decoder", nullptr);
    if (a < 0 || b < 0 || a + b < W_NREG - hints) return fprintf(stderr, "wsm: %s: %d + %d tensors loaded, the net has %d\n", ckpt, a, b, W_NREG), -1;
    return 0;
}
#endif
