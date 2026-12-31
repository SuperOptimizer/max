/* wsm4net: the winding surface model v4 (huggingface scrollprize/winding_surface_model_v4, its ema_model; ScrollPrize/villa winding_models/wsm/model.py, AtlasV9Model with coarse_pyramid_2x
   and coarse_48_heads, MIT; read there, written anew here) on wsmnet.h's layers. Names are the checkpoint's; tools/wsmunpt.py makes the file (without torch).
   The backbone has 14 blocks and is run twice. Coarse: 192^3 of the scan at twice the voxel, a learned vector added to all tokens; its phase at 24^3 and a step at 48^3 make one field over
   384^3 voxels (8 a cell), which is not brought to a mean of 0 again. Fine: the inner 192^3; the coarse field's part there (24^3) and the fine decoder's steps of at most 2 turns at 24^3 and
   1 at 48^3 (v3: a phase of its own). Then v3's pooled phasor, and a last step of at most .3 turns a voxel. The decoder is twice as wide at 96^3 and 192^3, with dilated blocks at 48^3 and 96^3.
   (decoder.neighbor is not made: v4 was trained without neighbours, and without them it adds 0.) */
#ifndef MAX_WSM4NET_H
#define MAX_WSM4NET_H
#include "wsmnet.h"
static nt w4conv(nt x, const char *pre, int64_t co, int dil, int bias)   /* 3^3, dilated */
{
    nt w = wparam(5, (int64_t[]){co, nt_dim(x, 1), 3, 3, 3}, "%s.weight", pre), y = nt_conv(x, w, nullptr, (int[]){dil, dil, dil}, (int[]){dil, dil, dil}, 1);
    return bias ? nt_add(y, wvec(co, wj(pre, ".bias"), 5)) : y;
}
static nt w4dil(nt x, const char *pre, int d1, int d2, int groups)   /* DilatedResBlock */
{
    const int64_t C = nt_dim(x, 1); W_GROUPS = groups;
    nt y = wgn(w4conv(x, wj(pre, ".c1.0"), C, d1, 0), wj(pre, ".c1.1"), 1);
    y = nt_add(x, wgn(w4conv(y, wj(pre, ".c2.0"), C, d2, 0), wj(pre, ".c2.1"), 1)); W_GROUPS = 0; return y;
}
static nt w4lin(nt x, const char *pre)   /* ResidualPhaseHead */
{
    char q[128]; snprintf(q, sizeof q, "%s.res_block", pre);
    return nt_add(wconv(x, wj(pre, ".linear"), 1, 1, 1, 0), wconv(w4dil(x, q, 1, 2, 8), wj(pre, ".res_out"), 1, 1, 1, 0));
}
static nt w4most(nt x, double m) { return nt_muls(nt_tanh(nt_muls(x, 1 / m)), m); }
static nt w4bottom(nt tok) { return wblock(wblock(wproj(tok, "decoder.tokens_proj", 256), "decoder.bottom1", 256), "decoder.bottom2", 256); }
enum { W4_DEPTH = 14 };
/* the coarse field [B][1][(S/4)^3] over (2 S)^3 voxels, from x2 [B][1][S^3] at twice the voxel, standardised by itself; q: its orientation tensor too, or null */
static nt wsm4_coarse(nt x2, nt *q)
{
    nt sk[4], hh, tok = wsm_tokens(x2, sk, &hh, W4_DEPTH, wparam(3, (int64_t[]){1, 1, W_EMB}, "coarse_scale_embed")), f = w4bottom(tok);
    nt y = wblock(nt_concat(2, (nt[]){wup2(wproj(f, "coarse_48_decoder.proj_24", 96)), wproj(sk[2], "coarse_48_decoder.skip2_proj", 96)}, 1), "coarse_48_decoder.block_48", 96);
    nt p = w4lin(f, "heads.phi_coarse"); p = nt_sub(p, wmean3(p));
    if (q) *q = wconv(wgn(wconv(y, "heads.Q_coarse.0", 96, 3, 1, 0), "heads.Q_coarse.1", 1), "heads.Q_coarse.3", 5, 1, 1, 1);
    return nt_add(wup2(p), w4most(wconv(y, "heads.delta_phi_coarse_48", 1, 1, 1, 0), 1));
}
typedef struct { nt band, phi, cs, coarse, p24, d24, d48, d96, snap; } wsm4_heads;   /* phi [B][1][S^3], plus c (the turns of cs's angle, cos and sin [B][2]) the phase before it was made whole: the phase is phi - c */
/* x: the fine cube, standardised; co: wsm4_coarse's field; at: where the cube begins in it, in cells of 16 voxels, 0 .. S / 16 (S / 32: the middle, as trained at most) */
static wsm4_heads wsm4_net(nt x, nt fg, nt co, const int at[3])
{
    nt sk[4], hh, tok = wsm_tokens(x, sk, &hh, W4_DEPTH, nullptr); wsm_trunk t = {.x = x, .sk = {sk[0], sk[1], sk[2]}, .tok = tok}; wsm4_heads o = {.coarse = co}; const int64_t g = nt_dim(tok, 2);
    t.y24 = w4bottom(tok);
    t.y48 = w4dil(wblock(nt_concat(2, (nt[]){wup2(wproj(t.y24, "decoder.proj_24", 128)), wproj(sk[2], "decoder.skip2_proj", 128)}, 1), "decoder.block_48", 128), "decoder.ctx_48", 1, 2, 8);
    nt a = wblock(nt_concat(2, (nt[]){wup2(wproj(t.y48, "decoder.proj_48", 64)), wproj(sk[1], "decoder.skip1_proj", 64)}, 1), "decoder.block_96", 64);
    nt b = wblock(nt_concat(2, (nt[]){wproj(a, "decoder.y96_ext_proj", 64), wproj(sk[1], "decoder.skip1_ext_proj", 64)}, 1), "decoder.block_96_ext", 64);
    t.y96 = w4dil(nt_concat(2, (nt[]){a, b}, 1), "decoder.ctx_96", 2, 4, 16);
    W_GROUPS = 16; t.feat = wblock(nt_concat(2, (nt[]){wup2(wproj(t.y96, "decoder.proj_96", 64)), wproj(nt_concat(2, (nt[]){sk[0], x}, 1), "decoder.skip0_proj", 64)}, 1), "decoder.block_192", 64); W_GROUPS = 0;
    nt p = co; for (int k = 0; k < 3; k++) p = wsl(p, 2 + k, 2 * at[k], 2 * at[k] + g);
    o.d24 = w4most(w4lin(t.y24, "heads.delta_phi_24"), 2), o.p24 = nt_add(p, o.d24), o.d48 = w4most(w4lin(t.y48, "heads.delta_phi_48"), 1);
    const wsm_heads h = wsm_phasor(&t, fg, wconv(t.feat, "heads.band", 1, 1, 1, 1), wup2(nt_add(wup2(o.p24), o.d48)));
    nt d = wup2(h.d96), cd = nt_cos(nt_muls(d, 2 * M_PI)), sd = nt_sin(nt_muls(d, 2 * M_PI));
    nt in = nt_concat(4, (nt[]){t.feat, nt_sub(nt_mul(h.cb, cd), nt_mul(h.sb, sd)), nt_add(nt_mul(h.sb, cd), nt_mul(h.cb, sd)), nt_sigmoid(h.band)}, 1);
    nt s = nt_silu(w4conv(in, "heads.snap.inp", 16, 1, 1)); static const char *N[4] = {"heads.snap.mid", "heads.snap.far", "heads.snap.extra.0", "heads.snap.extra.1"};
    for (int k = 0; k < 4; k++) s = nt_add(s, nt_silu(w4conv(s, N[k], 16, 2 << k, 1)));
    o.snap = nt_muls(nt_tanh(wconv(s, "heads.snap.out_proj", 1, 1, 1, 1)), .3);
    o.band = h.band, o.cs = h.cs, o.d96 = h.d96, o.phi = nt_add(nt_add(h.u, d), o.snap); return o;
}
#endif
