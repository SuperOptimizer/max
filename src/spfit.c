/* spfit: one smooth invertible map from an ideal spiral onto a scroll, fitted by gradient descent to tiles, normals and a least distance
   between turns (docs/unroll.md; the rule in docs/wsm.md, "One smooth map for all sheets"). Losses and driver after tools/bench/spfit.py.

   PARKED 2026-12-24. The program computes what the PyTorch one does (docs/spfit.md: what was compared, and the misses). The method did not
   hold on PHerc0332: no start passed its rule, and the map drawn onto finished version 2, before any fit, already loses it (docs/unroll.md,
   "The drawing decides"). Not shown: whether a flow lattice finer than 16 voxels could carry such a field; whether a loss that holds the
   tiles' constants to whole numbers plus one phase gives a good fit (the losses here leave them free, and do not tell a good map from a
   bad one); any other scroll. A step is not at the hardware's limit either (docs/spfit.md, "Speed").

     spfit fit RUN EV.npz START STEPS   the fit; run where data/umb/ref.txt (the centre line) is. START: J=S.npy (first drawn onto that polar
                                  field, then let go), P (a plain spiral), C=DENS.npz (the tiles' own
                                  count, tools/bench/spdens.py's; exit 4: stopped by its rule) or M=STATE.pt (the map of
                                  one of spfit.py's states; its optimiser starts anew). RUN.nwck keeps the state: the program stops after SLICE
                                  seconds (exit 3) and goes on from it when run again. At the end RUN-S.npy (the polar field), RUN-doubt.npz
                                  (tile by tile: its middle, points off, constant). Environment, as spfit.py's: LR 1e-4, WN 3 (normals),
                                  WD .02 (stretch), WM 5 (least distance), DMIN 6, INIT 500 steps onto S, SMOOTH 2 cells, BATCH 6, SLICE 480,
                                  EVERY 100, HAND ACW, DR 24, CAP 84, K0 26; NOFIELD=1: no result files
     spfit check REF [LOSS]              the map, losses and gradients against tools/bench/spfit_ref.py's files (NWC_BACKEND=ref: in double precision)

   The map - centre-line shear, a linear part per z, a flow on two lattices integrated by RK4 in two stages, gap widths, the spiral - is
   adapted from ScrollPrize/villa, spiral-fitting/{transforms,flow_fields,gap_parameterization,geom_utils}.py:

   MIT License. Copyright (c) 2024 Vesuvius Challenge
   Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the
   "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish,
   distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to
   the following conditions: The above copyright notice and this permission notice shall be included in all copies or substantial portions
   of the Software. THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
   WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS
   BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
   CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE. */
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <zlib.h>
#include "nt.h"
#define SH(...) (int64_t[]){__VA_ARGS__}
#define TAU 6.283185307179586

static void die(const char *m, const char *a) { fprintf(stderr, "spfit: %s %s\n", m, a); exit(1); }
static double evd(const char *k, double d) { const char *e = getenv(k); return e && *e ? atof(e) : d; }

/* ---- the map ---- */
enum { FL, FH, LIN, GAP, DR, NPAR };   /* parameters: coarse and fine flow, linear part, gap logits, turn width */
static const char *PNAME[NPAR] = {"flow_field.flows.0", "flow_field.flows.1", "linear_logits", "gap_expander_params.logits", "dr_per_winding_logit"};
enum { NSTAGE = 2, NSTEP = 3, COARSE = 6 };
static const double MINGAP = 1, BIAS = 4, LINS = 40, GAPLR = .3, DRS = 12;
static struct {
    double lo[3], hi[3], dr0, gscale;   /* the flow's box (z y x about the centre line); the first turn width; the gaps' softplus scale */
    int64_t cs[3], fs[3], nlin, gz, gn;  /* lattices; the linear part's entries; the gap table [gz][gn] */
    int K, acw;                          /* gaps tabled; the count grows against the clock */
    float *gfirst;                       /* [K + 1]: a turn's first entry in the gap table */
    int um_n; double um_z0, um_dz; float *um;   /* the centre line, smoothed: y x at um_z0 + i um_dz */
    nt p[NPAR];
} M;
static double sp_softplus(double x) { return log1p(exp(-fabs(x))) + fmax(x, 0); }

static void map_init(double za, double zb, double R, const char *ref, double dr0, int cap, int acw)
{
    M.lo[0] = za - 160, M.hi[0] = zb + 160, M.dr0 = dr0, M.acw = acw;
    M.lo[1] = M.lo[2] = -R, M.hi[1] = M.hi[2] = R;
    for (int d = 0; d < 3; d++) M.fs[d] = (int64_t)((M.hi[d] - M.lo[d]) / 16), M.cs[d] = M.fs[d] / COARSE;
    M.nlin = (int64_t)(M.hi[0] - M.lo[0]) / 48, M.gz = (int64_t)((M.hi[0] - M.lo[0]) / 24), M.K = cap - 1;
    M.gfirst = calloc((size_t)M.K + 1, sizeof *M.gfirst);
    for (int k = 0; k < M.K; k++) {
        const float w = (float)(TAU * (k + 1.5)) * (float)dr0 / 24.f + .5f;
        M.gfirst[k + 1] = M.gfirst[k] + (float)(int64_t)w;
    }
    M.gn = (int64_t)M.gfirst[M.K];
    M.gscale = 200 * dr0 / (dr0 - MINGAP) * sp_softplus(BIAS) * (1 + exp(-BIAS));
    /* the centre line: z y x a line, drawn at every 8th z, smoothed (sigma 75 samples, ends repeated) as UmbilicusTransform does */
    FILE *f = fopen(ref, "r");
    if (!f) die("cannot read the centre line", ref);
    double (*u)[3] = nullptr;
    int n = 0;
    char l[256];
    while (fgets(l, sizeof l, f)) {
        double v[3];
        if (sscanf(l, "%lf %lf %lf", v, v + 1, v + 2) == 3) u = realloc(u, (size_t)(n + 1) * sizeof *u), memcpy(u[n++], v, sizeof v);
    }
    fclose(f);
    M.um_z0 = evd("UMZ0", 2700), M.um_dz = 8, M.um_n = (int)ceil((evd("UMZ1", 5500) - M.um_z0) / 8), M.um = malloc((size_t)M.um_n * 2 * sizeof *M.um);
    double *raw = malloc((size_t)M.um_n * 2 * sizeof *raw), w[601], ws = 0;
    for (int i = 0; i < M.um_n; i++) {
        const double z = M.um_z0 + 8 * i;
        int k = 0;
        while (k < n - 2 && u[k + 1][0] < z) k++;
        const double t = fmin(fmax((z - u[k][0]) / (u[k + 1][0] - u[k][0]), 0), 1);
        for (int c = 0; c < 2; c++) raw[2 * i + c] = (float)(u[k][1 + c] + t * (u[k + 1][1 + c] - u[k][1 + c]));
    }
    for (int i = -300; i <= 300; i++) ws += w[i + 300] = exp(-.5 * i * i / 75. / 75.);
    for (int i = 0; i < M.um_n; i++)
        for (int c = 0; c < 2; c++) {
            double s = 0;
            for (int q = -300; q <= 300; q++) {
                const int j = i + q < 0 ? 0 : i + q >= M.um_n ? M.um_n - 1 : i + q;
                s += w[q + 300] * raw[2 * j + c];
            }
            M.um[2 * i + c] = (float)(s / ws);
        }
    free(raw), free(u);
    M.p[FL] = nt_param(PNAME[FL], 5, SH(NSTAGE, 3, M.cs[0], M.cs[1], M.cs[2]));
    M.p[FH] = nt_param(PNAME[FH], 5, SH(NSTAGE, 3, M.fs[0], M.fs[1], M.fs[2]));
    M.p[LIN] = nt_param(PNAME[LIN], 3, SH(M.nlin, 2, 2));
    M.p[GAP] = nt_param(PNAME[GAP], 4, SH(1, 1, M.gz, M.gn));
    M.p[DR] = nt_param(PNAME[DR], 0, nullptr);
    const double q = dr0 - MINGAP;
    nt_param_set(M.p[DR], &(float){(float)((q > 20 ? q : log(expm1(q))) / DRS)});
}

typedef struct { nt z, y, x; } v3;
static nt C(double v) { return nt_const(v); }
static nt I(int64_t v) { return nt_full(NT_I32, 0, nullptr, (double)v); }
static nt lerp(nt a, nt b, nt t) { return nt_add(a, nt_mul(nt_sub(b, a), t)); }
static nt softplus(nt x) { return nt_add(nt_relu(x), nt_log(nt_adds(nt_exp(nt_neg(nt_abs(x))), 1))); }   /* log(1 + e^x) */

/* a step's fields, and the places where the lattices are read: the gradient of all reads of a lattice is one scatter (step_grad) */
enum { MAXREAD = 2 * NSTAGE * NSTEP * 4 };   /* (two calls of the map a step) */
static struct {
    nt field, dr, drd;                        /* coarse + fine flow, [stage][z][y][x][3] flat; the turn width, and without gradient */
    int nr; nt idx[MAXREAD], fr[MAXREAD][3], val[MAXREAD]; int64_t rn[MAXREAD];   /* a read: base index [1][n], fractions [1][n], value [3][n] */
    struct { nt ix, f, fz, by, at; int64_t m; } g[4]; int ng;   /* the gap table's: index [m] (-1: none), fractions, d at / d logit; the value whose gradient it takes */
} S;
static void step_map(void)
{
    const int64_t n = NSTAGE * 3 * M.fs[0] * M.fs[1] * M.fs[2];
    S.nr = S.ng = 0;
    S.field = nt_detach(nt_reshape(nt_permute(nt_add(nt_upsample_linear(M.p[FL], M.fs, 0), M.p[FH]), (int[]){0, 2, 3, 4, 1}), 1, &n));
    S.dr = nt_adds(softplus(nt_muls(M.p[DR], DRS)), MINGAP), S.drd = nt_detach(S.dr);
}
/* a coordinate clipped to 0 .. n - 1: its cell (at most n - 2) and place in it */
static void cell(nt c, int64_t n, nt *i, nt *f)
{
    c = nt_clamp(c, 0, (double)(n - 1));
    nt fl = nt_detach(nt_min(nt_floor(c), C((double)(n - 2))));
    *i = nt_cast(fl, NT_I32), *f = nt_sub(c, fl);
}
static nt trilin(nt fr[3], int q)   /* corner q's weight */
{
    nt w = nullptr;
    for (int d = 0; d < 3; d++) { nt a = q >> (2 - d) & 1 ? fr[d] : nt_sub(C(1), fr[d]); w = w ? nt_mul(w, a) : a; }
    return w;
}
/* the velocity of a stage at p (0 .. 1 over the box), [3][n] */
static nt flow(nt p, int stage)
{
    const int64_t n = nt_dim(p, 1), s = M.fs[0] * M.fs[1] * M.fs[2];
    nt ix[3], fr[3];
    for (int d = 0; d < 3; d++) cell(nt_muls(nt_slice(p, SH(d, 0), SH(d + 1, n)), (double)(M.fs[d] - 1)), M.fs[d], &ix[d], &fr[d]);
    nt base = nt_mul(nt_add(nt_mul(nt_add(nt_mul(ix[0], I(M.fs[1])), ix[1]), I(M.fs[2])), nt_add(ix[2], I(stage * s))), I(3));
    nt comp = nt_reshape(nt_arange(3), 2, SH(3, 1)), v = nullptr;
    for (int q = 0; q < 8; q++) {
        nt g = nt_mul(nt_gather(S.field, nt_add(nt_add(base, comp), I(3 * (((q >> 2) * M.fs[1] + (q >> 1 & 1)) * M.fs[2] + (q & 1))))), trilin(fr, q));
        v = v ? nt_add(v, g) : g;
    }
    const int k = S.nr++;
    S.idx[k] = base, S.val[k] = v, S.rn[k] = n;
    for (int d = 0; d < 3; d++) S.fr[k][d] = nt_detach(fr[d]);
    return v;
}
static nt stack3(nt z, nt y, nt x)
{
    const int64_t n = nt_numel(z);
    return nt_concat(3, (nt[]){nt_reshape(z, 2, SH(1, n)), nt_reshape(y, 2, SH(1, n)), nt_reshape(x, 2, SH(1, n))}, 0);
}
static nt row(nt p, int d) { const int64_t n = nt_dim(p, 1); return nt_reshape(nt_slice(p, SH(d, 0), SH(d + 1, n)), 1, &n); }
static v3 diffeo(v3 p, int inv)
{
    nt q = stack3(nt_muls(nt_adds(p.z, -M.lo[0]), 1 / (M.hi[0] - M.lo[0])), nt_muls(nt_adds(p.y, -M.lo[1]), 1 / (M.hi[1] - M.lo[1])),
                  nt_muls(nt_adds(p.x, -M.lo[2]), 1 / (M.hi[2] - M.lo[2]))), q0 = q;
    const double h = (inv ? -1. : 1.) / NSTEP;
    for (int s = 0; s < NSTAGE; s++)
        for (int i = 0; i < NSTEP; i++) {
            const int st = inv ? NSTAGE - 1 - s : s;
            nt k1 = flow(q, st), k2 = flow(nt_add(q, nt_muls(k1, h / 2)), st), k3 = flow(nt_add(q, nt_muls(k2, h / 2)), st), k4 = flow(nt_add(q, nt_muls(k3, h)), st);
            q = nt_add(q, nt_muls(nt_add(nt_add(k1, nt_muls(nt_add(k2, k3), 2)), k4), h / 6));
        }
    nt d = nt_sub(q, q0);   /* the way moved, added to p: p's own digits are kept */
    return (v3){nt_add(p.z, nt_muls(row(d, 0), M.hi[0] - M.lo[0])), nt_add(p.y, nt_muls(row(d, 1), M.hi[1] - M.lo[1])), nt_add(p.x, nt_muls(row(d, 2), M.hi[2] - M.lo[2]))};
}
static v3 linear(v3 p, int inv)   /* y x times exp(+-L(z)) */
{
    nt i, f, l[4], t = nt_reshape(nt_muls(M.p[LIN], inv ? -LINS : LINS), 1, SH(4 * M.nlin));
    cell(nt_muls(nt_adds(p.z, -M.lo[0]), (double)(M.nlin - 1) / (M.hi[0] - M.lo[0])), M.nlin, &i, &f);
    nt i4 = nt_mul(i, I(4));
    for (int k = 0; k < 4; k++) l[k] = lerp(nt_gather(t, nt_add(i4, I(k))), nt_gather(t, nt_add(i4, I(4 + k))), f);
    nt m = nt_muls(nt_add(l[0], l[3]), .5), hd = nt_muls(nt_sub(l[0], l[3]), .5), s2 = nt_add(nt_square(hd), nt_mul(l[1], l[2])), ch = C(0), sh = C(0);
    /* cosh s and sinh s / s as series in s^2 (of either sign: cos, sin): exact to f32 below |s^2| 4 */
    double c = 1, F[9];
    for (int k = 0; k < 9; k++) F[k] = c, c /= (2 * k + 1) * (2 * k + 2);
    for (int k = 8; k >= 0; k--) ch = nt_adds(nt_mul(ch, s2), F[k]), sh = nt_adds(nt_mul(sh, s2), F[k] / (2 * k + 1));
    nt e = nt_exp(m), a = nt_mul(e, ch), b = nt_mul(e, sh);
    return (v3){p.z, nt_add(nt_mul(nt_add(a, nt_mul(b, hd)), p.y), nt_mul(nt_mul(b, l[1]), p.x)), nt_add(nt_mul(nt_mul(b, l[2]), p.y), nt_mul(nt_sub(a, nt_mul(b, hd)), p.x))};
}
static v3 centre(v3 p, int inv)   /* the shear along the centre line */
{
    nt tb = nt_input(NT_F32, 1, SH(2 * M.um_n), M.um), u = nt_muls(nt_adds(p.z, -M.um_z0), 1 / M.um_dz);
    nt fl = nt_detach(nt_clamp(nt_floor(u), 0, M.um_n - 2)), i = nt_mul(nt_cast(fl, NT_I32), I(2)), f = nt_sub(u, fl), c[2];   /* (past the ends: straight on) */
    for (int k = 0; k < 2; k++) c[k] = lerp(nt_gather(tb, nt_add(i, I(k))), nt_gather(tb, nt_add(i, I(2 + k))), f);
    return inv ? (v3){p.z, nt_sub(p.y, c[0]), nt_sub(p.x, c[1])} : (v3){p.z, nt_add(p.y, c[0]), nt_add(p.x, c[1])};
}
/* the angle of (y, x) in turns, 0 .. 1; and the radius */
static nt turns(nt y, nt x)
{
    nt a = nt_muls(nt_atan2(y, x), 1 / TAU);
    return nt_add(a, nt_detach(nt_where(nt_lt(a, C(0)), C(1), C(0))));
}
static nt radius(v3 p) { return nt_sqrt(nt_adds(nt_add(nt_square(p.y), nt_square(p.x)), 1e-20)); }
/* a place of the gap table: turn's first and last entry a, b (any shape), the angle t (turns) and height z of the same rank. Its logit, scaled,
   and the logit's slopes by t and z */
typedef struct { nt ix, f, fz, v, vt, vz; } gcell;
static gcell gap_cell(nt a, nt b, nt t, nt z)
{
    const double ct = (double)(M.gn - 1) / (double)M.gn, cz = (double)(M.gz - 1) / (M.hi[0] - M.lo[0]);
    gcell c;
    nt i, iz, l[2], tb = nt_detach(nt_reshape(M.p[GAP], 1, SH(M.gz * M.gn)));
    cell(nt_muls(lerp(a, b, t), ct), M.gn, &i, &c.f), cell(nt_muls(nt_adds(z, -M.lo[0]), cz), M.gz, &iz, &c.fz);
    c.ix = nt_add(nt_mul(iz, I(M.gn)), i);
    nt pin = nt_where(nt_eq(i, I(0)), C(0), C(1)), d[2];   /* (entry 0 stays 0: turn 0 meets turn 1) */
    for (int k = 0; k < 2; k++) {
        nt u = nt_mul(nt_gather(tb, nt_add(c.ix, I(k * M.gn))), pin);
        d[k] = nt_sub(nt_gather(tb, nt_add(c.ix, I(k * M.gn + 1))), u), l[k] = nt_add(u, nt_mul(d[k], c.f));
    }
    c.v = nt_muls(lerp(l[0], l[1], c.fz), GAPLR * M.gscale);
    c.vt = nt_muls(nt_mul(lerp(d[0], d[1], c.fz), nt_sub(b, a)), ct * GAPLR * M.gscale), c.vz = nt_muls(nt_sub(l[1], l[0]), cz * GAPLR * M.gscale);
    c.vz = nt_where(nt_lt(z, C(M.lo[0])), C(0), nt_where(nt_gt(z, C(M.hi[0])), C(0), c.vz));   /* (past the table's ends: its last row, no slope) */
    return c;
}
static nt gap_width(nt v, nt dr) { return nt_adds(nt_mul(nt_adds(dr, -MINGAP), nt_muls(softplus(nt_adds(v, BIAS)), 1 / sp_softplus(BIAS))), MINGAP); }
static nt gap_slope(nt v, nt dr) { return nt_mul(nt_muls(nt_adds(dr, -MINGAP), 1 / sp_softplus(BIAS)), nt_sigmoid(nt_adds(v, BIAS))); }
static void gap_read(gcell c, nt by, nt at, int64_t m) { S.g[S.ng].ix = c.ix, S.g[S.ng].f = c.f, S.g[S.ng].fz = c.fz, S.g[S.ng].by = by, S.g[S.ng].at = at, S.g[S.ng++].m = m; }
/* all K gaps on the rays at angles t, heights z, without gradient: [n][K] */
static gcell gap_all(nt t, nt z)
{
    const int64_t n = nt_numel(t), K = M.K;
    return gap_cell(nt_reshape(nt_input(NT_F32, 1, &K, M.gfirst), 2, SH(1, K)), nt_reshape(nt_input(NT_F32, 1, &K, M.gfirst + 1), 2, SH(1, K)),
                    nt_reshape(nt_detach(t), 2, SH(n, 1)), nt_reshape(nt_detach(z), 2, SH(n, 1)));
}
/* turn k's radius on the ray, and the gap outside it. The radius is a sum of k gaps: its value without gradient, and beside it its slopes
   by t, z and the turn width times what is 0 in value (t - detach(t)), so nothing of size points x K is kept for the backward pass */
static void bracket(gcell c, nt width, nt k, nt t, nt z, nt *in, nt *w)
{
    const int64_t n = nt_numel(t), K1 = M.K + 1;
    nt j = nt_reshape(nt_arange(M.K), 2, SH(1, M.K)), ki = nt_cast(k, NT_I32), below = nt_lt(j, nt_reshape(ki, 2, SH(n, 1))), sl = gap_slope(c.v, S.drd);
    nt s = nt_sum(nt_where(below, width, C(0)), 2, 0), st = nt_sum(nt_where(below, nt_mul(sl, c.vt), C(0)), 2, 0), sz = nt_sum(nt_where(below, nt_mul(sl, c.vz), C(0)), 2, 0);
    nt sd = nt_div(nt_sub(s, nt_muls(k, MINGAP)), nt_adds(S.drd, -MINGAP));
    nt sum = nt_add(nt_detach(s), nt_add(nt_mul(nt_detach(st), nt_sub(t, nt_detach(t))), nt_add(nt_mul(nt_detach(sz), nt_sub(z, nt_detach(z))), nt_mul(nt_detach(sd), nt_sub(S.dr, S.drd)))));
    c.ix = nt_where(below, c.ix, I(-1));
    gap_read(c, sum, nt_muls(sl, GAPLR * M.gscale), n * M.K);
    *in = nt_add(nt_mul(S.dr, t), sum);
    nt fst = nt_input(NT_F32, 1, &K1, M.gfirst);
    gcell o = gap_cell(nt_gather(fst, ki), nt_gather(fst, nt_add(ki, I(1))), t, z);
    gap_read(o, o.v, C(GAPLR * M.gscale), n);
    *w = gap_width(o.v, S.dr);
}
static v3 rescale(v3 p, nt r, nt r1)
{
    nt q = nt_div(r1, r);
    return (v3){p.z, nt_mul(p.y, q), nt_mul(p.x, q)};
}
static v3 gap_fwd(v3 p)   /* the even spiral -> the bent */
{
    nt t = turns(p.y, p.x), r = radius(p), k = nt_detach(nt_clamp(nt_floor(nt_div(nt_relu(nt_sub(r, nt_mul(t, S.dr))), S.dr)), 0, M.K - 2)), in, w;
    gcell c = gap_all(t, p.z);
    bracket(c, gap_width(c.v, S.drd), k, t, p.z, &in, &w);
    return rescale(p, r, nt_add(in, nt_mul(w, nt_sub(nt_div(r, S.dr), nt_add(k, t)))));
}
static v3 gap_inv(v3 p, nt *f, nt *a)   /* back; f: the radius over the turn width */
{
    const int64_t n = nt_numel(p.z), K = M.K;
    nt t = turns(p.y, p.x), r = radius(p), in, w;
    gcell c = gap_all(t, p.z);
    nt g = gap_width(c.v, S.drd);
    float *tri = malloc((size_t)(K * K) * sizeof *tri);   /* [j][k] = j < k: a gap table's running sums, turn k's radius */
    for (int64_t j = 0; j < K; j++) for (int64_t k = 0; k < K; k++) tri[j * K + k] = j < k;
    nt R = nt_add(nt_matmul_f32(g, nt_input(NT_F32, 2, SH(K, K), tri)), nt_reshape(nt_detach(nt_mul(S.dr, t)), 2, SH(n, 1)));
    free(tri);
    nt k = nt_detach(nt_clamp(nt_adds(nt_sum(nt_where(nt_lt(R, nt_reshape(nt_detach(r), 2, SH(n, 1))), C(1), C(0)), 2, 0), -1), 0, (double)(K - 2)));
    bracket(c, g, k, t, p.z, &in, &w);
    nt q = nt_add(nt_add(k, t), nt_div(nt_sub(r, in), w));
    if (f) *f = q;
    if (a) *a = t;
    return rescale(p, r, nt_mul(q, S.dr));
}
static v3 flip(v3 p) { return M.acw ? (v3){p.z, p.y, nt_neg(p.x)} : p; }
static v3 to_spiral(v3 p, nt *f, nt *a) { return gap_inv(flip(diffeo(linear(centre(p, 1), 1), 1)), f, a); }
static v3 to_scroll(v3 p) { return centre(linear(diffeo(flip(gap_fwd(p)), 0), 0), 0); }

/* the gradients of loss by parameter. Every read of a lattice gives its value's gradient; one scatter adds them all */
static void step_grad(nt loss, nt g[NPAR])
{
    nt wrt[MAXREAD + 6], o[MAXREAD + 6];
    int n = 0;
    wrt[n++] = M.p[LIN], wrt[n++] = M.p[DR];
    for (int i = 0; i < S.ng; i++) wrt[n++] = S.g[i].by;
    for (int i = 0; i < S.nr; i++) wrt[n++] = S.val[i];
    nt_grad(loss, n, wrt, o);
    g[LIN] = o[0], g[DR] = o[1];
    nt ix[MAXREAD], fr[3][MAXREAD], v[MAXREAD];
    const int64_t s = M.fs[0] * M.fs[1] * M.fs[2];
    for (int i = 0; i < S.nr; i++) {
        ix[i] = S.idx[i], v[i] = o[2 + S.ng + i];
        for (int d = 0; d < 3; d++) fr[d][i] = S.fr[i][d];
    }
    nt b = nt_concat(S.nr, ix, 1), vv = nt_concat(S.nr, v, 1), w = nullptr, off = nullptr;
    const int64_t m = nt_dim(b, 1);
    for (int d = 0; d < 3; d++) {   /* [3][m] and the corner's dz dy dx */
        nt f3 = nt_reshape(nt_concat(S.nr, fr[d], 1), 5, SH(1, m, 1, 1, 1));
        nt bit = nt_eq(nt_reshape(nt_arange(2), 5, SH(1, 1, d == 0 ? 2 : 1, d == 1 ? 2 : 1, d == 2 ? 2 : 1)), I(1)), ww = nt_where(bit, f3, nt_sub(C(1), f3));
        nt oo = nt_where(bit, I(3 * (d == 0 ? M.fs[1] * M.fs[2] : d == 1 ? M.fs[2] : 1)), I(0));
        w = w ? nt_mul(w, ww) : ww, off = off ? nt_add(off, oo) : oo;
    }
    nt idx = nt_add(nt_add(nt_reshape(b, 5, SH(1, m, 1, 1, 1)), nt_reshape(nt_arange(3), 5, SH(3, 1, 1, 1, 1))), off);
    g[FH] = nt_permute(nt_reshape(nt_scatter_add(idx, nt_mul(nt_reshape(vv, 5, SH(3, m, 1, 1, 1)), w), NSTAGE * 3 * s), 5, SH(NSTAGE, M.fs[0], M.fs[1], M.fs[2], 3)), (int[]){0, 4, 1, 2, 3});
    /* the coarse lattice: the fine gradient through the interpolation's transpose */
    nt_grad(nt_sum_all(nt_mul(nt_detach(g[FH]), nt_upsample_linear(M.p[FL], M.fs, 0))), 1, &M.p[FL], &g[FL]);
    nt gi[4], ga[4], gb[4], gv[4];
    for (int i = 0; i < S.ng; i++) {   /* each read [m], or [n][K] with one gradient a ray */
        const int64_t e = S.g[i].m, r = nt_numel(S.g[i].by), sh[2] = {r, e / r};
        gi[i] = nt_reshape(S.g[i].ix, 1, &e), ga[i] = nt_reshape(nt_detach(S.g[i].f), 1, &e);
        gb[i] = nt_reshape(nt_expand(nt_reshape(nt_detach(S.g[i].fz), 2, SH(r, 1)), 2, sh), 1, &e);
        gv[i] = nt_reshape(nt_mul(nt_expand(nt_reshape(o[2 + i], 2, SH(r, 1)), 2, sh), nt_rank(S.g[i].at) ? nt_reshape(S.g[i].at, 2, sh) : S.g[i].at), 1, &e);
    }
    nt I0 = nt_concat(S.ng, gi, 0), A = nt_concat(S.ng, ga, 0), B = nt_concat(S.ng, gb, 0), V = nt_concat(S.ng, gv, 0);
    const int64_t e = nt_numel(I0);
    nt cz = nt_eq(nt_reshape(nt_arange(2), 3, SH(2, 1, 1)), I(1)), cx = nt_eq(nt_reshape(nt_arange(2), 3, SH(1, 2, 1)), I(1));
    A = nt_reshape(A, 3, SH(1, 1, e)), B = nt_reshape(B, 3, SH(1, 1, e)), V = nt_reshape(V, 3, SH(1, 1, e));
    nt i3 = nt_reshape(I0, 3, SH(1, 1, e)), t = nt_scatter_add(nt_where(nt_lt(i3, I(0)), I(-1), nt_add(i3, nt_add(nt_where(cz, I(M.gn), I(0)), nt_where(cx, I(1), I(0))))),
                          nt_mul(V, nt_mul(nt_where(cx, A, nt_sub(C(1), A)), nt_where(cz, B, nt_sub(C(1), B)))), M.gz * M.gn);
    t = nt_reshape(t, 4, SH(1, 1, M.gz, M.gn));
    g[GAP] = nt_mul(t, nt_reshape(nt_where(nt_eq(nt_arange(M.gn), I(0)), C(0), C(1)), 4, SH(1, 1, 1, M.gn)));
}

/* ---- losses ---- */
enum { L_TILES, L_NORMALS, L_START, L_STRETCH, L_LEAST, L_COUNT, NLOSS };
static const char *LNAME[NLOSS] = {"tiles", "normals", "start", "stretch", "least", "count"};
static nt gm(nt r, nt s2) { nt q = nt_square(r); return nt_mean_all(nt_div(q, nt_add(q, s2))); }   /* falls off: r^2 / (r^2 + s^2) */
static nt median(nt r)   /* [n][k] -> [n][1], the lower one; by rank, no gradient */
{
    const int64_t n = nt_dim(r, 0), k = nt_dim(r, 1);
    r = nt_detach(r);
    nt a = nt_reshape(r, 3, SH(n, k, 1)), b = nt_reshape(r, 3, SH(n, 1, k)), i = nt_reshape(nt_arange(k), 3, SH(1, k, 1)), j = nt_reshape(nt_arange(k), 3, SH(1, 1, k));
    nt lt = nt_where(nt_lt(b, a), C(1), nt_where(nt_eq(a, b), nt_where(nt_lt(j, i), C(1), C(0)), C(0)));
    return nt_sum(nt_where(nt_eq(nt_sum(lt, 4, 0), C((double)((k - 1) / 2))), r, C(0)), 2, 1);
}
static nt round_nt(nt x) { return nt_floor(nt_adds(x, .5)); }
/* a tile's points [n k]: the map's count less the tile's own, less its median */
static nt loss_tiles(nt f, nt a, nt w, nt s2, nt *med, nt *res)
{
    const int64_t n = nt_dim(w, 0), k = nt_dim(w, 1);
    f = nt_reshape(f, 2, SH(n, k)), a = nt_reshape(a, 2, SH(n, k));
    nt da = nt_sub(a, nt_slice(a, SH(0, 0), SH(n, 1)));
    da = nt_sub(da, round_nt(nt_detach(da)));
    nt r = nt_sub(nt_sub(f, da), w), c = median(r);
    r = nt_sub(r, c);
    if (med) *med = c;
    if (res) *res = r;
    return gm(r, s2);
}
static nt part(nt x, int64_t a, int64_t b) { return nt_slice(x, &a, &b); }
static nt loss_normals(nt f, int64_t n) { return nt_muls(gm(nt_muls(nt_sub(part(f, n, 2 * n), part(f, 0, n)), 3), C(.25)), evd("WN", 3)); }
static nt loss_start(nt f, nt v)   /* Huber, delta .5 */
{
    nt d = nt_abs(nt_sub(f, v));
    return nt_mean_all(nt_where(nt_lt(d, C(.5)), nt_muls(nt_square(d), .5), nt_muls(nt_adds(d, -.25), .5)));
}
/* pairs of points (all the first ones, then all the second): the map's turns between them against the tiles' own d, as logs; Huber, delta .2 */
static nt loss_count(nt f, nt a, nt d)
{
    const int64_t n = nt_numel(d);
    nt da = nt_sub(part(a, n, 2 * n), part(a, 0, n)), t = nt_sub(nt_sub(part(f, n, 2 * n), part(f, 0, n)), nt_sub(da, round_nt(nt_detach(da))));
    nt e = nt_abs(nt_sub(nt_log(nt_adds(nt_muls(softplus(nt_muls(t, 8)), .125), .02)), nt_log(nt_adds(d, .02))));
    return nt_mean_all(nt_where(nt_lt(e, C(.2)), nt_muls(nt_square(e), 2.5), nt_adds(e, -.1)));
}
static nt in1(int64_t n, const float *d) { return nt_input(NT_F32, 1, &n, d); }
static nt cat4(nt a, nt b, nt c, nt d) { return nt_concat(4, (nt[]){a, b, c, d}, 0); }
/* n places of the spiral (turn kk, angle th, height z): each with a step along the sheet, one up and the turn outside it, on the scroll */
static v3 spread(int64_t n, const float *kk, const float *th, const float *z)
{
    nt h = in1(n, th), s = nt_sin(nt_muls(h, TAU)), c = nt_cos(nt_muls(h, TAU)), t = nt_add(in1(n, kk), h);
    nt Z = in1(n, z), r = nt_mul(t, S.dr), r1 = nt_mul(nt_adds(t, 1), S.dr), y = nt_mul(s, r), x = nt_mul(c, r);
    return to_scroll((v3){cat4(Z, Z, nt_adds(Z, 4), Z), cat4(y, nt_add(y, nt_muls(c, 4)), y, nt_mul(s, r1)), cat4(x, nt_sub(x, nt_muls(s, 4)), x, nt_mul(c, r1))});
}
static void loss_spread(v3 q, nt *stretch, nt *least, nt *width)
{
    const int64_t n = nt_numel(q.z) / 4;
    nt c[3] = {q.z, q.y, q.x}, g1 = C(0), g2 = C(0), g3 = C(0), d2 = C(0);
    for (int k = 0; k < 3; k++) {
        nt o = part(c[k], 0, n), a = nt_muls(nt_sub(part(c[k], n, 2 * n), o), .25), b = nt_muls(nt_sub(part(c[k], 2 * n, 3 * n), o), .25), u = nt_sub(part(c[k], 3 * n, 4 * n), o);
        g1 = nt_add(g1, nt_square(a)), g2 = nt_add(g2, nt_square(b)), g3 = nt_add(g3, nt_mul(a, b)), d2 = nt_add(d2, nt_square(u));
    }
    nt tr = nt_add(g1, g2), dt = nt_sub(nt_mul(g1, g2), nt_square(g3)), d = nt_sqrt(nt_adds(d2, 1e-20));
    *stretch = nt_muls(nt_mean_all(nt_clamp(nt_adds(nt_add(tr, nt_div(nt_adds(tr, 2e-3), nt_adds(nt_add(dt, nt_muls(tr, 1e-3)), 1e-6))), -4), 0, 100)), evd("WD", .02));
    *least = nt_muls(nt_mean_all(nt_square(nt_relu(nt_sub(C(log(evd("DMIN", 6))), nt_log(nt_adds(d, 1e-3)))))), evd("WM", 5));
    if (width) *width = d;
}

/* ---- check ---- */
static float *rd(const char *dir, const char *name, int64_t n)
{
    char p[512];
    snprintf(p, sizeof p, "%s/%s.f32", dir, name);
    FILE *f = fopen(p, "rb");
    float *d = malloc((size_t)n * sizeof *d);
    if (!f || !d || fread(d, sizeof *d, (size_t)n, f) != (size_t)n) die("cannot read", p);
    fclose(f);
    return d;
}
static int BAD;
static double torch32(const char *dir, const char *name)
{
    char p[512], k[64];
    double v, r = 0;
    snprintf(p, sizeof p, "%s/torch32.txt", dir);
    FILE *f = fopen(p, "r");
    while (f && fscanf(f, "%63s %lf", k, &v) == 2) if (!strcmp(k, name)) r = v;
    if (f) fclose(f);
    return r;
}
static void judge(const char *dir, const char *name, const float *a, int64_t n, int kind)   /* kind 0: points, the largest difference; 1: a loss; 2: a gradient, L2 */
{
    char fp[512];
    snprintf(fp, sizeof fp, "%s/%s.f32", dir, name);
    FILE *f = fopen(fp, "rb");
    if (!f) return;   /* (a reference without this line) */
    fclose(f);
    float *b = rd(dir, name, n);
    double mx = 0, d2 = 0, r2 = 0;
    for (int64_t i = 0; i < n; i++) { const double d = (double)a[i] - b[i]; mx = fmax(mx, isnan(d) ? 1e30 : fabs(d)), d2 += isnan(d) ? 1e30 : d * d, r2 += (double)b[i] * b[i]; }
    free(b);
    const char *be = getenv("NWC_BACKEND");
    const int ref = be && !strcmp(be, "ref");
    const double e = kind ? sqrt(d2) / (sqrt(r2) + 1e-300) : mx, t = torch32(dir, name);
    const double lim = ref ? (double[]){1e-3, 1e-5, 1e-3}[kind] : fmax(2 * t, (double[]){1e-2, 1e-5, 1e-3}[kind]);
    if (r2 == 0 && d2 == 0) return;
    BAD += e > lim;
    printf("%-11s %s %.2e  limit %.1e  torch f32 %.2e  %s\n", name, kind ? "rel" : "max", e, lim, t, e > lim ? "OVER" : "ok");
}
static v3 pts(int64_t n, const float *p)   /* [n][3], z y x */
{
    nt t = nt_input(NT_F32, 2, SH(n, 3), p);
    nt c[3];
    for (int d = 0; d < 3; d++) c[d] = nt_reshape(nt_slice(t, SH(0, d), SH(n, d + 1)), 1, &n);
    return (v3){c[0], c[1], c[2]};
}
static int check(const char *dir, const char *only)
{
    map_init(3072 - 64, 5120 + 64, 1800, "data/umb/ref.txt", evd("DR", 24), (int)evd("CAP", 84), 1);
    int64_t pn[NPAR];
    for (int i = 0; i < NPAR; i++) {
        char nm[16];
        snprintf(nm, sizeof nm, "p%d", i);
        float *d = rd(dir, nm, pn[i] = nt_numel(M.p[i]));
        nt_param_set(M.p[i], d), free(d);
    }
    const int64_t NT = 900 * 64, NN = 24000, NS = 60000, NQ = 6000;
    float *tp = rd(dir, "tp", 3 * NT), *tw = rd(dir, "tw", NT), *nn = rd(dir, "nn", 3 * NN), *sp = rd(dir, "sp", 3 * NS), *sv = rd(dir, "sv", NS);
    float *kk = rd(dir, "kk", NQ), *th = rd(dir, "th", NQ), *sz = rd(dir, "sz", NQ), *med = malloc(900 * sizeof *med);
    const int64_t NC = 20000;   /* pairs, in references that have them */
    char cp[600];
    snprintf(cp, sizeof cp, "%s/cx.f32", dir);
    FILE *cf = fopen(cp, "rb");
    float *cx = nullptr, *cd = nullptr;
    if (cf) fclose(cf), cx = rd(dir, "cx", 6 * NC), cd = rd(dir, "cd", NC);
    for (int L = 0; L < NLOSS; L++) {
        if ((only && strcmp(only, LNAME[L])) || (L == L_COUNT && !cx)) continue;
        const int64_t n = L == L_TILES ? NT : L == L_NORMALS ? NN : L == L_START ? NS : L == L_COUNT ? 2 * NC : 4 * NQ;
        float *y = malloc((size_t)(3 * n) * sizeof *y), l, *g[NPAR];
        nt gr[NPAR], ls, f, a;
        char nm[32];
        for (int i = 0; i < NPAR; i++) g[i] = malloc((size_t)pn[i] * sizeof(float));
        nt_step_begin(), step_map();
        v3 q;
        if (L < L_STRETCH || L == L_COUNT) q = to_spiral(pts(n, L == L_TILES ? tp : L == L_NORMALS ? nn : L == L_START ? sp : cx), &f, &a);
        else q = spread(NQ, kk, th, sz);
        if (L == L_TILES) { nt c; ls = loss_tiles(f, a, nt_input(NT_F32, 2, SH(900, 64), tw), C(.64), &c, nullptr); nt_out(c, med); }
        else if (L == L_NORMALS) ls = loss_normals(f, NN / 2);
        else if (L == L_START) ls = loss_start(f, in1(NS, sv));
        else if (L == L_COUNT) ls = loss_count(f, a, in1(NC, cd));
        else { nt a1, b1; loss_spread(q, &a1, &b1, nullptr); ls = L == L_STRETCH ? a1 : b1; }
        nt_out(nt_transpose(stack3(q.z, q.y, q.x), 0, 1), y), nt_out(ls, &l);
        step_grad(ls, gr);
        for (int i = 0; i < NPAR; i++) nt_out(gr[i], g[i]);
        nt_step_end();
        if (L != L_LEAST || only) judge(dir, (const char *[]){"yt", "yn", "ys", "q", "q", "yc"}[L], y, 3 * n, 0);
        if (L == L_TILES) judge(dir, "med", med, 900, 0);
        snprintf(nm, sizeof nm, "L_%s", LNAME[L]), judge(dir, nm, &l, 1, 1);
        for (int i = 0; i < NPAR; i++) snprintf(nm, sizeof nm, "g_%s%d", LNAME[L], i), judge(dir, nm, g[i], pn[i], 2), free(g[i]);
        free(y), fflush(stdout);
    }
    printf("spfit check: %s\n", BAD ? "OVER the limits" : "within the limits");
    return BAD != 0;
}
/* ---- evidence: an .npz of stored .npy members ---- */
typedef struct { void *d; int nd; int64_t sh[8]; char t[8]; } arr;
static uint64_t le(const uint8_t *p, int n) { uint64_t v = 0; for (int i = n; i-- > 0;) v = v << 8 | p[i]; return v; }
static int64_t npy_head(FILE *f, arr *a)   /* reads the header; the elements */
{
    uint8_t h[12];
    if (fread(h, 1, 10, f) != 10 || memcmp(h, "\x93NUMPY", 6)) die("not an .npy", "");
    size_t n = le(h + 8, 2);
    if (h[6] > 1) { if (fread(h + 10, 1, 2, f) != 2) die("a short .npy", ""); n = le(h + 8, 4); }
    char *s = calloc(n + 1, 1), *q;
    if (fread(s, 1, n, f) != n) die("a short .npy", "");
    if (strstr(s, "'fortran_order': True")) die("an .npy in Fortran order", "");
    if (!(q = strstr(s, "'descr': '"))) die("an .npy of a structured type", "");
    sscanf(q + 10, "%7[^']", a->t);
    q = strstr(s, "'shape': (") + 10, a->nd = 0;
    int64_t e = 1;
    while (*q && *q != ')') { char *z; const long long v = strtoll(q, &z, 10); if (z == q) { q++; continue; } if (a->nd == 8) die("an .npy of over 8 axes", ""); e *= a->sh[a->nd++] = v, q = z; }
    free(s);
    return e;
}
static arr npz(const char *path, const char *name)
{
    FILE *f = fopen(path, "rb");
    if (!f) die("cannot read", path);
    fseeko(f, 0, SEEK_END);
    const int64_t end = ftello(f), tn = end < 66000 ? end : 66000;
    uint8_t *t = malloc((size_t)tn), *c = nullptr;
    fseeko(f, end - tn, SEEK_SET);
    if (fread(t, 1, (size_t)tn, f) != (size_t)tn) die("cannot read", path);
    for (int64_t i = tn - 22; i >= 0 && !c; i--) if (le(t + i, 4) == 0x06054b50) c = t + i;
    if (!c) die("not an .npz", path);
    const int nf = (int)le(c + 10, 2);
    const int64_t cs = (int64_t)le(c + 12, 4), co = (int64_t)le(c + 16, 4);
    if (co == 0xffffffff) die("an .npz over 4 GB", path);
    uint8_t *cd = malloc((size_t)cs + 1), *p = cd;
    fseeko(f, co, SEEK_SET);
    if (fread(cd, 1, (size_t)cs, f) != (size_t)cs) die("cannot read", path);
    char want[64];
    const int wl = snprintf(want, sizeof want, "%s.npy", name);
    for (int i = 0; i < nf; i++) {
        const int nl = (int)le(p + 28, 2), xl = (int)le(p + 30, 2), cl = (int)le(p + 32, 2);
        if (nl == wl && !memcmp(p + 46, want, (size_t)wl)) {
            if (le(p + 10, 2)) die("a compressed .npz (np.savez writes a plain one):", path);
            const int64_t at = (int64_t)le(p + 42, 4);
            uint8_t l[30];
            fseeko(f, at, SEEK_SET);
            if (fread(l, 1, 30, f) != 30) die("cannot read", path);
            fseeko(f, at + 30 + (int64_t)le(l + 26, 2) + (int64_t)le(l + 28, 2), SEEK_SET);
            arr a;
            const int64_t n = npy_head(f, &a) * (a.t[2] - '0');
            a.d = malloc((size_t)n + 1);
            if (!a.d || fread(a.d, 1, (size_t)n, f) != (size_t)n) die("cannot read", path);
            fclose(f), free(t), free(cd);
            return a;
        }
        p += 46 + nl + xl + cl;
    }
    die("no such array in the evidence:", name);
    return (arr){0};
}
static void need(const arr *a, const char *name, const char *type) { if (strcmp(a->t, type)) die("an array of another type than spev.py's:", name); }
static void npy_line(char *h, size_t cap, const char *t, int nd, const int64_t *sh)   /* a version 1 header of 128 bytes */
{
    char s[128];
    int n = snprintf(s, sizeof s, "{'descr': '%s', 'fortran_order': False, 'shape': (", t);
    for (int i = 0; i < nd; i++) n += snprintf(s + n, sizeof s - (size_t)n, "%lld,%s", (long long)sh[i], i + 1 < nd ? " " : "");
    n += snprintf(s + n, sizeof s - (size_t)n, "), }");
    memset(h, ' ', cap), memcpy(h, "\x93NUMPY\1\0", 8), h[8] = 118, h[9] = 0, memcpy(h + 10, s, (size_t)n), h[127] = '\n';
}
typedef struct { const char *name, *t; const void *d; int nd; int64_t sh[2]; } wa;
static void w16(FILE *f, unsigned v) { fputc((int)(v & 255), f), fputc((int)(v >> 8 & 255), f); }
static void w32(FILE *f, unsigned long v) { w16(f, (unsigned)(v & 65535)), w16(f, (unsigned)(v >> 16)); }
static void npz_write(const char *path, int n, const wa *a)
{
    FILE *f = fopen(path, "wb");
    if (!f) die("cannot write", path);
    unsigned long at[8], crc[8], sz[8];
    for (int pass = 0; pass < 2; pass++) {
        const long cd = ftell(f);
        for (int i = 0; i < n; i++) {
            char h[128], nm[64];
            const int nl = snprintf(nm, sizeof nm, "%s.npy", a[i].name);
            if (!pass) {
                size_t e = (size_t)(a[i].t[2] - '0');
                for (int d = 0; d < a[i].nd; d++) e *= (size_t)a[i].sh[d];
                npy_line(h, sizeof h, a[i].t, a[i].nd, a[i].sh);
                crc[i] = crc32(crc32(0, (const Bytef *)h, 128), a[i].d, (uInt)e), sz[i] = (unsigned long)e + 128, at[i] = (unsigned long)ftell(f);
                w32(f, 0x04034b50), w16(f, 20), w16(f, 0), w16(f, 0), w32(f, 0x21 << 16), w32(f, crc[i]), w32(f, sz[i]), w32(f, sz[i]), w16(f, (unsigned)nl), w16(f, 0);
                fwrite(nm, 1, (size_t)nl, f), fwrite(h, 1, 128, f), fwrite(a[i].d, 1, e, f);
            } else {
                w32(f, 0x02014b50), w16(f, 20), w16(f, 20), w16(f, 0), w16(f, 0), w32(f, 0x21 << 16), w32(f, crc[i]), w32(f, sz[i]), w32(f, sz[i]), w16(f, (unsigned)nl);
                w16(f, 0), w16(f, 0), w16(f, 0), w16(f, 0), w32(f, 0), w32(f, at[i]), fwrite(nm, 1, (size_t)nl, f);
            }
        }
        if (pass) { const long e = ftell(f); w32(f, 0x06054b50), w16(f, 0), w16(f, 0), w16(f, (unsigned)n), w16(f, (unsigned)n), w32(f, (unsigned long)(e - cd)), w32(f, (unsigned long)cd), w16(f, 0); }
    }
    if (fclose(f)) die("cannot write", path);
}

/* ---- draws: a pure function of step, stream and place, so that a resumed run and spfit_short.py draw the same ---- */
static uint32_t draw(uint64_t step, int stream, uint64_t i)
{
    uint64_t x = ((step * 16 + (uint64_t)stream) << 40) + i + 0x9e3779b97f4a7c15ull;
    x = (x ^ x >> 30) * 0xbf58476d1ce4e5b9ull, x = (x ^ x >> 27) * 0x94d049bb133111ebull;
    return (uint32_t)((x ^ x >> 31) >> 32);
}
static double uni(uint64_t k, int s, uint64_t i) { return (double)(draw(k, s, i) >> 8) * 0x1p-24; }
static int64_t below(uint64_t k, int s, uint64_t i, int64_t n) { return (int64_t)((uint64_t)draw(k, s, i) * (uint64_t)n >> 32); }

/* ---- a fit ---- */
enum { TPT = 64, Z0 = 616, FNZ = 973, FNT = 1024, FNR = 601 };   /* points a tile; the polar field: z = 616 + 8 i, angle, radius 3 k */
static struct {
    float *p, *w, *np, *nv; int64_t nt, k, nn;   /* tiles [nt][k][3], their counts; the CT's normals */
    int *use; int64_t nu; float *c0;             /* the tiles taken; a tile's middle */
    float *x0, *v0; int64_t n0;                  /* points of the start field, SoA, and their counts */
    double (*cl)[3]; int ncl;
    float *pa, *pb, *pd, *pr; int64_t npr;       /* start C: pairs of points on a ray, the tiles' own turns between them, the radius (those of .3 turns and more) */
    double za, zb; int64_t bt;                   /* batch, in 900 tiles */
} E;
static void cline(double z, double c[2])   /* the centre line as drawn, not smoothed */
{
    int k = 0, hi = E.ncl - 2;
    while (k < hi) { const int m = (k + hi + 1) / 2; if (E.cl[m][0] <= z) k = m; else hi = m - 1; }
    const double t = fmin(fmax((z - E.cl[k][0]) / (E.cl[k + 1][0] - E.cl[k][0]), 0), 1);
    for (int d = 0; d < 2; d++) c[d] = E.cl[k][1 + d] + t * (E.cl[k + 1][1 + d] - E.cl[k][1 + d]);
}
static void evidence(const char *path, const char *ref)
{
    FILE *f = fopen(ref, "r");
    char l[256];
    while (f && fgets(l, sizeof l, f)) { double v[3]; if (sscanf(l, "%lf %lf %lf", v, v + 1, v + 2) == 3) E.cl = realloc(E.cl, (size_t)(E.ncl + 1) * sizeof *E.cl), memcpy(E.cl[E.ncl++], v, sizeof v); }
    if (f) fclose(f);
    arr p = npz(path, "p"), w = npz(path, "w"), np = npz(path, "np"), nv = npz(path, "nv");
    need(&p, "p", "<f4"), need(&w, "w", "<f4"), need(&np, "np", "<f4"), need(&nv, "nv", "<f4");
    E.p = p.d, E.w = w.d, E.np = np.d, E.nv = nv.d, E.nt = p.sh[0], E.k = p.sh[1], E.nn = np.sh[0];
    E.use = malloc((size_t)E.nt * sizeof *E.use), E.c0 = malloc((size_t)E.nt * 3 * sizeof *E.c0);
    for (int64_t i = 0; i < E.nt; i++) {
        double s[3] = {0}, c[2];
        for (int64_t j = 0; j < E.k; j++) for (int d = 0; d < 3; d++) s[d] += E.p[(i * E.k + j) * 3 + d];
        for (int d = 0; d < 3; d++) E.c0[3 * i + d] = (float)(s[d] / (double)E.k);
        cline(s[0] / (double)E.k, c);
        const double r = hypot(s[1] / (double)E.k - c[0], s[2] / (double)E.k - c[1]);
        if (r > 160 && r < 1700) E.use[E.nu++] = (int)i;   /* (a tile over the centre line has no one count) */
    }
}
static double HALF, K0;   /* the count's offset: a map mirrored in x turns the angle to 1/2 - angle */
static void start_field(const char *path)   /* 400,000 places of the polar field to draw the map onto */
{
    FILE *f = fopen(path, "rb");
    if (!f) die("cannot read the start field", path);
    arr a;
    npy_head(f, &a), need(&a, path, "<f4");
    if (a.nd != 3 || a.sh[0] != FNZ || a.sh[1] != FNT || a.sh[2] != FNR) die("a start field of another shape:", path);
    const int64_t at = ftello(f), N = 400000, q0 = (int64_t)(E.za - Z0) / 8, q1 = (int64_t)(E.zb - Z0) / 8;
    float *s = malloc((size_t)(FNT * FNR) * sizeof *s);
    int *qz = malloc((size_t)N * sizeof *qz);
    E.x0 = malloc((size_t)N * 3 * sizeof *E.x0), E.v0 = malloc((size_t)N * sizeof *E.v0);
    for (int64_t i = 0; i < N; i++) qz[i] = (int)(q0 + below(1u << 20, 0, (uint64_t)i, q1 - q0));
    for (int64_t q = q0; q < q1; q++) {
        fseeko(f, at + q * FNT * FNR * 4, SEEK_SET);
        if (fread(s, 4, FNT * FNR, f) != FNT * FNR) die("a short start field", path);
        for (int64_t i = 0; i < N; i++) {
            if (qz[i] != q) continue;
            const int64_t t = below(1u << 20, 1, (uint64_t)i, FNT);
            int64_t r = (int64_t)(sqrt(3600 + uni(1u << 20, 2, (uint64_t)i) * (1750. * 1750. - 3600)) / 3);
            r = r < FNR ? r : FNR - 1;
            const float v = s[t * FNR + r];
            if (!isfinite(v)) continue;
            double c[2];
            const double z = Z0 + 8. * (double)q, an = TAU * (double)t / FNT;
            cline(z, c);
            E.x0[E.n0] = (float)z, E.x0[N + E.n0] = (float)(c[0] + 3. * (double)r * sin(an)), E.x0[2 * N + E.n0] = (float)(c[1] + 3. * (double)r * cos(an)), E.v0[E.n0++] = (float)(v + K0 + HALF);
        }
    }
    fclose(f), free(s), free(qz);
    printf("%lld points of the start field\n", (long long)E.n0);
}
/* start C: the map's gaps from the tiles' own turns a voxel, and the pairs the count's loss is on (spfit.py, spdens.py; docs/wsm.md, "One
   planned cure for the plain start") */
enum { DZ = 9, DA = 16, DR_ = 70, DE = 200 };   /* the density's table: z 256, angle 1/16, radius 30; carried outward to DE */
static void blur(double *v, const double sg[3])   /* [DZ][DA][DR_], Gaussian to 4 sigma; ends repeated, the angle a ring */
{
    const int n[3] = {DZ, DA, DR_}, st[3] = {DA * DR_, DR_, 1};
    double *t = malloc(sizeof(double) * DZ * DA * DR_);
    for (int d = 0; d < 3; d++) {
        const int r = (int)(4 * sg[d] + .5);
        double w[64], ws = 0;
        for (int i = -r; i <= r; i++) ws += w[i + r] = exp(-.5 * i * i / sg[d] / sg[d]);
        for (int i = 0; i < DZ * DA * DR_; i++) {
            const int c = i / st[d] % n[d];
            double s = 0;
            for (int q = -r; q <= r; q++) {
                int j = c + q;
                j = d == 1 ? (j % n[d] + n[d]) % n[d] : j < 0 ? 0 : j >= n[d] ? n[d] - 1 : j;
                s += w[q + r] * v[i + (j - c) * st[d]];
            }
            t[i] = s / ws;
        }
        memcpy(v, t, sizeof(double) * DZ * DA * DR_);
    }
    free(t);
}
static double outward(const double *N, double v)   /* the radius (voxels) by which the table's running count reaches v */
{
    if (v <= N[0]) return 0;
    if (v >= N[DE]) return 30. * DE;
    int a = 0, b = DE;
    while (b - a > 1) { const int m = (a + b) / 2; if (N[m] <= v) a = m; else b = m; }
    return 30 * (a + (v - N[a]) / (N[a + 1] - N[a]));
}
static float *count_start(const char *path)   /* reads the pairs; the gap table's logits [gz][gn] */
{
    enum { NC = DZ * DA * DR_ };
    arr a = npz(path, "a"), b = npz(path, "b"), d = npz(path, "d"), r = npz(path, "r");
    need(&a, "a", "<f4"), need(&b, "b", "<f4"), need(&d, "d", "<f4"), need(&r, "r", "<f4");
    const float *A = a.d, *B = b.d, *D = d.d, *R = r.d;
    double *sm = calloc(NC, 8), *ct = calloc(NC, 8), *q = malloc(NC * 8), *u = malloc(NC * 8), *w = malloc(NC * 8);
    for (int64_t i = 0; i < d.sh[0]; i++) {
        double m[3], c[2];
        for (int k = 0; k < 3; k++) m[k] = (A[3 * i + k] + B[3 * i + k]) / 2;
        cline(m[0], c);
        double an = atan2(m[1] - c[0], m[2] - c[1]) / TAU;
        an -= floor(an);
        const int z = (int)fmin(fmax(floor((m[0] - E.za) / 256), 0), DZ - 1), t = (int)(an * DA) % DA, j = (int)fmin((double)R[i] / 30, DR_ - 1);
        sm[(z * DA + t) * DR_ + j] += D[i] / 36, ct[(z * DA + t) * DR_ + j] += 1;
    }
    static const double SG[3][3] = {{.7, .7, 1}, {2, 2, 2}, {4, 4, 4}};
    for (int k = 0; k < 3; k++) {
        memcpy(u, sm, NC * 8), memcpy(w, ct, NC * 8), blur(u, SG[k]), blur(w, SG[k]);
        for (int i = 0; i < NC; i++) if (k == 0) q[i] = w[i] > 15 ? u[i] / w[i] : NAN; else if (isnan(q[i]) && w[i] > 1) q[i] = u[i] / w[i];
    }
    double (*N)[DA][DE + 1] = calloc(DZ, sizeof *N);
    for (int z = 0; z < DZ; z++) for (int t = 0; t < DA; t++) {
        double *v = q + (z * DA + t) * DR_;
        for (int i = 1; i < DR_; i++) if (isnan(v[i])) v[i] = v[i - 1];
        for (int i = DR_ - 1; i-- > 0;) if (isnan(v[i])) v[i] = v[i + 1];
        if (isnan(v[0])) die("no pairs near an angle and height:", path);
        for (int i = 0; i < DE; i++) N[z][t][i + 1] = N[z][t][i] + 30 * v[i < DR_ ? i : DR_ - 1];
    }
    float *lg = malloc((size_t)(M.gz * M.gn) * sizeof *lg);
    double *gap = malloc((size_t)(M.gz * M.gn) * sizeof *gap);
    for (int64_t zi = 0; zi < M.gz; zi++) {
        const double zq = fmin(fmax((-160 + (double)zi / (double)(M.gz - 1) * (E.zb - E.za + 320)) / 256 - .5, 0), DZ - 1);
        const int z0 = (int)zq < DZ - 2 ? (int)zq : DZ - 2;
        double L[DA][DE + 1], n[DE + 1];
        for (int t = 0; t < DA; t++) for (int i = 0; i <= DE; i++) L[t][i] = N[z0][t][i] * (1 - zq + z0) + N[z0 + 1][t][i] * (zq - z0);
        int j = 0;
        for (int64_t g = 0; g < M.gn; g++) {
            const double c = (double)g * (double)M.gfirst[M.K] / (double)(M.gn - 1);
            while (j < M.K - 1 && M.gfirst[j + 1] <= c) j++;
            const double tn = (c - M.gfirst[j]) / (M.gfirst[j + 1] - M.gfirst[j]);
            double az = M.acw ? .5 - tn : tn;
            az = (az - floor(az)) * DA - .5;
            const double a0 = floor(az), aw = az - a0;
            const int t0 = ((int)a0 + DA) % DA, t1 = (t0 + 1) % DA;
            for (int i = 0; i <= DE; i++) n[i] = L[t0][i] * (1 - aw) + L[t1][i] * aw;
            const double h0 = outward(n, j + tn), h1 = outward(n, j + tn + 1), w1 = j ? h1 - h0 : h1 - M.dr0 * tn;
            const double v = (fmax(w1, 1.5) - MINGAP) / (M.dr0 - MINGAP) * sp_softplus(BIAS);
            gap[zi * M.gn + g] = w1, lg[zi * M.gn + g] = (float)(((v > 20 ? v : log(expm1(v))) - BIAS) / M.gscale / GAPLR);
        }
    }
    if (getenv("GAPS")) { FILE *o = fopen(getenv("GAPS"), "wb"); if (o) fwrite(lg, 4, (size_t)(M.gz * M.gn), o), fclose(o); }   /* (for a check) */
    const int64_t m = d.sh[0];
    E.pa = malloc((size_t)m * 12), E.pb = malloc((size_t)m * 12), E.pd = malloc((size_t)m * 4), E.pr = malloc((size_t)m * 4), E.npr = 0;
    for (int64_t i = 0; i < m; i++) if (D[i] >= .3f) memcpy(E.pa + 3 * E.npr, A + 3 * i, 12), memcpy(E.pb + 3 * E.npr, B + 3 * i, 12), E.pd[E.npr] = D[i], E.pr[E.npr++] = R[i];
    printf("start with the tiles' count: %lld pairs\n", (long long)E.npr);
    free(sm), free(ct), free(q), free(u), free(w), free(N), free(gap), free(a.d), free(b.d), free(d.d), free(r.d);
    return lg;
}
typedef struct { float *x, *w, *kk, *th, *sz, *pd; int64_t k; int ini; } batch;   /* x: SoA z y x of the start's or the tiles' points, then of the normals', then of start C's pairs */
/* the draws 0 .. n - 1 in the order of their places on the fine lattice (Morton, z y x): neighbours read and add to the same cells, where
   drawn order goes to 190 MB at random. The losses are means: the order changes nothing in them */
static uint32_t spread3(uint32_t v) { v &= 1023; v = (v | v << 16) & 0x30000ff; v = (v | v << 8) & 0x300f00f; v = (v | v << 4) & 0x30c30c3; return (v | v << 2) & 0x9249249; }
static uint64_t place(double z, double y, double x, int64_t i)
{
    const double q[3] = {z, y, x};
    uint32_t k = 0;
    for (int d = 0; d < 3; d++) k = k << 1 | spread3((uint32_t)fmin(fmax((q[d] - M.lo[d]) / 16, 0), 1023));
    return (uint64_t)k << 32 | (uint64_t)i;
}
static void in_order(uint64_t *a, uint64_t *t, int64_t n)   /* by the upper half; 30 bits, three passes */
{
    for (int sh = 32; sh < 62; sh += 10) {
        int64_t c[1025] = {0};
        for (int64_t i = 0; i < n; i++) c[(a[i] >> sh & 1023) + 1]++;
        for (int k = 0; k < 1024; k++) c[k + 1] += c[k];
        for (int64_t i = 0; i < n; i++) t[c[a[i] >> sh & 1023]++] = a[i];
        memcpy(a, t, (size_t)n * sizeof *a);
    }
}
static void make_batch(batch *b)
{
    const uint64_t k = (uint64_t)b->k;
    const int64_t nt = 900 * E.bt, na = b->ini ? 60000 * E.bt : nt * TPT, nn = 12000 * E.bt, nq = 6000 * E.bt, nc = E.npr ? 20000 * E.bt : 0, n = na + 2 * nn + 2 * nc;
    float *x[3] = {b->x, b->x + n, b->x + 2 * n};
    uint64_t *o = malloc((size_t)n * 16), *tmp = o + n;
    if (!o) die("out of memory", "");
    const double c1 = M.um[M.um_n / 2 * 2], c2 = M.um[M.um_n / 2 * 2 + 1];   /* (the box is about the centre line; for an order its middle will do) */
    if (b->ini) {
        for (int64_t i = 0; i < na; i++) { const int64_t j = below(k, 0, (uint64_t)i, E.n0); o[i] = place(E.x0[j], E.x0[400000 + j] - c1, E.x0[800000 + j] - c2, j); }
        in_order(o, tmp, na);
        for (int64_t i = 0; i < na; i++) { const int64_t j = (int64_t)(uint32_t)o[i]; for (int d = 0; d < 3; d++) x[d][i] = E.x0[d * 400000 + j]; b->w[i] = E.v0[j]; }
    } else {
        for (int64_t i = 0; i < nt; i++) { const int t = E.use[below(k, 0, (uint64_t)i, E.nu)]; o[i] = place(E.c0[3 * t], E.c0[3 * t + 1] - c1, E.c0[3 * t + 2] - c2, i); }
        in_order(o, tmp, nt);
        for (int64_t i = 0; i < nt; i++) {
            const int64_t u = (int64_t)(uint32_t)o[i], t = E.use[below(k, 0, (uint64_t)u, E.nu)];   /* (draw u's tile and points) */
            for (int64_t j = i * TPT; j < (i + 1) * TPT; j++) { const int64_t q = t * E.k + below(k, 1, (uint64_t)(u * TPT + j - i * TPT), E.k); for (int d = 0; d < 3; d++) x[d][j] = E.p[3 * q + d]; b->w[j] = E.w[q]; }
        }
    }
    for (int64_t i = 0; i < nn; i++) { const float *q = E.np + 3 * below(k, 2, (uint64_t)i, E.nn); o[i] = place(q[0], q[1] - c1, q[2] - c2, i); }
    in_order(o, tmp, nn);
    for (int64_t i = 0; i < nn; i++) {   /* 4 voxels either way along a tangent of any direction */
        const uint64_t u = (uint32_t)o[i];
        const int64_t j = below(k, 2, u, E.nn);
        const float *v = E.nv + 3 * j;
        const double an = TAU * uni(k, 3, u), av[3] = {fabs(v[0]), fabs(v[1]), fabs(v[2])};
        const int q = av[0] <= av[1] && av[0] <= av[2] ? 0 : av[1] <= av[2] ? 1 : 2;
        double e[3] = {0}, a[3], c[3];
        e[q] = 1;
        for (int d = 0; d < 3; d++) a[d] = v[(d + 1) % 3] * e[(d + 2) % 3] - v[(d + 2) % 3] * e[(d + 1) % 3];
        const double l = 1 / sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
        for (int d = 0; d < 3; d++) a[d] *= l;
        for (int d = 0; d < 3; d++) c[d] = v[(d + 1) % 3] * a[(d + 2) % 3] - v[(d + 2) % 3] * a[(d + 1) % 3];
        const double cs = 4 * cos(an), sn = 4 * sin(an);
        for (int d = 0; d < 3; d++) { const double s = cs * a[d] + sn * c[d]; x[d][na + i] = (float)(E.np[3 * j + d] - s), x[d][na + nn + i] = (float)(E.np[3 * j + d] + s); }
    }
    for (int64_t i = 0; i < nq; i++) {
        const double r = (floor(sqrt(uni(k, 4, (uint64_t)i) * (62. * 62. - 9) + 9)) + uni(k, 5, (uint64_t)i)) * M.dr0, an = TAU * uni(k, 5, (uint64_t)i);
        o[i] = place(E.za + uni(k, 6, (uint64_t)i) * (E.zb - E.za), r * sin(an), r * cos(an), i);
    }
    in_order(o, tmp, nq);
    for (int64_t i = 0; i < nq; i++) {
        const uint64_t u = (uint32_t)o[i];
        b->kk[i] = (float)floor(sqrt(uni(k, 4, u) * (62. * 62. - 9) + 9)), b->th[i] = (float)uni(k, 5, u), b->sz[i] = (float)(E.za + uni(k, 6, u) * (E.zb - E.za));
    }
    for (int64_t i = 0; i < nc; i++) { const float *q = E.pa + 3 * below(k, 7, (uint64_t)i, E.npr); o[i] = place(q[0], q[1] - c1, q[2] - c2, i); }
    in_order(o, tmp, nc);
    for (int64_t i = 0; i < nc; i++) {
        const int64_t j = below(k, 7, (uint32_t)o[i], E.npr), at = na + 2 * nn + i;
        for (int d = 0; d < 3; d++) x[d][at] = E.pa[3 * j + d], x[d][at + nc] = E.pb[3 * j + d];
        b->pd[i] = E.pd[j];
    }
    free(o);
}
static void batch_alloc(batch *b)
{
    const int64_t n = (60000 + 24000 + (E.npr ? 40000 : 0)) * E.bt, nq = 6000 * E.bt;
    b->x = nt_host_alloc((size_t)n * 12), b->w = nt_host_alloc((size_t)n * 4), b->kk = malloc((size_t)nq * 4), b->th = malloc((size_t)nq * 4), b->sz = malloc((size_t)nq * 4), b->pd = malloc((size_t)(20000 * E.bt) * 4);
}
static void *maker(void *b) { make_batch(b); return nullptr; }

/* the flow's optimiser: the gradient smoothed over SMOOTH cells, one step size a lattice (its cells are met too rarely for Adam's own
   size a cell). m, and the running mean square of the cells that have a gradient, in states */
static nt OM[2], OV[2], KS;   /* KS: start C, 1 + the step its count settled at (0: not yet) */
static nt_opt AO;
static nt sc(double v) { return nt_input(NT_F32, 0, nullptr, &(float){(float)v}); }   /* a number that changes from step to step */
static nt smooth(nt g, double sg)
{
    int64_t s[5];
    for (int d = 0; d < 5; d++) s[d] = nt_dim(g, d);
    const int r = (int)(2.5 * sg + 1);
    float w[64];
    double ws = 0;
    for (int i = -r; i <= r; i++) ws += exp(-.5 * i * i / sg / sg);
    for (int i = -r; i <= r; i++) w[i + r] = (float)(exp(-.5 * i * i / sg / sg) / ws);
    nt x = g;
    for (int d = 2; d < 5; d++) {   /* (a sum of the lattice shifted, zeroes past its ends: one map; as a convolution its kernel is a matmul's, 8 times slower) */
        int64_t lo[5] = {0}, hi[5] = {0}, from[5] = {0}, to[5];
        for (int i = 0; i < 5; i++) to[i] = s[i];
        lo[d] = hi[d] = r;
        nt p = nt_pad(x, lo, hi), y = nullptr;
        for (int i = 0; i <= 2 * r; i++) {
            from[d] = i, to[d] = i + s[d];
            nt q = nt_muls(nt_slice(p, from, to), w[i]);
            y = y ? nt_add(y, q) : q;
        }
        x = y;
    }
    return x;
}
static nt clean(nt g) { return nt_where(nt_lt(nt_abs(g), C(1e30)), g, C(0)); }
static void opt_step(nt g[NPAR], double lr, double fine, int64_t n)   /* fine: a factor on the fine lattice's step (0: it stays) */
{
    const double sm = evd("SMOOTH", 2);
    for (int i = 0; i < 2; i++) {
        nt a = clean(g[i]);
        if (sm > 0) a = smooth(a, i ? sm : fmax(sm / 6, .6));
        nt ms = nt_div(nt_sum_all(nt_square(a)), nt_max(nt_sum_all(nt_where(nt_eq(a, C(0)), C(0), C(1))), C(1)));
        nt v = nt_add(nt_muls(OV[i], .95), nt_muls(ms, .05)), m = nt_add(nt_muls(OM[i], .9), nt_muls(a, .1));
        nt_assign(OV[i], v), nt_assign(OM[i], m);
        nt st = nt_div(sc((i ? fine * evd("FHI", 1) : evd("FLO", 1)) * lr / (1 - pow(.9, (double)n))), nt_adds(nt_sqrt(nt_mul(v, sc(1 / (1 - pow(.95, (double)n))))), 1e-20));
        nt_assign(M.p[i], nt_sub(M.p[i], nt_mul(m, st)));
    }
    AO.lr = lr;
    nt_opt_step(&AO, (nt[]){clean(g[LIN]), clean(g[GAP]), clean(g[DR])});
}
static void opt_init(void)
{
    nt_opt_init(&AO, NT_ADAMW, 3, (nt[]){M.p[LIN], M.p[GAP], M.p[DR]});
    AO.beta1 = .9, AO.beta2 = .99, AO.eps = 1e-8, AO.wd = 0;
    OM[0] = nt_state("flow.m.0", 5, SH(NSTAGE, 3, M.cs[0], M.cs[1], M.cs[2])), OM[1] = nt_state("flow.m.1", 5, SH(NSTAGE, 3, M.fs[0], M.fs[1], M.fs[2]));
    OV[0] = nt_state("flow.v.0", 0, nullptr), OV[1] = nt_state("flow.v.1", 0, nullptr);
    if (E.npr) KS = nt_state("count.settled", 0, nullptr);
}
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec; }
static int cmpf(const void *a, const void *b) { const float x = *(const float *)a, y = *(const float *)b; return (x > y) - (x < y); }
typedef struct { float l[5], off, dr, *d; } shown;

static void step(const batch *b, double lr, double fine, double width, double wcount, shown *o)
{
    const int64_t nt_ = 900 * E.bt, na = b->ini ? 60000 * E.bt : nt_ * TPT, nn = 12000 * E.bt, nq = 6000 * E.bt, nc = E.npr ? 20000 * E.bt : 0, n = na + 2 * nn + 2 * nc;
    nt_step_begin(), step_map();
    nt f, a, l[5], d, g[NPAR], r;
    nt x = nt_input_ref(NT_F32, 2, SH(3, n), b->x), w = nt_input_ref(NT_F32, 1, &na, b->w);
    to_spiral((v3){row(x, 0), row(x, 1), row(x, 2)}, &f, &a);
    if (b->ini) l[0] = loss_start(part(f, 0, na), w);
    else {
        l[0] = loss_tiles(part(f, 0, na), part(a, 0, na), nt_reshape(w, 2, SH(nt_, TPT)), sc(width * width), nullptr, &r);
        nt_out(nt_mean_all(nt_where(nt_gt(nt_abs(r), C(.5)), C(1), C(0))), &o->off);
    }
    l[1] = nt_muls(loss_normals(part(f, na, na + 2 * nn), nn), b->ini ? .1 : 1);
    if (nc) l[4] = nt_mul(loss_count(part(f, na + 2 * nn, n), part(a, na + 2 * nn, n), in1(nc, b->pd)), sc(wcount)), nt_out(l[4], &o->l[4]);
    loss_spread(spread(nq, b->kk, b->th, b->sz), &l[2], &l[3], &d);
    for (int i = 0; i < 4; i++) nt_out(l[i], &o->l[i]);
    nt_out(d, o->d), nt_out(S.dr, &o->dr);
    nt all = nt_add(nt_add(l[0], l[1]), nt_add(l[2], l[3]));
    step_grad(nc ? nt_add(all, l[4]) : all, g);
    opt_step(g, lr, fine, b->k + 1);
    nt_step_end_async();
}
/* the map at n points (z y x, SoA), no gradient: the count f, the angle, the spiral's z */
static void eval_map(int64_t n, const float *x, float *f, float *a, float *z)
{
    nt_step_begin(), step_map();
    nt t = nt_input(NT_F32, 2, SH(3, n), x), F, A;
    v3 q = to_spiral((v3){row(t, 0), row(t, 1), row(t, 2)}, &F, &A);
    nt_out(F, f);
    if (a) nt_out(A, a);
    if (z) nt_out(q.z, z);
    nt_step_end();
}
static char *cat(const char *a, const char *b) { char *s = malloc(strlen(a) + strlen(b) + 1); return strcat(strcpy(s, a), b); }
static void tiles_off(float *off, float *cc)   /* every tile's points over half a turn off, and its constant */
{
    enum { CH = 1024 };
    const int64_t K = E.k, B = CH * K;
    float *x = malloc((size_t)B * 12), *f = malloc((size_t)B * 4), *a = malloc((size_t)B * 4), *r = malloc((size_t)K * 4), *rs = malloc((size_t)K * 4);
    for (int64_t i0 = 0; i0 < E.nt; i0 += CH) {
        for (int64_t i = 0; i < CH; i++) { const int64_t t = i0 + i < E.nt ? i0 + i : E.nt - 1; for (int64_t j = 0; j < K; j++) for (int d = 0; d < 3; d++) x[d * B + i * K + j] = E.p[3 * (t * K + j) + d]; }
        eval_map(B, x, f, a, nullptr);
        for (int64_t i = 0; i < CH && i0 + i < E.nt; i++) {
            const float *A = a + i * K, *F = f + i * K, *W = E.w + (i0 + i) * K;
            for (int64_t j = 0; j < K; j++) { double da = A[j] - A[0]; da -= rint(da); rs[j] = r[j] = (float)(F[j] - da - W[j]); }
            qsort(rs, (size_t)K, 4, cmpf);
            const float c = rs[(K - 1) / 2];
            int bad = 0;
            for (int64_t j = 0; j < K; j++) bad += fabsf(r[j] - c) > .5f;
            off[i0 + i] = (float)bad / (float)K, cc[i0 + i] = c - (A[0] > .5f ? A[0] - 1 : A[0]);   /* (spfit.py measures the angle from -1/2 to 1/2) */
        }
    }
    free(x), free(f), free(a), free(r), free(rs);
}
static void turns_over(double c[4])   /* start C: the map's turns over the tiles' on 200,000 pairs: in all, at radii under 600, to 1000, over */
{
    enum { N = 200000 };
    float *x = malloc(N * 24), *f = malloc(N * 8), *a = malloc(N * 8);
    double t[4] = {0}, d[4] = {0};
    for (int64_t i = 0; i < N; i++) { const int64_t j = below(1u << 21, 0, (uint64_t)i, E.npr); for (int k = 0; k < 3; k++) x[k * 2 * N + i] = E.pa[3 * j + k], x[k * 2 * N + N + i] = E.pb[3 * j + k]; }
    eval_map(2 * N, x, f, a, nullptr);
    for (int64_t i = 0; i < N; i++) {
        const int64_t j = below(1u << 21, 0, (uint64_t)i, E.npr);
        const int q = E.pr[j] < 600 ? 1 : E.pr[j] < 1000 ? 2 : 3;
        double da = a[N + i] - a[i];
        da = f[N + i] - f[i] - (da - rint(da));
        t[0] += da, t[q] += da, d[0] += E.pd[j], d[q] += E.pd[j];
    }
    for (int q = 0; q < 4; q++) c[q] = t[q] / d[q];
    free(x), free(f), free(a);
}
static void results(const char *run)
{
    enum { CH = 1024 };
    const int64_t K = E.k, B = CH * K;
    float *x = malloc((size_t)B * 12), *f = malloc((size_t)B * 4), *z = malloc((size_t)B * 4), *off = calloc((size_t)E.nt, 4), *cc = calloc((size_t)E.nt, 4);
    tiles_off(off, cc);
    double sn = 0, cs = 0, so = 0, st = 0;
    for (int64_t i = 0; i < E.nu; i++) { const int t = E.use[i]; sn += sin(TAU * cc[t]), cs += cos(TAU * cc[t]), so += off[t], st += off[t] > .1f; }
    const double ph = atan2(sn, cs) / TAU;
    int64_t nz = E.nn < 200000 ? E.nn : 200000;
    nz = nz < B ? nz : B;
    for (int64_t i = 0; i < B; i++) for (int d = 0; d < 3; d++) x[d * B + i] = E.np[3 * (i < nz ? i : 0) + d];
    eval_map(B, x, f, nullptr, z);
    for (int64_t i = 0; i < nz; i++) z[i] = fabsf(z[i] - x[i]);
    qsort(z, (size_t)nz, 4, cmpf);
    printf("tile points off %.4f; tiles over a tenth off %.3f; common phase %+.3f; moved in z p50 95 max %.1f %.1f %.1f voxels\n", so / (double)E.nu, st / (double)E.nu, ph, z[nz / 2], z[nz * 95 / 100], z[nz - 1]);
    int64_t *u = malloc((size_t)E.nu * 8);
    for (int64_t i = 0; i < E.nu; i++) u[i] = E.use[i];
    arr kk = npz(getenv("SPFIT_EV"), "k");
    npz_write(cat(run, "-doubt.npz"), 5, (wa[]){{"c", "<f4", E.c0, 2, {E.nt, 3}}, {"off", "<f4", off, 1, {E.nt}}, {"k", kk.t, kk.d, 1, {E.nt}}, {"use", "<i8", u, 1, {E.nu}}, {"const", "<f4", cc, 1, {E.nt}}});
    if (getenv("NOPOLAR")) return;
    /* the polar field, start fields' convention; NaN outside the slab */
    char h[128], *pn = cat(run, "-S.npy");
    npy_line(h, sizeof h, "<f4", 3, SH(FNZ, FNT, FNR));
    FILE *o = fopen(pn, "wb");
    if (!o) die("cannot write", pn);
    fwrite(h, 1, 128, o);
    enum { SL = FNT * FNR };
    float *g = malloc(SL * 4), *y = malloc(SL * 12);
    const int64_t q0 = (int64_t)(E.za + 64 - Z0) / 8, q1 = (int64_t)(E.zb - 64 - Z0) / 8;
    for (int64_t q = 0; q < FNZ; q++) {
        if (q < q0 || q >= q1) for (int i = 0; i < SL; i++) g[i] = NAN;
        else {
            const double zz = Z0 + 8. * (double)q;
            double c[2];
            cline(zz, c);
            for (int i = 0; i < SL; i++) { const double t = TAU * (i / FNR) / FNT, rr = 3. * (i % FNR); y[i] = (float)zz, y[SL + i] = (float)(c[0] + rr * sin(t)), y[2 * SL + i] = (float)(c[1] + rr * cos(t)); }
            eval_map(SL, y, g, nullptr, nullptr);
            for (int i = 0; i < SL; i++) g[i] -= (float)(K0 + HALF + ph);
        }
        if (fwrite(g, 4, SL, o) != SL) die("cannot write", pn);
    }
    if (fclose(o)) die("cannot write", pn);
    printf("SPFITDONE\n");
}
static int fit(const char *run, const char *ev, const char *start, int64_t steps)
{
    const double t00 = now();
    E.za = 3072 - 64, E.zb = 5120 + 64, E.bt = (int64_t)evd("BATCH", 6), K0 = evd("K0", 26);
    const char *hand = getenv("HAND"), *ref = "data/umb/ref.txt";
    const int acw = !(hand && !strcmp(hand, "CW"));
    HALF = acw ? .5 : 0;
    setenv("SPFIT_EV", ev, 1);
    const int cu = start[0] == 'C';
    map_init(E.za, E.zb, 1800, ref, evd("DR", cu ? 20 : 24), (int)evd("CAP", cu ? 110 : 84), acw), evidence(ev, ref);
    float *lg = cu ? count_start(start + 2) : nullptr;
    opt_init();
    const int64_t ni = start[0] == 'J' ? (int64_t)evd("INIT", 500) : 0, every = (int64_t)evd("EVERY", 100), stop = (int64_t)evd("STOP", 0);
    const double LR = evd("LR", 1e-4), slice = evd("SLICE", 480);
    int64_t k = 0, ks = -1, tot = cu ? INT64_MAX : ni + steps;
    const char *far = nullptr;
    char *ck = cat(run, ".nwck"), *tmp = cat(run, ".nwck.new");
    FILE *f = fopen(ck, "rb");
    if (f) { fclose(f); if (nt_load_opt(ck, &AO)) die("cannot read", ck); k = AO.t; }
    else if (start[0] == 'M' && nt_load_pt(start + 2, "m", nullptr) != NPAR) die("not a state of spfit.py's:", start + 2);
    else if (cu) nt_param_set(M.p[GAP], lg);
    free(lg);
    if (cu) {
        float v;
        double c[4];
        nt_param_get(KS, &v), ks = (int64_t)v - 1, tot = ks >= 0 ? ks + steps : tot;
        turns_over(c), printf("turns over the tiles', all, r < 600, - 1000, over: %.4f %.4f %.4f %.4f | settled at %lld\n", c[0], c[1], c[2], c[3], (long long)ks);
    }
    if (k < ni) start_field(start + 2);
    printf("%lld tiles of %lld (not over the centre line), %lld normals; step %lld of %lld\n", (long long)E.nu, (long long)E.nt, (long long)E.nn, (long long)k, (long long)(tot == INT64_MAX ? -1 : tot)), fflush(stdout);
    batch b[2];
    shown sh[2];
    for (int i = 0; i < 2; i++) batch_alloc(&b[i]), memset(&sh[i], 0, sizeof sh[i]), sh[i].d = malloc((size_t)(6000 * E.bt) * 4);
    const double t0 = now();
    pthread_t th;
    if (getenv("TIMEBATCH")) { b[0].k = k, b[0].ini = k < ni; const double t1 = now(); for (int i = 0; i < 10; i++) make_batch(&b[0]); printf("a batch is made in %.1f ms\n", 100 * (now() - t1)); }
    int cur = 0, made = 0;
    double sum[5] = {0}; int64_t ns = 0;
    double tb = 0; int64_t kb = k;
    while (k < tot && now() - t0 < slice && !(stop && k >= stop)) {
        batch *q = &b[cur], *nx = &b[!cur];
        if (made) pthread_join(th, nullptr); else q->k = k, q->ini = k < ni, make_batch(q);
        const double z = (cu ? ks < 0 ? 0 : (double)(k - ks) : (double)(k - ni)) / (double)(steps > 0 ? steps : 1), fr = fmin(1, (double)k / 100) * pow(.1, fmax(0, z));
        shown *o = &sh[cur];
        step(q, LR * fr, cu && ks < 0 ? 0 : 1, 1.5 * pow(.35 / 1.5, fmin(1, fmax(0, z) / .6)), cu ? 2 * pow(.1, fmin(z, 1)) : 0, o);   /* (returns once launched: the step before is delivered) */
        if (k == kb + 20) tb = now();
        k++;
        if (cu && ks < 0 && k % 100 == 0) {
            double c[4], m = 0;
            nt_sync(), turns_over(c);
            for (int i = 0; i < 4; i++) m = fmax(m, fabs(c[i] - 1));
            printf("%lld turns over the tiles': %.4f %.4f %.4f %.4f\n", (long long)k, c[0], c[1], c[2], c[3]);
            if (k >= 200 && m <= .03) ks = k, tot = ks + steps, nt_param_set(KS, &(float){(float)(ks + 1)}), printf("settled, the fine lattice from here\n");
            else if (k >= 1000) far = "the count has not settled";
            fflush(stdout);
        }
        if (cu && ks >= 0 && k == ks + steps / 2) {
            double c[4], so = 0;
            float *off = calloc((size_t)E.nt, 4), *cc = calloc((size_t)E.nt, 4);
            nt_sync(), tiles_off(off, cc), turns_over(c);
            for (int64_t i = 0; i < E.nu; i++) so += off[E.use[i]];
            so /= (double)E.nu;
            printf("half way: tile points off %.4f | turns %.3f %.3f %.3f %.3f\n", so, c[0], c[1], c[2], c[3]), fflush(stdout);
            if (so > .30) far = "over .30 of the tiles' points are off half way";
            free(off), free(cc);
        }
        nx->k = k, nx->ini = k < ni, made = k < tot && !far;
        if (made && pthread_create(&th, nullptr, maker, nx)) die("no thread", "");
        if (every == 1 || k % every == 0 || k == tot || getenv("LOSSES")) {
            nt_sync();
            for (int i = 0; i < 5; i++) sum[i] += o->l[i];
            ns++;
            if (k % every == 0 || k == tot) {
                qsort(o->d, (size_t)(6000 * E.bt), 4, cmpf);
                printf("%lld %.0fs dr %.2f %s %.4f normals %.4f stretch %.4f least %.4f", (long long)k, now() - t0, o->dr, q->ini ? "start" : "tiles", sum[0] / (double)ns, sum[1] / (double)ns, sum[2] / (double)ns, sum[3] / (double)ns);
                if (cu) printf(" count %.4f", sum[4] / (double)ns);
                if (!q->ini) printf(" | off %.3f", o->off);
                printf(" | turn width p5 50 %.1f %.1f\n", o->d[300 * E.bt], o->d[3000 * E.bt]), fflush(stdout);
                memset(sum, 0, sizeof sum), ns = 0;
            }
        }
        cur = !cur;
        if (far) break;
    }
    nt_sync();
    if (tb > 0 && k > kb + 21) printf("%.1f ms a step over %lld steps; %.1f s before the first\n", 1e3 * (now() - tb) / (double)(k - kb - 20), (long long)(k - kb - 20), t0 - t00);
    if (made) pthread_join(th, nullptr);
    if (nt_save_opt(tmp, &AO)) die("cannot write", tmp);
    remove(ck);
    if (rename(tmp, ck)) die("cannot rename", tmp);
    if (far) printf("STOPPED %lld %s\n", (long long)k, far);
    else if (k < tot) { printf("PAUSED %lld\n", (long long)k); return 3; }
    if (getenv("PROBE")) {   /* the count at given points (f32 z y x a point), for a comparison of two fits */
        FILE *pf = fopen(getenv("PROBE"), "rb"), *po = fopen(cat(run, "-probe.f32"), "wb");
        if (!pf || !po) die("cannot read PROBE or write beside", run);
        fseeko(pf, 0, SEEK_END);
        const int64_t n = ftello(pf) / 12;
        float *a = malloc((size_t)n * 12), *x = malloc((size_t)n * 12), *v = malloc((size_t)n * 4);
        fseeko(pf, 0, SEEK_SET);
        if (fread(a, 12, (size_t)n, pf) != (size_t)n) die("cannot read", getenv("PROBE"));
        for (int64_t i = 0; i < n; i++) for (int d = 0; d < 3; d++) x[d * n + i] = a[3 * i + d];
        eval_map(n, x, v, nullptr, nullptr);
        fwrite(v, 4, (size_t)n, po), fclose(pf), fclose(po), free(a), free(x), free(v);
    }
    if (!evd("NOFIELD", 0)) results(run);
    return far ? 4 : 0;
}

int main(int c, char **v)
{
    setenv("NWC_PREC", "f32", 0), setenv("NWC_GEMM", "f32", 0), setenv("NWC_ACT", "f32", 0);   /* f32 throughout, unless asked */
    if (c >= 3 && !strcmp(v[1], "check")) return check(v[2], c > 3 ? v[3] : nullptr);
    if (c == 6 && !strcmp(v[1], "fit")) return fit(v[2], v[3], v[4], atoll(v[5]));
    fprintf(stderr, "spfit fit RUN EV.npz START STEPS | spfit check REF (see the head of src/spfit.c)\n");
    return 2;
}
