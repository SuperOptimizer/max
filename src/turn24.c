/* turn24 CKPT NET LIST OUT.bin [P (512)] [DEGRADE]: does the 2.4 um net say the same of a place however it is shown? Every line of LIST (as first24's: z y x side ct ink um labels a00 .. a23; a scan of 8 to 9.6 um) gives the window
   round its block's middle, shown as it is, moved by up to .15 mm, in all 48 orientations, with its greys changed, blurred and noisy as the trainer does it, and four times with all of that by lot. Every answer is brought back to
   the first one's cells of 9.6 um (moves are whole cells of 4.8 um, so nothing is interpolated). OUT.bin: i32 views, bins, then a window after another, a view after another: f32 [9] cells, sum p, sum q, pp, qq, pq, |p - q|, cells over .5 in p, in q (of papyrus; p the first view's answer, 28 cells off the rim),
   and u32 [2][1024] ink and blank cells of the label by the answer. The last views are means of answers: over the moves, the 16 orientations that keep the scroll's axis, all 48, the greys. tools/ens/turn24.py reads it.
DUMP=FILE, with ONE=1 the first view alone (no means in the file: tools/ens/twinjudge.py): nothing counted: a window after another, f64 [6] (the middle in the scan's voxels, voxels in 2.4 um, cells a side K, cells R off the rim), then of the inner (K - 2 R)^3 cells f32 the first view's answer and the means over the 16 turns that lay the net's z along the scan's z, y, x; u8 label; u8 1 scan, 2 papyrus: tools/ens/dir3d.py */
#include <stdio.h>
#include <pthread.h>
#include "net24.h"
#include "nt_data.h"
#include "crop.h"
#include "up24.h"
enum { NZ = 192, NB = 1024, MV = 80, RIMC = 28 };
typedef struct { int pm[3], mi[3], sh[3]; double g, off, cv, hz, amp; } view;
static struct { float curve[256], sd[256]; int8_t w[NZ][NZ][NZ]; } *DG;
static uint64_t RS = 20261228;
static double un(void) { RS += 0x9e3779b97f4a7c15ull; uint64_t z = RS; z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull, z = (z ^ (z >> 27)) * 0x94d049bb133111ebull; return (double)((z ^ (z >> 31)) >> 11) * 0x1p-53; }
static void row(float *w, int64_t p, int64_t n, double at, double st, double sg)   /* first24's axis_gauss, the box as wide as the row */
{
    if (sg <= 0) { up24_axis(w, (int)p, (int)n, at, st, 4); return; }
    memset(w, 0, sizeof *w * (size_t)(p * n));
    for (int64_t i = 0; i < p; i++) {
        const double x = at + st * (double)i;
        double s = 0;
        for (int64_t k = (int64_t)ceil(x - 3.5 * sg); (double)k <= x + 3.5 * sg; k++) s += exp(-.5 * ((double)k - x) * ((double)k - x) / (sg * sg));
        for (int64_t k = (int64_t)ceil(x - 3.5 * sg); (double)k <= x + 3.5 * sg; k++) w[i * n + (k < 0 ? 0 : k >= n ? n - 1 : k)] += (float)(exp(-.5 * ((double)k - x) * ((double)k - x) / (sg * sg)) / s);
    }
}
static int die(const char *a, const char *b) { return fprintf(stderr, "turn24: %s %s\n", a, b ? b : ""), 1; }
int main(int c, char **v)
{
    if (c < 5 || net24_parse(v[2]) || net24_out("2.4")) return die("turn24 CKPT NET LIST OUT.bin [P] [DEGRADE]", nullptr);
    const int64_t P = c > 5 ? atoll(v[5]) : 512, H = P / 2, K = P / 4;
    if (c > 6) { DG = malloc(sizeof *DG); FILE *f = fopen(v[6], "rb"); if (!f || fread(DG, sizeof *DG, 1, f) != 1) return die("cannot read", v[6]); fclose(f); }
    static view V[96];
    int n = 0;
    static const int perm[6][3] = {{0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}}, sh[9][3] = {{2, 2, 2}, {4, 4, 4}, {8, 8, 8}, {16, 16, 16}, {32, 32, 32}, {64, 64, 64}, {10, -26, 38}, {-46, 14, 62}, {-6, 54, -22}};
#define ID .pm = {0, 1, 2}, .g = 1
    V[n++] = (view){ID};
    for (int i = 0; i < 9; i++) V[n++] = (view){ID, .sh = {sh[i][0], sh[i][1], sh[i][2]}};
    for (int i = 1; i < 48; i++) V[n++] = (view){.pm = {perm[i / 8][0], perm[i / 8][1], perm[i / 8][2]}, .mi = {i >> 2 & 1, i >> 1 & 1, i & 1}, .g = 1};
    const int g0 = n;
    V[n++] = (view){ID, .off = 0}, V[n - 1].g = 1.5, V[n++] = (view){ID}, V[n - 1].g = 1 / 1.5;
    V[n++] = (view){ID, .off = .3}, V[n++] = (view){ID, .off = -.3}, V[n++] = (view){ID, .cv = .15}, V[n++] = (view){ID, .cv = -.15};
    V[n++] = (view){ID, .hz = .3}, V[n++] = (view){ID, .hz = .65}, V[n++] = (view){ID, .hz = 1};
    if (DG) V[n++] = (view){ID, .hz = .3, .amp = .2}, V[n++] = (view){ID, .hz = .3, .amp = .4};
    const int g1 = n;
    for (int i = 0; i < 4; i++) {
        const int j = (int)(48 * un());
        V[n++] = (view){.pm = {perm[j / 8][0], perm[j / 8][1], perm[j / 8][2]}, .mi = {j >> 2 & 1, j >> 1 & 1, j & 1}, .sh = {2 * (int)(20 * un() - 10), 2 * (int)(20 * un() - 10), 2 * (int)(20 * un() - 10)}, .g = pow(1.5, 2 * un() - 1), .off = .6 * un() - .3, .cv = .3 * un() - .15, .hz = .3 + .7 * un(), .amp = DG ? .4 * un() : 0};
    }
    const char *dump = getenv("DUMP");
    const int one = getenv("ONE") != nullptr, NV = one ? 1 : dump ? 57 : n, NA = NV + 4;
    PR.name = "ema";
    nt_step_begin(), (void)ink_net24(nt_full(NT_F32, 5, (int64_t[]){1, 1, P, P, P}, 0), &N24), nt_step_end();
    if (nt_load(v[1])) return die("cannot load", v[1]);
    FILE *L = fopen(v[3], "r"), *O = fopen(v[4], "wb");
    if (!L || !O) return die("cannot open", v[3]);
    fwrite((int32_t[]){NA, NB}, 4, 2, O);
    static char l[4096], ct[1024], in[1024], la[1024];
    float *w[3], *z[3], *q = nt_host_alloc(4 * (size_t)(H * H * H)), *A = malloc(4 * (size_t)(K * K * K * (NA + 1)));
    uint8_t *k9 = malloc((size_t)(K * K * K)), *pa = malloc((size_t)(K * K * K));
    static uint8_t *pool;
    if (DG) { pool = nt_host_alloc(sizeof DG->w); for (size_t i = 0; i < sizeof DG->w; i++) pool[i] = (uint8_t)(DG->w[0][0][i] + 128); }
    int64_t S0 = 0;
    uint8_t *u = nullptr;
    for (int a = 0; a < 3; a++) z[a] = malloc(4 * (size_t)(P * NZ)), w[a] = nullptr;
    for (int nw = 0; fgets(l, sizeof l, L); nw++) {
        long long o[3], d;
        double um, a[12];
        if (sscanf(l, "%lld %lld %lld %lld %1023s %1023s %lf %1023s %lf %lf %lf %lf %lf %lf %lf %lf %lf %lf %lf %lf", o, o + 1, o + 2, &d, ct, in, &um, la, a, a + 1, a + 2, a + 3, a + 4, a + 5, a + 6, a + 7, a + 8, a + 9, a + 10, a + 11) != 20 || um < 7 || um > 10) return die("a line:", l);
        const double e = 2.4 / um;
        const int64_t S = 208;   /* (one side for every scan: one program) */
        if ((double)S < e * (double)(P + 2 * MV) + 8) return die("the window is too large", nullptr);
        if (!S0) { u = nt_host_alloc((size_t)(S * S * S)); for (int b = 0; b < 3; b++) w[b] = malloc(4 * (size_t)(P * S)); S0 = S; }
        int64_t at[3];
        for (int b = 0; b < 3; b++) { at[b] = o[b] + d / 2 - S / 2; if (at[b] < 0) at[b] = 0; }
        nt_arr *r = nt_arr_open(ct);
        if (!r || nt_arr_read(r, (int64_t[]){at[0], at[1], at[2], S, S, S}, NT_D_U8, u)) return die(nt_data_error(), ct);
        nt_arr_close(r), (void)crop_holes(u, (int64_t[]){S, S, S});
        double s0 = 0, s1 = 0, s2 = 0, mid[3];
        for (int64_t i = 0; i < S; i += 2) for (int64_t j = 0; j < S; j += 2) for (int64_t k = 0; k < S; k += 2) { const double g = u[(i * S + j) * S + k]; if (g > 0) s0++, s1 += g, s2 += g * g; }
        const double mu = s0 ? s1 / s0 : 0, sd = s0 ? sqrt(fmax(s2 / s0 - mu * mu, 1)) : 1;
        for (int b = 0; b < 3; b++) mid[b] = (double)(o[b] + d / 2 - at[b]) - .5;
        /* the cells: papyrus or not, and the label */
        int64_t N[3], lo[3], hi[3], px[3][512];
        for (int b = 0; b < 3; b++) for (int64_t i = 0; i < K; i++) px[b][i] = (int64_t)floor(mid[b] + e * (4 * (double)i + 1.5 - .5 * (double)(P - 1)) + .5);
        if (!(r = nt_arr_open(la))) return die(nt_data_error(), la);
        nt_arr_shape(r, N);
#define AT_(k, z, y, x) (a[4 * (k)] * (double)(at[0] + px[0][z]) + a[4 * (k) + 1] * (double)(at[1] + px[1][y]) + a[4 * (k) + 2] * (double)(at[2] + px[2][x]) + a[4 * (k) + 3])
        for (int k = 0; k < 3; k++) {
            double m0 = 1e18, m1 = -1e18;
            for (int j = 0; j < 8; j++) { const double t = AT_(k, j & 4 ? K - 1 : 0, j & 2 ? K - 1 : 0, j & 1 ? K - 1 : 0); m0 = fmin(m0, t), m1 = fmax(m1, t); }
            lo[k] = (int64_t)fmax(floor(m0), 0), hi[k] = (int64_t)fmin(ceil(m1) + 2, (double)N[k]);
            if (hi[k] <= lo[k]) return die("the label does not cover:", l);
        }
        uint8_t *t = malloc((size_t)((hi[0] - lo[0]) * (hi[1] - lo[1]) * (hi[2] - lo[2])));
        if (nt_arr_read(r, (int64_t[]){lo[0], lo[1], lo[2], hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]}, NT_D_U8, t)) return die(nt_data_error(), la);
        nt_arr_close(r);
        for (int64_t i = 0, m = 0; i < K; i++) for (int64_t j = 0; j < K; j++) for (int64_t k = 0; k < K; k++, m++) {
            const uint8_t g = u[(px[0][i] * S + px[1][j]) * S + px[2][k]];
            int64_t h[3];
            int inn = 1;
            for (int b = 0; b < 3; b++) h[b] = (int64_t)floor(AT_(b, i, j, k) + .5), inn &= h[b] >= lo[b] && h[b] < hi[b];
            const int in0 = i >= RIMC && j >= RIMC && k >= RIMC && i < K - RIMC && j < K - RIMC && k < K - RIMC;
            pa[m] = in0 && g > 0 ? 1 + (g >= mu) : 0;
            k9[m] = pa[m] && inn ? t[((h[0] - lo[0]) * (hi[1] - lo[1]) + h[1] - lo[1]) * (hi[2] - lo[2]) + h[2] - lo[2]] : 0;
        }
        free(t);
        memset(A, 0, 4 * (size_t)(K * K * K * (NA + 1)));
        for (int i = 0; i < NV; i++) {
            if (dump && i > 0 && i < 10) continue;
            const view *y = V + i;
            const float g = (float)(y->g / sd), off = (float)(-mu * y->g / sd + y->off), cv = (float)y->cv, amp = DG ? (float)(y->amp / 32 * (double)DG->sd[(int)mu] * y->g / sd) : 0;
            for (int b = 0; b < 3; b++) {
                row(w[b], P, S, mid[b] + e * ((y->mi[b] ? (double)(P - 1) : 0) + y->sh[b] - .5 * (double)(P - 1)), y->mi[b] ? -e : e, y->hz > 0 ? .4 + .4 * y->hz : 0);
                memset(z[b], 0, 4 * (size_t)(P * NZ));
                const double z0 = NZ * un();
                for (int64_t j = 0; j < P; j++) { const double x = z0 + .25 * (double)j, f = floor(x); z[b][j * NZ + (int64_t)f % NZ] += (float)(1 - x + f), z[b][j * NZ + ((int64_t)f + 1) % NZ] += (float)(x - f); }
            }
            nt_step_begin();
            nt W[3], Z[3], U = nt_cast(nt_input_ref(NT_U8, 3, (int64_t[]){S, S, S}, u), NT_F32);
            for (int b = 0; b < 3; b++) W[b] = nt_input(NT_F32, 2, (int64_t[]){P, S}, w[b]), Z[b] = DG ? nt_input(NT_F32, 2, (int64_t[]){P, NZ}, z[b]) : nullptr;
            nt x = nt_where(nt_gt(U, nt_const(0)), nt_add(nt_mul(U, nt_input(NT_F32, 0, nullptr, &g)), nt_input(NT_F32, 0, nullptr, &off)), nt_const(0));
            x = nt_where(nt_gt(U, nt_const(0)), nt_add(x, nt_mul(nt_adds(nt_square(nt_min(nt_max(x, nt_const(-3)), nt_const(3))), -1), nt_input(NT_F32, 0, nullptr, &cv))), nt_const(0));
            x = up24_apply(x, W);
            if (DG) x = nt_add(x, nt_mul(nt_cast(nt_gt(nt_abs(x), nt_const(0)), NT_F32), nt_mul(up24_apply(nt_adds(nt_cast(nt_input_ref(NT_U8, 3, (int64_t[]){NZ, NZ, NZ}, pool), NT_F32), -128), Z), nt_input(NT_F32, 0, nullptr, &amp))));
            int inv[3];
            for (int b = 0; b < 3; b++) inv[y->pm[b]] = b;
            x = nt_reshape(nt_permute(x, y->pm), 5, (int64_t[]){1, 1, P, P, P});
            nt r24 = nt_mean(nt_sigmoid(ink_net24(x, &N24)), 2u, 1);   /* (its eight channels are the 2.4 um voxels of a cell of 4.8) */
            nt_out(nt_permute(nt_reshape(r24, 3, (int64_t[]){H, H, H}), inv), q), nt_step_end();
            float *B = A + K * K * K * i;
            for (int64_t zc = RIMC; zc < K - RIMC; zc++) for (int64_t yc = RIMC; yc < K - RIMC; yc++) for (int64_t xc = RIMC; xc < K - RIMC; xc++) {
                double m = 0;
                for (int e8 = 0; e8 < 8; e8++) {
                    int64_t I[3] = {2 * zc + (e8 >> 2), 2 * yc + (e8 >> 1 & 1), 2 * xc + (e8 & 1)};
                    for (int b = 0; b < 3; b++) { I[b] -= y->sh[b] / 2; if (y->mi[b]) I[b] = H - 1 - I[b]; }
                    m += q[(I[0] * H + I[1]) * H + I[2]];
                }
                B[(zc * K + yc) * K + xc] = (float)(m / 8);
            }
        }
        if (dump) {
            static FILE *D;
            if (!D && !(D = fopen(dump, "wb"))) return die("cannot write", dump);
            const int64_t I = K - 2 * RIMC;
            float *o = malloc(4 * (size_t)(I * I * I));
            uint8_t *b = malloc((size_t)(I * I * I));
#define INNER(to, from) for (int64_t z = 0; z < I; z++) for (int64_t y = 0; y < I; y++) for (int64_t x = 0; x < I; x++) (to)[(z * I + y) * I + x] = (from)[((z + RIMC) * K + y + RIMC) * K + x + RIMC]
            fwrite((double[]){(double)at[0] + mid[0], (double)at[1] + mid[1], (double)at[2] + mid[2], e, (double)K, (double)RIMC}, 8, 6, D);
            INNER(o, A);
            fwrite(o, 4, (size_t)(I * I * I), D);
            for (int g = 0; g < 3 && !one; g++) {   /* the means over 16 turns with the net's own z along the scan's z, y, x */
                float *B = A + K * K * K * (NV + g);
                for (int i = 0; i < 48; i++) if (perm[i / 8][0] == g) { const float *q0 = A + K * K * K * (i ? 9 + i : 0); for (int64_t j = 0; j < K * K * K; j++) B[j] += q0[j] / 16; }
                INNER(o, B);
                fwrite(o, 4, (size_t)(I * I * I), D);
            }
            INNER(b, k9);
            fwrite(b, 1, (size_t)(I * I * I), D);
            INNER(b, pa);
            fwrite(b, 1, (size_t)(I * I * I), D), fflush(D), printf("%d\n", nw), fflush(stdout), free(o), free(b);
            continue;
        }
        for (int m = 0; m < 4; m++) {   /* the means: the first ten; the first view and orientations 1 to 15; and 1 to 47; and the greys */
            const int from = m == 0 ? 0 : m == 3 ? g0 - 1 : 9, to = m == 0 ? 10 : m == 1 ? 25 : m == 2 ? 57 : g1;
            float *B = A + K * K * K * (NV + m);
            for (int i = from; i < to; i++) { const float *D = A + K * K * K * (m && i == from ? 0 : i); for (int64_t j = 0; j < K * K * K; j++) B[j] += D[j]; }
            for (int64_t j = 0; j < K * K * K; j++) B[j] /= (float)(to - from);
        }
        for (int i = 0; i < NA; i++) {
            const float *B = A + K * K * K * i;
            double m[9] = {};
            static uint32_t hs[2][NB];
            memset(hs, 0, sizeof hs);
            for (int64_t j = 0; j < K * K * K; j++) if (pa[j]) {
                const double p = A[j], b = B[j];
                if (pa[j] == 2) m[0]++, m[1] += p, m[2] += b, m[3] += p * p, m[4] += b * b, m[5] += p * b, m[6] += fabs(p - b), m[7] += p > .5, m[8] += b > .5;
                if (k9[j] == 1 || k9[j] > 127) { const int h = (int)fmin(fmax(log(b / 1e-4 + 1) / log(1e4 + 1), 0) * NB, NB - 1); hs[k9[j] > 1][h]++; }
            }
            float mf[9];
            for (int k = 0; k < 9; k++) mf[k] = (float)m[k];
            fwrite(mf, 4, 9, O), fwrite(hs, 4, 2 * NB, O);
        }
        fflush(O), printf("%d %lld %lld %lld mu %.0f\n", nw, o[0], o[1], o[2], mu), fflush(stdout);
    }
    return fclose(O) != 0;
}
