/* same24 CKPT W/D/U[/N,W] OUT(2.4|4.8|9.6) P z,y,x ZARR/0 [N (4)]: does an answer of the 2.4 um net depend on what else its window holds? A window of P^3 voxels at z,y,x (and N - 1 more, 2 P further on along z)
   against the same place seen from a window P / 2 further on along x, and from the same window with the far third of it along x blanked; and all with the first window's grey scale. A line for each distance of a
   cell from what changed (the other window's face, the blank), mm: probability's correlation, mean and largest difference. Greys are standardised as the trainer does, by the whole crop, or ("one scale") by the first window */
#include "net24.h"
#include "nt_data.h"
#include "crop.h"
static int64_t P;
static void stats(const uint8_t *u, double *mu, double *sd)
{
    int64_t h[256] = {};
    for (int64_t z = 0; z < P; z += 8) for (int64_t y = 0; y < P; y += 8) for (int64_t x = 0; x < P; x += 8) {
        int t = 0, n = 0;
        for (int a = 0; a < 4; a++) for (int b = 0; b < 4; b++) for (int c = 0; c < 4; c++) { const uint8_t w = u[((z + a) * P + y + b) * P + x + c]; t += w, n += !w; }
        if (n <= 32) h[t / 64]++;
    }
    crop_stats(h, mu, sd);
}
static void run(const uint8_t *u, double mu, double sd, float *p)
{
    const float g = (float)(1 / sd), o = (float)(-mu / sd);
    nt_step_begin();
    nt f = nt_cast(nt_input_ref(NT_U8, 5, (int64_t[]){1, 1, P, P, P}, u), NT_F32);
    nt x = nt_where(nt_gt(f, nt_const(0)), nt_add(nt_mul(f, nt_input(NT_F32, 0, nullptr, &g)), nt_input(NT_F32, 0, nullptr, &o)), nt_const(0));
    nt_out(nt_sigmoid(pool24(ink_net24(x, &N24), &N24)), p), nt_step_end();
}
int main(int argc, char **argv)
{
    if (argc < 7 || net24_parse(argv[2]) || net24_out(argv[3])) return fprintf(stderr, "same24 CKPT W/D/U OUT P z,y,x ZARR/0 [N]\n"), 2;
    P = atoll(argv[4]);
    long long b[3];
    sscanf(argv[5], "%lld,%lld,%lld", b, b + 1, b + 2);
    nt_arr *a = nt_arr_open(argv[6]);
    if (!a) return fprintf(stderr, "%s\n", nt_data_error()), 1;
    const int64_t H = P / 4, V = P * P * P, K = H * H * H;
    const int N = argc > 7 ? atoi(argv[7]) : 4;
    enum { ND = 13 };
    static const double D[ND + 1] = {0, .02, .05, .1, .15, .2, .3, .4, .5, .6, .8, 1, 1.5, 9};
    double S[2][2][ND][8] = {};
    uint8_t *u = malloc((size_t)V), *v = malloc((size_t)V);
    float *p = malloc(4 * (size_t)K), *q = malloc(4 * (size_t)K);
    PR.name = "ema";
    nt_step_begin(), (void)ink_net24(nt_full(NT_F32, 5, (int64_t[]){1, 1, P, P, P}, 0), &N24), nt_step_end();
    if (nt_load(argv[1])) return 1;
    for (int n = 0; n < N; n++) {
        double m, s, m2, s2;
        if (nt_arr_read(a, (int64_t[]){b[0] + 2 * P * n, b[1], b[2], P, P, P}, NT_D_U8, u)) return fprintf(stderr, "%s\n", nt_data_error()), 1;
        stats(u, &m, &s), run(u, m, s, p);
        for (int k = 0; k < 2; k++) {   /* 0: another window, 1: a third blanked */
            if (!k) { if (nt_arr_read(a, (int64_t[]){b[0] + 2 * P * n, b[1], b[2] + P / 2, P, P, P}, NT_D_U8, v)) return fprintf(stderr, "%s\n", nt_data_error()), 1; }
            else { memcpy(v, u, (size_t)V); for (int64_t i = 0; i < P * P; i++) memset(v + i * P + P - P / 3, 0, (size_t)(P / 3)); }
            stats(v, &m2, &s2);
            for (int c = 0; c < 2; c++) {
                run(v, c ? m : m2, c ? s : s2, q);
                for (int64_t z = 0; z < H; z++) for (int64_t y = 0; y < H; y++) for (int64_t x = k ? 0 : H / 2; x < (k ? H - H / 3 - 1 : H); x++) {
                    if (!u[((4 * z + 2) * P + 4 * y + 2) * P + 4 * x + 2]) continue;
                    const double d = .0096 * (double)(k ? H - H / 3 - 1 - x : x - H / 2 < H - 1 - x ? x - H / 2 : H - 1 - x), e = p[(z * H + y) * H + x], f = q[(z * H + y) * H + x - (k ? 0 : H / 2)];
                    int j = 0;
                    while (d >= D[j + 1]) j++;
                    double *w = S[k][c][j];
                    w[0]++, w[1] += e, w[2] += f, w[3] += e * e, w[4] += f * f, w[5] += e * f, w[6] += fabs(e - f), w[7] = fmax(w[7], fabs(e - f));
                }
            }
        }
    }
    for (int k = 0; k < 2; k++) for (int c = 0; c < 2; c++) {
        printf("%s, %s\n", k ? "a third blanked" : "seen from a window half further on", c ? "one grey scale" : "each window by its own greys");
        for (int j = 0; j < ND; j++) { const double *w = S[k][c][j]; if (w[0] > 0) printf("  %.2f to %.2f mm: r %.4f, mean difference %.4f, largest %.3f, mean ink %.4f\n", D[j], D[j + 1], (w[5] - w[1] * w[2] / w[0]) / sqrt(fmax((w[3] - w[1] * w[1] / w[0]) * (w[4] - w[2] * w[2] / w[0]), 1e-30)), w[6] / w[0], w[7], w[1] / w[0]); }
    }
    return 0;
}
