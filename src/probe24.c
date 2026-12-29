/* probe24 [CKPT|-] ZARR/2 z,y,x P W/D/U [fine]: root mean square and largest value of every stage of the 2.4 um net on a crop, brought up from 9.6 um (or read at 2.4 um: ZARR/0 beside it), and the gradients' at the parameters */
#include "net24.h"
#include "nt_data.h"
#include "crop.h"
int main(int argc, char **argv)
{
    long long b[3], P = atoll(argv[4]);
    sscanf(argv[3], "%lld,%lld,%lld", b, b + 1, b + 2);
    if (net24_parse(argv[5])) return 2;
    nt_arr *a = nt_arr_open(argv[2]);
    uint8_t *u = malloc((size_t)(P * P * P)), *t = calloc(1, (size_t)(P * P * P));
    if (!a || nt_arr_read(a, (int64_t[]){b[0], b[1], b[2], P, P, P}, NT_D_U8, u)) return fprintf(stderr, "%s\n", nt_data_error()), 1;
    int64_t h[256] = {};
    double mu, sd;
    for (int64_t i = 0; i < P * P * P; i++) h[u[i]]++, t[i] = u[i] > 150 ? 255 : 1;
    crop_stats(h, &mu, &sd);
    PR.seed = 21 << 20;
    if (strcmp(argv[1], "-")) PR.name = "ema";
    nt_step_begin(), (void)net_run(nt_full(NT_F32, 5, (int64_t[]){1, 1, P, P, P}, 0), nullptr, nt_const(1), nt_const(0)), nt_step_end();
    if (strcmp(argv[1], "-") && nt_load(argv[1])) return 1;
    float r[64], m[64], gr[512], L;
    N24_NP = 0;
    nt_step_begin();
    nt x = nt_cast(nt_input_ref(NT_U8, 5, (int64_t[]){1, 1, P, P, P}, u), NT_F32), T = nt_cast(nt_input_ref(NT_U8, 5, (int64_t[]){1, 1, P, P, P}, t), NT_F32);
    nt y = net_run(x, nullptr, nt_const(1 / sd), nt_const(-mu / sd));
    nt l = nt_soft_bce_dice(y, nt_muls(nt_relu(nt_adds(T, -1)), 1. / 254), nt_reshape(nt_cast(nt_gt(T, nt_const(0)), NT_F32), 4, (int64_t[]){1, P, P, P}), 1, 1), g[512];
    nt_grad(l, PR.n, PR.p, g), nt_out(l, &L);
    for (int i = 0; i < N24_NP; i++) nt_out(nt_sqrt(nt_div(nt_sum_all(nt_square(N24_P[i])), nt_const((double)nt_numel(N24_P[i])))), &r[i]), nt_out(nt_reshape(nt_amax(nt_abs(N24_P[i]), 31u, 0), 0, nullptr), &m[i]);
    for (int i = 0; i < PR.n; i++) nt_out(nt_sqrt(nt_sum_all(nt_square(g[i]))), &gr[i]);
    nt_step_end();
    printf("grey %.1f +- %.1f, loss %.4f\n", mu, sd, (double)L);
    for (int i = 0; i < N24_NP; i++) printf("%2d %-10s [%lld x %lld^3] rms %.4g max %.4g\n", i, N24_NM[i], (long long)nt_dim(N24_P[i], 1), (long long)nt_dim(N24_P[i], 2), (double)r[i], (double)m[i]);
    for (int i = 0; i < PR.n; i++) if (nt_rank(PR.p[i]) == 5) printf("%d:%.2g ", i, (double)gr[i]);
    return putchar('\n'), 0;
}
