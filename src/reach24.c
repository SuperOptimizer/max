/* reach24 CKPT W/D/U[/N,W] OUT(2.4|4.8|9.6) P SITES ZARR/0 OUT.tsv [HOLE]: how far does a 2.4 um net look? HOLE: a cube of so many mm round the site is taken out first, as first24 --hide does: only what lies around can answer. SITES: lines of box, z y x (voxels of ZARR/0), the sheet's normal z y x, 1 ink or 0 blank, tab between, neighbours
   in the list from different boxes. The window of P^3 round each, whole, and with everything beyond .15, .3, .6 and 1 mm of the site (a cube's half side) replaced by the site before's papyrus at the same place of its
   window. OUT.tsv: box, ink, then the net's ink at the site for whole and each distance: the largest within 2 cells of 9.362 um along the normal (tools/p4h.py's k2). tools/ph1/reach24.py makes the sites and the table */
#include <pthread.h>
#include "net24.h"
#include "nt_data.h"
#include "crop.h"
enum { NT = 16, NR = 5 };
static int64_t P;
static const char *VOL;
typedef struct { int64_t at[3]; uint8_t *u; int t, bad; } job;
static void *rd(void *v)
{
    job *j = v;
    nt_arr *a = nt_arr_open(VOL);
    const int64_t n = P / NT;
    j->bad = !a || nt_arr_read(a, (int64_t[]){j->at[0] + j->t * n, j->at[1], j->at[2], n, P, P}, NT_D_U8, j->u + j->t * n * P * P);
    if (a) nt_arr_close(a);
    return v;
}
static void rdall(const int64_t *at, uint8_t *u)
{
    pthread_t h[NT];
    job j[NT];
    for (int t = 0; t < NT; t++) j[t] = (job){.at = {at[0], at[1], at[2]}, .u = u, .t = t}, pthread_create(&h[t], nullptr, rd, &j[t]);
    for (int t = 0; t < NT; t++) { pthread_join(h[t], nullptr); if (j[t].bad) fprintf(stderr, "reach24: cannot read %s: %s\n", VOL, nt_data_error()), exit(1); }
}
int main(int argc, char **argv)
{
    if (argc < 8 || net24_parse(argv[2]) || net24_out(argv[3])) return fprintf(stderr, "reach24 CKPT W/D/U OUT P SITES ZARR/0 OUT.tsv [HOLE mm]\n"), 2;
    P = atoll(argv[4]), VOL = argv[6];
    const double hole = argc > 8 ? atof(argv[8]) / 2 : 0;
    const int64_t H = P / 4, V = P * P * P;
    static const double mm[NR] = {9, .15, .3, .6, 1};
    uint8_t *u = malloc((size_t)V), *o = malloc((size_t)V), *v = malloc((size_t)V);
    float *p = malloc(4 * (size_t)(H * H * H));
    FILE *f = fopen(argv[5], "r"), *w = fopen(argv[7], "w");
    if (!f || !w) return fprintf(stderr, "reach24: %s or %s\n", argv[5], argv[7]), 1;
    PR.name = "ema";
    nt_step_begin(), (void)ink_net24(nt_full(NT_F32, 5, (int64_t[]){1, 1, P, P, P}, 0), &N24), nt_step_end();
    if (nt_load(argv[1])) return 1;
    char box[32], l[400];
    double c[3], n[3];
    int ink, k = 0;
    for (; fgets(l, sizeof l, f); k++) {
        if (sscanf(l, "%31s %lf %lf %lf %lf %lf %lf %d", box, c, c + 1, c + 2, n, n + 1, n + 2, &ink) != 8) return fprintf(stderr, "reach24: %s", l), 1;
        int64_t at[3];
        for (int a = 0; a < 3; a++) at[a] = (int64_t)floor(c[a]) - P / 2;
        uint8_t *q = o;
        o = u, u = q, rdall(at, u);
        if (!k) { continue; }   /* (the first only fills in for the second) */
        int64_t h[256] = {};
        for (int64_t z = 0; z < P; z += 8) for (int64_t y = 0; y < P; y += 8) for (int64_t x = 0; x < P; x += 8) {
            int t = 0, m = 0;
            for (int a = 0; a < 4; a++) for (int b = 0; b < 4; b++) for (int d = 0; d < 4; d++) { const uint8_t g = u[((z + a) * P + y + b) * P + x + d]; t += g, m += !g; }
            if (m <= 32) h[t / 64]++;
        }
        double mu, sd;
        crop_stats(h, &mu, &sd);
        const float g = (float)(1 / sd), b = (float)(-mu / sd);
        const int64_t e0 = P / 2 - (int64_t)(hole / .0024), e1 = P - e0;
        for (int64_t z = e0; z < e1; z++) for (int64_t y = e0; y < e1; y++) memset(u + (z * P + y) * P + e0, 0, (size_t)(e1 - e0));
        fprintf(w, "%s\t%d", box, ink);
        for (int r = 0; r < NR; r++) {
            const int64_t R = (int64_t)(mm[r] / .0024 + .5), lo = P / 2 - R < 0 ? 0 : P / 2 - R, hi = P / 2 + R > P ? P : P / 2 + R;
            if (r && (!lo || mm[r] <= hole)) { fprintf(w, "\tnan"); continue; }
            if (r) { memcpy(v, o, (size_t)V); for (int64_t z = lo; z < hi; z++) for (int64_t y = lo; y < hi; y++) memcpy(v + (z * P + y) * P + lo, u + (z * P + y) * P + lo, (size_t)(hi - lo)); }
            nt_step_begin();
            nt e = nt_cast(nt_input_ref(NT_U8, 5, (int64_t[]){1, 1, P, P, P}, r ? v : u), NT_F32);
            nt x = nt_where(nt_gt(e, nt_const(0)), nt_add(nt_mul(e, nt_input(NT_F32, 0, nullptr, &g)), nt_input(NT_F32, 0, nullptr, &b)), nt_const(0));
            nt_out(nt_sigmoid(pool24(ink_net24(x, &N24), &N24)), p), nt_step_end();
            double top = 0;
            for (int t = -8; t <= 8; t++) {
                double i[3], s = 0;
                for (int a = 0; a < 3; a++) i[a] = (c[a] - (double)at[a] + .5) / 4 - .5 + t * .25 * 9.362 / 9.6 * n[a];
                for (int m = 0; m < 8; m++) {
                    double q3 = 1;
                    int64_t j[3];
                    for (int a = 0; a < 3; a++) { const double fl = floor(i[a]); const int up = m >> a & 1; j[a] = (int64_t)fl + up, q3 *= up ? i[a] - fl : 1 - (i[a] - fl); }
                    s += q3 * (double)p[(j[0] * H + j[1]) * H + j[2]];
                }
                top = fmax(top, s);
            }
            fprintf(w, "\t%.4f", top);
        }
        fprintf(w, "\n"), fflush(w);
    }
    return printf("REACHDONE %d sites\n", k - 1), 0;
}
