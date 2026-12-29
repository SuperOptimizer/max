/* warp24.h against aug_warp_ct: the same crop */
#include <stdio.h>
#include <time.h>
#include "../src/warp24.h"
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (double)t.tv_sec + (double)t.tv_nsec * 1e-9; }
int main(int argc, char **argv)
{
    const int64_t F = argc > 1 ? atoll(argv[1]) : 64, E = F * 37 / 32 + 16, n[3] = {4 * F, 4 * F, 4 * F};
    int bad = 0;
    setvbuf(stdout, nullptr, _IONBF, 0);
    for (int k = 0; k < 4; k++) {
        uint64_t r = 7 + (uint64_t)k;
        warp w;
        aug_plan(&w, 1, 1, (const double[3]){2. * (double)F, 2. * (double)F, 2. * (double)F}, (const int[3]){k % 3, (k + 1) % 3, (k + 2) % 3}, k, nullptr, F, 0, &r);
        if (w.u) w.g *= 4, w.n = (int)((double)F / w.g) + 5;   /* (knots 160 voxels apart or more, as crops at 2.4 um have them; the same knots, more of them than needed) */
        int64_t lo[3], m[3];
        const size_t V = (size_t)aug_box(&w, F, n, lo, m), Q = (size_t)(F * F * F);
        if (m[0] > E || m[1] > E || m[2] > E) { printf("box %lld %lld %lld over %lld\n", (long long)m[0], (long long)m[1], (long long)m[2], (long long)E); bad = 1; continue; }
        uint8_t *b = malloc(V + 8), *o = malloc(Q), *c = calloc((size_t)(E * E), (size_t)E);
        for (size_t i = 0; i < V; i++) b[i] = (uint8_t)(i / 64 % 7 ? 1 + (i * 2654435761u >> 24) % 250 : 0);
        double t0 = now();
        aug_warp_ct(&w, b, lo, m, F, o);
        const double t1 = now();
        static warp24 g;
        if (warp24_set(&g, &w, lo, m, F, E)) { puts("does not fit"); continue; }
        warp24_lay(c, E, b, m);
        int64_t s1 = 0, s2 = 0;
        const int N = F >= 1024 ? 64 : 16;
        const int64_t D = F / N;
        float *y = malloc(4 * Q / (size_t)N), z0[64];
        nt x[64];
        const double t2 = now();
        nt bx = nt_state_dt("~box", NT_U8, 1, (int64_t[]){E * E * E});
        nt_step_begin(), nt_assign(bx, nt_input_ref(NT_U8, 1, (int64_t[]){E * E * E}, c)), nt_step_end();
        for (int j = 0; j < N; j++) {
            char nm[8];
            snprintf(nm, sizeof nm, "~x%d", j), z0[j] = (float)(j * D);
            x[j] = nt_state_dt(nm, NT_U8, 5, (int64_t[]){1, 1, D, F, F});
            nt_step_begin(), nt_assign(x[j], nt_cast(warp24_run(&g, bx, D, z0 + j), NT_U8)), nt_step_end();
        }
        nt_step_begin(), nt_out(nt_sum_all(nt_cast(x[N - 1], NT_F32)), y), nt_step_end();   /* (waits) */
        const double t3 = now();
        for (int j = 0; j < N; j++) {
            const uint8_t *q = o + (size_t)j * (Q / (size_t)N);
            nt_step_begin(), nt_out(nt_cast(x[j], NT_F32), y), nt_step_end();
            for (size_t i = 0; i < Q / (size_t)N; i++) s1 += (y[i] > 0) != (q[i] > 0), s2 += y[i] > 0 && q[i] && fabsf(y[i] - (float)q[i]) > 1;
        }
        bad |= s1 > (int64_t)Q / 2000 || s2 > (int64_t)Q / 10000;
        printf("crop %d: CPU %.2f s, laid out in %.2f, card %.2f s; mask differs at %lld, greys by more than 1 at %lld of %lld\n", k, t1 - t0, t2 - t1, t3 - t2, (long long)s1, (long long)s2, (long long)Q);
        free(b), free(o), free(c), free(y), free(w.u);
    }
    if (!bad) puts("ok");
    return bad;
}
