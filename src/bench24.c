/* bench24 [--w W,W,..] [--down N,..] [--up N,..] [--att N,W] [--out 9.6|4.8|2.4] [--p P (1024)] [--steps N (3)] [--infer] [--native] [--old] [--save FILE]: the 2.4 um net's cost on random data; a traced AdamW step
   (or a forward pass), its memory plan and time. --native: the crop comes at the scan's voxel and is brought to 2.4 um on the card; else 1024^3 of u8. --old: the 9.6 um net at P / 4. --save: the last answer of --infer, f32
   Without a GPU: MCUDA_DRY=1 NWC_VRAM_CLAMP=0 NWC_VRAM=31000M NWC_PLAN=recompute NWC_TUNE=0 NWC_SEARCH=0 (the plan and an estimated time only) */
#include <time.h>
#include "net24.h"
#include "up24.h"
static double now(void) { struct timespec t; return clock_gettime(CLOCK_MONOTONIC, &t), (double)t.tv_sec + 1e-9 * (double)t.tv_nsec; }
static void ints(int *a, const char *s) { for (int i = 0; i < 6; i++) a[i] = s && *s ? (int)strtol(s, (char **)&s, 10) : 0, s += s && *s == ','; }
int main(int argc, char **argv)
{
    net24_cfg c = {{16, 64, 128, 256, 320, 0}, {0, 1, 2, 2, 3, 0}, {0, 1, 1, 1, 0, 0}};
    int64_t P = 1024;
    int steps = 3, infer = 0, native = 0, old = 0;
    const char *save = nullptr;
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i], *v = i + 1 < argc ? argv[i + 1] : "";
        if (!strcmp(a, "--infer")) infer = 1;
        else if (!strcmp(a, "--native")) native = 1;
        else if (!strcmp(a, "--old")) old = 1;
        else if (!strcmp(a, "--save")) save = v, i++;
        else if (!strcmp(a, "--w")) ints(c.w, v), i++;
        else if (!strcmp(a, "--down")) ints(c.down, v), i++;
        else if (!strcmp(a, "--up")) ints(c.up, v), i++;
        else if (!strcmp(a, "--att")) c.att[0] = atoi(v), c.att[1] = strchr(v, ',') ? atoi(strchr(v, ',') + 1) : 384, i++;
        else if (!strcmp(a, "--out")) c.out = !strcmp(v, "2.4") ? 2 : !strcmp(v, "4.8"), i++;
        else if (!strcmp(a, "--p")) P = atoll(v), i++;
        else if (!strcmp(a, "--steps")) steps = atoi(v), i++;
        else return fprintf(stderr, "bench24: %s?\n", a), 2;
    }
    const int64_t Q = P >> (2 - c.out), n = old ? Q : native ? U24_N : P, xs[5] = {1, 1, n, n, n}, qs[5] = {1, 1, Q, Q, Q};
    uint8_t *x = nt_host_alloc((size_t)(n * n * n)), *t = nt_host_alloc((size_t)(Q * Q * Q));
    uint32_t r = 1;
    for (int64_t i = 0; i < n * n * n; i++) r = r * 1664525u + 1013904223u, x[i] = (uint8_t)(r >> 24);
    for (int64_t i = 0; i < Q * Q * Q; i++) t[i] = x[i] > 250 ? 255 : 1;
    float *W = calloc((size_t)(P * U24_N), sizeof *W), *z = nt_host_alloc((size_t)(Q * Q * Q) * sizeof *z), loss = 0;
    up24_axis(W, (int)P, U24_N, 20.3, 2.4 / 9.362, 4);
    nt *g = nullptr;
    nt_opt o = {0};
    nt_step_begin(), (void)(old ? ink_net(nt_full(NT_F32, 5, qs, 0)) : ink_net24(nt_full(NT_F32, 5, (int64_t[]){1, 1, P, P, P}, 0), &c)), nt_step_end();
    int64_t np = 0;
    for (int i = 0; i < PR.n; i++) np += nt_numel(PR.p[i]);
    if (!infer) nt_opt_init(&o, NT_ADAMW, PR.n, PR.p), o.lr = 1e-4, g = calloc((size_t)PR.n, sizeof *g);
    printf("%.1f M parameters, %.2f T multiply-adds forward\n", (double)np / 1e6, N24_MAC / 1e12);
    for (int s = 0; s < steps; s++) {
        const double t0 = now();
        nt_step_begin();
        nt h = nt_cast(nt_input_ref(NT_U8, native && !old ? 3 : 5, native && !old ? xs + 2 : xs, x), NT_F32);
        if (native && !old) { nt w = nt_input(NT_F32, 2, (int64_t[]){P, U24_N}, W); h = nt_reshape(up24_apply(h, (nt[]){w, w, w}), 5, (int64_t[]){1, 1, P, P, P}); }
        h = nt_muls(nt_adds(h, -100), 1. / 40);
        nt y = old ? ink_net(h) : ink_net24(h, &c);
        if (c.out == 2) y = nt_reshape(nt_pixel_shuffle(y, (int[]){2, 2, 2}), 5, qs);
        if (infer) nt_out(nt_sigmoid(y), z);
        else {
            nt T = nt_cast(nt_input_ref(NT_U8, 5, qs, t), NT_F32), m = nt_reshape(nt_cast(nt_gt(T, nt_const(0)), NT_F32), 4, (int64_t[]){1, Q, Q, Q});
            nt L = nt_soft_bce_dice(y, nt_muls(nt_relu(nt_adds(T, -1)), 1. / 254), m, 1, 1);
            nt_grad(L, PR.n, PR.p, g), nt_opt_step(&o, g), nt_out(L, &loss);
        }
        nt_step_end();
        const nt_mem_info i = nt_mem_last();
        printf("step %d: %.0f ms, loss %.6f; arena %.1f GB, live %.1f, params %.2f, %d recomputed, %d offloaded, estimate %.2f s of which %.2f for that\n", s, (now() - t0) * 1e3, (double)loss, (double)i.arena / 1e9,
               (double)i.live / 1e9, (double)i.params / 1e9, i.recompute, i.offload, i.step_s, i.extra_s), fflush(stdout);
    }
    if (save && infer) {
        FILE *f = fopen(save, "wb");
        if (!f || fwrite(z, sizeof *z, (size_t)(Q * Q * Q), f) != (size_t)(Q * Q * Q) || fclose(f)) return fprintf(stderr, "bench24: cannot write %s\n", save), 1;
    }
    return 0;
}
