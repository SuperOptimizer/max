/* net24.h: attention given to a net leaves its answer as it was until trained, and so do the coarse levels' own answers; the norm counts the cells with scan alone, against a plain computation */
#include "../src/net24.h"
enum { P = 128, Q = P / 4 };
static float X[P * P * P], A[Q * Q * Q], B[Q * Q * Q];
static void run(const char *spec, float *o)
{
    if (net24_parse(spec) || net24_out("2.4")) exit(2);
    nt_step_begin(), nt_out(pool24(ink_net24(nt_input_ref(NT_F32, 5, (int64_t[]){1, 1, P, P, P}, X), &N24), &N24), o), nt_step_end();
}
static double diff(void) { double d = 0; for (int i = 0; i < Q * Q * Q; i++) d = fmax(d, fabs((double)(A[i] - B[i]))); return d; }
#define OK(c, ...) (printf(__VA_ARGS__), puts((c) ? "  ok" : "  FAILED"), bad += !(c))
int main(int argc, char **argv)
{
    int bad = 0;
    uint32_t r = 1;
    for (int i = 0; i < P * P * P; i++) r = r * 1664525u + 1013904223u, X[i] = (float)(r >> 8) / 8388608.f - 1.f;
    const char *n = "8,8,16,16,16,16/0,1,1,1,1,1/0,0,1,1,1,0", *t = "8,8,16,16,16,16/0,1,1,1,1,1/0,0,1,1,1,0/2,48";
    FILE *f;
    if (argc > 1) {   /* the second process: the first one's file, which knows nothing of the attention's parameters, and its answer */
        N24_HEADS = 1, run(t, B);
        if (nt_load("out/net24test.nwc") || !(f = fopen("out/net24test.ans", "rb")) || fread(A, sizeof A, 1, f) != 1) return 3;
        fclose(f), run(t, B);
        const double d = diff();
        return OK(d < 1e-4, "attention just given, coarse answers beside: largest difference %.2g", d), bad != 0;
    }
    run(n, A);
    if (nt_save("out/net24test.nwc") || !(f = fopen("out/net24test.ans", "wb")) || fwrite(A, sizeof A, 1, f) != 1 || fclose(f)) return 3;
    /* the norm alone: 8 groups over cells with scan */
    static float x[8 * 16 * 16 * 16], a[8 * 16 * 16 * 16], m[16 * 16 * 16];
    for (int i = 0; i < 8 * 4096; i++) r = r * 1664525u + 1013904223u, x[i] = i % 16 < 10 ? (float)(r >> 8) / 8388608.f : 0;
    for (int i = 0; i < 4096; i++) m[i] = i % 16 < 10;
    double mu = 0, sq = 0;
    for (int i = 0; i < 4096; i++) if (m[i] > 0) mu += (double)x[i], sq += (double)x[i] * (double)x[i];
    mu /= 2560, sq = sqrt(sq / 2560 - mu * mu + 1e-5);
    nt_step_begin();
    N24_MASK[0] = nt_input_ref(NT_F32, 5, (int64_t[]){1, 1, 16, 16, 16}, m);
    for (int l = 1; l < 6; l++) N24_MASK[l] = nullptr;
    nt h = nt_input_ref(NT_F32, 5, (int64_t[]){1, 8, 16, 16, 16}, x);
    PR.k = PR.n = PR.nadd = 0, PR.name = "norm";
    nt_out(an(h), a), nt_step_end();
    double w = 0;
    for (int i = 0; i < 4096; i++) if (m[i] > 0) { const double v = ((double)x[i] - mu) / sq; w = fmax(w, fabs(v / (1 + exp(-v)) - (double)a[i])); }
    OK(w < 1e-4, "the norm over the cells with scan alone: largest error %.2g", w);
    /* the norm by channels' sums (N24_NORM 1) against the one by groups (0): the answer and every parameter's gradient, a third of the cube without scan, all parameters moved off their start */
    for (int i = 0; i < P * P * P; i++) if (i % P > 84) X[i] = 0;
    static nt gr[512]; static float *G[2][512]; float L[2];
    PR.k = PR.n = PR.nadd = 0, PR.na[0] = PR.na[1] = PR.na[2] = 0, PR.name = "both", N24_HEADS = 0;
    run(n, A);
    for (int i = 0; i < PR.n; i++) { const int64_t k = nt_numel(PR.p[i]); float *v = malloc(4 * (size_t)k); nt_param_get(PR.p[i], v); for (int64_t j = 0; j < k; j++) r = r * 1664525u + 1013904223u, v[j] += nt_rank(PR.p[i]) == 1 ? .3f * ((float)(r >> 8) / 8388608.f - 1.f) : 0; nt_param_set(PR.p[i], v), free(v); }
    for (int w1 = 0; w1 < 2; w1++) {
        N24_NORM = w1;
        nt_step_begin(); nt y = ink_net24(nt_input_ref(NT_F32, 5, (int64_t[]){1, 1, P, P, P}, X), &N24), l = nt_mean_all(nt_square(nt_adds(y, -.3)));
        nt_grad(l, PR.n, PR.p, gr), nt_out(l, &L[w1]), nt_out(pool24(y, &N24), w1 ? B : A);
        for (int i = 0; i < PR.n; i++) nt_out(nt_cast(gr[i], NT_F32), G[w1][i] = malloc(4 * (size_t)nt_numel(PR.p[i])));
        nt_step_end();
    }
    double ab = 0, aa = 0, bb = 0, worst = 1, all = 0; int at = 0, still = 0;
    for (int i = 0; i < PR.n; i++) for (int64_t j = 0; j < nt_numel(PR.p[i]); j++) all += (double)G[0][i][j] * (double)G[0][i][j];
    for (int i = 0; i < PR.n; i++) {
        double x0 = 0, x1 = 0, x2 = 0; for (int64_t j = 0; j < nt_numel(PR.p[i]); j++) { const double u = (double)G[0][i][j], v = (double)G[1][i][j]; x0 += u * v, x1 += u * u, x2 += v * v; }
        ab += x0, aa += x1, bb += x2; if (x1 < 1e-12 * all) still++; else if (x0 / sqrt(x1 * x2 + 1e-300) < worst) worst = x0 / sqrt(x1 * x2), at = i;
    }
    const double d = diff();
    OK(d < 1e-4 && fabs((double)(L[0] - L[1])) < 1e-5 * (double)L[0], "the norm by channels' sums: loss %.7f against %.7f, largest difference of an answer %.2g", (double)L[1], (double)L[0], d);
    OK(ab / sqrt(aa * bb) > .999999 && worst > .9999 && fabs(sqrt(bb / aa) - 1) < 1e-4, "its gradient: cosine %.9f, length %.7f, the worst of %d parameters %.7f (number %d; %d have none: a number added before a norm of its channel alone)", ab / sqrt(aa * bb), sqrt(bb / aa), PR.n, worst, at, still);
    return (void)argv, bad != 0;
}
