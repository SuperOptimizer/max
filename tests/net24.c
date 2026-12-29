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
    return (void)argv, bad != 0;
}
