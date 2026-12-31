/* uwgpu.cu: uwfield.c's fsolve on the GPU: conjugate gradients on (A + unary) x = b, a seven-point stencil with weights of its own on every link, one multigrid V-cycle a step (damped Jacobi, 2 before and 2 after; constant prolongation).
   The levels' weights are made by the processor. The same steps as there; sums in double. */
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#define OM .7f
struct glev { int nz, ny, nx; const float *w0, *w1, *w2, *u, *di; };
/* b - A x at a cell (b null: A x); a neighbour that is not there is the cell itself */
__device__ __forceinline__ float ax(const glev &l, const float *x, int z, int y, int c)
{
    const int P = l.ny * l.nx, i = (z * l.ny + y) * l.nx + c; const float v = x[i]; float a = l.u[i] * v;
    if (z + 1 < l.nz) a += l.w0[i] * (v - x[i + P]);
    if (z) a += l.w0[i - P] * (v - x[i - P]);
    if (y + 1 < l.ny) a += l.w1[i] * (v - x[i + l.nx]);
    if (y) a += l.w1[i - l.nx] * (v - x[i - l.nx]);
    if (c + 1 < l.nx) a += l.w2[i] * (v - x[i + 1]);
    if (c) a += l.w2[i - 1] * (v - x[i - 1]);
    return a;
}
#define CELL const int c = blockIdx.x * 128 + threadIdx.x, y = blockIdx.y, z = blockIdx.z; if (c >= l.nx) return; const int i = (z * l.ny + y) * l.nx + c
__global__ void k_apply(glev l, const float *x, const float *b, float *o, int minus) { CELL; const float a = ax(l, x, z, y, c); o[i] = minus ? b[i] - a : a; }
__global__ void k_first(glev l, const float *b, float *o) { CELL; o[i] = OM * l.di[i] * b[i]; }
__global__ void k_sweep(glev l, const float *x, const float *b, float *o) { CELL; o[i] = x[i] + OM * l.di[i] * (b[i] - ax(l, x, z, y, c)); }
__global__ void k_down(glev l, glev f, const float *x, const float *fb, float *b)   /* l: the coarse one */
{
    CELL; float s = 0;
    for (int q = 0; q < 8; q++) { const int Z = 2 * z + (q >> 2), Y = 2 * y + (q >> 1 & 1), X = 2 * c + (q & 1); if (Z < f.nz && Y < f.ny && X < f.nx) s += fb[(Z * f.ny + Y) * f.nx + X] - ax(f, x, Z, Y, X); }
    b[i] = s;
}
__global__ void k_up(glev l, glev g, const float *gx, float *x) { CELL; if (l.di[i] > 0) x[i] += gx[(z / 2 * g.ny + y / 2) * g.nx + c / 2]; }
enum { NS = 1 << 16 };
__global__ void k_dot(const float *a, const float *b, long long n, double *s) { const int t = blockIdx.x * 256 + threadIdx.x; double v = 0; for (long long i = t; i < n; i += NS) v += (double)a[i] * b[i]; s[t] = v; }
__global__ void k_axpy(float *a, const float *b, float k, const float *ap, float *d, float k2, glev l) { CELL; a[i] += k * b[i]; d[i] += k2 * ap[i]; }
__global__ void k_xpay(float *a, const float *b, float k, glev l) { CELL; a[i] = b[i] + k * a[i]; }

static int NL; static glev L[16]; static float *LX[16], *LB[16], *LR[16]; static double *S, *H; static bool bad; static float *PX, *PR, *PP, *PA_; static size_t HELD;   /* what lies on the card stays there between calls: a grid of the same size takes its place */
extern "C" { void uw_gpubeat(const char *s); }
#define AT(s) uw_gpubeat("gpu: " s)
static void ok(cudaError_t e, const char *s) { if (e != cudaSuccess && !bad) fprintf(stderr, "uwgpu: %s: %s\n", s, cudaGetErrorString(e)), bad = true; }
static dim3 grid(const glev &l) { return dim3((l.nx + 127) / 128, l.ny, l.nz); }
static double dot(const float *a, const float *b, long long n) { AT("sum"); k_dot<<<NS / 256, 256>>>(a, b, n, S); ok(cudaMemcpy(H, S, NS * sizeof(double), cudaMemcpyDeviceToHost), "sum"); double s = 0; for (int i = 0; i < NS; i++) s += H[i]; return s; }
static void sweep(int k) { k_sweep<<<grid(L[k]), 128>>>(L[k], LX[k], LB[k], LR[k]); float *t = LX[k]; LX[k] = LR[k], LR[k] = t; }
static void cycle(int k)
{
    const bool last = k == NL - 1; k_first<<<grid(L[k]), 128>>>(L[k], LB[k], LX[k]); for (int i = 1; i < (last ? 40 : 2); i++) sweep(k); if (last) return;
    k_down<<<grid(L[k + 1]), 128>>>(L[k + 1], L[k], LX[k], LB[k], LB[k + 1]); cycle(k + 1); k_up<<<grid(L[k]), 128>>>(L[k], L[k + 1], LX[k + 1], LX[k]); sweep(k), sweep(k);
}
static void send(const float *d, const float *h, size_t n) { AT("to the card"); if (!bad) ok(cudaMemcpy((void *)d, h, n * 4, cudaMemcpyHostToDevice), "to the card"); }
static void drop(void) { for (int k = 0; k < NL; k++) { cudaFree((void *)L[k].w0), cudaFree((void *)L[k].w1), cudaFree((void *)L[k].w2), cudaFree((void *)L[k].u), cudaFree((void *)L[k].di), cudaFree(LX[k]), cudaFree(LB[k]), cudaFree(LR[k]); } cudaFree(PX), cudaFree(PR), cudaFree(PP), cudaFree(PA_), cudaFree(S), free(H); HELD = 0; }
static float *put(const float *h, size_t n) { float *d = nullptr; ok(cudaMalloc(&d, n * 4), "memory"); if (h && !bad) ok(cudaMemcpy(d, h, n * 4, cudaMemcpyHostToDevice), "to the card"); return d; }
/* n: sizes, w: 5 pointers a level (three weights, unary, inverse diagonal). X: the start, and the answer. Steps taken, or -1: no card, or not enough memory on it; X is then as it was */
extern "C" int uwgpu_solve(int nl, const long long (*n)[3], float *const (*w)[5], float *X, const float *RH, int ncg, double tol, double *left, int same)   /* same: the links' weights are those of the last call */
{
    static int have = -1; if (have < 0) { int c = 0; const char *e = getenv("UW_GPU"); have = (!e || *e != '0') && cudaGetDeviceCount(&c) == cudaSuccess && c > 0; } if (!have) return -1;
    const size_t m = (size_t)n[0][0] * n[0][1] * n[0][2]; AT("a new grid"); if (HELD && (HELD != m || NL != nl || L[0].nz != n[0][0] || L[0].ny != n[0][1])) drop();
    if (!HELD) {
        size_t fr = 0, al = 0, tot = 0; AT("how much memory"); if (cudaMemGetInfo(&fr, &al) != cudaSuccess) return -1; for (int k = 0; k < nl; k++) tot += (k ? 8 : 7) * 4 * (size_t)(n[k][0] * n[k][1] * n[k][2]); tot += 4 * 4 * m + (64 << 20); if (tot > fr) return -1;
        bad = false, same = 0, NL = nl; H = (double *)malloc(NS * sizeof(double)); ok(cudaMalloc(&S, NS * sizeof(double)), "memory");
        for (int k = 0; k < nl; k++) { const size_t q = (size_t)(n[k][0] * n[k][1] * n[k][2]); L[k] = {(int)n[k][0], (int)n[k][1], (int)n[k][2], put(nullptr, q), put(nullptr, q), put(nullptr, q), put(nullptr, q), put(nullptr, q)}; LX[k] = put(nullptr, q), LB[k] = k ? put(nullptr, q) : nullptr, LR[k] = put(nullptr, q); }
        PX = put(nullptr, m), PR = put(nullptr, m), PP = put(nullptr, m), PA_ = put(nullptr, m); HELD = m;
    }
    for (int k = 0; k < nl; k++) { const size_t q = (size_t)(n[k][0] * n[k][1] * n[k][2]); if (!same) send(L[k].w0, w[k][0], q), send(L[k].w1, w[k][1], q), send(L[k].w2, w[k][2], q); send(L[k].u, w[k][3], q), send(L[k].di, w[k][4], q); }
    float *x = PX, *r = PR, *p = PP, *ap = PA_; send(x, X, m), send(r, RH, m); const glev l = L[0]; const dim3 g = grid(l); int j = 0; double rz = 0, r0 = 0, q = 0;
    if (!bad) {
        k_apply<<<g, 128>>>(l, x, r, r, 1); ok(cudaMemset(p, 0, 4 * m), "zero");
        for (; j < ncg && !bad; j++) {
            AT("a cycle"); float *keep = LB[0]; LB[0] = r; cycle(0); LB[0] = keep; q = dot(LX[0], r, (long long)m); if (!j) r0 = q; if (!(q > 0) || q < tol * r0) break;
            k_xpay<<<g, 128>>>(p, LX[0], j ? (float)(q / rz) : 0, l); rz = q; k_apply<<<g, 128>>>(l, p, nullptr, ap, 0); const double pap = dot(p, ap, (long long)m); if (!(pap > 0)) break;
            const float a = (float)(q / pap); k_axpy<<<g, 128>>>(x, p, a, ap, r, -a, l);
        }
        AT("from the card"); if (!bad) ok(cudaMemcpy(X, x, 4 * m, cudaMemcpyDeviceToHost), "from the card");
    }
    AT("done"); if (bad) drop(); *left = q / (r0 + 1e-300); return bad ? -1 : j;
}

/* uwalong.c's solve: conjugate gradients with the diagonal alone before them, on a list of links for each unknown (p: where its links begin; g: to whom, how strong; dg: the sum of all its weights, those to fixed ones too) */
struct tlnk { int to; float w; };
#define ROW const long long i = (long long)blockIdx.x * 256 + threadIdx.x; if (i >= n) return
__global__ void t_mul(long long n, const long long *p, const tlnk *g, const float *dg, const float *d, float *y) { ROW; float t = dg[i] * d[i]; const long long e1 = p[i + 1]; for (long long e = p[i]; e < e1; e++) t -= g[e].w * d[g[e].to]; y[i] = t; }
/* the sums and what follows from them stay on the card, so that a round's steps run without a wait for the processor (another program on the card makes each wait some ms). c: r z, the first of them, the step, the turn */
__global__ void t_some(const double *s, double *o) { const int t = threadIdx.x; double v = 0; for (int i = t * (NS / 256); i < (t + 1) * (NS / 256); i++) v += s[i]; o[t] = v; }
__global__ void t_sum(const double *o, double *c, int what, double tol) { if (threadIdx.x) return; double v = 0; for (int i = 0; i < 256; i++) v += o[i]; if (what == 0) c[0] = c[1] = v, c[2] = c[3] = 0; else if (what == 1) c[2] = v > 0 && c[0] > tol * c[1] ? c[0] / v : 0; else c[3] = c[0] > 0 ? v / c[0] : 0, c[0] = v; }
__global__ void t_step(long long n, const double *c, const float *d, const float *y, const float *dg, float *b, float *r, float *z) { ROW; const float al = (float)c[2]; b[i] += al * d[i]; const float v = r[i] - al * y[i]; r[i] = v; z[i] = v / dg[i]; }
__global__ void t_dir(long long n, const double *c, const float *z, float *d) { ROW; d[i] = z[i] + (float)c[3] * d[i]; }
static struct { long long *p; tlnk *g; float *dg, *d, *y, *b, *r, *z; double *s; } TC;   /* s: NS parts of a sum, 256 of those, the four */
static void tdrop(void) { cudaFree(TC.p), cudaFree(TC.g), cudaFree(TC.dg), cudaFree(TC.d), cudaFree(TC.y), cudaFree(TC.b), cudaFree(TC.r), cudaFree(TC.z), cudaFree(TC.s); TC = {}; }
static void tdot(const float *a, const float *b, long long n, int what, double tol) { k_dot<<<NS / 256, 256>>>(a, b, n, TC.s); t_some<<<1, 256>>>(TC.s, TC.s + NS); t_sum<<<1, 1>>>(TC.s + NS, TC.s + NS + 256, what, tol); }
/* round 0 sends where the links begin, the rounds after it only what has changed; steps 0: all of it off the card. r: what is left over; b: the change that is sought. Steps taken, or -1 as above */
extern "C" int uwgpu_ties(int round, long long n, const long long *p, const void *g, const float *dg, const float *r, float *b, int steps, double tol, double *left, double *first)
{
    if (!steps) { if (TC.p) tdrop(); return 0; }
    static int have = -1; if (have < 0) { int c = 0; const char *e = getenv("UW_GPU"); have = (!e || *e != '0') && cudaGetDeviceCount(&c) == cudaSuccess && c > 0; } if (!have || n < 1) return -1;
    const size_t f = 4 * (size_t)n, lk = sizeof(tlnk) * (size_t)p[n];
    if (!round) {
        size_t fr = 0, al = 0; if (cudaMemGetInfo(&fr, &al) != cudaSuccess || 6 * f + lk + 8 * (size_t)(n + 1) + ((size_t)256 << 20) > fr) return -1; bad = false; ok(cudaMalloc(&TC.s, (NS + 260) * sizeof(double)), "memory"); ok(cudaMalloc(&TC.g, lk + 8), "memory"), ok(cudaMalloc(&TC.p, 8 * (size_t)(n + 1)), "memory");
        float **q[6] = {&TC.dg, &TC.d, &TC.y, &TC.b, &TC.r, &TC.z}; for (int k = 0; k < 6; k++) ok(cudaMalloc(q[k], f), "memory"); if (!bad) ok(cudaMemcpy(TC.p, p, 8 * (size_t)(n + 1), cudaMemcpyHostToDevice), "to the card");
    } else if (!TC.p) return -1;
    AT("ties to the card"); if (!bad) ok(cudaMemcpy(TC.g, g, lk, cudaMemcpyHostToDevice), "to the card"), ok(cudaMemcpy(TC.dg, dg, f, cudaMemcpyHostToDevice), "to the card"), ok(cudaMemcpy(TC.r, r, f, cudaMemcpyHostToDevice), "to the card"), ok(cudaMemset(TC.b, 0, f), "zero"), ok(cudaMemset(TC.d, 0, f), "zero"), ok(cudaMemset(TC.y, 0, f), "zero");
    const int B = (int)((n + 255) / 256); double *c = TC.s + NS + 256, h[4] = {0}; const double z4[4] = {0};
    if (!bad) {
        ok(cudaMemcpy(c, z4, sizeof z4, cudaMemcpyHostToDevice), "zero"); t_step<<<B, 256>>>(n, c, TC.d, TC.y, TC.dg, TC.b, TC.r, TC.z); tdot(TC.r, TC.z, n, 0, tol); t_dir<<<B, 256>>>(n, c, TC.z, TC.d);
        for (int j = 0; j < steps; j++) { t_mul<<<B, 256>>>(n, TC.p, TC.g, TC.dg, TC.d, TC.y); tdot(TC.d, TC.y, n, 1, tol); t_step<<<B, 256>>>(n, c, TC.d, TC.y, TC.dg, TC.b, TC.r, TC.z); tdot(TC.r, TC.z, n, 2, tol); t_dir<<<B, 256>>>(n, c, TC.z, TC.d); }
        AT("ties from the card"); ok(cudaMemcpy(h, c, sizeof h, cudaMemcpyDeviceToHost), "from the card"); if (!bad) ok(cudaMemcpy(b, TC.b, f, cudaMemcpyDeviceToHost), "from the card");
    }
    AT("done"); *left = h[0], *first = h[1]; if (bad || !(h[0] == h[0])) { tdrop(); return -1; } return steps;
}
