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
