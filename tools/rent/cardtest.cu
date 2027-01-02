/* cardtest.cu: is a rented card sound?   cardtest CARD [SECONDS [GB_LEFT_FREE]]
   memory: nearly all of it is written with a number made from its address, read back, then the same with every bit turned
   sums:   the same long chain of multiply-adds over and over for SECONDS (20); every round must give the same bits; its speed at the start and at the end (a hot card slows down)
   copies: 256 MB to the card and back, compared, with their speed
   SPOIL=mem, sum or copy in the environment puts one wrong bit in, to see that the test finds it.
   Prints one line `card N ok|BAD ...` with the figures; code 1 if anything was wrong. */
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
typedef unsigned long long u64;
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static void ck(cudaError_t e, const char *w) { if (e != cudaSuccess) { printf("BAD %s: %s\n", w, cudaGetErrorString(e)); exit(1); } }
__host__ __device__ __forceinline__ u64 mix(u64 x) { x ^= x >> 31; x *= 0x9E3779B97F4A7C15ull; x ^= x >> 29; x *= 0xBF58476D1CE4E5B9ull; return x ^ x >> 32; }
enum { T = 256, B = 4096, L = T * B };   /* threads of a launch */
__global__ void k_put(u64 *p, u64 n, u64 key, u64 inv) { for (u64 i = blockIdx.x * (u64)T + threadIdx.x; i < n; i += L) p[i] = mix(i + key) ^ inv; }
__global__ void k_see(const u64 *p, u64 n, u64 key, u64 inv, unsigned *bad) { unsigned b = 0; for (u64 i = blockIdx.x * (u64)T + threadIdx.x; i < n; i += L) b += p[i] != (mix(i + key) ^ inv); if (b) atomicAdd(bad, b); }
__global__ void k_sum(unsigned *o, int rounds)
{
    const unsigned t = blockIdx.x * T + threadIdx.x; float a = 1 + t * 1e-7f, b = 1.1f + t * 1e-7f, c = 1.2f, d = 1.3f;
    for (int i = 0; i < rounds; i++) { a = fmaf(a, .9999f, b * 1e-4f); b = fmaf(b, .9998f, c * 2e-4f); c = fmaf(c, .9997f, d * 3e-4f); d = fmaf(d, .9996f, a * 4e-4f); }
    o[t] = __float_as_uint(a) ^ __float_as_uint(b) * 3 ^ __float_as_uint(c) * 5 ^ __float_as_uint(d) * 7;
}
__global__ void k_same(const unsigned *a, const unsigned *b, unsigned *bad) { const unsigned t = blockIdx.x * T + threadIdx.x; if (a[t] != b[t]) atomicAdd(bad, 1u); }
int main(int c, char **v)
{
    const char *sp = getenv("SPOIL"); if (!sp) sp = "";
    const int dev = c > 1 ? atoi(v[1]) : 0; const double secs = c > 2 ? atof(v[2]) : 20, keep = c > 3 ? atof(v[3]) : .6; enum { MB = 1 << 20 };
    printf("card %d ", dev); fflush(stdout);
    ck(cudaSetDevice(dev), "open"); size_t fr = 0, all = 0; ck(cudaMemGetInfo(&fr, &all), "memory info");
    unsigned *bad; ck(cudaMalloc((void **)&bad, 4), "malloc"); ck(cudaMemset(bad, 0, 4), "memset");
    /* memory, in pieces of 1 GB */
    u64 *p[256]; int n = 0; const size_t G = (size_t)1 << 30; while (n < 256 && (double)fr - (n + 1.) * G > keep * G && cudaMalloc((void **)&p[n], G) == cudaSuccess) n++;
    unsigned mem = 0; double t = now();
    for (int r = 0; r < 2; r++) { const u64 inv = r ? ~0ull : 0;
        for (int i = 0; i < n; i++) k_put<<<B, T>>>(p[i], G / 8, (u64)i << 40, inv);
        if (*sp == 'm' && r && n) { u64 w; cudaMemcpy(&w, p[n - 1] + 12345, 8, cudaMemcpyDeviceToHost); w ^= 1ull << 40; cudaMemcpy(p[n - 1] + 12345, &w, 8, cudaMemcpyHostToDevice); }
        for (int i = 0; i < n; i++) k_see<<<B, T>>>(p[i], G / 8, (u64)i << 40, inv, bad);
        ck(cudaDeviceSynchronize(), "memory test"); }
    ck(cudaMemcpy(&mem, bad, 4, cudaMemcpyDeviceToHost), "copy"); const double tm = now() - t; for (int i = 0; i < n; i++) cudaFree(p[i]);
    /* copies */
    const size_t H = 256 * (size_t)MB; u64 *h, *g, *d; ck(cudaMallocHost((void **)&h, H), "host memory"); ck(cudaMallocHost((void **)&g, H), "host memory"); ck(cudaMalloc((void **)&d, H), "malloc");
    for (size_t i = 0; i < H / 8; i++) h[i] = mix(i + 77);
    double up = 0, down = 0; int cp = 0; for (int r = 0; r < 4; r++) { memset(g, 0, H); t = now(); ck(cudaMemcpy(d, h, H, cudaMemcpyHostToDevice), "copy up"); double q = H / (now() - t) / 1e9; if (q > up) up = q;
        t = now(); ck(cudaMemcpy(g, d, H, cudaMemcpyDeviceToHost), "copy down"); q = H / (now() - t) / 1e9; if (q > down) down = q; if (*sp == 'c' && r == 2) g[999] ^= 8; cp += memcmp(g, h, H) != 0; }
    /* sums */
    unsigned *a, *b, sum = 0; ck(cudaMalloc((void **)&a, L * 4), "malloc"); ck(cudaMalloc((void **)&b, L * 4), "malloc"); ck(cudaMemset(bad, 0, 4), "memset");
    const int R = 20000; k_sum<<<B, T>>>(a, R); ck(cudaDeviceSynchronize(), "sums");
    const double t0 = now(); double first = 0, last = 0; int rounds = 0;
    if (*sp == 's') { unsigned w; cudaMemcpy(&w, a + 77, 4, cudaMemcpyDeviceToHost); w ^= 1; cudaMemcpy(a + 77, &w, 4, cudaMemcpyHostToDevice); }
    while (now() - t0 < secs || rounds < 8) { t = now(); k_sum<<<B, T>>>(b, R); k_same<<<B, T>>>(a, b, bad); ck(cudaDeviceSynchronize(), "sums"); const double f = 8. * L * (double)R / (now() - t) / 1e12; if (rounds < 4) first += f / 4; last = rounds ? last * .8 + f * .2 : f; rounds++; }
    ck(cudaMemcpy(&sum, bad, 4, cudaMemcpyDeviceToHost), "copy");
    const int ok = n && !mem && !cp && !sum;
    printf("%s memory_gb=%d of %.1f wrong=%u memory_gbs=%.0f sums_wrong=%u rounds=%d tflops=%.1f->%.1f copy_gbs=%.1f/%.1f copies_wrong=%d\n", ok ? "ok" : "BAD", n, all / (double)G, mem, 4. * n * G / tm / 1e9, sum, rounds, first, last, up, down, cp);
    return !ok;
}
