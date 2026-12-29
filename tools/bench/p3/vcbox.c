/* vcbox ZARR Z Y X NZ NY NX OUT [THREADS [A B]]: a raw u8 box of a local zarr read by nwc's nt_arr (the organisers' vc-delta3d copies, lossless; volcomp and plain ones too); 0 outside the array and where a chunk or shard is missing. OUT is written in place (a memory file will do).
   A B: only the box's planes A .. B - 1, into an OUT that has the whole box's size and may hold other planes already (they stay).
   Build: mcc -std=c23 -O2 -march=native -D_GNU_SOURCE -I nwc/include vcbox.c libnwc.a and its libraries (docs/wsm.md, "The whole scroll as pieces") */
#include <fcntl.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>
#include "nt_data.h"
static nt_arr *A;
static int64_t O[3], N[3], Z0;   /* O, N: of what is read; Z0: its first plane in OUT */
static uint8_t *M;
static _Atomic int64_t next;
static _Atomic int bad;
static int64_t lo(int d, int64_t i) { const int64_t f = (O[d] + 511) / 512 * 512 - O[d]; return i <= 0 ? 0 : f + (i - 1) * 512 < N[d] ? f + (i - 1) * 512 : N[d]; }   /* pieces that end where shards of 512 do */
static int64_t cnt(int d) { int64_t i = 1; while (lo(d, i) < N[d]) i++; return i; }
static void *work(void *u)
{
    const int64_t c[3] = {cnt(0), cnt(1), cnt(2)}, all = c[0] * c[1] * c[2];
    uint8_t *b = malloc(512l * 512 * 512);
    for (int64_t k; b && !bad && (k = atomic_fetch_add(&next, 1)) < all;) {
        const int64_t i[3] = {k / c[2] / c[1], k / c[2] % c[1], k % c[2]};
        int64_t q[6], a[3];
        for (int d = 0; d < 3; d++) a[d] = lo(d, i[d]), q[d] = O[d] + a[d], q[3 + d] = lo(d, i[d] + 1) - a[d];
        if (q[3] <= 0 || q[4] <= 0 || q[5] <= 0) continue;
        if (nt_arr_read(A, q, NT_D_U8, b)) { fprintf(stderr, "vcbox: at %lld %lld %lld: %s\n", (long long)q[0], (long long)q[1], (long long)q[2], nt_data_error()), bad = 1; break; }
        for (int64_t z = 0; z < q[3]; z++) for (int64_t y = 0; y < q[4]; y++) memcpy(M + ((Z0 + a[0] + z) * N[1] + a[1] + y) * N[2] + a[2], b + (z * q[4] + y) * q[5], (size_t)q[5]);
    }
    if (!b) bad = 1;
    return free(b), u;
}
int main(int c, char **v)
{
    if (c < 9) return fprintf(stderr, "usage: vcbox ZARR Z Y X NZ NY NX OUT [THREADS]\n"), 2;
    for (int d = 0; d < 3; d++) O[d] = atoll(v[2 + d]), N[d] = atoll(v[5 + d]);
    if (O[0] < 0 || O[1] < 0 || O[2] < 0) return fprintf(stderr, "vcbox: the box begins before the array\n"), 2;
    const int64_t n = N[0] * N[1] * N[2], A0 = c > 11 ? atoll(v[10]) : 0, B0 = c > 11 ? atoll(v[11]) : N[0];
    if (A0 < 0 || B0 > N[0] || A0 >= B0) return fprintf(stderr, "vcbox: planes %lld .. %lld of %lld\n", (long long)A0, (long long)B0, (long long)N[0]), 2;
    const int T = c > 9 ? atoi(v[9]) : 24, f = open(v[8], O_RDWR | O_CREAT | (c > 11 ? 0 : O_TRUNC), 0644);
    if (!(A = nt_arr_open(v[1]))) return fprintf(stderr, "vcbox: %s\n", nt_data_error()), 1;
    if (f < 0 || ftruncate(f, n) || (M = mmap(nullptr, (size_t)n, PROT_READ | PROT_WRITE, MAP_SHARED, f, 0)) == MAP_FAILED) return perror(v[8]), 1;
    Z0 = A0, O[0] += A0, N[0] = B0 - A0;
    nt_arr_cache(A, 4ll << 30);
    pthread_t t[256];
    for (int i = 0; i < T; i++) pthread_create(t + i, nullptr, work, nullptr);
    for (int i = 0; i < T; i++) pthread_join(t[i], nullptr);
    if (bad) fprintf(stderr, "vcbox: %s\n", nt_data_error());
    return munmap(M, (size_t)n), close(f), bad;
}
