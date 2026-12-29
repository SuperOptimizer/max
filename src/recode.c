/* recode: chunks of 128^3 of a scan as volcomp at another quality:  recode SRC Q OUT [THREADS (16)] < CHUNKS
   CHUNKS: "z y x" a line, in chunks of 128. OUT: a zarr v3 array of SRC's shape, a file a chunk (OUT/c/z/y/x; its zarr.json is written too); a chunk that is all 0 is left out and reads as 0, one that is there is
   left alone. Every chunk is decoded again and compared: the last line gives their number, bytes, correlation, mean and largest difference; ends with 1 if one could not be read or written, or if the correlation is under .99. */
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include "nt_data.h"
#include "../third_party/volcomp/volcomp.h"
enum { C = 128, V = C * C * C };
static pthread_mutex_t MU = PTHREAD_MUTEX_INITIALIZER;
static nt_arr *A;
static const char *OUT;
static float Q;
static int64_t (*L)[3], N, NEXT;
static int64_t DONE, ZERO, THERE, BYTES, BAD, MAXD;
static double S[6], SD;   /* voxels, sum a, b, aa, bb, ab; the differences */
static void *work(void *v)
{
    (void)v;
    uint8_t *a = malloc(V), *b = malloc(V), *e = malloc(VOLCOMP_ENCODE_BOUND);
    for (;;) {
        pthread_mutex_lock(&MU);
        const int64_t i = NEXT < N ? NEXT++ : -1;
        pthread_mutex_unlock(&MU);
        if (i < 0) break;
        char p[1200], t[1300];
        struct stat sb;
        snprintf(p, sizeof p, "%s/c/%lld/%lld/%lld", OUT, (long long)L[i][0], (long long)L[i][1], (long long)L[i][2]);
        if (!stat(p, &sb)) { pthread_mutex_lock(&MU), THERE++, pthread_mutex_unlock(&MU); continue; }
        size_t k = 0;
        int bad = nt_arr_read(A, (int64_t[]){L[i][0] * C, L[i][1] * C, L[i][2] * C, C, C, C}, NT_D_U8, a) != 0;
        if (bad) fprintf(stderr, "recode: %s: %s\n", p, nt_data_error());
        int64_t any = 0;
        if (!bad) for (int64_t j = 0; j < V; j++) any |= a[j];
        if (!bad && !any) { pthread_mutex_lock(&MU), ZERO++, pthread_mutex_unlock(&MU); continue; }
        bad = bad || volcomp_encode(a, Q, e, VOLCOMP_ENCODE_BOUND, &k) || volcomp_decode(e, k, b, V);
        double s[6] = {V}, d = 0;
        int64_t m = 0;
        if (!bad) {
            for (int64_t j = 0; j < V; j++) {
                const double x = a[j], y = b[j];
                const int64_t w = llabs((long long)a[j] - b[j]);
                s[1] += x, s[2] += y, s[3] += x * x, s[4] += y * y, s[5] += x * y, d += (double)w, m = w > m ? w : m;
            }
            snprintf(t, sizeof t, "%s/c/%lld", OUT, (long long)L[i][0]), mkdir(t, 0777);
            snprintf(t, sizeof t, "%s/c/%lld/%lld", OUT, (long long)L[i][0], (long long)L[i][1]), mkdir(t, 0777);
            snprintf(t, sizeof t, "%s.part", p);
            FILE *f = fopen(t, "wb");
            bad = !f;
            if (f) { bad = fwrite(e, 1, k, f) != k; bad |= fclose(f) != 0; }
            bad = bad || rename(t, p);
            if (bad) fprintf(stderr, "recode: cannot write %s\n", p);
        }
        pthread_mutex_lock(&MU);
        if (bad) BAD++;
        else {
            DONE++, BYTES += (int64_t)k, SD += d, MAXD = m > MAXD ? m : MAXD;
            for (int j = 0; j < 6; j++) S[j] += s[j];
        }
        pthread_mutex_unlock(&MU);
    }
    free(a), free(b), free(e);
    return nullptr;
}
int main(int argc, char **argv)
{
    if (argc < 4) return fprintf(stderr, "usage: recode SRC Q OUT [THREADS] < CHUNKS\n"), 2;
    if (!(A = nt_arr_open(argv[1]))) return fprintf(stderr, "recode: %s\n", nt_data_error()), 1;
    Q = (float)atof(argv[2]), OUT = argv[3];
    const int T = argc > 4 ? atoi(argv[4]) : 16;
    if (!(Q == 0 || (Q >= 1 && Q <= 255)) || T < 1 || T > 256) return fprintf(stderr, "recode: Q 0 or 1 to 255, THREADS 1 to 256\n"), 2;
    int64_t n[3], cap = 0;
    nt_arr_shape(A, n), nt_arr_cache(A, 0);
    for (long long z, y, x; scanf("%lld %lld %lld", &z, &y, &x) == 3; N++) {
        if (N == cap && !(L = realloc(L, sizeof *L * (size_t)(cap = cap ? 2 * cap : 1024)))) return 1;
        L[N][0] = z, L[N][1] = y, L[N][2] = x;
    }
    if (!feof(stdin)) return fprintf(stderr, "recode: not three numbers a line\n"), 2;
    char p[1200];
    mkdir(OUT, 0777), snprintf(p, sizeof p, "%s/c", OUT), mkdir(p, 0777), snprintf(p, sizeof p, "%s/zarr.json", OUT);
    FILE *f = fopen(p, "w");
    if (!f) return fprintf(stderr, "recode: cannot write %s\n", p), 1;
    fprintf(f, "{\"zarr_format\":3,\"node_type\":\"array\",\"shape\":[%lld,%lld,%lld],\"data_type\":\"uint8\",\"chunk_grid\":{\"name\":\"regular\",\"configuration\":{\"chunk_shape\":[128,128,128]}},"
               "\"chunk_key_encoding\":{\"name\":\"default\",\"configuration\":{\"separator\":\"/\"}},\"fill_value\":0,\"codecs\":[{\"name\":\"volcomp\",\"configuration\":{\"q\":%g}}],\"attributes\":{},\"dimension_names\":[\"z\",\"y\",\"x\"]}\n",
            (long long)n[0], (long long)n[1], (long long)n[2], (double)Q);
    if (fclose(f)) return 1;
    pthread_t t[256];
    for (int i = 0; i < T; i++) pthread_create(&t[i], nullptr, work, nullptr);
    for (int i = 0; i < T; i++) pthread_join(t[i], nullptr);
    const double c = S[0] > 0 ? (S[5] - S[1] * S[2] / S[0]) / sqrt(fmax((S[3] - S[1] * S[1] / S[0]) * (S[4] - S[2] * S[2] / S[0]), 1e-9)) : 1;
    printf("recode: %lld chunks, %lld written at q %g, %lld bytes, %lld there, %lld empty, %lld bad; r %.5f, difference %.3f, at most %lld\n", (long long)N, (long long)DONE, (double)Q, (long long)BYTES,
           (long long)THERE, (long long)ZERO, (long long)BAD, c, S[0] > 0 ? SD / S[0] : 0, (long long)MAXD);
    return BAD || c < .99;
}
