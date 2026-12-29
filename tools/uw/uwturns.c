/* uw turns UMB OUTDIR NODES... [--native 4] [--step 5] [--gap 40] [--jump 1.2] [--volume NAME] [--name PREFIX] [--min 1] [--list 1]
   surfaces from uw sheets --nodes: one tifxyz a turn. NODES: blocks of z, in order, neighbours sharing some slices; a block's numbers are brought onto the one before by the
   whole number most of the crossings they share say (how many: printed), and each keeps its own half of what they share.
   A turn: the crossings of one number, once round the centre line from angle 0 (+x); the sheet goes on in the next number at angle 0. OUTDIR/PREFIXNNN/{x,y,z}.tif (float32, voxels of
   the scan's full resolution: --native times the level's; -1: nothing there) and meta.json: a row every --step level voxels of z, a column every --step of the turn's median arc.
   Holes: none is filled but gaps along the turn of up to --gap voxels of arc whose ends agree (within --jump of the arc's length); where the radius jumps by more than that the surface is torn.
   --min: square cm of the smallest turn kept. --list 1: only the table. OUTDIR/turns.tsv: number, name, cm2, share of its grid that is there, median radius, z from, z to. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include "uwout.h"
#include "uwpar.h"
#include "uwzarr.h"
typedef struct { int64_t za, nz; int nt, sg; int64_t *ray; float *r; int *no; int off; int64_t za0, za1; } blk;
static void *xt(size_t n) { void *p = malloc(n ? n : 1); if (!p) fprintf(stderr, "uw turns: no memory for %.2f GB\n", (double)n / 1e9), exit(1); return p; }
static int rd_blk(const char *p, blk *b)
{
    FILE *f = fopen(p, "rb");
    long long za, nz;
    if (!f || fscanf(f, "uwx1 %lld %lld %d %d", &za, &nz, &b->nt, &b->sg) != 4 || fgetc(f) != '\n') return 0;
    b->za = za, b->nz = nz;
    const size_t rn = (size_t)(nz * b->nt);
    b->ray = xt(8 * (rn + 1));
    if (fread(b->ray, 8, rn + 1, f) != rn + 1) return 0;
    const size_t n = (size_t)b->ray[rn];
    b->r = xt(4 * n), b->no = xt(4 * n);
    const int ok = fread(b->r, 4, n, f) == n && fread(b->no, 4, n, f) == n;
    fclose(f);
    return ok;
}
static double (*TU)[3];
static int nTU;
static void centre(double z, double c[2])
{
    int i = 0;
    while (i + 1 < nTU && TU[i + 1][0] < z) i++;
    const double w = i + 1 < nTU && TU[i + 1][0] > TU[i][0] ? fmin(1, fmax(0, (z - TU[i][0]) / (TU[i + 1][0] - TU[i][0]))) : 0;
    for (int a = 0; a < 2; a++) c[a] = TU[i][1 + a] + (w > 0 ? w * (TU[i + 1][1 + a] - TU[i][1 + a]) : 0);
}
static blk *BK;
static int nB, tNT, tLO, tN, SGN = -1;
static int64_t zMIN, zMAX;   /* z nodes, in steps of 8 */
static double NAT = 4, STEP = 5, GAP = 40, JUMP = 1.2, MINA = 1;
static const char *OUTD, *VOLN = "", *PRE = "t";
static int LIST;
typedef struct { double area, there, rmed; int64_t z0, z1; int kept; } tinfo;
static tinfo *INF;
static int fcmpt(const void *a, const void *b) { const float x = *(const float *)a, y = *(const float *)b; return (x > y) - (x < y); }
static int tif(const char *p, const float *v, uint32_t w, uint32_t h)
{
    FILE *f = fopen(p, "wb");
    if (!f) return 0;
    const uint32_t n = w * h * 4;
    const struct { uint16_t tag, type; uint32_t cnt, val; } e[10] = {{256, 4, 1, w}, {257, 4, 1, h}, {258, 3, 1, 32}, {259, 3, 1, 1}, {262, 3, 1, 1}, {273, 4, 1, 134}, {277, 3, 1, 1}, {278, 4, 1, h}, {279, 4, 1, n}, {339, 3, 1, 3}};
    const uint32_t ifd = 8, zero = 0;
    const uint16_t ne = 10;
    int ok = fwrite("II*\0", 1, 4, f) == 4 && fwrite(&ifd, 4, 1, f) == 1 && fwrite(&ne, 2, 1, f) == 1 && fwrite(e, 12, 10, f) == 10 && fwrite(&zero, 4, 1, f) == 1 && fwrite(v, 4, (size_t)w * h, f) == (size_t)w * h;
    uw_end(f, p);
    return ok;
}
static int64_t grid_of(int num, float *R, int64_t *A0, int64_t *A1)   /* the radius of the crossings of one number, [Zn][NT], -1: none */
{
    const int NT = tNT;
    const int64_t Zn = zMAX - zMIN + 1;
    int64_t cnt = 0, a0 = Zn, a1 = -1;
    for (int64_t i = 0; i < Zn * NT; i++) R[i] = -1;
    for (int b = 0; b < nB; b++) {
        const blk *K = BK + b;
        for (int64_t z = K->za0; z < K->za1; z++) {
            const int64_t q = z - K->za / 8;
            float last = -1;
            for (int t = 0; t < NT; t++) {
                float best = -1;
                for (int64_t i = K->ray[q * NT + t]; i < K->ray[q * NT + t + 1]; i++) if (K->no[i] + K->off == num && (best < 0 || (last > 0 && fabsf(K->r[i] - last) < fabsf(best - last)))) best = K->r[i];
                if (best > 0) { last = R[(z - zMIN) * NT + t] = best, cnt++; if (z - zMIN < a0) a0 = z - zMIN; if (z - zMIN > a1) a1 = z - zMIN; }
            }
        }
    }
    *A0 = a0, *A1 = a1;
    return cnt;
}
static void turn(int64_t it, void *v)
{
    (void)v;
    const int num = tLO + (int)it, NT = tNT;
    const int64_t Zn = zMAX - zMIN + 1;
    float *R = xt(4 * (size_t)(Zn * NT)), *med = xt(4 * (size_t)NT), *tmp = xt(4 * (size_t)Zn);
    int64_t a0, a1, cnt = grid_of(num, R, &a0, &a1);
    tinfo *I = INF + it;
    if (cnt < 100) goto out;
    /* gaps along the turn, then tears */
    for (int64_t z = a0; z <= a1; z++) {
        float *r = R + z * NT;
        for (int t = 0, p = -1; t < NT; t++) if (r[t] > 0) {
            const double arc = p < 0 ? 0 : (t - p) * 2 * M_PI / NT * r[t];
            if (p >= 0 && t - p > 1 && arc < GAP && fabsf(r[t] - r[p]) < JUMP * arc) for (int k = p + 1; k < t; k++) r[k] = r[p] + (r[t] - r[p]) * (float)(k - p) / (float)(t - p);
            p = t;
        }
    }
    float mr = 0;
    for (int t = 0; t < NT; t++) { int n = 0; for (int64_t z = a0; z <= a1; z++) if (R[z * NT + t] > 0) tmp[n++] = R[z * NT + t]; if (n) qsort(tmp, (size_t)n, 4, fcmpt), med[t] = tmp[n / 2]; else med[t] = -1; }
    { int n = 0; float *q = xt(4 * (size_t)NT); for (int t = 0; t < NT; t++) if (med[t] > 0) q[n++] = med[t]; qsort(q, (size_t)n, 4, fcmpt), mr = q[n / 2], free(q); }
    /* the columns: even steps of the median turn's arc */
    double *A = xt(8 * (size_t)(NT + 1));
    A[0] = 0;
    for (int t = 0; t < NT; t++) { const double a = med[t] > 0 ? med[t] : mr, b = med[(t + 1) % NT] > 0 ? med[(t + 1) % NT] : mr, d = 2 * M_PI / NT; A[t + 1] = A[t] + sqrt(a * b * d * d + (fabs(b - a) < JUMP * a * d ? (b - a) * (b - a) : 0)); }
    const int w = (int)(A[NT] / STEP), h = (int)((double)(a1 - a0) * 8 / STEP) + 1;
    if (w < 2 || h < 2) { free(A); goto out; }
    float *X[3];
    for (int k = 0; k < 3; k++) { X[k] = xt(4 * (size_t)w * (size_t)h); for (int64_t i = 0; i < (int64_t)w * h; i++) X[k][i] = -1; }
    int64_t n = 0;
    double bb[6] = {1e30, 1e30, 1e30, -1e30, -1e30, -1e30};
    for (int j = 0; j < h; j++) {
        const double zv = j * STEP / 8, z = (double)(zMIN + a0) * 8 + j * STEP;
        const int64_t z0 = a0 + (int64_t)zv, z1 = z0 < a1 ? z0 + 1 : z0;
        const float fz = (float)(zv - floor(zv));
        double c[2];
        centre(z, c);
        for (int i = 0, t = 0; i < w; i++) {
            const double s = i * STEP;
            while (t + 1 < NT && A[t + 1] <= s) t++;
            const float ft = (float)((s - A[t]) / (A[t + 1] - A[t]));
            const int t1 = t + 1 < NT ? t + 1 : t;
            const float p[4] = {R[z0 * NT + t], R[z0 * NT + t1], R[z1 * NT + t], R[z1 * NT + t1]};
            if (!(p[0] > 0 && p[1] > 0 && p[2] > 0 && p[3] > 0)) continue;
            const double arc = 2 * M_PI / NT * p[0], lim = fmax(4, JUMP * arc), limz = 12;
            if (fabsf(p[0] - p[1]) > lim || fabsf(p[2] - p[3]) > lim || fabsf(p[0] - p[2]) > limz + 16 * (z0 != z1) || fabsf(p[1] - p[3]) > limz + 16 * (z0 != z1)) continue;
            const double r = (1 - fz) * ((1 - ft) * p[0] + ft * p[1]) + fz * ((1 - ft) * p[2] + ft * p[3]), th = 2 * M_PI * (t + ft) / NT;
            const double q[3] = {(c[1] + r * cos(th)) * NAT, (c[0] + r * sin(th)) * NAT, z * NAT};
            for (int k = 0; k < 3; k++) X[k][(int64_t)j * w + i] = (float)q[k], bb[k] = fmin(bb[k], q[k]), bb[3 + k] = fmax(bb[3 + k], q[k]);
            n++;
        }
    }
    const double cm = STEP * 9.6e-4;
    *I = (tinfo){(double)n * cm * cm, (double)n / ((double)w * h), mr, (zMIN + a0) * 8, (zMIN + a1) * 8, 0};
    if (I->area >= MINA && !LIST) {
        char p[1300];
        const char *NM[3] = {"x.tif", "y.tif", "z.tif"};
        snprintf(p, sizeof p, "%s/%s%03d", OUTD, PRE, num);
#ifdef _WIN32
        mkdir(p);
#else
        mkdir(p, 0755);
#endif
        int ok = 1;
        for (int k = 0; k < 3; k++) snprintf(p, sizeof p, "%s/%s%03d/%s", OUTD, PRE, num, NM[k]), ok &= tif(p, X[k], (uint32_t)w, (uint32_t)h);
        snprintf(p, sizeof p, "%s/%s%03d/meta.json", OUTD, PRE, num);
        FILE *f = fopen(p, "w");
        if (!ok || !f) fprintf(stderr, "uw turns: cannot write %s\n", p), exit(1);
        fprintf(f, "{\"format\": \"tifxyz\", \"type\": \"seg\", \"uuid\": \"%s%03d\", \"name\": \"%s%03d\", \"scale\": [%g, %g], \"bbox\": [[%.3f, %.3f, %.3f], [%.3f, %.3f, %.3f]], \"area_vx2\": %.1f, \"area_cm2\": %.3f, \"turn\": %d, \"volume\": \"%s\"}\n",
                PRE, num, PRE, num, 1 / (STEP * NAT), 1 / (STEP * NAT), bb[0], bb[1], bb[2], bb[3], bb[4], bb[5], (double)n * STEP * STEP * NAT * NAT, I->area, num, VOLN);
        uw_end(f, p), I->kept = 1;
    }
    for (int k = 0; k < 3; k++) free(X[k]);
    free(A);
out:
    free(R), free(med), free(tmp);
}
static int join_blocks(void)
{
    if (!nB) return fprintf(stderr, "uw turns: no blocks\n"), 2;
    tNT = BK[0].nt;
    for (int b = 0; b < nB; b++) {
        blk *K = BK + b;
        K->za0 = K->za / 8, K->za1 = K->za0 + K->nz;
        if (!b) continue;
        blk *P = K - 1;
        const int64_t a = K->za0, e = P->za / 8 + P->nz;
        if (K->nt != tNT || K->sg != P->sg || a <= P->za / 8 || a >= e) return fprintf(stderr, "uw turns: block %d does not follow the one before\n", b), 1;
        static int64_t H[4001];
        memset(H, 0, sizeof H);
        int64_t all = 0;
        for (int64_t z = a; z < e; z++) for (int t = 0; t < tNT; t++) {
            const int64_t p = (z - P->za / 8) * tNT + t, k = (z - K->za / 8) * tNT + t;
            int64_t j = K->ray[k];
            for (int64_t i = P->ray[p]; i < P->ray[p + 1]; i++) {
                while (j + 1 < K->ray[k + 1] && fabsf(K->r[j + 1] - P->r[i]) <= fabsf(K->r[j] - P->r[i])) j++;
                if (j < K->ray[k + 1] && fabsf(K->r[j] - P->r[i]) < 2) { const int d = P->no[i] - K->no[j]; all++; if (abs(d) <= 2000) H[d + 2000]++; }
            }
        }
        int m = 0;
        for (int i = 0; i < 4001; i++) if (H[i] > H[m]) m = i;
        K->off = P->off + m - 2000;
        const int64_t mid = (a + e) / 2;
        P->za1 = mid, K->za0 = mid;
        printf("uw turns: z %lld: %.1f %% of %lld crossings shared by both blocks have one number (%.1f %% a turn off)\n", (long long)mid * 8, 100. * (double)H[m] / (double)(all ? all : 1), (long long)all,
               100. * (double)((m ? H[m - 1] : 0) + (m < 4000 ? H[m + 1] : 0)) / (double)(all ? all : 1));
    }
    zMIN = BK[0].za0, zMAX = BK[nB - 1].za1 - 1;
    int lo = INT32_MAX, hi = INT32_MIN;
    for (int b = 0; b < nB; b++) for (int64_t i = 0, n = BK[b].ray[BK[b].nz * tNT]; i < n; i++) { const int q = BK[b].no[i] + BK[b].off; if (q < lo) lo = q; if (q > hi) hi = q; }
    tLO = lo, tN = hi - lo + 1, INF = calloc((size_t)tN, sizeof *INF);
    if (tN > 100000) return fprintf(stderr, "uw turns: %d numbers?\n", tN), 1;
    return 0;
}
int cmd_turns(int argc, char **argv)
{
    if (argc < 5) return fprintf(stderr, "usage: uw turns UMB OUTDIR NODES... [options]: the head of uwturns.c\n"), 2;
    FILE *f = fopen(argv[2], "r");
    TU = xt(sizeof *TU * 100000);
    while (f && nTU < 100000 && fscanf(f, "%lf %lf %lf", TU[nTU], TU[nTU] + 1, TU[nTU] + 2) == 3) nTU++;
    if (!nTU) return fprintf(stderr, "uw turns: no centre line in %s\n", argv[2]), 1;
    fclose(f), OUTD = argv[3], BK = calloc((size_t)argc, sizeof *BK);
    for (int i = 4; i < argc; i++) {
        const char *v = i + 1 < argc ? argv[i + 1] : "";
        if (strncmp(argv[i], "--", 2)) { if (!rd_blk(argv[i], BK + nB++)) return fprintf(stderr, "uw turns: %s is no file of uw sheets --nodes\n", argv[i]), 1; continue; }
        if (!strcmp(argv[i], "--native")) NAT = atof(v); else if (!strcmp(argv[i], "--step")) STEP = atof(v); else if (!strcmp(argv[i], "--gap")) GAP = atof(v); else if (!strcmp(argv[i], "--jump")) JUMP = atof(v);
        else if (!strcmp(argv[i], "--volume")) VOLN = v; else if (!strcmp(argv[i], "--name")) PRE = v; else if (!strcmp(argv[i], "--min")) MINA = atof(v); else if (!strcmp(argv[i], "--list")) LIST = atoi(v);
        else return fprintf(stderr, "uw turns: option %s\n", argv[i]), 2;
        i++;
    }
    { const int e = join_blocks(); if (e) return e; }
#ifdef _WIN32
    mkdir(OUTD);
#else
    mkdir(OUTD, 0755);
#endif
    uw_par_for(tN, turn, nullptr);
    char p[1300];
    snprintf(p, sizeof p, "%s/turns.tsv", OUTD);
    if (!(f = fopen(p, "w"))) return fprintf(stderr, "uw turns: cannot write %s\n", p), 1;
    fprintf(f, "turn\tname\tcm2\tthere\tradius\tz_from\tz_to\n");
    double tot = 0, kept = 0;
    int n = 0;
    for (int i = 0; i < tN; i++) { const tinfo *I = INF + i; tot += I->area; if (I->area < MINA) continue; kept += I->area, n++; fprintf(f, "%d\t%s%03d\t%.2f\t%.3f\t%.0f\t%lld\t%lld\n", tLO + i, PRE, tLO + i, I->area, I->there, I->rmed * NAT, (long long)(I->z0 * NAT), (long long)(I->z1 * NAT)); }
    uw_end(f, p);
    printf("uw turns: %d turns of %g cm2 and more, %.0f cm2 of %.0f in all -> %s\n", n, MINA, kept, tot, OUTD);
    return 0;
}

/* uw canvas UMB OUTDIR NODES... --ct ZARR [--px 2] [--depth 3] [--min 1] [--jump 1.2] [--volume NAME]
   the turns laid out flat, one picture a turn: columns the turn's median arc from angle 0, rows z, a pixel every --px voxels of the CT's level. OUTDIR/NNN.ct: the CT on the surface (the brightest mean of 3 voxels within --depth
   voxels of it along the ray; 0: nothing there or no papyrus), NNN.joins: 1 .. 255, the smoothness of the joins (no measure of a turn being right: it cannot see one that is missing): the share, around it, of crossings whose sheet goes on to all four neighbouring rays without a jump and
   has the next turns beside it at a sheet's distance. OUTDIR/canvas.tsv: turn, width, height, median radius, z of row 0, share of pixels there, share with joins over half smooth.
   --raw 1: NNN.raw besides: "uwr1 Z0 NZ NT\n", radii (float32, slices of 8 voxels x angles; -1: none), then the smoothness, a byte each. */
typedef struct { float *R; uint8_t *C; double *A; int64_t a0, a1; int w, h; float mr; uint8_t *ct, *su; } ctn;
static ctn *CT_;
static double PX = 2;
static int DEP = 3, RAW;
static uint8_t *BOX;
static int64_t BO[3], BN[3];
static void lay1(int64_t it, void *v)   /* a number's grid and its columns */
{
    (void)v;
    const int NT = tNT;
    const int64_t Zn = zMAX - zMIN + 1;
    ctn *K = CT_ + it;
    float *R = K->R = xt(4 * (size_t)(Zn * NT));
    if (grid_of(tLO + (int)it, R, &K->a0, &K->a1) < 400) { free(R), K->R = nullptr; return; }
    float *med = xt(4 * (size_t)NT), *tmp = xt(4 * (size_t)(Zn + NT));
    int n = 0;
    for (int t = 0; t < NT; t++) { n = 0; for (int64_t z = K->a0; z <= K->a1; z++) if (R[z * NT + t] > 0) tmp[n++] = R[z * NT + t]; if (n) qsort(tmp, (size_t)n, 4, fcmpt), med[t] = tmp[n / 2]; else med[t] = -1; }
    n = 0;
    for (int t = 0; t < NT; t++) if (med[t] > 0) tmp[n++] = med[t];
    qsort(tmp, (size_t)n, 4, fcmpt), K->mr = tmp[n / 2], K->A = xt(8 * (size_t)(NT + 1)), K->A[0] = 0;
    for (int t = 0; t < NT; t++) { const double a = med[t] > 0 ? med[t] : K->mr, b = med[(t + 1) % NT] > 0 ? med[(t + 1) % NT] : K->mr, d = 2 * M_PI / NT; K->A[t + 1] = K->A[t] + sqrt(a * b * d * d + (fabs(b - a) < JUMP * a * d ? (b - a) * (b - a) : 0)); }
    K->w = (int)(K->A[NT] / PX), K->h = (int)((double)(K->a1 - K->a0) * 8 / PX) + 1;
    free(med), free(tmp);
}
/* the sheet goes from a to b (one step on): with the step before (p -> a) and the one after (b -> q), where there are any, a lean is no jump */
static int goes(float p, float a, float b, float q)
{
    if (!(a > 0 && b > 0)) return 0;
    const float d = b - a;
    if (fabsf(d) < 5) return 1;
    if (fabsf(d) > 40) return 0;
    const float e = p > 0 ? a - p : d + 99, f = q > 0 ? q - b : d + 99;
    return fminf(fabsf(e - d), fabsf(f - d)) < 4 + .15f * fabsf(d);
}
static float rz(const float *R, int64_t z, int t) { return z < 0 || z > zMAX - zMIN ? -1 : R[z * tNT + t]; }
static void sure1(int64_t it, void *v)
{
    (void)v;
    const int NT = tNT;
    const int64_t Zn = zMAX - zMIN + 1;
    ctn *K = CT_ + it;
    if (!K->R) return;
    const float *U = it + 1 < tN ? K[1].R : nullptr, *D = it ? K[-1].R : nullptr;
    float *g = xt(4 * (size_t)(Zn * NT)), *h = xt(4 * (size_t)(Zn * NT));
    for (int64_t z = 0; z < Zn; z++) for (int t = 0; t < NT; t++) {
        const int64_t i = z * NT + t;
        const float r = K->R[i];
        g[i] = 0;
        if (!(r > 0)) continue;
        /* (a turn's own columns end at angle 0: there the neighbour is the next number) */
        const float *L = t ? K->R : SGN > 0 ? D : U, *N = t + 1 < NT ? K->R : SGN > 0 ? U : D;
        const float zm = rz(K->R, z - 1, t), zp = rz(K->R, z + 1, t), tm = L ? L[z * NT + (t + NT - 1) % NT] : -1, tp = N ? N[z * NT + (t + 1) % NT] : -1;
        const int ok = (z == 0 || goes(zp, r, zm, rz(K->R, z - 2, t))) + (z == Zn - 1 || goes(zm, r, zp, rz(K->R, z + 2, t))) + goes(tp, r, tm, t > 1 ? K->R[i - 2] : -1) + goes(tm, r, tp, t + 2 < NT ? K->R[i + 2] : -1);
        const float u = U && U[i] > 0 ? U[i] - r : -1, d = D && D[i] > 0 ? r - D[i] : -1;
        g[i] = (ok == 4 ? 1 : ok == 3 ? .5f : 0) * ((u > 4 && u < 60 ? .5f : .15f) + (d > 4 && d < 60 ? .5f : .15f));
    }
    const int ht = 12, hz = 5;   /* the mean around: 25 rays, 11 slices */
    for (int64_t z = 0; z < Zn; z++) { double s = 0; for (int t = -ht; t <= ht; t++) s += g[z * NT + (t + NT) % NT]; for (int t = 0; t < NT; t++) h[z * NT + t] = (float)s, s += g[z * NT + (t + ht + 1) % NT] - g[z * NT + (t - ht + NT) % NT]; }
    K->C = xt((size_t)(Zn * NT));
    for (int t = 0; t < NT; t++) for (int64_t z = 0; z < Zn; z++) { double s = 0; int n = 0; for (int64_t q = z - hz; q <= z + hz; q++) if (q >= 0 && q < Zn) s += h[q * NT + t], n++; s /= n * (2 * ht + 1); K->C[z * NT + t] = (uint8_t)(1 + 254 * fmin(1, fmax(0, s))); }
    free(g), free(h);
}
static float cta(double z, double y, double x)
{
    const int64_t i = (int64_t)floor(z) - BO[0], j = (int64_t)floor(y) - BO[1], k = (int64_t)floor(x) - BO[2];
    if (i < 0 || j < 0 || k < 0 || i + 1 >= BN[0] || j + 1 >= BN[1] || k + 1 >= BN[2]) return 0;
    const float a = (float)(z - floor(z)), b = (float)(y - floor(y)), c = (float)(x - floor(x));
    const uint8_t *p = BOX + (i * BN[1] + j) * BN[2] + k, *q = p + BN[1] * BN[2];
    const int64_t n = BN[2];
    return (1 - a) * ((1 - b) * ((1 - c) * p[0] + c * p[1]) + b * ((1 - c) * p[n] + c * p[n + 1])) + a * ((1 - b) * ((1 - c) * q[0] + c * q[1]) + b * ((1 - c) * q[n] + c * q[n + 1]));
}
static void shade(int64_t it, void *v)
{
    const double *lim = v;
    const int NT = tNT;
    ctn *K = CT_ + it;
    if (!K->R) return;
    for (int j = 0; j < K->h; j++) {
        const double z = (double)(zMIN + K->a0) * 8 + j * PX, zv = z / 8 - (double)zMIN;
        if (z < lim[0] || z >= lim[1]) continue;
        const int64_t z0 = (int64_t)zv, z1 = z0 < K->a1 ? z0 + 1 : z0;
        const float fz = (float)(zv - (double)z0);
        double c[2];
        centre(z, c);
        for (int i = 0, t = 0; i < K->w; i++) {
            const double s = i * PX;
            while (t + 1 < NT && K->A[t + 1] <= s) t++;
            const float ft = (float)((s - K->A[t]) / (K->A[t + 1] - K->A[t]));
            const int t1 = t + 1 < NT ? t + 1 : t;
            const float p[4] = {K->R[z0 * NT + t], K->R[z0 * NT + t1], K->R[z1 * NT + t], K->R[z1 * NT + t1]}, wt[4] = {(1 - fz) * (1 - ft), (1 - fz) * ft, fz * (1 - ft), fz * ft};
            /* what is there of the four corners, if it is one sheet */
            float r = 0, w = 0, lo = 1e9f, hi = 0;
            for (int k = 0; k < 4; k++) if (p[k] > 0) r += wt[k] * p[k], w += wt[k], lo = fminf(lo, p[k]), hi = fmaxf(hi, p[k]);
            if (w < .25f) continue;
            if (hi - lo > 5 && !((!(p[0] > 0 && p[2] > 0) || goes(rz(K->R, z0 - 1, t), p[0], p[2], rz(K->R, z1 + 1, t))) && (!(p[1] > 0 && p[3] > 0) || goes(rz(K->R, z0 - 1, t1), p[1], p[3], rz(K->R, z1 + 1, t1)))
                && (!(p[0] > 0 && p[1] > 0) || goes(t ? K->R[z0 * NT + t - 1] : -1, p[0], p[1], t1 + 1 < NT ? K->R[z0 * NT + t1 + 1] : -1)) && (!(p[2] > 0 && p[3] > 0) || goes(t ? K->R[z1 * NT + t - 1] : -1, p[2], p[3], t1 + 1 < NT ? K->R[z1 * NT + t1 + 1] : -1)))) continue;
            r /= w;
            const double th = 2 * M_PI * (t + ft) / NT, sn = sin(th), cs = cos(th);
            float V[2 * 8 + 3], best = 0;
            for (int d = -DEP - 1; d <= DEP + 1; d++) V[d + DEP + 1] = cta(z, c[0] + (r + d) * sn, c[1] + (r + d) * cs);
            for (int d = 0; d < 2 * DEP + 1; d++) best = fmaxf(best, (V[d] + V[d + 1] + V[d + 2]) / 3);
            const int64_t o = (int64_t)j * K->w + i;
            if (best < 1) continue;   /* outside the scan's mask */
            K->ct[o] = (uint8_t)lrintf(best), K->su[o] = K->C[z0 * NT + t];
        }
    }
}
int cmd_canvas(int argc, char **argv);
int cmd_canvas(int argc, char **argv)
{
    if (argc < 5) return fprintf(stderr, "usage: uw canvas UMB OUTDIR NODES... --ct ZARR [options]: uwturns.c\n"), 2;
    const char *ctp = nullptr;
    FILE *f = fopen(argv[2], "r");
    TU = xt(sizeof *TU * 100000);
    while (f && nTU < 100000 && fscanf(f, "%lf %lf %lf", TU[nTU], TU[nTU] + 1, TU[nTU] + 2) == 3) nTU++;
    if (!nTU) return fprintf(stderr, "uw canvas: no centre line in %s\n", argv[2]), 1;
    fclose(f), OUTD = argv[3], BK = calloc((size_t)argc, sizeof *BK);
    for (int i = 4; i < argc; i++) {
        const char *v = i + 1 < argc ? argv[i + 1] : "";
        if (strncmp(argv[i], "--", 2)) { if (!rd_blk(argv[i], BK + nB++)) return fprintf(stderr, "uw canvas: %s is no file of uw sheets --nodes\n", argv[i]), 1; continue; }
        if (!strcmp(argv[i], "--ct")) ctp = v; else if (!strcmp(argv[i], "--raw")) RAW = atoi(v); else if (!strcmp(argv[i], "--px")) PX = atof(v); else if (!strcmp(argv[i], "--depth")) DEP = atoi(v) > 8 ? 8 : atoi(v); else if (!strcmp(argv[i], "--min")) MINA = atof(v); else if (!strcmp(argv[i], "--jump")) JUMP = atof(v); else if (!strcmp(argv[i], "--volume")) VOLN = v;
        else return fprintf(stderr, "uw canvas: option %s\n", argv[i]), 2;
        i++;
    }
    zarr *Z = ctp ? zarr_open(ctp) : nullptr;
    if (!Z) return fprintf(stderr, "uw canvas: no CT\n"), 1;
    { const int e = join_blocks(); if (e) return e; }
    SGN = BK[0].sg;
#ifdef _WIN32
    mkdir(OUTD);
#else
    mkdir(OUTD, 0755);
#endif
    CT_ = calloc((size_t)tN + 2, sizeof *CT_), CT_++;
    uw_par_for(tN, lay1, nullptr), uw_par_for(tN, sure1, nullptr);
    for (int i = 0; i < tN; i++) if (CT_[i].R) { const size_t n = (size_t)CT_[i].w * (size_t)CT_[i].h; CT_[i].ct = calloc(n, 1), CT_[i].su = calloc(n, 1); if (!CT_[i].ct || !CT_[i].su) return fprintf(stderr, "uw canvas: no memory\n"), 1; }
    const int64_t *sh = zarr_shape(Z);
    for (double z = (double)zMIN * 8; z <= (double)zMAX * 8; z += 64) {
        double lim[2] = {z, z + 64}, c[2], rm = 0, lo[2] = {1e9, 1e9}, hi[2] = {0, 0};
        for (int i = 0; i < tN; i++) if (CT_[i].R) for (int64_t k = (int64_t)(z / 8) - zMIN; k <= (int64_t)(z / 8) - zMIN + 8 && k <= zMAX - zMIN; k += 4) for (int t = 0; t < tNT; t += 4) if (CT_[i].R[k * tNT + t] > rm) rm = CT_[i].R[k * tNT + t];
        for (int k = 0; k < 2; k++) { centre(z + 64 * k, c); for (int a = 0; a < 2; a++) lo[a] = fmin(lo[a], c[a] - rm - 60), hi[a] = fmax(hi[a], c[a] + rm + 60); }
        BO[0] = (int64_t)z, BN[0] = 66;
        for (int a = 0; a < 2; a++) { BO[1 + a] = (int64_t)fmax(0, lo[a]); const int64_t e = (int64_t)fmin((double)sh[1 + a], hi[a]); BN[1 + a] = e - BO[1 + a]; }
        BOX = xt((size_t)(BN[0] * BN[1] * BN[2]));
        if (zarr_read(Z, BO, BN, BOX)) return fprintf(stderr, "uw canvas: CT read failed at z %g\n", z), 1;
        uw_par_for(tN, shade, lim), free(BOX);
    }
    char p[1300];
    snprintf(p, sizeof p, "%s/canvas.tsv", OUTD);
    FILE *T = fopen(p, "w");
    if (!T) return fprintf(stderr, "uw canvas: cannot write %s\n", p), 1;
    fprintf(T, "turn\twidth\theight\tradius\tz0\tthere\tjoins\tpx\n");
    double all = 0, th = 0, su = 0;
    int kept = 0;
    for (int i = 0; i < tN; i++) if (CT_[i].R) {
        const ctn *K = CT_ + i;
        const int64_t n = (int64_t)K->w * K->h;
        int64_t a = 0, b = 0;
        for (int64_t q = 0; q < n; q++) a += K->ct[q] > 0, b += K->su[q] >= 128;
        const double cm = PX * 9.6e-4 * PX * 9.6e-4;
        if ((double)a * cm < MINA) continue;
        for (int k = 0; k < 2; k++) { snprintf(p, sizeof p, "%s/%03d.%s", OUTD, tLO + i, k ? "joins" : "ct"); FILE *g = fopen(p, "wb"); if (!g || fwrite(k ? K->su : K->ct, 1, (size_t)n, g) != (size_t)n || fclose(g)) return fprintf(stderr, "uw canvas: cannot write %s\n", p), 1; }
        if (RAW) {
            const int64_t m = (zMAX - zMIN + 1) * tNT;
            snprintf(p, sizeof p, "%s/%03d.raw", OUTD, tLO + i);
            FILE *g = fopen(p, "wb");
            if (!g || fprintf(g, "uwr1 %lld %lld %d\n", (long long)zMIN * 8, (long long)(zMAX - zMIN + 1), tNT) < 0 || fwrite(K->R, 4, (size_t)m, g) != (size_t)m || fwrite(K->C, 1, (size_t)m, g) != (size_t)m || fclose(g)) return fprintf(stderr, "uw canvas: cannot write %s\n", p), 1;
        }
        fprintf(T, "%d\t%d\t%d\t%.0f\t%lld\t%.3f\t%.3f\t%g\n", tLO + i, K->w, K->h, K->mr, (long long)(zMIN + K->a0) * 8, (double)a / (double)n, (double)b / (double)(a ? a : 1), PX), kept++, all += (double)n * cm, th += (double)a * cm, su += (double)b * cm;
    }
    uw_end(T, "canvas.tsv");
    printf("uw canvas: %d turns, %.0f cm2 of canvas, %.0f cm2 on papyrus, %.0f cm2 of it with joins over half smooth -> %s\n", kept, all, th, su, OUTD);
    return 0;
}
