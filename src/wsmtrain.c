/* wsmtrain: the winding surface model v3 (wsmnet.h) trained further on synthetic scrolls with exact turns (tools/synscroll), beside real windows held to v3's own answer.
   Lifted from mega's src/wsmtrain.c and src/wsmblk.h (branch wf/wsmcond, commit 6710c2b) onto max's net; the loss, the hint and its faults are mega's.
   mega: MIT License, Copyright (c) 2026 SuperOpt; its text is in tools/synscroll/LICENSE.

     wsmtrain pack SCROLL OUT.syn
        a synscroll directory (--truth 1) made one file: ct [nz n n] u8, then at half resolution W i16 (the running turn x 256; -32768: none) and marks u8
     wsmtrain real CKPT LIST OUTDIR [--n 24 (windows a box)] [--seed 1]
        LIST: lines "NAME ZARR" (or a raw box: NAME FILE NZ NY NX) of real CT at about 9.6 um. Windows, each with v3's answers there and where v3 agrees with itself on two shifted windows:
        OUTDIR/NAME-NNN.win, OUTDIR/windows.txt, and v3's own spread printed (what no training can be asked to beat)
     wsmtrain dump SYN.txt OUTDIR [N]      windows as the trainer makes them (ct, turn, weight; no net)
     wsmtrain train CKPT SYN.txt OUTDIR [--val SYN.txt] [--real WINDOWS.txt --real-share .4 --real-val N (the list's last N: checked on, not trained on)] [--steps 2000] [--lr 2e-5]
        [--warmup 100] [--scale .8,1.25] [--hard .5] [--touch 2] [--far 1] [--wband 4 --wq 1 --wphase 1 (the real windows' losses)] [--val-n 24] [--val-every 250] [--save 500] [--workers 6] [--seed 1]
        [--hint 0 | 1] [--lr-new 3e-4] [--thaw all | dec (the backbone kept)]
        A checkpoint (OUTDIR/last.nwc, w-NNNNNN.nwc) loads in `wsm tiles` as it is. A run goes on from OUTDIR/last.nwc, optimiser and all.
     wsmtrain strip CKPT OUT.nwc     the weights without the optimiser's state (.28 GB for .74), for `wsm tiles`
     wsmtrain check CKPT SYN.txt|- [--real WINDOWS.txt] [--val-n 24]     the figures of a net alone

   --trust LIST (SYN.txt then "-"): windows of real scans whose turns a vote of v3's own shifted grids agrees on (tools/bench/trustbox.py), in place of the synthetic ones; docs/wsm.md, "The fine-tuning trial".
   LIST: "box PATH" (a packed box, magic maxtrb1: ct [nz ny nx] u8; at half resolution W i16, the turn x 256, and marks u8, 1 trusted), then "win B Z Y X NZ NY NX" (train) or "val ...": a window's middle in box B
   and the sheets' normal there. --harden 1: squeezed along that normal, blurred, its contrast lowered, its grain put back (--squeeze, --blur, --contrast LO,HI; --grain SD,SIGMA); the turns are bent along. 0: as it is.

   A synthetic window: 192^3 at a random scale (1.25: sheets 1.25 x as thick), flipped and with y and x swapped at random, grey and noise varied. Its truth is W with the cut (a step of one turn on row n / 2
   left of the middle) taken out; a window over the scroll's axis has no such field and is drawn again.
   The turn loss: r = phase - hand x W on sound papyrus, r less its mean, and r's differences 6 and 16 cells of 96^3 apart, all sqrt(r^2 + .05^2) - .05; the hand (which way the phase grows) is the net's
   to choose. A cell that touches a neighbour counts --touch times, a crumpled one half, and --hard of the windows are the one with the most contact of four drawn.
   Real windows: v3's band and normals (as Q), and its phase's differences 6 cells apart, only where v3 agrees with itself. */
#include <fcntl.h>
#include <pthread.h>
#include <stdatomic.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#include "nt_data.h"
#include "wsmnet.h"

enum { S = 192, H = 96, H3 = H * H * H, S3 = S * S * S, NQ = 6 };
enum { M_SHEET = 1, M_TOUCH = 2, M_NOLAB = 4, M_CRUMPLED = 8 };
enum { K_EMPTY, K_TRUTH, K_TURN, K_DRIFT, K_SHEET, K_MERGE, K_SELF, NK };
static const char *const KN[NK] = {"told nothing", "truth", "turn-off", "drift", "wrong-sheet", "merged", "self"};
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (double)t.tv_sec + (double)t.tv_nsec * 1e-9; }
static _Noreturn void die(const char *m, const char *a) { fflush(stdout), fprintf(stderr, "wsmtrain: %s %s\n", m, a ? a : ""); exit(1); }
static void *xm(size_t n) { void *p = malloc(n ? n : 1); if (!p) die("out of memory", nullptr); return p; }
static uint64_t rn(uint64_t *s) { uint64_t z = *s += 0x9e3779b97f4a7c15ull; z = (z ^ z >> 30) * 0xbf58476d1ce4e5b9ull; z = (z ^ z >> 27) * 0x94d049bb133111ebull; return z ^ z >> 31; }
static double ru(uint64_t *s) { return (double)(rn(s) >> 11) * 0x1p-53; }
static int isn(float x) { uint32_t u; memcpy(&u, &x, 4); return (u & 0x7fffffffu) > 0x7f800000u; }   /* (-ffast-math takes x != x for false) */
static void wr(const char *dir, const char *nm, const void *p, size_t n)
{
    char q[1200];
    snprintf(q, sizeof q, "%s/%s", dir, nm);
    FILE *f = fopen(q, "wb");
    if (!f || fwrite(p, 1, n, f) != n || fclose(f)) die("cannot write", q);
}

/* ---- pack ---- */
typedef struct { char magic[8]; int64_t nz, n, pad[6]; } synhd;
static int cmd_pack(int argc, char **argv)
{
    if (argc != 4) return fprintf(stderr, "usage: wsmtrain pack SCROLL OUT.syn\n"), 2;
    char p[1200], l[512];
    synhd h = {.magic = "maxsyn1"};
    snprintf(p, sizeof p, "%s/meta.txt", argv[2]);
    FILE *f = fopen(p, "r"), *o;
    long long a = 0, b = 0;
    while (f && fgets(l, sizeof l, f)) if (sscanf(l, "ct %lld %lld", &a, &b) == 2) break;
    if (!f || !a) die("no size in", p);
    fclose(f), h.nz = a, h.n = b;
    snprintf(p, sizeof p, "%s.tmp", argv[3]);
    if (!(o = fopen(p, "wb")) || fwrite(&h, sizeof h, 1, o) != 1) die("cannot write", p);
    const size_t P = (size_t)(b * b), q = P / 4;
    uint8_t *u = xm(P), *fl = xm(q), *dm = xm(q);
    float *W = xm(4 * q);
    int32_t *tn = xm(4 * q);
    int16_t *w = xm(2 * q);
    FILE *fi[5];
    const char *nm[5] = {"ct.u8", "W.f32", "flags.u8", "dmg.u8", "turn.i32"};
    for (int i = 0; i < 5; i++) { snprintf(l, sizeof l, "%s/%s", argv[2], nm[i]); if (!(fi[i] = fopen(l, "rb"))) die("no", l); }
    for (int64_t z = 0; z < a; z++) if (fread(u, 1, P, fi[0]) != P || fwrite(u, 1, P, o) != P) die("short:", nm[0]);
    int64_t np = 0, nt = 0, nn = 0, bad = 0;
    for (int64_t z = 0; z < a / 2; z++) {
        if (fread(W, 4, q, fi[1]) != q) die("short:", nm[1]);
        for (size_t i = 0; i < q; i++) w[i] = isn(W[i]) || fabsf(W[i]) > 127 ? -32768 : (int16_t)lrintf(W[i] * 256);
        if (fwrite(w, 2, q, o) != q) die("cannot write", p);
    }
    fseeko(fi[1], 0, SEEK_SET);
    for (int64_t z = 0; z < a / 2; z++) {
        if (fread(W, 4, q, fi[1]) != q || fread(fl, 1, q, fi[2]) != q || fread(dm, 1, q, fi[3]) != q || fread(tn, 4, q, fi[4]) != q) die("short:", argv[2]);
        for (size_t i = 0; i < q; i++) {
            const int s = fl[i] & 1 && !(fl[i] & 2) && !(dm[i] & (8 | 32)) && !isn(W[i]) && fabsf(W[i]) < 127;
            if (s) np++, bad += fabsf(W[i] - (float)tn[i]) > .51f;
            nt += s && fl[i] & 24, nn += (dm[i] & 32) != 0;
            fl[i] = (uint8_t)(s | (s && fl[i] & 24 ? M_TOUCH : 0) | (dm[i] & 32 ? M_NOLAB : 0) | (dm[i] & 64 ? M_CRUMPLED : 0));
        }
        if (fwrite(fl, 1, q, o) != q) die("cannot write", p);
    }
    if (fclose(o) || rename(p, argv[3])) die("cannot write", argv[3]);
    if (bad) { remove(argv[3]); die("W.f32 is not the turn (written over by w.f32?) in", argv[2]); }
    const double k = (double)(a / 2) * (double)q;
    printf("wsmtrain pack: %s: %lld x %lld^2, sound papyrus %.3f of it, touching %.3f of the papyrus, no label %.4f\n", argv[3], a, b, (double)np / k, (double)nt / (double)(np ? np : 1), (double)nn / k);
    return 0;
}

/* ---- windows ---- */
/* u the CT [S^3], x and fg the net's input; on H^3: t the turn less its mean and m 1 on sound papyrus, tw the turn in the gaps too (NAN: none), wt a cell's weight, touch 1 where it touches a neighbour;
   hint [4]; b3 v3's band where mb, q its Q [5] where mq, p3 its phase, m3 where p3's steps count (real windows); pen the loss's price of each hand; s the scale */
typedef struct { uint8_t *u, *touch; float *x, *fg, *t, *m, *tw, *wt, *hint, *b3, *mb, *q, *mq, *p3, *m3, pen[2]; double s; int kind, nh, real; _Atomic int full; } win;
typedef struct { char path[1024]; int fd; int64_t nz, n; } syn;
static syn *BL[2];
static int NB[2], HINT;
static double SLO = .8, SHI = 1.25, HARD = .5, TOUCH = 2;
static uint64_t SEED = 1;
static void walloc(win *w)
{
    memset(w, 0, sizeof *w);
    w->u = xm(S3), w->touch = xm(H3), w->x = xm(4 * S3), w->fg = xm(4 * S3), w->hint = calloc(4 * H3, 4), w->q = calloc(5 * H3, 4);
    float **q[] = {&w->t, &w->m, &w->tw, &w->wt, &w->b3, &w->mb, &w->mq, &w->p3, &w->m3};
    for (int i = 0; i < 9; i++) *q[i] = calloc(H3, 4);
}
static void netin(const uint8_t *u, float *x, float *fg)   /* standardised by the voxels > 0, as wsm.c does it */
{
    int64_t h[256] = {0};
    for (int i = 0; i < S3; i++) h[u[i]]++;
    double c = 0, m = 0, q = 0;
    for (int v = 1; v < 256; v++) c += (double)h[v], m += (double)h[v] * v, q += (double)h[v] * v * v;
    m /= c > 0 ? c : 1;
    const double sd = 1 / fmax(sqrt(fmax(q / (c > 0 ? c : 1) - m * m, 0)), 1e-6);
    float lut[256] = {0};
    for (int v = 1; v < 256; v++) lut[v] = (float)((v - m) * sd);
    for (int i = 0; i < S3; i++) x[i] = lut[u[i]], fg[i] = u[i] > 0;
}
static void load_syn(const char *list, int q)
{
    FILE *f = fopen(list, "r");
    char l[1024];
    if (!f) die("no", list);
    while (fgets(l, sizeof l, f)) {
        l[strcspn(l, "\r\n")] = 0;
        if (!*l || *l == '#') continue;
        BL[q] = realloc(BL[q], sizeof(syn) * (size_t)(NB[q] + 1));
        syn *b = &BL[q][NB[q]++];
        synhd h;
        snprintf(b->path, sizeof b->path, "%s", l);
        if ((b->fd = open(l, O_RDONLY)) < 0 || pread(b->fd, &h, sizeof h, 0) != (int64_t)sizeof h || strcmp(h.magic, "maxsyn1")) die("not a packed scroll:", l);
        b->nz = h.nz, b->n = h.n;
    }
    fclose(f);
    if (!NB[q]) die("no scrolls in", list);
}
/* rows [o, o + e) of a [.. n n] array of k-byte cells at off */
static void rdbox(const syn *b, int64_t off, int64_t n, int k, const int64_t o[3], const int64_t e[3], void *dst)
{
    const size_t row = (size_t)(e[1] * n * k);
    uint8_t *t = xm(row);
    for (int64_t z = 0; z < e[0]; z++) {
        if (pread(b->fd, t, row, off + ((o[0] + z) * n + o[1]) * n * k) != (int64_t)row) die("cannot read", b->path);
        for (int64_t y = 0; y < e[1]; y++) memcpy((uint8_t *)dst + (z * e[1] + y) * e[2] * k, t + (y * n + o[2]) * k, (size_t)(e[2] * k));
    }
    free(t);
}
static void pattern(uint8_t *k, uint64_t *r)   /* what of a window is known: all but the middle half, or 1 to 7 of the 8 octants, mostly 4 to 7 */
{
    if (ru(r) < .35) {
        for (int i = 0; i < H3; i++) { const int z = i / (H * H), y = i / H % H, x = i % H; k[i] = !(z >= H / 4 && z < 3 * H / 4 && y >= H / 4 && y < 3 * H / 4 && x >= H / 4 && x < 3 * H / 4); }
        return;
    }
    const double u = ru(r);
    const int n = u < .4 ? 7 : u < .55 ? 6 : u < .7 ? 5 : u < .85 ? 4 : 1 + (int)(rn(r) % 3);
    int o[8] = {0, 1, 2, 3, 4, 5, 6, 7}, in[8] = {0};
    for (int i = 7; i > 0; i--) { const int j = (int)(rn(r) % (uint64_t)(i + 1)), q = o[i]; o[i] = o[j], o[j] = q; }
    if (n == 4 && (rn(r) & 1)) { const int a = (int)(rn(r) % 3), s = (int)(rn(r) & 1); for (int i = 0; i < 8; i++) in[i] = (i >> a & 1) == s; }   /* (a flat front) */
    else for (int i = 0; i < n; i++) in[o[i]] = 1;
    for (int i = 0; i < H3; i++) k[i] = (uint8_t)in[(i / (H * H) >= H / 2) << 2 | (i / H % H >= H / 2) << 1 | (i % H >= H / 2)];
}
static int coord(int i, int a) { return a == 0 ? i / (H * H) : a == 1 ? i / H % H : i % H; }
/* the hint from the truth, spoiled by kind, in the truth's hand (rehand turns it to the net's) */
static void mkhint(win *w, int kind, uint64_t *r)
{
    float *hv = xm(4 * H3), *I = xm(4 * H3), *P = xm(4 * H3);
    uint8_t *hm = xm(H3), *pk = xm(H3);
    for (int i = 0; i < H3; i++) hm[i] = !isn(w->tw[i]), hv[i] = hm[i] ? w->tw[i] : 0;
    if (kind == K_SHEET) {   /* 5 - 12 cells aside: about one sheet over */
        double d[3], l = 0;
        for (int a = 0; a < 3; a++) d[a] = ru(r) - .5, l += d[a] * d[a];
        const double k = (5 + 7 * ru(r)) / sqrt(l + 1e-9);
        memcpy(P, hv, 4 * H3);
        for (int i = 0; i < H3; i++) I[i] = hm[i];
        for (int i = 0; i < H3; i++) {
            const int z = coord(i, 0) + (int)lrint(d[0] * k), y = coord(i, 1) + (int)lrint(d[1] * k), x = coord(i, 2) + (int)lrint(d[2] * k);
            if (z < 0 || y < 0 || x < 0 || z >= H || y >= H || x >= H || I[(z * H + y) * H + x] == 0) hm[i] = 0;
            else hv[i] = P[(z * H + y) * H + x];
        }
    } else if (kind == K_TURN || kind == K_DRIFT || kind == K_MERGE) {
        const int a = (int)(rn(r) % 3), up = (int)(rn(r) & 1);
        const double c = H / 2 + (ru(r) - .5) * 40, dr = (.5 + ru(r)) * (up ? 1 : -1);
        float lo = 1e9f, hi = -1e9f;
        for (int i = 0; i < H3; i++) if (hm[i]) lo = fminf(lo, hv[i]), hi = fmaxf(hi, hv[i]);
        const float t0 = lo + (float)(.2 + .6 * ru(r)) * (hi - lo), j = (up ? 1.f : -1.f) * (rn(r) & 1 ? 1.f : .5f);
        for (int i = 0; i < H3; i++) {
            if (!hm[i]) continue;
            const int q = coord(i, a);
            if (kind == K_TURN) hv[i] += q > c ? j : 0;
            else if (kind == K_DRIFT) hv[i] += (float)(dr * (q - c) / H);
            else if (up ? q > c : q < c) hv[i] -= fminf(fmaxf(hv[i] - t0, 0), 1);   /* two sheets read as one beyond a line */
        }
    }
    const float of = (float)(.3 * (ru(r) - .5));   /* a field's own level is only as good as its start */
    pattern(pk, r);
    double n = 0, mh = 0;
    for (int i = 0; i < H3; i++) { hm[i] &= pk[i]; if (hm[i]) n++, mh += hv[i] += of; }
    memset(w->hint, 0, 4 * 4 * H3), w->nh = 0, w->kind = K_EMPTY;
    if (n > 200) {
        w->pen[1] = 100, w->nh = (int)n, w->kind = kind, mh /= n;
        for (int i = 0; i < H3; i++) if (hm[i]) { const float a = (float)(2 * M_PI) * hv[i]; w->hint[i] = cosf(a), w->hint[H3 + i] = sinf(a), w->hint[2 * H3 + i] = (float)((hv[i] - mh) / 4), w->hint[3 * H3 + i] = 1; }
    }
    free(hv), free(I), free(P), free(hm), free(pk);
}
static double touching(const syn *b, const double o[3], double ext)   /* the contact share in a window, from every eighth plane */
{
    const int64_t n = b->n / 2, e[3] = {1, (int64_t)(ext / 2), (int64_t)(ext / 2)};
    uint8_t *m = xm((size_t)(e[1] * e[2]));
    int64_t t = 0, p = 0;
    for (int64_t z = 0; z < (int64_t)(ext / 2); z += 12) {
        rdbox(b, (int64_t)sizeof(synhd) + b->nz * b->n * b->n + 3 * 0 + 2 * (b->nz / 2) * n * n, n, 1, (int64_t[]){(int64_t)(o[0] / 2) + z, (int64_t)(o[1] / 2), (int64_t)(o[2] / 2)}, e, m);
        for (int64_t i = 0; i < e[1] * e[2]; i++) p += m[i] & 1, t += m[i] >> 1 & 1;
    }
    free(m);
    return p > e[1] * e[2] ? (double)t / (double)p : 0;
}
static int make(win *w, int q, uint64_t seed, int kind)
{
    uint64_t r = seed;
    const syn *b = &BL[q][rn(&r) % (uint64_t)NB[q]];
    if (b->nz < S + 8) die("too thin:", b->path);
    const double s = w->s = fmax(SLO * pow(SHI / SLO, ru(&r)), (double)S / (double)(b->nz - 5)), st = 1 / s, ext = S * st, mid = (double)b->n / 2;   /* (a thin scroll limits how small it can be drawn) */
    double o[3] = {0}, bt = -1;
    const int nt = ru(&r) < HARD ? 4 : 1;
    for (int k = 0; k < nt; k++) {
        double c[3];
        int j = 0;
        do {
            for (int a = 0; a < 3; a++) c[a] = ru(&r) * ((double)(a ? b->n : b->nz) - ext - 3);
            if (++j > 200) return -1;
        } while (c[1] - 4 < mid && c[1] + ext + 4 > mid && c[2] - 4 < mid && c[2] + ext + 4 > mid);   /* (the axis inside) */
        const double t = nt > 1 ? touching(b, c, ext) : 0;
        if (t > bt) bt = t, memcpy(o, c, sizeof o);
    }
    const int fl = (int)(rn(&r) & 7), sw = (int)(rn(&r) & 1);
    const int64_t e = (int64_t)ceil(ext) + 3, nh = b->n / 2, zh = b->nz / 2, eh = e / 2 + 3 < zh ? e / 2 + 3 : zh;
    int64_t lo[3], lh[3];
    for (int a = 0; a < 3; a++) {
        const int64_t N = a ? b->n : b->nz;
        lo[a] = (int64_t)o[a], lo[a] = lo[a] > N - e ? N - e : lo[a];
        lh[a] = lo[a] / 2 - 1, lh[a] = lh[a] < 0 ? 0 : lh[a] > N / 2 - eh ? N / 2 - eh : lh[a];
    }
    uint8_t *ct = xm((size_t)(e * e * e)), *mk = xm((size_t)(eh * eh * eh));
    int16_t *wi = xm(2 * (size_t)(eh * eh * eh));
    const int64_t o1 = (int64_t)sizeof(synhd) + b->nz * b->n * b->n;
    rdbox(b, sizeof(synhd), b->n, 1, lo, (int64_t[]){e, e, e}, ct);
    rdbox(b, o1, nh, 2, lh, (int64_t[]){eh, eh, eh}, wi), rdbox(b, o1 + 2 * zh * nh * nh, nh, 1, lh, (int64_t[]){eh, eh, eh}, mk);
    /* window voxel i of axis a -> scroll voxel, before the y x swap */
#define POS(a, i) (o[a] + ((fl >> (a) & 1 ? (double)S - 1 - (i) : (double)(i)) + 0.5) * st - 0.5)
    const int ss = st > 1.15 ? 2 : 1;
    int64_t (*ix)[2 * S] = xm(sizeof(int64_t[3][2 * S]));
    float (*fx)[2 * S] = xm(sizeof(float[3][2 * S])), gz[S];
    for (int a = 0; a < 3; a++)
        for (int i = 0; i < S * ss; i++) { const double p = fmin(fmax(POS(a, ss == 1 ? (double)i : (i - .5) / 2) - (double)lo[a], 0), (double)e - 1.001); ix[a][i] = (int64_t)p, fx[a][i] = (float)(p - floor(p)); }
    const double gm = exp((ru(&r) - .5) * .5), ns = ru(&r) < .5 ? ru(&r) * 5 : 0;
    float lut[257];
    for (int i = 0; i < 257; i++) lut[i] = (float)(255 * pow(i / 255., gm));
    for (int z = 0; z < S; z++)
        for (int y = 0; y < S; y++) {
            memset(gz, 0, sizeof gz);
            for (int k = 0; k < ss * ss; k++) {
                const int a = z * ss + k / ss, c = y * ss + k % ss;
                const float fz = fx[0][a], fy = fx[1][c];
                const uint8_t *p = ct + (ix[0][a] * e + ix[1][c]) * e;
                for (int x = 0; x < S * ss; x++) {
                    const uint8_t *g = p + ix[2][x];
                    const float f = fx[2][x];
#define L2(d) ((float)g[d] + f * (float)(g[(d) + 1] - g[d]))
                    const float a0 = L2(0), a1 = L2(e), b0 = L2(e * e), b1 = L2(e * e + e), u0 = a0 + fy * (a1 - a0), u1 = b0 + fy * (b1 - b0);
                    gz[x / ss] += u0 + fz * (u1 - u0);
                }
            }
            for (int x = 0; x < S; x++) {
                const float v = gz[x] / (float)(ss * ss * ss);
                float c = v > 0 ? lut[(int)v] + (v - floorf(v)) * (lut[(int)v + 1] - lut[(int)v]) : 0;
                if (ns > 0 && v > 0) c += (float)(ns * (ru(&r) + ru(&r) + ru(&r) - 1.5) * 2);
                w->u[sw ? (z * S + x) * S + y : (z * S + y) * S + x] = v > .5f ? (uint8_t)fminf(fmaxf(c + .5f, 1), 255) : 0;
            }
        }
    /* the turns on H^3: a cell's middle lies half a voxel past its even voxel */
    int64_t np = 0;
    double mt = 0;
#define WAT(j, c) (wi[j] == -32768 ? NAN : (float)wi[j] / 256 + (lh[1] + (c)[1] >= nh / 2 && lh[2] + (c)[2] < nh / 2))
    for (int z = 0; z < H; z++) for (int y = 0; y < H; y++) for (int x = 0; x < H; x++) {
        const int i = sw ? (z * H + x) * H + y : (z * H + y) * H + x;
        const double p[3] = {POS(0, 2 * z + .5) / 2 - (double)lh[0], POS(1, 2 * y + .5) / 2 - (double)lh[1], POS(2, 2 * x + .5) / 2 - (double)lh[2]};
        int64_t c[3], g[3];
        float f[3];
        for (int a = 0; a < 3; a++) c[a] = (int64_t)fmin(fmax(rint(p[a]), 0), (double)eh - 1), g[a] = (int64_t)fmin(fmax(floor(p[a]), 0), (double)eh - 2), f[a] = (float)fmin(fmax(p[a] - (double)g[a], 0), 1);
        const int64_t j = (c[0] * eh + c[1]) * eh + c[2];
        const float v0 = WAT(j, c);
        float v = 0;
        int ok = !isn(v0);
        for (int k = 0; k < 8 && ok; k++) {
            const int64_t d[3] = {g[0] + (k >> 2), g[1] + (k >> 1 & 1), g[2] + (k & 1)}, l = (d[0] * eh + d[1]) * eh + d[2];
            const float u = WAT(l, d);
            if (isn(u) || fabsf(u - v0) > .6f) ok = 0;
            else v += (k >> 2 ? f[0] : 1 - f[0]) * (k >> 1 & 1 ? f[1] : 1 - f[1]) * (k & 1 ? f[2] : 1 - f[2]) * u;
        }
        const int yy = sw ? x : y, xx = sw ? y : x, seen = w->u[(2 * z * S + 2 * yy) * S + 2 * xx] > 0;   /* (the turns go on outside the scan's edge: nothing is to be learnt there) */
        const int m = mk[j], pap = seen && m & M_SHEET && !(m & M_NOLAB) && !isn(v0);
        w->tw[i] = m & M_NOLAB || !seen ? NAN : ok ? v : v0;
        w->m[i] = (float)pap, w->t[i] = pap ? w->tw[i] : 0, w->touch[i] = m >> 1 & 1;
        w->wt[i] = (float)((m & M_CRUMPLED ? .5 : 1) * (m & M_TOUCH ? TOUCH : 1));
        np += pap, mt += w->t[i];
    }
    mt /= (double)(np ? np : 1);
    for (int i = 0; i < H3; i++) { if (w->m[i] > 0) w->t[i] -= (float)mt; if (!isn(w->tw[i])) w->tw[i] -= (float)mt; }
    free(ct), free(mk), free(wi), free(ix), free(fx);
    w->pen[0] = w->pen[1] = 0, w->kind = K_EMPTY, w->nh = 0, w->real = 0;
    memset(w->hint, 0, 4 * 4 * H3);
    if (kind < 0) { const double u = ru(&r); kind = !HINT || u < .25 ? K_EMPTY : u < .7 ? K_TRUTH : u < .78 ? K_TURN : u < .84 ? K_DRIFT : u < .92 ? K_SHEET : K_MERGE; }
    if (HINT && kind != K_EMPTY) mkhint(w, kind, &r);
    netin(w->u, w->x, w->fg);
    return np > 40000 ? 0 : -1;   /* (nearly empty: draw again) */
}

/* a real window's file: CT u8 [S^3]; on H^3 the band u8, marks u8 (1 the band counts, 2 Q counts, 4 the phase's steps 6 cells on count), Q i8 x 127 [5] (zz yy zy zx yx of n n' - 1/3), the phase i16 x 2048 */
enum { RWIN = S3 + 9 * H3 };
static char (*RP)[1024];
static int NR, NRV;
static double RSH = .4, WB = 4, WQL = 1, WP = 1, FAR = 1;
static void load_real(const char *list)
{
    FILE *f = fopen(list, "r");
    char l[1200];
    if (!f) die("no", list);
    while (fgets(l, sizeof l, f)) {
        l[strcspn(l, " \t\r\n")] = 0;
        if (!*l || *l == '#') continue;
        RP = realloc(RP, sizeof *RP * (size_t)(NR + 1)), snprintf(RP[NR++], sizeof *RP, "%.1023s", l);
    }
    fclose(f);
    if (!NR) die("no windows in", list);
}
static int make_real(win *w, int k, uint64_t r, int aug)
{
    uint8_t *b = xm(RWIN);
    FILE *f = fopen(RP[k], "rb");
    if (!f || fread(b, 1, RWIN, f) != RWIN) die("cannot read", RP[k]);
    fclose(f);
    const int fl = aug ? (int)(rn(&r) & 7) : 0, sw = aug ? (int)(rn(&r) & 1) : 0;
    const double gm = aug ? exp((ru(&r) - .5) * .5) : 1, ns = aug && ru(&r) < .5 ? ru(&r) * 5 : 0;
    float lut[256];
    for (int i = 0; i < 256; i++) lut[i] = (float)(255 * pow(i / 255., gm));
#define FL(a, i, n) ((fl >> (a) & 1) ? (n) - 1 - (i) : (i))
    for (int z = 0; z < S; z++) for (int y = 0; y < S; y++) for (int x = 0; x < S; x++) {
        const uint8_t v = b[(FL(0, z, S) * S + FL(1, y, S)) * S + FL(2, x, S)];
        const float c = v ? lut[v] + (ns > 0 ? (float)(ns * (ru(&r) + ru(&r) + ru(&r) - 1.5) * 2) : 0) : 0;
        w->u[sw ? (z * S + x) * S + y : (z * S + y) * S + x] = v ? (uint8_t)fminf(fmaxf(c + .5f, 1), 255) : 0;
    }
    const uint8_t *bd = b + S3, *mk = bd + H3;
    const int8_t *q = (const int8_t *)(mk + H3);
    int16_t *ph = xm(2 * H3);
    memcpy(ph, q + 5 * H3, 2 * H3);
    const float s0 = fl & 1 ? -1.f : 1.f, s1 = fl & 2 ? -1.f : 1.f, s2 = fl & 4 ? -1.f : 1.f;   /* (the normal's signs) */
    for (int z = 0; z < H; z++) for (int y = 0; y < H; y++) for (int x = 0; x < H; x++) {
        const int j = (FL(0, z, H) * H + FL(1, y, H)) * H + FL(2, x, H), i = sw ? (z * H + x) * H + y : (z * H + y) * H + x;
        w->b3[i] = bd[j] / 255.f, w->mb[i] = mk[j] & 1, w->mq[i] = mk[j] >> 1 & 1, w->m3[i] = mk[j] >> 2 & 1, w->p3[i] = ph[j] / 2048.f;
        const float zz = q[j] / 127.f, yy = q[H3 + j] / 127.f, zy = s0 * s1 * q[2 * H3 + j] / 127.f, zx = s0 * s2 * q[3 * H3 + j] / 127.f, yx = s1 * s2 * q[4 * H3 + j] / 127.f;
        w->q[i] = zz, w->q[H3 + i] = sw ? -zz - yy : yy, w->q[2 * H3 + i] = sw ? zx : zy, w->q[3 * H3 + i] = sw ? zy : zx, w->q[4 * H3 + i] = yx;
    }
    free(b), free(ph);
    memset(w->hint, 0, 4 * 4 * H3), w->pen[0] = w->pen[1] = 0, w->kind = K_EMPTY, w->nh = 0, w->s = 1, w->real = 1;
    if (aug && HINT && ru(&r) >= .25) {   /* (rehand fills in the net's own answer) */
        uint8_t *pk = xm(H3);
        pattern(pk, &r), w->kind = K_SELF;
        for (int i = 0; i < H3; i++) if (pk[i] && w->b3[i] >= .3f) w->hint[3 * H3 + i] = w->b3[i];
        free(pk);
    }
    netin(w->u, w->x, w->fg);
    return 0;
}
/* ---- windows of trusted turns, made hard ---- */
typedef struct { uint8_t *ct, *mk; int16_t *W; int64_t n[3]; } tbox;
typedef struct { int b; double c[3], n[3]; } twin;
static tbox *TB;
static twin *TW[2];   /* to train on, to check on */
static int NTB, NTW[2], HARDEN = 1;
static double SQ[2] = {1, 1.7}, BLR[2] = {0, 1.5}, CON[2] = {.6, 1}, GRN[2] = {0, .7};
static void load_trust(const char *list)
{
    FILE *f = fopen(list, "r");
    char l[1200], p[1100];
    if (!f) die("no", list);
    while (fgets(l, sizeof l, f)) {
        if (sscanf(l, "box %1099s", p) == 1) {
            TB = realloc(TB, sizeof *TB * (size_t)(NTB + 1));
            tbox *b = &TB[NTB++];
            synhd h;
            FILE *g = fopen(p, "rb");
            if (!g || fread(&h, sizeof h, 1, g) != 1 || strcmp(h.magic, "maxtrb1")) die("not a packed box:", p);
            b->n[0] = h.nz, b->n[1] = h.n, b->n[2] = h.pad[0];
            const size_t N = (size_t)(h.nz * h.n * h.pad[0]);
            b->ct = xm(N), b->W = xm(N / 4), b->mk = xm(N / 8);
            if (fread(b->ct, 1, N, g) != N || fread(b->W, 1, N / 4, g) != N / 4 || fread(b->mk, 1, N / 8, g) != N / 8) die("short:", p);
            fclose(g);
            continue;
        }
        twin w;
        const int v = !strncmp(l, "val ", 4);
        if ((!v && strncmp(l, "win ", 4)) || sscanf(l + 4, "%d %lf %lf %lf %lf %lf %lf", &w.b, w.c, w.c + 1, w.c + 2, w.n, w.n + 1, w.n + 2) != 7) die("LIST:", l);
        if (w.b < 0 || w.b >= NTB) die("a window of no box:", l);
        TW[v] = realloc(TW[v], sizeof w * (size_t)(NTW[v] + 1)), TW[v][NTW[v]++] = w;
    }
    fclose(f);
    if (!NTW[0]) die("no windows in", list);
}
static void smooth(float *x, double sg)   /* a Gaussian on S^3, the edge held */
{
    if (sg < .15) return;
    const int R = (int)ceil(3 * sg);
    float k[16], *t = xm(4 * S * S);
    double q = 0;
    for (int i = 0; i <= R; i++) k[i] = (float)exp(-i * i / (2 * sg * sg)), q += (i ? 2 : 1) * k[i];
    for (int i = 0; i <= R; i++) k[i] /= (float)q;
    for (int a = 0; a < 3; a++)   /* a plane [S S] at a time, its rows summed: along z, y, then x */
        for (int o = 0; o < S; o++) {
            float *b = a == 0 ? x + o * S : x + (size_t)o * S * S;
            const size_t st = a == 0 ? S * S : S;
            if (a == 2) {
                for (int y = 0; y < S; y++) for (int i = 0; i < S; i++) {
                    float v = k[0] * b[y * S + i];
                    for (int j = 1; j <= R; j++) v += k[j] * (b[y * S + (i < j ? 0 : i - j)] + b[y * S + (i + j >= S ? S - 1 : i + j)]);
                    t[y * S + i] = v;
                }
            } else for (int i = 0; i < S; i++) {
                float *d = t + i * S;
                for (int c = 0; c < S; c++) d[c] = k[0] * b[(size_t)i * st + (size_t)c];
                for (int j = 1; j <= R; j++) {
                    const float *u = b + (size_t)(i < j ? 0 : i - j) * st, *v = b + (size_t)(i + j >= S ? S - 1 : i + j) * st, w = k[j];
                    for (int c = 0; c < S; c++) d[c] += w * (u[c] + v[c]);
                }
            }
            for (int i = 0; i < S; i++) memcpy(b + (size_t)i * st, t + i * S, 4 * S);
        }
    free(t);
}
static int make_trust(win *w, const twin *t, uint64_t r, int harden)
{
    const tbox *b = &TB[t->b];
    const int fl = (int)(rn(&r) & 7), sw = (int)(rn(&r) & 1);
    const double gm = exp((ru(&r) - .5) * .5), u0 = ru(&r), u1 = ru(&r), u2 = ru(&r), hs = (S - 1) / 2.;
    double f = harden ? SQ[0] + (SQ[1] - SQ[0]) * u0 : 1, sg = harden ? BLR[0] + (BLR[1] - BLR[0]) * u1 : 0, k = harden ? CON[0] + (CON[1] - CON[0]) * u2 : 1;
    const double nl = sqrt(t->n[0] * t->n[0] + t->n[1] * t->n[1] + t->n[2] * t->n[2]), n[3] = {t->n[0] / nl, t->n[1] / nl, t->n[2] / nl}, l1 = fabs(n[0]) + fabs(n[1]) + fabs(n[2]);
    for (int a = 0; a < 3; a++) {   /* no further than the box goes (a corner's place: its own, and (f - 1) of its height along n) */
        const double room = fmin(t->c[a], (double)b->n[a] - 1 - t->c[a]) - hs - .01;
        if (room < 0) die("a window over its box's side", nullptr);
        if (fabs(n[a]) > 1e-6) f = fmin(f, 1 + room / (hs * l1 * fabs(n[a])));
    }
    w->s = 1 / f;
#define SRC(q, i, j, l) const double d0 = fl & 1 ? hs - (i) : (i) - hs, d1 = fl & 2 ? hs - (j) : (j) - hs, d2 = fl & 4 ? hs - (l) : (l) - hs, dn = (f - 1) * (d0 * n[0] + d1 * n[1] + d2 * n[2]), q[3] = {t->c[0] + d0 + dn * n[0], t->c[1] + d1 + dn * n[1], t->c[2] + d2 + dn * n[2]}
    const int64_t sy = b->n[2], sz = b->n[1] * b->n[2];
    const int ss = f > 1.15 ? 2 : 1;
    float *g = xm(4 * S3), *e = nullptr;
    double c0 = 0, m0 = 0;
    for (int z = 0; z < S; z++) for (int y = 0; y < S; y++) for (int x = 0; x < S; x++) {
        SRC(p, z, y, x);
        float v = 0;
        for (int h = 0; h < ss; h++) {
            const double o = ss == 1 ? 0 : (h - .5) * .5 * f;
            int64_t i[3];
            float q[3];
            for (int a = 0; a < 3; a++) { const double c = fmin(fmax(p[a] + o * n[a], 0), (double)b->n[a] - 1.001); i[a] = (int64_t)c, q[a] = (float)(c - (double)i[a]); }
            const uint8_t *c = b->ct + i[0] * sz + i[1] * sy + i[2];
#define X2(d) ((float)c[d] + q[2] * (float)(c[(d) + 1] - c[d]))
            const float a0 = X2(0) + q[1] * (X2(sy) - X2(0)), a1 = X2(sz) + q[1] * (X2(sz + sy) - X2(sz));
            v += a0 + q[0] * (a1 - a0);
        }
        v /= (float)ss, g[((size_t)z * S + (size_t)y) * S + (size_t)x] = v;
        if (v > .5f) c0++, m0 += v;
    }
    m0 /= fmax(c0, 1);
    if (harden) {
        smooth(g, sg);
        const double left = k * pow(GRN[1] * GRN[1] / (GRN[1] * GRN[1] + sg * sg), .75), add = GRN[0] * sqrt(fmax(1 - left * left, 0));   /* (what grain of its own is left; the rest is made up) */
        if (add > .1) {
            e = xm(4 * S3);
            for (int i = 0; i < S3; i += 2) { const double a = sqrt(-2 * log(ru(&r) + 1e-12)), h = 2 * M_PI * ru(&r); e[i] = (float)(a * cos(h)), e[i + 1] = (float)(a * sin(h)); }
            smooth(e, GRN[1]);
            double q = 0;
            for (int i = 0; i < S3; i += 7) q += e[i] * e[i];
            const float h = (float)(add / sqrt(q / (S3 / 7 + 1)));
            for (int i = 0; i < S3; i++) e[i] *= h;
        }
    }
    float lut[257];
    for (int i = 0; i < 257; i++) lut[i] = (float)(255 * pow(i / 255., gm));
    for (int z = 0; z < S; z++) for (int y = 0; y < S; y++) for (int x = 0; x < S; x++) {
        const size_t i = ((size_t)z * S + (size_t)y) * S + (size_t)x, o = sw ? ((size_t)z * S + (size_t)x) * S + (size_t)y : i;
        float v = g[i];
        if (v <= .5f) { w->u[o] = 0; continue; }
        v = fminf(fmaxf((float)(m0 + k * (v - m0)) + (e ? e[i] : 0), 1), 255);
        w->u[o] = (uint8_t)fminf(fmaxf(lut[(int)v] + (v - floorf(v)) * (lut[(int)v + 1] - lut[(int)v]) + .5f, 1), 255);
    }
    free(g), free(e);
    const int64_t hn[3] = {b->n[0] / 2, b->n[1] / 2, b->n[2] / 2}, hz = hn[1] * hn[2];
    int64_t np = 0;
    double mt = 0;
    for (int z = 0; z < H; z++) for (int y = 0; y < H; y++) for (int x = 0; x < H; x++) {
        const int i = sw ? (z * H + x) * H + y : (z * H + y) * H + x;
        SRC(p, 2 * z + .5, 2 * y + .5, 2 * x + .5);
        int64_t c[3], q[3];
        float h[3], v = 0;
        for (int a = 0; a < 3; a++) { const double o = (p[a] - .5) / 2; c[a] = (int64_t)fmin(fmax(rint(o), 0), (double)hn[a] - 1), q[a] = (int64_t)fmin(fmax(floor(o), 0), (double)hn[a] - 2), h[a] = (float)fmin(fmax(o - (double)q[a], 0), 1); }
        const int64_t j = c[0] * hz + c[1] * hn[2] + c[2];
        const int16_t v0 = b->W[j];
        int ok = v0 != -32768;
        const int m = ok && b->mk[j] & 1 && w->u[(2 * z * S + 2 * (sw ? x : y)) * S + 2 * (sw ? y : x)] > 0;
        for (int d = 0; d < 8 && ok; d++) {
            const int16_t e1 = b->W[(q[0] + (d >> 2)) * hz + (q[1] + (d >> 1 & 1)) * hn[2] + q[2] + (d & 1)];
            if (e1 == -32768 || abs(e1 - v0) > 154) ok = 0;
            else v += (d >> 2 ? h[0] : 1 - h[0]) * (d >> 1 & 1 ? h[1] : 1 - h[1]) * (d & 1 ? h[2] : 1 - h[2]) * (float)e1;
        }
        w->tw[i] = v0 == -32768 ? NAN : (ok ? v : (float)v0) / 256;
        w->m[i] = (float)m, w->t[i] = m ? w->tw[i] : 0, w->touch[i] = 0, w->wt[i] = 1, np += m, mt += w->t[i];
    }
    mt /= (double)(np ? np : 1);
    for (int i = 0; i < H3; i++) { if (w->m[i] > 0) w->t[i] -= (float)mt; if (!isn(w->tw[i])) w->tw[i] -= (float)mt; }
    memset(w->hint, 0, 4 * 4 * H3), w->pen[0] = w->pen[1] = 0, w->kind = K_EMPTY, w->nh = 0, w->real = 0;
    netin(w->u, w->x, w->fg);
    return np > 40000 ? 0 : -1;
}
/* step i is a real window's when the share says so: evenly spread, whatever the scrolls */
static int isreal(int64_t i) { return NR > NRV && floor((double)(i + 1) * RSH) > floor((double)i * RSH); }

/* ---- the net and its losses ---- */
static nt cut(nt x, int a, int64_t lo, int64_t hi) { return wsl(x, a, lo, hi); }
static nt chb(nt r) { return nt_adds(nt_sqrt(nt_adds(nt_square(r), .0025)), -.05); }
static nt pool2(nt x) { return nt_avg_pool(x, (int[]){2, 2, 2}, (int[]){2, 2, 2}, nullptr); }
static nt in5(int c, int n, const float *p) { return nt_input(NT_F32, 5, (int64_t[]){1, c, n, n, n}, p); }
typedef struct { nt ph, band, q, lt, lb, lq, lp; } outs;   /* lt: the turn loss (synthetic); lb lq lp: band, Q, phase steps (real) */
static nt lhand(nt ph, nt t, nt m, nt wm, nt nm, double hand)   /* one hand's; wm weighs a cell, and a pair by its two cells' mean, in sum and count alike */
{
    nt r = nt_mul(nt_sub(ph, nt_muls(t, hand)), m);
    nt l = nt_div(nt_sum_all(nt_mul(chb(nt_sub(r, nt_div(nt_sum_all(nt_mul(r, wm)), nm))), wm)), nm);
    static const int D[2] = {6, 16};
    for (int k = 0; k < 2; k++)
        for (int a = 2; a < 5; a++) {
            nt m0 = cut(m, a, D[k], H), m1 = cut(m, a, 0, H - D[k]), mm = nt_muls(nt_add(nt_mul(cut(wm, a, D[k], H), m1), nt_mul(m0, cut(wm, a, 0, H - D[k]))), .5);
            l = nt_add(l, nt_muls(nt_div(nt_sum_all(nt_mul(chb(nt_sub(cut(r, a, D[k], H), cut(r, a, 0, H - D[k]))), mm)), nt_adds(nt_sum_all(mm), 1)), (k ? FAR : 1) / 3));
        }
    return l;
}
static nt lsteps(nt ph, nt p3, nt m3, double hand)   /* the phase's steps 6 cells on against v3's */
{
    nt l = nt_const(0), r = nt_sub(ph, nt_muls(p3, hand));
    for (int a = 2; a < 5; a++) {
        nt m = cut(m3, a, 0, H - 6);
        l = nt_add(l, nt_muls(nt_div(nt_sum_all(nt_mul(chb(nt_sub(cut(r, a, 6, H), cut(r, a, 0, H - 6))), m)), nt_adds(nt_sum_all(m), 1)), 1. / 3));
    }
    return l;
}
static outs graph(const win *w)
{
    outs o = {0};
    W_HINT = HINT ? in5(4, H, w->hint) : nullptr;
    const wsm_trunk t = wsm_net(in5(1, S, w->x), 1);
    const wsm_heads h = wsm_out(&t, in5(1, S, w->fg));
    nt Q = wsm_q(&t);   /* (always built, so that every checkpoint holds all of v3) */
    o.ph = nt_add(h.p96, h.d96), o.band = pool2(nt_sigmoid(h.band)), o.q = pool2(Q);
    if (!w->real) {
        nt m = in5(1, H, w->m), tr = in5(1, H, w->t), wm = nt_mul(m, in5(1, H, w->wt)), nm = nt_adds(nt_sum_all(wm), 1);
        o.lt = nt_min(nt_add(lhand(o.ph, tr, m, wm, nm, 1), nt_input(NT_F32, 0, nullptr, &w->pen[0])), nt_add(lhand(o.ph, tr, m, wm, nm, -1), nt_input(NT_F32, 0, nullptr, &w->pen[1])));
    } else {
        nt mb = in5(1, H, w->mb), mq = in5(1, H, w->mq), m3 = in5(1, H, w->m3), p3 = in5(1, H, w->p3), d = nt_sub(o.q, in5(5, H, w->q));
        o.lb = nt_div(nt_sum_all(nt_mul(nt_square(nt_sub(o.band, in5(1, H, w->b3))), mb)), nt_adds(nt_sum_all(mb), 1));
        nt a = cut(d, 1, 0, 1), b = cut(d, 1, 1, 2), c = cut(d, 1, 2, 5);   /* |Q - v3's|^2 as 3 x 3 matrices */
        nt e = nt_add(nt_add(nt_add(nt_square(a), nt_square(b)), nt_square(nt_add(a, b))), nt_muls(nt_sum(nt_square(c), 1u << 1, 1), 2));
        o.lq = nt_div(nt_sum_all(nt_mul(e, mq)), nt_adds(nt_sum_all(mq), 1));
        o.lp = nt_min(lsteps(o.ph, p3, m3, 1), lsteps(o.ph, p3, m3, -1));
    }
    return o;
}
/* the angle between the normals of two Q (zz yy zy zx yx, st apart), degrees: with Q = n n' - 1/3, Q:P over |Q| |P| = (3 cos^2 - 1) / 2 */
static double qang(const float *p, const float *q, int st)
{
    const double a = p[0], b = p[st], c = p[2 * st], d = p[3 * st], e = p[4 * st], A = q[0], B = q[st], C = q[2 * st], D = q[3 * st], E = q[4 * st];
    const double pq = a * A + b * B + (a + b) * (A + B) + 2 * (c * C + d * D + e * E), pp = a * a + b * b + (a + b) * (a + b) + 2 * (c * c + d * d + e * e), qq = A * A + B * B + (A + B) * (A + B) + 2 * (C * C + D * D + E * E);
    if (pp < 1e-6 || qq < 1e-6) return 90;
    return acos(sqrt(fmin(fmax((2 * pq / sqrt(pp * qq) + 1) / 3, 0), 1))) * 180 / M_PI;
}
/* a window's phase against the truth: sums for the shares of papyrus pairs over half a turn off 6 cells apart; of pairs over .75 of a true turn apart, the share right within a half, all and those with an
   end on touching papyrus; and the turns kept: the phase's own steps 16 cells on over the true ones (pairs over a turn), all and touching */
enum { J_N, J_OFF, J_NEXT, J_RIGHT, J_TN, J_TR, J_T, J_P, J_TT, J_TP, J_SD, J_LOSS, J_W, NJ };
static void judge(const float *ph, const win *w, double o[NJ])
{
    double dot = 0;
    for (int i = 0; i + H + 1 < H3; i += 2) for (int a = 0; a < 2; a++) { const int j = i + (a ? H : 1); if (w->m[i] > 0 && w->m[j] > 0) dot += (ph[j] - ph[i]) * (w->t[j] - w->t[i]); }
    const float hand = w->pen[1] > 0 ? 1.f : w->pen[0] > 0 ? -1.f : dot >= 0 ? 1.f : -1.f;
    double n = 0, rm = 0, rs = 0;
    for (int i = 0; i < H3; i++) if (w->m[i] > 0) { const double r = ph[i] - hand * w->t[i]; n++, rm += r, rs += r * r; }
    o[J_SD] += sqrt(fmax(rs / fmax(n, 1) - pow(rm / fmax(n, 1), 2), 0)), o[J_W]++;
    for (int a = 0; a < 3; a++) {
        const int st = a == 0 ? H * H : a == 1 ? H : 1;
        for (int i = 0; i < H3; i++) {
            if (w->m[i] == 0) continue;
            const int c = coord(i, a);
            if (c + 6 < H && w->m[i + 6 * st] > 0) {
                const float dt = hand * (w->t[i + 6 * st] - w->t[i]), e = fabsf(ph[i + 6 * st] - ph[i] - dt);
                const int tc = w->touch[i] | w->touch[i + 6 * st];
                o[J_N]++, o[J_OFF] += e > .5f;
                if (fabsf(dt) > .75f) o[J_NEXT]++, o[J_RIGHT] += e < .5f, o[J_TN] += tc, o[J_TR] += tc && e < .5f;
            }
            if (c + 16 < H && w->m[i + 16 * st] > 0) {
                const float dt = hand * (w->t[i + 16 * st] - w->t[i]), dp = (ph[i + 16 * st] - ph[i]) * (dt < 0 ? -1 : 1);
                if (fabsf(dt) > 1) { o[J_T] += fabsf(dt), o[J_P] += dp; if (w->touch[i] | w->touch[i + 16 * st]) o[J_TT] += fabsf(dt), o[J_TP] += dp; }
            }
        }
    }
}
/* turns the hint and the loss to the hand the net gives the window when it is told nothing */
static float *ALONE;
static void rehand(win *w)
{
    if (w->kind == K_EMPTY || !HINT) return;
    static float *z, *ph;
    if (!z) z = calloc(4 * H3, 4), ph = xm(4 * H3);
    float *h = w->hint;
    w->hint = z;
    nt_step_begin(), nt_out(graph(w).ph, ph), nt_step_end();
    w->hint = h, ALONE = ph;
    double n = 0, a = 0, b = 0, ab = 0;
    if (w->kind == K_SELF) {
        for (int i = 0; i < H3; i++) if (h[3 * H3 + i] > 0) a += ph[i], n++;
        for (int i = 0; i < H3; i++) if (h[3 * H3 + i] > 0) { const float q = (float)(2 * M_PI) * ph[i]; h[i] = cosf(q), h[H3 + i] = sinf(q), h[2 * H3 + i] = (float)((ph[i] - a / n) / 4); }
        return;
    }
    for (int i = 0; i < H3; i++) if (h[3 * H3 + i] > 0) { const double v = h[2 * H3 + i]; n++, a += ph[i], b += v, ab += ph[i] * v; }
    if (ab - a * b / fmax(n, 1) < 0) {
        for (int i = H3; i < 3 * H3; i++) h[i] = -h[i];
        const float q = w->pen[0];
        w->pen[0] = w->pen[1], w->pen[1] = q;
    }
}
static int VN;
static win *VW, *RW;
static void row(int step, const char *nm, const double *o)
{
    printf("val %d %-13s n %2.0f loss %.4f | pairs 12 voxels apart over 1/2 turn off %.2f%%; next sheet right %.2f%% (touching %.2f%%); turns kept %.4f (touching %.4f); spread %.3f\n", step, nm, o[J_W], o[J_LOSS] / o[J_W],
           100 * o[J_OFF] / fmax(o[J_N], 1), 100 * o[J_RIGHT] / fmax(o[J_NEXT], 1), 100 * o[J_TR] / fmax(o[J_TN], 1), o[J_P] / fmax(o[J_T], 1e-9), o[J_TP] / fmax(o[J_TT], 1e-9), o[J_SD] / o[J_W]);
}
static void validate(int step)
{
    float *ph = xm(4 * H3), l[3];
    static double s[NK + 4][NJ];
    memset(s, 0, sizeof s);
    double told[NK][3] = {0};
    for (int v = 0; v < VN; v++) {
        win *w = &VW[v];
        rehand(w);
        nt_step_begin();
        const outs g = graph(w);
        nt_out(g.ph, ph), nt_out(g.lt, l), nt_step_end();
        double o[NJ] = {0};
        judge(ph, w, o), o[J_LOSS] = l[0];
        const int b = w->s < .93 ? 0 : w->s < 1.08 ? 1 : 2;
        for (int i = 0; i < NJ; i++) s[w->kind][i] += o[i], s[NK + b][i] += o[i], s[NK + 3][i] += o[i];
        if (w->kind != K_EMPTY) { double a[NJ] = {0}; judge(ALONE, w, a), told[w->kind][0]++, told[w->kind][1] += o[J_RIGHT] / fmax(o[J_NEXT], 1), told[w->kind][2] += a[J_RIGHT] / fmax(a[J_NEXT], 1); }
    }
    static const char *const SN[4] = {"thin", "as is", "thick", "ALL"};
    for (int k = 0; k < NK + 4; k++) if (s[k][J_W] > 0 && (HINT || k >= NK)) row(step, k < NK ? KN[k] : SN[k - NK], s[k]);
    for (int k = 1; k < NK; k++) if (told[k][0] > 0) printf("val %d told %-13s next sheet right %.2f%%, the same windows told nothing %.2f%%\n", step, KN[k], 100 * told[k][1] / told[k][0], 100 * told[k][2] / told[k][0]);
    if (NRV) {
        float *q = xm(4 * 5 * H3), *b = xm(4 * H3);
        double sh = 0, lo = 0, ga = 0, sl[3] = {0}, ns = 0, sb = 0, g0 = 0, g1 = 0;
        int64_t ha[901] = {0}, nq = 0;
        for (int v = 0; v < NRV; v++) {
            win *w = &RW[v];
            nt_step_begin();
            const outs g = graph(w);
            nt_out(g.ph, ph), nt_out(g.band, b), nt_out(g.q, q), nt_out(g.lb, l), nt_out(g.lq, l + 1), nt_out(g.lp, l + 2), nt_step_end();
            for (int i = 0; i < 3; i++) sl[i] += l[i];
            double dot = 0;
            for (int i = 0; i + H < H3; i++) if (w->m3[i] > 0) dot += (ph[i + H] - ph[i]) * (w->p3[i + H] - w->p3[i]) + (ph[i + 1] - ph[i]) * (w->p3[i + 1] - w->p3[i]);
            const float hd = dot < 0 ? -1.f : 1.f;
            for (int i = 0; i < H3; i++) {
                if (w->mb[i] > 0) sh += w->b3[i] >= .5f, lo += w->b3[i] >= .5f && b[i] < .5f, ga += w->b3[i] < .5f && b[i] >= .5f;
                if (w->mq[i] > 0) nq++, ha[(int)(10 * qang(w->q + i, q + i, H3))]++;
                for (int a = 0; a < 3; a++) if (w->m3[i] > 0 && coord(i, a) + 6 < H) { const int j = i + 6 * (a == 0 ? H * H : a == 1 ? H : 1); const float d3 = w->p3[j] - w->p3[i], d = hd * (ph[j] - ph[i]); ns++, sb += fabsf(d - d3) > .5f, g0 += fabsf(d3), g1 += d3 < 0 ? -d : d; }
            }
        }
        int m = 0;
        for (int64_t c = 0; m < 900 && (c += ha[m]) < nq / 2;) m++;
        printf("val %d real n %d: band %.5f Q %.5f steps %.5f | v3's sheet cells lost %.2f%%, gained %.2f%%; normals turned %.1f degrees (middle); steps of 12 voxels over 1/2 turn off v3's sure ones %.2f%%, their size %.4f of v3's\n", step, NRV,
               sl[0] / NRV, sl[1] / NRV, sl[2] / NRV, 100 * lo / fmax(sh, 1), 100 * ga / fmax(sh, 1), m / 10., 100 * sb / fmax(ns, 1), g1 / fmax(g0, 1e-9));
        free(q), free(b);
    }
    fflush(stdout), free(ph);
}

/* ---- real: windows with v3's answers and where it agrees with itself ---- */
static void ask(const uint8_t *u, const char *ckpt, float *ph, float *b, float *q)
{
    static int loaded;
    static float *x, *fg;
    if (!x) x = xm(4 * S3), fg = xm(4 * S3);
    netin(u, x, fg);
    nt_step_begin();
    const wsm_trunk t = wsm_net(in5(1, S, x), 1);
    const wsm_heads h = wsm_out(&t, in5(1, S, fg));
    nt Q = pool2(wsm_q(&t));
    if (!loaded && wsm_load(ckpt)) exit(1);
    loaded = 1;
    nt_out(nt_add(h.p96, h.d96), ph), nt_out(pool2(nt_sigmoid(h.band)), b), nt_out(Q, q), nt_step_end();
}
static int cmd_real(int argc, char **argv)
{
    int per = 24;
    if (argc < 5) return fprintf(stderr, "usage: wsmtrain real CKPT LIST OUTDIR [--n 24] [--seed 1]\n"), 2;
    for (int i = 5; i + 1 < argc; i += 2) if (!strcmp(argv[i], "--n")) per = atoi(argv[i + 1]); else if (!strcmp(argv[i], "--seed")) SEED = strtoull(argv[i + 1], nullptr, 10); else die("option", argv[i]);
    mkdir(argv[4], 0755);
    char l[2048], p[1200];
    snprintf(p, sizeof p, "%s/windows.txt", argv[4]);
    FILE *f = fopen(argv[3], "r"), *o = fopen(p, "w");
    if (!f || !o) die("cannot open", f ? p : argv[3]);
    float *P[3], *B[3], *Q[3];
    for (int k = 0; k < 3; k++) P[k] = xm(4 * H3), B[k] = xm(4 * H3), Q[k] = xm(4 * 5 * H3);
    uint8_t *u[3], *W = xm(RWIN);
    for (int k = 0; k < 3; k++) u[k] = xm(S3);
    double tS = 0, tL = 0, tn = 0, tb = 0;
    int64_t ha[901] = {0}, nA = 0;
    while (fgets(l, sizeof l, f)) {
        char nm[256], z[1024];
        long long N[3];
        const int k0 = sscanf(l, "%255s %1023s %lld %lld %lld", nm, z, N, N + 1, N + 2);
        if (k0 < 2 || *nm == '#') continue;
        if (k0 != 2) die("LIST: NAME ZARR, not", l);
        nt_arr *a = nt_arr_open(z);
        if (!a) die(nt_data_error(), z);
        nt_arr_cache(a, 1ll << 30);
        int64_t n[3];
        nt_arr_shape(a, n);
        uint64_t r = SEED * 7919 + 17;
        for (const char *c = nm; *c; c++) r = r * 31 + (uint64_t)*c;
        int kept = 0;
        double S0 = 0, L0 = 0, N0 = 0, B0 = 0, M0 = 0;
        for (int t = 0; kept < per && t < 4 * per; t++) {
            int64_t og[3][3];
            for (int i = 0; i < 3; i++) og[0][i] = 2 * (int64_t)(ru(&r) * (double)(n[i] - S + 1) / 2);
            for (int k = 1; k < 3; k++) for (int i = 0; i < 3; i++) {   /* 20 - 60 voxels aside, back inside where the box ends */
                int64_t d = 20 + 2 * (int64_t)(rn(&r) % 21);
                if (rn(&r) & 1) d = -d;
                if (og[0][i] + d < 0 || og[0][i] + d + S > n[i]) d = -d;
                if (og[0][i] + d < 0 || og[0][i] + d + S > n[i]) d = 0;
                og[k][i] = og[0][i] + d;
            }
            if (nt_arr_read(a, (int64_t[]){og[0][0], og[0][1], og[0][2], S, S, S}, NT_D_U8, u[0])) die(nt_data_error(), z);
            int64_t c = 0;
            for (int i = 0; i < S3; i++) c += u[0][i] > 0;
            if (c < S3 / 3) continue;
            for (int k = 1; k < 3; k++) if (nt_arr_read(a, (int64_t[]){og[k][0], og[k][1], og[k][2], S, S, S}, NT_D_U8, u[k])) die(nt_data_error(), z);
            for (int k = 0; k < 3; k++) ask(u[k], argv[2], P[k], B[k], Q[k]);
            uint8_t *bd = W + S3, *mk = bd + H3;
            int8_t *q8 = (int8_t *)(mk + H3);
            int16_t *p16 = xm(2 * H3);
            memcpy(W, u[0], S3), memset(mk, 7, H3);
            for (int i = 0; i < H3; i++) bd[i] = (uint8_t)lrintf(255 * B[0][i]), p16[i] = (int16_t)lrintf(fminf(fmaxf(P[0][i], -15.9f), 15.9f) * 2048);
            for (int i = 0; i < 5 * H3; i++) q8[i] = (int8_t)lrintf(127 * fminf(fmaxf(Q[0][i], -1), 1));
            for (int k = 1; k < 3; k++) {
                const int64_t d[3] = {(og[k][0] - og[0][0]) / 2, (og[k][1] - og[0][1]) / 2, (og[k][2] - og[0][2]) / 2};
                double dot = 0;
                for (int pass = 0; pass < 2; pass++) {
                    const float sg = dot < 0 ? -1.f : 1.f;
                    for (int i = 0; i < H3; i++) {
                        const int64_t q[3] = {coord(i, 0) - d[0], coord(i, 1) - d[1], coord(i, 2) - d[2]};
                        const int in = q[0] >= 6 && q[1] >= 6 && q[2] >= 6 && q[0] < H - 12 && q[1] < H - 12 && q[2] < H - 12 && coord(i, 0) < H - 6 && coord(i, 1) < H - 6 && coord(i, 2) < H - 6;
                        if (!in) { if (pass) mk[i] = 0; continue; }
                        const int64_t j = (q[0] * H + q[1]) * H + q[2];
                        if (!pass) { dot += (P[0][i + H] - P[0][i]) * (P[k][j + H] - P[k][j]) + (P[0][i + 1] - P[0][i]) * (P[k][j + 1] - P[k][j]); continue; }
                        const double an = B[0][i] >= .5f ? qang(Q[0] + i, Q[k] + j, H3) : 90;
                        int st = 1, wr_ = 0;
                        for (int x = 0; x < 3; x++) { const int e = 6 * (x == 0 ? H * H : x == 1 ? H : 1); const float dd = fabsf(P[0][i + e] - P[0][i] - sg * (P[k][j + e] - P[k][j])); st &= dd < .15f, wr_ += dd > .5f; }
                        if (fabsf(B[0][i] - B[k][j]) > .2f) mk[i] &= ~1;
                        if (B[0][i] < .5f || B[k][j] < .5f || an > 10) mk[i] &= ~2;
                        if (!st || !u[0][8 * 0 + (2 * coord(i, 0) * S + 2 * coord(i, 1)) * S + 2 * coord(i, 2)]) mk[i] &= ~4;
                        N0 += 3, B0 += wr_;
                        if (B[0][i] >= .5f) S0++, L0 += B[k][j] < .5f, ha[(int)fmin(10 * an, 900)]++, nA++;
                    }
                }
            }
            for (int i = 0; i < H3; i++) M0 += mk[i] >> 2 & 1;
            memcpy(q8 + 5 * H3, p16, 2 * H3), free(p16);
            snprintf(p, sizeof p, "%s-%03d.win", nm, kept++), wr(argv[4], p, W, RWIN);
            fprintf(o, "%s/%s\t%lld\t%lld\t%lld\n", argv[4], p, (long long)og[0][0], (long long)og[0][1], (long long)og[0][2]), fflush(o);
        }
        printf("wsmtrain real: %-10s %d windows; v3 against itself, shifted: %.2f%% of its sheet cells lost; steps of 12 voxels over half a turn apart %.2f%%; the phase counts on %.0f%% of the cells\n", nm, kept, 100 * L0 / fmax(S0, 1), 100 * B0 / fmax(N0, 1), 100 * M0 / fmax((double)kept * H3, 1)), fflush(stdout);
        tS += S0, tL += L0, tn += N0, tb += B0, nt_arr_close(a);
    }
    int m = 0;
    for (int64_t c = 0; m < 900 && (c += ha[m]) < nA / 2;) m++;
    printf("wsmtrain real: all: %.2f%% lost, steps %.2f%%, normals %.1f degrees apart (middle)\n", 100 * tL / fmax(tS, 1), 100 * tb / fmax(tn, 1), m / 10.);
    fclose(f);
    return fclose(o) != 0;
}

/* ---- windows made ahead ---- */
static win WQ[NQ];
static _Atomic int64_t NEXT, DONE;
static _Atomic int STOP;
static const char *GDUMP;   /* --gdump FILE: every step's gradients (before the norm is held), f32, tensor after tensor, step after step; their names and sizes to FILE.txt */
static int ASSYN;   /* --as-syn 1: real windows under the turn loss, v3's own phase the truth: only to time a synthetic step without a packed scroll */
static int FIXED;   /* --fixed N: the same N windows again and again (can the loss be learnt at all?) */
static void *worker(void *)
{
    for (;;) {
        const int64_t i = atomic_fetch_add(&NEXT, 1);
        win *w = &WQ[i % NQ];
        while (i >= atomic_load(&DONE) + NQ) { if (atomic_load(&STOP)) return nullptr; usleep(500); }
        uint64_t r = SEED * 1000003 + (uint64_t)(FIXED ? i % FIXED : i) * 7919;
        if (isreal(i)) {
            const int j = FIXED ? (int)(i % FIXED) % (NR - NRV) : (int)(ru(&r) * (NR - NRV));
            make_real(w, j, rn(&r), 1);
            if (ASSYN) { w->real = 0; for (int k = 0; k < H3; k++) w->t[k] = w->m3[k] > 0 ? w->p3[k] : 0, w->m[k] = w->m3[k], w->wt[k] = 1; }
        }
        else if (NTB) { for (int k = 0; make_trust(w, &TW[0][FIXED ? i % FIXED % NTW[0] : (int64_t)(ru(&r) * NTW[0])], rn(&r), HARDEN); k++) if (k > 100) die("no trusted windows", nullptr); }
        else for (int k = 0; make(w, 0, rn(&r), -1); k++) if (k > 100) die("no windows with papyrus", nullptr);
        atomic_store(&w->full, 1);
    }
}
static int cmd_train(int argc, char **argv, int check)
{
    if (argc < 5 - check) return fprintf(stderr, "usage: the head of src/wsmtrain.c\n"), 2;
    const char *ck = argv[2], *out = check ? nullptr : argv[4], *vl = check && strcmp(argv[3], "-") ? argv[3] : nullptr, *rl = nullptr, *tl_ = nullptr, *thaw = "all";
    int64_t steps = 2000, warm = 100, save = 500, ve = 250;
    int nw = 6, vn = 24;
    double lr = 2e-5, lrn = 3e-4;
    for (int i = 5 - check; i < argc; i += 2) {
        const char *a = argv[i], *v = i + 1 < argc ? argv[i + 1] : nullptr;
        if (!v) die("no value for", a);
        const struct { const char *n; double *d; int64_t *l; int *i; const char **s; } O[] = {
            {"--val", .s = &vl}, {"--real", .s = &rl}, {"--thaw", .s = &thaw}, {"--real-share", .d = &RSH}, {"--real-val", .i = &NRV}, {"--steps", .l = &steps}, {"--lr", .d = &lr}, {"--lr-new", .d = &lrn}, {"--warmup", .l = &warm},
            {"--hard", .d = &HARD}, {"--touch", .d = &TOUCH}, {"--far", .d = &FAR}, {"--wband", .d = &WB}, {"--wq", .d = &WQL}, {"--wphase", .d = &WP}, {"--val-n", .i = &vn}, {"--val-every", .l = &ve}, {"--save", .l = &save},
            {"--workers", .i = &nw}, {"--hint", .i = &HINT}, {"--fixed", .i = &FIXED}, {"--as-syn", .i = &ASSYN}, {"--gdump", .s = &GDUMP}, {"--trust", .s = &tl_}, {"--harden", .i = &HARDEN}};
        const struct { const char *n; double *d; } P2[] = {{"--squeeze", SQ}, {"--blur", BLR}, {"--contrast", CON}, {"--grain", GRN}};
        int two = 0;
        for (size_t j = 0; j < sizeof P2 / sizeof *P2; j++) if (!strcmp(a, P2[j].n)) { if (sscanf(v, "%lf,%lf", P2[j].d, P2[j].d + 1) != 2) die("two numbers for", a); two = 1; }
        if (two) continue;
        size_t k = 0;
        for (; k < sizeof O / sizeof *O && strcmp(a, O[k].n); k++) ;
        if (k < sizeof O / sizeof *O) { if (O[k].d) *O[k].d = atof(v); if (O[k].l) *O[k].l = atoll(v); if (O[k].i) *O[k].i = atoi(v); if (O[k].s) *O[k].s = v; }
        else if (!strcmp(a, "--seed")) SEED = strtoull(v, nullptr, 10);
        else if (strcmp(a, "--scale") || sscanf(v, "%lf,%lf", &SLO, &SHI) != 2 || SLO <= 0 || SHI < SLO) die("option", a);
    }
    const int NB0 = check || strcmp(argv[3], "-");   /* (SYN.txt "-": real windows only) */
    if (rl) load_real(rl);
    if (tl_) load_trust(tl_);
    if (tl_ && (NB0 && !check)) die("--trust goes with - for SYN.txt", nullptr);
    if (!NB0 && !NTB) RSH = 1;
    if ((!NB0 && !NR && !NTB) || (ASSYN && NB0)) die("without scrolls: --real", nullptr);
    if (check) NRV = NR;
    if (NRV > NR || (NR && !check && (NRV == NR || RSH <= 0 || (RSH >= 1 && (NB0 || NTB))))  || nw < 1 || ve < 1 || save < 1) die("bad settings", nullptr);
    if (!check && NB0) load_syn(argv[3], 0);
    if (vl) load_syn(vl, 1), VN = vn;
    if (NTB) { if (vl) die("--trust brings its own windows to check on", nullptr); VN = 2 * NTW[1]; }
    RW = calloc((size_t)NRV + 1, sizeof *RW), VW = calloc((size_t)VN + 1, sizeof *VW);
    for (int v = 0; v < NRV; v++) walloc(&RW[v]), make_real(&RW[v], NR - NRV + v, 1, 0);
    {   /* (the same windows whatever the settings: scale .8 - 1.25, half of them where sheets touch) */
        const double a = SLO, b = SHI, c = HARD, d = TOUCH;
        SLO = .8, SHI = 1.25, HARD = .5, TOUCH = 2;
        for (int v = 0; v < VN; v++) {
            uint64_t r = 0x5eed0000ull + (uint64_t)v * 31337;
            walloc(&VW[v]);
            if (NTB) { if (make_trust(&VW[v], &TW[1][v / 2], rn(&r), v & 1)) die("a window to check on without trusted papyrus", nullptr); continue; }   /* (each as it is, then hard: the rows "as is" and "thin") */
            for (int k = 0; make(&VW[v], 1, rn(&r), HINT ? (const int[]){K_EMPTY, K_TRUTH, K_TURN, K_TRUTH, K_DRIFT, K_SHEET, K_MERGE, K_TRUTH}[v % 8] : K_EMPTY); k++) if (k > 100) die("no windows to check on", nullptr);
        }
        SLO = a, SHI = b, HARD = c, TOUCH = d;
    }
    /* the parameters: the net built once, then the weights */
    const double t00 = now();
    win *w0 = xm(sizeof *w0);
    walloc(w0), w0->real = 1, w0->fg[0] = 1;
    float l[3];
    nt_step_begin();
    nt_out(graph(w0).lb, l);
    if (wsm_load(ck)) return 1;
    nt_step_end();
    nt *PG[2] = {xm(sizeof(nt) * (size_t)W_NREG), xm(sizeof(nt) * (size_t)W_NREG)};
    int NG[2] = {0}, left = 0;
    for (int i = 0; i < W_NREG; i++) {
        const char *n = W_REG[i].name;
        if (!strcmp(thaw, "dec") && !strncmp(n, "backbone.", 9)) { left++; continue; }
        const int g = !strncmp(n, "hint.", 5);
        PG[g][NG[g]++] = W_REG[i].p;
    }
    if (check) { validate(0); return 0; }
    nt_opt opt[2] = {0};
    for (int q = 0; q < 2; q++) if (NG[q]) nt_opt_init(&opt[q], NT_ADAMW, NG[q], PG[q]), opt[q].wd = 0;
    mkdir(out, 0755);
    char p[1200], tmp[1210];
    snprintf(p, sizeof p, "%s/last.nwc", out);
    struct stat sb;
    int64_t s0 = 0;
    if (!stat(p, &sb)) { if (nt_load_opt(p, &opt[0])) die("cannot load", p); s0 = opt[1].t = opt[0].t; }
    printf("wsmtrain: %d scrolls (%d to check on), %d real windows (%d to check on), %d tensors trained, %d new, %d left; from step %lld; %s\n", NB[0], NB[1], NR - NRV, NRV, NG[0], NG[1], left, (long long)s0, HINT ? "hints" : "no hints"), fflush(stdout);
    if (VN || NRV) validate((int)s0);
    for (int i = 0; i < NQ; i++) walloc(&WQ[i]);
    atomic_store(&NEXT, s0), atomic_store(&DONE, s0);
    for (int i = 0; i < nw; i++) { pthread_t t; pthread_create(&t, nullptr, worker, nullptr), pthread_detach(t); }
    snprintf(tmp, sizeof tmp, "%s/train.tsv", out);
    FILE *lf = fopen(tmp, "a");
    if (!lf) die("cannot write", tmp);
    const int n = NG[0] + NG[1];
    nt *all = xm(sizeof(nt) * (size_t)n), *g = xm(sizeof(nt) * (size_t)n);
    memcpy(all, PG[0], sizeof(nt) * (size_t)NG[0]), memcpy(all + NG[0], PG[1], sizeof(nt) * (size_t)NG[1]);
    double av[4] = {0}, tl = now(), tw = 0;
    int na[2] = {0};
    for (int64_t s = s0; s < steps; s++) {
        win *w = &WQ[s % NQ];
        const double t0 = now();
        while (!atomic_load(&w->full)) usleep(200);
        tw += now() - t0;
        const double k = s < warm ? (double)(s + 1) / (double)warm : .05 + .95 * .5 * (1 + cos(M_PI * (double)(s - warm) / (double)(steps > warm ? steps - warm : 1)));
        opt[0].lr = lr * k, opt[1].lr = lrn * k;
        rehand(w);
        float gn = 0;
        l[0] = l[1] = l[2] = 0;
        nt_step_begin();
        const outs o = graph(w);
        nt L = w->real ? nt_add(nt_add(nt_muls(o.lb, WB), nt_muls(o.lq, WQL)), nt_muls(o.lp, WP)) : o.lt;
        nt_grad(L, n, all, g);
        static float **gb;
        static FILE *gf;
        if (GDUMP) {
            if (!gf) {
                snprintf(tmp, sizeof tmp, "%s.txt", GDUMP);
                FILE *q = fopen(tmp, "w");
                if (!q || !(gf = fopen(GDUMP, "wb"))) die("cannot write", GDUMP);
                gb = calloc((size_t)n, sizeof *gb);
                for (int i = 0; i < n; i++) {
                    int64_t c = 1;
                    const char *nm = "?";
                    for (int d = 0; d < nt_rank(all[i]); d++) c *= nt_dim(all[i], d);
                    for (int j = 0; j < W_NREG; j++) if (W_REG[j].p == all[i]) nm = W_REG[j].name;
                    gb[i] = calloc((size_t)c, 4), fprintf(q, "%s %lld\n", nm, (long long)c);
                }
                fclose(q);
            }
            for (int i = 0; i < n; i++) if (g[i]) nt_out(g[i], gb[i]);
        }
        nt s2 = nt_const(0);
        for (int i = 0; i < n; i++) if (g[i]) s2 = nt_add(s2, nt_sum_all(nt_square(g[i])));
        nt sc = nt_min(nt_const(1), nt_rsqrt(nt_adds(s2, 1e-12)));   /* the gradient's norm held to 1 */
        for (int i = 0; i < n; i++) if (g[i]) g[i] = nt_mul(g[i], sc);
        if (NG[0]) nt_opt_step(&opt[0], g);
        if (NG[1]) nt_opt_step(&opt[1], g + NG[0]);
        if (w->real) nt_out(o.lb, l), nt_out(o.lq, l + 1), nt_out(o.lp, l + 2);
        else nt_out(o.lt, l);
        nt_out(s2, &gn), nt_step_end();
        if (GDUMP) for (int i = 0; i < n; i++) {
            size_t c = 1;
            for (int d = 0; d < nt_rank(all[i]); d++) c *= (size_t)nt_dim(all[i], d);
            if (fwrite(gb[i], 4, c, gf) != c) die("cannot write", GDUMP);
        }
        if (GDUMP && s + 1 == steps && fclose(gf)) die("cannot write", GDUMP);
        if (!isfinite(l[0] + l[1] + l[2] + gn)) die("the loss is not a number", nullptr);
        if (s == s0) { const nt_mem_info mi = nt_mem_last(); printf("wsmtrain: arena %.2f GB, live peak %.2f, parameters %.2f; %d recomputed, %d offloaded; the first step %.1f s, %.1f s since the start\n", (double)mi.arena / 1e9, (double)mi.live / 1e9, (double)mi.params / 1e9, mi.recompute, mi.offload, now() - t0, now() - t00), tl = now(), tw = 0; }
        fprintf(lf, "%lld\t%.5f\t%s\t%.5f\t%.5f\t%.3f\t%.3f\t%.2f\n", (long long)s + 1, (double)l[0], w->real ? "real" : "syn", (double)l[1], (double)l[2], sqrt((double)gn), now() - t0, w->s);
        if (w->real) av[1] += l[0], av[2] += l[1], av[3] += l[2], na[1]++;
        else av[0] += l[0], na[0]++;
        atomic_store(&w->full, 0), atomic_fetch_add(&DONE, 1);
        if ((s + 1) % 50 == 0) {
            fflush(lf), printf("step %lld turns %.4f", (long long)s + 1, av[0] / fmax(na[0], 1));
            if (na[1]) printf("; real: band %.5f Q %.5f steps %.5f", av[1] / na[1], av[2] / na[1], av[3] / na[1]);
            printf(" | %.2f s a step (waits %.2f)\n", (now() - tl) / (na[0] + na[1]), tw / (na[0] + na[1])), fflush(stdout);
            memset(av, 0, sizeof av), na[0] = na[1] = 0, tw = 0, tl = now();
        }
        if ((s + 1) % save == 0 || s + 1 == steps) {
            snprintf(tmp, sizeof tmp, "%s/w-%06lld.nwc", out, (long long)s + 1);   /* the weights alone, to choose from */
            if (nt_save(tmp)) die("cannot write", tmp);
            snprintf(tmp, sizeof tmp, "%s.tmp", p);
            if (nt_save_opt(tmp, &opt[0]) || rename(tmp, p)) die("cannot write", p);
        }
        if ((VN || NRV) && ((s + 1) % ve == 0 || s + 1 == steps)) { const double a = now(); validate((int)s + 1), tl += now() - a; }
    }
    atomic_store(&STOP, 1);
    return fclose(lf) != 0;
}
static int cmd_dump(int argc, char **argv)
{
    const int tr = argc > 3 && strstr(argv[2], "trust") != nullptr;   /* (a list of --trust: as it is, then hard) */
    if (argc < 4) return fprintf(stderr, "usage: wsmtrain dump SYN.txt OUTDIR [N]\n"), 2;
    if (tr) load_trust(argv[2]); else load_syn(argv[2], 0);
    if (tr && argc > 5) for (int i = 5; i + 1 < argc; i += 2) if (sscanf(argv[i + 1], "%lf,%lf", !strcmp(argv[i], "--squeeze") ? SQ : !strcmp(argv[i], "--blur") ? BLR : !strcmp(argv[i], "--contrast") ? CON : GRN, (!strcmp(argv[i], "--squeeze") ? SQ : !strcmp(argv[i], "--blur") ? BLR : !strcmp(argv[i], "--contrast") ? CON : GRN) + 1) != 2) die("two numbers for", argv[i]);
    mkdir(argv[3], 0755);
    win w;
    walloc(&w);
    for (int i = 0; i < (argc > 4 ? atoi(argv[4]) : 6); i++) {
        const double t0 = now();
        uint64_t r = SEED * 1000003 + (uint64_t)i * 7919;
        if (tr) make_trust(&w, &TW[0][(i / 2 * 37) % NTW[0]], 77 + (uint64_t)(i / 2), i & 1);
        else while (make(&w, 0, rn(&r), -1)) ;
        double pa = 0, to = 0, lo = 1e9, hi = -1e9;
        for (int j = 0; j < H3; j++) if (w.m[j] > 0) pa++, to += w.touch[j], lo = fmin(lo, w.t[j]), hi = fmax(hi, w.t[j]);
        printf("window %d: scale %.2f, papyrus %.2f, touching %.2f of it, turns %.1f, made in %.2f s\n", i, w.s, pa / H3, to / pa, hi - lo, now() - t0);
        char p[64];
        snprintf(p, sizeof p, "w%02d.ct.u8", i), wr(argv[3], p, w.u, S3);
        snprintf(p, sizeof p, "w%02d.t.f32", i), wr(argv[3], p, w.t, 4 * H3);
        snprintf(p, sizeof p, "w%02d.m.f32", i), wr(argv[3], p, w.m, 4 * H3);
        snprintf(p, sizeof p, "w%02d.wt.f32", i), wr(argv[3], p, w.wt, 4 * H3);
    }
    return 0;
}
static int cmd_strip(int argc, char **argv)
{
    if (argc != 4) return fprintf(stderr, "usage: wsmtrain strip CKPT OUT.nwc\n"), 2;
    win *w = xm(sizeof *w);
    float l;
    walloc(w), w->real = 1, w->fg[0] = 1;
    nt_step_begin(), nt_out(graph(w).lb, &l);
    if (wsm_load(argv[2])) return 1;
    nt_step_end();
    return nt_save(argv[3]) ? 1 : 0;
}
int main(int argc, char **argv)
{
    const char *c = argc > 1 ? argv[1] : "";
    setenv("NWC_PREC", "auto", 0);
    if (!strcmp(c, "pack")) return cmd_pack(argc, argv);
    if (!strcmp(c, "real")) return cmd_real(argc, argv);
    if (!strcmp(c, "dump")) return cmd_dump(argc, argv);
    if (!strcmp(c, "train")) return cmd_train(argc, argv, 0);
    if (!strcmp(c, "strip")) return cmd_strip(argc, argv);
    if (!strcmp(c, "check")) return cmd_train(argc, argv, 1);
    return fprintf(stderr, "usage: wsmtrain pack|real|dump|train|check|strip ... (the head of src/wsmtrain.c)\n"), 2;
}
