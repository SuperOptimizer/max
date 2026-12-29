/* first24: the trainer of the 2.4 um net (docs/ink3d.md). A cube of a scan at its own voxels in, brought to 2.4 um on the card; targets: a dense 3D ink map at 4.8 um (phase 1: Paris 4's), label
   volumes at 8 to 9.6 um that know some places only, or both (where a label knows a place, the map is not asked).

     first24 train BLOCKS OUT --ct ZARR/0 --ink ZARR/0 --hold BOXES --net24 W/D/U[/N,W] [--out 2.4 (9.6, 4.8)] [--p 1024] [--steps N] [--flat F] [--stop N] [--lr 1e-3] [--warmup 200] [--ema .999] [--ramp 99] [--clip 10] [--save 500] [--seed 1]
             [--workers 12] [--from CKPT] [--val BLOCKS] [--valn 8] [--valevery 1000] [--stretch .06] [--blur .5] [--cut .3] [--dense 2.4|4.8] [--hide 0] [--hidew .25] [--place 1] [--hard 0] [--dice 1] [--face 0] [--coarse 0] [--gather 1] [--solid N0,K,W [--shellw 10] [--level 0,1] [--unsure LO,HI] [--deep 1..3]] [--opt adamw|muon [--alr 3e-4]] [--curve 0] [--grey 1] [--axis FILE] [--degrade FILE] [--heads W (0)] [--eps 1e-15] [--wd .01]
             [--dry N] [--look N] [--fixed N: the same N crops over and over, does the net learn at all] [--plain 1: the crops as score reads them, no turn, no mirror, no change of grey]
             [--sharp LO,HI: soft labels made hard: ink from HI on, blank up to LO, not known between; only for training, scoring takes them as they are]
             [--every N: the gradients of N crops, one after another, are averaged before the optimiser takes one step; steps, rates, saves and train.tsv still count crops; --save and --valevery: multiples of N]
             [--async 1: a step's crop goes up while the step before computes; the same numbers, a step's loss is looked at one step later]
             [--share FILE,R,N,K,OFF: one net on N cards of a machine, below] [--feed FILE: the order in which the windows' chunks have come, tools/ens/feed.py]
             [--self texture|grey: block lines "z y x side ct - um -" may stand in the list: such a crop has cubes of --selfb 16 cells of 9.6 um hidden, a share of --selfm .65, and the net says how strong three bands of texture are there, or the grey; --selfw 1]
     first24 score BLOCKS OUT --from CKPT --net24 .. [--rim 32] [--hide F]: the averaged net on those places alone, all of them, once: OUT/val-0.bin and the figures; labels are counted --rim cells of 9.6 um or more inside a crop
     first24 score .. --feat N: OUT/feat.bin instead of figures: the net's last maps at 9.6 um at up to N places of ink and N of blank a crop, for a probe (without --from: of an untrained net)
     first24 score .. --reach N: how far does the net look on places like these? In every crop N cells of ink and N of blank papyrus (its middle eighth's) are looked at with the cells .08 mm round them: the crop as it is, and with all beyond .3 and .6 mm of the
             place (a cube's half side) taken from the crop before, other papyrus: OUT/w.bin, r3.bin, r6.bin; then the same with a cube of .31 mm round the place hidden, so that only what lies around can answer: hw, h3, h6.bin. Records as val-0.bin's: tools/ph1/unseen.py r3.bin r6.bin w.bin
     BLOCKS: a line each, z y x side [ct ink [um labels a00 .. a23]]: a cube of the scan whose chunks are on disk, in its voxels, even; a crop lies inside one, 32 voxels from its faces (the scan's codec looks that far past a box).
             ct, ink: its own zarrs (ink -: none); um: the scan's voxel; labels: a zarr, u8 as train.c's (0 unknown, 1 blank, 2 blank by place, else ink (v - 1) / 254); a: the 3 x 4 matrix from the scan's voxel to the labels', z y x.
             The ink of a coarse scan (over 3.5 um) is a map on the scan's own voxels, stored as labels are: 0 where it says nothing, else 1 + 254 p. tools/ph2/teach.py makes one from another net's answers.
             A side that just holds a crop fixes the place: such a list, in the order of the file, is the run itself.
     BOXES: the held-out places, z0 y0 x0 z1 y1 x1 [um NAME]: of every scan or label volume whose path holds NAME, in its own voxels of um; without: of --ct, in voxels of 9.6 um. A training block within 2.5 mm of one is refused, whatever the list says

   A crop: 48 orientations (--axis FILE: only the 16 that leave the scroll's axis along z; lines "part of the scan's path, axis 0 1 2 = z y x", a scan not named has it along z), stretched by up to --stretch an axis; in a share --blur of them a 2.4 um scan is brought down to what a 9 um scan shows (a blur of 3 to 10 um and that scan's noise), a coarse one blurred a little;
   in a share --cut one or two blocks of it taken away, and nothing asked there; its greys' gain and offset changed (--grey: by how much, 1 as ever), and with --curve their curve. All of it on the card: a matrix an axis (up24.h) holds the place, the mirror, the stretch and the blur at once.
   --hide F: in that share of the crops 4 to 12 blocks of .2 to .6 mm a side are taken away and the target still asked for: only what lies around can answer. They come in pairs, one on ink and one on blank papyrus, so that a hole
   means neither (a crop without ink gets the blank ones, one without blank none). In the cross-entropy all that is hidden counts --hidew times what is open.
   --dense 4.8: the map is asked at its own voxel, as the mean ink of the answer's eight: at 2.4 um (the default) its fields of 1024^3 numbers leave no room beside labels.
   --turn 48: with --axis, crops are tipped over all the same (all 48 orientations); --axis then only says how a scored crop and the teacher's view of --twin lie.
   --twin W[,RAMP (300)]: agreement beside the labels: the averaged weights (the teacher, forward only) read the same box once more, as score reads it, moved within the box and mirrored by a stream of their own; the net's answer on its own heavy view goes towards theirs (soft cross-entropy, weight W, ramped up over RAMP steps),
   at 9.6 um on papyrus that both views hold 8 cells off their faces and that is not taken away: in full where no label knows, a quarter where one does. A block line with no target at all ("z y x side ct - um -") may then stand in the list. train.tsv gets three columns more: the weight, the teacher's and the net's mean ink there (a net that ends at "no ink anywhere" shows in them).
   --free R: no blank by place is asked within R cells of 9.6 um of a cell taught as ink (over .5), only in training: of the readers' ink on PHerc0139 .07 lay under a blank by place, three quarters of it because the painted face lies up to 4 voxels beside it (28 December).
   --solid N0,K,W: the labels are whole volumes: every cell a strip was read on is known, 1 blank papyrus, 2 air and voids, else ink, solid under the written face. Ink is then a few cells in a hundred and many a crop holds none, so nothing goes by a crop's own share: the cross-entropy is the sum over papyrus by N0 (the known papyrus of a middling crop, in cells of 9.6 um; a scrap of ground then weighs as a scrap), an ink cell W times;
   air's the same, times --place; a volume whose path holds no "/dense/" is a shell, the painted face of one sheet: it speaks for its cells on papyrus alone (blank by place is dropped), each for --shellw (10) cells of a sheet's depth. --level LO,HI: the ink of the whole volumes, the readers' mean as it is, stretched: LO and less blank, HI and more ink (without --solid too: the older loss on whole volumes). --unsure LO,HI: cells of the whole volumes whose stretched reading lies between are unknown, only in training, and not in a window whose ink would then outweigh its blank papyrus in the cross-entropy (28 December: of ink that people drew on PHerc1667 23 % read .1 to .5, of what they drew as blank 8 %). --deep D: only volumes that carry the depth in the ink's code ((v - 3) & 3: 0 the first voxel under the face, 1 the second, 2 the third, 3 deeper): ink stays ink in the first D voxels, under them it is unknown where the readers' mean is over LEVEL's foot and blank papyrus where it is under; a volume without "depth_in_code": true stops the run. The dice is asked over papyrus and air together, with K (the ink of a middling crop) added above and below the line: a crop without ink then pays for the ink it is given instead of a constant that teaches nothing, and one with a speck of ink does not pull as hard as a full one.
   --gather K: what a label says of a cell of the written face is asked of the largest answer in the K^3 cells of 9.6 um round it: a 2D reader's ink has no exact depth, and the judges read the largest answer along the normal. Blank by its place is asked of the cell itself.
   --coarse W: the last map is also asked in cells of 19 and of 38 um, by its mean over what is known of each (--heads asks the coarse levels for answers of their own, not the last map).
   --opt muon: the weights by Muon at --lr (its update makes every row of a matrix turn alike: .01 is about Adam's 3e-4), the norms' gains and offsets by AdamW at --alr. --face W: the maps at 9.6 um also say where the written face lies
   (known where a label is: ink or blank on the face, blank by place off it), at weight W; --dice W: the dice's share beside the cross-entropy's 1.
   The labels' loss is that of the mean ink of a cell of 9.6 um; --place: the weight of the blank by place, apart, as train.c's; --hard H: an open cell weighs 1 + H times what the net says there over its label, now: blank that it calls ink counts most, wherever it lies. A crop with both targets takes the mean of the two losses.
   Known: scan > 0 (air inside the scroll is a real "no ink"), less what was taken away. The map lies on half the scan's own grid (4.8 um on a 2.4 um scan, 4.52 on Paris 4's 1.129 um scan at its level 1): its cell j is centred at voxel 2 j + .5. Lone zeros of a coarse scan are dark papyrus, not "no scan" (crop.h).
   A window that cannot be read is passed over and logged (PASSED OVER), another takes its step; so are the steps (from 0) that OUT/skip.txt names. OUT/at: the step in hand.
   OUT/last.nwc (goes on from it), train.tsv: step, loss, ms, ms waited, |g|, block, place, the largest size (root mean square) of a stage of the net and the spread of its answer over the crop (a net that gives one value everywhere is stopped), then what the best constant needs (tools/ph2/lossby.py): open labelled cells, the ink asked for in them, cells blank by place, hidden cells, the ink in them; val.tsv: step, loss, correlation with the target on the
   papyrus the map calls blank (under .05) called ink, air called ink, the map's own share there. The map is another net's opinion: these figures say how well it is copied, not how much ink is found.
   MCUDA_DRY=1 NWC_VRAM_CLAMP=0 NWC_VRAM=31600M: the plan of a step's memory without a card, on any arrays, empty ones too.
   val-STEP.bin: of every scored crop three records of diag3's form, {i32 group, i32 place[3], i32 count[3][256]}: the ink, blank papyrus and other blank cells of 9.6 um by the answer; first of the crop as it is, then (--hide) of
   the hidden cells alone, seen and hidden (group + 1000, + 2000). tools/ph1/unseen.py reads them. */
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#ifndef _WIN32
#include <fcntl.h>
#include <signal.h>
#include <sys/mman.h>
#endif
#include "net24.h"
#include "nt_data.h"
#include "crop.h"

static _Noreturn void die(const char *m, const char *a) { fprintf(stderr, "first24: %s %s\n", m, a ? a : ""); exit(1); }
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (double)t.tv_sec + (double)t.tv_nsec * 1e-9; }
/* --share: N of these programs, a card each, train one net: program R takes windows OFF + step N + R of the list, and after every K-th step all go on from the mean of their weights (each keeps its own moments). The means pass
   through FILE, which lies in memory (/dev/shm) and is new for every start; the first program alone writes OUT/last.nwc, from which all go on */
static struct { char f[200]; int n, r; int64_t k, off, np; float *w; _Atomic int64_t *in, *mid; double s, drift; } SH = {.n = 1, .k = 1};
static const char *FEED;   /* --feed FILE: tools/ens/feed.py reads the scans ahead of the net and says here, 4 bytes a window, which line of the list the next one is, once its chunks are at hand; ~0: the list is through */
static int64_t fed(uint64_t i)   /* the line that window i is, or -1 after the last; waits for it */
{
    for (;; usleep(50000)) {
        FILE *f = fopen(FEED, "rb");
        uint32_t v = 0;
        if (!f || fseek(f, 0, SEEK_END)) die("cannot read", FEED);
        const int64_t n = ftell(f) / 4, k = (int64_t)i < n ? (int64_t)i : n - 1;
        const int ok = n && !fseek(f, (long)(4 * k), SEEK_SET) && fread(&v, 4, 1, f) == 1;
        fclose(f);
        if (ok && v == ~0u) return -1;
        if (ok && k == (int64_t)i) return v;
    }
}
static uint64_t window_of(uint64_t step) { return (uint64_t)((int64_t)step * SH.n + SH.r + SH.off); }
static uint64_t rng(uint64_t *s)
{
    uint64_t z = (*s += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull, z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}
static double unif(uint64_t *s) { return (double)(rng(s) >> 11) * 0x1p-53; }
static double pm1(uint64_t *s) { return 2 * unif(s) - 1; }

enum { MAXB = 65536, NZ = 192, PAP = 56 };   /* PAP: papyrus over this grey in Paris 4's scan, as train.c */
typedef struct { int64_t o[3], d, s; nt_arr *ct, *ink, *la; const char *cp, *lp; double um; float A[3][4], air[3]; int fine, ax, dc; } blk;   /* s: the side of the box a crop reads */
static blk TB[MAXB], VB[MAXB];
static int NTB, NVB, NV = 8, OL = 2, DL = -1;   /* OL: 0, 1, 2 for an answer at 9.6, 4.8, 2.4 um; DL: the grid the dense map is asked on, the same */
static int64_t P = 1024, Q, N9, SS[2]; /* the crop, the side of the grid the dense map is asked on, the cells of 9.6 um; the cubes the boxes go up in: coarse scans, 2.4 um */
static double STRETCH = .06, BLUR = .5, CUT = .3, HIDE, HIDEW = .25, PLACE = 1, CURVE, HARD, GREY = 1;
static uint64_t SEED = 1, FIXED;
static int PLAIN;                          /* --plain 1: a trained crop is the scan as score reads it */
static int GATHER;                         /* --gather: a face cell's answer is the largest within so many cells a side */
static double DICE = 1, FACE, COARSE;            /* --dice: the dice's weight beside the cross-entropy; --face: that of the second answer, where the written face lies; --coarse: that of the last map's means at 19 and 38 um */
static double SHARP[2] = {-1, 2};          /* --sharp LO,HI: soft labels made hard for training */
static double SOLID, SOLIDK = 1, INKW = 1, SHELLW = 10, LEVEL[2] = {0, 1}, UNSURE[2] = {0, 0}; static int DEEP;   /* --solid N0,K,W: see above */
static int FREE;                           /* --free R: no blank by place is asked within R cells of a cell taught as ink */
static int REACH;
static int SELF;      /* --self: 1 texture, 2 grey: a block without a target teaches the net to say, of hidden cubes, how strong the texture is there, or the grey (docs/ink3d.md, self-taught) */
static double SELFM = .65, SELFW = 1;   /* the share hidden; the weight of such a crop's loss */
static int64_t SELFB = 16, FEAT;        /* the side of a hidden cube, in cells of 9.6 um; --feat: places a crop and kind whose features score writes */
static double TWIN;                        /* --twin W[,RAMP]: agreement with the averaged weights on another view of the same place */
static int64_t TWINR = 300;
enum { TWINRIM = 8 };                      /* cells of 9.6 um along either view's faces where nothing is compared */
static int TURN48;                         /* --turn 48: crops are tipped over as well, whatever --axis says */
static int AXIS;                           /* --axis: crops are turned round their scroll's axis alone, which comes to z */
static struct { char n[96]; int a; } AX[256];
static int NAX;
static int TEACH;     /* a coarse scan has a dense map */
static int64_t RIM;   /* cells of 9.6 um along a scored crop's faces that are not counted */
static struct { float curve[256], sd[256]; int8_t w[NZ][NZ][NZ]; } *DG;
static nt_arr *arr(const char *p)
{
    static char *N[1024];
    static nt_arr *A[1024];
    int i = 0;
    for (; i < 1024 && N[i]; i++) if (!strcmp(N[i], p)) return A[i];
    if (i == 1024) die("too many arrays", nullptr);
    if (!(A[i] = nt_arr_open(p))) die(nt_data_error(), p);
    return nt_arr_cache(A[i], 0), N[i] = strdup(p), A[i];
}
/* a whole volume may leave the air to the scan: its zarr.json (or .zattrs) then says "air_threshold", "air_under", "air_sigma", and a voxel is air if its grey is under the threshold, unless it is at most UNDER below it and the scan smoothed by SIGMA voxels reaches it. The builder's rule, asked of the same scan */
static void air_rule(const char *path, float r[3])
{
    static const char *const F[2] = {"zarr.json", ".zattrs"}, *const K[3] = {"\"air_threshold\"", "\"air_under\"", "\"air_sigma\""};
    r[0] = 0;
    for (int f = 0; f < 2 && r[0] <= 0; f++) {
        char n[1200];
        static char t[1 << 16];
        snprintf(n, sizeof n, "%s/%s", path, F[f]);
        FILE *h = fopen(n, "rb");
        if (!h) continue;
        t[fread(t, 1, sizeof t - 1, h)] = 0, fclose(h);
        float w[3];
        int got = 0;
        for (int k = 0; k < 3; k++) { const char *p = strstr(t, K[k]); if (p && (p = strchr(p + strlen(K[k]), ':'))) w[k] = (float)atof(p + 1), got++; }
        if (got && got < 3) die("air_threshold, air_under and air_sigma go together:", n);
        if (got) memcpy(r, w, sizeof w);
    }
}
/* --deep: does the volume say how deep its ink lies ("depth_in_code": true)? Two low bits of a volume that does not are no depth: such a one is refused, unless its name says it was built thin ("-thin") */
static int deep_rule(const char *path)
{
    static const char *const F[3] = {"zarr.json", ".zattrs", "../.zattrs"};
    for (int f = 0; f < 3; f++) {
        char n[1200];
        static char t[1 << 16];
        snprintf(n, sizeof n, "%s/%s", path, F[f]);
        FILE *h = fopen(n, "rb");
        if (!h) continue;
        t[fread(t, 1, sizeof t - 1, h)] = 0, fclose(h);
        const char *p = strstr(t, "\"depth_in_code\"");
        if (p && (p = strchr(p + 15, ':'))) { while (*++p == ' ') {} return !strncmp(p, "true", 4); }
    }
    return 0;
}
/* a voxel of ink from D voxels under the face on: no word where the readers' mean is over LEVEL's foot (.276 without it), blank papyrus under that */
static uint8_t deep(uint8_t l) { return l < 3 || ((l - 3) & 3) < DEEP ? l : (double)(l - 1) / 254 > (LEVEL[0] > 0 ? LEVEL[0] : .276) ? 0 : 1; }
static int is_air(const uint8_t *ct, int64_t S, const int64_t at[3], const float r[3])
{
    const uint8_t *p = ct + (at[0] * S + at[1]) * S + at[2];
    if ((float)*p >= r[0]) return 0;
    if ((float)*p < r[0] - r[1] || r[2] <= 0) return 1;
    const int R = (int)(4 * r[2] + .5f);   /* (scipy's gaussian_filter: four sigma, the weights' sum 1) */
    double w[16], n = 0, s = 0;
    if (R > 7) die("air_sigma over 1.8 voxels", nullptr);
    for (int i = 0; i <= R; i++) w[i] = exp(-.5 * i * i / (double)(r[2] * r[2])), n += i ? 2 * w[i] : w[i];
    for (int a = 0; a < 3; a++) if (at[a] < R || at[a] >= S - R) return 1;
    for (int z = -R; z <= R; z++) for (int y = -R; y <= R; y++) {
        const uint8_t *q = p + (z * S + y) * S;
        double l = 0;
        for (int x = -R; x <= R; x++) l += w[x < 0 ? -x : x] * q[x];
        s += l * w[z < 0 ? -z : z] * w[y < 0 ? -y : y];
    }
    return s < (double)r[0] * n * n * n;
}
static const char *keep(const char *s)   /* one copy of a path */
{
    static char *N[1024];
    int i = 0;
    for (; i < 1024 && N[i]; i++) if (!strcmp(N[i], s)) return N[i];
    if (i == 1024) die("too many paths", nullptr);
    return N[i] = strdup(s);
}
static int blocks(const char *path, blk *b, const char *ct, const char *ink)
{
    FILE *f = fopen(path, "r");
    char l[4096];
    int n = 0;
    if (!f) die("cannot read", path);
    while (fgets(l, sizeof l, f)) {
        char *t[21], *q = l;
        int m = 0;
        if (l[0] == '#') continue;
        char w[4096];
        snprintf(w, sizeof w, "%s", l);
        for (q = w; m < 21 && (t[m] = strtok(m ? nullptr : q, " \t\r\n")); m++) {}
        if (!m) continue;
        if ((m != 4 && m != 6 && m != 20 && (m != 8 || strcmp(t[7], "-"))) || n == MAXB) die("a block wants z y x side [ct ink [um labels and 12 numbers]]:", l);
        blk *k = &b[n++];
        for (int a = 0; a < 3; a++) k->o[a] = atoll(t[a]);
        k->d = atoll(t[3]), k->cp = keep(m > 4 ? t[4] : ct ? ct : "-"), k->ct = arr(k->cp), k->um = m >= 8 ? atof(t[6]) : 2.4;
        const char *i = m > 4 ? t[5] : ink ? ink : "-";
        k->ink = strcmp(i, "-") ? arr(i) : nullptr, k->lp = m == 20 && strcmp(t[7], "-") ? keep(t[7]) : nullptr, k->la = k->lp ? arr(k->lp) : nullptr;
        if (k->lp && strstr(k->lp, "/dense/")) {
            air_rule(k->lp, k->air);
            if (DEEP && !(k->dc = deep_rule(k->lp)) && !strstr(k->lp, "-thin")) die("--deep: this volume does not say \"depth_in_code\": true", k->lp);
        }
        for (int a = 0; k->la && a < 12; a++) k->A[a / 4][a % 4] = (float)atof(t[8 + a]);
        k->fine = k->um < 3.5, k->s = (int64_t)ceil((double)P * 2.4 / k->um * exp(STRETCH) + 8 + 15) / 16 * 16;
        if (k->fine && k->d < k->s + 64 && (double)(k->d - 64) >= .99 * (double)P * 2.4 / k->um) k->s = (k->d - 64) / 16 * 16;   /* (a 2.2 um scan's box may be as small as a 2.4 um scan's: its stretch is cut, and the step fits the card) */
        if (SS[k->fine] < k->s) SS[k->fine] = k->s;
        if ((k->o[0] | k->o[1] | k->o[2] | k->d) & 1 || k->d < k->s + 64) die("a block's numbers are even, its side a crop's box and 64 more:", l);
        if (!k->ink && !k->la && !SELF && TWIN <= 0) die("a block without a target:", l);
        if (k->ink && k->fine && (k->um < 2.2 || k->um > 2.42)) die("the dense map goes with a scan of about 2.4 um, or with a coarse one:", l);
        if (k->ink && !k->fine) TEACH = 1;
        for (int a = 0; a < NAX; a++) if (strstr(k->cp, AX[a].n)) { k->ax = AX[a].a; break; }
    }
    return fclose(f), n;
}
static void clear_of(const char *path, const char *ct)   /* the held-out boxes and their 2.5 mm */
{
    FILE *f = fopen(path, "r");
    char l[2048], nm[1024];
    int n = 0;
    if (!f) die("cannot read the hold-out boxes", path);
    while (fgets(l, sizeof l, f)) {
        double v[6], um = 9.6;
        const int m = l[0] == '#' ? 0 : sscanf(l, "%lf %lf %lf %lf %lf %lf %lf %1023s", v, v + 1, v + 2, v + 3, v + 4, v + 5, &um, nm);
        if (m != 6 && m != 8) { if (m > 0) die("a hold-out box wants 6 numbers, or 6, um and a name:", l); continue; }
        n++;
        for (int i = 0; i < NTB; i++) for (int e = 0; e < 2; e++) {   /* the block in its scan's voxels, and in its labels' */
            const blk *b = &TB[i];
            double lo[3], hi[3], u = m == 6 ? 9.6 : um;
            const char *h = e ? b->lp : b->cp;
            if (!h || (m == 6 ? e || !ct || strcmp(h, ct) : !strstr(h, nm))) continue;
            for (int a = 0; a < 3; a++) {
                if (e) {
                    lo[a] = hi[a] = (double)b->A[a][3];
                    for (int j = 0; j < 3; j++) { const double p = (double)b->A[a][j] * (double)b->o[j], q = p + (double)b->A[a][j] * (double)b->d; lo[a] += fmin(p, q), hi[a] += fmax(p, q); }
                } else { const double r = m == 6 ? b->um / 9.6 : 1; lo[a] = (double)b->o[a] * r, hi[a] = (double)(b->o[a] + b->d) * r; }
            }
            int in = 1;
            for (int a = 0; a < 3; a++) in &= lo[a] < v[3 + a] + 2500 / u && hi[a] > v[a] - 2500 / u;
            if (in) snprintf(nm, sizeof nm, "%lld %lld %lld of %.900s", (long long)b->o[0], (long long)b->o[1], (long long)b->o[2], b->cp), die("a block within 2.5 mm of a held-out box:", nm);
        }
    }
    fclose(f);
    if (!n) die("no hold-out box in", path);
}

typedef struct {
    uint8_t *ct, *ink;           /* [S^3], [(S / 2)^3]: 0 unknown, else 1 + 254 p */
    uint8_t *l9, *m9, *h9;       /* [N9^3], in the answer's place: the labels; 1 taken away, 2 hidden; a scored crop's hidden blocks */
    float *W[3], *R[3], *Z[3];   /* [P][S], [Q][S / 2], [P][NZ] */
    double nk[5];                /* what the best constant needs: open labelled cells, the ink in them, cells blank by place, hidden cells, the ink in them */
    float mu, g, off, amp, cv, hw, wd, kw, aw, dk;   /* hw: the weight of a hidden cell; wd: of the dense map's loss, less than 1 beside labels; kw, aw, dk (--solid): the crop's known papyrus and air by N0, the dice's K */
    int b, fine, dense, lab, self, ready;
    int64_t S, at[3];
    double fg;
    float *T[3], *M[3], tg, tk;   /* --twin: the teacher's view of the box, [P][S]; the student's cells of 9.6 um in the teacher's, [N9][N9]; the teacher's gain; the weight of the cells compared, by N0 */
    uint8_t *t9;                 /* [N9^3]: 4 a cell to compare, 1 one where a label knows, 0 none */
    int q[3];                    /* the teacher's axis b is the box's axis q[b] */
} crop;
static void crop_alloc(crop *c)
{
    static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;   /* (nwc's list of page-locked blocks has no lock of its own) */
    const int64_t S = SS[1] > SS[0] ? SS[1] : SS[0], V = N9 * N9 * N9, HI = TEACH && SS[0] > SS[1] / 2 ? SS[0] : SS[1] ? SS[1] / 2 : 2;
    pthread_mutex_lock(&mu);
    c->ct = nt_host_alloc((size_t)(S * S * S)), c->ink = nt_host_alloc((size_t)(HI * HI * HI));
    c->l9 = nt_host_alloc((size_t)V), c->m9 = nt_host_alloc((size_t)V), c->h9 = nt_host_alloc((size_t)V);
    if (TWIN > 0) c->t9 = nt_host_alloc((size_t)V);
    pthread_mutex_unlock(&mu);
    for (int a = 0; a < 3 && TWIN > 0; a++) c->T[a] = malloc(sizeof(float) * (size_t)(P * S)), c->M[a] = malloc(sizeof(float) * (size_t)(N9 * N9));
    for (int a = 0; a < 3; a++) c->W[a] = malloc(sizeof(float) * (size_t)(P * S)), c->R[a] = malloc(sizeof(float) * (size_t)(Q * HI)), c->Z[a] = malloc(sizeof(float) * (size_t)(P * NZ));
}
/* the target of a cell of 9.6 um, for the hidden blocks and the scores: 0 none, 1 blank papyrus, 2 other blank, 255 ink; k: its place in the box, a voxel an axis */
static uint8_t kind(const crop *c, int64_t j, int64_t z, int64_t y, int64_t x)
{
    if (c->l9[j]) return c->l9[j] > 127 ? 255 : c->l9[j] == 2 ? 2 : c->l9[j] < 14 ? 1 : 0;
    if (!c->dense) return 0;
    const int64_t d = c->fine ? 2 : 1, H = c->S / d;
    const uint8_t t = c->ink[(z / d * H + y / d) * H + x / d];
    return !t ? 0 : t > 127 ? 255 : t < 14 ? (c->ct[(z * c->S + y) * c->S + x] > (c->fine ? PAP : c->mu) ? 1 : 2) : 0;
}
static _Atomic int64_t HID[3];   /* blocks laid on ink, on blank; crops */
static void hide(const crop *c, int64_t *const pl[3], uint8_t *m9, uint64_t *r)
{
    int64_t n[2] = {};
    uint8_t *k = malloc((size_t)(N9 * N9 * N9));
    for (int64_t z = 0, j = 0; z < N9; z++) for (int64_t y = 0; y < N9; y++) for (int64_t x = 0; x < N9; x++, j++) k[j] = m9[j] ? 0 : kind(c, j, pl[0][z], pl[1][y], pl[2][x]), n[0] += k[j] == 1, n[1] += k[j] == 255;
    for (int e = 2 * (2 + (int)(rng(r) % 5)); n[0] && e > 0; e--) {
        const int ink = e & 1;
        if (!n[ink]) continue;
        int64_t w = (int64_t)(rng(r) % (uint64_t)n[ink]), j = 0, lo[3], hi[3];
        while (k[j] != (ink ? 255 : 1) || w--) j++;
        const int64_t at[3] = {j / (N9 * N9), j / N9 % N9, j % N9};
        for (int a = 0; a < 3; a++) { const double s = (200 + 400 * unif(r)) / 9.6; lo[a] = at[a] - (int64_t)(s * unif(r)), hi[a] = lo[a] + (int64_t)s, lo[a] = lo[a] < 0 ? 0 : lo[a], hi[a] = hi[a] > N9 ? N9 : hi[a]; }
        for (int64_t z = lo[0]; z < hi[0]; z++) for (int64_t y = lo[1]; y < hi[1]; y++) for (int64_t x = lo[2]; x < hi[2]; x++) { uint8_t *q = &m9[(z * N9 + y) * N9 + x]; if (!*q) *q = 2; }
        HID[!ink]++;
    }
    HID[2]++, free(k);
}
/* row i: a Gaussian of sg voxels round at + st i (sg 0: the cubic of up24.h), summing to 1; past the ends the last voxel stands */
static void axis_gauss(float *w, int64_t p, int64_t n, int64_t m, double at, double st, double sg)   /* m: the voxels there are of the row's n */
{
    if (sg <= 0) { up24_axis(w, (int)p, (int)n, at, st, 4); return; }
    memset(w, 0, sizeof *w * (size_t)(p * n));
    for (int64_t i = 0; i < p; i++) {
        const double x = at + st * (double)i;
        double s = 0;
        for (int64_t k = (int64_t)ceil(x - 3.5 * sg); (double)k <= x + 3.5 * sg; k++) s += exp(-.5 * ((double)k - x) * ((double)k - x) / (sg * sg));
        for (int64_t k = (int64_t)ceil(x - 3.5 * sg); (double)k <= x + 3.5 * sg; k++) w[i * n + (k < 0 ? 0 : k >= m ? m - 1 : k)] += (float)(exp(-.5 * ((double)k - x) * ((double)k - x) / (sg * sg)) / s);
    }
}
static int64_t SKIP[256];   /* steps whose window did not fit the card (OUT/skip.txt, written by p2.sh): another in its place */
static int NSKIP;
static int unread(uint64_t i, int v, const blk *q, int try, const char *why)   /* a scored window must be read; a trained one gives its place to another, and the log says so */
{
    if (v) die(why, q->cp);
    fprintf(stderr, "first24: PASSED OVER: the window of step %lld cannot be read (%s): %lld %lld %lld of %s\n", (long long)i + 1, why, (long long)q->o[0], (long long)q->o[1], (long long)q->o[2], q->cp);
    return try + 1;
}
/* crop i of the run (v: of the scored ones, as it is), a function of the seed and i alone; 0, or the next try's number if a chunk of it cannot be read */
static int crop_try(uint64_t i, int v, crop *c, int try0)
{
    static const int perm[6][3] = {{0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}};
    const blk *B = v ? VB : TB, *q;
    const int nb = v ? NVB : NTB;
    int64_t s;
    uint8_t *u = nullptr;
    uint64_t r = 0;
    int try = try0;
    if (FIXED && !v) i %= FIXED;
    for (;; try++) {
        r = (v ? 77 : SEED) * 0x2545f4914f6cdd1dull ^ i * 0x9e3779b97f4a7c15ull ^ (uint64_t)try << 56;
        /* each block once a pass, in an order of its own: the blocks sorted by a random key would do; a stride prime to their number does (labels: the order of the list) */
        const uint64_t pass = i / (uint64_t)nb;
        uint64_t st = 1 + (SEED * 7919 + pass * 104729) % (uint64_t)nb, a = st, b = (uint64_t)nb;
        while (b) { const uint64_t t = a % b; a = b, b = t; }
        if (a != 1 || B[0].la) st = 1;
        c->b = (int)((i * st + pass * 31 + (uint64_t)try * 101) % (uint64_t)nb);
        if (FEED && !v) {   /* (a window that cannot be read gives its place to one already had: the feeder looked at every chunk's length, so this is a broken one) */
            const int64_t l = fed(i - (uint64_t)try * 7 % (i + 1));
            if (l >= nb) die("--feed names a line that the list has not", nullptr);
            if ((c->b = (int)l) < 0) return free(u), 0;
        }
        q = &B[c->b], s = q->s, u = realloc(u, (size_t)(s * s * s));
        for (int a3 = 0; a3 < 3; a3++) c->at[a3] = q->o[a3] + 32 + 2 * (int64_t)(unif(&r) * (double)((q->d - s - 64) / 2 + 1));
        if (nt_arr_read(q->ct, (int64_t[]){c->at[0], c->at[1], c->at[2], s, s, s}, NT_D_U8, u)) return free(u), unread(i, v, q, try, nt_data_error());
        int64_t n = 0, m = 0;
        for (int64_t z = 2; z < s; z += 8) for (int64_t y = 2; y < s; y += 8) for (int64_t x = 2; x < s; x += 8) n += u[(z * s + y) * s + x] > PAP, m++;
        if ((c->fg = (double)n / (double)m) >= .1 || q->la || try - try0 == 20) break;
    }
    if (!v && c->fg < .01) return free(u), unread(i, v, q, try, "it holds no scan");
    c->fine = q->fine, c->dense = q->ink != nullptr, c->lab = q->la != nullptr, c->self = SELF && !c->dense && !c->lab, c->wd = c->lab ? .5f : 1;
    const int64_t dn = q->fine ? 2 : 1, S = c->S = SS[q->fine], H = s / dn, HC = S / dn;   /* dn: the map's cell in the scan's voxels */
    if (!q->fine) (void)crop_holes(u, (int64_t[]){s, s, s});
    /* mean and deviation of the papyrus as a scan of 9.6 um sees it: over means of 4^3 voxels, every eighth of them; of a coarse scan, over its own voxels */
    const int64_t E = q->fine ? 4 : 1, sp = 2 * E;
    double s0 = 0, s1 = 0, s2 = 0;
    for (int64_t z = 0; z + E <= s; z += sp) for (int64_t y = 0; y + E <= s; y += sp) for (int64_t x = 0; x + E <= s; x += sp) {
        int t = 0, nz = 0;
        for (int64_t e = 0; e < E; e++) for (int64_t f = 0; f < E; f++) for (int64_t g = 0; g < E; g++) { const uint8_t w = u[((z + e) * s + y + f) * s + x + g]; t += w, nz += !w; }
        if (2 * nz <= E * E * E && t) { const double w = (double)t / (double)(E * E * E); s0++, s1 += w, s2 += w * w; }
    }
    const double mu = s0 ? s1 / s0 : 0, sd = s0 ? sqrt(fmax(s2 / s0 - mu * mu, 1)) : 1;
    /* the axes changed about (the mirrors are in the matrices), and what is known */
    const int as = v || PLAIN;
    const int *pm = as ? perm[AXIS ? 2 * q->ax : 0] : AXIS && !TURN48 ? perm[2 * q->ax + (int)(rng(&r) & 1)] : perm[rng(&r) % 6];
    const int64_t st[3] = {s * s, s, 1}, sh[3] = {H * H, H, 1};
    enum { T = 64 };
    for (int64_t z0 = 0; z0 < s; z0 += T) for (int64_t y0 = 0; y0 < s; y0 += T) for (int64_t x0 = 0; x0 < s; x0 += T)
        for (int64_t z = z0; z < z0 + T && z < s; z++) for (int64_t y = y0; y < y0 + T && y < s; y++) {
            const uint8_t *p = u + z * st[pm[0]] + y * st[pm[1]];
            uint8_t *o = c->ct + (z * S + y) * S;
            for (int64_t x = x0; x < x0 + T && x < s; x++) o[x] = p[x * st[pm[2]]];
        }
    free(u);
    if (c->dense) {
        uint8_t *k = malloc((size_t)(H * H * H));
        if (nt_arr_read(q->ink, (int64_t[]){c->at[0] / dn, c->at[1] / dn, c->at[2] / dn, H, H, H}, NT_D_U8, k)) return free(k), unread(i, v, q, try, nt_data_error());
        for (int64_t z = 0; z < H; z++) for (int64_t y = 0; y < H; y++) for (int64_t x = 0; x < H; x++) {
            const uint8_t *p = c->ct + (dn * z * S + dn * y) * S + dn * x, m = k[z * sh[pm[0]] + y * sh[pm[1]] + x * sh[pm[2]]];
            if (!q->fine) { c->ink[(z * HC + y) * HC + x] = p[0] ? m : 0; continue; }
            const int ok = p[0] && p[1] && p[S] && p[S + 1] && p[S * S] && p[S * S + 1] && p[S * S + S] && p[S * S + S + 1];
            c->ink[(z * HC + y) * HC + x] = (uint8_t)(ok ? 1 + (m * 254 + 127) / 255 : 0);
        }
        free(k);
    }
    /* the places: voxel i of the crop at the box's middle + (i - (P - 1) / 2) e, e the scan's voxels in 2.4 um, the stretch and the mirror */
    const int low = !v && unif(&r) < BLUR;
    const double hz = low ? .3 + .7 * unif(&r) : 0, sg = !low ? 0 : q->fine ? sqrt(1.15 * 1.15 + 16 * hz * hz) : .4 + .4 * hz, out = (double)P / (double)Q;
    double e3[3], mid3[3];
    int64_t *pl[3];   /* the box's voxel at the middle of cell j of 9.6 um */
    for (int a = 0; a < 3; a++) {
        double e = 2.4 / q->um * (as ? 1 : exp(STRETCH * pm1(&r)) * (rng(&r) & 1 ? -1 : 1));
        const double mid = .5 * (double)(s - 1) + (as ? .5 : pm1(&r)), lim = .5 * ((double)s - 6) / (.5 * (double)P);
        if (fabs(e) > lim) e = e < 0 ? -lim : lim;   /* (v: the crop lies on the scan's voxels) */
        if (fabs(e - 1) < 2e-3 && as) e = 1;
        axis_gauss(c->W[a], P, S, s, mid - e * .5 * (double)(P - 1), e, sg);
        /* the answer's cell i, out voxels wide, centred at mid + ((i + .5) out - P / 2) e; the map's cell j at 2 j + .5 (at j in a coarse scan): the mean over the cell of the map between its centres */
        if (c->dense) memset(c->R[a], 0, sizeof(float) * (size_t)(Q * HC));
        const int n = DL == 2 ? 1 : DL ? 2 : 4;
        for (int64_t j = 0; c->dense && j < Q; j++) for (int m = 0; m < n; m++) {
            const double x = fmin(fmax((mid + e * (((double)j + ((double)m + .5) / n) * out - .5 * (double)P) - .5 * (double)(dn - 1)) / (double)dn, 0), (double)H - 1.0001), f = floor(x);
            c->R[a][j * HC + (int64_t)f] += (float)((1 - x + f) / n), c->R[a][j * HC + (int64_t)f + 1] += (float)((x - f) / n);
        }
        /* the noise of a 9 um scan, 192^3 cells of it over and over, from a place and a side of its own */
        memset(c->Z[a], 0, sizeof(float) * (size_t)(P * NZ));
        const double z0 = NZ * unif(&r);
        for (int64_t j = 0; j < P; j++) { const double x = z0 + .25 * (double)j, f = floor(x); c->Z[a][j * NZ + (int64_t)f % NZ] += (float)(1 - x + f), c->Z[a][j * NZ + ((int64_t)f + 1) % NZ] += (float)(x - f); }
        e3[a] = e, mid3[a] = mid, pl[a] = malloc(sizeof(int64_t) * (size_t)N9);
        for (int64_t j = 0; j < N9; j++) { const double x = floor(mid + e * (4 * (double)j + 2 - .5 * (double)P) + .5); pl[a][j] = (int64_t)fmin(fmax(x, 0), (double)s - 2); }
    }
    const double g = as ? 1 : pow(1.5, GREY * pm1(&r));
    c->mu = (float)mu, c->g = (float)(g / sd), c->off = (float)(as ? 0 : .3 * GREY * pm1(&r));
    c->amp = low && DG ? (float)((q->fine ? .3 + .9 * unif(&r) : .4 * unif(&r)) / 32 * (double)DG->sd[(int)mu] * g / sd) : 0, c->cv = (float)(as ? 0 : CURVE * pm1(&r));
    /* the labels, nearest: the place of a cell of 9.6 um in the box, then the block's matrix */
    memset(c->l9, 0, (size_t)(N9 * N9 * N9));
    if (c->lab) {
        double M[3][3], b[3];   /* the labels' voxel of cell (z, y, x) */
        int64_t n[3], lo[3], m[3];
        nt_arr_shape(q->la, n);
        for (int k = 0; k < 3; k++) {
            b[k] = (double)q->A[k][3];
            double l = 0, h = 0;
            for (int a = 0; a < 3; a++) {
                const double w = (double)q->A[k][pm[a]];
                M[k][a] = 4 * w * e3[a], b[k] += w * ((double)c->at[pm[a]] + mid3[a] + e3[a] * (2 - .5 * (double)P));
                l += fmin(0, M[k][a] * (double)(N9 - 1)), h += fmax(0, M[k][a] * (double)(N9 - 1));
            }
            const double x0 = floor(b[k] + l) - 2, x1 = ceil(b[k] + h) + 3;   /* (as wide as the crop's stretch and the matrix make it) */
            lo[k] = (int64_t)fmax(x0, 0), m[k] = (int64_t)fmin(x1, (double)n[k]) - lo[k];
        }
        if (m[0] > 0 && m[1] > 0 && m[2] > 0) {
            uint8_t *t = malloc((size_t)(m[0] * m[1] * m[2]));
            if (nt_arr_read(q->la, (int64_t[]){lo[0], lo[1], lo[2], m[0], m[1], m[2]}, NT_D_U8, t)) { for (int a = 0; a < 3; a++) free(pl[a]); return free(t), unread(i, v, q, try, nt_data_error()); }
#define LAB(z, y, x, M, b) ({ int64_t w = 0; int in = 1; for (int k = 0; k < 3; k++) { const int64_t p = (int64_t)floor(M[k][0] * (double)(z) + M[k][1] * (double)(y) + M[k][2] * (double)(x) + b[k] + .5) - lo[k]; in &= p >= 0 && p < m[k]; w = w * m[k] + p; } in ? t[w] : 0; })
            for (int64_t z = 0, j = 0; z < N9; z++) for (int64_t y = 0; y < N9; y++) for (int64_t x = 0; x < N9; x++, j++) {
                const uint8_t *p = c->ct + (pl[0][z] * S + pl[1][y]) * S + pl[2][x];
                if (p[0] || (q->fine && (p[1] || p[S] || p[S * S]))) { c->l9[j] = LAB(z, y, x, M, b); if (q->dc) c->l9[j] = deep(c->l9[j]); }
                if (q->air[0] > 0 && c->l9[j]) {   /* (2 in such a file: papyrus that nobody read, whose cracks are air all the same) */
                    if (is_air(c->ct, S, (int64_t[]){pl[0][z], pl[1][y], pl[2][x]}, q->air)) c->l9[j] = 2;
                    else if (c->l9[j] == 2) c->l9[j] = 0;
                }
            }
            if (c->dense) {   /* the map is not asked where a label knows */
                double D[3][3], d[3];
                for (int k = 0; k < 3; k++) { d[k] = (double)q->A[k][3]; for (int a = 0; a < 3; a++) D[k][a] = (double)dn * (double)q->A[k][pm[a]], d[k] += (double)q->A[k][pm[a]] * ((double)c->at[pm[a]] + .5 * (double)(dn - 1)); }
                for (int64_t z = 0; z < H; z++) for (int64_t y = 0; y < H; y++) for (int64_t x = 0; x < H; x++) if (LAB(z, y, x, D, d)) c->ink[(z * HC + y) * HC + x] = 0;
            }
#undef LAB
            free(t);
        }
    }
    if (!v && FREE > 0 && c->lab) {   /* a painted face may lie a cell or three beside the ink: a box of 2 R + 1 cells round every cell over .5, an axis at a time (n: how far the last one is) */
        uint8_t *g = malloc((size_t)(N9 * N9 * N9));
        for (int64_t j = 0; j < N9 * N9 * N9; j++) g[j] = c->l9[j] > 127;
        for (int64_t a = 0, d = N9 * N9; a < 3; a++, d /= N9) for (int64_t j = 0; j < N9 * N9 * N9; j++) if (!(j / d % N9)) for (int e = 0; e < 2; e++) {
            int64_t n = FREE;
            for (int64_t i = 0; i < N9; i++) { uint8_t *o = g + j + (e ? N9 - 1 - i : i) * d; if (*o & 1) n = 0; else if (++n <= FREE) *o |= 2; }
            if (e) for (int64_t i = 0; i < N9; i++) { uint8_t *o = g + j + i * d; *o = *o != 0; }
        }
        for (int64_t j = 0; j < N9 * N9 * N9; j++) if (g[j] && c->l9[j] == 2) c->l9[j] = 0;
        free(g);
    }
    if (!v && SHARP[0] >= 0) for (int64_t j = 0; j < N9 * N9 * N9; j++) if (c->l9[j] && c->l9[j] != 2) { const double p = (double)(c->l9[j] - 1) / 254; c->l9[j] = p >= SHARP[1] ? 255 : p <= SHARP[0] ? 1 : 0; }
    const int whole = c->lab && strstr(q->lp, "/dense/"), shell = SOLID > 0 && c->lab && !whole;
    int band = !v && whole && UNSURE[1] > 0;
#define STRETCH(l) fmin((((double)(l) - 1) / 254 - LEVEL[0]) / (LEVEL[1] - LEVEL[0]), 1)
    if (band) {
        double in = 0, bl = 0;
        for (int64_t j = 0; j < N9 * N9 * N9; j++) { const int l = c->l9[j]; if (l == 1) bl++; else if (l > 2) { const double p = fmax(STRETCH(l), 0); if (p <= UNSURE[0] || p >= UNSURE[1]) in += p, bl += 1 - p; } }
        band = INKW * in <= bl;
    }
    if (shell || (whole && (SOLID > 0 || LEVEL[0] > 0))) for (int64_t z = 0, j = 0; z < N9; z++) for (int64_t y = 0; y < N9; y++) for (int64_t x = 0; x < N9; x++, j++) {
        const int l = c->l9[j];
        if (l && shell) {   /* on papyrus: over the mean of all that is scan, air inside the scroll with it */
            double g9 = 0;
            const int64_t e = q->fine ? 2 : 1;
            for (int64_t a = 0; a < e; a++) for (int64_t b = 0; b < e; b++) for (int64_t d = 0; d < e; d++) g9 += c->ct[((pl[0][z] + a) * S + pl[1][y] + b) * S + pl[2][x] + d];
            if (l == 2 || g9 <= mu * (double)(e * e * e)) c->l9[j] = 0;
        } else if (l > 2) { const double p = STRETCH(l); c->l9[j] = band && p > UNSURE[0] && p < UNSURE[1] ? 0 : p < .008 ? 1 : (uint8_t)(1.5 + 254 * p); }
    }
    /* one or two blocks taken away, .15 to .5 of the side; and the hidden ones */
    memset(c->m9, 0, (size_t)(N9 * N9 * N9));
    for (int e = 0, n = v || unif(&r) >= CUT ? 0 : 1 + (int)(rng(&r) & 1); e < n; e++) {
        int64_t lo[3], hi[3];
        for (int a = 0; a < 3; a++) { const double w = (.15 + .35 * unif(&r)) * (double)N9, o = unif(&r) * ((double)N9 - w); lo[a] = (int64_t)ceil(o), hi[a] = (int64_t)ceil(o + w); }
        for (int64_t z = lo[0]; z < hi[0]; z++) for (int64_t y = lo[1]; y < hi[1]; y++) memset(c->m9 + (z * N9 + y) * N9 + lo[2], 1, (size_t)(hi[2] - lo[2]));
    }
    if (c->self) {   /* cubes of SELFB cells on a lattice from a place of its own, each hidden or not */
        int64_t o[3];
        for (int a = 0; a < 3; a++) o[a] = (int64_t)(rng(&r) % (uint64_t)SELFB);
        const uint64_t k0 = rng(&r);
        for (int64_t z = 0, j = 0; z < N9; z++) for (int64_t y = 0; y < N9; y++) for (int64_t x = 0; x < N9; x++, j++) {
            uint64_t k = k0 ^ (uint64_t)((((z + o[0]) / SELFB) * 4096 + (y + o[1]) / SELFB) * 4096 + (x + o[2]) / SELFB) * 0x9e3779b97f4a7c15ull;
            (void)rng(&k), c->m9[j] = unif(&k) < SELFM ? 2 : 0;
        }
    }
    if (v) memset(c->h9, 0, (size_t)(N9 * N9 * N9));
    if (HIDE > 0 && (v || unif(&r) < HIDE)) hide(c, pl, v ? c->h9 : c->m9, &r);
    int64_t left = 0;   /* a crop with nothing to see has maps without spread, whose norms make its gradient run away: at least a tenth of the cells keep their scan, or nothing is taken away */
    uint8_t *mk = v ? c->h9 : c->m9;
    for (int64_t z = 0, j = 0; z < N9; z++) for (int64_t y = 0; y < N9; y++) for (int64_t x = 0; x < N9; x++, j++) left += !mk[j] && c->ct[(pl[0][z] * S + pl[1][y]) * S + pl[2][x]];
    if (left * 10 < N9 * N9 * N9) memset(mk, 0, (size_t)(N9 * N9 * N9));
    memset(c->nk, 0, sizeof c->nk);
    for (int64_t j = 0; c->lab && j < N9 * N9 * N9; j++) if (c->l9[j] && mk[j] != 1) { const int h = mk[j] == 2 ? 3 : c->l9[j] == 2 ? 2 : 0; const double p = (double)(c->l9[j] - 1) / 254; c->nk[h]++; if (h != 2) c->nk[h + 1] += p; }
    c->kw = SOLID > 0 ? (float)(c->nk[0] * (shell ? SHELLW : 1) / SOLID) : 1, c->aw = SOLID > 0 ? (float)(c->nk[2] / SOLID) : 1, c->dk = (float)(shell ? SOLIDK / SHELLW : SOLIDK);
    int64_t nh = 0, no = 0;   /* (all that is hidden counts as --hidew of what is open, whatever its size; a cell of it 50 times an open one at most) */
    for (int64_t j = 0; j < N9 * N9 * N9; j++) nh += mk[j] == 2, no += !mk[j];
    c->hw = nh ? (float)fmin(HIDEW * (double)no / (double)nh, 50) : 1;
    if (!v && TWIN > 0 && !c->self) {   /* the teacher's view of the same box, by a stream of its own: the scan as it is, the scroll's axis along z, moved and mirrored */
        uint64_t r2 = r ^ 0x5bd1e9955bd1e995ull;
        const int *pt = AXIS ? perm[2 * q->ax + (int)(rng(&r2) & 1)] : perm[rng(&r2) % 6];
        uint8_t *va = calloc(3, (size_t)N9);
        for (int a = 0; a < 3; a++) {
            const double e = 2.4 / q->um * (rng(&r2) & 1 ? -1 : 1), lim = fmax(.5 * (double)(s - 1) - .5 * (double)P * fabs(e) - 2, 0), mid = .5 * (double)(s - 1) + lim * pm1(&r2);
            axis_gauss(c->T[a], P, S, s, mid - e * .5 * (double)(P - 1), e, 0);
            memset(c->M[a], 0, sizeof(float) * (size_t)(N9 * N9));
            for (int64_t j = TWINRIM; j < N9 - TWINRIM; j++) {
                const double t = ((mid3[a] + e3[a] * (4 * (double)j + 2 - .5 * (double)P) - mid) / e + .5 * (double)P - 2) / 4, f = floor(t);
                if (t < TWINRIM || t > (double)(N9 - 1 - TWINRIM)) continue;
                va[a * N9 + j] = 1, c->M[a][j * N9 + (int64_t)f] = (float)(1 - t + f), c->M[a][j * N9 + (int64_t)f + 1] = (float)(t - f);
            }
            for (int b = 0; b < 3; b++) if (pt[b] == pm[a]) c->q[b] = a;
        }
        const int64_t e = q->fine ? 2 : 1;
        double n4 = 0;
        for (int64_t z = 0, j = 0; z < N9; z++) for (int64_t y = 0; y < N9; y++) for (int64_t x = 0; x < N9; x++, j++) {   /* on papyrus: over the mean of all that is scan */
            double g9 = 0;
            for (int64_t a = 0; a < e; a++) for (int64_t b = 0; b < e; b++) for (int64_t d = 0; d < e; d++) g9 += c->ct[((pl[0][z] + a) * S + pl[1][y] + b) * S + pl[2][x] + d];
            const int k = va[z] && va[N9 + y] && va[2 * N9 + x] && !c->m9[j] && g9 > mu * (double)(e * e * e) ? c->l9[j] ? 1 : 4 : 0;
            c->t9[j] = (uint8_t)k, n4 += k;
        }
        free(va), c->tg = (float)(1 / sd), c->tk = (float)(SOLID > 0 ? n4 / 4 / SOLID : 1);
    }
    for (int a = 0; a < 3; a++) free(pl[a]);
    return 0;
}
static _Thread_local int64_t MAKING = -1;   /* the crop this thread makes (-1: none) */
static uint64_t SEED0;
#ifndef _WIN32
extern char __executable_start[], etext[];
static void fault(int sig, siginfo_t *si, void *u)   /* what a fault leaves behind: the signal, the address, the crop, where it happened, and the stack's words that point into the program (addr2line -e reads them, callers first); then the fault again, as without this */
{
    char b[256];
    const uint64_t *g = (const uint64_t *)u + 5, sp = g[15], ip = g[16], *w = (const uint64_t *)(sp & ~7ull);   /* (x86-64's saved registers: rsp and rip) */
    int n = snprintf(b, sizeof b, "\nfirst24: FAULT signal %d at %p, making crop %lld (seed %llu); from %#llx, called from", sig, si->si_addr, (long long)MAKING, (unsigned long long)SEED0, (unsigned long long)ip);
    if (write(2, b, (size_t)n) != n) _exit(99);
    for (int i = 0, k = 0; i < 512 && k < 32; i++) if (w[i] > (uint64_t)(uintptr_t)__executable_start && w[i] < (uint64_t)(uintptr_t)etext) n = snprintf(b, sizeof b, " %#llx", (unsigned long long)w[i]), k++, (void)!write(2, b, (size_t)n);
    (void)!write(2, "\n", 1), signal(sig, SIG_DFL), raise(sig);
}
static void fault_on(uint64_t seed)
{
    SEED0 = seed;
    struct sigaction a = {.sa_sigaction = fault, .sa_flags = SA_SIGINFO | (int)SA_RESETHAND};
    for (int i = 0; i < 4; i++) sigaction((int[]){SIGSEGV, SIGBUS, SIGFPE, SIGABRT}[i], &a, nullptr);
}
#else
static void fault_on(uint64_t seed) { SEED0 = seed; }
#endif
static void crop_make(uint64_t i, int v, crop *c)
{
    MAKING = (int64_t)i;
#ifdef FAULTTEST
    if (i == FAULTTEST) *(volatile int *)(uintptr_t)8 = 1;
#endif
    int t = 0, n = 0;
    for (int k = 0; k < NSKIP && !v; k++) t |= (uint64_t)SKIP[k] == i;
    while ((t = crop_try(i, v, c, t))) if (++n == 20) die("20 windows in a row cannot be read", nullptr);
}
static nt mats(float *const w[3], int64_t p, int64_t n, nt *m) { for (int a = 0; a < 3; a++) m[a] = nt_input(NT_F32, 2, (int64_t[]){p, n}, w[a]); return m[0]; }
static nt by9(nt x, nt b)   /* x [1][1][n^3] times b [1][1][N9^3], each cell of it over its f^3 voxels: in six axes, so that b is never written out at x's size (2 GB) */
{
    const int64_t n = nt_dim(x, 2), f = n / N9;
    if (f == 1) return nt_mul(x, b);
    return nt_reshape(nt_mul(nt_reshape(x, 6, (int64_t[]){N9, f, N9, f, N9, f}), nt_reshape(b, 6, (int64_t[]){N9, 1, N9, 1, N9, 1})), 5, (int64_t[]){1, 1, n, n, n});
}
/* cells of 9.6 um where the mask says k (0 open, 2 hidden): [1][1][N9^3] */
static nt where9(const uint8_t *m9, int k)
{
    nt m = nt_cast(nt_input_ref(NT_U8, 5, (int64_t[]){1, 1, N9, N9, N9}, m9), NT_F32);
    return nt_cast(k ? nt_gt(m, nt_const(1.5)) : nt_lt(m, nt_const(.5)), NT_F32);
}
/* the crop as the net gets it, [1][1][P^3]; the net's own answer; that answer as logits [1][1][Q^3] */
static nt seen(const crop *c, const uint8_t *m9)
{
    const int64_t S = c->S;
    nt w[3], z[3], u = nt_cast(nt_input_ref(NT_U8, 3, (int64_t[]){S, S, S}, c->ct), NT_F32), g = nt_input(NT_F32, 0, nullptr, &c->g);
    nt x = nt_where(nt_gt(u, nt_const(0)), nt_add(nt_mul(nt_sub(u, nt_input(NT_F32, 0, nullptr, &c->mu)), g), nt_input(NT_F32, 0, nullptr, &c->off)), nt_const(0));
    if (CURVE > 0) x = nt_where(nt_gt(u, nt_const(0)), nt_add(x, nt_mul(nt_adds(nt_square(nt_min(nt_max(x, nt_const(-3)), nt_const(3))), -1), nt_input(NT_F32, 0, nullptr, &c->cv))), nt_const(0));
    mats(c->W, P, S, w), x = up24_apply(x, w);
    if (DG) {
        static uint8_t *pool;
        if (!pool) { pool = nt_host_alloc(sizeof DG->w); for (size_t i = 0; i < sizeof DG->w; i++) pool[i] = (uint8_t)(DG->w[0][0][i] + 128); }
        mats(c->Z, P, NZ, z), x = nt_add(x, nt_mul(nt_cast(nt_gt(nt_abs(x), nt_const(0)), NT_F32), nt_mul(up24_apply(nt_adds(nt_cast(nt_input_ref(NT_U8, 3, (int64_t[]){NZ, NZ, NZ}, pool), NT_F32), -128), z), nt_input(NT_F32, 0, nullptr, &c->amp))));   /* (none where there is no scan: the net tells that by the zeros) */
    }
    return by9(nt_reshape(x, 5, (int64_t[]){1, 1, P, P, P}), where9(m9, 0));
}
static nt grid(nt y)   /* the net's answer as logits on the dense map's grid, [1][1][Q^3]: its own, or the mean ink of its voxels in a cell */
{
    if (DL == OL) return nt_reshape(OL == 2 ? nt_pixel_shuffle(y, (int[]){2, 2, 2}) : y, 5, (int64_t[]){1, 1, Q, Q, Q});
    nt p = nt_min(nt_max(nt_mean(nt_sigmoid(y), 2u, 1), nt_const(1e-6)), nt_const(1 - 1e-6));
    return nt_sub(nt_log(p), nt_log(nt_sub(nt_const(1), p)));
}
/* the dense map on its grid, and where it is known, times the weights wt of the cells of 9.6 um (null: 1) */
static nt target(const crop *c, nt wt, nt *known)
{
    const int64_t H = c->fine ? c->S / 2 : c->S;
    nt r[3], u = nt_cast(nt_input_ref(NT_U8, 3, (int64_t[]){H, H, H}, c->ink), NT_F32);
    mats(c->R, Q, H, r);
    nt k = up24_apply(nt_cast(nt_gt(u, nt_const(0)), NT_F32), r), t = up24_apply(nt_muls(nt_relu(nt_adds(u, -1)), 1. / 254), r);
    *known = nt_reshape(nt_cast(nt_gt(k, nt_const(.99)), NT_F32), 5, (int64_t[]){1, 1, Q, Q, Q});
    if (wt) *known = by9(*known, wt);
    return nt_reshape(nt_min(t, nt_const(1)), 5, (int64_t[]){1, 1, Q, Q, Q});
}
static nt cells(nt x) { const int64_t k = Q / (P / 4); return k == 1 ? x : nt_mean(nt_pixel_unshuffle(x, (int[]){(int)k, (int)k, (int)k}), 2u, 1); }   /* [1][1][Q^3] -> its means at 9.6 um */
static nt m4(nt x) { return nt_reshape(x, 4, (int64_t[]){1, nt_dim(x, 2), nt_dim(x, 3), nt_dim(x, 4)}); }
/* what the net y (its own answer) is taught by crop c */
static nt loss_of(const crop *c, nt y, double heads)
{
    nt L = nullptr, a = nullptr, k9 = nullptr, za = nullptr;
    const double w = c->dense ? .5 : 1;
#define PLUS(l, f) do { nt v_ = nt_muls(l, f); L = L ? nt_add(L, v_) : v_; } while (0)
    if (c->dense) {
        /* one loss, the hidden cells by their weight, and one mask for all that asks: a term of their own at 2.4 um takes 3.5 GB more than the card has */
        nt o = where9(c->m9, 0), h = HIDE > 0 ? nt_add(o, where9(c->m9, 2)) : o, wt = HIDE > 0 ? nt_add(o, nt_mul(where9(c->m9, 2), nt_input(NT_F32, 0, nullptr, &c->hw))) : o;
        nt kn, t = target(c, wt, &kn);
        L = nt_mul(nt_soft_bce_dice(grid(y), t, m4(kn), 1, DICE), nt_input(NT_F32, 0, nullptr, &c->wd));
        if (heads > 0 || COARSE > 0) { nt iw = nt_div(h, nt_max(wt, nt_const(1e-3))); a = nt_mul(cells(nt_mul(t, kn)), iw), k9 = nt_mul(cells(kn), iw); }
    }
    {   /* (a map without labels has an empty volume of them: one program for both; without them its step did not fit, with them it does) */
        nt l = nt_cast(nt_input_ref(NT_U8, 5, (int64_t[]){1, 1, N9, N9, N9}, c->l9), NT_F32), k = nt_cast(nt_gt(l, nt_const(0)), NT_F32), t = nt_muls(nt_relu(nt_adds(l, -1)), 1. / 254);
        nt pl = nt_mul(nt_cast(nt_gt(l, nt_const(1.5)), NT_F32), nt_cast(nt_lt(l, nt_const(2.5)), NT_F32)), o = where9(c->m9, 0), z = pool24(y, &N24);
        nt ow = o;
        za = z;
        if (HARD > 0) ow = nt_mul(o, nt_adds(nt_muls(nt_detach(nt_relu(nt_sub(nt_sigmoid(z), t))), HARD), 1));   /* (the dice asks only where the mask is over 0: it stays as it was) */
        nt zg = GATHER > 1 ? nt_max_pool(z, (int[]){GATHER, GATHER, GATHER}, (int[]){1, 1, 1}, (int[]){GATHER / 2, GATHER / 2, GATHER / 2}) : z;
        if (SOLID > 0) {
            PLUS(nt_mul(nt_soft_bce_dice(z, t, m4(nt_mul(nt_sub(k, pl), ow)), INKW, 0), nt_input(NT_F32, 0, nullptr, &c->kw)), w);
            if (PLACE > 0) PLUS(nt_mul(nt_soft_bce_dice(z, t, m4(nt_mul(pl, ow)), 1, 0), nt_input(NT_F32, 0, nullptr, &c->aw)), w * PLACE);
            if (DICE > 0) {   /* (t of an air cell is 1 / 254 by its code) */
                nt s = nt_mul(nt_sigmoid(z), nt_mul(k, o)), i = nt_mul(t, nt_mul(nt_sub(k, pl), o)), K = nt_input(NT_F32, 0, nullptr, &c->dk);
                PLUS(nt_sub(nt_const(1), nt_div(nt_add(nt_muls(nt_sum_all(nt_mul(s, i)), 2), K), nt_add(nt_add(nt_sum_all(s), nt_sum_all(i)), K))), w * DICE);
            }
        } else {
            PLUS(nt_soft_bce_dice(zg, t, m4(nt_mul(nt_sub(k, pl), ow)), 1, DICE), w);
            if (PLACE > 0) PLUS(nt_soft_bce_dice(z, t, m4(nt_mul(pl, ow)), 1, 0), w * PLACE);
        }
        if (FACE > 0) PLUS(nt_soft_bce_dice(N24_FACE, nt_sub(k, pl), m4(nt_mul(k, o)), 1, 1), w * FACE);   /* (what a label knows is the written face, ink or blank, or by its place not the face) */
        if (HIDE > 0) PLUS(nt_soft_bce_dice(z, t, m4(nt_mul(k, where9(c->m9, 2))), 1, 0), w * HIDEW);   /* (few cells are known here: those hidden, as one, --hidew times the open ones, as one) */
        if (heads > 0 || COARSE > 0) { nt h = nt_mul(k, nt_add(o, where9(c->m9, 2))), b = nt_mul(t, h); a = a ? nt_add(a, b) : b, k9 = k9 ? nt_min(nt_add(k9, h), nt_const(1)) : h; }
    }
    nt pa = COARSE > 0 ? nt_mul(nt_sigmoid(za), k9) : nullptr;
    if (heads > 0 || COARSE > 0) for (int l = 2; l < 6; l++) {   /* the coarse levels' own answers: the share of ink in what is known of their cells */
        a = nt_mean(nt_pixel_unshuffle(a, (int[]){2, 2, 2}), 2u, 1), k9 = nt_mean(nt_pixel_unshuffle(k9, (int[]){2, 2, 2}), 2u, 1);
        if (COARSE > 0 && l < 4) {   /* --coarse: the net's last map itself, its mean over what is known of a cell of 19 and of 38 um */
            pa = nt_mean(nt_pixel_unshuffle(pa, (int[]){2, 2, 2}), 2u, 1);
            nt q = nt_adds(nt_muls(nt_min(nt_div(pa, nt_max(k9, nt_const(1e-6))), nt_const(1)), .998), .001);
            PLUS(nt_soft_bce_dice(nt_sub(nt_log(q), nt_log(nt_adds(nt_muls(q, -1), 1))), nt_min(nt_div(a, nt_max(k9, nt_const(1e-6))), nt_const(1)), m4(k9), 1, DICE), COARSE);
        }
        if (heads > 0 && N24_HEAD[l]) PLUS(nt_soft_bce_dice(N24_HEAD[l], nt_min(nt_div(a, nt_max(k9, nt_const(1e-6))), nt_const(1)), m4(k9), 1, 0), heads);
    }
#undef PLUS
    return L;
}

/* ---- --twin: what the averaged weights say of the same place, seen as score sees it, on cells of 9.6 um in the box's own axes; forward only, a step of its own */
static nt TY;
static void twin_look(const crop *c, nt *av)
{
    const int64_t S = c->S;
    int inv[3];
    nt w[3], *p = PR.p;
    if (!TY) TY = nt_state("~twin", 3, (int64_t[]){N9, N9, N9});
    for (int b = 0; b < 3; b++) inv[c->q[b]] = b;
    nt_step_begin(), PR.p = av;
    nt u = nt_cast(nt_input_ref(NT_U8, 3, (int64_t[]){S, S, S}, c->ct), NT_F32), x = nt_where(nt_gt(u, nt_const(0)), nt_mul(nt_sub(u, nt_input(NT_F32, 0, nullptr, &c->mu)), nt_input(NT_F32, 0, nullptr, &c->tg)), nt_const(0));
    mats(c->T, P, S, w), x = nt_permute(up24_apply(x, w), c->q);
    nt y = nt_sigmoid(pool24(ink_net24(nt_reshape(x, 5, (int64_t[]){1, 1, P, P, P}), &N24), &N24));
    PR.p = p, nt_assign(TY, nt_permute(nt_reshape(y, 3, (int64_t[]){N9, N9, N9}), inv)), nt_step_end();
}
/* the net's answer y towards the teacher's, on papyrus both views hold off their rims: in full where no label knows, a quarter where one does; ink and blank weigh the same. st: the teacher's and the net's mean ink there */
static nt twin_loss(const crop *c, nt y, const float *ramp, float st[2])
{
    nt m[3], z = pool24(y, &N24), k = nt_muls(nt_cast(nt_input_ref(NT_U8, 5, (int64_t[]){1, 1, N9, N9, N9}, c->t9), NT_F32), .25);
    mats(c->M, N9, N9, m);
    nt t = nt_min(nt_max(nt_reshape(up24_apply(TY, m), 5, (int64_t[]){1, 1, N9, N9, N9}), nt_const(0)), nt_const(1)), n = nt_max(nt_sum_all(k), nt_const(1));
    nt_out(nt_div(nt_sum_all(nt_mul(t, k)), n), &st[0]), nt_out(nt_div(nt_sum_all(nt_mul(nt_detach(nt_sigmoid(z)), k)), n), &st[1]);
    return nt_mul(nt_soft_bce_dice(z, t, m4(k), 1, 0), nt_input(NT_F32, 0, nullptr, ramp));   /* (never the ink's weight: with 4 the best answer to a teacher's t is 4 t / (1 + 3 t), more ink than it said, and the teacher follows; without labels all was ink after 200 steps, 29 December) */
}

/* ---- self-taught: what a hidden cube is asked. The greys, or the strength of fine texture. Neither by itself tells a stroke from the blank beside it on a scroll the rule was not made on (.52 and .50, guessing is .5; 27 December); texture tells one mm from another a little (.59) */
/* the greys of a crop as cells of 9.6 um, nothing taken away: [N9][N9][N9], and where they are known */
static nt grey9(const crop *c, nt *kn)
{
    static uint8_t *z;
    if (!z) z = nt_host_alloc((size_t)(N9 * N9 * N9)), memset(z, 0, (size_t)(N9 * N9 * N9));
    nt u = nt_pixel_unshuffle(seen(c, z), (int[]){4, 4, 4});
    *kn = nt_reshape(nt_cast(nt_gt(nt_mean(nt_cast(nt_gt(nt_abs(u), nt_const(0)), NT_F32), 2u, 1), nt_const(.99)), NT_F32), 3, (int64_t[]){N9, N9, N9});
    return nt_reshape(nt_mean(u, 2u, 1), 3, (int64_t[]){N9, N9, N9});
}
/* log energies of three bands (differences of Gaussians of 0, .8, 1.6, 3.2 cells) over some 3 cells round: [1][3][N9^3] */
static nt bands9(nt x)
{
    static const double SG[4] = {.8, 1.6, 3.2, 3};
    static float *G[4];
    nt w[4], g[4], e[3];
    for (int k = 0; k < 4; k++) {
        if (!G[k]) G[k] = malloc(sizeof(float) * (size_t)(N9 * N9)), axis_gauss(G[k], N9, N9, N9, 0, 1, SG[k]);
        w[k] = nt_input(NT_F32, 2, (int64_t[]){N9, N9}, G[k]);
    }
    g[0] = x;
    for (int k = 0; k < 3; k++) g[k + 1] = up24_apply(x, (nt[]){w[k], w[k], w[k]});
    for (int k = 0; k < 3; k++) e[k] = nt_reshape(nt_log(nt_adds(nt_relu(up24_apply(nt_square(nt_sub(g[k], g[k + 1])), (nt[]){w[3], w[3], w[3]})), 1e-4)), 5, (int64_t[]){1, 1, N9, N9, N9});
    return nt_concat(3, e, 1);
}
static nt feat9(void)   /* the net's last maps at 9.6 um, [1][w][N9^3] */
{
    for (int i = N24_NP - 1; i >= 0; i--) if (!strcmp(N24_NM[i & 63], "up")) return N24_P[i & 63];
    die("no way up in this net", nullptr);
    return nullptr;
}
static nt self_head(void) { PR.add = 4; nt y = cv(an(feat9()), SELF == 1 ? 3 : 1, 1, 1); PR.add = 0; return y; }
/* the mean squared error over hidden cells that hold scan, the target at mean 0 and deviation 1 over the crop's known cells: 1 is what the best constant gets, about */
static nt self_loss(const crop *c, nt y)
{
    const int64_t k = nt_dim(y, 1), V = N9 * N9 * N9;
    nt kn, x = grey9(c, &kn), t = SELF == 1 ? bands9(x) : nt_reshape(x, 5, (int64_t[]){1, 1, N9, N9, N9});
    t = nt_reshape(t, 2, (int64_t[]){k, V}), kn = nt_reshape(kn, 2, (int64_t[]){1, V});
    nt n = nt_max(nt_sum(kn, 2u, 1), nt_const(1)), m = nt_div(nt_sum(nt_mul(t, kn), 2u, 1), n), s = nt_div(nt_sum(nt_mul(nt_square(nt_sub(t, m)), kn), 2u, 1), n);
    t = nt_detach(nt_mul(nt_sub(t, m), nt_rsqrt(nt_adds(s, 1e-4))));
    nt w = nt_mul(kn, nt_reshape(where9(c->m9, 2), 2, (int64_t[]){1, V}));
    return nt_muls(nt_div(nt_sum_all(nt_mul(nt_square(nt_sub(nt_reshape(y, 2, (int64_t[]){k, V}), t)), w)), nt_muls(nt_max(nt_sum_all(w), nt_const(1)), (double)k)), SELFW);
}

static struct { pthread_mutex_t mu; pthread_cond_t cv; uint64_t head, next, cap; crop *c; } LD = {.mu = PTHREAD_MUTEX_INITIALIZER, .cv = PTHREAD_COND_INITIALIZER};
static _Atomic int64_t MADE_US, MADE;
static void *worker(void *v)
{
    for (;;) {
        pthread_mutex_lock(&LD.mu);
        while (LD.next >= LD.head + LD.cap) pthread_cond_wait(&LD.cv, &LD.mu);
        const uint64_t i = LD.next++;
        pthread_mutex_unlock(&LD.mu);
        crop *c = &LD.c[i % LD.cap];
        const double t = now();
        crop_make(window_of(i), 0, c), MADE_US += (int64_t)((now() - t) * 1e6), MADE++;
        pthread_mutex_lock(&LD.mu);
        c->ready = 1, pthread_cond_broadcast(&LD.cv);
        pthread_mutex_unlock(&LD.mu);
    }
    return v;
}
static void pgm(const char *path, const float *a, const float *b, const float *g, double mu, double sd, int64_t n)   /* a slice: scan, map, answer side by side */
{
    FILE *f = fopen(path, "wb");
    if (!f) die("cannot write", path);
    fprintf(f, "P5\n%lld %lld\n255\n", (long long)(3 * n), (long long)n);
    for (int64_t y = 0; y < n; y++) for (int k = 0; k < 3; k++) for (int64_t x = 0; x < n; x++) {
        const double v = k == 0 ? ((double)g[y * n + x] - mu) / sd * 45 + 110 : 255 * (double)(k == 1 ? b : a)[y * n + x];
        fputc((int)fmin(fmax(v, 0), 255), f);
    }
    fclose(f);
}
/* ---- one net on several cards (--share) */
#ifndef _WIN32
static void share_open(int64_t np)
{
    const size_t b = 4096 + (size_t)(SH.n + 1) * (size_t)np * 4;
    const int f = open(SH.f, O_RDWR | O_CREAT, 0600);
    if (f < 0 || ftruncate(f, (off_t)b)) die("cannot make", SH.f);
    char *m = mmap(nullptr, b, PROT_READ | PROT_WRITE, MAP_SHARED, f, 0);
    if (m == MAP_FAILED) die("cannot map", SH.f);
    close(f), SH.in = (void *)m, SH.mid = SH.in + 64, SH.w = (float *)(m + 4096), SH.np = np;
    if (atomic_load(&SH.in[SH.r])) die("an earlier start has used it (a new name for every start):", SH.f);
}
static void share_wait(_Atomic int64_t *a, int64_t s)
{
    const double t = now();
    atomic_store(&a[SH.r], s);
    for (int q = 0; q < SH.n; q++) while (atomic_load(&a[q]) < s) if (usleep(200), now() - t > 900) die("another card's program is gone:", SH.f);
}
static void share_mean(int64_t s)   /* after s steps */
{
    const double t = now();
    float *me = SH.w + SH.r * SH.np, *m = SH.w + SH.n * SH.np;
    int64_t o = 0;
    nt_step_begin();
    for (int i = 0; i < PR.n; o += nt_numel(PR.p[i]), i++) nt_out(PR.p[i], me + o);
    nt_step_end(), share_wait(SH.in, s);
    const int64_t a = SH.np * SH.r / SH.n, b = SH.np * (SH.r + 1) / SH.n;   /* a part each */
    double d = 0, z = 0;
    for (int64_t j = a; j < b; j++) {
        float v = 0;
        for (int q = 0; q < SH.n; q++) v += SH.w[q * SH.np + j];
        m[j] = v /= (float)SH.n, d += (double)(me[j] - v) * (double)(me[j] - v), z += (double)v * (double)v;
    }
    share_wait(SH.mid, s), nt_step_begin(), o = 0;
    for (int i = 0; i < PR.n; o += nt_numel(PR.p[i]), i++) {
        int64_t e[8];
        for (int k = 0; k < nt_rank(PR.p[i]); k++) e[k] = nt_dim(PR.p[i], k);
        nt_assign(PR.p[i], nt_input_ref(NT_F32, nt_rank(PR.p[i]), e, m + o));
    }
    nt_step_end(), SH.s += now() - t, SH.drift = sqrt(d / fmax(z, 1e-30));
}
#else
static void share_open(int64_t np) { (void)np, die("--share: not on Windows", nullptr); }
static void share_mean(int64_t s) { (void)s; }
#endif
/* ---- the scored crops */
typedef struct { int32_t g, at[3], h[3][256]; } rec;   /* diag3's: ink, blank papyrus, other blank, by the answer */
static double auc(const int64_t h[3][256])
{
    double a = 0, lo = 0, p = 0, q = 0;
    for (int i = 0; i < 256; i++) a += (double)h[0][i] * (lo + .5 * (double)h[1][i]), lo += (double)h[1][i], p += (double)h[0][i], q += (double)h[1][i];
    return p > 0 && q > 0 ? a / (p * q) : NAN;
}
static double over(const int64_t h[256]) { double a = 0, n = 0; for (int i = 0; i < 256; i++) a += i > 127 ? (double)h[i] : 0, n += (double)h[i]; return n > 0 ? 100 * a / n : NAN; }
static const char *base(const char *p) { const char *b = p; for (; *p; p++) if (*p == '/' && p[1] && p[1] != '0') b = p + 1; return b; }
static void val_run(FILE *vf, const char *out, int64_t step, nt *av)
{
    static crop c;
    static struct { const char *n; int64_t h[3][3][256]; } GR[64];   /* by the target's volume: open; hidden cells, seen and hidden */
    const int64_t n = N9, m = n * n * n;
    static float *a, *b, *k, *g, *a2;
    if (!a) crop_alloc(&c), a = malloc(4 * (size_t)m), b = malloc(4 * (size_t)m), k = malloc(4 * (size_t)m), g = malloc(4 * (size_t)m), a2 = malloc(4 * (size_t)m);
    double C[99] = {}, L = 0, F[6] = {}, G[6] = {}, ink = 0, hit = 0, bl = 0, fb = 0, air = 0, fa = 0, ma = 0;
    int ng = 0, nd = 0;
    char fn[1200];
    memset(GR, 0, sizeof GR), snprintf(fn, sizeof fn, "%s/val-%lld.bin", out, (long long)step);
    FILE *bf = fopen(fn, "wb");
    if (!bf) die("cannot write", fn);
    for (int i = 0; i < NV; i++) {
        float loss = 0, f[6] = {};
        crop_make((uint64_t)i, 1, &c);
        const blk *q = &VB[c.b];
        const char *gn = q->lp ? q->lp : q->cp;
        for (int h = 0; h < (HIDE > 0 ? 2 : 1); h++) {
            nt *p = PR.p, kn, s9, t = nullptr;
            nt_step_begin();
            PR.p = av;
            nt x = seen(&c, h ? c.h9 : c.m9), yo = ink_net24(x, &N24);
            PR.p = p;
            if (c.lab) s9 = nt_sigmoid(pool24(yo, &N24));
            else s9 = cells(nt_sigmoid(grid(yo)));
            nt_out(s9, h ? a2 : a);
            if (!h && c.dense) {
                nt y = grid(yo), s = nt_sigmoid(y);
                t = target(&c, nullptr, &kn);
                nt_out(nt_soft_bce_dice(y, t, m4(kn), 1, 1), &loss);
                nt sum[6] = {nt_sum_all(kn), nt_sum_all(nt_mul(kn, s)), nt_sum_all(nt_mul(kn, t)), nt_sum_all(nt_mul(kn, nt_mul(s, s))), nt_sum_all(nt_mul(kn, nt_mul(t, t))), nt_sum_all(nt_mul(kn, nt_mul(s, t)))};
                for (int j = 0; j < 6; j++) nt_out(sum[j], &f[j]);
                nt_out(cells(t), b), nt_out(cells(kn), k);
            }
            if (!h) nt_out(nt_mean(nt_pixel_unshuffle(x, (int[]){4, 4, 4}), 2u, 1), g);
            nt_step_end();
        }
        for (int64_t v = 0; v < m; v++) g[v] = g[v] / c.g + c.mu;   /* (the scan's greys of a 9.6 um cell, as the net got them) */
        int e = 0;
        while (e < ng && strcmp(GR[e].n, gn)) e++;
        if (e == 64) die("too many scored volumes", nullptr);
        if (e == ng) GR[ng++].n = gn;
        rec R[3];
        memset(R, 0, sizeof R);
        for (int j = 0; j < 3; j++) { R[j].g = e + 1000 * j; for (int d = 0; d < 3; d++) R[j].at[d] = (int32_t)c.at[d]; }
        for (int64_t v = 0; v < m; v++) {
            int t = c.l9[v] ? (c.l9[v] > 127 ? 0 : c.l9[v] == 2 ? 2 : c.l9[v] < 14 ? 1 : -1) : c.dense && k[v] >= .99f ? (b[v] > .5f ? 0 : b[v] >= .05f ? -1 : g[v] > PAP ? 1 : 2) : -1;
            const int64_t e3[3] = {v / (n * n), v / n % n, v % n};
            if (t < 0 || e3[0] < RIM || e3[1] < RIM || e3[2] < RIM || e3[0] >= n - RIM || e3[1] >= n - RIM || e3[2] >= n - RIM) continue;
            const int w = (int)(255 * a[v] + .5f);
            R[0].h[t][w]++;
            if (HIDE > 0 && c.h9[v] == 2) R[1].h[t][w]++, R[2].h[t][(int)(255 * a2[v] + .5f)]++;
        }
        fwrite(R, sizeof *R, HIDE > 0 ? 3 : 1, bf);
        for (int j = 0; j < 3; j++) for (int t = 0; t < 3; t++) for (int w = 0; w < 256; w++) GR[e].h[j][t][w] += R[j].h[t][w];
        if (i < 8) {
            if (!c.dense) for (int64_t v = 0; v < m; v++) b[v] = c.l9[v] ? (float)(c.l9[v] - 1) / 254 : .3f;   /* (grey: nothing known) */
            snprintf(fn, sizeof fn, "%s/val-%d-%lld.pgm", out, i, (long long)step), pgm(fn, a + m / 2, b + m / 2, g + m / 2, c.mu, 1 / (double)c.g, n);
        }
        if (!c.dense) continue;
        nd++, L += loss;
        for (int j = 0; j < 6; j++) F[j] += f[j];
        for (int j = 0; j < 99; j++) {   /* the same loss (lib/losses.c) for one value everywhere */
            const double v = .01 * (j + 1), N = fmax(f[0], 1), T = f[2];
            C[j] += (-T * log(v) - (N - T) * log(1 - v)) / N + 1 - (2 * v * T + 1) / (v * N + T + 1);
        }
        for (int64_t v = 0; v < m; v++) {
            if (k[v] < .99f) continue;
            const double x = a[v], w = b[v];
            G[0]++, G[1] += x, G[2] += w, G[3] += x * x, G[4] += w * w, G[5] += x * w;
            if (g[v] <= PAP) air++, fa += x > .5, ma += w > .5;
            else if (w > .5) ink++, hit += x > .5;
            else if (w < .05) bl++, fb += x > .5;
        }
    }
    fclose(bf);
    if (nd) {
#define COR(F) ((F[5] - F[1] * F[2] / F[0]) / sqrt(fmax((F[3] - F[1] * F[1] / F[0]) * (F[4] - F[2] * F[2] / F[0]), 1e-30)))
        char l[300];
        snprintf(l, sizeof l, "%lld\t%.4f\t%.4f\t%.4f\t%.2f\t%.3f\t%.3f\t%.3f", (long long)step, L / nd, COR(F), COR(G), 100 * hit / fmax(ink, 1), 100 * fb / fmax(bl, 1), 100 * fa / fmax(air, 1), 100 * ma / fmax(air, 1));
        int bc = 0;
        for (int j = 1; j < 99; j++) if (C[j] < C[bc]) bc = j;
        printf("val: the best single value everywhere, %.2f, has loss %.4f\n", .01 * (bc + 1), C[bc] / nd);
        fprintf(vf, "%s\n", l), fflush(vf), printf("val: step, loss, r, r at 9.6 um, ink found, blank called ink, air called ink, the map there: %s\n", l);
    }
    for (int e = 0; e < ng; e++) {
        printf("val %lld %.60s: ink above blank papyrus %.4f; over .5: ink %.1f %%, blank papyrus %.2f %%, other blank %.2f %%", (long long)step, base(GR[e].n), auc(GR[e].h[0]), over(GR[e].h[0][0]), over(GR[e].h[0][1]), over(GR[e].h[0][2]));
        if (HIDE > 0) printf("; hidden places %.4f (seen %.4f), ink %.1f %% (%.1f), blank papyrus %.2f %% (%.2f)", auc(GR[e].h[2]), auc(GR[e].h[1]), over(GR[e].h[2][0]), over(GR[e].h[1][0]), over(GR[e].h[2][1]), over(GR[e].h[1][1]));
        puts("");
    }
    printf("val %lld done\n", (long long)step), fflush(stdout);
}

static void reach_run(const char *out, nt *av)
{
    static crop C[2];
    static const char *NM[6] = {"w", "r3", "r6", "hw", "h3", "h6"}, *GN[64];
    const int64_t n = N9, m = n * n * n, half[3] = {n, 31, 62}, near = 8, hole = 16;   /* (.3 and .6 mm in cells of 9.6 um) */
    float *a = malloc(4 * (size_t)m);
    uint8_t *own = nt_host_alloc((size_t)m), *oth = nt_host_alloc((size_t)m);
    int64_t *at = malloc(8 * (size_t)m);
    FILE *bf[6];
    char fn[1200];
    int ng = 0;
    for (int k = 0; k < 6; k++) { snprintf(fn, sizeof fn, "%s/%s.bin", out, NM[k]); if (!(bf[k] = fopen(fn, "wb"))) die("cannot write", fn); }
    crop_alloc(&C[0]), crop_alloc(&C[1]), crop_make(NV > 1, 1, &C[1]);
    for (int i = 0; i < NV; i++) {
        crop *c = &C[i & 1], *o = &C[~i & 1];
        crop_make((uint64_t)i, 1, c);
        const char *gn = VB[c->b].lp ? VB[c->b].lp : VB[c->b].cp;
        uint64_t r = (uint64_t)i * 0x9e3779b97f4a7c15ull + 5;
        rec R[6];
        int e = 0, some = 0;
        while (e < ng && strcmp(GN[e], gn)) e++;
        if (e == 64) die("too many scored volumes", nullptr);
        if (e == ng) GN[ng++] = gn;
        memset(R, 0, sizeof R);
        for (int k = 0; k < 6; k++) { R[k].g = e; for (int d = 0; d < 3; d++) R[k].at[d] = (int32_t)c->at[d]; }
        for (int s = 0; s < 2 * REACH; s++) {
            int64_t k = 0;
            for (int64_t z = n / 4; z < n * 3 / 4; z++) for (int64_t y = n / 4; y < n * 3 / 4; y++) for (int64_t x = n / 4; x < n * 3 / 4; x++) { const uint8_t l = c->l9[(z * n + y) * n + x]; if (s & 1 ? l > 127 : l == 1 || (l > 2 && l < 14)) at[k++] = (z * n + y) * n + x; }
            if (!k) continue;
            const int64_t j = at[rng(&r) % (uint64_t)k], q[3] = {j / (n * n), j / n % n, j % n};
            for (int v = 0; v < 6; v++) {
                for (int64_t z = 0, w = 0; z < n; z++) for (int64_t y = 0; y < n; y++) for (int64_t x = 0; x < n; x++, w++) {
                    const int64_t d = llabs(z - q[0]) > llabs(y - q[1]) ? llabs(z - q[0]) : llabs(y - q[1]), f = d > llabs(x - q[2]) ? d : llabs(x - q[2]);
                    const int h = v > 2 && f < hole, b = f >= half[v % 3];
                    own[w] = (uint8_t)(h || b), oth[w] = (uint8_t)!b;
                }
                nt *p = PR.p;
                nt_step_begin(), PR.p = av;
                nt x = nt_add(seen(c, own), seen(o, oth)), y = nt_sigmoid(pool24(ink_net24(x, &N24), &N24));
                PR.p = p, nt_out(y, a), nt_step_end();
                for (int64_t z = q[0] - near; z <= q[0] + near; z++) for (int64_t u = q[1] - near; u <= q[1] + near; u++) for (int64_t w = q[2] - near; w <= q[2] + near; w++) {
                    const int64_t g = (z * n + u) * n + w;
                    const uint8_t l = c->l9[g];
                    if (l) if (l > 127 || l < 14) R[v].h[l > 127 ? 0 : l == 2 ? 2 : 1][(int)(255 * a[g] + .5f)]++, some = 1;
                }
            }
        }
        for (int k = 0; some && k < 6; k++) fwrite(&R[k], sizeof R[k], 1, bf[k]);
    }
    for (int k = 0; k < 6; k++) fclose(bf[k]);
    printf("reach: %d places, %d volumes: REACHDONE\n", NV, ng);
}

/* --feat N: of every scored crop up to N places labelled ink and N labelled blank, by lot and --rim cells or more inside: OUT/feat.bin, a row of floats each: crop, ink, z y x (cells), grey, three bands, the net's maps */
static void feat_run(const char *out, nt *av)
{
    static crop c;
    const int64_t n = N9, m = n * n * n;
    char fn[1200];
    snprintf(fn, sizeof fn, "%s/feat.bin", out);
    FILE *f = fopen(fn, "wb");
    if (!f) die("cannot write", fn);
    crop_alloc(&c);
    float *a = nullptr, *g = malloc(4 * (size_t)m), *b = malloc(12 * (size_t)m);
    int64_t *at = malloc(8 * (size_t)m), w = 0;
    for (int i = 0; i < NV; i++) {
        crop_make((uint64_t)i, 1, &c);
        nt *p = PR.p, kn;
        nt_step_begin(), PR.p = av;
        (void)ink_net24(seen(&c, c.m9), &N24);
        nt h = feat9(), x = grey9(&c, &kn);
        PR.p = p, w = nt_dim(h, 1);
        if (!a) a = malloc(4 * (size_t)(m * w));
        nt_out(h, a), nt_out(x, g), nt_out(bands9(x), b), nt_step_end();
        uint64_t r = (uint64_t)i * 0x9e3779b97f4a7c15ull + 5;
        for (int s = 0; s < 2; s++) {
            int64_t k = 0;
            for (int64_t z = RIM; z < n - RIM; z++) for (int64_t y = RIM; y < n - RIM; y++) for (int64_t q = RIM; q < n - RIM; q++) { const uint8_t l = c.l9[(z * n + y) * n + q]; if (s ? l > 127 : l == 1) at[k++] = (z * n + y) * n + q; }
            for (int64_t e = 0; e < FEAT && e < k; e++) {
                const int64_t o = e + (int64_t)(rng(&r) % (uint64_t)(k - e)), j = at[o];
                at[o] = at[e];
                const float v[9] = {(float)i, (float)s, (float)(j / (n * n)), (float)(j / n % n), (float)(j % n), g[j], b[j], b[m + j], b[2 * m + j]};
                fwrite(v, 4, 9, f);
                for (int64_t q = 0; q < w; q++) fwrite(&a[q * m + j], 4, 1, f);
            }
        }
    }
    if (fclose(f)) die("cannot write", fn);
    printf("feat: %d crops, rows of %lld: FEATDONE\n", NV, (long long)(9 + w));
}

int main(int argc, char **argv)
{
    const double t00 = now();
    const char *ct = nullptr, *ink = nullptr, *hold = nullptr, *from = nullptr, *val = nullptr, *dg = nullptr;
    int64_t steps = 1000, flat = 0, stopat = 0, warm = 200, save = 500, vevery = 1000, dry = 0, look = 0, async = 0, every = 1;
    double lr = 1e-3, alr = 3e-4, ema = .999, ramp = 99, clip = 10, eps = 1e-15, wd = .01, heads = 0;
    int muon = 0;
    int workers = 12;
    if (argc < 4 || (strcmp(argv[1], "train") && strcmp(argv[1], "score"))) die("usage: first24 train BLOCKS OUT --ct Z --ink Z --hold BOXES --net24 W/D/U .., or first24 score BLOCKS OUT --from CKPT --net24 W/D/U ..", nullptr);
    const int score = !strcmp(argv[1], "score");
    N24.out = 2;
    for (int i = 4; i < argc; i += 2) {
        const char *a = argv[i], *v = i + 1 < argc ? argv[i + 1] : nullptr;
        if (!v) die("no value for", a);
        if (!strcmp(a, "--ct")) ct = v;
        else if (!strcmp(a, "--ink")) ink = v;
        else if (!strcmp(a, "--hold")) hold = v;
        else if (!strcmp(a, "--from")) from = v;
        else if (!strcmp(a, "--val")) val = v;
        else if (!strcmp(a, "--degrade")) dg = v;
        else if (!strcmp(a, "--net24")) { if (net24_parse(v)) die("--net24", N24_WHAT); }
        else if (!strcmp(a, "--out")) { if (net24_out(v)) die("--net24 with a 4.8 um level first, then --out 9.6, 4.8 or 2.4", nullptr); }
        else if (!strcmp(a, "--p")) P = atoll(v);
        else if (!strcmp(a, "--steps")) steps = atoll(v);
        else if (!strcmp(a, "--flat")) flat = atoll(v);
        else if (!strcmp(a, "--every")) every = atoll(v);
        else if (!strcmp(a, "--stop")) stopat = atoll(v);
        else if (!strcmp(a, "--warmup")) warm = atoll(v);
        else if (!strcmp(a, "--save")) save = atoll(v);
        else if (!strcmp(a, "--async")) async = atoi(v);
        else if (!strcmp(a, "--valevery")) vevery = atoll(v);
        else if (!strcmp(a, "--valn")) NV = atoi(v);
        else if (!strcmp(a, "--dry")) dry = atoll(v);
        else if (!strcmp(a, "--feed")) FEED = v;
        else if (!strcmp(a, "--fixed")) FIXED = strtoull(v, nullptr, 10);
        else if (!strcmp(a, "--plain")) PLAIN = atoi(v);
        else if (!strcmp(a, "--grey")) GREY = atof(v);
        else if (!strcmp(a, "--axis")) {
            FILE *f = fopen(v, "r");
            char l[256];
            if (!f) die("cannot read", v);
            for (AXIS = 1; fgets(l, sizeof l, f);) if (l[0] != '#' && NAX < 256 && sscanf(l, "%95s %d", AX[NAX].n, &AX[NAX].a) == 2) { if (AX[NAX].a < 0 || AX[NAX].a > 2) die("--axis: 0, 1 or 2 (z, y, x):", l); NAX++; }
            fclose(f);
        }
        else if (!strcmp(a, "--free")) { if ((FREE = atoi(v)) < 0 || FREE > 16) die("--free, 0 to 16 cells:", v); }
        else if (!strcmp(a, "--sharp")) { if (sscanf(v, "%lf%*[,:]%lf", &SHARP[0], &SHARP[1]) != 2 || SHARP[0] < 0 || SHARP[1] <= SHARP[0]) die("--sharp LO,HI:", v); }
        else if (!strcmp(a, "--seed")) SEED = strtoull(v, nullptr, 10);
        else if (!strcmp(a, "--workers")) workers = atoi(v);
        else if (!strcmp(a, "--lr")) lr = atof(v);
        else if (!strcmp(a, "--ema")) ema = atof(v);
        else if (!strcmp(a, "--ramp")) ramp = atof(v);   /* the average of the weights covers about the last (steps so far) / ramp steps, until that is 1 / (1 - ema) */
        else if (!strcmp(a, "--heads")) N24_HEADS = (heads = atof(v)) > 0;
        else if (!strcmp(a, "--eps")) eps = atof(v);
        else if (!strcmp(a, "--wd")) wd = atof(v);
        else if (!strcmp(a, "--clip")) clip = atof(v);
        else if (!strcmp(a, "--stretch")) STRETCH = atof(v);
        else if (!strcmp(a, "--blur")) BLUR = atof(v);
        else if (!strcmp(a, "--cut")) CUT = atof(v);
        else if (!strcmp(a, "--hide")) HIDE = atof(v);
        else if (!strcmp(a, "--dense")) DL = !strcmp(v, "2.4") ? 2 : !strcmp(v, "4.8") ? 1 : 0;
        else if (!strcmp(a, "--hidew")) HIDEW = atof(v);
        else if (!strcmp(a, "--place")) PLACE = atof(v);
        else if (!strcmp(a, "--shellw")) SHELLW = atof(v);
        else if (!strcmp(a, "--deep")) { DEEP = atoi(v); if (DEEP < 1 || DEEP > 3) die("--deep wants 1, 2 or 3 voxels", v); }
        else if (!strcmp(a, "--unsure")) { if (sscanf(v, "%lf,%lf", UNSURE, UNSURE + 1) != 2 || UNSURE[0] < 0 || UNSURE[1] <= UNSURE[0]) die("--unsure LO,HI", v); }
        else if (!strcmp(a, "--level")) { if (sscanf(v, "%lf,%lf", LEVEL, LEVEL + 1) != 2 || LEVEL[1] <= LEVEL[0]) die("--level LO,HI", v); }
        else if (!strcmp(a, "--solid")) { if (sscanf(v, "%lf,%lf,%lf", &SOLID, &SOLIDK, &INKW) != 3 || SOLID < 1 || SOLIDK < 1 || INKW <= 0) die("--solid N0,K,W", v); }
        else if (!strcmp(a, "--curve")) CURVE = atof(v);
        else if (!strcmp(a, "--hard")) HARD = atof(v);
        else if (!strcmp(a, "--dice")) DICE = atof(v);
        else if (!strcmp(a, "--gather")) { GATHER = atoi(v); if (GATHER < 1 || GATHER > 9 || !(GATHER & 1)) die("--gather: 1, 3, 5, 7 or 9", v); }
        else if (!strcmp(a, "--coarse")) COARSE = atof(v);
        else if (!strcmp(a, "--face")) N24_FACED = (FACE = atof(v)) > 0;
        else if (!strcmp(a, "--opt")) { if (!(muon = !strcmp(v, "muon")) && strcmp(v, "adamw")) die("--opt: adamw or muon, not", v); }
        else if (!strcmp(a, "--alr")) alr = atof(v);
        else if (!strcmp(a, "--rim")) RIM = atoll(v);
        else if (!strcmp(a, "--reach")) REACH = atoi(v);
        else if (!strcmp(a, "--twin")) { long long n = TWINR; if (sscanf(v, "%lf,%lld", &TWIN, &n) < 1 || TWIN < 0 || (TWINR = n) < 1) die("--twin W[,RAMP]", v); }
        else if (!strcmp(a, "--turn")) { if (strcmp(v, "16") && strcmp(v, "48")) die("--turn: 16 (with --axis) or 48, not", v); TURN48 = v[0] == '4'; }
        else if (!strcmp(a, "--self")) { if (!(SELF = !strcmp(v, "texture") ? 1 : !strcmp(v, "grey") ? 2 : 0)) die("--self: texture or grey, not", v); }
        else if (!strcmp(a, "--selfm")) SELFM = atof(v);
        else if (!strcmp(a, "--selfw")) SELFW = atof(v);
        else if (!strcmp(a, "--selfb")) SELFB = atoll(v);
        else if (!strcmp(a, "--feat")) FEAT = atoll(v);
        else if (!strcmp(a, "--look")) look = atoll(v);
        else if (!strcmp(a, "--share")) { long long k, o; if (sscanf(v, "%199[^,],%d,%d,%lld,%lld", SH.f, &SH.r, &SH.n, &k, &o) != 5 || SH.n < 1 || SH.n > 64 || SH.r < 0 || SH.r >= SH.n || k < 1) die("--share wants FILE,R,N,K,OFF", v); SH.k = k, SH.off = o; }
        else die("unknown option", a);
    }
    if ((!hold && !score) || (score && ((!from && !FEAT) || val)) || !N24.w[1]) die(score ? "--from and --net24 are needed, --val is not" : "--hold and --net24 are needed", nullptr);
    OL = N24.out, DL = DL < 0 ? OL : DL, Q = P >> (2 - DL), N9 = P / 4;
    if (DL != OL && !(DL == 1 && OL == 2)) die("--dense: as --out, or 4.8 with --out 2.4", nullptr);
    if (SELF && FACE > 0) die("--self and --face: one of them", nullptr);
    if (SELF && (SELFM <= 0 || SELFM >= 1 || SELFB < 1)) die("--selfm between 0 and 1, --selfb 1 or more", nullptr);
    if (P % 64 || P < 128 || P > 1024) die("--p: 128 to 1024, a multiple of 64", nullptr);
    if (score) val = argv[2], NV = MAXB;
    NTB = score ? 0 : blocks(argv[2], TB, ct, ink), NVB = val ? blocks(val, VB, ct, ink) : 0;
    if (score ? !NVB : !NTB) die("no block in", argv[2]);
    if (!score) clear_of(hold, ct);
    if (val && NV > NVB && (score || VB[0].la)) NV = NVB;
    for (int i = 0; i < NVB; i++) for (int j = 0; j < NTB; j++) {   /* (the scored places: no training crop within 2.5 mm; of other scans of the scroll the hold-out boxes speak) */
        int in = VB[i].ct == TB[j].ct;
        for (int a = 0; a < 3; a++) in &= (double)TB[j].o[a] < (double)(VB[i].o[a] + VB[i].d) + 2500 / TB[j].um && (double)(TB[j].o[a] + TB[j].d) > (double)VB[i].o[a] - 2500 / TB[j].um;
        if (in && !(FIXED && PLAIN)) die("a training block within 2.5 mm of a scored one", nullptr);
    }
    if (dg) {
        FILE *f = fopen(dg, "rb");
        DG = malloc(sizeof *DG);
        if (!f || fread(DG, 1, sizeof *DG, f) != sizeof *DG) die("cannot read", dg);
        fclose(f);
    }
    mkdir(argv[3], 0777);
    fprintf(stderr, "first24: %d blocks, %d scored; crops of %lld^3 at 2.4 um from boxes of %lld^3 (coarse scans %lld^3), dense map asked at %lld^3\n", NTB, NVB, (long long)P, (long long)SS[1], (long long)SS[0], (long long)Q);
    char lp[1200];
    snprintf(lp, sizeof lp, "%s/skip.txt", argv[3]);
    FILE *kf = fopen(lp, "r");
    long long kn;
    while (kf && NSKIP < 256 && fscanf(kf, "%lld", &kn) == 1) SKIP[NSKIP++] = kn;
    if (kf) fclose(kf);
    fault_on(SEED);
    LD.cap = (uint64_t)workers + 3, LD.c = calloc(LD.cap, sizeof *LD.c);
    pthread_t th;
    if (dry) {   /* the loader alone */
        for (uint64_t i = 0; i < LD.cap; i++) crop_alloc(&LD.c[i]);
        for (int i = 0; i < workers; i++) pthread_create(&th, nullptr, worker, nullptr), pthread_detach(th);
        const double t0 = now();
        for (int64_t s = 0; s < dry; s++) {
            pthread_mutex_lock(&LD.mu);
            crop *c = &LD.c[LD.head % LD.cap];
            while (!c->ready) pthread_cond_wait(&LD.cv, &LD.mu);
            int64_t kc[4] = {};
            for (int64_t v = 0; v < N9 * N9 * N9; v++) kc[0] += c->l9[v] == 1, kc[1] += c->l9[v] == 2, kc[2] += c->l9[v] > 127, kc[3] += c->m9[v] == 2;
            printf("crop %lld: block %d at %lld %lld %lld of %.40s, papyrus %.2f, grey %.1f +- %.1f, noise %.3f; labelled cells: blank %lld, by place %lld, ink %lld; hidden %lld; known papyrus %.0f, the ink in it %.0f\n", (long long)s, c->b, (long long)c->at[0], (long long)c->at[1], (long long)c->at[2],
                   base(TB[c->b].cp), c->fg, (double)c->mu, 1 / (double)c->g, (double)c->amp, (long long)kc[0], (long long)kc[1], (long long)kc[2], (long long)kc[3], (double)c->nk[0], (double)c->nk[1]), fflush(stdout);
            c->ready = 0, LD.head++, pthread_cond_broadcast(&LD.cv);
            pthread_mutex_unlock(&LD.mu);
        }
        printf("first24: %.2f s a crop with %d workers, %.2f s of a worker each\n", (now() - t0) / (double)dry, workers, (double)MADE_US * 1e-6 / (double)MADE);
        return 0;
    }
    char ck[1100], tmp[1200];
    if (look) {   /* the crops as the net gets them, and what it is asked: OUT/look-N.pgm, the middle slice at 9.6 um: scan, labels (grey: unknown), dense map; the hidden blocks are the scan's holes */
        crop c = {0};
        const int64_t m = N9 * N9 * N9;
        float *g = malloc(4 * (size_t)m), *a = malloc(4 * (size_t)m), *b = calloc(4, (size_t)m);
        crop_alloc(&c);
        for (int64_t i = 0; i < look; i++) {
            nt kn;
            crop_make((uint64_t)i, 0, &c), nt_step_begin();
            nt x = seen(&c, c.m9);
            nt_out(nt_mean(nt_pixel_unshuffle(x, (int[]){4, 4, 4}), 2u, 1), g);
            if (c.dense) nt_out(cells(target(&c, nullptr, &kn)), b);
            else memset(b, 0, 4 * (size_t)m);
            nt_step_end();
            for (int64_t v = 0; v < m; v++) a[v] = c.l9[v] ? (float)(c.l9[v] - 1) / 254 : .3f, g[v] = g[v] / c.g + c.mu;
            int64_t z = 0, best = -1;   /* the slice with the most ink */
            for (int64_t j = 0; j < N9; j++) { int64_t n = 0; for (int64_t v = j * N9 * N9; v < (j + 1) * N9 * N9; v++) n += a[v] > .5f || b[v] > .5f; if (n > best) best = n, z = j; }
            snprintf(lp, sizeof lp, "%s/look-%lld.pgm", argv[3], (long long)i), pgm(lp, b + z * N9 * N9, a + z * N9 * N9, g + z * N9 * N9, c.mu, 1 / (double)c.g, N9);
            printf("look %lld: %s, slice %lld\n", (long long)i, base(TB[c.b].cp), (long long)z);
        }
        return 0;
    }
    snprintf(ck, sizeof ck, "%s/last.nwc", argv[3]), snprintf(tmp, sizeof tmp, "%s.tmp", ck);
    PR.seed = SEED << 20;
    nt_step_begin();   /* (builds the net only) */
    (void)ink_net24(nt_full(NT_F32, 5, (int64_t[]){1, 1, P, P, P}, 0), &N24);
    if (SELF) (void)self_head();
    nt_step_end();
    nt *av = malloc(sizeof *av * (size_t)PR.n);
    int64_t s0 = 0, np = 0;
    for (int i = 0; i < PR.n; i++) {
        char nm[32];
        int64_t d[8];
        for (int k = 0; k < nt_rank(PR.p[i]); k++) d[k] = nt_dim(PR.p[i], k);
        snprintf(nm, sizeof nm, "ema.%d", PR.id[i]), av[i] = nt_state(nm, nt_rank(PR.p[i]), d), np += nt_numel(PR.p[i]);
    }
    struct stat sb;
    const int go = !score && !stat(ck, &sb);
    if (from && !go) {   /* (what the file does not know begins as it was made: net24.h's attention) */
        nt_step_begin();
        for (int i = 0; i < PR.n; i++) nt_assign(av[i], PR.p[i]);
        nt_step_end();
        if (nt_load(from)) die("cannot load", from);
        nt_step_begin();
        for (int i = 0; i < PR.n; i++) nt_assign(PR.p[i], av[i]);
        nt_step_end();
    }
    if (score && !from) {   /* (--feat of a net as it is made) */
        nt_step_begin();
        for (int i = 0; i < PR.n; i++) nt_assign(av[i], PR.p[i]);
        nt_step_end();
    }
    if (score && FEAT > 0) return feat_run(argv[3], av), 0;
    if (score && REACH > 0) return reach_run(argv[3], av), 0;
    if (score) {
        snprintf(lp, sizeof lp, "%s/val.tsv", argv[3]);
        FILE *vf = fopen(lp, "a");
        if (!vf) die("cannot write", lp);
        val_run(vf, argv[3], 0, av), fclose(vf);
        return 0;
    }
    nt_opt o = {0};
    nt_opt_init(&o, muon ? NT_MUON : NT_ADAMW, PR.n, PR.p);
    o.wd = wd, o.eps = eps;   /* (Adam's usual 1e-8 is far over the gradients of the deep levels, 1e-9 to 1e-13 at 512^3: they stood still) */
    if (go) { if (nt_load_opt(ck, &o)) die("cannot load", ck); s0 = (int64_t)o.t; }
    fprintf(stderr, "first24: %.2f M parameters, from step %lld\n", (double)np * 1e-6, (long long)s0), formats("first24", from || go);
    LD.head = LD.next = (uint64_t)s0;
    for (uint64_t i = 0; i < LD.cap; i++) crop_alloc(&LD.c[i]);
    for (int i = 0; i < workers; i++) pthread_create(&th, nullptr, worker, nullptr), pthread_detach(th);
    char pr[8] = "";   /* (the first program of several writes what one alone would) */
    if (SH.r) snprintf(pr, sizeof pr, "-%d", SH.r);
    if (SH.n > 1) share_open(np);
    if (SH.n > 1 && save % SH.k) die("--save must be a multiple of --share's K", nullptr);
    snprintf(lp, sizeof lp, "%s/at%s", argv[3], pr);
    FILE *hf = fopen(lp, "w");   /* the step in hand: a window that does not fit the card ends the program, and p2.sh writes this into skip.txt */
    if (!hf) die("cannot write", lp);
    snprintf(lp, sizeof lp, "%s/train%s.tsv", argv[3], pr);
    FILE *lf = fopen(lp, "a");
    snprintf(lp, sizeof lp, "%s/val.tsv", argv[3]);
    FILE *vf = val ? fopen(lp, "a") : nullptr;
    if (!lf || (val && !vf)) die("cannot write into", argv[3]);
    nt *g = malloc(sizeof *g * (size_t)PR.n), *ac = malloc(sizeof *ac * (size_t)PR.n);
    if (every < 1 || (every > 1 && (save % every || vevery % every || s0 % every || steps % every || stopat % every))) die("--every N: the first and last step, --save and --valevery must be multiples of it", nullptr);
    for (int i = 0; every > 1 && i < PR.n; i++) {   /* (the sum of the crops' gradients so far; nothing of it is saved: a save lies between two steps of the optimiser) */
        int64_t d[8];
        for (int k = 0; k < nt_rank(PR.p[i]); k++) d[k] = nt_dim(PR.p[i], k);
        char nm[32];
        snprintf(nm, sizeof nm, "~acc.%d", PR.id[i]), ac[i] = nt_state(nm, nt_rank(PR.p[i]), d);
    }
    double avg = 0, n5 = 0, wa = 0, ms = 0, last = 0, tw[2] = {};   /* (last: when the step before was through) */
    int still = 0, up = 0;
    static struct { crop *c; int64_t s; double a, b; float loss, gnorm, size[64], spread, tw[2], tk; } fl[2];   /* what a step in flight has still to say; up: whether one is */
    if (vf && from && !go) val_run(vf, argv[3], 0, av);
    for (int64_t s = s0; s < steps; s++) {
        const double a = now();
        pthread_mutex_lock(&LD.mu);
        crop *c = &LD.c[(uint64_t)s % LD.cap];
        while (!c->ready) pthread_cond_wait(&LD.cv, &LD.mu);
        const crop *nx = &LD.c[(uint64_t)(s + 1) % LD.cap];   /* (--feed: whether this step is the last is known when the next window is) */
        while (FEED && c->b >= 0 && !nx->ready) pthread_cond_wait(&LD.cv, &LD.mu);
        const int fend = FEED && c->b >= 0 && nx->b < 0;
        pthread_mutex_unlock(&LD.mu);
        if (FEED && c->b < 0) { printf("first24: nothing left in --feed\n"); break; }
        const double b = now();
        typeof(&fl[0]) f = &fl[s & 1];
        f->c = c, f->s = s, f->a = a, f->b = b;
        o.lr = lr * (s < warm ? (double)(s + 1) / (double)warm : .01 + .99 * .5 * (1 + cos(M_PI * (double)(s < flat ? 0 : flat ? s - flat : s - warm) / fmax((double)(steps - (flat ? flat : warm)), 1))));
        o.adam_lr = alr * o.lr / lr;   /* (--opt muon: norms' gains and offsets go on with AdamW, --alr) */
        const float da = (float)fmin(1, (double)every * (1 - fmin(ema, (double)(s + 1) / ((double)(s + 1) + ramp)))), cl = (float)clip;   /* (--every: once for so many crops) */
        rewind(hf), fprintf(hf, "%lld\n", (long long)window_of((uint64_t)s)), fflush(hf);
        const int twin = TWIN > 0 && !c->self;
        if (twin) f->tk = (float)(TWIN * fmin(1, (double)(s + 1) / (double)TWINR)) * c->tk, twin_look(c, av);
        nt_step_begin();
        nt yo = ink_net24(seen(c, c->m9), &N24), L;
        if (c->self) yo = self_head(), L = self_loss(c, yo);   /* (nothing asks for the net's own answer then: its last layers are not run) */
        else L = loss_of(c, yo, heads);
        if (twin) L = nt_add(L, twin_loss(c, yo, &f->tk, f->tw));
        const int np1 = N24_NP;
        for (int i = 0; i < np1; i++) nt_out(nt_mean(nt_reshape(nt_square(N24_P[i]), 1, (int64_t[]){nt_numel(N24_P[i])}), 1u, 0), &f->size[i]);
        nt yl = nt_reshape(yo, 1, (int64_t[]){nt_numel(yo)}), ym = nt_mean(yl, 1u, 0), yv = nt_sub(nt_mean(nt_square(yl), 1u, 0), nt_square(ym));
        nt_out(yv, &f->spread);
        nt_grad(L, PR.n, PR.p, g);
        const int part = (int)(s % every), take = part == every - 1;
        const float w0 = part ? 1 : 0, wn = 1 / (float)every;   /* (the first crop of a step writes over the sum) */
        nt n2 = nullptr;
        if (every > 1) {
            nt k0 = nt_input(NT_F32, 0, nullptr, &w0);
            for (int i = 0; i < PR.n; i++) { g[i] = nt_add(nt_mul(ac[i], k0), nt_muls(nt_cast(g[i], NT_F32), wn)); if (!take) nt_assign(ac[i], g[i]); }
        }
        for (int i = 0; i < PR.n; i++) { nt q = nt_sum_all(nt_square(nt_cast(g[i], NT_F32))); n2 = n2 ? nt_add(n2, q) : q; }
        nt gn = nt_sqrt(n2), k = nt_min(nt_const(1), nt_div(nt_input(NT_F32, 0, nullptr, &cl), nt_adds(gn, 1e-12)));
        if (take) {   /* (else gn is that of the sum so far) */
            for (int i = 0; i < PR.n; i++) g[i] = nt_mul(g[i], k);
            if (every > 1) o.t = s;   /* (the optimiser's count stays that of the crops: a save says where to go on) */
            nt_opt_step(&o, g);
            nt w = nt_input(NT_F32, 0, nullptr, &da);
            for (int i = 0; i < PR.n; i++) nt_assign(av[i], nt_add(av[i], nt_mul(nt_sub(PR.p[i], av[i]), w)));
        }
        nt_out(L, &f->loss), nt_out(gn, &f->gnorm);
        /* --async 1: this step is only sent off; the one before is through by then and says what it has to say, while this one computes and the next one's crop goes up. Before a checkpoint, a scoring, a mean and the end all is
           waited for, so nothing is written that has not been looked at (train.tsv then gives both steps' time to the first of the two) */
        const int stop = s + 1 == steps || s + 1 == stopat || fend, rest = !async || s == s0 || stop || (s + 1) % save == 0 || (vf && (s + 1) % vevery == 0) || (SH.n > 1 && (s + 1) % SH.k == 0);
        if (rest) nt_step_end();
        else nt_step_end_async();
        for (int k = up ? 0 : 1; k < 1 + rest; k++) {
            f = &fl[(s + k + 1) & 1], c = f->c;
            const float loss = f->loss, gnorm = f->gnorm, spread = f->spread;
            const double e = now(), b0 = fmax(f->b, last), w = f->b - f->a;
            float top = 0;
            last = e;
            for (int i = 0; i < np1; i++) top = fmaxf(top, sqrtf(f->size[i]));
            if (!getenv("MCUDA_DRY") && (!isfinite(loss) || !isfinite(gnorm))) snprintf(lp, sizeof lp, "loss %g, gradient %g, block %d", (double)loss, (double)gnorm, c->b), die("not finite:", lp);
            fprintf(lf, "%lld\t%.5f\t%.0f\t%.0f\t%.5g\t%d\t%lld\t%lld\t%lld\t%.4g\t%.4g\t%.0f\t%.1f\t%.0f\t%.0f\t%.1f", (long long)f->s + 1, (double)loss, (e - b0) * 1e3, w * 1e3, (double)gnorm, c->b, (long long)c->at[0], (long long)c->at[1], (long long)c->at[2], (double)top, sqrt(fmax((double)spread, 0)), c->nk[0], c->nk[1], c->nk[2], c->nk[3], c->nk[4]);
            if (TWIN > 0) fprintf(lf, "\t%.4g\t%.5f\t%.5f", (double)f->tk, (double)f->tw[0], (double)f->tw[1]), tw[0] += (double)f->tw[0], tw[1] += (double)f->tw[1];
            fputc('\n', lf);
            still = spread < 1e-4f ? still + 1 : 0;
            if (still > 100) die("the net gives one value everywhere: 100 crops in a row", nullptr);
            if (top > 1e5f && !getenv("MCUDA_DRY")) die("a stage's maps have passed a size of 1e5: they run away", nullptr);
            avg += loss, n5++, wa += w, ms += e - b0;
            if ((f->s + 1) % 50 == 0 || f->s < 3) {
                const nt_mem_info i = nt_mem_last();
                fflush(lf), printf("step %lld loss %.4f, %.0f ms, waited %.0f ms; size %.3g, spread %.3g; arena %.1f GB, %d recomputed; a crop %.1f s of a core\n", (long long)f->s + 1, avg / n5, ms / n5 * 1e3, wa / n5 * 1e3, (double)top, sqrt(fmax((double)spread, 0)), (double)i.arena / 1e9, i.recompute, (double)MADE_US * 1e-6 / (double)MADE), fflush(stdout);
                if (TWIN > 0) printf("   twin: mean ink on the cells compared: teacher %.4f, net %.4f\n", tw[0] / n5, tw[1] / n5), tw[0] = tw[1] = 0;
                avg = n5 = wa = ms = 0;
                for (int j = 0; j < np1; j++) printf("%s%.3g", j ? " " : "   sizes: ", sqrt((double)f->size[j]));
                puts("");
            }
            pthread_mutex_lock(&LD.mu);
            c->ready = 0, LD.head++, pthread_cond_broadcast(&LD.cv);
            pthread_mutex_unlock(&LD.mu);
        }
        up = !rest;
        if (SH.n > 1 && ((s + 1) % SH.k == 0 || stop)) {
            share_mean(s + 1);
            if ((s + 1) % save == 0) printf("shared by %d: %.2f s a mean, the weights %.2g of their size apart before it\n", SH.n, SH.s * (double)SH.k / (double)save, SH.drift), SH.s = 0;
        }
        if (!SH.r && ((s + 1) % save == 0 || stop)) {
            if (nt_save_opt(tmp, &o) || rename(tmp, ck)) die("cannot write", ck);
            snprintf(lp, sizeof lp, "%s/saved", argv[3]);   /* (last.nwc's step, for one who copies it and must know which windows come next) */
            FILE *sf = fopen(lp, "w");
            if (!sf || fprintf(sf, "%lld\n", (long long)s + 1) < 0 || fclose(sf)) die("cannot write", lp);
        }
        if (!SH.r && vf && ((s + 1) % vevery == 0 || stop)) val_run(vf, argv[3], s + 1, av);
        if (stop) break;
    }
    fclose(lf);
    printf("first24: done, %.0f s\n", now() - t00);
    return 0;
}
