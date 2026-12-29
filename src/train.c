/* train: max's ink net on 3D ink targets, from raw crops of the volumes at exactly 9.6 um.

     train ITEMS.tsv OUTDIR [--p P (192)] [--steps N (20000)] [--lr LR (1e-3)] [--warmup N (500)] [--seed S (1)] [--workers W (8)]
           [--save N (1000)] [--score N (25)] [--target cons|mean|a|b (cons)] [--ema D (.999)] [--minutes M (0: no limit)]
           [--degrade FILE] [--degp P (.5)] [--clip C (0: off)] [--clipk K (0: off)] [--from CKPT] [--skip N (0)] [--cache GB (16)]
           [--val ITEMS.tsv] [--valevery N (2500)] [--valn M (16)] [--dry N]

   ITEMS.tsv (tabs; # comments): name, CT zarr (u8), teacher zarrs (A or A,B on the CT's grid: u8, 255 p(ink)), a coarse level of the CT or -
   (the CT itself), hold-out boxes or -, weight, um (the CT's voxel size), sources; then, optional: LABELS[,COARSE] or -, the labels' weight (1).
   Many volumes: the weights are the items' shares of the crops, whatever their sizes. A volume may stand in several items.
   LABELS: real labels as a zarr on the CT's grid, u8: 0 unknown, 1 blank, 255 ink, between them ink (v - 1) / 254; 2: blank by where it lies (in the air,
   inside the sheet), so that the scores can also set ink against the blank of the written face alone. Where they know a voxel they
   replace the teachers there, and it counts that many times a teacher's voxel in the BCE (in the dice every known voxel counts once). Teachers -: labels alone,
   all else unknown, which gives no loss; such an item's cells are those of which 1 / 200 or more is known, in COARSE (the labels' maximum over
   blocks whose side divides 128) if given.
   Instead of the coarse level @FILE: the crops' centres themselves (z y x a line, CT voxels), each moved by up to 40 voxels: for scans of which only some windows are at hand.
   Cells of 128^3 voxels of which 10% or more is papyrus (coarse CT > 56) make the list; an item is walked in a shuffled order that visits
   each of its cells once a pass, so the whole volume is covered and empty air is not. A crop is centred at random in its cell, in one of
   the 48 orientations, sampled once from the volume onto a 9.6 um grid (CT trilinear, teachers nearest). Hold-out boxes (lines z0 y0 x0 z1
   y1 x1, CT voxels): no crop comes within 2.5 mm of one, so that no voxel an inference crop could read beside it was trained on.
   The target is known where the CT is > 0. cons: the teachers' mean where they differ by less than .5, no loss elsewhere; mean: their mean
   everywhere; a, b: one teacher alone.
   --degrade (tools/degaug.py's file): with probability P a crop is made to look like a real 9.362 um scan, by mega's measured model at a random
   strength of each part: blur, intensity curve, noise with the measured spectrum. The targets stay. Only items of um > 9.5, which are
   2.4 um scans averaged down: a real 8 to 9.4 um scan is left as it is.
   The CT is standardised by the crop's voxels > 0, with a random gain and offset. Loss: BCE + dice over the known voxels. AdamW, warm-up
   then cosine. OUTDIR/last.nwc (weights, their running average, optimiser) every --save steps and at the end or after --minutes; a run
   goes on from it. OUTDIR/train.tsv: step, loss, ms a step, ms waited for data, pass, item, z, y, x, the gradient's norm before clipping; with --clip or --clipk also the norm after over before, and the cosine of the two (1).
   --aug A (0: off; 1): three crops of four are changed (src/aug.h), by A of: any rotation, size x or / 1.25, 1.1 more by axis, x or / 1.25 along the sheets' normal, a smooth bend; greys and detail towards
   another item's, blur or sharpening, a curve, slow drift, noise, volcomp's loss; blocks blanked, one side of a sheet made air (labels unknown there). The other quarter and --val: as without. Labels follow the
   scan: nearest, unknown where half of what a place lies between is. The places are those of a run without. The hold-out's reach grows with the crops'. No ink is painted or changed by itself.
   --flat N (0), --stop N (the last step): the learning rate stays at --lr to step N, then falls to --steps; the run ends after step --stop.
   --place W (off): labels alone: the loss is that of the written face, and W times the mean cross-entropy of the blank by place (label 2: air, inside the sheet).
   --net24 W,W,W,W,W,W/D,../U,..: the 2.4 um net of src/net24.h instead (widths, blocks down, blocks up by level, 4.8 to 154 um); the crop, resampled at 9.6 um as ever, is brought to 2.4 um on the card.
   --holes 1 (0): single zeros of a scan are dark papyrus or air, not "no scan", which only a cube of 5^3 zeros is (vctomo scans; not the 2.4 um boxes).
   --valfine 1 (0): the scored crops too are read from their items' 2.4 um scans, at placed cells alone (--net24; 1 GB of memory a crop at 256).
   --net W,W,W,W,W/D,D,D,D,D/U,U,U,U: the 9.6 um net in another size (net.h; the generalization bench, docs/ink3d.md). --seen 1 (0): --val may hold scans that are trained on: whoever made the lists has kept the places apart (tools/gen/pick.py).
   Trials of the same bench: --geo G, --grey G: --aug's strength for turning, stretching and bending, and for the greys, apart (--geo 0: the 48 orientations alone). --pose 1: the crop is laid so that the sheets' normal, found in the cube itself, runs along its first
   axis (--val too). --eq 1..4: one look for all scans from the cube itself (aug_eq; --val too). --inner N: labels in the middle N^3 of the crop alone, so that crops of two sizes are asked and scored on the same places. --smooth S: a target y is y (1 - S) + S / 2. --accum N: N crops a step.
   --groups 0: a norm group a channel. --fnoise S, --cdrop P, --gin P: net.h. --averages R,R..: more running averages, each step's share R / (step + R): about the last 1 / R of the run (--ema's own ramp is R = 99: D = .999 is reached at step 98,900 only); their scores in OUTDIR.e2, .e3 .. --eps E: Adam's. --looks 8: --val by the mean over eight mirror images. --vox 1: every scored voxel's value. --only 1: score --from's net and end. --valkeep FILE: the scored crops kept there for the next run.
   --hide F (0; a trial, needs --aug): in that share of the changed crops blocks over labelled ink are blanked and the labels kept, so that they must be told from what lies around. Look at the ink it then finds on blank faces.
   --fine F (0): that share of the crops of an item with a 2.4 um scan (ITEMS, field 11: ZARR/0[,PLACES]) is read from it at 2.4 um, in the 48 orientations; the rest come from the labels' scan, as at 8 to 9.4 um. F = 1: the cells with no place in PLACES are left out.
   --clip: the whole gradient is scaled down to that norm where it is longer; --clipk: also to K times the item's own running mean (over its last 200 crops or so,
   from its 50th on in this process), as the items' norms differ. --from: a new run from CKPT's averaged weights, without its optimiser; --skip: the
   crops start at number N of the seed's order, so that such a run goes on through the volume.
   --dry: no training: the first N crops as they would be trained on, OUTDIR/dry.tsv (number, item, z, y, x, shares of the crop's voxels: CT > 0, known, ink over
   .5 among the known, of the known: from labels) and, of the first 16, OUTDIR/crop-K.u8 (P^3 of CT, then P^3 of target).
   A crop that cannot be read (a damaged file) does not stop the run: OUTDIR/bad.tsv gets its number, item, z, y, x and what the reader says, file and all, and another cell of the same item takes its place, so the shares stay. The step lines
   give the count. It ends the run after all when eight cells running cannot be read, or more than 50 and 1 % of the crops. A file mended meanwhile is read again from then on. Files read at the start, and those of --val, must be good.
   --val: items never trained on (a held-out scroll), scored every N steps, at the end and, with --from, before the first, with the averaged weights on the same M crops each, upright, not degraded:
   OUTDIR/val.tsv: step, item, known voxels, ink share, AUC, AP, AUC and AP of the CT's brightness (its better direction), dice at .5; then AUC, AP and the CT's AUC
   of ink against the blank of the written face (labels of 1). The truth is
   the labels, or without them the teachers' mean at .5. Where an item's CT is also trained on,
   only cells in the training items' hold-out are taken; none there: refused.
   OUTDIR/score.tsv, every --score steps, on the step's crop before the net is trained on it (progressive: in the first pass the crop
   itself is unseen, its neighbours may not be): step, pass, then for each teacher at 0.5 and for both: ink share, AUC, AP of the net,
   AUC, AP of the CT's brightness (the better of its two directions), dice of the net at .5; 1 if the crop was degraded; the same six for the labels; the item. */
#include <pthread.h>
#include <stdio.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#include "net24.h"
#include "nt_data.h"
#include "crop.h"
#include "aug.h"

enum { CELL = 128, MAXI = 512, MAXH = 64, MID = 40 /* a given centre moves by this many voxels at most */ };
typedef struct { int32_t c[3]; float A[3][4]; } place;   /* a cell of the labels' scan: where its papyrus lies in the 2.4 um scan */
typedef struct { char name[64], path[1024]; nt_arr *ct, *co, *te[2], *la, *lc, *fi; place *fp; int64_t nf, fn[3]; double w, s, um, lw, gm; int64_t gk; int64_t n[3], nb, at; int32_t (*blk)[3]; int mid; int nh; int64_t h[MAXH][6]; } item;
static item IT[MAXI], VI[MAXI];
static int NI, NV;
static nt_arr *AR[7 * MAXI];
static int NAR;
static double WSUM, DGP = .5, AUG, FINE, HIDE;
static int64_t HID;
static int VALFINE, HOLES, SEEN;
/* trials of the generalization bench (docs/ink3d.md) */
static double GEO = -1, GREY = -1, SMOOTH;   /* --geo, --grey: --aug's strength for the places and the greys apart */
static int POSE, EQ, NACC = 1;
static int64_t INNER;   /* labels in the crop's middle cube of this side alone */
static look *LOOK;   /* --aug: each item's */
static int64_t P = 192;
static uint64_t SEED = 1;
static uint8_t LUT[256][256];   /* the teachers' two bytes -> 0 unknown, else ink (v - 1) / 254 */

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (double)t.tv_sec + (double)t.tv_nsec * 1e-9; }
static uint64_t rng(uint64_t *s)
{
    uint64_t z = (*s += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull, z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}
static double unif(uint64_t *s) { return (double)(rng(s) >> 11) * 0x1p-53; }
static _Noreturn void die(const char *m, const char *a) { fprintf(stderr, "train: %s %s\n", m, a ? a : ""); exit(1); }

static char *AP[6 * MAXI];   /* the arrays' paths */
static nt_arr *arr(const char *p)
{
    nt_arr *a = nt_arr_open(p);
    if (!a) die(nt_data_error(), p);
    if (NAR == 6 * MAXI) die("too many arrays", nullptr);
    AP[NAR] = strdup(p);
    return AR[NAR++] = a;
}
/* nt_arr_read; where it fails, WHY says which array and which of its chunks (z.y.x in the unit it decodes: a file's name, or a place within a shard) */
static _Thread_local char WHY[1400];
static int rd(nt_arr *a, const int64_t box[6], uint8_t *dst)
{
    if (!nt_arr_read(a, box, NT_D_U8, dst)) return 0;
    int64_t c[3], k[3], n[3], lo[3], hi[3];
    const char *p = "?";
    int w = snprintf(WHY, sizeof WHY, "%s", nt_data_error());
    for (int i = 0; i < NAR; i++) if (AR[i] == a) p = AP[i];
    w += snprintf(WHY + w, sizeof WHY - (size_t)w, " in %.1000s, chunk", p);
    nt_arr_chunks(a, c), nt_arr_shape(a, n);
    for (int i = 0; i < 3; i++) lo[i] = (box[i] < 0 ? 0 : box[i]) / c[i], hi[i] = (box[i] + box[3 + i] > n[i] ? n[i] : box[i] + box[3 + i]);
    for (k[0] = lo[0]; k[0] * c[0] < hi[0]; k[0]++)
        for (k[1] = lo[1]; k[1] * c[1] < hi[1]; k[1]++)
            for (k[2] = lo[2]; k[2] * c[2] < hi[2]; k[2]++) {
                uint8_t u;
                if (w < 1200 && nt_arr_read(a, (int64_t[]){k[0] * c[0], k[1] * c[1], k[2] * c[2], 1, 1, 1}, NT_D_U8, &u))
                    w += snprintf(WHY + w, sizeof WHY - (size_t)w, " %lld.%lld.%lld", (long long)k[0], (long long)k[1], (long long)k[2]);
            }
    return -1;
}
/* the reach of a crop centred in the cell at b (any orientation), grown by 2.5 mm, against the hold-out boxes */
static int held(const item *it, const int32_t b[3])
{
    const double r = .5 * it->s * (double)P * (AUG > 0 ? 2.2 : 1) + 2500 / it->um + 2;
    for (int k = 0; k < it->nh; k++) {
        int in = 1;
        for (int a = 0; a < 3; a++) in &= (double)b[a] - r < (double)it->h[k][3 + a] && (double)b[a] + CELL + r > (double)it->h[k][a];
        if (in) return 1;
    }
    return 0;
}
static int place_cmp(const void *a, const void *b) { const int32_t *p = a, *q = b; for (int k = 0; k < 3; k++) if (p[k] != q[k]) return p[k] < q[k] ? -1 : 1; return 0; }
static const place *placed(const item *it, const int32_t at[3])   /* a voxel's cell in the item's table */
{
    const int32_t k[3] = {at[0] / CELL, at[1] / CELL, at[2] / CELL};
    return bsearch(k, it->fp, (size_t)it->nf, sizeof *it->fp, place_cmp);
}
static void *scan(void *v)
{
    item *it = v;
    if (it->mid) {   /* given centres: those clear of the hold-out */
        int64_t n = 0;
        for (int64_t i = 0; i < it->nb; i++) if (!held(it, it->blk[i])) memmove(it->blk[n++], it->blk[i], sizeof *it->blk);
        fprintf(stderr, "train: %s: %lld centres, %lld more held out\n", it->name, (long long)n, (long long)(it->nb - n)), it->nb = n;
        return nullptr;
    }
    int64_t m[3];
    const int lab = !it->te[0];   /* (labels alone: the cells that hold some) */
    nt_arr *src = lab ? it->lc : it->co;
    nt_arr_shape(src, m);
    const int64_t f = (it->n[0] + m[0] / 2) / m[0], c = CELL / f, ny = (it->n[1] + CELL - 1) / CELL, nx = (it->n[2] + CELL - 1) / CELL;
    if (f < 1 || CELL % f) die("the coarse level's factor must divide 128:", it->name);
    uint8_t *u = malloc((size_t)(c * ny * c * nx * c));
    int64_t cap = 0, nheld = 0;
    for (int64_t z = 0; z * CELL < it->n[0]; z++) {
        if (rd(src, (int64_t[]){z * c, 0, 0, c, ny * c, nx * c}, u)) die(WHY, it->name);
        for (int64_t y = 0; y < ny; y++)
            for (int64_t x = 0; x < nx; x++) {
                int64_t k = 0;
                for (int64_t a = 0; a < c; a++)
                    for (int64_t b = 0; b < c; b++)
                        for (int64_t d = 0; d < c; d++) k += u[((a * ny * c) + y * c + b) * nx * c + x * c + d] > (lab ? 0 : 56);
                if (k * (lab ? 200 : 10) < c * c * c) continue;
                const int32_t b[3] = {(int32_t)(z * CELL), (int32_t)(y * CELL), (int32_t)(x * CELL)};
                if (held(it, b)) { nheld++; continue; }
                if ((FINE >= 1 || (VALFINE && it >= VI && it < VI + MAXI)) && it->fp && !placed(it, b)) continue;
                if (it->nb == cap) it->blk = realloc(it->blk, sizeof *it->blk * (size_t)(cap = cap ? 2 * cap : 1024));
                memcpy(it->blk[it->nb++], b, sizeof b);
            }
    }
    free(u);
    fprintf(stderr, "train: %s: %lld cells, %lld more held out\n", it->name, (long long)it->nb, (long long)nheld);
    return nullptr;
}
/* the item's 2.4 um scan: ZARR/0 (the labels' scan is its level 2) or ZARR/0,TABLE (tools/fineplace.py: z y x of a cell of 128, then the 3 x 4 matrix from the labels' scan's voxels to its own, z y x) */
static void fine_open(item *it, char *s)
{
    char *t = strchr(s, ',');
    if (t) *t++ = 0;
    it->fi = arr(s), nt_arr_shape(it->fi, it->fn);
    if (!t) { for (int k = 0; k < 3; k++) if ((it->fn[k] + 3) / 4 != it->n[k]) die("the 2.4 um scan is not the labels' own at level 0:", it->name); return; }
    FILE *f = fopen(t, "r");
    if (!f) die("cannot read", t);
    char l[1024];
    int64_t cap = 0;
    while (fgets(l, sizeof l, f)) {
        if (l[0] == '#' || l[0] == '\n') continue;
        if (it->nf == cap) it->fp = realloc(it->fp, sizeof *it->fp * (size_t)(cap = cap ? 2 * cap : 1024));
        place *p = &it->fp[it->nf++];
        char *e = l;
        for (int k = 0; k < 15; k++) { char *b = e; const double v = strtod(b, &e); if (b == e) die("a place wants 15 numbers:", t); if (k < 3) p->c[k] = (int32_t)v; else p->A[(k - 3) / 4][(k - 3) % 4] = (float)v; }
    }
    fclose(f), qsort(it->fp, (size_t)it->nf, sizeof *it->fp, place_cmp);
    fprintf(stderr, "train: %s: %lld cells placed in %s\n", it->name, (long long)it->nf, s);
}
static int items_open(const char *path, item *I)   /* the items of a file into I, with their cells; how many */
{
    int n = 0;
    FILE *f = fopen(path, "r");
    if (!f) die("cannot read", path);
    char l[4096];
    while (fgets(l, sizeof l, f)) {
        if (l[0] == '#' || l[0] == '\n') continue;
        char *c[11], *q = l;
        l[strcspn(l, "\r\n")] = 0;
        for (int i = 0; i < 11; i++) if (!(c[i] = strsep(&q, "\t")) && i < 8) die("ITEMS: 8 to 11 fields a line, not", l);
        if (n == MAXI) die("too many items", nullptr);
        item *it = &I[n++];
        snprintf(it->name, sizeof it->name, "%s", c[0]);
        snprintf(it->path, sizeof it->path, "%s", c[1]);
        char *b = strchr(c[2], ',');
        if (b) *b++ = 0;
        if (c[8] && strcmp(c[8], "-")) {
            char *d = strchr(c[8], ',');
            if (d) *d++ = 0;
            it->la = arr(c[8]), it->lc = d ? arr(d) : it->la;
        }
        it->lw = c[9] ? atof(c[9]) : 1;
        if (!(it->lw > 0)) die("the labels' weight must be over 0:", it->name);
        it->ct = arr(c[1]), it->te[0] = strcmp(c[2], "-") ? arr(c[2]) : nullptr, it->te[1] = b ? arr(b) : nullptr, it->co = strcmp(c[3], "-") && *c[3] != '@' ? arr(c[3]) : it->ct;
        it->w = atof(c[5]), it->um = atof(c[6]), it->s = UM / it->um;
        if (!(it->s > .5 && it->s < 2)) die("voxel size not near 9.6 um:", it->name);
        if (!it->te[0] && !it->la) die("neither teachers nor labels:", it->name);
        nt_arr_shape(it->ct, it->n);
        if (c[10] && strcmp(c[10], "-")) fine_open(it, c[10]);
        if (*c[3] == '@') {
            FILE *h = fopen(c[3] + 1, "r");
            char s[512];
            int32_t b[3];
            if (!h) die("cannot read the centres", c[3] + 1);
            for (it->mid = 1; fgets(s, sizeof s, h); memcpy(it->blk[it->nb++], b, sizeof b)) {
                if (sscanf(s, "%d %d %d", b, b + 1, b + 2) != 3) die("a centre is z y x, not", s);
                if (!(it->nb & (it->nb - 1))) it->blk = realloc(it->blk, sizeof *it->blk * (size_t)(it->nb ? 2 * it->nb : 1));
            }
            fclose(h);
        }
        for (int k = 0; k < 3; k++) {
            int64_t m[3];
            nt_arr *t = k < 2 ? it->te[k] : it->la;
            if (!t) continue;
            nt_arr_shape(t, m);
            if (memcmp(m, it->n, sizeof m)) die("CT and target differ in shape:", it->name);
        }
        if (strcmp(c[4], "-")) {
            FILE *h = fopen(c[4], "r");
            if (!h) die("cannot read the hold-out boxes", c[4]);
            char s[512];
            while (fgets(s, sizeof s, h)) {
                if (s[0] == '#' || s[0] == '\n') continue;
                long long v[6];
                if (it->nh == MAXH || sscanf(s, "%lld %lld %lld %lld %lld %lld", v, v + 1, v + 2, v + 3, v + 4, v + 5) != 6) die("hold-out box:", s);
                for (int k = 0; k < 6; k++) it->h[it->nh][k] = v[k];
                it->nh++;
            }
            fclose(h);
            if (!it->nh) die("no hold-out box in", c[4]);
        }
    }
    fclose(f);
    pthread_t t[MAXI];
    for (int i = 0; i < n; i++) pthread_create(&t[i], nullptr, scan, &I[i]);
    for (int i = 0; i < n; i++) pthread_join(t[i], nullptr);
    return n;
}

/* ---- one crop, a function of the seed and its number alone ---- */
typedef struct { uint8_t *ct, *ta, *tb, *tg, *la, *fi; float gain, off, lw; int item, ready, deg; int64_t pass; int32_t b[3]; } crop;
/* i's place in the shuffled order of n: a Feistel walk, a bijection of [0, n) for each key */
static uint64_t shuffled(uint64_t i, uint64_t n, uint64_t key)
{
    int h = 1;
    while (1ull << 2 * h < n) h++;
    const uint64_t m = (1ull << h) - 1;
    do {
        uint64_t l = i >> h, r = i & m;
        for (int k = 0; k < 4; k++) {
            uint64_t s = key ^ (r << 8 | (uint64_t)k);
            const uint64_t t = l ^ (rng(&s) & m);
            l = r, r = t;
        }
        i = l << h | r;
    } while (i >= n);
    return i;
}
enum { NZ = 192 };
static struct { float curve[256], sd[256]; int8_t w[NZ][NZ][NZ]; } *DG;
static double PLACE = -1;
/* blur along the axis of stride st, u8 in 1/64 steps held in u16 */
static void blur1(uint16_t *v, int64_t st, double sg)
{
    float w[4], l[256 + 6];
    double t = 0;
    for (int k = 0; k < 4; k++) w[k] = (float)exp(-.5 * k * k / (sg * sg)), t += (k ? 2 : 1) * (double)w[k];
    for (int k = 0; k < 4; k++) w[k] /= (float)t;
    const int64_t s1 = st == 1 ? P : 1, s2 = st == P * P ? P : P * P;
    for (int64_t a = 0; a < P; a++)
        for (int64_t b = 0; b < P; b++) {
            uint16_t *q = v + a * s1 + b * s2;
            for (int64_t i = 0; i < P + 6; i++) l[i] = q[(i < 3 ? 0 : i > P + 2 ? P - 1 : i - 3) * st];
            for (int64_t i = 0; i < P; i++) {
                const float *c = l + i + 3;
                q[i * st] = (uint16_t)(w[0] * c[0] + w[1] * (c[-1] + c[1]) + w[2] * (c[-2] + c[2]) + w[3] * (c[-3] + c[3]) + .5f);
            }
        }
}
static void degrade(uint8_t *ct, int64_t hist[256], uint64_t *r)
{
    const int64_t Q = P * P * P;
    uint16_t *v = malloc(sizeof *v * (size_t)Q);
    const double sg = .3 + .7 * unif(r);
    const float cv = (float)unif(r), ns = (float)(.3 + .9 * unif(r)) / 32;
    const int oz = (int)(rng(r) % NZ), oy = (int)(rng(r) % NZ), ox = (int)(rng(r) % NZ);
    for (int64_t i = 0; i < Q; i++) v[i] = (uint16_t)(ct[i] * 64);
    blur1(v, 1, sg), blur1(v, P, sg), blur1(v, P * P, sg);
    memset(hist, 0, 256 * sizeof *hist);
    for (int64_t z = 0, i = 0; z < P; z++)
        for (int64_t y = 0; y < P; y++) {
            const int8_t *w = DG->w[(z + oz) % NZ][(y + oy) % NZ];
            for (int64_t x = 0; x < P; x++, i++) {
                if (ct[i]) {
                    const float u = (float)v[i] / 64;
                    const int k = (int)u;
                    const float g = u + cv * (DG->curve[k] - (float)k) + ns * DG->sd[k] * (float)w[(x + ox) % NZ];
                    ct[i] = (uint8_t)(g < 1 ? 1 : g > 255 ? 255 : g + .5f);
                }
                hist[ct[i]]++;
            }
        }
    free(v);
}
static void crop_alloc(crop *c)
{
    const size_t Q = (size_t)(P * P * P);
    c->ct = malloc(Q), c->tg = malloc(Q), c->ta = calloc(1, Q), c->tb = calloc(1, Q), c->la = calloc(1, Q), c->fi = nullptr;
}
/* c from item it, its low corner at o (moved inside the volume where that is large enough); r: null for a crop as it is, not degraded, its gain and offset exact. -1: it cannot be read (nt_data_error) */
static _Atomic int64_t CUTS[4], REDRAWN;   /* --aug: changed crops with nothing taken away, blocks, air, both; crops drawn again since no known voxel was left */
/* the crop's CT at 2.4 um from the item's 2.4 um scan, on the places of w; where the crop was changed (kn not 1) the coarse crop's greys. A few at a time: the boxes are of 1 to 3 GB */
static struct { pthread_mutex_t mu; pthread_cond_t cv; int free; } FS = {PTHREAD_MUTEX_INITIALIZER, PTHREAD_COND_INITIALIZER, 8};
static int64_t FINES, FINENOT;
static int crop_fine(const item *it, const warp *w, const uint8_t *kn, crop *c)
{
    double A[3][4] = {{4, 0, 0, 1.5}, {0, 4, 0, 1.5}, {0, 0, 4, 1.5}};
    if (it->fp) {
        const place *p = placed(it, (int32_t[]){(int32_t)w->c[0], (int32_t)w->c[1], (int32_t)w->c[2]});
        if (!p) return 0;
        for (int i = 0; i < 3; i++) for (int j = 0; j < 4; j++) A[i][j] = (double)p->A[i][j];
    }
    const int64_t F = 4 * P;
    warp v = aug_onto(w, A, 4);
    int64_t lo[3], m[3];
    const int64_t n = aug_box(&v, F, it->fn, lo, m);
    int ok = n < 3ll << 30;
    if (ok) {
        pthread_mutex_lock(&FS.mu);
        while (!FS.free) pthread_cond_wait(&FS.cv, &FS.mu);
        FS.free--, pthread_mutex_unlock(&FS.mu);
        uint8_t *b = aug_big((size_t)n + 8);
        ok = !rd(it->fi, (int64_t[]){lo[0], lo[1], lo[2], m[0], m[1], m[2]}, b);
        if (ok) c->fi = aug_big((size_t)(F * F * F)), aug_warp_ct(&v, b, lo, m, F, c->fi);
        free(b), pthread_mutex_lock(&FS.mu), FS.free++, pthread_cond_signal(&FS.cv), pthread_mutex_unlock(&FS.mu);
    }
    free(v.u);
    if (ok && kn) for (int64_t z = 0, i = 0; z < F; z++) for (int64_t y = 0; y < F; y++) for (int64_t x = 0; x < F; x++, i++) { const int64_t j = (z / 4 * P + y / 4) * P + x / 4; if (kn[j] != 1) c->fi[i] = c->ct[j]; }
    return ok;
}
static int crop_fill(const item *it, double o[3], const int pm[3], int fl, uint64_t *r, crop *c)
{
    int try = 0;
    double mu, sd;
    int64_t lo[3], m[3], hist[256];
    for (int a = 0; a < 3; a++) {
        const double e = it->s * (double)(P - 1);
        if (o[a] > (double)it->n[a] - 2 - e) o[a] = (double)it->n[a] - 2 - e;
        if (o[a] < 0) o[a] = 0;
    }
again:;
    const int64_t V = crop_box(o, it->s, P, it->n, lo, m), box[6] = {lo[0], lo[1], lo[2], m[0], m[1], m[2]}, Q = P * P * P;
    uint8_t *ct = malloc((size_t)V), *t = malloc((size_t)V), *to[3] = {c->ta, c->tb, c->la};
    if (rd(it->ct, box, ct)) return free(ct), free(t), -1;
    if (HOLES) (void)crop_holes(ct, m);
    uint64_t q = r ? (*r ^ 0x6a09e667f3bcc909ull) + (uint64_t)try * 0x3c6ef372fe94f82bull : 0;
    const int aug = r && AUG > 0 && try < 4 && (aug_u(&q) < .75 || try), warped = aug || POSE;
    uint8_t *kn = nullptr;
    uint64_t fq = q ^ 0xbb67ae8584caa73bull;
    const int fine = it->fi && (r ? FINE > 0 && aug_u(&fq) < FINE : VALFINE);
    free(c->fi), c->fi = nullptr;
    if (warped) {   /* (the normal from the crop as it would be; then the box the changed crop needs) */
        warp w;
        double ce[3], n[3];
        uint8_t *tg[3] = {};
        nt_arr *const a[3] = {it->te[0], it->te[1], it->la};
        for (int k = 0; k < 3; k++) ce[k] = o[k] + .5 * it->s * (double)(P - 1);
        const int ok = aug_normal(ct, m, (int64_t[]){m[0] / 2, m[1] / 2, m[2] / 2}, (int64_t)(.4 * it->s * (double)P), 3, n);
        if (aug) aug_plan(&w, GEO < 0 ? AUG : GEO, it->s, ce, pm, fl, ok ? n : nullptr, P, !fine && GEO != 0, &q);
        else {   /* (as it is, but laid) */
            w = (warp){.g = 1};
            for (int k = 0; k < 3; k++) w.c[k] = ce[k], w.M[k][pm[k]] = fl >> k & 1 ? -it->s : it->s;
        }
        if (POSE && ok) aug_pose(&w, it->s, n, r ? &q : nullptr);
        const size_t W = (size_t)aug_box(&w, P, it->n, lo, m);
        const int64_t b[6] = {lo[0], lo[1], lo[2], m[0], m[1], m[2]};
        ct = realloc(ct, W);
        int bad = rd(it->ct, b, ct);
        if (HOLES && !bad) (void)crop_holes(ct, m);
        for (int e = 0; e < 3 && !bad; e++) if (a[e]) tg[e] = malloc(W), bad = rd(a[e], b, tg[e]);
        if (!bad) aug_warp(&w, ct, (const uint8_t *const *)tg, lo, m, P, c->ct, to), kn = memset(malloc((size_t)Q), 1, (size_t)Q);
        if (!bad && aug) CUTS[aug_cut(AUG, c->ct, kn, it->la ? c->la : nullptr, P, &q)]++;
        if (!bad && aug && HIDE > 0 && it->la) { uint64_t h = q ^ 0x3c6ef372fe94f82bull; if (aug_u(&h) < HIDE) __atomic_fetch_add(&HID, aug_hide(c->ct, kn, c->la, P, &h), __ATOMIC_RELAXED); }
        for (int e = 0; e < 3; e++) { free(tg[e]); if (!a[e]) memset(to[e], 0, (size_t)Q); }
        if (!it->te[1]) memcpy(c->tb, c->ta, (size_t)Q);
        if (!bad && fine) (void)crop_fine(it, &w, kn, c);
        free(w.u);
        if (bad) return free(ct), free(t), -1;
        memset(hist, 0, sizeof hist);
        for (int64_t v = 0; v < Q; v++) hist[c->ct[v]]++;
    }
    for (int e = 0; e < 3 && !warped; e++) {
        nt_arr *a = e < 2 ? it->te[e] : it->la;
        if (!a) {
            if (e == 1) memcpy(c->tb, c->ta, (size_t)Q);
            else memset(to[e], 0, (size_t)Q);
            continue;
        }
        if (rd(a, box, t)) return free(ct), free(t), -1;
        crop_resample(ct, t, lo, m, o, it->s, pm, fl, P, c->ct, to[e], hist);
    }
    if (fine && !warped) {   /* (the places crop_resample used, as a warp) */
        warp w = {.g = 1};
        for (int a = 0; a < 3; a++) w.c[a] = o[a] + .5 * it->s * (double)(P - 1), w.M[a][pm[a]] = fl >> a & 1 ? -it->s : it->s;
        (void)crop_fine(it, &w, nullptr, c);
    }
    if (fine) __atomic_fetch_add(c->fi ? &FINES : &FINENOT, 1, __ATOMIC_RELAXED);
    const int te = it->te[0] != nullptr;
    if (INNER && INNER < P) for (int64_t z = 0, v = 0; z < P; z++) for (int64_t y = 0; y < P; y++) for (int64_t x = 0; x < P; x++, v++) {
        const int64_t a = (P - INNER) / 2, b = a + INNER;
        if (z < a || z >= b || y < a || y >= b || x < a || x >= b) c->la[v] = 0;
    }
    for (int64_t v = 0; v < Q; v++) {
        if (!c->ct[v] || (kn && !kn[v])) c->la[v] = 0;
        c->tg[v] = c->la[v] ? c->la[v] : te && c->ct[v] && !(kn && !kn[v]) ? LUT[c->ta[v]][c->tb[v]] : 0;
    }
    free(kn);
    if (aug) {
        int64_t v = 0;
        while (v < Q && !c->tg[v]) v++;
        if (v == Q) { REDRAWN++, try++, free(ct), free(t); goto again; }
    }
    c->lw = (float)it->lw;
    if ((c->deg = !c->fi && r && DG && unif(r) < DGP && it->um > 9.5)) degrade(c->ct, hist, r);
    if (aug && !c->fi) {
        const int o = (int)(rng(&q) % (uint64_t)NI);
        aug_grey(GREY < 0 ? AUG : GREY, c->ct, P, LOOK && IT + o != it ? &LOOK[o] : nullptr, DG ? DG->w[0][0] : nullptr, NZ, DG ? DG->sd : nullptr, it->um < 9.5, &q);
        memset(hist, 0, sizeof hist);
        for (int64_t v = 0; v < Q; v++) hist[c->ct[v]]++;
    }
    if (EQ) {
        aug_eq(EQ, c->ct, P), memset(hist, 0, sizeof hist);
        for (int64_t v = 0; v < Q; v++) hist[c->ct[v]]++;
    }
    crop_stats(hist, &mu, &sd);
    double g = r ? .8 + .4 * unif(r) : 1, d = r ? .2 * (unif(r) - .5) : 0;
    if (aug) g = pow(1.5, AUG * aug_pm(&q)), d = .3 * AUG * aug_pm(&q);
    c->gain = (float)(g / sd), c->off = (float)(d - g * mu / sd);
    return free(ct), free(t), 0;
}
static uint64_t SKIP;
static struct { pthread_mutex_t mu; FILE *f; char path[1100]; _Atomic int64_t n; uint64_t from; } BAD = {.mu = PTHREAD_MUTEX_INITIALIZER};
static void bad_crop(uint64_t i, const item *it, const int32_t b[3])
{
    pthread_mutex_lock(&BAD.mu);
    const int64_t n = ++BAD.n;
    if (!BAD.f && !(BAD.f = fopen(BAD.path, "a"))) die("cannot write", BAD.path);
    fprintf(BAD.f, "%llu\t%s\t%d\t%d\t%d\t%s\n", (unsigned long long)i, it->name, b[0], b[1], b[2], WHY), fflush(BAD.f);
    if (n <= 10 || n % 100 == 0) fprintf(stderr, "train: %lld skipped so far: item %s at %d %d %d: %s\n", (long long)n, it->name, b[0], b[1], b[2], WHY);
    if (n > 50 && (uint64_t)n * 100 > i - SKIP - BAD.from) die("more than 1 % of the crops cannot be read, see", BAD.path);
    pthread_mutex_unlock(&BAD.mu);
}
/* the try-th choice of a cell for crop i; -1: it cannot be read */
static int crop_try(uint64_t i, int try, crop *c)
{
    uint64_t r = SEED * 0x2545f4914f6cdd1dull ^ i * 0x9e3779b97f4a7c15ull ^ (uint64_t)try << 56;
    /* the item: by weight, low-discrepancy, so that crop number / share counts its crops */
    int k = 0;
    uint64_t j = i;
    if (NI > 1) {
        double u = fmod((double)i * .6180339887498949, 1) * WSUM;
        while (k < NI - 1 && ((u -= IT[k].w) >= 0 || IT[k].w <= 0)) k++;
        while (IT[k].w <= 0) k--;   /* (rounding at the end of the list) */
        j = (uint64_t)((double)i * IT[k].w / WSUM);
    }
    const item *it = &IT[k];
    c->pass = (int64_t)(j / (uint64_t)it->nb), c->item = k;
    const int32_t *b = it->blk[shuffled((j + (uint64_t)try * (uint64_t)(it->nb / 9 + 1)) % (uint64_t)it->nb, (uint64_t)it->nb, SEED * 1000003 + (uint64_t)c->pass * 7919 + (uint64_t)k)];
    memcpy(c->b, b, sizeof c->b);
    static const int perm[6][3] = {{0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}};
    const int *pm = perm[rng(&r) % 6], fl = (int)(rng(&r) & 7);
    double o[3], ce[3];
    for (int a = 0; a < 3; a++) ce[a] = CELL * unif(&r);
    if (it->mid) for (int a = 0; a < 3; a++) ce[a] = (double)MID * (2 * unif(&r) - 1);
    else if (!it->te[0]) {   /* labels alone: some labelled voxel of the cell within a quarter crop of the centre, which stays in the cell */
        int64_t m[3], n = 0;
        nt_arr_shape(it->lc, m);
        const int64_t f = (it->n[0] + m[0] / 2) / m[0], c3 = CELL / f;
        uint8_t *u = malloc((size_t)(c3 * c3 * c3));
        if (rd(it->lc, (int64_t[]){b[0] / f, b[1] / f, b[2] / f, c3, c3, c3}, u)) return free(u), bad_crop(i, it, b), -1;
        for (int64_t v = 0; v < c3 * c3 * c3; v++) n += u[v] > 0;
        int64_t w = n ? (int64_t)(rng(&r) % (uint64_t)n) : 0, v = 0;
        while (n && (!u[v] || w--)) v++;
        const int64_t at[3] = {v / (c3 * c3), v / c3 % c3, v % c3};
        for (int a = 0; a < 3; a++) ce[a] = fmin(fmax((double)f * ((double)at[a] + .5) + .5 * it->s * (double)(INNER ? INNER : P) * (unif(&r) - .5), 0), CELL);
        free(u);
    }
    for (int a = 0; a < 3; a++) o[a] = b[a] + ce[a] - .5 * it->s * (double)(P - 1);
    return crop_fill(it, o, pm, fl, &r, c) ? bad_crop(i, it, b), -1 : 0;
}
static void crop_make(uint64_t i, crop *c)
{
    for (int k = 0; crop_try(i, k, c); k++) if (k == 7) die("eight cells running cannot be read, item", IT[c->item].name);
}

/* ---- crops made ahead, taken in order ---- */
static struct { pthread_mutex_t mu; pthread_cond_t cv; crop *c; uint64_t cap, head, next; } LD = {PTHREAD_MUTEX_INITIALIZER, PTHREAD_COND_INITIALIZER};
static void *worker(void *)
{
    for (;;) {
        pthread_mutex_lock(&LD.mu);
        while (LD.next >= LD.head + LD.cap) pthread_cond_wait(&LD.cv, &LD.mu);
        const uint64_t i = LD.next++;
        pthread_mutex_unlock(&LD.mu);
        crop_make(i + SKIP, &LD.c[i % LD.cap]);
        pthread_mutex_lock(&LD.mu);
        LD.c[i % LD.cap].ready = 1;
        pthread_cond_broadcast(&LD.cv);
        pthread_mutex_unlock(&LD.mu);
    }
}

/* AUC and AP from the counts of the positives and negatives by score (256 bins, ascending; ties count half) */
static void auc_ap(int64_t n[2][256], int rev, double *auc, double *ap)
{
    double tp = 0, fp = 0, p = 0, q = 0;
    for (int i = 0; i < 256; i++) q += (double)n[0][i], p += (double)n[1][i];
    *auc = *ap = 0;
    if (p == 0 || q == 0) { *auc = NAN, *ap = NAN; return; }
    for (int i = 255; i >= 0; i--) {
        const int b = rev ? 255 - i : i;
        const double x = (double)n[1][b], y = (double)n[0][b];
        *auc += y * (tp + .5 * x), tp += x, fp += y;
        if (x > 0) *ap += x / p * tp / (tp + fp);
    }
    *auc /= p * q;
}
typedef struct { int64_t h[2][2][256]; } tally;   /* net, CT; no ink, ink; by value */
static void put6(FILE *f, tally *H)
{
    double u, a, cu, ca, ru, ra;
    int64_t p = 0, q = 0, tp = 0, pp = 0;
    auc_ap(H->h[0], 0, &u, &a), auc_ap(H->h[1], 0, &cu, &ca), auc_ap(H->h[1], 1, &ru, &ra);
    for (int i = 0; i < 256; i++) p += H->h[0][1][i], q += H->h[0][0][i], tp += i > 127 ? H->h[0][1][i] : 0, pp += i > 127 ? H->h[0][0][i] + H->h[0][1][i] : 0;
    fprintf(f, "\t%.4f\t%.4f\t%.4f\t%.4f\t%.4f\t%.4f", p + q ? (double)p / (double)(p + q) : 0, u, a, fmax(cu, ru), fmax(ca, ra), 2 * (double)tp / (double)(p + pp + 1));
}
static int byte(float lg) { return (int)(255 / (1 + expf(-lg)) + .5f); }
static void score(FILE *f, int64_t step, const crop *c, const float *lg)
{
    static tally H[4];   /* teacher a, b, both; the labels */
    memset(H, 0, sizeof H);
    const int te = IT[c->item].te[0] != nullptr;
    for (int64_t v = 0; v < P * P * P; v++) {
        if (!c->ct[v]) continue;
        const int g = byte(lg[v]), a = c->ta[v] > 127, b = c->tb[v] > 127, u = c->ct[v];
        if (te) {
            H[0].h[0][a][g]++, H[0].h[1][a][u]++, H[1].h[0][b][g]++, H[1].h[1][b][u]++;
            if (a == b) H[2].h[0][a][g]++, H[2].h[1][a][u]++;
        }
        if (c->la[v]) H[3].h[0][c->la[v] > 127][g]++, H[3].h[1][c->la[v] > 127][u]++;
    }
    fprintf(f, "%lld\t%lld", (long long)step, (long long)c->pass);
    for (int t = 0; t < 3; t++) put6(f, &H[t]);
    fprintf(f, "\t%d", c->deg), put6(f, &H[3]), fprintf(f, "\t%s\n", IT[c->item].name), fflush(f);
}
/* ---- items never trained on: the same crops each time, the averaged weights ---- */
static crop *VC;
static int VN;
static const char *VALKEEP;   /* --valkeep FILE: the scored crops, written once, read by the runs after (the lists and the options that make a crop must be the same) */
static void *val_fill(void *v)
{
    _Atomic int *next = v;
    for (int i; (i = (*next)++) < VN;) {
        crop *c = &VC[i];
        const item *it = &VI[c->item];
        double o[3];
        for (int a = 0; a < 3; a++) o[a] = c->b[a] + .5 * CELL - .5 * it->s * (double)(P - 1);   /* (the cell's middle) */
        crop_alloc(c);
        if (crop_fill(it, o, (int[]){0, 1, 2}, 0, nullptr, c)) die(WHY, it->name);
        free(c->tb), free(c->tg), c->tb = c->tg = nullptr;
        if (!it->la) for (int64_t k = 0; k < P * P * P; k++) c->la[k] = c->ct[k] ? c->ta[k] > 127 ? 255 : 1 : 0;
        free(c->ta), c->ta = nullptr;
    }
    return nullptr;
}
static void val_open(const char *path, int each)
{
    NV = items_open(path, VI);
    VC = calloc((size_t)(NV * each), sizeof *VC);
    for (int i = 0; i < NV; i++) {
        const item *it = &VI[i];
        if (!it->nb) die("--val: no cell in", it->name);
        const int n0 = VN;
        for (int64_t k = 0; k < it->nb && VN < n0 + each; k++) {
            const int32_t *b = it->blk[shuffled((uint64_t)k, (uint64_t)it->nb, 0x5ca1ab1e + (uint64_t)i)];
            int seen = 0;
            for (int t = 0; t < NI && !SEEN; t++) seen |= IT[t].w > 0 && !strcmp(IT[t].path, it->path) && !held(&IT[t], b);
            if (seen) continue;
            crop *c = &VC[VN++];
            c->item = i, memcpy(c->b, b, sizeof c->b);
        }
        if (VN == n0) die("--val: trained on everywhere, no cell in the training items' hold-out:", it->name);
    }
    FILE *f = VALKEEP ? fopen(VALKEEP, "rb") : nullptr;
    const int64_t Q = P * P * P, hd[5] = {0x7661, P, VN, POSE * 16 + EQ, INNER};
    if (f) {   /* (the same crops, made before) */
        int64_t h[5];
        int bad = fread(h, sizeof h, 1, f) != 1 || memcmp(h, hd, sizeof h);
        for (int i = 0; i < VN && !bad; i++) {
            crop *c = &VC[i];
            int32_t b[4];
            crop_alloc(c), free(c->ta), free(c->tb), free(c->tg), c->ta = c->tb = c->tg = nullptr;
            bad = fread(b, sizeof b, 1, f) != 1 || memcmp(b, c->b, sizeof c->b) || b[3] != c->item || fread(&c->gain, 4, 1, f) != 1 || fread(&c->off, 4, 1, f) != 1 || fread(c->ct, 1, (size_t)Q, f) != (size_t)Q || fread(c->la, 1, (size_t)Q, f) != (size_t)Q;
        }
        fclose(f);
        if (bad) die("--valkeep: other crops, or a broken file:", VALKEEP);
        fprintf(stderr, "train: %d items to score, %d crops from %s\n", NV, VN, VALKEEP);
        return;
    }
    pthread_t t[8];
    _Atomic int next = 0;
    for (int i = 0; i < 8; i++) pthread_create(&t[i], nullptr, val_fill, &next);
    for (int i = 0; i < 8; i++) pthread_join(t[i], nullptr);
    char tmp[1100];
    if (VALKEEP && snprintf(tmp, sizeof tmp, "%s.%d", VALKEEP, (int)getpid()) && (f = fopen(tmp, "wb"))) {
        int bad = fwrite(hd, sizeof hd, 1, f) != 1;
        for (int i = 0; i < VN; i++) {
            const crop *c = &VC[i];
            const int32_t b[4] = {c->b[0], c->b[1], c->b[2], c->item};
            bad |= fwrite(b, sizeof b, 1, f) != 1 || fwrite(&c->gain, 4, 1, f) != 1 || fwrite(&c->off, 4, 1, f) != 1 || fwrite(c->ct, 1, (size_t)Q, f) != (size_t)Q || fwrite(c->la, 1, (size_t)Q, f) != (size_t)Q;
        }
        if (fclose(f) || bad || rename(tmp, VALKEEP)) die("cannot write", VALKEEP);
    }
    fprintf(stderr, "train: %d items to score, never trained on, %d crops\n", NV, VN);
}
/* dir/val-STEP.bin: for each crop int32 item, z, y, x, then int32 counts of the net's values by truth [3: ink, blank of the face, blank by place][256]: tools/valcmp.py */
/* --looks 8: the mean of the net's answers to the crop's eight mirror images; --vox 1: dir/val-STEP.vox: the value of every counted voxel in turn (dir/val.lab: their labels), for means over nets */
static int LOOKS = 1, VOXF;
static void mirror(const uint8_t *a, uint8_t *b, int m)
{
    for (int64_t z = 0, v = 0; z < P; z++) for (int64_t y = 0; y < P; y++) for (int64_t x = 0; x < P; x++, v++) b[v] = a[((m & 1 ? P - 1 - z : z) * P + (m & 2 ? P - 1 - y : y)) * P + (m & 4 ? P - 1 - x : x)];
}
static void val_run(FILE *f, const char *dir, int64_t step, nt *av, float *lg)
{
    static tally H[MAXI], F[MAXI];
    char nm[1100];
    snprintf(nm, sizeof nm, "%s/val-%lld.bin", dir, (long long)step);
    FILE *b = fopen(nm, "wb");
    if (!b) die("cannot write", nm);
    const int64_t sh[5] = {1, 1, P, P, P};
    float *ls = calloc((size_t)(P * P * P), sizeof *ls);
    uint8_t *mi = malloc((size_t)(P * P * P));
    FILE *vx = nullptr, *vl = nullptr;
    if (VOXF) {
        snprintf(nm, sizeof nm, "%s/val-%lld.vox", dir, (long long)step), vx = fopen(nm, "wb");
        snprintf(nm, sizeof nm, "%s/val.lab", dir), vl = fopen(nm, "wb");
        if (!vx || !vl) die("cannot write", nm);
    }
    memset(H, 0, sizeof H), memset(F, 0, sizeof F);
    for (int i = 0; i < VN; i++) {
        crop *c = &VC[i];
        nt *p = PR.p;
        for (int k = 0; k < LOOKS && LOOKS > 1; k++) {
            mirror(c->ct, mi, k), nt_step_begin(), PR.p = av;
            nt_out(net_run(nt_cast(nt_input_ref(NT_U8, 5, sh, mi), NT_F32), nullptr, nt_input(NT_F32, 0, nullptr, &c->gain), nt_input(NT_F32, 0, nullptr, &c->off)), lg);
            nt_step_end(), PR.p = p;
            for (int64_t z = 0, v = 0; z < P; z++) for (int64_t y = 0; y < P; y++) for (int64_t x = 0; x < P; x++, v++) ls[v] = (k ? ls[v] : 0) + lg[((k & 1 ? P - 1 - z : z) * P + (k & 2 ? P - 1 - y : y)) * P + (k & 4 ? P - 1 - x : x)] / (float)LOOKS;
        }
        nt_step_begin();
        PR.p = av;
        nt x = nt_cast(nt_input_ref(NT_U8, 5, sh, c->ct), NT_F32);
        nt_out(net_run(x, c->fi ? nt_input_ref(NT_U8, 5, (int64_t[]){1, 1, 4 * P, 4 * P, 4 * P}, c->fi) : nullptr, nt_input(NT_F32, 0, nullptr, &c->gain), nt_input(NT_F32, 0, nullptr, &c->off)), lg);
        nt_step_end();
        PR.p = p;
        if (LOOKS > 1) memcpy(lg, ls, sizeof *lg * (size_t)(P * P * P));
        int32_t q[4 + 3 * 256] = {c->item, c->b[0], c->b[1], c->b[2]};
        for (int64_t v = 0; v < P * P * P; v++) {
            if (!c->la[v]) continue;
            const int y = c->la[v] > 127, g = byte(lg[v]);
            if (vx) fputc(g, vx), fputc(c->la[v], vl);
            q[4 + 256 * (y ? 0 : c->la[v] == 1 ? 1 : 2) + g]++;
            H[c->item].h[0][y][g]++, H[c->item].h[1][y][c->ct[v]]++;
            if (y || c->la[v] == 1) F[c->item].h[0][y][g]++, F[c->item].h[1][y][c->ct[v]]++;
        }
        fwrite(q, sizeof q, 1, b);
    }
    fclose(b), free(ls), free(mi);
    if (vx) fclose(vx), fclose(vl);
    for (int i = 0; i < NV; i++) {
        int64_t n = 0;
        for (int k = 0; k < 512; k++) n += H[i].h[0][k >> 8][k & 255];
        fprintf(f, "%lld\t%s\t%lld", (long long)step, VI[i].name, (long long)n), put6(f, &H[i]);
        double u, a, cu, ca, ru, ra;
        auc_ap(F[i].h[0], 0, &u, &a), auc_ap(F[i].h[1], 0, &cu, &ca), auc_ap(F[i].h[1], 1, &ru, &ra);
        fprintf(f, "\t%.4f\t%.4f\t%.4f\n", u, a, fmax(cu, ru));
    }
    fflush(f);
}

int main(int argc, char **argv)
{
    int64_t steps = 20000, warm = 500, save = 1000, every = 25;
    int workers = 8;
    double lr = 1e-3, ema = .999, minutes = 0, clip = 0, clipk = 0, cache = 16, eps = 0, rx[4] = {};
    int nx = 0;
    int only = 0;
    int64_t vevery = 2500;
    int vn = 16;
    int64_t dry = 0, flat = 0, stopat = 0;
    const char *tgt = "cons", *from = nullptr, *val = nullptr;
    if (argc < 3) die("usage: train ITEMS.tsv OUTDIR [options: see train.c]", nullptr);
    for (int i = 3; i < argc; i += 2) {
        const char *a = argv[i], *v = i + 1 < argc ? argv[i + 1] : nullptr;
        if (!v) die("no value for", a);
        if (!strcmp(a, "--p")) P = atoll(v);
        else if (!strcmp(a, "--steps")) steps = atoll(v);
        else if (!strcmp(a, "--lr")) lr = atof(v);
        else if (!strcmp(a, "--warmup")) warm = atoll(v);
        else if (!strcmp(a, "--seed")) SEED = strtoull(v, nullptr, 10);
        else if (!strcmp(a, "--workers")) workers = atoi(v);
        else if (!strcmp(a, "--save")) save = atoll(v);
        else if (!strcmp(a, "--score")) every = atoll(v);
        else if (!strcmp(a, "--target")) tgt = v;
        else if (!strcmp(a, "--ema")) ema = atof(v);
        else if (!strcmp(a, "--minutes")) minutes = atof(v);
        else if (!strcmp(a, "--degp")) DGP = atof(v);
        else if (!strcmp(a, "--aug")) AUG = atof(v);
        else if (!strcmp(a, "--place")) PLACE = atof(v);
        else if (!strcmp(a, "--holes")) HOLES = atoi(v);
        else if (!strcmp(a, "--valfine")) VALFINE = atoi(v);
        else if (!strcmp(a, "--hide")) HIDE = atof(v);
        else if (!strcmp(a, "--fine")) FINE = atof(v);
        else if (!strcmp(a, "--net24")) { if (net24_parse(v)) die("--net24 W,../D,../U,..:", v); }
        else if (!strcmp(a, "--net")) {
            int *d = N96.w, n = 0;
            for (const char *q = v; n < 14 && *q; n++) { char *e; d[n] = (int)strtol(q, &e, 10); if (e == q || (n < 5 ? d[n] < 8 || d[n] % 8 : d[n] < 0)) die("--net W,W,W,W,W/D,D,D,D,D/U,U,U,U (widths multiples of 8):", v); q = e + (*e != 0); }
            if (n != 14) die("--net W,W,W,W,W/D,D,D,D,D/U,U,U,U:", v);
        }
        else if (!strcmp(a, "--seen")) SEEN = atoi(v);
        else if (!strcmp(a, "--geo")) GEO = atof(v);
        else if (!strcmp(a, "--grey")) GREY = atof(v);
        else if (!strcmp(a, "--pose")) POSE = atoi(v);
        else if (!strcmp(a, "--eq")) EQ = atoi(v);
        else if (!strcmp(a, "--inner")) INNER = atoll(v);
        else if (!strcmp(a, "--smooth")) SMOOTH = atof(v);
        else if (!strcmp(a, "--accum")) NACC = atoi(v);
        else if (!strcmp(a, "--groups")) NGROUP = atoi(v);
        else if (!strcmp(a, "--fnoise")) FN.s = atof(v);
        else if (!strcmp(a, "--cdrop")) FN.p = atof(v);
        else if (!strcmp(a, "--valkeep")) VALKEEP = v;
        else if (!strcmp(a, "--gin")) FN.g = atof(v);
        else if (!strcmp(a, "--averages")) { for (const char *q = v; *q && nx < 4; nx++) { char *e; rx[nx] = strtod(q, &e); if (e == q || rx[nx] <= 0) die("--averages R,R..:", v); q = e + (*e != 0); } }
        else if (!strcmp(a, "--eps")) eps = atof(v);
        else if (!strcmp(a, "--looks")) LOOKS = atoi(v);
        else if (!strcmp(a, "--vox")) VOXF = atoi(v);
        else if (!strcmp(a, "--only")) only = atoi(v);
        else if (!strcmp(a, "--clip")) clip = atof(v);
        else if (!strcmp(a, "--clipk")) clipk = atof(v);
        else if (!strcmp(a, "--cache")) cache = atof(v);
        else if (!strcmp(a, "--from")) from = v;
        else if (!strcmp(a, "--skip")) SKIP = strtoull(v, nullptr, 10);
        else if (!strcmp(a, "--val")) val = v;
        else if (!strcmp(a, "--valevery")) vevery = atoll(v);
        else if (!strcmp(a, "--valn")) vn = atoi(v);
        else if (!strcmp(a, "--flat")) flat = atoll(v);
        else if (!strcmp(a, "--stop")) stopat = atoll(v);
        else if (!strcmp(a, "--dry")) dry = atoll(v);
        else if (!strcmp(a, "--degrade")) {
            FILE *f = fopen(v, "rb");
            DG = malloc(sizeof *DG);
            if (!f || fread(DG, sizeof *DG, 1, f) != 1) die("cannot read", v);
            fclose(f);
        }
        else die("unknown option", a);
    }
    if (P < 32 || P > 256 || P % MAX_STRIDE || workers < 1 || save < 1 || every < 1 || vevery < 1 || vn < 1) die("--p: a multiple of 16, at most 256; --workers, --save, --score, --valevery, --valn: 1 or more", nullptr);
    for (int a = 0; a < 256; a++)
        for (int b = 0; b < 256; b++) {
            const double m = !strcmp(tgt, "a") ? a : !strcmp(tgt, "b") ? b : .5 * (a + b);
            LUT[a][b] = !strcmp(tgt, "cons") && abs(a - b) > 127 ? 0 : (uint8_t)(1 + lround(m * 254 / 255));
        }
    if (strcmp(tgt, "a") && strcmp(tgt, "b") && strcmp(tgt, "mean") && strcmp(tgt, "cons")) die("--target:", tgt);
    const double t00 = now();
    NI = items_open(argv[1], IT);
    for (int i = 0; i < NI; i++) {
        if (!IT[i].nb) IT[i].w = 0;   /* (its share goes to the others) */
        WSUM += IT[i].w;
    }
    if (!(WSUM > 0)) die("nothing to train on in", argv[1]);
    for (int i = 0; i < NI; i++) fprintf(stderr, "train: %-24s %5.1f%% of the crops, %.2f passes\n", IT[i].name, 100 * IT[i].w / WSUM, IT[i].nb ? (double)steps * IT[i].w / WSUM / (double)IT[i].nb : 0);
    if (val) val_open(val, vn);
    for (int i = 0; i < NAR; i++) nt_arr_cache(AR[i], (int64_t)(fmin(cache / NAR, 2) * (double)(1ll << 30)));
    fprintf(stderr, "train: %d items, %.1f s\n", NI, now() - t00);
    mkdir(argv[2], 0777);
    char ck[1024], tmp[1100], lp[1100], bs[64] = "";
    snprintf(BAD.path, sizeof BAD.path, "%s/bad.tsv", argv[2]);
    if (AUG > 0) {   /* the items' looks: two of their crops as they are, the greys' ranks and the bands averaged */
        look *L = calloc((size_t)NI, sizeof *L);
        crop c = {0};
        const int64_t Q = P * P * P;
        float *f = malloc(sizeof(float) * 4 * (size_t)Q), *D[3] = {f + Q, f + 2 * Q, f + 3 * Q};
        crop_alloc(&c);
        for (int k = 0; k < NI; k++) for (int e = 0; e < 2; e++) {
            const int32_t *b = IT[k].blk[(IT[k].nb - 1) * (1 + e) / 3];
            double o[3];
            look l;
            for (int a = 0; a < 3; a++) o[a] = b[a] + .5 * CELL - .5 * IT[k].s * (double)(P - 1);
            if (crop_fill(&IT[k], o, (int[]){0, 1, 2}, 0, nullptr, &c)) die(WHY, IT[k].name);
            aug_bands(c.ct, P, D, f, &l);
            for (int a = 0; a < 256; a++) L[k].q[a] += .5f * l.q[a];
            for (int a = 0; a < 3; a++) L[k].b[a] += .5f * l.b[a];
        }
        free(f), free(c.ct), free(c.tg), free(c.ta), free(c.tb), free(c.la);
        LOOK = L;
    }
    if (dry) {
        const double t0 = now();
        crop c = {0};
        crop_alloc(&c), snprintf(lp, sizeof lp, "%s/dry.tsv", argv[2]);
        FILE *f = fopen(lp, "w");
        for (int64_t i = 0; f && i < dry; i++) {
            crop_make((uint64_t)i + SKIP, &c);
            int64_t in = 0, kn = 0, ik = 0, lk = 0, Q = P * P * P;
            for (int64_t v = 0; v < Q; v++) in += c.ct[v] > 0, kn += c.tg[v] > 0, ik += c.tg[v] > 127, lk += c.la[v] > 0;
            fprintf(f, "%lld\t%s\t%d\t%d\t%d\t%.4f\t%.5f\t%.4f\t%.4f\n", (long long)i, IT[c.item].name, c.b[0], c.b[1], c.b[2], (double)in / (double)Q, (double)kn / (double)Q,
                    kn ? (double)ik / (double)kn : 0, kn ? (double)lk / (double)kn : 0);
            if (c.fi) {   /* the 2.4 um crop averaged by 4 against the one at 9.6 um, there and a voxel aside on each axis: the first must be the highest */
                const int64_t F = 4 * P;
                double co[7] = {};
                float *g = calloc((size_t)Q, sizeof *g);
                for (int64_t z = 0, v = 0; z < F; z++) for (int64_t y = 0; y < F; y++) for (int64_t x = 0; x < F; x++, v++) g[(z / 4 * P + y / 4) * P + x / 4] += c.fi[v] / 64.f;
                for (int k = 0; k < 7; k++) {
                    const int64_t d[3] = {k == 1 ? 1 : k == 2 ? -1 : 0, k == 3 ? 1 : k == 4 ? -1 : 0, k == 5 ? 1 : k == 6 ? -1 : 0};
                    double n = 0, a = 0, b = 0, aa = 0, bb = 0, ab = 0;
                    for (int64_t z = 1; z < P - 1; z++) for (int64_t y = 1; y < P - 1; y++) for (int64_t x = 1; x < P - 1; x++) {
                        const double u = g[(z * P + y) * P + x], w = c.ct[((z + d[0]) * P + y + d[1]) * P + x + d[2]];
                        if (u > 0 && w > 0) n++, a += u, b += w, aa += u * u, bb += w * w, ab += u * w;
                    }
                    co[k] = (n * ab - a * b) / sqrt(fmax((n * aa - a * a) * (n * bb - b * b), 1));
                }
                printf("fine crop %lld %s: r %.4f, a voxel aside %.4f %.4f  %.4f %.4f  %.4f %.4f\n", (long long)i, IT[c.item].name, co[0], co[1], co[2], co[3], co[4], co[5], co[6]), free(g);
            }
            snprintf(lp, sizeof lp, "%s/crop-%lld.u8", argv[2], (long long)i);
            FILE *g = i < 16 ? fopen(lp, "wb") : nullptr;
            if (g) fwrite(c.ct, 1, (size_t)Q, g), fwrite(c.tg, 1, (size_t)Q, g), fclose(g);
        }
        printf("train: %.0f ms a crop; at 2.4 um %lld, could not be %lld\n", (now() - t0) * 1e3 / (double)dry, (long long)FINES, (long long)FINENOT);
        if (AUG > 0) printf("train: changed crops: %lld whole, %lld with blocks taken away, %lld with air, %lld with both; %lld drawn again; ink hidden in %lld\n", (long long)CUTS[0], (long long)CUTS[1], (long long)CUTS[2], (long long)CUTS[3], (long long)REDRAWN, (long long)HID);
        if (!f || fclose(f)) die("cannot write", lp);
        return 0;
    }
    snprintf(ck, sizeof ck, "%s/last.nwc", argv[2]), snprintf(tmp, sizeof tmp, "%s.tmp", ck);
    const int64_t sh[5] = {1, 1, P, P, P};
    PR.seed = SEED << 20;
    nt_step_begin();   /* (builds the net only: the parameters exist before the optimiser and the checkpoint) */
    (void)net_run(nt_full(NT_F32, 5, sh, 0), nullptr, nt_const(1), nt_const(0));
    nt_step_end();
    nt *av = malloc(sizeof *av * (size_t)PR.n), *ax[4] = {};
    int64_t s0 = 0, np = 0;
    for (int i = 0; i < PR.n; i++) {
        char nm[32];
        int64_t d[8];
        for (int k = 0; k < nt_rank(PR.p[i]); k++) d[k] = nt_dim(PR.p[i], k);
        snprintf(nm, sizeof nm, "ema.%d", PR.id[i]), av[i] = nt_state(nm, nt_rank(PR.p[i]), d), np += nt_numel(PR.p[i]);
    }
    char dx[4][1100];
    for (int e = 0; e < nx; e++) {   /* (more averages of the same weights, scored beside the first at the end: OUTDIR.e2 ..) */
        snprintf(dx[e], sizeof dx[e], "%s.e%d", argv[2], e + 2), mkdir(dx[e], 0777), ax[e] = malloc(sizeof *ax[e] * (size_t)PR.n);
        for (int i = 0; i < PR.n; i++) {
            char nm[32];
            int64_t d[8];
            for (int k = 0; k < nt_rank(PR.p[i]); k++) d[k] = nt_dim(PR.p[i], k);
            snprintf(nm, sizeof nm, "em%d.%d", e + 2, PR.id[i]), ax[e][i] = nt_state(nm, nt_rank(PR.p[i]), d);
        }
    }
    struct stat sb;
    const int go = !stat(ck, &sb);
    if (from && !go) {   /* (before the optimiser exists: its moments in the file find no tensor) */
        nt_step_begin();
        for (int i = 0; i < PR.n; i++) nt_assign(av[i], PR.p[i]);   /* (blocks the file does not know, net24.h's attention, begin as they were made) */
        nt_step_end();
        if (nt_load(from)) die("cannot load", from);
        nt_step_begin();
        for (int i = 0; i < PR.n; i++) nt_assign(PR.p[i], av[i]);
        nt_step_end();
    }
    nt_opt o = {0};
    nt_opt_init(&o, NT_ADAMW, PR.n, PR.p);
    o.wd = .01;
    if (eps > 0) o.eps = eps;
    FN.r = SEED * 0x9e3779b97f4a7c15ull | 1;
    if (go) {
        if (nt_load_opt(ck, &o)) die("cannot load", ck);
        s0 = (int64_t)o.t;
    }
    fprintf(stderr, "train: %.2f M parameters, crops of %lld^3 at 9.6 um, target %s, from step %lld\n", (double)np * 1e-6, (long long)P, tgt, (long long)s0);
    formats("train", from || go);
    const size_t Q = (size_t)(P * P * P);
    LD.cap = (uint64_t)workers + 4 + (uint64_t)NACC, LD.head = LD.next = BAD.from = (uint64_t)s0 * (uint64_t)NACC, LD.c = calloc(LD.cap, sizeof *LD.c);
    for (uint64_t i = 0; i < LD.cap; i++) crop_alloc(&LD.c[i]);
    for (int i = 0; i < workers; i++) { pthread_t t; pthread_create(&t, nullptr, worker, nullptr), pthread_detach(t); }
    snprintf(lp, sizeof lp, "%s/train.tsv", argv[2]);
    FILE *lf = fopen(lp, "a");
    snprintf(lp, sizeof lp, "%s/score.tsv", argv[2]);
    FILE *sf = fopen(lp, "a");
    snprintf(lp, sizeof lp, "%s/val.tsv", argv[2]);
    FILE *vf = val ? fopen(lp, "a") : nullptr;
    if (!lf || !sf || (val && !vf)) die("cannot write into", argv[2]);
    nt *g = malloc(sizeof *g * (size_t)PR.n);
    float *lg = malloc(sizeof *lg * Q);
    int anyl = 0;   /* (one graph for every item) */
    for (int i = 0; i < NI; i++) anyl |= IT[i].la != nullptr;
    double avg = 0, an = 0;
    if (vf && from && !go) val_run(vf, argv[2], 0, av, lg);   /* (the net it starts from) */
    if (only) return 0;
    for (int64_t s = s0; s < steps; s++) {
        const double a = now();
        pthread_mutex_lock(&LD.mu);
        crop *c = &LD.c[LD.head % LD.cap];
        for (int k = 0; k < NACC; k++) while (!LD.c[(LD.head + (uint64_t)k) % LD.cap].ready) pthread_cond_wait(&LD.cv, &LD.mu);
        pthread_mutex_unlock(&LD.mu);
        const double b = now();
        o.lr = lr * (s < warm ? (double)(s + 1) / (double)warm : .01 + .99 * .5 * (1 + cos(M_PI * (double)(s < flat ? 0 : flat ? s - flat : s - warm) / fmax((double)(steps - (flat ? flat : warm)), 1))));
        const int sc = s % every == 0;
        const float da = (float)(1 - fmin(ema, (double)(s + 1) / (double)(s + 100)));
        float db[4];
        for (int e = 0; e < nx; e++) db[e] = (float)fmin(rx[e] / ((double)s + rx[e]), 1);
        item *ci = &IT[c->item];
        const double kl = clipk > 0 && ci->gk >= 50 ? clipk * ci->gm : INFINITY;
        const float cl = (float)fmin(clip > 0 ? clip : 1e30, fmin(kl, 1e30));
        float loss, gnorm, cnorm = 0, cdot = 0;
        nt_step_begin();
        nt LS = nullptr, z = nullptr;
        FN.on = FN.s > 0 || FN.p > 0 || FN.g > 0;
        for (int k = NACC - 1; k >= 0; k--) {   /* (the last is the first crop: z, its answer, is what is scored) */
        c = &LD.c[(LD.head + (uint64_t)k) % LD.cap];
        nt x = nt_cast(nt_input_ref(NT_U8, 5, sh, c->ct), NT_F32), t = nt_cast(nt_input_ref(NT_U8, 5, sh, c->tg), NT_F32);
        nt mask = nt_cast(nt_gt(t, nt_const(0)), NT_F32);
        if (anyl) mask = nt_mul(mask, nt_where(nt_gt(nt_cast(nt_input_ref(NT_U8, 5, sh, c->la), NT_F32), nt_const(0)), nt_input(NT_F32, 0, nullptr, &c->lw), nt_const(1)));
        mask = nt_reshape(mask, 4, (int64_t[]){1, P, P, P});
        nt y = nt_muls(nt_relu(nt_adds(t, -1)), 1. / 254);
        if (SMOOTH > 0) y = nt_adds(nt_muls(y, 1 - SMOOTH), .5 * SMOOTH);
        z = net_run(x, c->fi ? nt_input_ref(NT_U8, 5, (int64_t[]){1, 1, 4 * P, 4 * P, 4 * P}, c->fi) : nullptr, nt_input(NT_F32, 0, nullptr, &c->gain), nt_input(NT_F32, 0, nullptr, &c->off));
        nt pl = mask;
        if (PLACE >= 0) {   /* (a teachers' map has no blank by place) */
            nt l = anyl ? nt_cast(nt_input_ref(NT_U8, 5, sh, c->la), NT_F32) : nt_muls(t, 0);
            pl = nt_reshape(nt_mul(nt_cast(nt_gt(l, nt_const(1.5)), NT_F32), nt_cast(nt_gt(nt_const(2.5), l), NT_F32)), 4, (int64_t[]){1, P, P, P});
        }
        nt L = nt_soft_bce_dice(z, y, PLACE < 0 ? mask : nt_sub(mask, nt_mul(mask, pl)), 1, 1);
        if (PLACE > 0) L = nt_add(L, nt_muls(nt_soft_bce_dice(z, y, nt_mul(mask, pl), 1, 0), PLACE));
        LS = LS ? nt_add(LS, L) : L;
        }
        FN.on = 0;
        nt L = NACC > 1 ? nt_muls(LS, 1. / NACC) : LS;
        nt_grad(L, PR.n, PR.p, g);
        nt n2 = nt_sum_all(nt_square(nt_cast(g[0], NT_F32)));
        for (int i = 1; i < PR.n; i++) n2 = nt_add(n2, nt_sum_all(nt_square(nt_cast(g[i], NT_F32))));
        nt gn = nt_sqrt(n2);
        if (clip > 0 || clipk > 0) {
            nt k = nt_min(nt_const(1), nt_div(nt_input(NT_F32, 0, nullptr, &cl), nt_adds(gn, 1e-12)));
            nt q2 = nullptr, dt = nullptr;   /* (what the optimiser gets, measured: its norm, and its product with the gradient as it was) */
            for (int i = 0; i < PR.n; i++) {
                nt h = nt_mul(g[i], k), a = nt_cast(g[i], NT_F32), b = nt_cast(h, NT_F32), u = nt_sum_all(nt_square(b)), v = nt_sum_all(nt_mul(a, b));
                q2 = i ? nt_add(q2, u) : u, dt = i ? nt_add(dt, v) : v, g[i] = h;
            }
            nt_out(nt_sqrt(q2), &cnorm), nt_out(dt, &cdot);
        }
        nt_opt_step(&o, g);
        nt w = nt_input(NT_F32, 0, nullptr, &da);   /* (an input, not nt_ema's constant: it changes, the graph does not) */
        for (int i = 0; i < PR.n; i++) nt_assign(av[i], nt_add(av[i], nt_mul(nt_sub(PR.p[i], av[i]), w)));
        for (int e = 0; e < nx; e++) {
            nt v = nt_input(NT_F32, 0, nullptr, &db[e]);
            for (int i = 0; i < PR.n; i++) nt_assign(ax[e][i], nt_add(ax[e][i], nt_mul(nt_sub(PR.p[i], ax[e][i]), v)));
        }
        nt_out(L, &loss), nt_out(gn, &gnorm);
        if (sc) nt_out(z, lg);
        nt_step_end();
        const double e = now();
        if (!isfinite(loss) || !isfinite(gnorm)) die("loss or gradient not finite, item", IT[c->item].name);
        ci->gk++, ci->gm += (fmin((double)gnorm, kl) - ci->gm) / (double)(ci->gk < 200 ? ci->gk : 200);
        fprintf(lf, "%lld\t%.5f\t%.0f\t%.0f\t%lld\t%s\t%d\t%d\t%d\t%.6g", (long long)s + 1, (double)loss, (e - b) * 1e3, (b - a) * 1e3, (long long)c->pass,
                IT[c->item].name, c->b[0], c->b[1], c->b[2], (double)gnorm);
        if (clip > 0 || clipk > 0) fprintf(lf, "\t%.6f\t%.6f", (double)(cnorm / gnorm), (double)cdot / ((double)cnorm * (double)gnorm));
        fputc('\n', lf);
        if (sc) score(sf, s, c, lg);
        avg += loss, an++;
        if (BAD.n) snprintf(bs, sizeof bs, ", %lld crops skipped", (long long)BAD.n);
        if ((s + 1) % 50 == 0) fflush(lf), printf("step %lld loss %.4f, %.0f ms, waited %.0f ms%s\n", (long long)s + 1, avg / an, (e - b) * 1e3, (b - a) * 1e3, bs), fflush(stdout), avg = an = 0;
        pthread_mutex_lock(&LD.mu);
        for (int k = 0; k < NACC; k++) LD.c[LD.head % LD.cap].ready = 0, LD.head++;
        pthread_cond_broadcast(&LD.cv);
        pthread_mutex_unlock(&LD.mu);
        const int stop = s + 1 == steps || s + 1 == stopat || (minutes > 0 && now() - t00 > 60 * minutes);
        if ((s + 1) % save == 0 || stop) if (nt_save_opt(tmp, &o) || rename(tmp, ck)) die("cannot write", ck);
        if (vf && ((s + 1) % vevery == 0 || stop)) { val_run(vf, argv[2], s + 1, av, lg); for (int e = 0; e < nx && stop; e++) val_run(vf, dx[e], s + 1, ax[e], lg); }
        if (stop) break;
    }
    fclose(lf), fclose(sf);
    if (vf) fclose(vf);
    return 0;
}
