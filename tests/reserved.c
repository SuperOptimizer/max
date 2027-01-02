/* reserved RESERVED.tsv FOLDER: src/reserved.c on small label volumes made in FOLDER (new, empty): what it lets through and what it refuses. tests/reserved.sh builds and runs it */
#define RESERVED_TEST
#include "../src/reserved.c"
#ifdef _WIN32
#include <direct.h>
#define DIRM(p) _mkdir(p)
#else
#include <sys/stat.h>
#define DIRM(p) mkdir(p, 0777)
#endif
static char D[600]; static int bad, N;
static void file(const char *p, const void *b, size_t n) { FILE *h = fopen(p, "wb"); if (!h || fwrite(b, 1, n, h) != n || fclose(h)) rs_die("cannot write ", p); }
static const char *vol(const char *name, int k, long n0, int nz, const long *z)   /* labels at nz heights (a height under 0: a chunk without a label), on a grid k times coarser */
{
    static char P[16][700]; static int np; char *p = P[np++ % 16], f[800], s[200]; static unsigned char b[VOX], o[VOX]; snprintf(p, 700, "%s/%s", D, name); DIRM(p);
    snprintf(f, sizeof f, "%s/.zarray", p); file(f, s, (size_t)snprintf(s, sizeof s, "{\"shape\": [%ld, %d, %d]}", (n0 + k - 1) / k, (200 + k - 1) / k, (200 + k - 1) / k));
    for (int i = 0; i < nz; i++) { long v = labs(z[i]); memset(b, 0, VOX); if (z[i] >= 0) b[v % C * C * C + 77] = 1; size_t m = ZSTD_compress(o, VOX, b, VOX, 1); snprintf(f, sizeof f, "%s/%ld.0.1", p, v / C); file(f, o, m); }
    return p;
}
static void ask(const char *what, int want, const char *ct, const char *text, const char *maps, const char *coarse, const char *labels)
{
    char l[4000]; rs_item q = {.line = l}; const rs_row *r; const char *s; snprintf(l, sizeof l, "a\t%s\t%s\t%s\t-\t1\t9.362\t%s\t%s\t1", ct, maps, coarse, text, labels); q.n = rs_split(l, q.w, NC);
    const char *e = rs_check(&q, &r, &s); N++; if (!e != want) printf("FAILED: %s: %s\n", what, e ? e : "let through"), bad++;
}
#define VOL(name, k, n0, ...) vol(name, k, n0, (int)(sizeof (long[]){__VA_ARGS__} / sizeof(long)), (long[]){__VA_ARGS__})
int main(int c, char **v)
{
    if (c != 3) return 2; snprintf(D, sizeof D, "%s", v[2]); rs_table(v[1]); int g = 0; for (int i = 0; i < RSN; i++) g += RS[i].first > 0;
    const rs_row *a = rs_find("20250821151737"), *b = rs_find("20250821151531"); if (!a || a->first != 9829 || !b || b->first != -1 || g < 13) printf("FAILED: the table is not the one this test was written for\n"), bad++;
    char ct[700], up[700], two[2000], f[800]; snprintf(up, sizeof up, "%s/20250821151737-9.362um.zarr", D); DIRM(up); snprintf(ct, sizeof ct, "%s/0", up); DIRM(ct); snprintf(f, sizeof f, "%s/zarr.json", ct); file(f, "{\"shape\": [14744, 200, 200]}", 27);
    const char *T = "scroll:PHerc0358 20250821151737 x", *low = VOL("low", 1, 14744, 500, 9317); long last = (9829 - rs_reach(0, 9.362)) / C * C - 1;
#define TWO(x) (snprintf(two, sizeof two, "%s,%s", low, x), two)
    ask("low labels", 1, ct, T, "-", "-", low); ask("low labels and a coarse set", 1, ct, T, "-", "-", TWO(VOL("lowc", 8, 14744, 9317 / 8)));
    ask("the last cell a crop may be centred in", 1, ct, T, "-", "-", VOL("last", 1, 14744, last)); ask("the cell after it", 0, ct, T, "-", "-", VOL("over", 1, 14744, last + 1));
    ask("a high chunk without a label", 1, ct, T, "-", "-", VOL("empty", 1, 14744, 500, -14000)); ask("a barred label", 0, ct, T, "-", "-", VOL("in", 1, 14744, 500, 12000));
    ask("a barred label in the coarse set", 0, ct, T, "-", "-", TWO(VOL("inc", 8, 14744, 12000 / 8))); ask("another grid", 0, ct, T, "-", "-", VOL("grid", 1, 14000, 500));
    ask("maps", 0, ct, T, "m.zarr", "-", low); ask("coarse CT", 0, ct, T, "-", "c", low); ask("no labels", 0, ct, T, "-", "-", "-");
    ask("another scan in the text", 0, ct, "scroll:PHerc0841 20250821151531 x", "-", "-", low); ask("another scroll in the text", 0, ct, "scroll:PHerc0841 20250821151737 x", "-", "-", low);
    snprintf(f, sizeof f, "%s/1", up); ask("another level", 0, f, T, "-", "-", low); ask("nothing barred", 1, "/x/20250821151531-9um.zarr/0", "scroll:PHerc0841 20250821151531 x", "-", "-", low);
    ask("a scan nobody has looked at", 0, "/x/20990101000000-9um.zarr/0", "scroll:PHerc0841 20990101000000 x", "-", "-", low); ask("nothing barred, another scroll in the text", 0, "/x/20250821151531-9um.zarr/0", "scroll:PHerc1203 20250821151531 x", "-", "-", low);
    ask("a name that only begins like the scroll's", 0, "/x/20250821151531-9um.zarr/0", "scroll:PHerc0841A 20250821151531 x", "-", "-", low); ask("two scans in the path", 0, "/x/20250821151531-20250821151737.zarr/0", "scroll:PHerc0841 20250821151531 x", "-", "-", low);
    ask("a fragment", 1, "/x/frag1/ct.zarr", "fragment PHercParis2Fr47 DLS", "-", "-", low); ask("the fragment barred whole", 0, "/x/frag5/ct.zarr", "fragment PHercParis2Fr47 DLS", "-", "-", low);
    printf("reserved: %d cases, %d failed\n", N, bad); return bad != 0;
}
