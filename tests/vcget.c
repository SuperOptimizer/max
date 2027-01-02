/* vcget.c (test): tools/box.h. The rules first, without the web: made-up tables, and that nothing barred is asked for; then data/reserved.tsv itself; with an argument "web" two small fetches, read back by nt_arr. OLD=ZARR: a copy of the same scan that another program made, to compare with */
#include "../tools/box.h"
#include "nt_data.h"
#ifdef _WIN32
#define setenv(a, b, c) _putenv_s(a, b)
#endif
static int bad, all;
static void is(int ok, const char *what) { all++, bad += !ok; if (!ok) printf("FAILED: %s\n", what); }
static void table(const char *s) { FILE *f = fopen("out/vcget-test.tsv", "wb"); if (!f) exit(2); fputs(s, f), fclose(f); setenv("RESERVED", "out/vcget-test.tsv", 1); }
#define H "# a note\nscan\tscroll\tfirst_barred_z\tlast_barred_z\tlevel\tum\tsource\n"
#define S(s, n) "https://x.org/a/" s "/volumes/" n ".zarr"
static int says(const char *e, const char *w) { return e && strstr(e, w); }
int main(int c, char **v)
{
    int64_t b; const char *const u = S("PHerc1", "2025-9um");
    table(H "2025\tPHerc1\t1001\tend\t0\t9\tP\n2026\tPHerc1\tnone\tnone\t0\t9\tN\n2027\tPHerc1\t0\tend\t0\t9\tO\n2028\tPHerc1\t300\tend\t2\t9\tP\r\n");
    is(!bx_bar(u, 0, &b) && b == 1001, "the bar"); is(!bx_bar(u, 1, &b) && b == 500, "a coarse plane that holds a barred one is barred"); is(!bx_bar(u, 3, &b) && b == 125, "level 3");
    is(!bx_bar(S("PHerc1", "2028-9um"), 0, &b) && b == 1200, "a bar given at level 2, asked at 0"); is(!bx_bar(S("PHerc1", "2028-9um"), 2, &b) && b == 300, "and at 2");
    is(!bx_bar(S("PHerc1", "2026-9um"), 0, &b) && b == INT64_MAX, "no bar"); is(!bx_bar(S("PHerc1", "2027-9um"), 0, &b) && b == 0, "barred whole");
    is(says(bx_bar(S("PHerc1", "2029-9um"), 0, &b), "not looked at") && b == 0, "a scan that is not listed"); is(says(bx_bar(S("PHerc1", "20251-9um"), 0, &b), "not looked at"), "a name that only begins like a listed one");
    is(says(bx_bar(S("PHerc12", "2025-9um"), 0, &b), "listed for") && b == 0, "another scroll's scan"); is(says(bx_bar("https://x.org/PHerc1/2025-9um.zarr", 0, &b), "not a scan") && b == 0, "no scan's address");
    bx z; is(says(bx_open(&z, S("PHerc1", "2027-9um") "/0", 0), "reserved"), "barred whole: not opened"); is(says(bx_open(&z, S("PHerc1", "2029-9um") "/0", BX_READING), "not looked at"), "not listed: not opened, for reading neither"); is(says(bx_open(&z, S("PHerc1", "2025-9um"), 0), "LEVEL"), "no level");
    table(H "2025\tPHerc1\t1001\tend\t0\t9\tP\n2025\tPHerc1\tnone\tnone\t0\t9\tN\n"); is(says(bx_bar(u, 0, &b), "twice") && b == 0, "listed twice");
    table(H "2025\tPHerc1\t10x\tend\t0\t9\tP\n"); is(says(bx_bar(u, 0, &b), "not good") && b == 0, "a bar that is no number"); table(H "2025\tPHerc1\tnone\n"); is(says(bx_bar(u, 0, &b), "not good"), "a row cut short"); table(H); is(says(bx_bar(u, 0, &b), "empty"), "an empty table");
    table(H "2025\tPHerc0332\tnone\tnone\t0\t9\tN\n"); is(says(bx_open(&z, S("PHerc0332", "2025-9um") "/0", 0), "test scroll"), "the test scroll");
    setenv("RESERVED", "out/no-such-table.tsv", 1); is(says(bx_bar(u, 0, &b), "no table") && b == 0, "no table, nothing");
    /* what may be fetched, on an array made by hand: 20 x 2 x 2 chunks, barred from plane 1,001 */
    memset(&z, 0, sizeof z); z.c = 128, z.s = 1024, z.k = 8, z.bar = 1001, z.n[0] = 2500, z.n[1] = z.n[2] = 200; snprintf(z.url, sizeof z.url, "https://no.invalid/x");
    is(!bx_may(&z, 1001, "a"), "up to the bar"); is(says(bx_may(&z, 1002, "a"), "reserved"), "one plane over it"); z.flags = BX_READING; is(says(bx_may(&z, 1002, "a"), "RESERVED"), "reading into a plain folder"); is(!bx_may(&z, 1002, "a/RESERVED"), "reading into the right one"); z.flags = 0;
    z.bar = 2500; is(!bx_may(&z, 2560, "a"), "the array's end counts, not the last chunk's"); z.bar = 1001;
    is(says(bx_some(&z, (int64_t[][3]){{0, 0, 0}, {7, 0, 0}}, 2, "out/vcget-none", 2), "reserved"), "a chunk (896 to 1,023) that the bar cuts"); is(says(bx_some(&z, (int64_t[][3]){{0, 2, 0}}, 1, "out/vcget-none", 2), "outside"), "a chunk outside");
    int64_t at[3]; is(says(bx_box(&z, (int64_t[]){890, 0, 0}, (int64_t[]){10, 9, 9}, "out/vcget-none", 2, at), "reserved"), "a box whose chunks reach the bar"); is(says(bx_box(&z, (int64_t[]){2500, 0, 0}, (int64_t[]){1, 1, 1}, "out/vcget-none", 2, at), "outside"), "a box outside");
    struct stat st; is(stat("out/vcget-none", &st) != 0 && bx_got == 0, "nothing was written or fetched by what was refused");
    is(bx_get("https://x.org/a\"b", nullptr, &b, 8) == -1 && bx_get("https://x.org/$(a)", nullptr, &b, 8) == -1, "no address that a shell would read"); is(bx_crc("123456789", 9) == 0xE3069283u, "crc32c");
    /* the table of the repository: every row can be read, some bars by name */
    setenv("RESERVED", "data/reserved.tsv", 1); const struct { const char *u; int l; int64_t b; } k[] = {{S("PHerc0125", "20250821151825-"), 0, 13893}, {S("PHerc0125", "20261223220532-"), 0, 13828}, {S("PHerc0268", "20261223214137-"), 0, 9774}, {S("PHerc0268", "20261223214137-"), 1, 4887}, {S("PHerc1447", "20261223111419-"), 0, 0}, {S("PHerc0172", "20261206143101-"), 0, INT64_MAX}, {S("PHerc1218", "20261223210333-"), 0, 15373}};
    for (size_t i = 0; i < sizeof k / sizeof *k; i++) is(!bx_bar(k[i].u, k[i].l, &b) && b == k[i].b, k[i].u);
    if (c > 1 && !strcmp(v[1], "web")) {
        const char *const w = "https://dl.ash2txt.org/community-uploads/forrest/volcomp/PHercMANB/volumes/20260323091048-2.399um-0.2m-78keV-masked.zarr/2"; static char o1[200], o2[200]; snprintf(o1, sizeof o1, "out/vcget-box-%s", c > 2 ? v[2] : "0"), snprintf(o2, sizeof o2, "out/vcget-some-%s", c > 2 ? v[2] : "0");
        const int64_t lo[3] = {11250, 3000, 3060}, n[3] = {30, 200, 130}; const char *e = bx_open(&z, w, 0); is(!e, e ? e : "open"); if (e) goto end;
        e = bx_box(&z, lo, n, o1, 4, at); is(!e && at[0] == 11136 && at[1] == 2944 && at[2] == 2944, e ? e : "the box"); int64_t q[64][3]; int m = 0; for (int64_t a = 11250 / 128; a <= 11279 / 128; a++) for (int64_t d = 3000 / 128; d <= 3199 / 128; d++) for (int64_t f = 3060 / 128; f <= 3189 / 128; f++) q[m][0] = a, q[m][1] = d, q[m++][2] = f;
        if (!e) e = bx_some(&z, q, m, o2, 4); is(!e, e ? e : "some"); if (e) goto end;
        const size_t N = (size_t)(n[0] * n[1] * n[2]); uint8_t *r[3]; for (int i = 0; i < 3; i++) r[i] = calloc(N, 1); const char *old = getenv("OLD"); double s = 0;
        for (int i = 0; i < (old ? 3 : 2); i++) { nt_arr *A = nt_arr_open(i == 0 ? o1 : i == 1 ? o2 : old); is(A != nullptr, "nt_arr opens it"); if (!A) goto end; int64_t d[6]; for (int a = 0; a < 3; a++) d[a] = lo[a] - (i ? 0 : at[a]), d[3 + a] = n[a]; is(!nt_arr_read(A, d, NT_D_U8, r[i]), "nt_arr reads it"); }
        for (size_t i = 0; i < N; i++) s += r[0][i]; is(s / (double)N > 5, "something is in it"); is(!memcmp(r[0], r[1], N), "the box and the list say the same"); if (old) is(!memcmp(r[0], r[2], N), "the old copy says the same");
        is(says(bx_box(&z, lo, n, o1, 4, at), "there already"), "a box is not laid over another"); const int64_t g = bx_got; e = bx_some(&z, q, m, o2, 4); is(!e && bx_got == g, "what is there is not fetched again"); printf("fetched %.1f MB, mean grey %.1f%s\n", (double)bx_got / 1e6, s / (double)N, old ? ", compared with the old copy" : ""); bx_close(&z);
    }
end: printf("box.h: %d checks, %d failed\n", all, bad); return bad > 0;
}
