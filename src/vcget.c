/* vcget.c: a box, or a list of chunks, of a volcomp zarr on dl.ash2txt.org as a small zarr on the disk, its chunks as they are stored (nt_arr reads it). In place of tools/vcbox.py, with its arguments:
     vcget ZARR LEVEL Z Y X NZ NY NX OUT [--threads N (6)] [--test] [--reading]      ZARR: SCROLL/volumes/NAME.zarr; the box in that level's voxels, widened to whole chunks; OUT/box.txt says where it lies
     vcget ZARR LEVEL --list FILE OUT [..]                                           the chunks named in FILE (z y x a line, counted in chunks), in a zarr of the scan's own size; shards that are there are kept
     vcget ZARR LEVEL --bar                                                          the first plane that is barred at that level, or none
   What is reserved: data/reserved.tsv, see tools/box.h. --test: the test scroll too. --reading: the reserved part too, only into an OUT with RESERVED in its path, for pictures, sections and unrolling, never for a net.
   Ends with 0; 1: something went wrong; 3: refused (reserved, the test scroll, or a scan that is not in the table) */
#include <time.h>
#include "../tools/box.h"
static int bad(const char *e) { fprintf(stderr, "vcget: %s\n", e); return strstr(e, "reserved") || strstr(e, "RESERVED") || strstr(e, "test scroll") || strstr(e, "not looked at") ? 3 : 1; }
int main(int c, char **v)
{
    int threads = 6, flags = 0, n = 0; char *a[16]; const char *list = nullptr; int bar = 0;
    for (int i = 1; i < c; i++) if (!strcmp(v[i], "--test")) flags |= BX_TEST; else if (!strcmp(v[i], "--reading")) flags |= BX_READING; else if (!strcmp(v[i], "--bar")) bar = 1; else if (!strcmp(v[i], "--threads") && i + 1 < c) threads = atoi(v[++i]); else if (!strcmp(v[i], "--list") && i + 1 < c) list = v[++i]; else if (n < 16 && strncmp(v[i], "--", 2)) a[n++] = v[i]; else return fprintf(stderr, "vcget: %s?\n", v[i]), 2;
    if (n != (bar ? 2 : list ? 3 : 9)) return fprintf(stderr, "vcget ZARR LEVEL Z Y X NZ NY NX OUT | ZARR LEVEL --list FILE OUT | ZARR LEVEL --bar  [--threads N] [--test] [--reading]\n"), 2;
    char u[700]; while (*a[0] == '/') a[0]++; size_t l = strlen(a[0]); while (l && a[0][l - 1] == '/') a[0][--l] = 0;
    if (!strstr(a[0], "/volumes/") || snprintf(u, sizeof u, "%s%s/%s", strncmp(a[0], "http", 4) ? "https://dl.ash2txt.org/community-uploads/forrest/volcomp/" : "", a[0], a[1]) >= (int)sizeof u) return bad("ZARR: SCROLL/volumes/NAME.zarr");
    if (bar) { int64_t b; const char *e = bx_bar(u, atoi(a[1]), &b); if (e) return bad(e); b == INT64_MAX ? printf("none\n") : printf("%lld\n", (long long)b); return 0; }
    const char *out = a[n - 1], *e; struct timespec t0, t1; clock_gettime(CLOCK_MONOTONIC, &t0); static bx z; if ((e = bx_open(&z, u, flags))) return bad(e);
    if ((flags & BX_READING) && !strstr(out, "RESERVED")) return bad("--reading: OUT must have RESERVED in its path");
    int64_t at[3] = {0};
    if (list) {
        FILE *f = fopen(list, "r"); if (!f) return bad("cannot read the list"); int64_t (*q)[3] = nullptr, m = 0, cap = 0, past = 0; long long x[3]; char s[200];
        while (fgets(s, sizeof s, f)) { if (s[strspn(s, " \t\r\n")] == 0) continue; if (sscanf(s, "%lld %lld %lld", x, x + 1, x + 2) != 3) return bad("a line of the list that is not z y x"); if (m == cap) { q = realloc(q, 24 * (size_t)(cap = 2 * cap + 1024)); if (!q) return bad("out of memory"); } if (x[0] * z.c >= z.n[0] || x[1] * z.c >= z.n[1] || x[2] * z.c >= z.n[2]) { past++; continue; } for (int k = 0; k < 3; k++) q[m][k] = x[k]; m++; }
        fclose(f); if (past) fprintf(stderr, "vcget: %lld chunks of the list lie past the end of the scan: left out\n", (long long)past); e = bx_some(&z, q, m, out, threads);
    } else { int64_t o[3], s[3]; for (int k = 0; k < 3; k++) o[k] = atoll(a[2 + k]), s[k] = atoll(a[5 + k]); e = bx_box(&z, o, s, out, threads, at); }
    if (e) return bad(e);
    clock_gettime(CLOCK_MONOTONIC, &t1); printf("%s level %s%s at %lld %lld %lld: %lld chunks in %lld shards, %.1f MB, %.0f s\n", a[0], a[1], list ? ", a list," : "", (long long)at[0], (long long)at[1], (long long)at[2], (long long)BXW.chunks, (long long)BXW.shards, (double)bx_got / 1e6, difftime(t1.tv_sec, t0.tv_sec));
    return 0;
}
