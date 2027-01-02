/* reserved RESERVED.tsv LIST.tsv [DRY.tsv ..]: refuses a training list of the 3D ink net that comes into the prize's reserved regions (data/reserved.tsv: the first barred z of each scan)
   Every item of LIST: its scan must be in the file (one that is not has not been looked at) and be the one its CT's path and its text both name, at the file's level. On a scan with a barred part: labels only, no
   teachers' maps and no coarse CT, its label volumes on the CT's grid, and no crop of any cell that holds a label may reach the barred z (a crop of 192^3 at 9.6 um is centred anywhere in its cell of 128^3:
   to the cell's end, half a crop and 2 voxels). DRY.tsv, what the trainer drew (--dry): no crop drawn there reaches it either. Exit 1: refused; 2: not looked at to the end */
#include <ctype.h>
#include <dirent.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <zstd.h>
enum { C = 128, NC = 12, VOX = C * C * C };
typedef struct { char id[64], scroll[64], level[16]; long first; } rs_row;   /* first barred z; -1: nothing barred */
typedef struct { char *line, *w[NC]; int n; } rs_item;
static rs_row RS[1024]; static int RSN; static char RSE[1200];
static const char *rs_say(const char *f, ...) { va_list a; va_start(a, f); vsnprintf(RSE, sizeof RSE, f, a); va_end(a); return RSE; }
static _Noreturn void rs_die(const char *a, const char *b) { fflush(stdout); fprintf(stderr, "reserved: %s%s\n", a, b); exit(2); }
static int rs_split(char *l, char **w, int max) { int n = 0; l[strcspn(l, "\r\n")] = 0; for (char *t = l;; l = t + 1) { if (n == max) return max + 1; w[n++] = l; if (!(t = strchr(l, '\t'))) return n; *t = 0; } }
static int rs_digits(const char *s) { return *s && !s[strspn(s, "0123456789")]; }
static void rs_table(const char *f)
{
    FILE *h = fopen(f, "r"); char l[4096], *w[8]; int head = 1; if (!h) rs_die("cannot read ", f); RSN = 0;
    while (fgets(l, sizeof l, h)) { if (!strchr(l, '\n') && !feof(h)) rs_die("a line too long in ", f); if (*l == '#' || !l[strspn(l, " \t\r\n")]) continue; if (head) { head = 0; continue; }
        int n = rs_split(l, w, 8); rs_row r = {}; if (n != 7 || RSN == 1024 || strlen(w[0]) >= sizeof r.id || strlen(w[1]) >= sizeof r.scroll || strlen(w[4]) >= sizeof r.level || !(rs_digits(w[2]) || !strcmp(w[2], "none"))) rs_die("a row that is not good: ", l);
        for (int i = 0; i < RSN; i++) if (!strcmp(RS[i].id, w[0])) rs_die("a scan that stands there twice: ", l);
        strcpy(r.id, w[0]), strcpy(r.scroll, w[1]), strcpy(r.level, w[4]), r.first = *w[2] == 'n' ? -1 : strtol(w[2], nullptr, 10), RS[RSN++] = r; }
    if (ferror(h) || !RSN) rs_die("no rows in ", f); fclose(h);
}
static const rs_row *rs_find(const char *id) { for (int i = 0; i < RSN; i++) if (!strcmp(RS[i].id, id)) return RS + i; return nullptr; }
/* the one scan (20 and 12 digits) or fragment (/fragN/) a text names: 1; none: 0; more than one: 2 */
static int rs_scan(const char *s, char id[64]) { int n = 0; for (const char *p = s; *p; p++) if (isdigit((unsigned char)*p) && (p == s || !isdigit((unsigned char)p[-1]))) { size_t k = strspn(p, "0123456789");
    if (k == 14 && !strncmp(p, "20", 2)) { if (!n) memcpy(id, p, 14), id[14] = 0, n = 1; else if (strncmp(id, p, 14)) n = 2; } p += k - 1; } return n; }
static int rs_frag(const char *s, char id[64]) { int n = 0; for (const char *p = s; (p = strstr(p, "/frag")); p++) { size_t k = strspn(p + 5, "0123456789"); if (!k || k > 9 || p[5 + k] != '/') continue;
    char t[64]; snprintf(t, sizeof t, "%.*s", (int)k + 4, p + 1); if (!n) strcpy(id, t), n = 1; else if (strcmp(id, t)) n = 2; } return n; }
static void rs_shape(const char *p, long s[3])
{
    static const char *q[] = {"zarr.json", ".zarray"}; char f[1200], b[65536];
    for (int i = 0; i < 2; i++) { snprintf(f, sizeof f, "%s/%s", p, q[i]); FILE *h = fopen(f, "rb"); if (!h) continue; b[fread(b, 1, sizeof b - 1, h)] = 0; fclose(h);
        char *t = strstr(b, "\"shape\""); if (!t || sscanf(t + 7, " : [ %ld , %ld , %ld ]", s, s + 1, s + 2) != 3 || s[0] < 1 || s[1] < 1 || s[2] < 1) rs_die("no shape in ", f); return; }
    rs_die("no array at ", p);
}
static long rs_reach(double cellend, double um) { return (long)ceil(cellend + .5 * 9.6 / um * 192 + 2); }
/* the highest z with a label in a zarr of 128^3 zstd chunks named z.y.x; every chunk of its highest rows is read until one holds a label */
static int rs_up(const void *a, const void *b) { long x = **(long *const *)a, y = **(long *const *)b; return (x < y) - (x > y); }
static long rs_top(const char *p)
{
    DIR *d = opendir(p); long (**F)[3] = nullptr; size_t n = 0, m = 0; if (!d) rs_die("no folder ", p);
    for (struct dirent *e; (e = readdir(d));) { long z, y, x; char t[64]; if (sscanf(e->d_name, "%ld.%ld.%ld", &z, &y, &x) != 3 || z < 0 || y < 0 || x < 0 || (snprintf(t, sizeof t, "%ld.%ld.%ld", z, y, x), strcmp(t, e->d_name))) continue;
        if (n == m && !(F = realloc(F, (m = 2 * m + 64) * sizeof *F))) rs_die("no memory", ""); if (!(F[n] = malloc(sizeof **F))) rs_die("no memory", ""); (*F[n])[0] = z, (*F[n])[1] = y, (*F[n++])[2] = x; }
    closedir(d); if (n) qsort(F, n, sizeof *F, rs_up); long hi = -1, row = -1; static unsigned char in[VOX + VOX / 8], out[VOX];
    for (size_t i = 0; i < n; i++) { long *c = *F[i]; if (hi >= 0 && c[0] != row) break; row = c[0]; char f[1300]; snprintf(f, sizeof f, "%s/%ld.%ld.%ld", p, c[0], c[1], c[2]); FILE *h = fopen(f, "rb"); if (!h) rs_die("cannot read ", f);
        size_t k = fread(in, 1, sizeof in, h); if (ferror(h) || k == sizeof in) rs_die("cannot read ", f); fclose(h); k = ZSTD_decompress(out, VOX, in, k); if (ZSTD_isError(k) || k != VOX) rs_die("no chunk of 128^3: ", f);
        long v = VOX - 1; while (v >= 0 && !out[v]) v--; if (v >= 0 && row * C + v / (C * C) > hi) hi = row * C + v / (C * C); }
    for (size_t i = 0; i < n; i++) free(F[i]); free(F); if (hi < 0) rs_die("no label in ", p); return hi;
}
static int rs_names(const char *text, const char *scroll) { size_t k = strlen(scroll); for (const char *p = text; (p = strstr(p, scroll)); p++) if (!isalnum((unsigned char)p[k])) return 1; return 0; }   /* (PHerc0490 is not PHerc0490A) */
/* what is wrong with an item, or null; *row: its scan's line; *seen: what was seen on a scan with a barred part */
static const char *rs_check(const rs_item *q, const rs_row **row, const char **seen)
{
    char a[64] = "", t[64] = "", f[64] = ""; *row = nullptr, *seen = nullptr; if (q->n < 8) return "a line that is not whole";
    int na = rs_scan(q->w[1], a), nt = rs_scan(q->w[7], t), nf = rs_frag(q->w[1], f); char *s = na ? a : nf ? f : t;
    if (na > 1 || nf > 1 || (na && nf) || (!na && !nf && nt != 1) || (na && (nt != 1 || strcmp(a, t)))) return "which scan? its path and its text do not name one and the same";
    const rs_row *r = *row = rs_find(s); if (!r) return rs_say("scan %s is not in the file: not looked at", s);
    if (!rs_names(q->w[7], r->scroll)) return rs_say("scan %s is %s's, its text says otherwise", s, r->scroll);
    char p[1024]; if (snprintf(p, sizeof p, "%s", q->w[1]) >= (int)sizeof p) return "a path too long"; for (size_t k = strlen(p); k && p[k - 1] == '/';) p[--k] = 0; char *l = strrchr(p, '/'); l = l ? l + 1 : p;
    if (!nf && strcmp(l, r->level)) return rs_say("not level %s", r->level);
    if (r->first < 0) return nullptr;
    if (!r->first) return "barred whole";
    if (strcmp(q->w[2], "-") || strcmp(q->w[3], "-") || q->n < 9 || !strcmp(q->w[8], "-") || !*q->w[8]) return "a scan with a barred part takes labels alone, no maps and no coarse CT";
    char *e; double um = strtod(q->w[6], &e); if (*e || !(um > 0)) return "no voxel size";
    long n[3], m[3], hi = 0, tops = 0; rs_shape(q->w[1], n); char v[4096]; if (snprintf(v, sizeof v, "%s", q->w[8]) >= (int)sizeof v) return "too many labels";
    for (char *x = v, *c; x; x = c) { if ((c = strchr(x, ','))) *c++ = 0; rs_shape(x, m); long k = lround((double)n[0] / m[0]); if (k < 1) k = 1;
        for (int i = 0; i < 3; i++) if (m[i] != (n[i] + k - 1) / k) return rs_say("%s is not on the CT's grid", x);
        long z = rs_top(x) * k + k - 1, h = rs_reach((z / C + 1) * C, um); if (z > tops) tops = z; if (h > hi) hi = h; }
    *seen = rs_say("barred from z %ld, labels up to %ld, crops can reach %ld", r->first, tops, hi); return tops < r->first && hi <= r->first ? nullptr : *seen;
}
#ifndef RESERVED_TEST
int main(int c, char **v)
{
    static rs_item R[65536]; int n = 0, bad = 0, open = 0; long drawn = 0; if (c < 3) { fprintf(stderr, "reserved RESERVED.tsv LIST.tsv [DRY.tsv ..]\n"); return 2; }
    rs_table(v[1]); FILE *h = fopen(v[2], "r"); static char l[16384]; if (!h) rs_die("cannot read ", v[2]);
    while (fgets(l, sizeof l, h)) { if (!strchr(l, '\n') && !feof(h)) rs_die("a line too long in ", v[2]); if (*l == '#' || !l[strspn(l, " \t\r\n")]) continue; if (n == 65536) rs_die("too many items in ", v[2]);
        if (!(R[n].line = strdup(l))) rs_die("no memory", ""); R[n].n = rs_split(R[n].line, R[n].w, NC); if (R[n].n > NC) rs_die("too many columns: ", R[n].w[0]);
        for (int i = 0; i < n; i++) if (!strcmp(R[i].w[0], R[n].w[0])) rs_die("a name that stands there twice: ", R[n].w[0]); n++; }
    if (ferror(h) || !n) rs_die("an empty list: ", v[2]); fclose(h);
    for (int i = 0; i < n; i++) { const rs_row *r; const char *s, *e = rs_check(R + i, &r, &s); if (e) printf("reserved: %s: REFUSED: %s\n", R[i].w[0], e), bad = 1; else if (s) printf("reserved: %s: %s: ok\n", R[i].w[0], s); else open++; }
    for (int k = 3; k < c; k++) { if (!(h = fopen(v[k], "r"))) rs_die("cannot read ", v[k]);
        while (fgets(l, sizeof l, h)) { char *w[64]; if (!l[strspn(l, " \t\r\n")]) continue; if (rs_split(l, w, 64) < 3 || !rs_digits(w[2])) rs_die("a drawn crop that is none: ", v[k]); int i = 0; while (i < n && strcmp(R[i].w[0], w[1])) i++; if (i == n) rs_die("drawn, but not in the list: ", w[1]);
            const rs_row *r; char id[64]; int f = rs_frag(R[i].w[1], id) || rs_scan(R[i].w[1], id) || rs_scan(R[i].w[7], id); r = f ? rs_find(id) : nullptr; drawn++;
            if (!r || (r->first >= 0 && rs_reach(atol(w[2]) + C, atof(R[i].w[6])) > r->first)) printf("reserved: %s: REFUSED: a crop drawn at z %s\n", w[1], w[2]), bad = 1; }
        if (ferror(h)) rs_die("cannot read ", v[k]); fclose(h); }
    printf("reserved: %d items, %d on scans without a barred part, %ld drawn crops: %s\n", n, open, drawn, bad ? "FAILED" : "ok"); return bad;
}
#endif
