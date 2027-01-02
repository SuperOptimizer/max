/* forbid NOT_FOR SCROLL SCAN z y x z y x [REACH]: may that box be used? Says free, or why not (exit 1). Corners in level 0 voxels, the second one past the last
   forbid NOT_FOR LIST: the same for a list, a box a line: SCROLL SCAN z y x z y x; exit 1 if one is barred
   Uses: ink wind v3 paint look run judge2 fibre (docs/forbidden.md). DATA: the folder of the tables, else data */
#include "../tools/forbid.h"
int main(int c, char **v)
{
    if (c != 3 && c != 10 && c != 11) { fprintf(stderr, "forbid NOT_FOR SCROLL SCAN z y x z y x [REACH] | forbid NOT_FOR LIST\n"); return 2; }
    const char *d = getenv("DATA"), *y = fb_open(v[1], d ? d : "data"); double a[6]; if (y) { fprintf(stderr, "%s\n", y); return 2; }
    if (c > 3) { for (int k = 0; k < 6; k++) if (!fb_num(v[4 + k], NAN, &a[k]) || isnan(a[k])) { fprintf(stderr, "forbid: %s is no number\n", v[4 + k]); return 2; } y = fb_ask(v[1], v[2], v[3], a, a + 3, c > 10 ? atof(v[10]) : 0); puts(y ? y : "free"); return !!y; }
    FILE *f = fopen(v[2], "r"); char l[600], s[40], i[200], x; int n = 0, bad = 0; if (!f) { fprintf(stderr, "forbid: %s is not there\n", v[2]); return 2; }
    while (fgets(l, sizeof l, f)) { if (*l == '#' || !l[strspn(l, " \t\r\n")]) continue;
        if (sscanf(l, "%39s %199s %lf %lf %lf %lf %lf %lf %c", s, i, a, a + 1, a + 2, a + 3, a + 4, a + 5, &x) != 8) { fprintf(stderr, "forbid: a line that is no box: %s", l); return 2; }
        n++; if ((y = fb_ask(v[1], s, i, a, a + 3, 0))) bad++, printf("%s\t%.*s\n", y, (int)strcspn(l, "\r\n"), l); }
    fclose(f); printf("%d boxes, %d barred\n", n, bad); return bad || !n;
}
