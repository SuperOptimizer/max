/* forbid.h: ground that nobody may learn from (docs/forbidden.md). Two tables are asked, one after the other: data/forbidden.tsv for every use, data/heldout-ink.tsv too for `ink`, and for ink on
   PHercParis3 data/holdout-p3.txt.gz; places that are told nowhere in this repository lie in a table that HELDOUT_PRIVATE names (or ~/ink/private/heldout-ink.tsv) and then speak instead of the row
   that bars their scroll whole.    const char *why = fb_open("ink", "data"); if (why) stop;   why = fb_ask("ink", scroll, scan, lo, hi, reach); null: free
   lo, hi: level 0 voxels of that scan, z y x, the first corner and the one past the last; scan: its 14 digits (what follows a - or . is cut off). reach: so many voxels past the box are read too, which
   counts at a bar without an end (the prize's). A table that is missing, cut, or holds a use or a row that is not good opens nothing: everything is refused. */
#ifndef FORBID_H
#define FORBID_H
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <zlib.h>
typedef struct { char use[72], scroll[32], scan[40], *why; double lo[3], hi[3], m; int t; } fb_row;
static fb_row *FB; static int FBN, FBT, (*FB3)[6], FB3N, FBpriv; static char FBerr[400];
#define FB_USES ",ink,wind,v3,paint,look,run,judge2,fibre,"
#define FB_JUDGE2 ",PHerc0125,PHerc0175B,PHerc0257,PHerc0268,PHerc0483A,PHerc0490A,PHerc0490B,PHerc0813,PHerc1203,"   /* the second judge's places lie on these scrolls alone */
static int fb_has(const char *list, const char *x) { char u[80]; return snprintf(u, sizeof u, ",%s,", x) < (int)sizeof u && *x && strstr(list, u); }
static int fb_num(const char *s, double none, double *x) { char *e; if (!strcmp(s, "-")) return *x = none, 1; *x = strtod(s, &e); return e != s && !*e && isfinite(*x); }
static const char *fb_bad(const char *f, const char *why, const char *l) { snprintf(FBerr, sizeof FBerr, "forbid: %s: %s%s%.120s: nothing may be used", f, why, l ? ": " : "", l ? l : ""); FBN = FBT = 0; return FBerr; }
static const char *fb_table(const char *path)
{
    FILE *f = fopen(path, "r"); char l[2048], was[2048]; int end = -1, n0 = FBN, looked = 0, head = 0; if (!f) return fb_bad(path, "is not there", 0);
    while (fgets(l, sizeof l, f)) {
        l[strcspn(l, "\r\n")] = 0; if (*l == '#') { if (sscanf(l, "# end %d", &end) == 1 && end != FBN - n0) break; continue; }
        if (!strncmp(l, "not_for\t", 8)) { head = 1; continue; }
        if (end >= 0) { end = -1; break; }   /* (rows after the end) */
        char *w[13]; int n = 0; strcpy(was, l); for (char *p = l; p && n < 13;) { w[n++] = p; if ((p = strchr(p, '\t'))) *p++ = 0; }
        fb_row r = {.t = FBT}; double um = 1, round; if (n != 12 || strlen(w[0]) > 64 || strlen(w[1]) > 31 || strlen(w[2]) > 36 || !*w[1] || !*w[2]) return fclose(f), fb_bad(path, "a row that is not good", was);
        snprintf(r.use, sizeof r.use, ",%s,", w[0]), strcpy(r.scroll, w[1]), strcpy(r.scan, w[2]), r.why = strdup(w[11]);
        if (strcmp(w[0], "-")) { char u[72]; strcpy(u, w[0]); for (char *p = strtok(u, ","); p; p = strtok(0, ",")) if (!fb_has(FB_USES, p)) return fclose(f), fb_bad(path, "a use nobody knows", was); } else looked++;
        for (int k = 0; k < 3; k++) if (!fb_num(w[4 + k], -INFINITY, &r.lo[k]) || !fb_num(w[7 + k], INFINITY, &r.hi[k])) return fclose(f), fb_bad(path, "a corner that is no number", was);
        if (!fb_num(w[10], 0, &round) || !fb_num(w[3], 0, &um) || round < 0 || (round > 0 && !(um > 0))) return fclose(f), fb_bad(path, "a row that is not good", was);
        r.m = round > 0 ? round / um : 0; if (!(FBN & 1023)) { FB = realloc(FB, sizeof *FB * (size_t)(FBN + 1024)); if (!FB) return fclose(f), fb_bad(path, "no memory", 0); } FB[FBN++] = r;
    }
    fclose(f); if (!head || !looked || end != FBN - n0) return fb_bad(path, "is not whole", 0);
    FBT++; return 0;
}
static const char *fb_open(const char *use, const char *data)
{
    char p[600]; const char *e = getenv("FORBIDDEN"), *y; FBN = FBT = FB3N = FBpriv = 0; if (!fb_has(FB_USES, use)) return fb_bad(use, "a use nobody knows", 0);
    snprintf(p, sizeof p, "%s/forbidden.tsv", data); if ((y = fb_table(e ? e : p))) return y;
    if (strcmp(use, "ink")) return 0;
    e = getenv("HELDOUT_INK"), snprintf(p, sizeof p, "%s/heldout-ink.tsv", data); if ((y = fb_table(e ? e : p))) return y;
    e = getenv("HELDOUT_PRIVATE"); const char *h = getenv("USERPROFILE"); if (!h) h = getenv("HOME"); snprintf(p, sizeof p, "%s/ink/private/heldout-ink.tsv", h ? h : ""); if (e) snprintf(p, sizeof p, "%s", e);
    FILE *f = fopen(p, "r"); if (f) { fclose(f); FBpriv = 1; if ((y = fb_table(p))) return y; }
    snprintf(p, sizeof p, "%s/holdout-p3.txt.gz", data); gzFile g = gzopen(p, "rb"); char l[2048]; if (!g) return fb_bad(p, "is not there", 0);
    FB3 = malloc(sizeof *FB3 * 70000); while (gzgets(g, l, sizeof l)) if (*l != '#') { int *b = FB3[FB3N]; if (FB3N == 69999 || sscanf(l, "%d %d %d %d %d %d", b, b + 1, b + 2, b + 3, b + 4, b + 5) != 6) { FB3N = 0; break; } FB3N++; }
    gzclose(g); return FB3N == 69171 ? 0 : fb_bad(p, "is not whole", 0);
}
/* why the box may not be used for that, or null */
static const char *fb_ask(const char *use, const char *scroll, const char *scan, const double lo[3], const double hi[3], double reach)
{
    char id[40]; snprintf(id, sizeof id, "%.*s", (int)strcspn(scan, "-."), scan); const int ink = !strcmp(use, "ink"); if (FBT < (ink ? 2 : 1)) return "the tables have not been read";
    if (!fb_has(FB_USES, use)) return "a use nobody knows"; for (int k = 0; k < 3; k++) if (!(lo[k] < hi[k])) return "no box";
    for (int t = 0; t < FBT; t++) {
        int seen = 0; const char *y = 0;
        for (int i = 0; i < FBN && !y; i++) { const fb_row *r = &FB[i]; if (r->t != t || strcmp(r->scroll, scroll)) continue;
            if (!strcmp(r->use, ",-,")) { seen |= !strcmp(r->scan, id); continue; }
            if (!fb_has(r->use, use)) continue;
            if (!strcmp(r->scan, "*")) { if (!(t == 1 && FBpriv && !strcmp(scroll, "PHerc1218"))) y = r->why; continue; }
            if (strcmp(r->scan, id)) continue;
            int in = 1; for (int k = 0; k < 3; k++) in &= lo[k] < r->hi[k] + r->m && hi[k] + (isinf(r->hi[k]) ? reach : 0) > r->lo[k] - r->m; if (in) y = r->why; }
        if (y) return y; if (!seen) return "a scan nobody has looked at";
    }
    if (!strcmp(use, "judge2") && !fb_has(FB_JUDGE2, scroll)) return "not a scroll of the second judge";
    if (!ink || strcmp(scroll, "PHercParis3")) return 0;
    if (strcmp(id, "20260427095331")) return "PHercParis3's held-out stretches lie on another scan and no map to it is known";
    for (int i = 0; i < FB3N; i++) { const int *b = FB3[i]; if (b[0] < hi[0] && b[1] < hi[1] && b[2] < hi[2] && b[3] > lo[0] && b[4] > lo[1] && b[5] > lo[2]) return "ink evaluation: a held-out stretch of PHercParis3"; }
    return 0;
}
#endif
