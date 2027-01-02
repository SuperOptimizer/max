/* layers: looks into an unwrapped scroll through the layers of its scan. The scan, the surface and the ink pictures come over the web as they are needed; the card cuts the layers and blends them.
     layers [--seg volcomp/SCROLL/segments/NAME] [--at X,Y] [--zoom Z] [--set NAME=VALUE]..      (README.md tells the rest) */
#include "app.h"
#include <dirent.h>

/* ---- the settings ---- */
enum { S_ON, S_MODE, S_FRONT, S_BEHIND, S_REV, S_STEP, S_ISO, S_AMIN, S_AMAX, S_ATHR, S_MAT, S_EXT, S_EMI, S_AMB, S_TGAM, S_AZ, S_TILT, S_PERSP, S_WSC, S_LIGHT, S_LDIR, S_BEGIN, S_LIMITS, S_WLO, S_WHI, S_AUTO, S_GAMMA, S_MAP, S_INV, S_EVEN, S_NEAR, S_DET, S_INK, S_OOP, S_OLO, S_OHI, S_OINT, S_OMAP, S_BLINK, S_ROLL, S_BRID, S_N };
typedef struct { const char *id, *name; float lo, hi, def, step; const char *fmt; } Set;
static const Set set[S_N] = {
  [S_ON] = {"composite", "Composite (C)", 0, 1, 1, 1, ""}, [S_MODE] = {"mode", "", 0, 9, 0, 1, ""}, [S_FRONT] = {"front", "Layers in front", 0, 64, 4, 1, "%.0f"}, [S_BEHIND] = {"behind", "Layers behind", 0, 64, 4, 1, "%.0f"}, [S_REV] = {"reverse", "Reverse direction", 0, 1, 0, 1, ""}, [S_STEP] = {"step", "Layer spacing", .25f, 4, 1, .25f, "%.2f voxel"},
  [S_ISO] = {"iso", "Leave out below (ISO cutoff)", 0, 255, 0, 1, "%.0f"}, [S_AMIN] = {"alpha-min", "Alpha min", 0, 255, 90, 1, "%.0f"}, [S_AMAX] = {"alpha-max", "Alpha max", 0, 255, 220, 1, "%.0f"}, [S_ATHR] = {"alpha-threshold", "Alpha threshold", 0, 10000, 9950, 10, "%.0f"}, [S_MAT] = {"material", "Material (opacity)", 0, 255, 128, 1, "%.0f"},
  [S_EXT] = {"extinction", "Extinction", 0, 10, 1.5f, .05f, "%.2f"}, [S_EMI] = {"emission", "Emission", 0, 10, 1.5f, .05f, "%.2f"}, [S_AMB] = {"ambient", "Ambient", 0, 1, .1f, .01f, "%.2f"}, [S_TGAM] = {"transfer-gamma", "Gamma of the opacity", .1f, 5, 1.5f, .05f, "%.2f"}, [S_AZ] = {"azimuth", "Azimuth", -180, 180, 0, 1, "%.0f°"}, [S_TILT] = {"tilt", "Tilt", 0, 80, 0, 1, "%.0f°"}, [S_PERSP] = {"perspective", "Perspective", 0, 1, 0, .01f, "%.2f"}, [S_WSC] = {"w-scale", "W scale", .1f, 20, 2.5f, .1f, "%.1f×"},
  [S_LIGHT] = {"light", "Raking light", 0, 1, .6f, .01f, "%.2f"}, [S_LDIR] = {"light-from", "Light from", 0, 360, 225, 5, "%.0f°"}, [S_BEGIN] = {"surface-at", "Surface begins at", 0, 255, 105, 1, "%.0f"}, [S_LIMITS] = {"limits", "Find these limits by itself", 0, 1, 1, 1, ""},
  [S_WLO] = {"black", "Window low", 0, 255, 90, 1, "%.0f"}, [S_WHI] = {"white", "Window high", 0, 255, 180, 1, "%.0f"}, [S_AUTO] = {"auto", "Window by itself (A)", 0, 1, 1, 1, ""}, [S_GAMMA] = {"gamma", "Gamma", .2f, 4, 1, .05f, "%.2f"}, [S_MAP] = {"map", "Colour map", 0, 4, 1, 1, ""}, [S_INV] = {"invert", "Invert (I)", 0, 1, 0, 1, ""}, [S_EVEN] = {"even", "Even out brightness", 0, 1, 0, .05f, "%.2f"}, [S_NEAR] = {"nearest", "Nearest voxel", 0, 1, 0, 1, ""}, [S_DET] = {"detail", "Detail", -1, 2, 1, 1, "%+.0f"},
  [S_INK] = {"ink", "Show the ink (space)", 0, 1, 1, 1, ""}, [S_OOP] = {"ink-opacity", "Opacity", 0, 1, .5f, .01f, "%.2f"}, [S_OLO] = {"ink-low", "Window low", 0, 255, 90, 1, "%.0f"}, [S_OHI] = {"ink-high", "Window high", 0, 255, 200, 1, "%.0f"}, [S_OINT] = {"ink-as-alpha", "Strength as opacity", 0, 1, 1, 1, ""}, [S_OMAP] = {"ink-map", "Colour of the ink", 0, 8, 0, 1, ""}, [S_BLINK] = {"ink-blink", "Blink (B)", 0, 1, 0, 1, ""}, [S_ROLL] = {"rolled", "", 0, 1, 0, 1, ""}, [S_BRID] = {"bridged", "Tint bridged ground", 0, 1, 1, 1, ""}};
static float P[S_N];
static const char *const modes[10] = {"Maximum", "Mean", "Minimum", "Median", "Alpha", "Beer-Lambert", "Volumetric", "Relief", "Peak", "Mid-grey"};
static const char *const about[10] = {"The brightest voxel of the layers. Dense ink stands out.", "The mean of the layers.", "The darkest voxel of the layers.", "The middle value of the layers.", "Front to back; brighter voxels are more solid.", "Light that is swallowed and given off on its way in.", "A solid body of layers, tilted by dragging with the right button.", "The first surface that is met, lit from the side.", "The brightest voxel less the mean: what stands out from its depth.", "The voxel nearest to middle grey."};
static const char *const basemaps[5] = {"Grey", "Papyrus", "Fire", "Viridis", "Magma"}, *const inkmaps[9] = {"Cyan", "Red", "Green", "Blue", "Yellow", "Magenta", "Fire", "Viridis", "Magma"}; static const u8 inkrow[9] = {5, 6, 7, 8, 9, 10, 2, 3, 4};
static void colours(void) {
  static u8 m[16 * 256 * 4]; static const float vi[7][3] = {{.27773f, .00541f, .3341f}, {.10509f, 1.40461f, 1.38459f}, {-.33086f, .21485f, .0951f}, {-4.63423f, -5.7991f, -19.33244f}, {6.22827f, 14.17993f, 56.69055f}, {4.77638f, -13.74515f, -65.35303f}, {-5.43546f, 4.64585f, 26.31244f}}, ma[7][3] = {{-.00214f, -.00075f, -.00539f}, {.25166f, .67752f, 2.49403f}, {8.35372f, -3.57772f, .31447f}, {-27.66873f, 14.26473f, -13.64921f}, {52.17614f, -27.94361f, 12.94417f}, {-50.76853f, 29.04658f, 4.23415f}, {18.65571f, -11.48977f, -5.60196f}}; static const u8 tint[6][3] = {{30, 190, 255}, {255, 50, 40}, {60, 230, 90}, {70, 110, 255}, {255, 225, 40}, {255, 70, 230}};
  for (int r = 0; r < 16; r++) for (int i = 0; i < 256; i++) { const float t = (float)i / 255; float c[3] = {t, t, t}; if (r == 1) { static const float s[5][3] = {{.05f, .03f, .02f}, {.3f, .19f, .11f}, {.62f, .45f, .29f}, {.88f, .75f, .56f}, {1, .97f, .88f}}; const int k = MIN(3, (int)(t * 4)); for (int a = 0; a < 3; a++) c[a] = s[k][a] + (s[k + 1][a] - s[k][a]) * (t * 4 - (float)k); } else if (r == 2) c[0] = t * 2.65f, c[1] = t * 2.65f - 1, c[2] = t * 4 - 3; else if (r == 3 || r == 4) for (int a = 0; a < 3; a++) { c[a] = 0; for (int k = 6; k >= 0; k--) c[a] = c[a] * t + (r == 3 ? vi : ma)[k][a]; } else if (r >= 5 && r < 11) for (int a = 0; a < 3; a++) c[a] = (float)tint[r - 5][a] / 255; u8 *o = m + (r * 256 + i) * 4; for (int a = 0; a < 3; a++) o[a] = (u8)(clampf(c[a], 0, 1) * 255 + .5f); o[3] = 255; }
  gpu_maps(m);
}

/* ---- what there is: scrolls, unwraps, ink nets; read by a thread of its own ---- */
typedef struct { int k; double from, w; } Strip;
typedef struct { char name[24]; int r, c, h, w; } Sheet;
typedef struct Seg { char scroll[80], name[200], path[400], err[200]; Vol *v; Surf *s; int lv, top, h, nst, nnet; double um, f, end; Strip st[80]; char net[16][80]; const char *netp[17]; char dir[16][60]; signed char side[16]; bool bright[16], mirror[16]; Sheet *sh; const char **shp; int nsh; bool reserved, flat; } Seg;   /* um: of the level the unwrap was made on; f: pixels of the ink pictures (18.724 um) to a node; end: of the strip in them; flat: single sheets side by side, sh: each in nodes. dir, side: an ink net's folder and, of single sheets, 1 forward or 2 reverse; bright: its pictures show ink bright; mirror: they are turned left to right */
#define INKUM 18.724
typedef struct { char **s; int n; } List;
static char *dup(const char *s) { const size_t n = strlen(s) + 1; return memcpy(malloc(n), s, n); }
static List listing(const char *path, double age) {   /* the names in a folder of the mirror, a folder with / at its end */
  List l = {0}; size_t n; char *b = (char *)web_kept(path, &n, age); int cap = 0; if (!b) return l;
  for (char *p = b; (p = strstr(p, "href=\"")); ) { p += 6; char *e = strchr(p, '"'); if (!e) break; if (*p != '.' && *p != '/' && *p != '?' && e > p && !memchr(p, '?', (size_t)(e - p))) { if (l.n == cap) l.s = realloc(l.s, (size_t)(cap = cap ? 2 * cap : 64) * sizeof *l.s); *e = 0; l.s[l.n++] = dup(p); *e = '"'; } p = e; }
  free(b); return l;
}
static void unlist(List *l) { for (int i = 0; i < l->n; i++) free(l->s[i]); free(l->s); *l = (List){0}; }
static pthread_mutex_t lm = PTHREAD_MUTEX_INITIALIZER; static pthread_cond_t lc = PTHREAD_COND_INITIALIZER; static List scrolls, segs; static char ask_scroll[80], ask_seg[400], got_scroll[80]; static Seg *fresh; static char libsay[200] = "Reading the list of scrolls";
static void say(const char *s) { pthread_mutex_lock(&lm); snprintf(libsay, sizeof libsay, "%s", s); pthread_mutex_unlock(&lm); wake(); }
static int by_day(const void *a, const void *b) { const char *p = *(char *const *)a, *q = *(char *const *)b; const bool rp = strstr(p, "RESERVED") != 0, rq = strstr(q, "RESERVED") != 0; if (rp != rq) return rp - rq; const char *x = strstr(p, "-20"), *y = strstr(q, "-20"); const int c = strncmp(y ? y : "", x ? x : "", 9); return c ? c : strcmp(q, p); }
static bool strip_json(Seg *g) {
  char f[500]; size_t n; snprintf(f, sizeof f, "%s/ct/ct.json", g->path); char *b = (char *)web_kept(f, &n, 86400), *q; double v; if (!b) return false;
  g->top = json_num(b, "top", &v) ? (int)v : 84; if (json_num(b, "h", &v)) g->h = (int)v; if (json_num(b, "f", &v)) g->f = v;
  const char *a = json_at(b, "from"), *c = json_at(b, "strips"); while (a && *a && *a != '}' && g->nst < 80) { const char *k = strchr(a, '"'), *e = strchr(a, '}'); if (!k || (e && e < k)) break; const int i = (int)strtol(k + 1, &q, 10); if (*q == '"') q++; while (*q == ':' || *q == ' ') q++; g->st[g->nst++] = (Strip){i, strtod(q, &q), 0}; a = q; }
  while (c && *c && *c != '}') { const char *k = strchr(c, '"'), *e = strchr(c, '}'); if (!k || (e && e < k)) break; const int i = (int)strtol(k + 1, &q, 10); if (*q == '"') q++; while (*q == ':' || *q == ' ') q++; v = strtod(q, &q); for (int j = 0; j < g->nst; j++) if (g->st[j].k == i) g->st[j].w = v; c = q; }
  for (int j = 0; j < g->nst; j++) g->end = MAX(g->end, g->st[j].from + g->st[j].w * g->f);
  free(b); return g->nst > 0;
}
static void net_add(Seg *g, const char *name, int k) {   /* an ink net's folder: only if it has pictures that can be laid over; its README says whether ink is bright in them */
  char f[600]; snprintf(f, sizeof f, "%s/ink/%.*s/", g->path, k, name); List l = listing(f, 1800); int has = 0; for (int i = 0; i < l.n; i++) { const char *s = l.s[i]; int q; if (!g->flat) has |= !strncmp(s, "ink-", 4) && s[4] >= '0' && s[4] <= '9'; else if (*s == 's' && sscanf(s + 1, "%d-", &q) == 1) has |= strstr(s, "-forward.jpg") ? 1 : strstr(s, "-reverse.jpg") ? 2 : 0; } unlist(&l); if (!has) return;
  size_t n; snprintf(f, sizeof f, "%s/ink/%.*s/README.md", g->path, k, name); char *b = (char *)web_kept(f, &n, 86400); const bool br = b && strstr(b, "so ink is bright"), mi = b && strstr(b, "`reverse` is flipped left to right"); free(b);
  for (int s = g->flat ? 1 : 0; s <= (g->flat ? 2 : 0) && g->nnet < 16; s++) { if (s && !(has & s)) continue; const int i = g->nnet++; snprintf(g->dir[i], sizeof g->dir[i], "%.*s", k, name); snprintf(g->net[i], sizeof g->net[i], "%s%s", g->dir[i], s == 1 ? ", forward" : s == 2 ? ", reverse" : ""); g->side[i] = (signed char)s, g->bright[i] = br, g->mirror[i] = s == 2 && mi; }
}
static Seg *seg_open(const char *path) {
  Seg *g = calloc(1, sizeof *g); snprintf(g->path, sizeof g->path, "%s", path); const char *a = strchr(path, '/'), *b = a ? strchr(a + 1, '/') : 0, *e = strrchr(path, '/'); if (!b) { snprintf(g->err, sizeof g->err, "Not an unwrap: %.150s", path); return g; } snprintf(g->scroll, sizeof g->scroll, "%.*s", (int)(b - a - 1), a + 1); snprintf(g->name, sizeof g->name, "%s", e + 1); g->reserved = strstr(path, "RESERVED") != 0;
  char f[600], scan[500] = "", core[20] = ""; snprintf(f, sizeof f, "%s/", path); List l = listing(f, 1800); i64 size = 0; char sfc[300] = ""; bool ink = false; for (int i = 0; i < l.n; i++) { const size_t n = strlen(l.s[i]); if (n > 4 && !strcmp(l.s[i] + n - 4, ".sfc")) snprintf(sfc, sizeof sfc, "%s", l.s[i]); ink |= !strcmp(l.s[i], "ink/"); } unlist(&l); if (*sfc) { snprintf(f, sizeof f, "%s/%s", path, sfc); size = web_size(f); }
  if (!*sfc || size <= 0) { snprintf(g->err, sizeof g->err, "This unwrap has no surface in one file yet"); return g; }
  size_t n; snprintf(f, sizeof f, "%s/strip.json", path); char *s = (char *)web_kept(f, &n, 86400); g->um = 0; if (s) { json_str(s, "scan", scan, sizeof scan), json_str(s, "core", core, sizeof core), json_num(s, "um", &g->um); free(s); }
  snprintf(f, sizeof f, "%s/%s %lld", path, sfc, (long long)size); g->s = surf_open(f, !*core || !strcmp(core, "-n") ? 1 : -1); if (!g->s) { snprintf(g->err, sizeof g->err, "The surface could not be read"); return g; }
  if (!*scan && *g->s->volume) { const char *a = g->s->volume; if (strchr(a, '/')) snprintf(scan, sizeof scan, "volcomp/%s/%d", a, g->s->level); else snprintf(scan, sizeof scan, "volcomp/%s/volumes/%s%s/%d", g->scroll, a, strstr(a, ".zarr") ? "" : ".zarr", g->s->level); }
  char *q = strstr(scan, "volcomp/"); if (!q) { snprintf(g->err, sizeof g->err, "Its scan is not among the packed ones"); return g; } char vp[500]; snprintf(vp, sizeof vp, "%s", q); while (*vp && vp[strlen(vp) - 1] == '/') vp[strlen(vp) - 1] = 0;
  char *t = strrchr(vp, '/'); g->lv = t ? atoi(t + 1) : 0; if (t) *t = 0; g->v = vol_open(vp); if (!g->v) { snprintf(g->err, sizeof g->err, "Its scan could not be read"); return g; }
  if (g->um <= 0) g->um = (g->s->um > 0 ? g->s->um : 8) * (1 << g->lv); g->f = g->s->every / (1 << g->lv) * g->um / INKUM; g->flat = !strip_json(g); if (g->flat) g->end = g->s->cols * g->f;
  if (g->flat) { snprintf(f, sizeof f, "%s/sheets-in-one.tsv", path); char *b = (char *)web_kept(f, &n, 86400); int cap = 0; for (char *l = b; l && *l; l = strchr(l, '\n') ? strchr(l, '\n') + 1 : 0) { Sheet t = {0}; if (sscanf(l, "%*d %23s %d %d %d %d", t.name, &t.r, &t.c, &t.h, &t.w) != 5 || t.w < 1 || t.h < 1) continue; if (g->nsh == cap) g->sh = realloc(g->sh, (size_t)(cap = cap ? 2 * cap : 64) * sizeof *g->sh); g->sh[g->nsh++] = t; } free(b); g->shp = calloc((size_t)g->nsh + 1, sizeof *g->shp); for (int i = 0; i < g->nsh; i++) g->shp[i] = g->sh[i].name; }
  if (ink) { snprintf(f, sizeof f, "%s/ink/", path); l = listing(f, 1800); for (int i = 0; i < l.n; i++) { const size_t k = strlen(l.s[i]); if (k > 1 && k < 60 && l.s[i][k - 1] == '/') net_add(g, l.s[i], (int)k - 1); } unlist(&l); }
  g->netp[0] = "None"; for (int i = 0; i < g->nnet; i++) g->netp[i + 1] = g->net[i]; return g;
}
static void *library(void *u) {
  (void)u; List l = listing("volcomp/", 3600), o = {0}; o.s = calloc((size_t)l.n + 1, sizeof *o.s); for (int i = 0; i < l.n; i++) { const size_t n = strlen(l.s[i]); if (n > 1 && l.s[i][n - 1] == '/') { l.s[i][n - 1] = 0; o.s[o.n++] = dup(l.s[i]); } } unlist(&l); pthread_mutex_lock(&lm); scrolls = o; pthread_mutex_unlock(&lm); say(o.n ? "" : "No line to dl.ash2txt.org");
  for (;;) {
    pthread_mutex_lock(&lm); while (!*ask_scroll && !*ask_seg) pthread_cond_wait(&lc, &lm); char sc[80], sg[400]; snprintf(sc, sizeof sc, "%s", ask_scroll); snprintf(sg, sizeof sg, "%s", ask_seg); *ask_scroll = *ask_seg = 0; pthread_mutex_unlock(&lm); if (!*sc && *sg) { const char *a = strchr(sg, '/'), *b = a ? strchr(a + 1, '/') : 0; if (b) snprintf(sc, sizeof sc, "%.*s", (int)(b - a - 1), a + 1); }
    say("Opening"); if (strcmp(sc, got_scroll)) { char f[200]; snprintf(f, sizeof f, "volcomp/%s/segments/", sc); l = listing(f, 1800); List k = {0}; k.s = calloc((size_t)l.n + 1, sizeof *k.s); for (int i = 0; i < l.n; i++) { const size_t n = strlen(l.s[i]); if (n > 1 && l.s[i][n - 1] == '/' && !strncmp(l.s[i], "max-", 4)) { l.s[i][n - 1] = 0; k.s[k.n++] = dup(l.s[i]); } } unlist(&l); qsort(k.s, (size_t)k.n, sizeof *k.s, by_day); pthread_mutex_lock(&lm); segs = k; snprintf(got_scroll, sizeof got_scroll, "%s", sc); pthread_mutex_unlock(&lm); }   /* (the old list stays: the controls may still show it) */
    const bool any = !*sg; Seg *g = 0; for (int i = 0; any && i < segs.n; i++) { snprintf(sg, sizeof sg, "volcomp/%s/segments/%s", sc, segs.s[i]); g = seg_open(sg); if (!*g->err) break; }   /* (the newest that can be opened) */
    if (*sg) { if (!g) g = seg_open(sg); pthread_mutex_lock(&lm); fresh = g; pthread_mutex_unlock(&lm); say(g->err); } else say("No unwrap of this scroll yet");
  }
  return 0;
}
static void ask(const char *sc, const char *sg) { pthread_mutex_lock(&lm); snprintf(ask_scroll, sizeof ask_scroll, "%s", sc ? sc : ""); snprintf(ask_seg, sizeof ask_seg, "%s", sg ? sg : ""); pthread_cond_signal(&lc); pthread_mutex_unlock(&lm); }

/* ---- the view ---- */
static Seg *G; static double cu, cv, vpp = 4; static float yaw, pitch; static int winw, winh, netk; static float ui = 1, mx, my; static u32 frameno; static int viewx, viewy, vieww, viewh; static bool quit, headless; static u32 gen; static int nload, nall, nlay, L0; static double want_at[3]; static bool has_at;
static char want_netname[80], want_sheet[24];
static double lunit(void) { return G ? (double)(1 << G->lv) : 1; }
static void limit(void) { if (!G) return; const double u = lunit(), e = G->s->every; vpp = MIN(MAX(vpp, u / 16), u * 24); cu = MIN(MAX(cu, 0), G->s->cols * e); cv = MIN(MAX(cv, 0), G->s->rows * e); }
static void sheet_go(int k) { const Sheet *q = G->sh + k; cu = (q->c + q->w * .5) * G->s->every, cv = (q->r + q->h * .5) * G->s->every; }
static void go_px(double X, double Y) { cu = (X + .5) / G->f * G->s->every - .5 * G->s->every, cv = (Y + .5) / G->f * G->s->every - .5 * G->s->every; }

/* ---- ink pictures ---- */
typedef struct { int strip, slot, state; u32 seen; double x, y; int w, h, pw, ph; u8 *d; char path[600]; const Seg *g; int net; bool bright; } Ink;   /* state 1: asked for, 2: read, 3: on the card, 4: nothing */
static Ink inks[24]; static int nink; static pthread_mutex_t im = PTHREAD_MUTEX_INITIALIZER; static pthread_cond_t ic = PTHREAD_COND_INITIALIZER; static int inkslot[4] = {-1, -1, -1, -1};
static int flat_grey(const u8 *a, int w, int h) {   /* the grey that stands for "nothing here": far more of it than of its neighbours */
  double N[256] = {0}, n = 0; for (int y = 0; y < h; y += MAX(1, h / 800)) for (int x = 0; x < w; x += MAX(1, w / 800)) N[a[(size_t)y * (size_t)w + (size_t)x]]++, n++;
  int best = -1; for (int k = 66; k < 250; k++) { double m = 0; for (int j = 3; j <= 6; j++) m += N[k - j] + (k + j < 256 ? N[k + j] : 0); if (N[k] > .004 * n && N[k] > 5 * m / 8 && (best < 0 || N[k] > N[best])) best = k; } return best;
}
static void *inker(void *u) {
  (void)u; pthread_mutex_lock(&im);
  for (;;) {
    Ink *j = 0; for (int i = 0; i < nink; i++) if (inks[i].state == 1 && (!j || inks[i].seen > j->seen)) j = inks + i;
    if (!j) { pthread_cond_wait(&ic, &im); continue; } j->state = 5; Ink t = *j; pthread_mutex_unlock(&im); size_t n = 0; u8 *b = web_kept(t.path, &n, 30 * 86400.), *d = b ? jpeg_half(b, n, &t.pw, &t.ph, &t.w, &t.h) : 0; free(b);
    if (d) { const int nd = flat_grey(d, t.pw, t.ph); for (size_t i = 0; i < (size_t)t.pw * (size_t)t.ph; i++) d[i] = nd >= 0 && abs(d[i] - nd) < 3 ? 0 : t.bright ? d[i] : (u8)(255 - d[i]); } pthread_mutex_lock(&im); t.d = d, t.state = d ? 2 : 4, t.seen = j->seen; *j = t; wake();   /* (an entry being read stays where it is) */
  }
  return 0;
}
static void ink_places(const Seg *g, const char *net, int i, int w, double *x, double *wide) {   /* where a net's picture of strip i begins: the small net's every 49 cm, the others' every 50, or where the strip itself begins */
  const Strip *s = g->st + i; const double own = s->w * g->f; if (!strncmp(net, "ink2d-small", 11)) *x = round(49 * s->k / (INKUM * 1e-4)) + 4, *wide = 26704; else if (w ? fabs(own - w) < 6 : fabs(own - 26704) > 6) *x = s->from, *wide = own; else *x = 26700. * s->k, *wide = 27232;
}
static void ink_frame(Uni *u, double half, double halfh) {   /* the pictures in view: asked for, put on the card, and told to the shader */
  u->mode[3] = 0; if (!G || netk < 1 || netk > G->nnet || P[S_INK] <= 0) return; const char *net = G->dir[netk - 1]; const double e = G->s->every, X0 = (cu - half) / e * G->f, X1 = (cu + half) / e * G->f; pthread_mutex_lock(&im); int shown[4] = {-1, -1, -1, -1}, ns = 0;
  const double c0 = (cu - half) / e, c1 = (cu + half) / e, r0 = (cv - halfh) / e, r1 = (cv + halfh) / e; int near[24], nn = 0; double dist[24];
  for (int i = 0; i < (G->flat ? G->nsh : G->nst); i++) {   /* the pictures in view, the nearest first */
    double d; if (G->flat) { const Sheet *q = G->sh + i; if (q->c > c1 || q->c + q->w < c0 || q->r > r1 || q->r + q->h < r0) continue; d = hypot(q->c + q->w * .5 - cu / e, q->r + q->h * .5 - cv / e); } else { double x, w; ink_places(G, net, i, 0, &x, &w); if (x > X1 || x + w < X0) continue; d = fabs(x + w * .5 - cu / e * G->f); }
    int k = nn < 12 ? nn++ : d < dist[11] ? 11 : -1; if (k < 0) continue; while (k > 0 && dist[k - 1] > d) dist[k] = dist[k - 1], near[k] = near[k - 1], k--; dist[k] = d, near[k] = i;
  }
  for (int m = 0; m < nn; m++) {
    const int i = near[m]; double w; int k = 0; while (k < nink && !(inks[k].g == G && inks[k].net == netk && inks[k].strip == i)) k++;
    if (k == nink) { if (nink < 24) nink++; else { k = -1; for (int j = 0; j < nink; j++) if (inks[j].state != 5 && inks[j].seen + 2 < frameno && (k < 0 || inks[j].seen < inks[k].seen)) k = j; if (k < 0) continue; if (inks[k].slot >= 0) inkslot[inks[k].slot] = -1; free(inks[k].d); } inks[k] = (Ink){.strip = i, .slot = -1, .state = 1, .g = G, .net = netk, .bright = G->bright[netk - 1]}; if (G->flat) snprintf(inks[k].path, sizeof inks[k].path, "%s/ink/%s/%s-%s.jpg", G->path, net, G->sh[i].name, G->side[netk - 1] == 2 ? "reverse" : "forward"); else snprintf(inks[k].path, sizeof inks[k].path, "%s/ink/%s/ink-%03d.jpg", G->path, net, G->st[i].k); pthread_cond_signal(&ic); }
    Ink *j = inks + k; j->seen = frameno; if (j->state == 2) { int s = -1; for (int q = 0; q < 4; q++) if (inkslot[q] < 0) s = q; for (int q = 0; q < 4 && s < 0; q++) if (inks[inkslot[q]].seen + 1 < frameno) s = q; if (s >= 0) { if (inkslot[s] >= 0) { Ink *o = inks + inkslot[s]; o->slot = -1, o->state = 1; free(o->d), o->d = 0; } if (!G->flat) { ink_places(G, net, i, j->w, &j->x, &w); j->y = abs(j->h - (int)(G->h * G->f)) < 8 ? 0 : -G->top; } gpu_ink(s, j->d, j->pw, j->ph); free(j->d), j->d = 0, j->slot = s, j->state = 3, inkslot[s] = k, gen++; } }
    if (j->state == 3 && ns < 4) shown[ns++] = k;
  }
  /* (the shader reads picture k from slot k: one that is not in view gets a place outside) */
  for (int s = 0; s < 4; s++) { float *o = u->ink[s]; o[0] = o[1] = 0, o[2] = o[3] = -1; for (int i = 0; i < ns; i++) if (inks[shown[i]].slot == s) { const Ink *j = inks + shown[i]; if (G->flat) { const Sheet *q = G->sh + j->strip; o[0] = (float)(1 / e / q->w), o[1] = (float)(1 / e / q->h), o[2] = (float)((cu / e + .5 - q->c) / q->w), o[3] = (float)((cv / e + .5 - q->r) / q->h); if (G->mirror[netk - 1]) o[0] = -o[0], o[2] = 1 - o[2]; } else o[0] = (float)(G->f / e / j->w), o[1] = (float)(G->f / e / j->h), o[2] = (float)((cu / e * G->f + .5 * G->f - j->x) / j->w), o[3] = (float)((cv / e * G->f + .5 * G->f - j->y) / j->h); } }
  u->mode[3] = ns ? 4 : 0; pthread_mutex_unlock(&im);
}

/* ---- which patches, which chunks ---- */
static int freeslot[8192], nfree, pfree[1024], npfree; static Patch *vis[1024]; static int nvis; static Patch *held[1024]; static Ck *heldc[8192];
static u32 pagev(u64 key, int what) { const u32 z = (u32)(key >> 28 & 16383), y = (u32)(key >> 14 & 16383), x = (u32)(key & 16383); return ((z >> 6 & 127) << 12 | (y >> 6 & 63) << 6 | (x >> 6 & 63)) << 13 | (u32)what; }
static int pagei(u64 key) { return (int)((key >> 42 & 7) << 18 | (key >> 28 & 63) << 12 | (key >> 14 & 63) << 6 | (key & 63)); }
static u32 pages[6 << 18]; static void setpage(u64 key, int what) { const int i = pagei(key); const u32 v = what ? pagev(key, what) : 0; if (pages[i] != v) pages[i] = v, gpu_page(i, v), gen++; }
static void needs(Patch *p, int l, float a, float b) {   /* the chunks of level l that the layers a .. b voxels from the patch touch */
  if (p->needl == l && p->needa == a && p->needb == b && p->need) return;
  const Vol *v = G->v; const float k = 1.f / (float)(1 << l), reach = (float)(1 << l) * 100; int nw = 1 + (int)ceilf((b - a) / reach); free(p->need); p->need = 0, p->nneed = 0, p->needl = l, p->needa = a, p->needb = b; int cap = 0; u64 last = 0; int lim[3]; for (int i = 0; i < 3; i++) lim[i] = (v->l[l].n[2 - i] + 127) / 128;
  for (int j = PM; j < PE - PM + 1; j++) for (int i = PM; i < PE - PM + 1; i++) {
    const u32 *n = p->node[MIN(j, PE - 1) * PE + MIN(i, PE - 1)]; if (!(n[3] >> 30 & 1)) continue; float q[3]; memcpy(q, n, 12); const float N[3] = {((float)(n[3] & 1023) - 511) / 511, ((float)(n[3] >> 10 & 1023) - 511) / 511, ((float)(n[3] >> 20 & 1023) - 511) / 511};
    for (int w = 0; w <= nw; w++) { const float d = a + (b - a) * (float)w / (float)nw; int c0[3], c1[3]; for (int x = 0; x < 3; x++) { const float t = (q[x] + N[x] * d + .5f) * k - .5f; c0[x] = ((int)floorf(t - 1.5f) >> 7) + (p->base[x] >> l), c1[x] = ((int)floorf(t + 1.5f) >> 7) + (p->base[x] >> l); }
      for (int z = MAX(0, c0[2]); z <= MIN(lim[2] - 1, c1[2]); z++) for (int y = MAX(0, c0[1]); y <= MIN(lim[1] - 1, c1[1]); y++) for (int x = MAX(0, c0[0]); x <= MIN(lim[0] - 1, c1[0]); x++) { const u64 key = KEY(v->id, l, z, y, x); if (key == last) continue; last = key; int h = p->nneed - 1; while (h >= 0 && p->need[h] != key) h--; if (h >= 0) continue; if (p->nneed == cap) p->need = realloc(p->need, (size_t)(cap = cap ? 2 * cap : 32) * sizeof *p->need); p->need[p->nneed++] = key; } }
  }
  if (!p->need) p->need = malloc(8);
}
static int bypri(const void *a, const void *b) { const Ck *p = *(Ck *const *)a, *q = *(Ck *const *)b; return (p->pri > q->pri) - (p->pri < q->pri); }
static int bypripatch(const void *a, const void *b) { const Patch *p = *(Patch *const *)a, *q = *(Patch *const *)b; return (p->pri > q->pri) - (p->pri < q->pri); }
static double volhist[64]; static bool drawing;
static void patches(double hw, double hh, Inst *inst, int *ninst, const double eyeoff[3]) {
  const double e = G->s->every; int l = 0; while (l < 2 && 8 * vpp / e >= (double)(2 << l)) l++; const double pv = 64 * e * (1 << l); const int pc = (G->s->cols + (64 << l) - 1) / (64 << l), pr = (G->s->rows + (64 << l) - 1) / (64 << l); const int c0 = MAX(0, (int)floor((cu - hw) / pv)), c1 = MIN(pc - 1, (int)floor((cu + hw) / pv)), r0 = MAX(0, (int)floor((cv - hh) / pv)), r1 = MIN(pr - 1, (int)floor((cv + hh) / pv)); static Patch *q[1024]; int nq = 0; nvis = 0, *ninst = 0; surf_lock();
  for (int r = r0; r <= r1; r++) for (int c = c0; c <= c1 && nvis < 850; c++) { Patch *p = patch(G->s, l, r, c, true); p->seen = frameno; const double x = (c + .5) * pv - cu, y = (r + .5) * pv - cv; p->pri = (float)(x * x + y * y); vis[nvis++] = p; if (p->state == C_NONE || p->state == C_FAILED) p->state = C_QUEUED; if (p->state == C_QUEUED) q[nq++] = p; }
  qsort(q, (size_t)nq, sizeof *q, bypripatch); surf_want(q, nq); nlay = nq;
  for (int i = 0; i < nvis; i++) {
    Patch *p = vis[i]; if (p->state == C_LOADING) nlay++;
    if (p->state == C_READY && drawing) { if (!npfree) { int o = -1; for (int k = 0; k < gpu_patches(); k++) if (held[k] && held[k]->seen + 3 < frameno && (o < 0 || held[k]->seen < held[o]->seen)) o = k; if (o < 0) continue; patch_drop(held[o]); held[o] = 0; pfree[npfree++] = o; } const int s = pfree[npfree - 1]; if (gpu_patch(s, (const u32(*)[4])p->node)) npfree--, held[s] = p, p->slot = s, p->state = C_GPU, gen++; }
    if (p->state == C_GPU) { const int r = (int)(p->key >> 22 & 0x3fffff), c = (int)(p->key & 0x3fffff); inst[(*ninst)++] = (Inst){{(float)(c * pv - cu), (float)(r * pv - cv), (float)(e * (1 << l)), (float)p->slot}, {p->base[0], p->base[1], p->base[2], 0}, {(float)(p->base[0] * 128. - eyeoff[0]), (float)(p->base[1] * 128. - eyeoff[1]), (float)(p->base[2] * 128. - eyeoff[2]), 0}}; }
  }
  surf_unlock();
}
static void chunks(float a, float b) {
  static Ck *list[40000], *q[40000]; int n = 0, nq = 0; const Vol *v = G->v; const float det = P[S_DET]; L0 = (int)floor(log2(vpp) + .5 - (double)det); L0 = MIN(MAX(L0, 0), v->nl - 1); surf_lock(); stream_lock();
  for (;;) {   /* as fine as there is room for on the card */
    n = 0; for (int i = 0; i < nvis; i++) { Patch *p = vis[i]; if (p->state != C_GPU && p->state != C_READY) continue; needs(p, L0, a, b); for (int j = 0; j < p->nneed && n < 20000; j++) { Ck *c = chunk(p->need[j], true); if (c->seen != frameno || !(c->pri >= 0)) { c->seen = frameno, c->pri = 1e12f + p->pri; list[n++] = c; } else c->pri = MIN(c->pri, 1e12f + p->pri); } }
    if (n <= gpu_slots() * 7 / 10 || L0 >= v->nl - 1) break; for (int i = 0; i < n; i++) list[i]->seen = frameno - 1; L0++;
  }
  const int nf = n; nall = nf; for (int t = 0; t < 2; t++) { const int l = t ? v->nl - 1 : MIN(L0 + 2, v->nl - 1); if (l <= L0 || (t && l <= L0 + 2)) continue; for (int i = 0; i < nf; i++) { const u64 k = list[i]->key; const int d = l - L0; Ck *c = chunk(KEY(k >> 48, l, (k >> 28 & 16383) >> d, (k >> 14 & 16383) >> d, (k & 16383) >> d), true); if (c->seen != frameno) { c->seen = frameno; c->pri = (t ? 0 : 1e9f) + (list[i]->pri - 1e12f) * 1e-6f; list[n++] = c; } } }
  double h[64] = {0}; nload = 0; const double tn = now();
  for (int i = 0; i < n; i++) {
    Ck *c = list[i]; if (c->state == C_NONE || (c->state == C_FAILED && tn - c->when > 3)) c->state = C_QUEUED; if (c->state == C_QUEUED) q[nq++] = c;
    if (c->state == C_READY && drawing) { if (!nfree) { int o = -1; for (int k = 0; k < gpu_slots(); k++) if (heldc[k] && heldc[k]->seen + 3 < frameno && (o < 0 || heldc[k]->seen < heldc[o]->seen)) o = k; if (o >= 0) { Ck *d = heldc[o]; if (pages[pagei(d->key)] == pagev(d->key, o + 2)) setpage(d->key, 0); chunk_drop(d); heldc[o] = 0; freeslot[nfree++] = o; } } if (nfree) { const int s = freeslot[nfree - 1]; if (gpu_chunk(s, c->data)) { nfree--; heldc[s] = c, c->slot = s, c->state = C_GPU; free(c->data), c->data = 0; } } }
    if (c->state == C_GPU) setpage(c->key, c->slot + 2); else if (c->state == C_EMPTY) setpage(c->key, 1);
    if (i < nf) { if (c->state != C_GPU && c->state != C_EMPTY && c->state != C_FAILED) nload++; if (c->state == C_GPU) for (int k = 1; k < 64; k++) h[k] += c->hist[k]; }
  }
  qsort(q, (size_t)nq, sizeof *q, bypri); stream_want(q, nq); stream_unlock(); surf_unlock(); double s = 0; for (int k = 0; k < 64; k++) s += h[k]; if (s > 0) for (int k = 0; k < 64; k++) volhist[k] = h[k] / s;
}
static void sweep(void) {   /* what was asked for and is no longer in view; now and then */
  if (frameno % 64) return; extern void stream_sweep(u32), surf_sweep(u32); stream_sweep(frameno), surf_sweep(frameno);
}
static float volq(double q) { double s = 0; for (int k = 0; k < 64; k++) { if (s + volhist[k] >= q && volhist[k] > 0) return (float)(4 * (k + (q - s) / volhist[k])); s += volhist[k]; } return 255; }

/* ---- a picture ---- */
static float hist[128], histmax; static bool pressed, mdown; static float wheel; static int key_; static bool drag; static int dragb; static char note[300]; static double note_at, blink_at; static bool still, savenow; static const char *shot;
static u32 sumof(const void *p, size_t n, u32 h) { const u8 *b = p; for (size_t i = 0; i < n; i++) h = (h ^ b[i]) * 16777619u; return h; }
static void tell(const char *s) { snprintf(note, sizeof note, "%s", s); note_at = now(); }
static void stats(void) {   /* the window from the last picture: all but its darkest and brightest hundredth */
  static int seen; const u16 *h4; int w, h; const int n = gpu_stats(&h4, &w, &h); if (n == seen || !n) return; seen = n; static double H[1024]; memset(H, 0, sizeof H); double all = 0;
  for (int i = 0; i < w * h; i++) { const u16 b = h4[4 * i + 2], r = h4[4 * i]; if (b < 0x3a00) continue; const int ex = r >> 10 & 31; const float v = r & 0x8000 ? 0 : ex ? ldexpf((float)(1024 + (r & 1023)), ex - 25) : ldexpf((float)(r & 1023), -24); H[MIN(1023, (int)(v * 1023 + .5f))]++, all++; }
  if (all < 100) return; double s = 0; int lo = 0, hi = 1023; for (int k = 0; k < 1024; k++) { if (s < .012 * all) lo = k; s += H[k]; if (s < .992 * all) hi = k + 1; } histmax = 0; for (int k = 0; k < 128; k++) { hist[k] = 0; for (int j = 0; j < 8; j++) hist[k] += (float)H[k * 8 + j]; hist[k] = sqrtf(hist[k]); histmax = MAX(histmax, hist[k]); }
  if (P[S_AUTO] > 0) { const float a = (float)lo / 1023 * 255, b = (float)MIN(hi, 1023) / 1023 * 255; P[S_WLO] = a, P[S_WHI] = MAX(b, a + 4); }
}
static void panel(void);
static void scene(Frame *f, Inst *inst) {
  Uni *u = &f->u; const double un = lunit(); const bool roll = P[S_ROLL] > 0, on = P[S_ON] > 0; const int m = on ? (int)P[S_MODE] : 0; const float st = P[S_STEP], fr = on ? P[S_FRONT] : 0, be = on ? P[S_BEHIND] : 0; const int nl = MIN(129, 1 + (int)floorf((fr + be) / st + .01f)); double E[3] = {0}; const float s = (float)(1 / vpp);
  /* the middle of the view in the scan, for the rolled view: from the patch there */
  static float ax[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}; static double mid[3]; static bool have; if (roll) { const double e = G->s->every; int l = 0; while (l < 2 && 8 * vpp / e >= (double)(2 << l)) l++; const double pv = 64 * e * (1 << l); surf_lock(); Patch *p = patch(G->s, l, (int)(cv / pv), (int)(cu / pv), false);
    if (p && p->node) { const double x = fmod(cu, pv) / (e * (1 << l)) + PM, y = fmod(cv, pv) / (e * (1 << l)) + PM; const int i = MIN((int)x, PE - 2), j = MIN((int)y, PE - 2); float A[3], B[3], C[3]; memcpy(A, p->node[j * PE + i], 12), memcpy(B, p->node[j * PE + i + 1], 12), memcpy(C, p->node[(j + 1) * PE + i], 12); const double tx = x - i, ty = y - j; float a[3], b[3], na = 0, d = 0, nb = 0; for (int k = 0; k < 3; k++) mid[k] = p->base[k] * 128. + A[k] + (B[k] - A[k]) * tx + (C[k] - A[k]) * ty, a[k] = B[k] - A[k], b[k] = C[k] - A[k]; for (int k = 0; k < 3; k++) na += a[k] * a[k]; na = sqrtf(na); if (na > 0) { for (int k = 0; k < 3; k++) a[k] /= na, d += a[k] * b[k]; for (int k = 0; k < 3; k++) b[k] -= d * a[k], nb += b[k] * b[k]; nb = sqrtf(nb); if (nb > 0) { for (int k = 0; k < 3; k++) b[k] /= nb; memcpy(ax[0], a, 12), memcpy(ax[1], b, 12); for (int k = 0; k < 3; k++) ax[2][k] = b[(k + 1) % 3] * a[(k + 2) % 3] - b[(k + 2) % 3] * a[(k + 1) % 3]; have = true; } } } surf_unlock(); memcpy(E, mid, sizeof E); }
  const float sx = 2 * s / (float)vieww, sy = 2 * s / (float)viewh; double hw = .5 * vieww * vpp, hh = .5 * viewh * vpp; float eye[4] = {0, 0, -1, 0}, M[16];
  if (roll) { const float cy = cosf(yaw), sn = sinf(yaw), cp = cosf(pitch), sp = sinf(pitch); float R[3][3]; for (int k = 0; k < 3; k++) { const float X = ax[0][k], Y = ax[1][k], Z = ax[2][k]; R[0][k] = cy * X + sn * Z; const float z1 = -sn * X + cy * Z; R[1][k] = cp * Y - sp * z1; R[2][k] = sp * Y + cp * z1; } const float D = 1 / (float)(hw * 40), K = (float)(1 / (hw * 4)); const float T[16] = {R[0][0] * sx, R[1][0] * sy, .5f * -R[2][0] * D * 1, -R[2][0] * K, R[0][1] * sx, R[1][1] * sy, .5f * -R[2][1] * D, -R[2][1] * K, R[0][2] * sx, R[1][2] * sy, .5f * -R[2][2] * D, -R[2][2] * K, 0, 0, .5f, 1}; memcpy(M, T, sizeof M); hw *= 1.9; hh *= 1.25; if (!have) hw *= 1; }
  else {
    const bool tip = m == 6; const float az = tip ? P[S_AZ] * .0174533f : 0, ti = tip ? P[S_TILT] * .0174533f : 0, pe = tip ? P[S_PERSP] : 0, ca = cosf(az), sa = sinf(az), ct = cosf(ti), ss = sinf(ti), half = (float)MAX(hw, hh), d = pe > 0 ? half / tanf(pe * .7853982f) : 0; const float R[16] = {ca * sx, sa * ct * sy, 0, pe > 0 ? -sa * ss / d : 0, -sa * sx, ca * ct * sy, 0, pe > 0 ? -ca * ss / d : 0, 0, -ss * sy, 0, pe > 0 ? -ct / d : 0, 0, 0, .5f, 1}; memcpy(M, R, sizeof M);
    const float z[3] = {sa * ss, ca * ss, ct}; if (pe > 0) for (int k = 0; k < 3; k++) eye[k] = z[k] * d; else for (int k = 0; k < 3; k++) eye[k] = -z[k]; eye[3] = pe > 0; if (tip) { const double r = hypot(hw, hh); hw = fabs(ca) * hw + fabs(sa) * hh / ct, hh = fabs(sa) * hw + hh / ct; if (pe > 0) hw = hh = 2 * r; hw = MIN(hw, 3 * r), hh = MIN(hh, 3 * r); }
  }
  memcpy(u->mvp, M, sizeof M); memcpy(u->eye, eye, sizeof eye); patches(hw, hh, inst, &f->ninst, E); const float a = (float)(-be * un), b = (float)(fr * un); chunks(a, b);
  if (P[S_LIMITS] > 0 && volhist[40] + volhist[30] > 0) { const float air = volq(.35), full = volq(.93); P[S_AMIN] = roundf(air + .25f * (full - air)), P[S_AMAX] = roundf(full + .8f * (full - air)), P[S_BEGIN] = roundf(air + .45f * (full - air)); }
  const float step = st * (float)un, vx = (float)(1 << L0); const int ss = vx < .75f * (float)vpp ? 2 : 1; const float inv = 1.f / 1024; u->inv[0] = u->inv[1] = inv, u->inv[2] = 128.f / 1024 / 128 * 8 / (float)(gpu_slots() / 64) ; u->inv[3] = PE; u->lev[0] = L0, u->lev[1] = G->v->nl - 1, u->lev[2] = P[S_NEAR] > 0, u->lev[3] = ss | G->lv << 8; u->mode[0] = m, u->mode[1] = nl, u->mode[2] = roll; const bool rev = P[S_REV] > 0;
  u->ray[0] = rev ? a : b, u->ray[1] = rev ? -step : step, u->ray[2] = P[S_ISO] / 255, u->ray[3] = P[S_WSC]; u->alpha[0] = P[S_AMIN] / 255, u->alpha[1] = P[S_AMAX] / 255, u->alpha[2] = P[S_ATHR] / 10000, u->alpha[3] = P[S_MAT] / 255; u->beer[0] = P[S_EXT], u->beer[1] = P[S_EMI], u->beer[2] = P[S_AMB], u->beer[3] = P[S_TGAM]; const float la = P[S_LDIR] * .0174533f; u->light[0] = cosf(la), u->light[1] = sinf(la), u->light[2] = m == 6 || m == 7 ? P[S_LIGHT] : 0, u->light[3] = P[S_BEGIN] / 255; f->inst = inst; ink_frame(u, hw, hh);
}
static void frame(void) {
  static Inst inst[1024]; static u32 last; static Frame f; if (!headless) plat_size(&winw, &winh, &ui); if (winw < 8 || winh < 8) return; const int pw = (int)MIN(310 * ui, .6f * (float)winw), top = (int)(42 * ui); viewx = 0, viewy = top, vieww = MAX(8, winw - pw), viewh = MAX(8, winh - top); gpu_resize(winw, winh);
  pthread_mutex_lock(&lm); Seg *g = fresh; fresh = 0; pthread_mutex_unlock(&lm);
  if (g && !*g->err) {
    char old[80] = ""; if (*want_netname) snprintf(old, sizeof old, "%s", want_netname), *want_netname = 0; else if (G && netk > 0) snprintf(old, sizeof old, "%s", G->net[netk - 1]); G = g; netk = 0; for (int i = 0; i < g->nnet; i++) if (!strcmp(g->net[i], old)) netk = i + 1; if (!netk) for (int i = 0; i < g->nnet; i++) if (!strncmp(g->net[i], "reader-v3", 9) || (!netk && !strncmp(g->net[i], "ink2d", 5))) netk = i + 1;
    for (int k = 0; k < gpu_slots(); k++) if (heldc[k]) heldc[k]->seen = 0; memset(volhist, 0, sizeof volhist); cu = g->s->cols * g->s->every * .5, cv = g->s->rows * g->s->every * .5, vpp = 4 * lunit() / MAX(1, ui); if (g->nsh) { int b = 0; for (int i = 0; i < g->nsh; i++) if ((i64)g->sh[i].w * g->sh[i].h > (i64)g->sh[b].w * g->sh[b].h) b = i; for (int i = 0; i < g->nsh; i++) if (!strcmp(g->sh[i].name, want_sheet)) b = i; sheet_go(b); } if (has_at) { go_px(want_at[0], want_at[1]); has_at = false; } if (want_at[2] > 0) vpp = g->s->every / g->f / want_at[2], want_at[2] = 0; limit(); char t[400]; snprintf(t, sizeof t, "%s: layers", g->scroll); plat_title(t);
  }
  if (!gpu_begin()) return;
  drawing = true; frameno++; stats(); f.u.area[0] = (float)viewx, f.u.area[1] = (float)viewy, f.u.area[2] = (float)vieww, f.u.area[3] = (float)viewh, f.u.screen[0] = (float)winw, f.u.screen[1] = (float)winh; f.ninst = 0; f.inst = inst; if (G) scene(&f, inst); drawing = false; sweep();
  if (P[S_BLINK] > 0 && now() - blink_at > .7) still = !still, blink_at = now(); if (P[S_BLINK] <= 0 && !key_) {} const bool ink = P[S_INK] > 0 && !still && netk > 0; f.u.win[0] = P[S_WLO] / 255, f.u.win[1] = P[S_WHI] / 255, f.u.win[2] = P[S_GAMMA], f.u.win[3] = P[S_MAP]; f.u.opt[0] = P[S_INV], f.u.opt[1] = P[S_EVEN], f.u.opt[2] = (float)vieww, f.u.opt[3] = (float)viewh; f.u.over[0] = ink ? P[S_OOP] : 0, f.u.over[1] = P[S_OLO] / 255, f.u.over[2] = P[S_OHI] / 255, f.u.over[3] = P[S_OINT]; f.u.over2[0] = inkrow[(int)clampf(P[S_OMAP], 0, 8)], f.u.over2[1] = .75f * P[S_BRID];
  u32 h = sumof(&f.u, offsetof(Uni, win), gen ^ 2166136261u); h = sumof(inst, (size_t)f.ninst * sizeof *inst, h); h = sumof(f.u.area, 16, h); f.sheet = h != last || frameno < 3; last = h; f.stats = true; panel(); f.vtx = ui_vtx, f.nvtx = ui_nvtx; gpu_end(&f); pressed = false, wheel = 0, key_ = 0;
  if (savenow) { savenow = false; int w, hh; u8 *o = gpu_shot(&w, &hh); if (o) { const char *home = getenv("USERPROFILE"); if (!home) home = getenv("HOME"); char p[600], d[40]; const time_t t = time(0); strftime(d, sizeof d, "%Y%m%d-%H%M%S", localtime(&t)); snprintf(p, sizeof p, "%s/Pictures/layers-%s-%s.png", home ? home : ".", G ? G->scroll : "", d); u8 *c = malloc((size_t)vieww * (size_t)viewh * 4); for (int y = 0; y < viewh; y++) memcpy(c + (size_t)y * (size_t)vieww * 4, o + ((size_t)(y + viewy) * (size_t)w + (size_t)viewx) * 4, (size_t)vieww * 4); png_write(p, c, vieww, viewh); free(c), free(o); char s[700]; snprintf(s, sizeof s, "Saved: %s", p); tell(s); } }
}
static void zoom_at(double k, float x, float y) { const double ax = (x - (float)viewx - .5 * vieww) * vpp, ay = (y - (float)viewy - .5 * viewh) * vpp, o = vpp; vpp /= k; limit(); if (P[S_ROLL] <= 0) cu += ax * (1 - vpp / o), cv += ay * (1 - vpp / o); limit(); }
static void panel(void) {
  char t[300]; ui_begin(ui, mx, my, mdown, pressed, wheel, key_); const float s = ui, W = (float)winw, pw = W - (float)vieww; ui_rect((Box){0, 0, W, 42 * s}, 0x0b132bffu);
  if (G) snprintf(t, sizeof t, "%s: layers", G->scroll); else snprintf(t, sizeof t, "Layers"); ui_str(16 * s, 11 * s, 16 * s, 0xffffffffu, t);
  static double lt, lb, rate; const double n = now(), b = (double)net_bytes; if (n - lt > .5) rate = (b - lb) / (n - lt), lt = n, lb = b; pthread_mutex_lock(&lm); char ls[200]; snprintf(ls, sizeof ls, "%s", libsay); pthread_mutex_unlock(&lm);
  if (*ls) snprintf(t, sizeof t, "%s", ls); else if (nlay || nload) snprintf(t, sizeof t, "Loading: %d of %d pieces of the scan here%s, %.0f MB/s", nall - nload, nall, nlay ? ", surface" : "", rate * 1e-6); else snprintf(t, sizeof t, "%s, %.1f ms", gpu_name, gpu_ms); ui_str(W - 16 * s - ui_width(12.5f * s, t), 13 * s, 12.5f * s, 0xd8def0ffu, t);
  if (G) { double mm = .1; const double px = 1000 / (G->um / lunit()) / vpp; while (mm * px < 70 * s) { mm *= 2; if (mm * px >= 70 * s) break; mm *= 2.5; if (mm * px >= 70 * s) break; mm *= 2; } const float w = (float)(mm * px), x = (float)vieww - 16 * s - w, y = (float)winh - 16 * s; ui_rect((Box){x - 8 * s, y - 24 * s, w + 16 * s, 32 * s}, 0x00000090u); ui_rect((Box){x, y, w, 3 * s}, 0xffffffffu); snprintf(t, sizeof t, "%g mm", mm); ui_str(x + (w - ui_width(13 * s, t)) / 2, y - 20 * s, 13 * s, 0xffffffffu, t); }
  if (G && G->reserved) { const char *r = "Reserved part: to look at only. Nothing seen here may teach a net."; ui_rect((Box){12 * s, 52 * s, ui_width(13 * s, r) + 20 * s, 28 * s}, 0x7a1414f0u); ui_str(22 * s, 58 * s, 13 * s, 0xffffffffu, r); }
  if (*note && now() - note_at < 6) { ui_rect((Box){12 * s, (float)winh - 44 * s, ui_width(13 * s, note) + 20 * s, 30 * s}, 0x0b132bf0u); ui_str(22 * s, (float)winh - 38 * s, 13 * s, 0xffffffffu, note); }
#define SL(k) ui_slider(set[k].id, set[k].name, &P[k], set[k].lo, set[k].hi, set[k].def, set[k].step, set[k].fmt)
#define CH(k) ui_check(set[k].name, &P[k])
  ui_panel((Box){(float)vieww, 42 * s, pw, (float)winh - 42 * s}); pthread_mutex_lock(&lm); int a = -1, c = -1; for (int i = 0; i < scrolls.n; i++) if (G && !strcmp(scrolls.s[i], G->scroll)) a = i; for (int i = 0; i < segs.n; i++) if (G && !strcmp(segs.s[i], G->name)) c = i; const List S = scrolls, Q = segs; pthread_mutex_unlock(&lm);
  if (ui_combo("scroll", "Scroll", (const char *const *)S.s, S.n, &a)) ask(S.s[a], 0);
  if (ui_combo("seg", "Unwrap", (const char *const *)Q.s, Q.n, &c)) { char p[400]; snprintf(p, sizeof p, "volcomp/%s/segments/%s", got_scroll, Q.s[c]); ask(0, p); }
  if (G) { const double e = G->s->every; if (G->flat) { int k = -1; for (int i = 0; i < G->nsh; i++) { const Sheet *q = G->sh + i; if (cu / e >= q->c && cu / e < q->c + q->w && cv / e >= q->r && cv / e < q->r + q->h) k = i; } if (ui_combo("sheet", "Sheet", G->shp, G->nsh, &k)) sheet_go(k); } else { const float len = (float)(G->end * INKUM * 1e-4); float x = len - (float)((cu / e * G->f) * INKUM * 1e-4), o = x; if (ui_slider("place", "Place, cm from the core", &x, 0, len, len / 2, .1f, "%.1f") && x != o) cu = (len - x) / (INKUM * 1e-4) / G->f * e; } int w = P[S_ROLL] > 0 ? 2 : 1; if (ui_two("Flat", "As in the scroll (R)", &w)) P[S_ROLL] = w == 2, yaw = pitch = 0; }
  ui_line(); ui_head("Composite"); CH(S_ON);
  if (P[S_ON] > 0) {
    ui_buttons(modes, 10, 2, &P[S_MODE]); const int m = (int)P[S_MODE]; ui_text(about[m]); SL(S_FRONT); SL(S_BEHIND); if (G) { snprintf(t, sizeof t, "%.3f mm in front to %.3f mm behind the surface", P[S_FRONT] * G->um * .001, P[S_BEHIND] * G->um * .001); ui_text(t); } CH(S_REV); SL(S_STEP); SL(S_ISO);
    if (m == 4 || m == 6 || m == 7) CH(S_LIMITS);
    if (m == 4 || m == 6) { if (SL(S_AMIN)) P[S_LIMITS] = 0; if (SL(S_AMAX)) P[S_LIMITS] = 0; SL(S_ATHR); SL(S_MAT); }
    if (m == 5) { SL(S_EXT); SL(S_EMI); SL(S_AMB); }
    if (m == 6) { SL(S_TGAM); SL(S_AZ); SL(S_TILT); SL(S_PERSP); SL(S_WSC); }
    if (m == 7 && SL(S_BEGIN)) P[S_LIMITS] = 0;
    if (m == 6 || m == 7) { SL(S_LIGHT); SL(S_LDIR); }
  }
  if (G && G->s->grade) { ui_line(); CH(S_BRID); ui_text("Blue: the surface was drawn across here between places that were followed, not read in the scan. What is open: nothing could be drawn."); }
  ui_line(); ui_head("Ink over it"); if (G && G->nnet) { ui_combo("net", 0, G->netp, G->nnet + 1, &netk); if (netk) { CH(S_INK); CH(S_BLINK); SL(S_OOP); SL(S_OLO); SL(S_OHI); CH(S_OINT); int k = (int)P[S_OMAP]; if (ui_combo("inkmap", set[S_OMAP].name, inkmaps, 9, &k)) P[S_OMAP] = (float)k; } } else ui_text("No ink pictures of this unwrap that lie on its strip.");
  ui_line(); ui_head("Light and dark"); ui_curve(hist, 128, P[S_WLO] / 255, P[S_WHI] / 255); CH(S_AUTO); if (SL(S_WLO)) P[S_AUTO] = 0; if (SL(S_WHI)) P[S_AUTO] = 0; SL(S_GAMMA); CH(S_INV); int k = (int)P[S_MAP]; if (ui_combo("map", set[S_MAP].name, basemaps, 5, &k)) P[S_MAP] = (float)k; SL(S_EVEN); CH(S_NEAR); SL(S_DET);
  ui_line(); int w = 0; if (ui_two("Save picture (S)", "Reset", &w)) { if (w == 1) savenow = true; else for (int i = 0; i < S_N; i++) if (i != S_ROLL) P[i] = set[i].def; } ui_text("Double click on a slider sets it back. Keys: 1 to 9 modes, [ ] layers in front, with shift behind, - = nearer and farther, arrows.");
  ui_panel_end(); if (ui_end()) wake();
}

/* ---- kept between runs ---- */
static void settings(bool save) {
  if (headless) return; char f[600]; snprintf(f, sizeof f, "%s/settings.txt", plat_cache()); FILE *p = fopen(f, save ? "w" : "r"); if (!p) return;
  if (save) { for (int i = 0; i < S_N; i++) fprintf(p, "%s %g\n", set[i].id, (double)P[i]); if (G) { fprintf(p, "@seg %s\n@at %.1f %.1f %.5f\n", G->path, (cu / G->s->every + .5) * G->f - .5, (cv / G->s->every + .5) * G->f - .5, G->s->every / G->f / vpp); if (netk) fprintf(p, "@net %s\n", G->net[netk - 1]); } }
  else { char l[700], k[80]; float v; while (fgets(l, sizeof l, p)) { l[strcspn(l, "\r\n")] = 0; if (!strncmp(l, "@seg ", 5)) { if (!*ask_seg && !*ask_scroll) snprintf(ask_seg, sizeof ask_seg, "%s", l + 5); } else if (!strncmp(l, "@at ", 4)) has_at = sscanf(l + 4, "%lf %lf %lf", want_at, want_at + 1, want_at + 2) == 3; else if (!strncmp(l, "@net ", 5)) snprintf(want_netname, sizeof want_netname, "%s", l + 5); else if (sscanf(l, "%79s %f", k, &v) == 2) for (int i = 0; i < S_N; i++) if (!strcmp(k, set[i].id)) P[i] = clampf(v, set[i].lo, set[i].hi); } }
  fclose(p);
}
static void event(const Ev *e) {
  const float dx = e->x - mx, dy = e->y - my; const bool over = e->x < (float)vieww && e->y >= (float)viewy;
  switch (e->t) {
  case E_QUIT: quit = true; break;
  case E_MOVE: mx = e->x, my = e->y; if (drag) { if (P[S_ROLL] > 0 && !dragb && !(e->mod & MOD_SHIFT)) yaw += dx * .006f / ui, pitch = clampf(pitch + dy * .006f / ui, -1.5f, 1.5f); else if (P[S_ROLL] <= 0 && dragb == 1) { if (P[S_MODE] == 6) P[S_AZ] += dx * .4f / ui, P[S_TILT] = clampf(P[S_TILT] + dy * .4f / ui, 0, 80); if (P[S_AZ] > 180) P[S_AZ] -= 360; if (P[S_AZ] < -180) P[S_AZ] += 360; } else { float a = 0; if (P[S_MODE] == 6 && P[S_ROLL] <= 0) a = P[S_AZ] * .0174533f; cu -= (dx * cosf(a) + dy * sinf(a)) * vpp, cv -= (dy * cosf(a) - dx * sinf(a)) * vpp; limit(); } } break;
  case E_DOWN: mx = e->x, my = e->y; if (over && !ui_hot) drag = true, dragb = e->key; else if (!e->key) pressed = true, mdown = true; break;
  case E_UP: mx = e->x, my = e->y; drag = false, mdown = false; break;
  case E_WHEEL: mx = e->x, my = e->y; if (over && !ui_hot) zoom_at(pow(1.2, e->dy), e->x, e->y); else wheel += e->dy; break;
  case E_PAN: if (over && !ui_hot) { if (e->mod & MOD_CTRL) zoom_at(pow(1.01, e->dy), e->x, e->y); else cu -= e->dx * vpp, cv -= e->dy * vpp, limit(); } else wheel += e->dy / (40 * ui); break;
  case E_ZOOM: zoom_at(1 + e->dx, e->x, e->y); break;
  case E_KEYUP: if (e->key == ' ') still = false; break;
  case E_KEY: { const int k = e->key, sh = e->mod & MOD_SHIFT; key_ = k; if (k == ' ') { still = true; break; } if (k >= '1' && k <= '9') P[S_MODE] = (float)(k - '1'), P[S_ON] = 1; else if (k == '0') P[S_MODE] = 9; else if (k == 'C') P[S_ON] = P[S_ON] <= 0; else if (k == 'A') P[S_AUTO] = P[S_AUTO] <= 0; else if (k == 'I') P[S_INV] = P[S_INV] <= 0; else if (k == 'B') P[S_BLINK] = P[S_BLINK] <= 0, still = false; else if (k == 'R') P[S_ROLL] = P[S_ROLL] <= 0, yaw = pitch = 0; else if (k == 'S') savenow = true; else if (k == '[' || k == ']') { const int i = sh ? S_BEHIND : S_FRONT; P[i] = clampf(P[i] + (k == ']' ? 1 : -1), 0, 64); } else if (k == '-' || k == '=') zoom_at(k == '=' ? 1.25 : .8, (float)viewx + .5f * (float)vieww, (float)viewy + .5f * (float)viewh); else if (k == K_LEFT || k == K_RIGHT) cu += (k == K_RIGHT ? 1 : -1) * vieww * vpp * (sh ? .05 : .4); else if (k == K_UP || k == K_DOWN) cv += (k == K_DOWN ? 1 : -1) * viewh * vpp * (sh ? .05 : .4); limit(); break; }
  default: break;
  }
}
static Vol *vol_by(int id) { extern Vol *vol_find(int); return vol_find(id); }
int main(int argc, char **argv) {
  double mb = 0, patience = 60; int gpu = -1, bench = 0; bool list = false; for (int i = 0; i < S_N; i++) P[i] = set[i].def; winw = 1700, winh = 1050; float sc = 0; for (int i = 1; i < argc; i++) if (!strcmp(argv[i], "--shot")) headless = true; settings(false);
  for (int i = 1; i < argc; i++) {
    const char *a = argv[i], *b = i + 1 < argc ? argv[i + 1] : "";
    if (!strcmp(a, "--seg")) snprintf(ask_seg, sizeof ask_seg, "%s", b), *ask_scroll = 0, has_at = false, i++; else if (!strcmp(a, "--scroll")) snprintf(ask_scroll, sizeof ask_scroll, "%s", b), *ask_seg = 0, has_at = false, i++; else if (!strcmp(a, "--at")) { if (!has_at) want_at[2] = 0; has_at = sscanf(b, "%lf,%lf", want_at, want_at + 1) == 2, i++; } else if (!strcmp(a, "--sheet")) snprintf(want_sheet, sizeof want_sheet, "%s", b), has_at = false, i++; else if (!strcmp(a, "--zoom")) want_at[2] = atof(b), i++; else if (!strcmp(a, "--net")) snprintf(want_netname, sizeof want_netname, "%s", b), i++;
    else if (!strcmp(a, "--set")) { char k[80]; float v; if (sscanf(b, "%79[^=]=%f", k, &v) == 2) { int j = 0; while (j < S_N && strcmp(k, set[j].id)) j++; if (j == S_N) { fprintf(stderr, "no setting %s\n", k); return 1; } P[j] = clampf(v, set[j].lo, set[j].hi); } i++; } else if (!strcmp(a, "--surface")) surf_file = b, i++; else if (!strcmp(a, "--yaw")) yaw = (float)atof(b), i++; else if (!strcmp(a, "--pitch")) pitch = (float)atof(b), i++; else if (!strcmp(a, "--shot")) shot = b, i++; else if (!strcmp(a, "--size")) sscanf(b, "%dx%d", &winw, &winh), i++; else if (!strcmp(a, "--scale")) sc = (float)atof(b), i++; else if (!strcmp(a, "--gpu")) gpu = atoi(b), i++; else if (!strcmp(a, "--list")) list = true; else if (!strcmp(a, "--mb")) mb = atof(b), i++; else if (!strcmp(a, "--wait")) patience = atof(b), i++; else if (!strcmp(a, "--bench")) bench = atoi(b), i++;
    else { printf("layers [--scroll PHerc0172 | --seg volcomp/SCROLL/segments/NAME] [--at X,Y | --sheet s020] [--zoom Z] [--surface FILE.sfc] [--net NAME] [--set NAME=VALUE].. [--gpu N] [--list] [--mb MEMORY] [--shot FILE.png [--size WxH] [--scale S] [--wait SECONDS] [--bench N]]\nsettings:"); for (int j = 0; j < S_N; j++) printf(" %s", set[j].id); printf("\n"); return strcmp(a, "--help") != 0; }
  }
  if (!headless && !plat_open("Layers", winw, winh)) { fprintf(stderr, "no window\n"); return 1; } if (!headless) plat_size(&winw, &winh, &ui); if (sc > 0) ui = sc; if (!gpu_open(winw, winh, mb, gpu, list)) return 1; if (list) return 0;
  colours(); for (int i = gpu_slots() - 1; i >= 0; i--) freeslot[nfree++] = i; for (int i = gpu_patches() - 1; i >= 0; i--) pfree[npfree++] = i; stream_start(vol_by), surf_start(); spawn(library); for (int i = 0; i < 2; i++) spawn(inker); if (!*ask_seg && !*ask_scroll) snprintf(ask_scroll, sizeof ask_scroll, "PHerc0172"); plat_draw = frame;
  if (headless) {
    const double t0 = now(); double quiet = 0, first = 0; while (now() - t0 < patience) { frame(); if (G && !first && nvis && nload < nall) first = now() - t0; bool ink = false; for (int i = 0; i < nink; i++) ink |= inks[i].state == 1 || inks[i].state == 2 || inks[i].state == 5; const bool busy = !G || nlay || nload || ink; if (busy) quiet = 0; else if (!quiet) quiet = now(); else if (now() - quiet > .3) break; if (*libsay && strcmp(libsay, "Opening") && !fresh && !G && now() - t0 > 20) break; struct timespec z = {0, 5000000}; nanosleep(&z, 0); }
    printf("%s: %s, first picture %.1f s, all there %.1f s, %d of %d pieces at level %d, %.1f MB fetched, %d patches, drawn in %.2f ms%s%s\n", gpu_name, G ? G->path : "nothing open", first, now() - t0 - .3, nall - nload, nall, L0, (double)net_bytes * 1e-6, nvis, gpu_ms, *libsay ? ": " : "", libsay);
    if (bench) { double s = 0, w = now(); for (int i = 0; i < bench; i++) { cu += vpp, frame(); s += gpu_ms; } gpu_idle(); printf("bench: %d pictures, %.2f ms each on the card, %.2f ms in all\n", bench, s / bench, (now() - w) / bench * 1000); }
    frame(); int w, h; u8 *o = gpu_shot(&w, &h); png_write(shot, o, w, h); return G ? nload != 0 : 1;
  }
  int seen = -1; double drawn = 0; bool more = false; const char *secs = getenv("LAYERS_SECONDS"); const double end = secs ? now() + atof(secs) : 1e300;   /* (for tests: ends by itself) */
  while (!quit && now() < end) {
    Ev e; bool any = false; int ms = more ? 0 : P[S_BLINK] > 0 ? 100 : *note && now() - note_at < 7 ? 500 : 2000; while (plat_next(&e, ms)) { event(&e); any = true, ms = 0; }
    const int nw = news; if (!any && !more && nw == seen && P[S_BLINK] <= 0 && now() - drawn < 1.5) continue; more = nw != seen || any; seen = nw; frame(); drawn = now();
  }
  if (secs) printf("window %d x %d, %s, %d of %d pieces, %.2f ms\n", winw, winh, G ? G->path : "nothing open", nall - nload, nall, gpu_ms), fflush(stdout);
  settings(true); gpu_idle(); _Exit(0);
}
