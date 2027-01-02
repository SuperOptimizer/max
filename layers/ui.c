/* ui.c: the controls: drawn anew in every picture, each with its place, name and value in one call. Lengths are in points; a point is scale pixels */
#include "app.h"
#include "font.h"
#define INKC 0x0b132bffu
#define GREY 0x5c5c5cffu
#define LINE 0xb9b9b9ffu
#define PAPER 0xe6e6e4ffu
#define WHITE 0xffffffffu
#define BLUE 0x1e6fe0ffu
static Vtx V[60000]; static int nv; const Vtx *ui_vtx = V; int ui_nvtx; bool ui_hot;
static float S, mx, my, wheel, px, py, pw, ph, scroll, full, cx, cy, cw; static bool down, press, again, clip; static int key; static char act[64];
static struct { Rect r; const char *const *items; int n, v, picked; char id[64]; } pop; static float popat;   /* the open list; picked - 1: what was chosen from list id */
 static Vtx P[20000]; static int np; static bool popping;
static Vtx *room(int n) { if (popping) { if (np + n > 20000) return 0; np += n; return P + np - n; } if (nv + n > 40000) return 0; nv += n; return V + nv - n; }
static void quad(float x0, float y0, float x1, float y1, float u0, float v0, float u1, float v1, u32 c) {
  if (clip && !popping) { if (y1 <= py || y0 >= py + ph) return; const float h = y1 - y0, dv = v1 - v0; if (y0 < py) { if (u0 >= 0) v0 += dv * (py - y0) / h; y0 = py; } if (y1 > py + ph) { if (u0 >= 0) v1 -= dv * (y1 - py - ph) / h; y1 = py + ph; } }
  Vtx *v = room(6); if (!v) return; const float X[6] = {x0, x1, x0, x0, x1, x1}, Y[6] = {y0, y0, y1, y1, y0, y1}, U[6] = {u0, u1, u0, u0, u1, u1}, W[6] = {v0, v0, v1, v1, v0, v1}; for (int i = 0; i < 6; i++) v[i] = (Vtx){X[i], Y[i], U[i], W[i], {(u8)(c >> 24), (u8)(c >> 16), (u8)(c >> 8), (u8)c}};
}
void ui_rect(Rect r, u32 c) { quad(r.x, r.y, r.x + r.w, r.y + r.h, -1, -1, -1, -1, c); }
static void frame(Rect r, u32 edge, u32 in) { ui_rect(r, edge); const float t = MAX(1, roundf(S)); ui_rect((Rect){r.x + t, r.y + t, r.w - 2 * t, r.h - 2 * t}, in); }
static int next(const char **s) { const u8 *p = (const u8 *)*s; int c = *p++; if (c >= 0xc0) { int n = c >= 0xf0 ? 3 : c >= 0xe0 ? 2 : 1; c &= 0x3f >> n; while (n-- && (*p & 0xc0) == 0x80) c = c << 6 | (*p++ & 0x3f); } *s = (const char *)p; return c; }
static int glyph(int c) { if (c >= 32 && c < 127) return c - 32; for (int i = 95; i < FONT_N; i++) if (font_g[i].c == c) return i; return '?' - 32; }
float ui_width(float size, const char *s) { float w = 0; while (*s) w += font_g[glyph(next(&s))].adv; return w * size / FONT_EM; }
float ui_str(float x, float y, float size, u32 c, const char *s) { const float k = size / FONT_EM; y = roundf(y + FONT_UP * k * .86f); while (*s) { const int g = glyph(next(&s)); const float X = x + (float)font_g[g].x * k, Y = y + (float)font_g[g].y * k, w = (float)font_g[g].w, h = (float)font_g[g].h; if (font_g[g].w) quad(X, Y, X + w * k, Y + h * k, (float)font_g[g].u / FONT_W, (float)font_g[g].v / FONT_H, ((float)font_g[g].u + w) / FONT_W, ((float)font_g[g].v + h) / FONT_H, c); x += font_g[g].adv * k; } return x; }
static bool in(Rect r) { return mx >= r.x && mx < r.x + r.w && my >= r.y && my < r.y + r.h && (popping || (!pop.n && (!clip || (my >= py && my < py + ph)))); }
static void fit(float x, float y, float w, float size, u32 c, const char *s) { if (ui_width(size, s) <= w) { ui_str(x, y, size, c, s); return; } char t[200]; int n = (int)MIN(strlen(s), sizeof t - 4); do { while (n > 0 && (s[--n] & 0xc0) == 0x80) {} memcpy(t, s, (size_t)n); memcpy(t + n, "…", 4); } while (n > 0 && ui_width(size, t) > w); ui_str(x, y, size, c, t); }
void ui_begin(float scale, float x, float y, bool d, bool p, float wh, int k) { S = scale, mx = x, my = y, press = p, down = d, wheel = wh, key = k, nv = np = 0, again = false, ui_hot = false, clip = false; if (!d && !p) act[0] = 0; }
void ui_panel(Rect r) { px = r.x, py = r.y, pw = r.w, ph = r.h; ui_rect(r, PAPER); const bool over = mx >= px && mx < px + pw && my >= py && my < py + ph; if (over) ui_hot = true; if (over && !pop.n) scroll = clampf(scroll - wheel * 40 * S, 0, MAX(0, full - ph)); clip = true; cx = px + 14 * S, cw = pw - 28 * S, cy = py + 12 * S - scroll; }
void ui_panel_end(void) { full = cy + scroll - py + 14 * S; if (scroll > MAX(0, full - ph)) scroll = MAX(0, full - ph), again = true; if (full > ph) { const float h = MAX(30 * S, ph * ph / full); clip = false; ui_rect((Rect){px + pw - 5 * S, py + scroll / (full - ph) * (ph - h), 4 * S, h}, 0x00000050); } clip = false; }
static void popup(void) {
  const float row = 26 * S; float h = MIN((float)pop.n * row, 14 * row); Rect r = {pop.r.x, pop.r.y + pop.r.h, pop.r.w, h}; if (r.y + h > py + ph) r.y = MAX(py, pop.r.y - h); popping = true; if (mx >= r.x && mx < r.x + r.w && my >= r.y && my < r.y + r.h) popat = clampf(popat - wheel * 2 * row, 0, MAX(0, (float)pop.n * row - h)); ui_hot = true; frame((Rect){r.x - S, r.y - S, r.w + 2 * S, r.h + 2 * S}, INKC, WHITE); const int a = (int)(popat / row); int hit = -1;
  for (int i = a; i < pop.n && (float)(i - a) * row + row <= h + 1; i++) { Rect q = {r.x, r.y + (float)(i - a) * row, r.w, row}; const bool o = in(q); if (o) hit = i; ui_rect(q, o ? 0xd5e4fbffu : i == pop.v ? 0xe9eef7ffu : WHITE); fit(q.x + 10 * S, q.y + 6 * S, q.w - 18 * S, 13 * S, INKC, pop.items[i]); }
  if ((float)pop.n * row > h) { const float b = h * h / ((float)pop.n * row); ui_rect((Rect){r.x + r.w - 5 * S, r.y + popat / ((float)pop.n * row) * h, 4 * S, b}, 0x00000050); }
  if (press || key == K_ESC) { if (hit >= 0 && press) pop.picked = hit + 1; pop.n = 0, again = true; } popping = false;
}
bool ui_end(void) { if (pop.n) popup(); const int k = MIN(np, 60000 - nv); memcpy(V + nv, P, (size_t)k * sizeof *V); nv += k; ui_nvtx = nv; return again; }
void ui_gap(float h) { cy += h * S; }
void ui_line(void) { cy += 8 * S; ui_rect((Rect){cx, cy, cw, MAX(1, roundf(S))}, LINE); cy += 12 * S; }
void ui_head(const char *s) { ui_str(cx, cy, 14 * S, INKC, s); ui_str(cx + .35f * S, cy, 14 * S, INKC, s); cy += 23 * S; }
void ui_text(const char *s) {   /* as many lines as it takes */
  const float z = 12 * S; char l[300] = ""; while (*s) { char w[120]; int n = 0; while (*s == ' ') s++; while (*s && *s != ' ' && n < 118) w[n++] = *s++; w[n] = 0; char t[430]; snprintf(t, sizeof t, "%s%s%s", l, *l ? " " : "", w); if (*l && ui_width(z, t) > cw) { ui_str(cx, cy, z, GREY, l); cy += 16 * S; snprintf(l, sizeof l, "%s", w); } else snprintf(l, sizeof l, "%.299s", t); } if (*l) ui_str(cx, cy, z, GREY, l), cy += 16 * S; cy += 5 * S;
}
bool ui_slider(const char *id, const char *name, float *v, float lo, float hi, float def, float step, const char *fmt) {
  char t[64]; snprintf(t, sizeof t, fmt, (double)*v); const float z = 13 * S; ui_str(cx, cy, z, INKC, name); ui_str(cx + cw - ui_width(z, t), cy, z, GREY, t); cy += 19 * S; const Rect r = {cx, cy, cw, 18 * S}; const float y = cy + 8 * S, old = *v; const bool o = in(r); static double last; static char lastid[64];
  if (o && press) { const double n = now(); if (n - last < .35 && !strcmp(lastid, id)) *v = def, act[0] = 0; else snprintf(act, sizeof act, "%s", id); last = n; snprintf(lastid, sizeof lastid, "%s", id); }
  if (down && !strcmp(act, id)) { float q = lo + (hi - lo) * clampf((mx - r.x - 7 * S) / (r.w - 14 * S), 0, 1); q = roundf(q / step) * step; *v = clampf(q, lo, hi); ui_hot = true; }
  const float k = r.x + 7 * S + (r.w - 14 * S) * clampf((*v - lo) / (hi - lo), 0, 1); ui_rect((Rect){r.x, y - 2 * S, r.w, 4 * S}, 0xc6c6c6ffu); ui_rect((Rect){r.x, y - 2 * S, k - r.x, 4 * S}, INKC); ui_rect((Rect){k - 5 * S, y - 8 * S, 10 * S, 16 * S}, o || !strcmp(act, id) ? BLUE : INKC); cy += 24 * S; return *v != old;
}
static bool but(Rect r, const char *s, bool on) { const bool o = in(r); frame(r, on ? INKC : o ? BLUE : 0xa9a9a9ffu, on ? INKC : WHITE); const float z = 12.5f * S, w = MIN(ui_width(z, s), r.w - 6 * S); fit(r.x + (r.w - w) / 2, r.y + (r.h - 17 * S) / 2, r.w - 5 * S, z, on ? WHITE : INKC, s); return o && press; }
bool ui_buttons(const char *const *names, int n, int across, float *v) { const float g = 4 * S, w = (cw - g * (float)(across - 1)) / (float)across, h = 30 * S; bool did = false; for (int i = 0; i < n; i++) if (but((Rect){cx + (float)(i % across) * (w + g), cy + (float)(i / across) * (h + g), w, h}, names[i], (int)*v == i) && (int)*v != i) *v = (float)i, did = true; cy += (float)((n + across - 1) / across) * (h + g) + 5 * S; return did; }
bool ui_button(const char *s, bool on) { const bool d = but((Rect){cx, cy, cw, 30 * S}, s, on); cy += 36 * S; return d; }
bool ui_two(const char *a, const char *b, int *which) { const float w = (cw - 6 * S) / 2; const bool p = but((Rect){cx, cy, w, 30 * S}, a, *which & 1), q = but((Rect){cx + w + 6 * S, cy, w, 30 * S}, b, *which & 2); cy += 37 * S; *which = p ? 1 : q ? 2 : 0; return p || q; }
bool ui_check(const char *name, float *v) { const Rect r = {cx, cy, cw, 22 * S}; const bool o = in(r); frame((Rect){cx, cy + 2 * S, 16 * S, 16 * S}, *v > 0 ? INKC : o ? BLUE : 0x8a8a8affu, *v > 0 ? INKC : WHITE); if (*v > 0) for (int i = 0; i < 9; i++) ui_rect((Rect){cx + (3.2f + (float)i) * S, cy + (i < 3 ? 9.f + (float)i : 14.f - (float)i * 1.f) * S, 2.2f * S, 2.6f * S}, WHITE); fit(cx + 24 * S, cy + 1 * S, cw - 24 * S, 13 * S, INKC, name); cy += 27 * S; if (o && press) { *v = *v > 0 ? 0 : 1; return true; } return false; }
bool ui_combo(const char *id, const char *name, const char *const *items, int n, int *v) {
  if (name) ui_str(cx, cy, 13 * S, INKC, name), cy += 20 * S; const Rect r = {cx, cy, cw, 30 * S}; const bool o = in(r); frame(r, o ? BLUE : 0xa9a9a9ffu, WHITE); fit(cx + 9 * S, cy + 7 * S, cw - 34 * S, 13 * S, INKC, *v >= 0 && *v < n ? items[*v] : "…"); for (int i = 0; i < 5; i++) ui_rect((Rect){cx + cw - (19 - (float)i) * S, cy + (12 + (float)i) * S, (float)(10 - 2 * i) * S, 1.2f * S}, INKC); cy += 38 * S;
  if (pop.picked && !strcmp(pop.id, id)) { const int k = pop.picked - 1; pop.picked = 0; if (k != *v && k < n) { *v = k; return true; } }
  if (pop.n && !strcmp(pop.id, id)) pop.r = r, pop.items = items, pop.n = n;
  else if (o && press && !pop.n && n > 0) { snprintf(pop.id, sizeof pop.id, "%s", id); pop.r = r, pop.items = items, pop.n = n, pop.v = *v, pop.picked = 0; popat = clampf((float)(*v - 5) * 26 * S, 0, MAX(0, (float)(n - 14) * 26 * S)); press = false, again = true; }
  return false;
}
void ui_curve(const float *y, int n, float a, float b) { const Rect r = {cx, cy, cw, 54 * S}; frame(r, 0xa9a9a9ffu, WHITE); float lo = 1e9f, hi = -1e9f; for (int i = 0; i < n; i++) lo = MIN(lo, y[i]), hi = MAX(hi, y[i]); ui_rect((Rect){r.x + S + a * (r.w - 2 * S), r.y + S, (b - a) * (r.w - 2 * S), r.h - 2 * S}, 0xc9d8f6ffu); if (hi > lo) for (int i = 0; i < n; i++) { const float h = (y[i] - lo) / (hi - lo) * (r.h - 8 * S), w = (r.w - 2 * S) / (float)n; ui_rect((Rect){r.x + S + (float)i * w, r.y + r.h - 3 * S - h, w, h + 2 * S}, 0x0b132b90u); } cy += 62 * S; }
