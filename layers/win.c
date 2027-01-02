/* win.c: the window, its events, Vulkan's loader and the web on Windows, for our own compiler (microc): Windows' functions are called through dlopen and dlsym, a function of ours goes to them through __win_callback, and one that Vulkan gave comes back through __win_function */
#include "app.h"
#include <dlfcn.h>
#include <sys/stat.h>
typedef long L; typedef L (*Fn)(...); extern void *__win_callback(void *), *__win_function(void *);
static void *dl(int k) { static void *h[6]; static const char *const n[6] = {"user32.dll", "kernel32.dll", "winhttp.dll", "vulkan-1.dll", "shell32.dll", "gdi32.dll"}; if (!h[k]) h[k] = dlopen(n[k], RTLD_NOW); return h[k]; }
#define F(k, name) ({ static Fn f_; if (!f_) f_ = (Fn)dlsym(dl(k), #name); f_; })
#define U(name) F(0, name)
#define K(name) F(1, name)
#define N(name) F(2, name)
static L win, inst; static Ev evs[256]; static _Atomic unsigned evw; static unsigned evr; static int WW, WH; static float scale = 1; static u32 mainid; void (*plat_draw)(void);
static void push(Ev e) { if (evw - evr < 255) { evs[evw & 255] = e; evw++; } }
static int mods(void) { return ((U(GetKeyState)(0x10) & 0x8000) ? MOD_SHIFT : 0) | ((U(GetKeyState)(0x11) & 0x8000) ? MOD_CTRL : 0); }
static L proc(L h, L m, L w, L l) {
  const float x = (float)(short)l, y = (float)(short)(l >> 16);
  switch ((u32)m) {
  case 0x10: push((Ev){.t = E_QUIT}); return 0;
  case 0x05: WW = (int)(l & 0xffff), WH = (int)(l >> 16 & 0xffff); push((Ev){.t = E_SIZE}); return 0;
  case 0x0f: U(ValidateRect)(h, 0L); push((Ev){.t = E_SIZE}); if (plat_draw) plat_draw(); return 0;
  case 0x14: return 1;
  case 0x2e0: { const int *r = (const int *)l; scale = (float)(w & 0xffff) / 96; U(SetWindowPos)(h, 0L, (L)r[0], (L)r[1], (L)(r[2] - r[0]), (L)(r[3] - r[1]), 0x14L); return 0; }
  case 0x200: push((Ev){.t = E_MOVE, .x = x, .y = y, .mod = mods()}); return 0;
  case 0x201: case 0x204: case 0x207: U(SetCapture)(h); push((Ev){.t = E_DOWN, .key = (u32)m == 0x201 ? 0 : (u32)m == 0x204 ? 1 : 2, .x = x, .y = y, .mod = mods()}); return 0;
  case 0x202: case 0x205: case 0x208: U(ReleaseCapture)(); push((Ev){.t = E_UP, .key = (u32)m == 0x202 ? 0 : (u32)m == 0x205 ? 1 : 2, .x = x, .y = y, .mod = mods()}); return 0;
  case 0x20a: case 0x20e: { int p[2] = {(short)l, (short)(l >> 16)}; U(ScreenToClient)(h, p); const float d = (float)(short)(w >> 16) / 120; push((Ev){.t = E_WHEEL, .x = (float)p[0], .y = (float)p[1], .dx = (u32)m == 0x20e ? d : 0, .dy = (u32)m == 0x20a ? d : 0, .mod = mods()}); return 0; }
  case 0x100: case 0x101: { int k = (int)w; static const u8 a[][2] = {{0xdb, '['}, {0xdd, ']'}, {0xbd, '-'}, {0xbb, '='}, {0xbc, ','}, {0xbe, '.'}, {0xbf, '/'}, {0x6d, '-'}, {0x6b, '='}}; k = k == 0x25 ? K_LEFT : k == 0x26 ? K_UP : k == 0x27 ? K_RIGHT : k == 0x28 ? K_DOWN : k == 0x21 ? K_PGUP : k == 0x22 ? K_PGDN : k; if (k < 256) for (int i = 0; i < 9; i++) if (a[i][0] == k) { k = a[i][1]; break; } push((Ev){.t = (u32)m == 0x100 ? E_KEY : E_KEYUP, .key = k, .mod = mods(), .x = (float)(l >> 30 & 1)}); return 0; }
  default: return U(DefWindowProcW)(h, m, w, l);
  }
}
bool plat_open(const char *title, int w, int h) {
  u32 pid; if (K(GetConsoleProcessList)(&pid, 1L) == 1 && !getenv("LAYERS_LOG")) K(FreeConsole)();   /* (started by a double click: no black window) */
  U(SetProcessDpiAwarenessContext)(-4L); inst = K(GetModuleHandleW)(0L); mainid = (u32)K(GetCurrentThreadId)(); const struct { u32 size, style; void *proc; int a, b; L inst; L icon, cur, br; const void *menu, *cls; L sm; } c = {80, 3, __win_callback((void *)proc), 0, 0, inst, 0, U(LoadCursorW)(0L, 32512L), 0, 0, u"layers", 0}; if (!U(RegisterClassExW)(&c)) return false;
  u16 t[200]; int i = 0; for (; title[i] && i < 199; i++) t[i] = (u8)title[i]; t[i] = 0; int r[4] = {0}; U(SystemParametersInfoW)(0x30L, 0L, r, 0L); w = MIN(w, r[2] - r[0]), h = MIN(h, r[3] - r[1]);
  win = U(CreateWindowExW)(0L, u"layers", t, 0x00cf0000L, (L)(r[0] + (r[2] - r[0] - w) / 2), (L)(r[1] + (r[3] - r[1] - h) / 2), (L)w, (L)h, 0L, 0L, inst, 0L); if (!win) return false;
  scale = (float)(u32)U(GetDpiForWindow)(win) / 96; if (!getenv("LAYERS_HIDE")) U(ShowWindow)(win, 5L); int q[4]; U(GetClientRect)(win, q); WW = q[2], WH = q[3]; return true;
}
static bool popev(Ev *e) { if (evr == evw) return false; *e = evs[evr++ & 255]; return true; }
bool plat_next(Ev *e, int ms) {
  struct { L h; u32 m; L w, l; u32 t; int x, y; u32 p; } m; if (popev(e)) return true;
  for (int k = 0; k < 2; k++) { while (U(PeekMessageW)(&m, 0L, 0L, 0L, 1L) & 1) { U(TranslateMessage)(&m); U(DispatchMessageW)(&m); } if (popev(e)) return true; if (!k && ms) U(MsgWaitForMultipleObjectsEx)(0L, 0L, (L)ms, 0x4ffL, 4L); } return false;
}
void plat_wake(void) { if (win) U(PostMessageW)(win, 0x400L, 0L, 0L); }
void plat_size(int *w, int *h, float *s) { *w = WW, *h = WH, *s = scale; }
void plat_title(const char *s) { u16 t[300]; int i = 0; for (; s[i] && i < 299; i++) t[i] = (u8)s[i]; t[i] = 0; U(SetWindowTextW)(win, t); }
void *plat_vulkan(void) { return dl(3) ? dlsym(dl(3), "vkGetInstanceProcAddr") : 0; }
void *plat_fn(void *p) { return p ? __win_function(p) : 0; }
const char *plat_surface_ext(void) { return win ? "VK_KHR_win32_surface" : 0; }
VkResult plat_surface(VkInstance in, PFN_vkGetInstanceProcAddr gip, VkSurfaceKHR *s) { const struct { VkStructureType t; const void *n; VkFlags f; L inst, win; } c = {VK_STRUCTURE_TYPE_WIN32_SURFACE_CREATE_INFO_KHR, 0, 0, inst, win}; VkResult (*f)(VkInstance, const void *, const void *, VkSurfaceKHR *) = plat_fn((void *)gip(in, "vkCreateWin32SurfaceKHR")); return f(in, &c, 0, s); }
const char *plat_cache(void) { static char d[500]; if (!*d) { const char *a = getenv("LAYERS_CACHE"), *b = getenv("LOCALAPPDATA"); char t[500]; if (a) snprintf(t, sizeof t, "%s", a); else snprintf(t, sizeof t, "%s/layers", b ? b : "."); for (char *p = t; *p; p++) if (*p == '\\') *p = '/'; mkdir(t, 0755); snprintf(d, sizeof d, "%s", t); } return d; }
double plat_free(const char *d) { u16 w[500]; int i = 0; for (; d[i] && i < 499; i++) w[i] = (u8)(d[i] == '/' ? '\\' : d[i]); w[i] = 0; u64 n = 0; K(GetDiskFreeSpaceExW)(w, &n, 0L, 0L); return (double)n; }
int net_get(const char *url, i64 off, i64 n, u8 **out, size_t *len, i64 *all) {
  static _Atomic L ses; static _Thread_local L con; static _Thread_local char host[200]; *out = 0, *len = 0, *all = -1; const char *h = strstr(url, "://"); if (!h) return -1; h += 3; const char *p = strchr(h, '/'); if (!p || p - h > 190) return -1;
  if (!ses) { L none = 0; const L s = N(WinHttpOpen)(u"layers", 4L, 0L, 0L, 0L); if (!atomic_compare_exchange_strong(&ses, &none, s)) N(WinHttpCloseHandle)(s); N(WinHttpSetTimeouts)((L)ses, 15000L, 15000L, 30000L, 30000L); }
  const bool tls = url[4] == 's'; if (!con || strncmp(host, h, (size_t)(p - h)) || host[p - h]) { if (con) N(WinHttpCloseHandle)(con); u16 w[200]; int i = 0, port = tls ? 443 : 80; for (; h + i < p && h[i] != ':'; i++) w[i] = (u8)h[i]; w[i] = 0; if (h[i] == ':') port = atoi(h + i + 1); con = N(WinHttpConnect)((L)ses, w, (L)port, 0L); snprintf(host, sizeof host, "%.*s", (int)(p - h), h); }
  u16 w[1100]; int i = 0; for (; p[i] && i < 1099; i++) w[i] = (u8)p[i]; w[i] = 0; const L q = N(WinHttpOpenRequest)(con, u"GET", w, 0L, 0L, 0L, tls ? 0x800000L : 0L); if (!q) return -1; int st = -1; size_t cap = 0, m = 0; u8 *b = 0;
  if (n > 0) { char r[80]; u16 rw[80]; if (off < 0) snprintf(r, sizeof r, "Range: bytes=-%lld", (long long)n); else snprintf(r, sizeof r, "Range: bytes=%lld-%lld", (long long)off, (long long)(off + n - 1)); for (i = 0; r[i]; i++) rw[i] = (u8)r[i]; rw[i] = 0; N(WinHttpAddRequestHeaders)(q, rw, (L)i, 0x20000000L); }
  if ((N(WinHttpSendRequest)(q, 0L, 0L, 0L, 0L, 0L, 0L) & 0xffffffff) && (N(WinHttpReceiveResponse)(q, 0L) & 0xffffffff)) {
    u32 s = 0, z = 4; N(WinHttpQueryHeaders)(q, 0x20000013L, 0L, &s, &z, 0L); st = (int)s; if (st == 206) { u16 c[100] = {0}; z = 198; if (N(WinHttpQueryHeaders)(q, 53L, 0L, c, &z, 0L) & 0xffffffff) { int j = 0; while (j < 99 && c[j] && c[j] != '/') j++; if (c[j] == '/') for (*all = 0, j++; c[j] >= '0' && c[j] <= '9'; j++) *all = *all * 10 + c[j] - '0'; } } cap = n > 0 ? (size_t)n + 1 : 65536; b = malloc(cap);
    for (;;) { if (m + 1 >= cap) { if (n > 0 && m >= (size_t)n) break; b = realloc(b, cap *= 2); } u32 got = 0; if (!(N(WinHttpReadData)(q, b + m, (L)MIN(cap - m - 1, 1u << 20), &got) & 0xffffffff)) { st = -1; break; } if (!got) break; m += got; }
    b[m] = 0;
  }
  N(WinHttpCloseHandle)(q); if (st < 0) { free(b); return st; } *out = b, *len = m; return st;
}
