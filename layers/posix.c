/* posix.c: the web through curl, the folder for what is kept and the room on its disk: for macOS and Linux */
#include "app.h"
#include <curl/curl.h>
#include <dlfcn.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
typedef struct { u8 *b; size_t n, cap; i64 all; } Buf;
static size_t take(char *p, size_t s, size_t n, void *u) { Buf *b = u; n *= s; if (b->n + n + 1 > b->cap) { b->cap = MAX(b->cap * 2, b->n + n + 1); b->b = realloc(b->b, b->cap); } memcpy(b->b + b->n, p, n); b->n += n; b->b[b->n] = 0; return n; }
static size_t head(char *p, size_t s, size_t n, void *u) { Buf *b = u; n *= s; static const char w[] = "content-range:"; size_t i = 0; while (i < 14 && i < n && (p[i] | 32) == w[i]) i++; if (i == 14) { while (i < n && p[i] != '/') i++; if (i + 1 < n && p[i + 1] >= '0' && p[i + 1] <= '9') for (b->all = 0, i++; i < n && p[i] >= '0' && p[i] <= '9'; i++) b->all = b->all * 10 + p[i] - '0'; } return n; }
static pthread_once_t once = PTHREAD_ONCE_INIT; static void init(void) { curl_global_init(CURL_GLOBAL_DEFAULT); }
int net_get(const char *url, i64 off, i64 n, u8 **out, size_t *len, i64 *all) {
  static _Thread_local CURL *c; pthread_once(&once, init); *out = 0, *len = 0, *all = -1; if (!c && !(c = curl_easy_init())) return -1; char r[80]; Buf b = {.cap = n > 0 ? (size_t)n + 1 : 65536, .all = -1}; b.b = malloc(b.cap); b.b[0] = 0; curl_easy_reset(c);
  curl_easy_setopt(c, CURLOPT_URL, url); curl_easy_setopt(c, CURLOPT_USERAGENT, "layers"); curl_easy_setopt(c, CURLOPT_NOSIGNAL, 1L); curl_easy_setopt(c, CURLOPT_FOLLOWLOCATION, 1L); curl_easy_setopt(c, CURLOPT_CONNECTTIMEOUT, 15L); curl_easy_setopt(c, CURLOPT_LOW_SPEED_LIMIT, 1000L); curl_easy_setopt(c, CURLOPT_LOW_SPEED_TIME, 20L); curl_easy_setopt(c, CURLOPT_WRITEFUNCTION, take); curl_easy_setopt(c, CURLOPT_WRITEDATA, (void *)&b); curl_easy_setopt(c, CURLOPT_HEADERFUNCTION, head); curl_easy_setopt(c, CURLOPT_HEADERDATA, (void *)&b); curl_easy_setopt(c, CURLOPT_BUFFERSIZE, 262144L);
  if (n > 0) { if (off < 0) snprintf(r, sizeof r, "-%lld", (long long)n); else snprintf(r, sizeof r, "%lld-%lld", (long long)off, (long long)(off + n - 1)); curl_easy_setopt(c, CURLOPT_RANGE, r); }
  long st = -1; if (curl_easy_perform(c) != CURLE_OK || curl_easy_getinfo(c, CURLINFO_RESPONSE_CODE, &st) != CURLE_OK) { free(b.b); return -1; } *out = b.b, *len = b.n, *all = b.all; return (int)st;
}
double plat_free(const char *d) { struct statvfs s; return statvfs(d, &s) ? 1e12 : (double)s.f_bavail * (double)s.f_frsize; }
const char *plat_cache(void) {
  static char d[500]; if (*d) return d; char t[500]; const char *a = getenv("LAYERS_CACHE"), *h = getenv("HOME"), *x = getenv("XDG_CACHE_HOME"); if (!h) h = ".";
#ifdef __APPLE__
  (void)x; if (a) snprintf(t, sizeof t, "%s", a); else snprintf(t, sizeof t, "%s/Library/Caches/layers", h);
#else
  if (a) snprintf(t, sizeof t, "%s", a); else if (x) snprintf(t, sizeof t, "%s/layers", x); else { snprintf(t, sizeof t, "%s/.cache", h); mkdir(t, 0755); snprintf(t, sizeof t, "%s/.cache/layers", h); }
#endif
  mkdir(t, 0755); snprintf(d, sizeof d, "%s", t); return d;
}
void *plat_fn(void *p) { return p; }
void *plat_vulkan(void) {   /* MoltenVK itself, or the loader, where they lie */
  static const char *const n[] = {
#ifdef __APPLE__
    "@executable_path/libMoltenVK.dylib", "/opt/homebrew/lib/libMoltenVK.dylib", "/usr/local/lib/libMoltenVK.dylib", "libMoltenVK.dylib", "/opt/homebrew/lib/libvulkan.1.dylib", "/usr/local/lib/libvulkan.1.dylib"
#else
    "libvulkan.so.1", "libvulkan.so"
#endif
  };
  const char *own = getenv("LAYERS_VULKAN"); void *h = own ? dlopen(own, RTLD_NOW) : 0; for (size_t i = 0; !h && i < sizeof n / sizeof *n; i++) h = dlopen(n[i], RTLD_NOW | RTLD_LOCAL); return h ? dlsym(h, "vkGetInstanceProcAddr") : 0;
}
