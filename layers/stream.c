/* stream.c: files from the web, kept on the disk, and the scan's chunks of 128^3 voxels: fetched, unpacked and handed to main.c, which puts them on the card */
#include "app.h"
#include "third_party/volcomp.h"
#include <dirent.h>
#include <errno.h>
#include <sys/stat.h>
#include <unistd.h>
#include <utime.h>
_Atomic long net_bytes; _Atomic int net_busy, news;
void wake(void) { atomic_fetch_add(&news, 1); plat_wake(); }

/* ---- kept files: one folder of each first two letters of a name's sum ---- */
static u64 sum(const char *s) { u64 h = 0xcbf29ce484222325u; for (; *s; s++) h = (h ^ (u8)*s) * 0x100000001b3u; h ^= h >> 31; h *= 0x9e3779b97f4a7c15u; return h ^ h >> 29; }
static void kept_name(const char *name, char *f, size_t n, bool dir) { const u64 h = sum(name); snprintf(f, n, "%s/%02x", plat_cache(), (unsigned)(h >> 56)); if (dir) mkdir(f, 0755); const size_t k = strlen(f); snprintf(f + k, n - k, "/%014llx", (unsigned long long)(h & 0xffffffffffffff)); }
static u8 *file_read(const char *f, size_t *n) {
  FILE *p = fopen(f, "rb"); if (!p) return 0;
  fseek(p, 0, SEEK_END); const long k = ftell(p); rewind(p); u8 *b = k >= 0 ? malloc((size_t)k + 1) : 0; if (!b || fread(b, 1, (size_t)k, p) != (size_t)k) { free(b); fclose(p); return 0; }
  fclose(p); b[k] = 0; *n = (size_t)k; return b;
}
bool kept_read(const char *name, u8 **b, size_t *n) { char f[900]; kept_name(name, f, sizeof f, false); *b = file_read(f, n); if (*b) utime(f, 0); return *b != 0; }
static _Atomic int full;   /* the disk is nearly so: nothing more is kept */
void kept_write(const char *name, const void *b, size_t n) {
  static _Atomic unsigned turn; char f[900], t[940]; if (full) return;
  kept_name(name, f, sizeof f, true); snprintf(t, sizeof t, "%s.%u", f, atomic_fetch_add(&turn, 1)); FILE *p = fopen(t, "wb"); if (!p) return;
  const bool ok = fwrite(b, 1, n, p) == n; if (fclose(p) || !ok || rename(t, f)) remove(t);
}
typedef struct { time_t t; i64 n; char f[20]; } Old;
static int older(const void *a, const void *b) { const Old *p = a, *q = b; return p->t < q->t ? -1 : p->t > q->t; }
void kept_tidy(void) {   /* the longest unused go: at most a tenth of what is free is filled, and never more than 24 GB */
  Old *o = 0; int n = 0, cap = 0; i64 all = 0; char d[900], f[960];
  for (int k = 0; k < 256; k++) {
    snprintf(d, sizeof d, "%s/%02x", plat_cache(), k); DIR *D = opendir(d); if (!D) continue;
    for (struct dirent *e; (e = readdir(D));) { struct stat s; if (e->d_name[0] == '.' || strlen(e->d_name) > 16) continue; snprintf(f, sizeof f, "%s/%s", d, e->d_name); if (stat(f, &s) || !S_ISREG(s.st_mode)) continue; if (n == cap) o = realloc(o, (size_t)(cap = cap ? 2 * cap : 4096) * sizeof *o); o[n].t = s.st_mtime, o[n].n = s.st_size; snprintf(o[n].f, sizeof o[n].f, "%02x/%.16s", k, e->d_name); all += o[n++].n; }
    closedir(D);
  }
  const double free_ = plat_free(plat_cache()); const i64 most = (i64)MIN(24e9, MAX(5e8, .1 * (free_ + (double)all)));
  if (all > most) { qsort(o, (size_t)n, sizeof *o, older); const i64 aim = most / 10 * 8; for (int i = 0; i < n && all > aim; i++) { snprintf(f, sizeof f, "%s/%s", plat_cache(), o[i].f); if (!remove(f)) all -= o[i].n; } }
  full = free_ < 2e9; free(o);
}

/* ---- the web ---- */
u8 *web(const char *path, i64 off, i64 n, size_t *len, int *status) {
  char url[1200]; u8 *b = 0; int s = -1; *len = 0; snprintf(url, sizeof url, "%s%s", strncmp(path, "http", 4) ? ROOT : "", path); atomic_fetch_add(&net_busy, 1);
  for (int k = 0; k < 5; k++) {
    i64 all; s = net_get(url, off, n, &b, len, &all); if (s == 200 || s == 206 || s == 404 || s == 416) break;
    free(b), b = 0; struct timespec t = {k > 1, 250000000L * (k + 1) % 1000000000L}; nanosleep(&t, 0);
  }
  atomic_fetch_sub(&net_busy, 1); atomic_fetch_add(&net_bytes, (long)*len); if (status) *status = s; if (s != 200 && s != 206) { free(b); b = 0; *len = 0; } return b;
}
i64 web_size(const char *path) {
  char f[900], k[700], t[40]; u8 *b = 0; size_t n; struct stat s; snprintf(k, sizeof k, "size %s", path); kept_name(k, f, sizeof f, false); i64 all = -1; if (!stat(f, &s) && difftime(time(0), s.st_mtime) < 86400 && (b = file_read(f, &n))) { all = atoll((char *)b); free(b); return all; }
  char url[1200]; snprintf(url, sizeof url, "%s%s", ROOT, path); for (int i = 0; i < 3; i++) { const int st = net_get(url, 0, 1, &b, &n, &all); if (st > 0) free(b); if (st == 206 && all > 0) { kept_write(k, t, (size_t)snprintf(t, sizeof t, "%lld", (long long)all)); return all; } if (st > 0 && st < 500) return -1; } return (b = file_read(f, &n)) ? atoll((char *)b) : -1;
}
u8 *web_kept(const char *path, size_t *len, double age) {
  u8 *b; char f[900]; struct stat s; kept_name(path, f, sizeof f, false); if (!stat(f, &s) && difftime(time(0), s.st_mtime) < age && (b = file_read(f, len))) return b;
  int st; b = web(path, 0, 0, len, &st); if (b) { kept_write(path, b, *len); return b; } return st != 404 ? file_read(f, len) : 0;   /* (no line: the old one) */
}

/* ---- a little JSON: the value behind a key, wherever it stands ---- */
const char *json_at(const char *s, const char *key) { char k[80]; snprintf(k, sizeof k, "\"%s\"", key); const size_t n = strlen(k); for (const char *p = s; (p = strstr(p, k)); p += n) { const char *q = p + n; while (*q == ' ' || *q == '\n' || *q == '\r' || *q == '\t') q++; if (*q == ':') { q++; while (*q == ' ' || *q == '\n' || *q == '\r' || *q == '\t') q++; return q; } } return 0; }
bool json_num(const char *s, const char *key, double *v) { const char *p = json_at(s, key); char *e; if (!p) return false; const double x = strtod(p, &e); if (e == p) return false; *v = x; return true; }
bool json_str(const char *s, const char *key, char *o, size_t n) { const char *p = json_at(s, key); if (!p || *p != '"') return false; size_t i = 0; for (p++; *p && *p != '"' && i + 1 < n; p++) { if (*p == '\\' && p[1]) p++; o[i++] = *p; } o[i] = 0; return true; }

/* ---- a scan ---- */
Vol *vol_open(const char *path) {
  static int ids; Vol *v = calloc(1, sizeof *v); snprintf(v->path, sizeof v->path, "%s", path);
  for (int l = 0; l < 6; l++) {
    char f[460]; size_t n; snprintf(f, sizeof f, "%s/%d/zarr.json", path, l); char *s = (char *)web_kept(f, &n, 30 * 86400.); if (!s) break;
    const char *a = json_at(s, "shape"), *g = json_at(s, "chunk_grid"), *c = json_at(s, "codecs"), *q; double k = 1; int N = 0;
    bool ok = a && g && c && sscanf(a, "[ %d , %d , %d", v->l[l].n, v->l[l].n + 1, v->l[l].n + 2) == 3 && (q = json_at(g, "chunk_shape")) && sscanf(q, "[ %d", &N) == 1 && strstr(c, "\"sharding_indexed\"") && strstr(c, "\"volcomp\"") && (q = json_at(c, "chunk_shape")) && atoi(q + 1 + strspn(q + 1, " \n\r\t")) == 128;
    if (ok && (q = strstr(c, "\"volcomp\""))) json_num(q, "q", &k); free(s); if (!ok) break;
    v->l[l].N = N / 128, v->l[l].q = (float)k, v->nl = l + 1;
  }
  if (!v->nl) { free(v); return 0; } v->id = ++ids & 255; extern Vol *vols_[]; vols_[v->id] = v; return v;
}

/* ---- where the chunks of a shard lie ---- */
typedef struct Ix { u64 key; struct Ix *next; int state; u64 (*at)[2]; } Ix;   /* state 1: being read, 2: there (at 0: no such shard), 3: the line broke */
static Ix *ix[1024]; static pthread_mutex_t ixm = PTHREAD_MUTEX_INITIALIZER; static pthread_cond_t ixc = PTHREAD_COND_INITIALIZER;
static Ix *shard(const Vol *v, int l, int z, int y, int x) {
  const u64 key = KEY(v->id, l, z, y, x); const unsigned h = (unsigned)(key * 0x9e3779b97f4a7c15u >> 54); pthread_mutex_lock(&ixm); Ix *p = ix[h]; while (p && p->key != key) p = p->next;
  if (!p) { p = calloc(1, sizeof *p); p->key = key, p->state = 3, p->next = ix[h], ix[h] = p; }
  while (p->state == 1) pthread_cond_wait(&ixc, &ixm);
  if (p->state == 3) {
    p->state = 1; pthread_mutex_unlock(&ixm); char f[500], k[560]; const size_t n = (size_t)v->l[l].N * (size_t)v->l[l].N * (size_t)v->l[l].N; snprintf(f, sizeof f, "%s/%d/c/%d/%d/%d", v->path, l, z, y, x); snprintf(k, sizeof k, "ix %s", f);
    u8 *b = 0; size_t m = 0; int s = 200; if (!kept_read(k, &b, &m) || (m && m != 16 * n + 4)) { free(b); b = web(f, -1, (i64)(16 * n + 4), &m, &s); if (s == 404) kept_write(k, "", 0); else if (b && m == 16 * n + 4) kept_write(k, b, m); else if (b) free(b), b = 0, s = -1; }
    pthread_mutex_lock(&ixm); if (b && m) { p->at = malloc(16 * n); memcpy(p->at, b, 16 * n); } free(b); p->state = s == 200 || s == 206 || s == 404 ? 2 : 3; pthread_cond_broadcast(&ixc);
  }
  pthread_mutex_unlock(&ixm); return p;
}

/* ---- chunks ---- */
static Ck *tab[8192]; static Ck **want; static int nwant, atw; static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER; static pthread_cond_t cv = PTHREAD_COND_INITIALIZER; static Vol *(*vol_of)(int);
void stream_lock(void) { pthread_mutex_lock(&mu); } void stream_unlock(void) { pthread_mutex_unlock(&mu); }
static unsigned ckh(u64 k) { return (unsigned)(k * 0x9e3779b97f4a7c15u >> 51); }
Ck *chunk(u64 key, bool make) { Ck *p = tab[ckh(key)]; while (p && p->key != key) p = p->next; if (!p && make) { p = calloc(1, sizeof *p); p->key = key, p->slot = -1, p->next = tab[ckh(key)], tab[ckh(key)] = p; } return p; }
void chunk_drop(Ck *c) { Ck **p = &tab[ckh(c->key)]; while (*p != c) p = &(*p)->next; *p = c->next; free(c->data); free(c); }
void stream_want(Ck **q, int n) { static int cap; if (n > cap) want = realloc(want, (size_t)(cap = n + 1024) * sizeof *want); if (n) memcpy(want, q, (size_t)n * sizeof *q); nwant = n, atw = 0; if (n) pthread_cond_broadcast(&cv); }
static int fetch(u64 key, u8 **out, u16 *hist) {
  const int vid = (int)(key >> 48), l = (int)(key >> 42 & 63), k[3] = {(int)(key >> 28 & 16383), (int)(key >> 14 & 16383), (int)(key & 16383)}; const Vol *v = vol_of(vid); if (!v) return C_FAILED;
  const int N = v->l[l].N; char f[500], name[600]; snprintf(f, sizeof f, "%s/%d/c/%d/%d/%d", v->path, l, k[0] / N, k[1] / N, k[2] / N); snprintf(name, sizeof name, "ck %s/%d/%d.%d.%d", v->path, l, k[0], k[1], k[2]); u8 *b = 0; size_t n = 0;
  if (!kept_read(name, &b, &n)) {
    const Ix *p = shard(v, l, k[0] / N, k[1] / N, k[2] / N); if (p->state != 2) return C_FAILED; const u64 *e = p->at ? p->at[(k[0] % N * N + k[1] % N) * N + k[2] % N] : 0; if (!e || e[0] == ~0ull || !e[1]) return C_EMPTY;
    b = web(f, (i64)e[0], (i64)e[1], &n, 0); if (!b || n != e[1]) { free(b); return C_FAILED; } kept_write(name, b, n);
  }
  u8 *d = malloc(2097152); if (volcomp_decode(b, n, d, 2097152) != VOLCOMP_OK) { free(b), free(d); return C_EMPTY; }
  free(b); if (v->l[l].q >= 8) volcomp_deblock(d, 128, 128, 128, v->l[l].q); for (int i = 37; i < 2097152; i += 251) hist[d[i] >> 2]++; *out = d; return C_READY;   /* (what its voxels are like: for limits found by themselves) */
}
static void *worker(void *a) {
  (void)a; pthread_mutex_lock(&mu);
  for (;;) {
    while (atw < nwant && want[atw]->state != C_QUEUED) atw++;
    if (atw >= nwant) { pthread_cond_wait(&cv, &mu); continue; }
    Ck *c = want[atw++]; const u64 key = c->key; c->state = C_LOADING; pthread_mutex_unlock(&mu); u8 *d = 0; u16 hi[64] = {0}; const int s = fetch(key, &d, hi); pthread_mutex_lock(&mu);   /* (a chunk that is loading is never dropped) */
    memcpy(c->hist, hi, sizeof hi); c->data = d, c->state = s, c->when = now(), c->tries++; pthread_mutex_unlock(&mu); wake(); pthread_mutex_lock(&mu);
  }
  return 0;
}
static void *tidier(void *a) { (void)a; for (;;) { kept_tidy(); struct timespec t = {120, 0}; nanosleep(&t, 0); } return 0; }
void spawn(void *(*f)(void *)) { pthread_t t; pthread_attr_t a; pthread_attr_init(&a); pthread_attr_setstacksize(&a, 8 << 20); pthread_attr_setdetachstate(&a, PTHREAD_CREATE_DETACHED); pthread_create(&t, &a, f, 0); pthread_attr_destroy(&a); }   /* (a Mac gives a thread half a megabyte unless told) */
void stream_start(Vol *(*of)(int)) { vol_of = of; for (int i = 0; i < 32; i++) spawn(worker); spawn(tidier); }
Vol *vols_[256];
Vol *vol_find(int id) { return vols_[id & 255]; }
void stream_sweep(u32 f) { stream_lock(); for (int i = 0; i < 8192; i++) for (Ck *c = tab[i], *n; c; c = n) { n = c->next; if (c->seen + 200 < f && (c->state == C_QUEUED || c->state == C_READY || c->state == C_EMPTY || c->state == C_FAILED || c->state == C_NONE)) { bool q = false; for (int j = atw; j < nwant; j++) q |= want[j] == c; if (!q) chunk_drop(c); } } stream_unlock(); }
