/* surf.c: the surface. Its file (surface-compressor's, one for a whole unwrap) is read over the web block by block; a patch is 64 x 64 nodes of it, every node or every second or fourth, with its normals */
#include "app.h"
#include "third_party/sfc/surfcomp.h"
#define LOCK(m) pthread_mutex_lock(&m)
#define UNLOCK(m) pthread_mutex_unlock(&m)
_Atomic int surf_busy;

/* ---- pieces of the file: 128 KB each ---- */
#define PG 131072
typedef struct Pg { u64 key; struct Pg *next; int state; size_t n; u8 *b; u32 seen; } Pg;
static Pg *pgs[1024]; static int npg; static u32 tick; static pthread_mutex_t pm = PTHREAD_MUTEX_INITIALIZER; static pthread_cond_t pc = PTHREAD_COND_INITIALIZER;
static Pg *piece(Surf *s, i64 k) {   /* comes back with its count raised (state > 2) so that it is not thrown away */
  const u64 key = (u64)s->id << 40 | (u64)k; const unsigned h = (unsigned)(key * 0x9e3779b97f4a7c15u >> 54); LOCK(pm); Pg *p;
  for (;;) { for (p = pgs[h]; p && p->key != key; p = p->next) {} if (!p || p->state != 1) break; pthread_cond_wait(&pc, &pm); }
  if (!p) { p = calloc(1, sizeof *p); p->key = key, p->next = pgs[h], pgs[h] = p, npg++; }
  if (p->state == 0) {
    p->state = 1; if (npg > 1200) for (int i = 0; i < 1024 && npg > 900; i++) for (Pg **q = &pgs[i]; *q;) { Pg *o = *q; if (o->state == 2 && tick - o->seen > 300) { *q = o->next; free(o->b), free(o), npg--; } else q = &o->next; }
    UNLOCK(pm); char n[620]; snprintf(n, sizeof n, "pg %s %lld/%lld", s->path, (long long)s->size, (long long)k); u8 *b = 0; size_t m = 0; const i64 off = k * PG, w = MIN(PG, s->size - off);
    if (!kept_read(n, &b, &m) || (i64)m != w) { free(b); b = web(s->path, off, w, &m, 0); if (b && (i64)m == w) kept_write(n, b, m); else free(b), b = 0; }
    LOCK(pm); p->b = b, p->n = b ? m : 0, p->state = b ? 2 : 0; pthread_cond_broadcast(&pc); if (!b) { UNLOCK(pm); return 0; }
  }
  p->seen = ++tick; p->state++; UNLOCK(pm); return p;
}
const char *surf_file; static pthread_mutex_t fm = PTHREAD_MUTEX_INITIALIZER;
static int read_at(void *u, uint64_t off, void *d, size_t n) {
  Surf *s = u; u8 *o = d; if (s->own) { LOCK(fm); const bool bad = fseeko(s->own, (off_t)off, SEEK_SET) || fread(d, 1, n, s->own) != n; UNLOCK(fm); return bad; } while (n) { const i64 k = (i64)(off / PG); const size_t a = (size_t)(off % PG); Pg *p = piece(s, k); if (!p) return 1; const size_t m = a < p->n ? MIN(n, p->n - a) : 0; if (m) memcpy(o, p->b + a, m); LOCK(pm); p->state--; UNLOCK(pm); if (!m) return 1; o += m, off += m, n -= m; } return 0;
}

/* ---- blocks of 64 x 64 nodes ---- */
typedef struct Bl { u64 key; struct Bl *next; int state, use; u32 seen; float (*p)[3]; u8 *ok; } Bl;   /* ok: 1 a place, 3 a place that was bridged, not followed (the channel "grade", where the file has one) */
static Bl *bls[2048]; static int nbl; static pthread_mutex_t bm = PTHREAD_MUTEX_INITIALIZER; static pthread_cond_t bc = PTHREAD_COND_INITIALIZER;
static Bl *block(Surf *s, int bx, int by) {
  const u64 key = (u64)s->id << 48 | (u64)by << 24 | (u64)bx; const unsigned h = (unsigned)(key * 0x9e3779b97f4a7c15u >> 53); LOCK(bm); Bl *p;
  for (;;) { for (p = bls[h]; p && p->key != key; p = p->next) {} if (!p || p->state != 1) break; p->use++; pthread_cond_wait(&bc, &bm); p->use--; }
  if (!p) { p = calloc(1, sizeof *p); p->key = key, p->next = bls[h], bls[h] = p, nbl++; }
  if (p->state == 0) {
    p->state = 1; if (nbl > 4000) for (int i = 0; i < 2048 && nbl > 3000; i++) for (Bl **q = &bls[i]; *q;) { Bl *o = *q; if (o->state == 2 && !o->use && tick - o->seen > 2000) { *q = o->next; free(o->p), free(o->ok), free(o), nbl--; } else q = &o->next; }
    UNLOCK(bm); float (*x)[3] = malloc(4096 * sizeof *x); u8 *ok = malloc(4096); bool good = sfc_read_xyz(s->rd, 0, (u64)bx, (u64)by, x, 12, 768, ok) == SFC_OK;
    if (good && s->grade > 0) { u8 g[4096], on[4096]; good = sfc_read_block(s->rd, (u32)s->grade, (u64)bx, (u64)by, g, 1, 64, on) == SFC_OK; if (good) for (int i = 0; i < 4096; i++) if (ok[i] && on[i] && g[i] == 1) ok[i] = 3; }
    LOCK(bm); if (good) p->p = x, p->ok = ok, p->state = 2; else free(x), free(ok), p->state = 0; pthread_cond_broadcast(&bc); if (!good) { UNLOCK(bm); return 0; }
  }
  p->seen = ++tick; p->use++; UNLOCK(bm); return p;
}
Surf *surf_open(const char *path, int sign) {   /* path " " size */
  static int ids; Surf *s = calloc(1, sizeof *s); const char *q = strrchr(path, ' '); snprintf(s->path, sizeof s->path, "%.*s", (int)(q - path), path); s->size = atoll(q + 1), s->id = (++ids << 1 | (sign < 0)) & 0xffff; sfc_reader *r = 0; if (surf_file) { if (!(s->own = fopen(surf_file, "rb"))) { free(s); return 0; } fseeko(s->own, 0, SEEK_END); s->size = ftello(s->own); }
  if (sfc_open(read_at, s, (u64)s->size, &r) != SFC_OK) { if (s->own) fclose(s->own); free(s); return 0; }
  const sfc_channel *c = sfc_channel_info(r, 0); s->rd = r, s->cols = (int)c->width, s->rows = (int)c->height, s->every = 8; { const int g = sfc_find_channel(r, "grade"); const sfc_channel *d = g > 0 ? sfc_channel_info(r, (u32)g) : 0; if (d && d->dtype == SFC_U8 && d->width == c->width && d->height == c->height) s->grade = g; } const size_t n = (size_t)sfc_metadata_size(r); char *m = calloc(n + 1, 1); double k; if (n && sfc_read_metadata(r, m, n) == SFC_OK) { const char *a = json_at(m, "scale"); if (a && (k = strtod(a + 1, 0)) > 0) s->every = 1 / k; json_str(m, "volume", s->volume, sizeof s->volume); if (json_num(m, "level", &k)) s->level = (int)k; json_num(m, "voxel_um", &s->um); } free(m); return s;
}

/* ---- patches ---- */
static Patch *tab[2048]; static Patch **want; static int nwant, atw; static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER; static pthread_cond_t cv = PTHREAD_COND_INITIALIZER; static Surf *own[65536];
void surf_lock(void) { LOCK(mu); } void surf_unlock(void) { UNLOCK(mu); }
static unsigned ph(u64 k) { return (unsigned)(k * 0x9e3779b97f4a7c15u >> 53); }
Patch *patch(Surf *s, int l, int r, int c, bool make) { const u64 key = (u64)s->id << 48 | (u64)l << 44 | (u64)r << 22 | (u64)c; Patch *p = tab[ph(key)]; while (p && p->key != key) p = p->next; if (!p && make) { own[s->id] = s; p = calloc(1, sizeof *p); p->key = key, p->slot = -1, p->next = tab[ph(key)], tab[ph(key)] = p; } return p; }
void patch_drop(Patch *c) { Patch **p = &tab[ph(c->key)]; while (*p != c) p = &(*p)->next; *p = c->next; free(c->node), free(c->need), free(c); }
void surf_want(Patch **q, int n) { static int cap; if (n > cap) want = realloc(want, (size_t)(cap = n + 256) * sizeof *want); if (n) memcpy(want, q, (size_t)n * sizeof *q); nwant = n, atw = 0; if (n) pthread_cond_broadcast(&cv); }
static int build(u64 key, Patch *o) {   /* fills base, node and good of o */
  Surf *s = own[key >> 48]; const int l = (int)(key >> 44 & 15), st = 1 << l, e = 6, r0 = (int)(key >> 22 & 0x3fffff) * 64 * st - PM * st - e, c0 = (int)(key & 0x3fffff) * 64 * st - PM * st - e, n = (PE - 1) * st + 2 * e + 1; const size_t nn = (size_t)n * (size_t)n;
  float (*P)[3] = calloc(nn, sizeof *P), (*S)[4] = calloc(nn, sizeof *S), (*T)[4] = malloc(nn * sizeof *T); u8 *ok = calloc(nn, 1); int good = 0, res = C_READY; double m[3] = {0};
  for (int by = MAX(0, r0) >> 6; by <= MIN(s->rows - 1, r0 + n - 1) >> 6; by++) for (int bx = MAX(0, c0) >> 6; bx <= MIN(s->cols - 1, c0 + n - 1) >> 6; bx++) {
    Bl *b = block(s, bx, by); if (!b) { res = C_FAILED; goto out; }
    for (int j = MAX(by * 64, r0); j < MIN(MIN(by * 64 + 64, s->rows), r0 + n); j++) for (int i = MAX(bx * 64, c0); i < MIN(MIN(bx * 64 + 64, s->cols), c0 + n); i++) { const int k = (j & 63) * 64 + (i & 63); const size_t q = (size_t)(j - r0) * (size_t)n + (size_t)(i - c0); if (b->ok[k] && b->p[k][2] > 0) { ok[q] = b->ok[k], good++; for (int a = 0; a < 3; a++) P[q][a] = b->p[k][a], m[a] += b->p[k][a]; } }
    LOCK(bm); b->use--; UNLOCK(bm);
  }
  if (good < 8) { res = C_EMPTY; goto out; }
  for (int a = 0; a < 3; a++) m[a] /= good, o->base[a] = (int)floor(m[a] / 4096) * 32;   /* (a multiple of 32 chunks: whole at every level) */
  const float org[3] = {(float)o->base[0] * 128, (float)o->base[1] * 128, (float)o->base[2] * 128}; float G[13]; for (int i = 0; i < 13; i++) G[i] = expf(-(float)((i - 6) * (i - 6)) / 4.5f);
  for (size_t q = 0; q < nn; q++) if (ok[q]) { for (int a = 0; a < 3; a++) P[q][a] -= org[a], S[q][a] = P[q][a]; S[q][3] = 1; }
  for (int j = 0; j < n; j++) for (int i = 0; i < n; i++) { float v[4] = {0}; for (int k = MAX(0, i - 6); k <= MIN(n - 1, i + 6); k++) for (int a = 0; a < 4; a++) v[a] += G[k - i + 6] * S[j * n + k][a]; memcpy(T[j * n + i], v, sizeof v); }
  for (int j = 0; j < n; j++) { float *v = calloc((size_t)n * 4, sizeof *v); for (int k = MAX(0, j - 6); k <= MIN(n - 1, j + 6); k++) { const float *t = (const float *)(T + k * n); for (int i = 0; i < 4 * n; i++) v[i] += G[k - j + 6] * t[i]; } for (int i = 0; i < n; i++) { const float w = v[4 * i + 3]; for (int a = 0; a < 3; a++) S[j * n + i][a] = w > 1e-3f ? v[4 * i + a] / w : 0; S[j * n + i][3] = w > 1e-3f ? 1 : 0; } free(v); }
  o->node = malloc(PE * PE * sizeof *o->node); o->good = 0; static const int dj[8] = {-1, -1, -1, 0, 0, 1, 1, 1}, di[8] = {-1, 0, 1, -1, 1, -1, 0, 1}; float (*Q)[3] = malloc(PE * PE * sizeof *Q); u8 *has = calloc(PE * PE, 1); int left = 0;
  for (int j = 0; j < PE; j++) for (int i = 0; i < PE; i++) {
    const size_t q = (size_t)(j * st + e) * (size_t)n + (size_t)(i * st + e); const int k = j * PE + i; u32 w = 0;
    if (ok[q]) memcpy(Q[k], P[q], 12), has[k] = 1; else if (S[q][3] > 0) memcpy(Q[k], S[q], 12), has[k] = 1; else left++;
    float d[2][3]; bool fine = true; for (int a = 0; a < 2; a++) { const size_t h = a ? 1 : (size_t)n; const int u = S[q + h][3] > 0, v = S[q - h][3] > 0; if (!u && !v) { fine = false; break; } const float *A = u ? S[q + h] : S[q], *B = v ? S[q - h] : S[q]; for (int b = 0; b < 3; b++) d[a][b] = A[b] - B[b]; }
    if (fine && ok[q]) { const float sg = s->id & 1 ? -1.f : 1.f; float v[3] = {sg * (d[0][1] * d[1][2] - d[0][2] * d[1][1]), sg * (d[0][2] * d[1][0] - d[0][0] * d[1][2]), sg * (d[0][0] * d[1][1] - d[0][1] * d[1][0])}; const float len = sqrtf(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]); if (len > 1e-6f) { for (int b = 0; b < 3; b++) w |= (u32)(511.5f + 511 * v[b] / len) << 10 * b; w |= ok[q] == 3 ? 3u << 30 : 1u << 30; if (j >= PM && j < PE - PM && i >= PM && i < PE - PM) o->good++; } }
    o->node[k][3] = w;
  }
  while (left) {   /* the holes are filled from their edges, so that the net of triangles stays whole */
    int did = 0; u8 *nh = malloc(PE * PE); memcpy(nh, has, PE * PE); for (int j = 0; j < PE; j++) for (int i = 0; i < PE; i++) if (!has[j * PE + i]) { float v[3] = {0}; int c = 0; for (int k = 0; k < 8; k++) { const int y = j + dj[k], x = i + di[k]; if (y < 0 || x < 0 || y >= PE || x >= PE || !has[y * PE + x]) continue; for (int a = 0; a < 3; a++) v[a] += Q[y * PE + x][a]; c++; } if (c) { for (int a = 0; a < 3; a++) Q[j * PE + i][a] = v[a] / (float)c; nh[j * PE + i] = 1, did++; } }
    memcpy(has, nh, PE * PE); free(nh); if (!did) break; left -= did;
  }
  if (left) o->good = 0;
  for (int k = 0; k < PE * PE; k++) memcpy(o->node[k], Q[k], 12);
  free(Q), free(has); if (!o->good) { free(o->node), o->node = 0; res = C_EMPTY; }
out:
  free(P), free(S), free(T), free(ok); return res;
}
static void *worker(void *a) {
  (void)a; LOCK(mu);
  for (;;) {
    while (atw < nwant && want[atw]->state != C_QUEUED) atw++;
    if (atw >= nwant) { pthread_cond_wait(&cv, &mu); continue; }
    Patch *p = want[atw++], t = {0}; p->state = C_LOADING; const u64 key = p->key; UNLOCK(mu); surf_busy++; const int s = build(key, &t); surf_busy--; LOCK(mu);
    memcpy(p->base, t.base, sizeof t.base), p->node = t.node, p->good = t.good, p->state = s; UNLOCK(mu); wake(); LOCK(mu);
  }
  return 0;
}
void surf_start(void) { for (int i = 0; i < 16; i++) spawn(worker); }
void surf_sweep(u32 f) { surf_lock(); for (int i = 0; i < 2048; i++) for (Patch *c = tab[i], *n; c; c = n) { n = c->next; if (c->seen + 200 < f && (c->state == C_QUEUED || c->state == C_READY || c->state == C_EMPTY || c->state == C_FAILED || c->state == C_NONE)) { bool q = false; for (int j = atw; j < nwant; j++) q |= want[j] == c; if (!q) patch_drop(c); } } surf_unlock(); }
