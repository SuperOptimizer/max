/* app.h: what the files of the program share. main.c: the window's contents; ui.c: its controls; gpu.c: Vulkan; stream.c: the scan, chunk by chunk, and files from the web; surf.c: the surface, patch by patch; jpeg.c: ink pictures; win.c, mac.m, none.c: the system */
#ifndef APP_H
#define APP_H
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#define VK_NO_PROTOTYPES
#include <vulkan/vulkan_core.h>
typedef uint8_t u8; typedef uint16_t u16; typedef uint32_t u32; typedef uint64_t u64; typedef int64_t i64;
#define MIN(a, b) ((a) < (b) ? (a) : (b))
#define MAX(a, b) ((a) > (b) ? (a) : (b))
static inline float clampf(float v, float a, float b) { return v < a ? a : v > b ? b : v; }
static inline double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec; }

/* ---- the system ---- */
enum { E_NONE, E_QUIT, E_MOVE, E_DOWN, E_UP, E_WHEEL, E_PAN, E_ZOOM, E_KEY, E_KEYUP, E_SIZE };
enum { K_ESC = 27, K_LEFT = 256, K_RIGHT, K_UP, K_DOWN, K_PGUP, K_PGDN };
enum { MOD_SHIFT = 1, MOD_CTRL = 2 };
typedef struct { int t, key, mod; float x, y, dx, dy; } Ev;   /* (x y in pixels of the window; a button's number or a key in key) */
bool plat_open(const char *title, int w, int h);
bool plat_next(Ev *e, int ms);          /* the next event; waits for one as long as ms */
void plat_wake(void);                   /* ends the waiting; from any thread */
void plat_size(int *w, int *h, float *scale);
void plat_title(const char *s);
void *plat_vulkan(void);                /* vkGetInstanceProcAddr */
void *plat_fn(void *p);                 /* a function that Vulkan gave, as this program may call it */
const char *plat_surface_ext(void);     /* 0: no window */
VkResult plat_surface(VkInstance, PFN_vkGetInstanceProcAddr, VkSurfaceKHR *);
const char *plat_cache(void);           /* a folder for what is kept */
double plat_free(const char *dir);      /* bytes free on its disk */
int net_get(const char *url, i64 off, i64 n, u8 **out, size_t *len, i64 *all);   /* the answer's number, below 0: none; n > 0: that many bytes from off, off < 0: the last n. out: to be freed, a 0 behind it. all: of an answer to a part, the length of the whole file */
extern void (*plat_draw)(void);         /* called while the window is being pulled larger */

/* ---- stream.c ---- */
#define ROOT "https://dl.ash2txt.org/community-uploads/forrest/"
typedef struct { char path[400]; int nl; struct { int n[3], N; float q; } l[6]; int id; } Vol;   /* levels of a scan: voxels z y x, chunks to a shard's side, the codec's step */
enum { C_NONE, C_QUEUED, C_LOADING, C_READY, C_GPU, C_EMPTY, C_FAILED };
typedef struct Ck { u64 key; struct Ck *next; int state, slot, tries; u32 seen; float pri; u8 *data; double when; u16 hist[64]; } Ck;   /* hist: of some of its voxels, 4 values to a bin */
#define KEY(vol, l, z, y, x) ((u64)(vol) << 48 | (u64)(l) << 42 | (u64)(z) << 28 | (u64)(y) << 14 | (u64)(x))
i64 web_size(const char *path);      /* of a file, asked for once a day; -1: not there */
u8 *web(const char *path, i64 off, i64 n, size_t *len, int *status);    /* from ROOT; 0: nothing. Tried again when the line breaks */
u8 *web_kept(const char *path, size_t *len, double age);               /* a whole file, kept on the disk as many seconds */
Vol *vol_open(const char *path);        /* path without the level; 0: not a volcomp scan */
void stream_start(Vol *(*of)(int id));
void stream_lock(void); void stream_unlock(void);
Ck *chunk(u64 key, bool make);          /* under the lock, as all below */
void chunk_drop(Ck *);
void stream_want(Ck **q, int n);        /* what is to be fetched, in this order */
extern _Atomic long net_bytes; extern _Atomic int net_busy, news;       /* news: counts what has arrived */
void wake(void);
void spawn(void *(*f)(void *));           /* a thread of its own */
bool kept_read(const char *name, u8 **b, size_t *n); void kept_write(const char *name, const void *b, size_t n); void kept_tidy(void);
bool json_num(const char *s, const char *key, double *v); bool json_str(const char *s, const char *key, char *o, size_t n); const char *json_at(const char *s, const char *key);

/* ---- surf.c ---- */
#define PE 81                           /* nodes to a side of a patch: 64 and 8 more all round, and one */
#define PM 8
typedef struct Patch {
  u64 key; struct Patch *next; int state, slot; u32 seen; float pri;       /* state as of a chunk */
  int base[3]; u32 (*node)[4]; int good;                                   /* base: the chunk its places count from, x y z; good: nodes with surface */
  u64 *need; int nneed, needl; float needa, needb;                         /* chunks it touches at level needl for layers needa .. needb */
} Patch;
typedef struct { char path[500]; void *rd; i64 size; int cols, rows, id, level, grade; FILE *own; double every, um; char volume[200]; } Surf;   /* every: voxels of the finest level to a node; um: their size; grade: its channel of grades, 0: none */
Surf *surf_open(const char *path, int sign);   /* sign: 1, or -1 to look from the other side */
extern const char *surf_file; /* a surface on this disk to look at in place of the published one */
void surf_start(void);
Patch *patch(Surf *s, int l, int r, int c, bool make);   /* patch r, c of 64 << l nodes; under surf_lock */
void surf_lock(void); void surf_unlock(void); void surf_want(Patch **q, int n); void patch_drop(Patch *);
extern _Atomic int surf_busy;

/* ---- jpeg.c ---- */
u8 *jpeg_half(const u8 *b, size_t n, int *w, int *h, int *fw, int *fh);   /* the grey of a baseline JPEG at half its size */

/* ---- gpu.c ---- */
typedef struct { float mvp[16], eye[4], inv[4]; int lev[4], mode[4]; float ray[4], alpha[4], beer[4], light[4], ink[4][4], win[4], opt[4], over[4], over2[4], area[4], screen[4]; } Uni;
typedef struct { float a[4]; int b[4]; float c[4]; } Inst;
typedef struct { float x, y, u, v; u8 c[4]; } Vtx;
typedef struct { Uni u; const Inst *inst; int ninst; bool sheet; const Vtx *vtx; int nvtx; bool stats; } Frame;   /* sheet: blend the layers again (else the last picture is used) */
bool gpu_open(int w, int h, double mb, int which, bool list);
void gpu_resize(int w, int h);
int gpu_slots(void);                    /* chunks it holds */
int gpu_patches(void);
bool gpu_begin(void);                   /* before the three below */
bool gpu_chunk(int slot, const u8 *d);  /* false: no more in this frame */
bool gpu_patch(int slot, const u32 (*node)[4]);
void gpu_page(int at, u32 v);
void gpu_end(const Frame *f);
void gpu_ink(int k, const u8 *d, int w, int h);   /* picture k of 4; d 0: none */
void gpu_maps(const u8 *rgba);          /* 256 x 16 */
int gpu_stats(const u16 **half4, int *w, int *h);   /* the last picture made smaller, 4 half floats to a pixel; its number, 0: none yet */
u8 *gpu_shot(int *w, int *h);           /* the window as it was drawn last, r g b a */
void gpu_idle(void); extern char gpu_name[256]; extern double gpu_ms;

/* ---- ui.c ---- */
typedef struct { float x, y, w, h; } Box;
extern const Vtx *ui_vtx; extern int ui_nvtx;
void ui_begin(float scale, float mx, float my, bool down, bool pressed, float wheel, int key);
bool ui_end(void);                      /* true: to be drawn again at once */
void ui_panel(Box r); void ui_panel_end(void);
void ui_head(const char *s); void ui_text(const char *s); void ui_gap(float h); void ui_line(void);
bool ui_slider(const char *id, const char *name, float *v, float lo, float hi, float def, float step, const char *fmt);
bool ui_check(const char *name, float *v);
bool ui_buttons(const char *const *names, int n, int across, float *v);
bool ui_button(const char *name, bool on);
bool ui_two(const char *a, const char *b, int *which);
bool ui_combo(const char *id, const char *name, const char *const *items, int n, int *v);
void ui_curve(const float *y, int n, float a, float b);
void ui_rect(Box r, u32 rgba); float ui_str(float x, float y, float px, u32 rgba, const char *s); float ui_width(float px, const char *s);
extern bool ui_hot;                     /* the pointer belongs to the controls */
void png_write(const char *path, const u8 *rgba, int w, int h);
#endif
