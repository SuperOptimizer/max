/* none.c: no window: the program then only makes pictures (--shot) */
#include "app.h"
void (*plat_draw)(void);
bool plat_open(const char *t, int w, int h) { (void)t, (void)w, (void)h; fprintf(stderr, "this build has no window: use --shot\n"); return false; }
bool plat_next(Ev *e, int ms) { (void)e, (void)ms; return false; }
void plat_wake(void) {}
void plat_size(int *w, int *h, float *s) { *w = *h = 0, *s = 1; }
void plat_title(const char *s) { (void)s; }
const char *plat_surface_ext(void) { return 0; }
VkResult plat_surface(VkInstance i, PFN_vkGetInstanceProcAddr g, VkSurfaceKHR *s) { (void)i, (void)g, (void)s; return VK_ERROR_EXTENSION_NOT_PRESENT; }
