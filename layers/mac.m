/* mac.m: the window and its events on macOS; the picture goes through MoltenVK into a CAMetalLayer */
#import <Cocoa/Cocoa.h>
#import <QuartzCore/CAMetalLayer.h>
#undef MIN
#undef MAX
#include "app.h"
typedef struct { VkStructureType t; const void *n; VkFlags f; const void *layer; } MetalSurface;   /* (VkMetalSurfaceCreateInfoEXT) */
static Ev evs[256]; static unsigned evw, evr; static NSWindow *win; static NSView *view; static CAMetalLayer *ml; void (*plat_draw)(void);
static void push(Ev e) { if (evw - evr < 255) evs[evw++ & 255] = e; }
static int mods(NSEventModifierFlags f) { return (f & NSEventModifierFlagShift ? MOD_SHIFT : 0) | (f & (NSEventModifierFlagCommand | NSEventModifierFlagControl) ? MOD_CTRL : 0); }
static float scale(void) { return win ? (float)win.backingScaleFactor : 1; }
static void fit(void) { const NSSize s = [view convertSizeToBacking:view.bounds.size]; ml.contentsScale = win.backingScaleFactor; ml.drawableSize = CGSizeMake(s.width, s.height); }
@interface LayersView : NSView
@end
@implementation LayersView
- (BOOL)isFlipped { return YES; }
- (BOOL)acceptsFirstResponder { return YES; }
- (BOOL)acceptsFirstMouse:(NSEvent *)e { (void)e; return YES; }
- (BOOL)wantsUpdateLayer { return YES; }
- (CALayer *)makeBackingLayer { ml = [CAMetalLayer layer]; ml.opaque = YES; return ml; }
- (void)updateTrackingAreas { [super updateTrackingAreas]; for (NSTrackingArea *a in self.trackingAreas.copy) [self removeTrackingArea:a]; [self addTrackingArea:[[NSTrackingArea alloc] initWithRect:self.bounds options:NSTrackingMouseMoved | NSTrackingActiveInKeyWindow | NSTrackingInVisibleRect owner:self userInfo:nil]]; }
- (void)put:(int)t key:(int)k of:(NSEvent *)e { const NSPoint p = [self convertPoint:e.locationInWindow fromView:nil]; const float s = scale(); push((Ev){.t = t, .key = k, .x = (float)p.x * s, .y = (float)p.y * s, .mod = mods(e.modifierFlags)}); }
- (void)mouseMoved:(NSEvent *)e { [self put:E_MOVE key:0 of:e]; }
- (void)mouseDragged:(NSEvent *)e { [self put:E_MOVE key:0 of:e]; }
- (void)rightMouseDragged:(NSEvent *)e { [self put:E_MOVE key:0 of:e]; }
- (void)otherMouseDragged:(NSEvent *)e { [self put:E_MOVE key:0 of:e]; }
- (void)mouseDown:(NSEvent *)e { [self put:E_DOWN key:e.modifierFlags & NSEventModifierFlagControl ? 1 : 0 of:e]; }   /* (control and a click: the right button) */
- (void)mouseUp:(NSEvent *)e { [self put:E_UP key:0 of:e]; }
- (void)rightMouseDown:(NSEvent *)e { [self put:E_DOWN key:1 of:e]; }
- (void)rightMouseUp:(NSEvent *)e { [self put:E_UP key:1 of:e]; }
- (void)otherMouseDown:(NSEvent *)e { [self put:E_DOWN key:2 of:e]; }
- (void)otherMouseUp:(NSEvent *)e { [self put:E_UP key:2 of:e]; }
- (void)scrollWheel:(NSEvent *)e {
  const NSPoint p = [self convertPoint:e.locationInWindow fromView:nil]; const float s = scale(); const bool pad = e.hasPreciseScrollingDeltas;
  push((Ev){.t = pad ? E_PAN : E_WHEEL, .x = (float)p.x * s, .y = (float)p.y * s, .dx = (float)e.scrollingDeltaX * (pad ? s : 1), .dy = (float)e.scrollingDeltaY * (pad ? s : 1), .mod = mods(e.modifierFlags)});
}
- (void)magnifyWithEvent:(NSEvent *)e { const NSPoint p = [self convertPoint:e.locationInWindow fromView:nil]; const float s = scale(); push((Ev){.t = E_ZOOM, .x = (float)p.x * s, .y = (float)p.y * s, .dx = (float)e.magnification}); }
static int keyof(NSEvent *e) {
  switch (e.keyCode) { case 123: return K_LEFT; case 124: return K_RIGHT; case 125: return K_DOWN; case 126: return K_UP; case 116: return K_PGUP; case 121: return K_PGDN; case 53: return K_ESC; case 49: return ' '; default: break; }
  NSString *s = e.charactersIgnoringModifiers.uppercaseString; const int c = s.length ? [s characterAtIndex:0] : 0; return c == '{' ? '[' : c == '}' ? ']' : c == '+' ? '=' : c == '_' ? '-' : c < 128 ? c : 0;
}
- (void)keyDown:(NSEvent *)e { push((Ev){.t = E_KEY, .key = keyof(e), .x = e.isARepeat, .mod = mods(e.modifierFlags)}); }
- (void)keyUp:(NSEvent *)e { push((Ev){.t = E_KEYUP, .key = keyof(e), .mod = mods(e.modifierFlags)}); }
- (void)resized { fit(); push((Ev){.t = E_SIZE}); if (self.inLiveResize && plat_draw) plat_draw(); }
- (void)setFrameSize:(NSSize)s { [super setFrameSize:s]; if (win) [self resized]; }
- (void)viewDidChangeBackingProperties { [super viewDidChangeBackingProperties]; if (win) [self resized]; }
@end
@interface LayersApp : NSObject <NSApplicationDelegate, NSWindowDelegate>
@end
@implementation LayersApp
- (BOOL)windowShouldClose:(NSWindow *)w { (void)w; push((Ev){.t = E_QUIT}); return NO; }
- (NSApplicationTerminateReply)applicationShouldTerminate:(NSApplication *)a { (void)a; push((Ev){.t = E_QUIT}); return NSTerminateCancel; }
@end
static LayersApp *app;
bool plat_open(const char *title, int w, int h) {
  @autoreleasepool {
    [NSApplication sharedApplication]; [NSApp setActivationPolicy:NSApplicationActivationPolicyRegular]; app = [LayersApp new]; NSApp.delegate = app;
    NSMenu *bar = [NSMenu new], *m = [NSMenu new]; NSMenuItem *i = [NSMenuItem new]; [bar addItem:i]; [m addItemWithTitle:@"Hide Layers" action:@selector(hide:) keyEquivalent:@"h"]; [m addItemWithTitle:@"Full Screen" action:@selector(toggleFullScreen:) keyEquivalent:@"f"]; [m addItem:[NSMenuItem separatorItem]]; [m addItemWithTitle:@"Close" action:@selector(performClose:) keyEquivalent:@"w"]; [m addItemWithTitle:@"Quit Layers" action:@selector(terminate:) keyEquivalent:@"q"]; i.submenu = m; NSApp.mainMenu = bar;
    const NSRect f = NSScreen.mainScreen.visibleFrame; const double W = MIN(w, f.size.width), H = MIN(h, f.size.height - 28);
    NSWindow *n = [[NSWindow alloc] initWithContentRect:NSMakeRect(0, 0, W, H) styleMask:NSWindowStyleMaskTitled | NSWindowStyleMaskClosable | NSWindowStyleMaskMiniaturizable | NSWindowStyleMaskResizable backing:NSBackingStoreBuffered defer:NO]; if (!n) return false;
    n.releasedWhenClosed = NO; n.delegate = app; n.title = @(title); n.collectionBehavior = NSWindowCollectionBehaviorFullScreenPrimary; view = [[LayersView alloc] initWithFrame:NSMakeRect(0, 0, W, H)]; view.wantsLayer = YES; n.contentView = view; win = n; [n makeFirstResponder:view]; [n center]; fit(); [NSApp finishLaunching]; [n makeKeyAndOrderFront:nil]; [NSApp activateIgnoringOtherApps:YES];
  }
  return true;
}
static bool popev(Ev *e) { if (evr == evw) return false; *e = evs[evr++ & 255]; return true; }
bool plat_next(Ev *e, int ms) {
  if (popev(e)) return true;
  @autoreleasepool {
    NSDate *until = ms ? [NSDate dateWithTimeIntervalSinceNow:ms * .001] : NSDate.distantPast;
    for (NSEvent *n; (n = [NSApp nextEventMatchingMask:NSEventMaskAny untilDate:until inMode:NSDefaultRunLoopMode dequeue:YES]); until = NSDate.distantPast) {
      if (n.type == NSEventTypeApplicationDefined) continue;
      if (n.type == NSEventTypeKeyUp && n.modifierFlags & NSEventModifierFlagCommand) [win sendEvent:n]; else [NSApp sendEvent:n];
    }
  }
  return popev(e);
}
void plat_wake(void) { if (!win) return; @autoreleasepool { [NSApp postEvent:[NSEvent otherEventWithType:NSEventTypeApplicationDefined location:NSZeroPoint modifierFlags:0 timestamp:0 windowNumber:0 context:nil subtype:0 data1:0 data2:0] atStart:NO]; } }
void plat_size(int *w, int *h, float *s) { const NSSize b = [view convertSizeToBacking:view.bounds.size]; *w = (int)b.width, *h = (int)b.height, *s = scale(); }
void plat_title(const char *s) { @autoreleasepool { win.title = @(s); } }
const char *plat_surface_ext(void) { return win ? "VK_EXT_metal_surface" : 0; }
VkResult plat_surface(VkInstance in, PFN_vkGetInstanceProcAddr gip, VkSurfaceKHR *s) { const MetalSurface c = {VK_STRUCTURE_TYPE_METAL_SURFACE_CREATE_INFO_EXT, 0, 0, (__bridge const void *)ml}; VkResult (*f)(VkInstance, const void *, const void *, VkSurfaceKHR *) = (VkResult (*)(VkInstance, const void *, const void *, VkSurfaceKHR *))gip(in, "vkCreateMetalSurfaceEXT"); return f ? f(in, &c, 0, s) : VK_ERROR_EXTENSION_NOT_PRESENT; }
