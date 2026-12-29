"""thumbs.py: small previews of the overviews, each a cut from the place that shows most; into out/index-files. Only what is new or changed is fetched."""
import json, os, re, sys, hashlib
H = os.path.dirname(os.path.abspath(__file__)) + "/"; sys.path.insert(0, H)
import numpy as np
from PIL import Image
from crawl import get
Image.MAX_IMAGE_PIXELS = None
FOCUS = json.load(open(H + "focus.json")) if os.path.exists(H + "focus.json") else {}   # {thumb name: [x0, y0, x1, y1] as shares of the picture}: chosen by hand
W, HT = 720, 450
def bands(a):   # the rows of an overview: between its rulers (white) or black gaps
    m = a.mean(1); s = a.std(1); gap = (m > 236) | ((s < 6) & (m < 20)); out = []; y = 0
    while y < len(gap):
        if gap[y]: y += 1; continue
        z = y
        while z < len(gap) and not gap[z]: z += 1
        if z - y > 60: out.append((y, z))
        y = z
    t = max((b - a for a, b in out), default=0); return [(a, b) for a, b in out if b - a > .35 * t]
def smooth(x, n): return np.convolve(np.pad(x, (n, n), "edge"), np.ones(2 * n + 1) / (2 * n + 1), "valid")
def ink(im): return lines(im, .56) or lines(im, .3) or lines(im, .18)
def lines(im, part):   # where lines of writing stand out: dark in level rows, not in columns and not in smears; half a row high, so that letters can be seen
    a = np.asarray(im.convert("L"), np.float32); best = (-1, None)
    for y0, y1 in bands(a):
        H0 = y1 - y0; h = int(H0 * part); w = int(h * W / HT); out = np.abs(a[y0:y1] - 200) < 1.5
        for x0 in range(0, max(1, a.shape[1] - w), max(1, w // 4)):
            for v in range(0, H0 - h + 1, max(1, (H0 - h) // max(4, int(2 / part)))):
                c = a[y0 + v:y0 + v + h, x0:x0 + w]; o = out[v:v + h, x0:x0 + w]; d = np.clip(222 - c, 0, 120); d[o] = 0; f = 1 - o.mean()
                if f < .85: continue
                p, q = d.mean(1), d.mean(0); k = max(2, H0 // 60); hp = lambda u: u - smooth(u, 3 * k); t = [hp(d[:, i * w // 3:(i + 1) * w // 3].mean(1))[k:-k].std() for i in range(3)]
                s = min(t) + .5 * hp(p)[k:-k].std() - .9 * hp(q).std() - .06 * max(0, d.mean() - 14)
                if s * f > best[0]: best = (s * f, (x0, y0 + v, x0 + w, y0 + v + h))
    return best[1]
def surface(im):
    a = np.asarray(im.convert("RGB"), np.float32); g = a.mean(2); blue = (a[..., 2] - a[..., 0] > 25) | (g < 25); best = (-1, None)
    for y0, y1 in bands(g):
        h = y1 - y0; w = int(h * W / HT)
        for x0 in range(0, max(1, a.shape[1] - w), max(1, w // 4)):
            s = 1 - blue[y0:y1, x0:x0 + w].mean()
            if s > best[0]: best = (s, (x0, y0, x0 + w, y1))
    return best[1]
def sheets(im):   # a table of sheets: its busiest part
    a = np.asarray(im.convert("L"), np.float32); h, w = a.shape; ch = min(h, int(min(w, 2200) * HT / W)); cw = int(ch * W / HT); best = (-1, (0, 0, cw, ch))
    for y in range(0, max(1, h - ch), max(1, ch // 3)):
        for x in range(0, max(1, w - cw), max(1, cw // 3)):
            s = a[y:y + ch:4, x:x + cw:4].std()
            if s > best[0]: best = (s, (x, y, x + cw, y + ch))
    return best[1]
def thumb(name, url, stamp, kind):
    """the preview's file name (with a mark of its content), or None"""
    key = hashlib.sha1(f"{url} {stamp} {FOCUS.get(name)} 5".encode()).hexdigest()[:8]; f = f"{name}-{key}.webp"; p = H + "out/index-files/" + f
    if not os.path.exists(p):
        c = H + "cache/" + hashlib.sha1(f"{url} {stamp}".encode()).hexdigest()[:16]
        if not os.path.exists(c):
            d = get(url, raw=True)
            if d is None: return None
            open(c, "wb").write(d)
        im = Image.open(c); im = im.convert("RGB")
        if name in FOCUS: x0, y0, x1, y1 = FOCUS[name]; box = tuple(int(v) for v in (x0 * im.width, y0 * im.height, x1 * im.width, y1 * im.height))
        else: box = {"ink": ink, "surface": surface, "sheets": sheets}[kind](im) or sheets(im)
        q = im.crop(box); q = q.resize((W, round(W * q.height / q.width)), Image.LANCZOS); q.save(p, "WEBP", quality=72, method=6)
        for o in os.listdir(H + "out/index-files"):
            if re.fullmatch(re.escape(name) + r"-[0-9a-f]{8}\.webp", o) and o != f: os.remove(H + "out/index-files/" + o)
    return f
