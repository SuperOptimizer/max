"""strips.py ZIPDIR OUT SCROLL SCAN UM [--pad NODES (24)]: GreenTomato5/herculaneum-strips' labels of a scroll (one tifxyz for the whole strip, a node every 4 px) cut into canvases, one for each group of
labels of a winding: OUT/NAME/{surface/x,y,z.tif, ink.png, partial.png, vouched.png, record.json}. ink: hand drawn strokes where the set has them (1451), else the letters' net map over the box's cut;
vouched: complete letters' boxes and painted background. The strip's own order decides; a group is what lies within 64 nodes. Prints each canvas' place, cm2 and size of the CT it needs."""
import json, os, sys
import numpy as np, tifffile
from PIL import Image
from scipy import ndimage as ndi
def tiles(f, q):
    """the tiled mask as a set of tiles, and its occupancy a q px block"""
    with tifffile.TiffFile(f) as t:
        p = t.pages[0]; O = np.zeros((-(-p.shape[0] // q), -(-p.shape[1] // q)), bool); S = {}
        for s, i, _ in p.segments():
            if s is None or not s.any(): continue
            y, x = i[-3:-1] if len(i) > 2 else i[:2]; s = s.reshape(s.shape[-3:-1] if s.ndim > 2 else s.shape) > 0; S[y, x] = s; h = -(-s.shape[0] // q) * q; w = -(-s.shape[1] // q) * q; b = np.zeros((h, w), bool); b[:s.shape[0], :s.shape[1]] = s; b = b.reshape(h // q, q, w // q, q).any((1, 3)); v = O[y // q:y // q + b.shape[0], x // q:x // q + b.shape[1]]; v |= b[:v.shape[0], :v.shape[1]]
        return S, O, p.shape
def window(S, y0, x0, h, w):
    o = np.zeros((h, w), bool)
    for (y, x), s in S.items():
        a, b, c, d = max(y, y0), max(x, x0), min(y + s.shape[0], y0 + h), min(x + s.shape[1], x0 + w)
        if a < c and b < d: o[a - y0:c - y0, b - x0:d - x0] = s[a - y:c - y, b - x:d - x]
    return o
def strip(f, r0, r1):
    with tifffile.TiffFile(f) as t: p = t.pages[0]; return np.stack([p.decode(t.filehandle.read_at(p.dataoffsets[r], p.databytecounts[r]) if hasattr(t.filehandle, "read_at") else rd(t.filehandle, p.dataoffsets[r], p.databytecounts[r]), r)[0].reshape(-1) for r in range(r0, r1)])
def rd(h, o, n): h.seek(o); return h.read(n)
def main():
    a = sys.argv[1:]; pad = 24
    if "--pad" in a: i = a.index("--pad"); pad = int(a[i + 1]); del a[i:i + 2]
    D, O, scroll, scan, um = a[0], a[1], a[2], a[3], float(a[4]); n = os.path.basename(D.rstrip("/")); f = lambda k: f"{D}/{n}_{k}.tif"; has = lambda k: os.path.exists(f(k)); q = 64
    ink = tiles(f("painted_inklabels") if has("painted_inklabels") else f("complete_inklabels"), q); part = tiles(f("partial_inklabels"), q); sup = tiles(f("complete_supervision"), q); bg = tiles(f("painted_background"), q) if has("painted_background") else None
    B = json.load(open(D + "/boxes.json", encoding="utf8"))["boxes"]; any_ = ink[1] | part[1] | sup[1] | (bg[1] if bg else False); L, m = ndi.label(ndi.binary_dilation(any_, iterations=2), np.ones((3, 3))); shape = tuple(np.ceil(np.array(ink[2]) / 4).astype(int)); T = np.zeros(3)
    for k, s in enumerate(ndi.find_objects(L)):
        sub = any_ & (L == k + 1); y, x = np.nonzero(sub); y0, x0, y1, x1 = (max(y.min() * q // 4 - pad, 0), max(x.min() * q // 4 - pad, 0), min((y.max() + 1) * q // 4 + pad, shape[0]), min((x.max() + 1) * q // 4 + pad, shape[1])); W = (y0 * 4, x0 * 4, (y1 - y0) * 4, (x1 - x0) * 4)
        P = np.stack([strip(f"{D}/{c}.tif", y0, y1)[:, x0:x1] for c in "zyx"], -1); ok = (P != -1).all(-1); keep = np.kron(sub, np.ones((q, q), bool)); M = {}
        for c, t in (("ink", ink), ("partial", part), ("sup", sup), ("bg", bg)): M[c] = window(t[0], *W) if t else np.zeros(W[2:], bool)
        own = np.zeros(W[2:], bool); yy, xx = W[0], W[1]; own = keep[yy:yy + W[2], xx:xx + W[3]]; own = np.pad(own, [(0, W[2] - own.shape[0]), (0, W[3] - own.shape[1])]); M = {c: v & own for c, v in M.items()}; v = M["sup"] | M["bg"] | M["ink"]
        w = sorted({b["winding"] for b in B if b["strip_box"][0] < W[1] + W[3] and b["strip_box"][2] > W[1] and b["strip_box"][1] < W[0] + W[2] and b["strip_box"][3] > W[0]}); name = f"{scroll}-{x0:06d}-{y0:05d}" + ("-" + w[0] if w else ""); c = (um * 1e-4) ** 2; A = np.array([M["ink"].sum(), M["partial"].sum(), v.sum() - M["ink"].sum()]) * c; T += A
        if A.sum() < 1e-4: continue
        p = P[ok]; d = f"{O}/{name}"; os.makedirs(d + "/surface", exist_ok=True)
        for i, e in enumerate("zyx"): tifffile.imwrite(f"{d}/surface/{e}.tif", np.where(ok, P[..., i], -1).astype(np.float32), compression="zlib")
        for e, g in (("ink", M["ink"]), ("partial", M["partial"]), ("vouched", v)): Image.fromarray(g.astype(np.uint8) * 255).save(f"{d}/{e}.png")
        json.dump(dict(scroll=scroll, scan=scan, voxel_um=um, pixel_um=um, surface_scale=.25, strip=[int(y0), int(x0)], windings=w, letters=[b["name"] for b in B if b["winding"] in w], source="GreenTomato5/herculaneum-strips b0321ee, MIT"), open(d + "/record.json", "w", encoding="utf8"), ensure_ascii=False)
        print(name, "nodes %d x %d, on the surface %.2f" % (*ok.shape, ok.mean()), "ink %.3f partial %.3f blank %.3f cm2" % tuple(A), "zyx", *np.floor(p.min(0)).astype(int), *np.ceil(p.max(0)).astype(int), flush=True)
    print("in all: ink %.2f, partial %.2f, blank %.2f cm2" % tuple(T))
if __name__ == "__main__": main()
