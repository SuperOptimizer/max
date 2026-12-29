"""squares.py make OUT SCROLL FAMILY,... MESHES [CHECK.txt] [--reg]: vincentl065's labelled rectangles (dl/vl065, on the 9.362 um picture of a published segment) as canvases for stripseg.py: the segment's 2.4 um mesh (MESHES/SEGMENT*/fine/[xyz].tif,
    nodes 20 fine voxels apart), brought to the native 9 um scan by the refined registration (--reg) or to the 2.4 um scan's 9.6 um level (without), a node every 4 pixels. origin_label.png: 1 ink, 0 judged blank, the rest unknown.
    CHECK.txt, what check printed: only the canvases that match their picture at .6 or more, each moved by the shift found there.
squares.py check CT.zarr/LEVEL CANVAS...: is a canvas in its place? the CT along its normals against the picture's own layers (fetched, the middle 512 x 512 at most): the correlation at the best shift in pixels and layers, in place, and 1 mm aside."""
import csv, glob, json, os, sys, urllib.request
import numpy as np, tifffile
from PIL import Image
from scipy import ndimage as ndi
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/.."); PX = 9.362; Image.MAX_IMAGE_PIXELS = None
U = "https://huggingface.co/datasets/vincentl065/herculaneum-ink-labels/resolve/main/"
def make(O, scroll, fam, M, SHIFTS="", reg=None):
    STEP = np.array([float(t) for t in os.environ.get("STEP", "20,20").split(",")])
    import stos
    SH = {l.split()[0]: tuple(int(t) for t in l.split("best")[1].split()[2].split(",")) for l in open(SHIFTS) if " best " in l and float(l.split("best")[1].split()[0]) >= .6} if SHIFTS else {}
    DIV = float(os.environ.get("DIV", 4)); um = PX if reg else 2.399 * 4 if DIV == 4 else float(os.environ["UM"]); r = stos.Reg(scroll) if reg else None
    for e in csv.DictReader(open("dl/vl065/entries.csv", encoding="utf8")):
        if e["scroll"] != scroll or e["family"] not in fam.split(","): continue
        p = json.load(open(f"dl/vl065/{e['path']}/provenance.json", encoding="utf8")); y0, x0, H, W = p.get("position_in_segment_yxhw") or (0, 0, 0, 0); s = e["segment"]; st = np.full(2, float(os.environ.get("NODE", 20 * 2.399 / PX))); PL = json.loads(os.environ.get("PLACE", "{}")).get(e["entry"]); y0, x0, H, W = (*PL, *p["size_hw"]) if PL else (y0, x0, H, W); s = os.environ.get("SEG", s) if PL else s   # NODE: pixels a mesh node; PLACE: the corner of entries whose place is not recorded (findpic.py)
        if not H: print(s, e["entry"], "no place"); continue
        
        if e["family"].startswith("yn_"): y0, x0 = (int(t) * 7.91 / PX for t in e["entry"].split("__")[1].split("_")); H, W = p["size_hw"]; st = STEP * 7.91 / PX   # Nader's pack: the name has the place, in pixels of 7.91 um on the paper; STEP: such pixels a mesh node, y and x, found by the texture (lab/find1667)
        D = [d for d in glob.glob(f"{M}/*") if os.path.basename(d) == s or os.path.basename(d).split("-")[-1].split("_")[0] == s or os.path.basename(d).split("-")[0] == s.split("-")[0] or "_yn_" in "_" + s and os.path.basename(d) in s]
        if len(D) != 1: print(s, e["entry"], "mesh?", D); continue
        g = np.stack([tifffile.imread(f"{D[0]}/fine/{c}.tif") for c in "zyx"], -1).astype(np.float64); ok = (g > 0).all(-1); L = np.array(Image.open(f"dl/vl065/{e['path']}/labels/origin_label.png")); assert L.shape == (H, W), (L.shape, H, W); h, w = H // 4, W // 4
        def at(u, v, h, w):
            i, j = np.meshgrid((y0 + (u + np.arange(h)) * 4 + .5) / st[0], (x0 + (v + np.arange(w)) * 4 + .5) / st[1], indexing="ij"); q = np.stack([ndi.map_coordinates(np.where(ok, g[..., k], 0), [i, j], order=1) for k in range(3)], -1); k = ndi.map_coordinates(ok.astype(float), [i, j], order=1) > .999
            a = np.full(q.shape, -1, np.float32)
            if k.any(): a[k] = r.native(q[k]) if reg else (q[k] + .5) / DIV - .5
            return a
        a = at(0, 0, h, w); k = a[..., 0] != -1
        sp = float(np.nanmedian(np.linalg.norm(np.diff(np.where(k[..., None], a, np.nan), axis=1), axis=-1))) if k.any() else 4; pu = um * sp / 4 if e["family"].startswith("yn_") else PX   # what a pixel is on the paper
        L = L[:h * 4, :w * 4]; ink, vou = L == 1, L <= 1; n = f"{s.split('-')[-1].split('_')[0] or s}-{e['entry']}"[:60]; T = 0
        for u in range(0, h, 512):
            for v in range(0, w, 512):
                c = np.s_[u:u + 512, v:v + 512]; t = np.s_[u * 4:(u + 512) * 4, v * 4:(v + 512) * 4]
                if not (ink[t].any() and k[c].any()): continue
                o = f"{O}/{n}-{u * 4:04d}-{v * 4:04d}"; b = a[c]; f = SH.get(os.path.basename(o))
                if SH and not f: continue
                if f: b = at(u - f[0] // 4, v - f[1] // 4, *b.shape[:2])
                os.makedirs(o + "/surface", exist_ok=True); T += 1
                for z, d in enumerate("zyx"): tifffile.imwrite(f"{o}/surface/{d}.tif", b[..., z], compression="zlib")
                Image.fromarray(np.uint8(ink[t]) * 255).save(o + "/ink.png"); Image.fromarray(np.uint8(vou[t]) * 255).save(o + "/vouched.png")
                json.dump(dict(scroll=scroll, canvas=os.path.basename(o), canvas_shape=ink[t].shape, surface_scale=.25, voxel_um=um, pixel_um=pu, at=[u * 4, v * 4], path=e["path"], order=e.get("role", "")), open(o + "/record.json", "w"))
        A = (pu * 1e-4) ** 2; print(e["path"], "mesh nodes there %.2f" % k.mean(), "ink %.3f blank %.3f cm2" % (ink.sum() * A, (vou & ~ink).sum() * A), "canvases", T, "step %.2f voxels" % (np.nanmedian(np.linalg.norm(np.diff(np.where(k[..., None], a, np.nan), axis=1), axis=-1)) if k.any() else 0), flush=True)
def layers(path, y, x, n):
    """the picture's layers [z, n, n] from y, x (multiples of the chunk)"""
    from numcodecs import Blosc
    o = f"dl/vl065/{path}/layers.zarr"; os.makedirs(o, exist_ok=True)
    def get(f):
        if not os.path.exists(f"{o}/{f}"): t = f"{o}/{f}.{os.getpid()}"; open(t, "wb").write(urllib.request.urlopen(U + urllib.request.quote(f"{path}/layers.zarr/{f}"), timeout=90).read()); os.replace(t, f"{o}/{f}")
        return open(f"{o}/{f}", "rb").read()
    m = json.loads(get(".zarray")); mid = json.loads(get(".zattrs"))["surface_layer_in_this_array"]; Z, H, W = m["shape"]; c = m["chunks"]; S = m.get("dimension_separator", "."); V = np.zeros((Z, n, n), np.uint8)
    for i in range(y // c[1], min(y + n, H - 1) // c[1] + 1):
        for j in range(x // c[2], min(x + n, W - 1) // c[2] + 1):
            for k in range((Z - 1) // c[0] + 1):
                try: b = np.frombuffer(Blosc().decode(get(S.join(map(str, (k, i, j))))), np.uint8).reshape(c)
                except Exception: continue
                u, v = i * c[1] - y, j * c[2] - x; a0, a1, b0, b1 = max(u, 0), min(u + c[1], n), max(v, 0), min(v + c[2], n)
                if a1 > a0 and b1 > b0: d = b[:, a0 - u:a1 - u, b0 - v:b1 - v]; V[k * c[0]:k * c[0] + len(d), a0:a1, b0:b1] = d[:Z - k * c[0]]
    return V, mid
def check(ct, D):
    from stripface import load, normals, profile, T
    for d in D:
        a, ok, m = load(d); r = json.load(open(d + "/record.json")); q = np.add.reduceat(np.add.reduceat(m["ink"].astype(int), np.arange(0, m["ink"].shape[0], 128), 0), np.arange(0, m["ink"].shape[1], 128), 1); u, v = np.unravel_index(q.argmax(), q.shape); H, W = ok.shape; n = min(128, H, W)
        i0, j0 = (int(np.clip(t * 32 + 16 - n // 2, 0, e - n)) for t, e in ((u, H), (v, W))); V, mid = layers(r["path"], r["at"][0] + i0 * 4, r["at"][1] + j0 * 4, n * 4); s = np.s_[i0:i0 + n, j0:j0 + n]
        L = V[:, ::4, ::4].astype(float) if 0 else V.reshape(len(V), n, 4, n, 4).mean((2, 4)); P = profile(ct, a, normals(a), ok)[(slice(None), *s)]; g = ok[s]; R = {}
        hp = lambda x: x - ndi.gaussian_filter(x, 6)
        for sg in (1, -1):
            for o in range(-6, 7):
                A = hp(L[mid]); k = int(np.nonzero(T == sg * o)[0][0]); B = hp(P[k])
                for y in range(-8, 9):
                    for x in range(-8, 9):
                        w = np.s_[9:-9, 9:-9]; b = np.roll(B, (y, x), (0, 1))[w]; f = (np.roll(g, (y, x), (0, 1)) & (L[mid] > 0))[w]
                        if f.sum() > 400: R[o * sg, y, x] = float(np.corrcoef(A[w][f], b[f])[0, 1])
            break
        if not R: print(os.path.basename(d), "no overlap"); continue
        b = max(R, key=R.get); sg = max((1, -1), key=lambda e: np.nansum([np.corrcoef(hp(L[mid + 4 * t])[8:-8, 8:-8].ravel(), hp(P[int(np.nonzero(T == b[0] + e * 4 * t)[0][0])])[8:-8, 8:-8].ravel())[0, 1] for t in (-1, 1) if 0 <= mid + 4 * t < len(L)]))
        print("%-58s best %.2f at %d,%d px, %d layers; in place %.2f; 1 mm aside %.2f; layers %s the normal" % (os.path.basename(d), R[b], b[1] * 4, b[2] * 4, b[0], R.get((b[0], 0, 0), 9), np.nanmax([abs(R.get((b[0], y, x), 0)) for y, x in ((8, 8), (-8, 8), (8, -8), (-8, -8))]), "along" if sg > 0 else "against"), flush=True)
if __name__ == "__main__":
    a = sys.argv[1:]; reg = "--reg" in a; a = [t for t in a if t != "--reg"]; make(*a[1:], reg=reg) if a[0] == "make" else check(a[1], a[2:])
