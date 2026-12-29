"""ir343.py CT/LEVEL MESHDIR DIR OUT: PHerc0343P's infrared letters (DIR/inklabels.png, mask.png and the layers {12,22,32,42,52}.png of the published 2.16 um canvas) as canvases for stripseg.py on the 8.64 um scan. The canvas is not the mesh's own flattening: it is turned and
moved against it. So windows of its layers are looked for in the CT rendered along the mesh's normal (normalised correlation), a map affine first and then with the local rest, smoothed; written where windows back it up."""
import json, os, sys
import cv2, numpy as np, tifffile
from PIL import Image
from scipy import ndimage as ndi
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/.."); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); Image.MAX_IMAGE_PIXELS = None
from stripface import read
C, M, D, O = sys.argv[1:5]; z = np.stack([tifffile.imread(f"{M}/{c}.tif") for c in "zyx"], -1).astype(float); ok = (z > 0).all(-1); z[~ok] = 0; T = np.arange(-10, 11)
n = np.cross(np.gradient(z, axis=0), np.gradient(z, axis=1)); n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9); lo = np.floor(z[ok].min(0) - 14).astype(int); hi = np.ceil(z[ok].max(0) + 15).astype(int); v = read(C, *map(int, lo), *map(int, hi - lo)).astype(np.float32)
def at(y, x):
    """mesh and normal at render pixels (20 a node)"""
    q = [y / 20, x / 20]; f = lambda a: np.stack([ndi.map_coordinates(a[..., k], q, order=1) for k in range(3)], -1); return f(z), f(n), ndi.map_coordinates(ok.astype(float), q, order=1) > .999
def render(y, x): a, m, k = at(y, x); return {t: np.where(k, ndi.map_coordinates(v, np.moveaxis(a + m * t - lo, -1, 0), order=1, mode="nearest"), 0).astype(np.float32) for t in T}
L = [np.array(Image.open(f"{D}/{f}.png").convert("I")).astype(np.float32) for f in (12, 22, 32, 42, 52)]; H, W = (s // 4 for s in L[0].shape); q4 = lambda a: a[:H * 4, :W * 4].reshape(H, 4, W, 4).mean((1, 3)); L = [q4(p) for p in L]
def match(R, s, st, m):
    P = []
    for l, p in enumerate(L):
        for u in range(m, H - s - m, st):
            for q in range(m, W - s - m, st):
                t = p[u:u + s, q:q + s]
                if (t == 0).mean() > .02: continue
                b = []
                for e in T:
                    if abs(e - (l - 2) * 2.5) > 6: continue
                    r = cv2.matchTemplate(R[e][u - m:u + s + m, q - m:q + s + m], t, cv2.TM_CCOEFF_NORMED); y, x = np.unravel_index(r.argmax(), r.shape); b.append((r[y, x], u + s / 2, q + s / 2, y - m, x - m, e, l))
                P.append(max(b))
    return np.array(P)
Y, X = np.meshgrid(np.arange(H, dtype=float), np.arange(W, dtype=float), indexing="ij"); pad = lambda R: {k: np.pad(a, ((0, max(H - a.shape[0], 0)), (0, max(W - a.shape[1], 0)))) for k, a in R.items()}
P = match(render(Y, X), 300, 150, 120); g = P[P[:, 0] > .62]; A = np.column_stack([g[:, 1:3], np.ones(len(g))]); B = A[:, :2] + g[:, 3:5]; best = (0,); rng = np.random.default_rng(0)
for _ in range(3000):
    i = rng.choice(len(g), 3, replace=False)
    if abs(np.linalg.det(A[i])) < 1e4: continue
    S = np.linalg.solve(A[i], B[i]); k = np.linalg.norm(A @ S - B, axis=1) < 9
    if np.abs(S[:2] - np.eye(2)).max() < .08 and k.sum() > best[0]: best = (k.sum(), k)
S = np.linalg.lstsq(A[best[1]], B[best[1]], rcond=None)[0]; print("first look: %d windows over .62, %d on one affine map" % (len(g), best[0]), np.round(S.T, 4).tolist())
G = np.stack([Y, X, np.ones_like(Y)], -1) @ S
for s, m, w in ((200, 24, 110), (120, 14, 70)):
    P = match(render(G[..., 0], G[..., 1]), s, s // 3, m); g = P[(P[:, 0] > .55) & (np.abs(P[:, 3:5]).max(1) < m - 1)]; k = [np.linalg.norm(p[3:5] - np.median(g[np.linalg.norm(g[:, 1:3] - p[1:3], axis=1) < 1.5 * s][:, 3:5], axis=0)) < 5 for p in g]; g = g[k]
    f = np.zeros((3, H, W)); i = g[:, 1:3].astype(int); np.add.at(f[0], tuple(i.T), g[:, 3]); np.add.at(f[1], tuple(i.T), g[:, 4]); np.add.at(f[2], tuple(i.T), 1); f = [ndi.gaussian_filter(t, w) for t in f]; d = np.stack(f[:2], -1) / np.maximum(f[2], 1e-12)[..., None]; near = f[2] * 2 * np.pi * w * w > .6
    print("windows of %d: %d of %d kept, median match %.2f, rest %.1f pixels" % (s, len(g), len(P), np.median(g[:, 0]), np.median(np.linalg.norm(g[:, 3:5], axis=1)))); G = G + d  # one affine shift would do for a flat sheet
P = match(render(G[..., 0], G[..., 1]), 120, 60, 14); g = P[P[:, 0] > .55]; print("check: %d of %d windows over .55, off by %.1f pixels (median), %.1f (nine in ten)" % (len(g), len(P), *np.percentile(np.linalg.norm(g[:, 3:5], axis=1), [50, 90])))
I, V = (q4((np.array(Image.open(f"{D}/{f}.png").convert("L")) > 127).astype(np.float32)) > .5 for f in ("inklabels", "mask")); V |= I; I &= near; V &= near; a, m, k = at(G[2::4, 2::4, 0], G[2::4, 2::4, 1]); um = 8.64 * np.nanmedian(np.linalg.norm(np.diff(np.where(k[..., None], a, np.nan), axis=1), axis=-1)) / 4; print("a pixel is %.2f um; ink %.2f blank %.2f cm2" % (um, I.sum() * um * um * 1e-8, (V & ~I).sum() * um * um * 1e-8))
for u in range(0, H // 4, 512):
    for w in range(0, W // 4, 512):
        s, q = np.s_[u * 4:(u + 512) * 4, w * 4:(w + 512) * 4], np.s_[u:u + 512, w:w + 512]
        if not (V[s].any() and k[q].any()): continue
        o = f"{O}/ir343-{u * 4:05d}-{w * 4:05d}"; os.makedirs(o + "/surface", exist_ok=True); h = np.s_[:k[q].shape[0] * 4, :k[q].shape[1] * 4]
        for e, c in enumerate("zyx"): tifffile.imwrite(f"{o}/surface/{c}.tif", np.where(k[q], a[q][..., e], -1).astype(np.float32), compression="zlib")
        Image.fromarray(np.uint8(I[s][h]) * 255).save(o + "/ink.png"); Image.fromarray(np.uint8(V[s][h]) * 255).save(o + "/vouched.png")
        json.dump(dict(scroll="PHerc0343P", canvas=os.path.basename(o), canvas_shape=I[s][h].shape, surface_scale=.25, voxel_um=8.64, pixel_um=float(um), at=[u * 4, w * 4]), open(o + "/record.json", "w"))
