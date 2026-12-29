"""surfink.py: a scan's 3D ink looked at on a published surface (tifxyz: x.tif y.tif z.tif, full-resolution voxels, -1 where empty). For viewing and
comparing only: the net never sees a surface or anything flattened, it reads raw crops.
  surfink.py chunks SURF OUT [--t T (192)] [--part r0:r1,c0:c1]   the T^3 chunks of the 9.6 um level within 12 voxels of the surface, for infer --list
  surfink.py sample SURF ZARR OUT.npy [--part ...] [--ct]         u8 [21, rows, cols]: ZARR at -10..10 voxels (9.6 um) along the normal, trilinear,
     a pixel 19.2 um (2.5 a grid step of 20 full voxels); 0 where there is no surface. OUT.npy.ok.npy: the mask. ZARR: infer's output, or with --ct the scan.
--part: rows and columns of the surface's grid. Level 2 of a 2.4 um scan: (v + .5) / 4 - .5."""
import os, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
Image.MAX_IMAGE_PIXELS = None
def surf(d, part):
    p = np.stack([np.array(Image.open(f"{d}/{c}.tif")) for c in "zyx"], -1).astype(np.float64)
    if part: (a, b), (c, e) = [map(int, s.split(":")) for s in part.split(",")]; p = p[a:b, c:e]
    ok = (p > 0).all(-1); p = (p + .5) / 4 - .5; p[~ok] = np.nan; return p, ok
def mean5(a):
    b = np.pad(np.nan_to_num(a), ((2, 2), (2, 2), (0, 0))); return sum(np.roll(b, (i, j), (0, 1)) for i in range(-2, 3) for j in range(-2, 3))[2:-2, 2:-2]
def normals(p):
    """from the grid's differences (one-sided at an edge), summed over 5 x 5 points"""
    def diff(ax):
        f, b = np.full_like(p, np.nan), np.full_like(p, np.nan); s = [slice(None)] * 3; t = [slice(None)] * 3; s[ax], t[ax] = slice(None, -1), slice(1, None); s, t = tuple(s), tuple(t)
        f[s] = p[t] - p[s]; b[t] = f[s]; return np.where(np.isnan(f), b, np.where(np.isnan(b), f, (f + b) / 2))
    n = mean5(np.cross(diff(0), diff(1))); return n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)
def chunks_of(p, ok, T, r=12):
    return sorted({tuple(c) for d in np.stack(np.meshgrid(*[[-r, r]] * 3), -1).reshape(-1, 3) for c in np.unique(((p[ok] + d) // T).astype(int), axis=0)})
def sample(p, ok, z, ct):
    from numcodecs import Zstd
    import json, threading
    from zr import read
    T = 192 if ct else json.load(open(z + "/.zarray"))["chunks"][0]; C = chunks_of(p, ok, T); lo = np.min(C, 0); sh = np.max(C, 0) - lo + 1; L = np.full(sh, -1, np.int32)
    for i, c in enumerate(C): L[tuple(np.array(c) - lo)] = i
    V = np.zeros((len(C) + 1, T ** 3), np.uint8); miss = []   # (the last: a chunk not listed)
    def get(i):
        c = C[i]; f = z + "/%d/%d/%d" % c
        if ct: V[i] = read(z, *(k * T for k in c), T, T, T).ravel()
        elif os.path.exists(f): V[i] = np.frombuffer(Zstd().decode(open(f, "rb").read()), np.uint8)
        else: miss.append(c)
    with ThreadPoolExecutor(6) as e: list(e.map(get, range(len(C))))
    print(len(C), "chunks,", len(miss), "of them not there"); n = normals(p); H, W = int((p.shape[0] - 1) * 2.5), int((p.shape[1] - 1) * 2.5); out = np.zeros((21, H, W), np.uint8); OK = np.zeros((H, W), bool)
    x = np.arange(W) / 2.5; j = x.astype(int); fx = (x - j)[None, :, None]
    def rows(a):
        y = np.arange(a, min(a + 64, H)) / 2.5; i = y.astype(int); fy = (y - i)[:, None, None]; I, J = i[:, None], j[None]
        bl = lambda g: (g[I, J] * (1 - fx) + g[I, J + 1] * fx) * (1 - fy) + (g[I + 1, J] * (1 - fx) + g[I + 1, J + 1] * fx) * fy
        g = ok[I, J] & ok[I, J + 1] & ok[I + 1, J] & ok[I + 1, J + 1]; OK[a:a + 64] = g; q, m = bl(p)[g], bl(n)[g]; m /= np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-9)
        for k in range(21):
            e = q + (k - 10) * m; b = np.floor(e).astype(np.int64); w = (e - b).astype(np.float32); r = np.zeros(len(e), np.float32)
            for c in range(8):
                o = np.array([c >> 2, c >> 1 & 1, c & 1]); v = b + o; h = v // T; l = v - h * T; h -= lo; good = ((h >= 0) & (h < sh)).all(1); h[~good] = 0
                id = np.where(good, L[tuple(h.T)], -1); r += V[id, (l[:, 0] * T + l[:, 1]) * T + l[:, 2]] * np.prod(np.where(o, w, 1 - w), 1)
            t = np.zeros(g.shape, np.uint8); t[g] = np.minimum(r + .5, 255); out[k, a:a + 64] = t
    with ThreadPoolExecutor(6) as e: list(e.map(rows, range(0, H, 64)))
    return out, OK
if __name__ == "__main__":
    a = sys.argv[1:]; T, part, ct = 192, None, "--ct" in a
    if ct: a.remove("--ct")
    for k in ("--t", "--part"):
        if k in a: i = a.index(k); v = a[i + 1]; del a[i:i + 2]; T, part = (int(v), part) if k == "--t" else (T, v)
    p, ok = surf(a[1], part)
    if a[0] == "chunks": c = chunks_of(p, ok, T); np.savetxt(a[2], c, "%d"); print(len(c), "chunks")
    else: o, k = sample(p, ok, a[2], ct); np.save(a[3], o); np.save(a[3] + ".ok.npy", k); print(o.shape, "surface on", round(k.mean(), 3), "of the picture")
