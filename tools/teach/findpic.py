"""findpic.py CT/LEVEL MESH(fine/[zyx].tif, a node every 20 of the picture's pixels) PATH H W: where a labelled picture of vincentl065's without a recorded place lies on its segment: windows of 512 of its middle layer, as they are, mirrored and turned,
found in the CT rendered along the mesh's normal. Prints the best few windows: match, turn, layer, the place of the picture's corner they give."""
import os, sys
import cv2, numpy as np, tifffile
from scipy import ndimage as ndi
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.abspath(__file__)) + "/.."]
from stripface import read
from squares import layers
C, M, P, H, W = *sys.argv[1:4], int(sys.argv[4]), int(sys.argv[5]); z = np.stack([tifffile.imread(f"{M}/fine/{c}.tif") for c in "zyx"], -1).astype(float); ok = (z > 0).all(-1); z[~ok] = 0; k = 2   # half the picture's resolution
n = np.cross(np.gradient(z, axis=0), np.gradient(z, axis=1)); n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9); h, w = (s * 20 // k for s in ok.shape); T = (-4, -2, 0, 2, 4); R = {t: np.zeros((h, w), np.float32) for t in T}
for i in range(0, h, 128):
    for j in range(0, w, 128):
        g = np.meshgrid(np.arange(i, min(i + 128, h)) * k / 20, np.arange(j, min(j + 128, w)) * k / 20, indexing="ij"); f = lambda a: np.stack([ndi.map_coordinates(a[..., q], g, order=1) for q in range(3)], -1); o = ndi.map_coordinates(ok.astype(float), g, order=1) > .999
        if not o.any(): continue
        a, m = f(z)[o], f(n)[o]; q = np.stack([a + m * t for t in T]); lo = np.floor(q.min((0, 1))).astype(int) - 1; hi = np.ceil(q.max((0, 1))).astype(int) + 2; v = ndi.map_coordinates(read(C, *map(int, lo), *map(int, hi - lo)).astype(np.float32), (q - lo).reshape(-1, 3).T, order=1).reshape(len(T), -1)
        for t, r in zip(T, v): R[t][i:i + 128, j:j + 128][o] = r
B = []; rng = np.random.default_rng(0); R = {t: np.where(r == 0, rng.normal(90, 40, r.shape), r).astype(np.float32) for t, r in R.items()}   # noise where there is no scan: a flat part matches anything
for y, x in [(int((H - 512) * a) // 128 * 128, int((W - 512) * b) // 128 * 128) for a in (.15, .5, .85) for b in (.2, .5, .8)] if min(H, W) > 600 else [(0, 0)]:
    V, mid = layers(P, y, x, 512); p = V[mid].astype(np.float32).reshape(256, 2, 256, 2).mean((1, 3))
    if (p == 0).mean() > .1 or p.std() < 4: print('window', y, x, 'empty'); continue
    for fl in (0, 1):
        for r in range(4):
            u = np.rot90(p[::-1] if fl else p, r).copy()
            for t in T: s = cv2.matchTemplate(R[t], u, cv2.TM_CCOEFF_NORMED); s = np.where(np.isfinite(s) & (s < .9999), s, 0); i, j = np.unravel_index(s.argmax(), s.shape); B.append((round(float(s[i, j]), 2), "turned upside down (rows)" if fl else "as it is", r * 90, t, "window", y, x, "at", int(i) * k, int(j) * k, "corner", int(i) * k - y, int(j) * k - x))
for b in sorted(B, key=lambda b: -b[0])[:10]: print(P.split("/")[1][:30], *b)
