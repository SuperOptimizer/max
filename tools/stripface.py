"""stripface.py CT.zarr/LEVEL CANVAS ... : where a strip's mesh lies on the CT. For each canvas, over a node lattice: the CT along n = d_row x d_col from -24 to 24 voxels, its mean at the labels; for each
cell (4 x 4 nodes) the papyrus around t = 0, its two edges; the side the scroll's axis is on. Prints the profile, the share of cells with the mesh in or within 2 voxels of papyrus and the offset of each edge;
ink against blank at each depth (contrast in units of the scatter), the check that the strokes sit on this surface."""
import json, os, sys
import numpy as np, tifffile
from PIL import Image
from scipy import ndimage as ndi
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from zr import read
T = np.arange(-24, 25)
def load(d):
    a = np.stack([tifffile.imread(f"{d}/surface/{c}.tif").astype(np.float64) for c in "zyx"], -1); ok = (a != -1).all(-1); a[~ok] = np.nan; m = {k: np.array(Image.open(f"{d}/{k}.png")) > 0 for k in ("ink", "vouched")}; return a, ok, m
def normals(a):
    s = np.stack([ndi.gaussian_filter(np.nan_to_num(a[..., k]), 2) for k in range(3)], -1) / np.maximum(ndi.gaussian_filter(np.isfinite(a[..., 0]).astype(float), 2), .01)[..., None]
    n = np.cross(np.gradient(s, axis=0), np.gradient(s, axis=1)); return n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)
def profile(ct, a, n, ok):
    """u8 [49, nodes], read block by block"""
    o = np.zeros((len(T), *ok.shape), np.float32); H, W = ok.shape
    for i in range(0, H, 32):
        for j in range(0, W, 32):
            s = np.s_[i:i + 32, j:j + 32]; k = ok[s] & np.isfinite(n[s]).all(-1)
            if not k.any(): continue
            p = a[s][k]; q = n[s][k]; P = p[None] + q[None] * T[:, None, None]; lo = np.floor(P.min((0, 1))).astype(int) - 1; hi = np.ceil(P.max((0, 1))).astype(int) + 2; V = read(ct, *map(int, lo), *map(int, hi - lo)); r = ndi.map_coordinates(V, (P - lo).reshape(-1, 3).T, order=1, output=np.float32, mode="nearest").reshape(len(T), -1); b = o[(slice(None), *s)]; b[:, k] = r
    return o
def main():
    ct = sys.argv[1]; al = []
    for d in sys.argv[2:]:
        a, ok, m = load(d); n = normals(a); pr = profile(ct, a, n, ok); np.save(d + "/profile.npy", pr.astype(np.uint8)); H, W = ok.shape
        ink = m["ink"].reshape(H, 4, W, 4).mean((1, 3)); known = m["vouched"].reshape(H, 4, W, 4).mean((1, 3)); I = (ink > .9) & ok; near = ndi.binary_dilation(ink > 0, iterations=30) & ok & (ndi.binary_dilation(ink > 0, iterations=3) == 0)
        sm = np.stack([ndi.gaussian_filter(p, 2) for p in pr]); lev = 100; inside = sm > lev; c = 24
        up = np.argmax(~inside[c:], 0); dn = np.argmax(~inside[c::-1], 0); on = inside[c - 2:c + 3].any(0); u = near | I
        x = pr[:, I]; y = pr[:, near]; con = (x.mean(1) - y.mean(1)) / np.maximum(y.std(1), 1)
        print(os.path.basename(d), "papyrus at the mesh %.2f" % on[u].mean(), "edge along n %.1f (%.1f-%.1f), against n %.1f (%.1f-%.1f)" % (*np.percentile(up[u & inside[c]], (50, 25, 75)), *np.percentile(dn[u & inside[c]], (50, 25, 75))))
        print("   CT  ", " ".join("%d:%d" % (t, v) for t, v in zip(T[::3], pr[:, u].mean(1)[::3]))); print("   ink-blank", " ".join("%d:%.2f" % (t, v) for t, v in zip(T[::3], con[::3])), flush=True); al.append(con)
    if len(al) > 1: print("mean ink - blank", " ".join("%d:%.2f+-%.2f" % (t, v, e) for t, v, e in zip(T[::2], np.mean(al, 0)[::2], (np.std(al, 0) / len(al) ** .5)[::2])))
if __name__ == "__main__": main()
