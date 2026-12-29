"""orig1667.py OBJ MASK FLAT_DLS FLAT_ESRF OUT: the first flattening of PHerc1667's 20240304144031 (its obj, on the DLS scan) as a mesh on the ESRF scan, nodes 20 pixels of 7.91 um apart, OUT/fine/[xyz].tif in 2.4 um voxels: Nader's
patches are cut from that flattening. The published second flattening has each node on both scans (FLAT_DLS, FLAT_ESRF, tifxyz): an affine map fitted to those pairs, and the mean rest of the 8 nearest nodes. Prints the rest's size and how the mesh fits the mask."""
import os, sys
import numpy as np, tifffile
from PIL import Image
from scipy.spatial import cKDTree
OBJ, MASK, FD, FE, OUT = sys.argv[1:6]; Image.MAX_IMAGE_PIXELS = None
s = open(os.path.dirname(os.path.abspath(__file__)) + "/../gp23.py", encoding="utf8").read(); exec(s[s.index("def readobj"):s.index("def main")])
rd = lambda d: np.stack([tifffile.imread(f"{d}/{c}.tif") for c in "xyz"], -1).reshape(-1, 3).astype(float); p, q = rd(FD), rd(FE); k = (p > 0).all(1) & (q > 0).all(1); p, q = p[k], q[k]; A = np.linalg.lstsq(np.c_[p, np.ones(len(p))], q, rcond=None)[0]; e = q - np.c_[p, np.ones(len(p))] @ A; t = cKDTree(p)
print("pairs", len(p), "affine leaves (2.4 um voxels, median, 95%)", np.percentile(np.linalg.norm(e, axis=1), [50, 95]).round(1))
v, uv, f = readobj(OBJ); d, i = t.query(v, 8); print("vertices", len(v), "distance to the nearest published node (DLS voxels, 50 95 99%)", np.percentile(d[:, 0], [50, 95, 99]).round(1)); x = (np.c_[v, np.ones(len(v))] @ A + e[i].mean(1))[:, ::-1]; x[d[:, 0] > 60] = np.nan
m = np.array(Image.open(MASK).convert("L")) > 0; H, W = m.shape; h, w = H // 20 + 1, W // 20 + 1; best = None
for flip in (1, 0):
    c = np.stack([(1 - uv[:, 1] if flip else uv[:, 1]) * H, uv[:, 0] * W], -1) / 20; a = raster(c[f[..., 1]], x[f[..., 0]], f, (h, w)); ok = np.isfinite(a[..., 0]); g = m[np.minimum(np.arange(h) * 20, H - 1)][:, np.minimum(np.arange(w) * 20, W - 1)]; r = (ok & g).sum() / (ok | g).sum(); best = max(best or (-1,), (r, flip, a, ok), key=lambda z: z[0])
r, flip, a, ok = best; print("canvas", (H, W), "mesh against mask %.3f, v from %s" % (r, "below" if flip else "above")); os.makedirs(OUT + "/fine", exist_ok=True)
for z, c in enumerate("zyx"): tifffile.imwrite(f"{OUT}/fine/{c}.tif", np.where(ok, a[..., z], -1).astype(np.float32))
