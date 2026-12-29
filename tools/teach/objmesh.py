"""objmesh.py OBJ MASK OUT: a flattened segment's obj (vertices in its scan's voxels, uv over the mask's canvas) as a mesh with a node every 20 pixels of the canvas: OUT/fine/[zyx].tif, -1 off the mesh. Prints how it fits the mask."""
import os, sys
import numpy as np, tifffile
from PIL import Image
OBJ, MASK, OUT = sys.argv[1:4]; Image.MAX_IMAGE_PIXELS = None
s = open(os.path.dirname(os.path.abspath(__file__)) + "/../gp23.py", encoding="utf8").read(); exec(s[s.index("def readobj"):s.index("def main")])
v, uv, f = readobj(OBJ); x = v[:, ::-1]; m = np.array(Image.open(MASK).convert("L")) > 0; H, W = m.shape; h, w = H // 20 + 1, W // 20 + 1; best = None
for flip in (1, 0):
    c = np.stack([(1 - uv[:, 1] if flip else uv[:, 1]) * H, uv[:, 0] * W], -1) / 20; a = raster(c[f[..., 1]], x[f[..., 0]], f, (h, w)); ok = np.isfinite(a[..., 0]); g = m[np.minimum(np.arange(h) * 20, H - 1)][:, np.minimum(np.arange(w) * 20, W - 1)]; r = (ok & g).sum() / (ok | g).sum(); best = max(best or (-1,), (r, flip, a, ok), key=lambda z: z[0])
r, flip, a, ok = best; st = np.nanmedian(np.linalg.norm(np.diff(a, axis=1), axis=-1)); print(OUT, "canvas", (H, W), "mesh against mask %.3f, v from %s, node step %.2f voxels, z %d to %d" % (r, "below" if flip else "above", st, np.nanmin(a[..., 0]), np.nanmax(a[..., 0]))); os.makedirs(OUT + "/fine", exist_ok=True)
for z, c in enumerate("zyx"): tifffile.imwrite(f"{OUT}/fine/{c}.tif", np.where(ok, a[..., z], -1).astype(np.float32))
