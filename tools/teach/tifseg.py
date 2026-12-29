"""tifseg.py DIR NAME SCROLL OUT inside|outside: a segment of the team's bucket (DIR/*_inklabels.tif, *_supervision_mask.tif on the 2.4 um canvas; x, y, z.tif, a node every 20 of its pixels, on the 2.4 um scan) as canvases for stripseg.py on the
scan's level 2: 4 x 4 of its pixels to one, a node every 4. The written side faces the scroll's middle (inside) or away from it (outside: letters that photographs of the unopened scroll show)."""
import glob, json, os, sys
import numpy as np, tifffile
from PIL import Image
from scipy import ndimage as ndi
D, NAME, SC, OUT, WAY = sys.argv[1:6]; t = lambda p: tifffile.imread(glob.glob(f"{D}/{p}")[0]) > 0; I, V = t("*_inklabels.tif"), t("*_supervision_mask.tif"); H, W = (s // 16 * 4 for s in I.shape); b = lambda a: a[:H * 4, :W * 4].reshape(H, 4, W, 4).mean((1, 3)) > .5; I, V = b(I), b(V)
z = np.stack([tifffile.imread(f"{D}/{c}.tif") for c in "zyx"], -1).astype(float); ok = (z > 0).all(-1); i, j = np.meshgrid((np.arange(H // 4) * 16 + 2) / 20, (np.arange(W // 4) * 16 + 2) / 20, indexing="ij"); a = np.stack([ndi.map_coordinates(np.where(ok, z[..., k], 0), [i, j], order=1) for k in range(3)], -1); k = ndi.map_coordinates(ok.astype(float), [i, j], order=1) > .999; a = (a + .5) / 4 - .5; a[~k] = np.nan
n = np.cross(np.gradient(a, axis=0), np.gradient(a, axis=1)); g = np.isfinite(n).all(-1); n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9); p, d = a[g][::11], n[g][::11]; S = np.zeros(2)
for q in np.unique(p[:, 0] // 256): s = p[:, 0] // 256 == q; e = d[s, 1:] / np.maximum(np.linalg.norm(d[s, 1:], axis=1, keepdims=True), 1e-9); A = np.eye(2)[None] - e[:, :, None] * e[:, None]; c = np.linalg.solve(A.sum(0) + 1e-6 * np.eye(2), (A @ p[s, 1:, None]).sum(0))[:, 0]; S += (int((((c - p[s, 1:]) * e).sum(1) > 0).sum()), s.sum())
r = S[0] / S[1]; side = (1 if r > .5 else -1) * (1 if WAY == "inside" else -1); T = 0
for u in range(0, H // 4, 512):
    for v in range(0, W // 4, 512):
        s, q = np.s_[u * 4:(u + 512) * 4, v * 4:(v + 512) * 4], np.s_[u:u + 512, v:v + 512]
        if not ((I | V)[s].any() and k[q].any()): continue
        o = f"{OUT}/{NAME}-{u * 4:05d}-{v * 4:05d}"; os.makedirs(o + "/surface", exist_ok=True); T += 1
        for e, c in enumerate("zyx"): tifffile.imwrite(f"{o}/surface/{c}.tif", np.where(k[q], a[q][..., e], -1).astype(np.float32), compression="zlib")
        Image.fromarray(np.uint8(I[s]) * 255).save(o + "/ink.png"); Image.fromarray(np.uint8((V | I)[s]) * 255).save(o + "/vouched.png")
        json.dump(dict(scroll=SC, canvas=os.path.basename(o), canvas_shape=I[s].shape, surface_scale=.25, voxel_um=9.596, pixel_um=9.596, written_side=side, at=[u * 4, v * 4]), open(o + "/record.json", "w"))
A = (9.596e-4) ** 2; print(NAME, "ink %.2f blank %.2f cm2, tiles %d, normals towards the middle %.2f, side %d, step %.2f voxels" % (I.sum() * A, (V & ~I).sum() * A, T, r, side, np.nanmedian(np.linalg.norm(np.diff(a, axis=1), axis=-1))))
