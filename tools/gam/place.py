"""place.py BOX.npz[,BOX2.npz ..] TOP LEFT SIZE OUT: a square of a laid strip (tools/atlas/strip.py; box files of a published ink job) as a tifxyz folder for flat.py: TOP, LEFT, SIZE in the strip's pixels of one voxel of 9.6 um; OUT/x.tif, y.tif, z.tif in the scan's 2.4 um voxels, a point every 2 pixels, -1 where the strip has no good ground"""
import json, os, sys, tempfile
import numpy as np, tifffile
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "atlas")); import strip
F, top, left, size, out = sys.argv[1].split(","), *map(int, sys.argv[2:5]), sys.argv[5]; n = size // 2; V = np.full((n, n, 3), -1, np.float32); Q = strip.Q; W = []
for f in F: d = tempfile.mkdtemp(); P, J = strip.unbox(open(f, "rb").read(), d); s = strip.Strip.__new__(strip.Strip); s.J = J; s.X = None; s.h, s.w, s.P = J["h"], J["w"], d + "/pieces"; W += [(s, t["row"]) for c in P for t in c["t"]]
for s, i in W:
    r, c = divmod(i, 1000000); r0, r1, c0, c1 = s.own(i); y0, y1, x0, x1 = (r + r0) * Q - top // 2, (r + r1) * Q - top // 2, (c + c0) * Q - left // 2, (c + c1) * Q - left // 2; a, b, e, g = max(y0, 0), min(y1, n), max(x0, 0), min(x1, n)
    if a >= b or e >= g: continue
    v = s(0, i); y, x = np.arange(a, b) + top // 2 - r * Q, np.arange(e, g) + left // 2 - c * Q; ky, kx = y < v.shape[0], x < v.shape[1]; q = v[y[ky]][:, x[kx]]; V[a:b, e:g][:ky.sum(), :kx.sum()] = np.where(np.isfinite(q), (q + .5) * 4 - .5, V[a:b, e:g][:ky.sum(), :kx.sum()])
os.makedirs(out, exist_ok=True); [tifffile.imwrite(f"{out}/{k}.tif", V[..., j]) for j, k in enumerate("zyx")]; json.dump(dict(scale=[.125, .125], format="tifxyz", type="seg", uuid=os.path.basename(out)), open(out + "/meta.json", "w")); print("filled %.3f" % (V[..., 0] > 0).mean(), "z", V[V[..., 0] > 0][:, 0].min(), V[..., 0].max())
