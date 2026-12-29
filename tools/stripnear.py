"""stripnear.py SCROLL: how the strips' canvases (tools/strips.py) of a scroll lie on the other label sets we hold: share of a canvas' ink nodes that have another set's points within 4 voxels, and the
share of those whose nearest one says blank. Read from HercuLabels' 3D rows (every fifth point)."""
import collections, glob, os, sys
import numpy as np, pyarrow.parquet as pq, tifffile
from PIL import Image
from scipy.spatial import cKDTree
S = sys.argv[1]; Z = {}
for f in glob.glob(f"dl/herculabels/3d/*/{S}/*/*.parquet"):
    z = f.replace("\\", "/").split("/")[-2]; t = pq.read_table(f, columns=["label", "points_zyx"]); c = t["points_zyx"].combine_chunks(); p = c.values.values.to_numpy(zero_copy_only=False).reshape(-1, 3)[::5].astype(np.float32); l = np.repeat(t["label"].to_numpy(zero_copy_only=False) == "ink", np.diff(c.offsets.to_numpy()))[::5]; Z.setdefault(z, []).append((p, l))
Z = {z: (cKDTree(np.concatenate([a for a, _ in v])), np.concatenate([b for _, b in v])) for z, v in Z.items()}; T = collections.defaultdict(lambda: np.zeros(5))
for d in glob.glob(f"dl/strips/c/{S}/*"):
    a = np.stack([tifffile.imread(f"{d}/surface/{c}.tif") for c in "zyx"], -1); H, W = a.shape[:2]; m = {k: np.array(Image.open(f"{d}/{k}.png")).reshape(H, 4, W, 4).mean((1, 3)) > 127 for k in ("ink", "partial", "vouched")}; ok = (a != -1).all(-1)
    for z, (t, l) in Z.items():
        for i, k in enumerate((ok & (m["ink"] | m["partial"]), ok & m["vouched"] & ~m["ink"])):
            if not k.any(): continue
            e, j = t.query(a[k], distance_upper_bound=float(sys.argv[2]) if len(sys.argv) > 2 else 4); h = np.isfinite(e); T[z][0 if i == 0 else 3] += k.sum(); T[z][1 if i == 0 else 4] += h.sum()
            if i == 0: T[z][2] += (~l[j[h]]).sum()
for z, v in sorted(T.items()): print(f"{S} {z:42s} ink nodes near {v[1] / max(v[0], 1):.3f}, of these the other says blank {v[2] / max(v[1], 1):.3f}; blank nodes near {v[4] / max(v[3], 1):.3f}")
