"""teachvox.py CROPS.bin OUTDIR: the 2D teachers on PHerc1451 by our own measure: on the very crops and labelled voxels of the 3D net's score (train --val's val-STEP.bin), each voxel takes the teachers' value at the nearest pixel of its place's mesh (labels/out/teach, order
reverse, shift 0, as chosen on 0841). Writes OUTDIR/NET.bin in val-STEP.bin's form, for tools/valcmp.py; ink (255) and the face's blank (1) only. A voxel over 8 voxels from every mesh has no value and is left out: its share is printed, and OUTDIR/has.txt holds each crop's counts."""
import glob, os, sys
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from zr import read
O = os.path.expanduser("~/labels/out/teach/"); L = os.path.expanduser("~/labels/set/val-pherc1451-strips.zarr"); NETS = ("v3", "v4", "studio", "canonical"); S = 9.6 / 8.64; D = np.dtype([("item", "<i4"), ("at", "<i4", 3), ("h", "<i4", (3, 256))])
A = np.fromfile(sys.argv[1], D); os.makedirs(sys.argv[2], exist_ok=True); Q, V = [], {n: [] for n in NETS}
for f in sorted(glob.glob(O + "places/PHerc1451*.npz")):
    n = os.path.basename(f)[:-4]; q = np.load(f); P = q["P"].astype(np.float32); H, W = map(int, q["HW"]); st = H / P.shape[0]; y, x = np.mgrid[0:H:2, 0:W:2]; c = [(k.ravel() + .5) / st - .5 for k in (y, x)]
    p = np.stack([ndi.map_coordinates(P[..., k], c, order=1, mode="nearest") for k in range(3)], 1); ok = np.isfinite(p).all(1) & (p > 0).all(1); Q.append(p[ok])
    for m in NETS:
        g = O + f"maps/{n}/{m}.npz"
        if not os.path.exists(g): V[m].append(np.full(ok.sum(), -1.)); continue
        z = np.load(g); k = list(z["shifts"]).index(0); a = z["reverse"][k]; e = a.shape[0] / H if m == "canonical" else 1.; j, i = ((y.ravel() - z["y0"]) * e).astype(int), ((x.ravel() - z["x0"]) * e).astype(int); inn = (j >= 0) & (i >= 0) & (j < a.shape[0]) & (i < a.shape[1])
        v = np.full(len(j), -1.); v[inn] = a[j[inn], i[inn]]; V[m].append(v[ok])
T = cKDTree(np.concatenate(Q)); V = {m: np.concatenate(v) for m, v in V.items()}; V["readers"] = np.where((V["v3"] >= 0) & (V["v4"] >= 0), (V["v3"] + V["v4"]) / 2, -1); V["three"] = np.where((V["readers"] >= 0) & (V["studio"] >= 0), (V["v3"] + V["v4"] + V["studio"]) / 3, -1)
R = {m: A.copy() for m in V}; tot = hit = 0
for r in R.values(): r["h"] = 0
for c, a in enumerate(A):
    o = np.maximum(a["at"] + 64 - .5 * S * 191, 0); g = [np.rint(o[k] + S * np.arange(192)).astype(int) for k in range(3)]; lo = [int(k[0]) for k in g]; b = read(L, *lo, *(int(k[-1]) + 1 - int(k[0]) for k in g)); l = b[np.ix_(*(k - k[0] for k in g))]; w = np.argwhere((l == 1) | (l == 255))
    if not len(w): continue
    t = l[tuple(w.T)] == 1; d, i = T.query(o + S * w, distance_upper_bound=8, workers=8); tot += len(w); ok = np.isfinite(d); i[~ok] = 0
    for m, r in R.items(): v = np.where(ok, V[m][i], -1); s = v >= 0; np.add.at(r["h"][c], (t[s].astype(int), np.minimum(v[s], 255).astype(int)), 1); hit += s.sum() if m == "three" else 0
print(f"{tot:,} labelled voxels, {hit / tot:.3f} with a value of all three; the 3D net's file counts {A['h'][:, :2].sum():,}")
for m, r in R.items(): r.tofile(f"{sys.argv[2]}/{m}.bin")
