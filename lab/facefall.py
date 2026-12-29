"""facefall.py SHEETS CT.zarr/LEVEL UM MAPS ORDERS.tsv OUT.tsv [SHEET,...]: how sharp the fall from papyrus to air is at the faces soft3d.py finds (stripseg.py: the greatest fall over 3 voxels along the outward normal, 4 voxels inside the mesh to 6 outside, smoothed over 1.5 cells; it asks for 15 grey levels), against texture inside a sheet measured the same way:
the greatest fall 5 to 12 voxels under a face that has open air before it (8 voxels or more under the middle between papyrus and air). Per sheet: cells with a steady face, percentiles of the fall, the share under each cut; all sheets together: percentiles of the texture's fall. Grey levels as stored."""
import json, os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy import ndimage as ndi
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"), os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools", "teach")]
import stripseg
from stripface import normals, profile, T
from sheetrender import mesh, UMP
S, CT, UM, M, F, O = sys.argv[1:7]; UM = float(UM); OD = dict(l.split("\t")[:2] for l in open(F).read().split("\n")[1:] if l); CUT = (15, 20, 25, 30, 35, 40, 50, 60)
def lat(g, y, x): return ndi.map_coordinates(g, [y, x], order=1, mode="nearest")
def one(k):
    side = -1 if OD[k] == "rev" else 1; q = np.load(f"{M}/{k}.npz")["v3"]; m = mesh(f"{S}/{k}").astype(np.float64); px = 1 / json.load(open(f"{S}/{k}/meta.json"))["scale"][0] * UM / UMP; h, w = q.shape[0] // 4, q.shape[1] // 4
    y, x = np.meshgrid((np.arange(h) * 4 + 1.5) / px, (np.arange(w) * 4 + 1.5) / px, indexing="ij"); ok = lat(np.isfinite(m[..., 0]).astype(np.float32), y, x) > .999; mm = np.nan_to_num(m); c = np.stack([lat(mm[..., i], y, x) for i in range(3)], -1); c[~ok] = np.nan
    n, f, back, gap, st = stripseg.geometry(CT, c, ok, side); pr = profile(CT, c, normals(c), ok)[::side]; v = ok.astype(np.float32); W = np.maximum(ndi.gaussian_filter(v, 1.5), .05); s = np.stack([ndi.gaussian_filter(p * v, 1.5) / W for p in pr]); d = np.full(s.shape, -1e3, np.float32); d[2:-2] = (s[1:-3] + s[:-4]) / 2 - (s[3:-1] + s[4:]) / 2
    i, j = np.nonzero(st); K = np.rint(f[i, j]).astype(int) + 24; fall = d[K, i, j]; far = d[np.clip(K[None] - np.arange(5, 13)[:, None], 2, 46), i, j].max(0); g = gap[i, j]
    return k, int(ok.sum()), fall.astype(np.float32), far[g >= 8].astype(np.float32), s[K - 2, i, j].astype(np.float32), s[np.clip(K + 6, 0, 48), i, j][g >= 8].astype(np.float32)
if __name__ == "__main__":
    N = sys.argv[7].split(",") if len(sys.argv) > 7 else [k for k in OD if OD[k] in ("fwd", "rev")]; L = ["sheet\tcells\tsteady\tp5\tp25\tp50\tp75\t" + "\t".join("under%d" % c for c in CUT)]; A, X, P, Q = [], [], [], []
    with ProcessPoolExecutor(int(os.environ.get("JOBS", "8"))) as e:
        for k, n, a, x, p, q in e.map(one, N): A.append(a); X.append(x); P.append(p); Q.append(q); L.append("%s\t%d\t%.3f\t" % (k, n, len(a) / max(n, 1)) + "\t".join("%.0f" % v for v in np.percentile(a, (5, 25, 50, 75))) + "\t" + "\t".join("%.3f" % (a < c).mean() for c in CUT)); print(L[-1], flush=True)
    a, x, p, q = map(np.concatenate, (A, X, P, Q)); L.append("ALL\t-\t-\t" + "\t".join("%.0f" % v for v in np.percentile(a, (5, 25, 50, 75))) + "\t" + "\t".join("%.3f" % (a < c).mean() for c in CUT)); print(L[-1])
    print("papyrus %.0f, open air %.0f (medians); texture under %d open faces, its greatest fall, 50, 75, 90, 95, 99%%: %s" % (np.median(p), np.median(q), len(x), np.percentile(x, (50, 75, 90, 95, 99)).round(1))); print("texture over the cuts:", " ".join("%d: %.3f" % (c, (x > c).mean()) for c in CUT)); open(O, "w").write("\n".join(L) + "\n")
