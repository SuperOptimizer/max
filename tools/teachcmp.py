"""teachcmp.py: the published maps (Reader V3, V4, the team's canonical 2.4 um net) of four segments no Reader was trained on (HercuLabels' `heldout` of 0009B, 0841's three), against the
organisers' labels at the labels' own points: nearest place of the mesh -> map pixel. AUC over points; share of ink and blank points over a cutoff; where nets agree."""
import glob, gzip, json, os, re, sys
import numpy as np, tifffile, pyarrow.parquet as pq
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
def auc(p, y):
    o = np.argsort(p, kind="stable"); s = p[o]; u, i, n = np.unique(s, return_inverse=True, return_counts=True); r = (np.cumsum(n) - (n - 1) / 2)[i]; y = y[o]; a = y.sum(); return (r[y].sum() - a * (a + 1) / 2) / max(a * (len(y) - a), 1)
def points(fs):
    P, L = [], []
    for f in fs:
        t = pq.read_table(f, columns=["label", "points_zyx"]); c = t["points_zyx"].combine_chunks(); P.append(c.values.values.to_numpy(zero_copy_only=False).reshape(-1, 3)); L.append(np.repeat(t["label"].to_numpy(zero_copy_only=False) == "ink", np.diff(c.offsets.to_numpy())))
    return np.concatenate(P), np.concatenate(L)
def lp(f): return "\\\\?\\" + os.path.abspath(f) if os.name == "nt" else f
def mesh(d):
    d = "\\\\?\\" + os.path.abspath(d) if os.name == "nt" else d; a = np.stack([tifffile.imread(os.path.join(d, c + ".tif")).astype(np.float32) for c in "zyx"], -1); a[(a == -1).all(-1)] = np.nan; return a
def carry(a, s, v, w):
    """from the scan v to w by the bucket's transform, either way round (x y z order)"""
    J = json.load(gzip.open("dl/s3/metadata.json.gz"))["samples"][s]["volumes"]; f = lambda v, w: next((np.array(t["transformation_matrix"]) for t in J[v]["properties"].get("transforms") or [] if t["to_volume_id"] == w), None)
    m = f(v, w); m = np.vstack([m[:3], [0, 0, 0, 1]]) if m is not None else np.linalg.inv(np.vstack([f(w, v)[:3], [0, 0, 0, 1]])); return ((a[..., ::-1] @ m[:3, :3].T + m[:3, 3])[..., ::-1]).astype(np.float32)
def place(a, P, k=5, far=12):
    """node coordinates (fractional) of the mesh place nearest each point; the maps lie on the 2.4 um mesh's grid, 20 of its pixels a node, not on the original mesh's (turned or flattened otherwise), and the distance"""
    i, j = np.mgrid[0:(a.shape[0] - 1) * k + 1, 0:(a.shape[1] - 1) * k + 1] / k; q = np.stack([ndi.map_coordinates(a[..., c], [i, j], order=1) for c in range(3)], -1); ok = np.isfinite(q).all(-1); d, n = cKDTree(q[ok]).query(P, distance_upper_bound=far); g = np.isfinite(d); n[~g] = 0
    return np.stack([i[ok][n], j[ok][n]], -1), d, g
def main():
    T = "dl/teach/maps"; H = "dl/herculabels/3d"
    for s, g in (("PHerc0009B", "20250919125754"), ("PHerc0841", "20260220213127"), ("PHerc0841", "20260220214732"), ("PHerc0841", "20260221022814")):
        D = glob.glob(f"{T}/{s}/segments/{g}*")[0]; P, y = points(glob.glob(f"{H}/*/{s}/organisers_fine_*/{g}*.parquet")); e = glob.glob(D + "/mesh/*-on-*.tifxyz")[0]; a = carry(mesh(e), s, re.search(r"-on-(\d+)-", e)[1], {"PHerc0841": "20250821151531", "PHerc0009B": "20250521125136"}[s]); ij, d, ok = place(a, P); M = {}
        for k, pat in (("v3", "*reader-v3*"), ("v4", "*reader-v4*"), ("canon", "*new_canon*")):
            m = tifffile.imread(lp(glob.glob(f"{D}/ink-detection/{pat}.tif")[0])).astype(np.float32); m *= 1 / (255 if m.max() > 1 else 1); f = np.array(m.shape) / np.array(a.shape[:2]); M[k] = ndi.map_coordinates(m, (ij * f).T, order=1, mode="nearest"); shape = m.shape
            if k == "v3" and g == "20250919125754": print("grid", a.shape[:2], "map", shape, "px a node", f)
        y = y[ok]; M = {k: v[ok] for k, v in M.items()}; print(f"{s} {g}: {len(y)} of {len(P)} points on the mesh, off it {np.median(d[ok]):.1f} vx; ink {y.sum()}")
        M["v3+v4 mean"] = (M["v3"] + M["v4"]) / 2; M["readers+canon"] = M["v3+v4 mean"] / 2 + M["canon"] / 2
        for k, m in M.items(): print("   %-14s AUC %.3f  ink >.45 %.2f >.30 %.2f | blank >.45 %.3f >.30 %.3f" % (k, auc(m, y), (m[y] > .45).mean(), (m[y] > .3).mean(), (m[~y] > .45).mean(), (m[~y] > .3).mean()))
        print("   r v3-v4 %.2f, v3-canon %.2f; wrong on blank together (>.45): v3 & v4 %.3f, v4 & canon %.3f" % (np.corrcoef(M["v3"], M["v4"])[0, 1], np.corrcoef(M["v3"], M["canon"])[0, 1], ((M["v3"] > .45) & (M["v4"] > .45))[~y].mean(), ((M["v4"] > .45) & (M["canon"] > .45))[~y].mean()))
if __name__ == "__main__": main()
