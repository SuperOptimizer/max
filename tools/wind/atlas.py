"""atlas.py: patches of ATLAS-30K (Qualzz20, MIT) as grids with their traces. read(FILE.parquet, rows or None) gives for each patch: id, scroll, scan, um, X [h, w, 3] z y x in the scan's voxels (nan: nothing), N the normals, UV [h, w, 2] in pixels of its flat picture, fib: [(score, points in pixels)] for every observed span of a trace
trace3(p) lays the traces into the scan: [(score, [n, 3] z y x, a point every 6 voxels)]; near(p, mm, score) marks the grid's points within mm of a trace of at least that score, along the sheet"""
import numpy as np, pyarrow.parquet as pq
from scipy.spatial import cKDTree
def grids(col, i, h, w): v = col[i].values; v = v.flatten() if hasattr(v, "flatten") and v.type.num_fields else v; return np.asarray(v.to_numpy(zero_copy_only=False), "f4").reshape(h, w)
def read(f, rows=None, meta=("id", "scroll", "scan", "voxel_um", "flatten_size_px", "fibers", "area_cm2", "group_uuid")):
    F = pq.ParquetFile(f); n0 = 0
    for g in range(F.metadata.num_row_groups):
        n = F.metadata.row_group(g).num_rows; k = [i for i in range(n) if rows is None or n0 + i in rows]; n0 += n
        if not k: continue
        t = F.read_row_group(g, columns=[*meta, "x", "y", "z", "nx", "ny", "nz", "u", "v"]); c = {m: t[m].combine_chunks() for m in t.column_names}
        for i in k:
            h = len(c["x"][i]); w = len(c["x"][i][0]); G = {m: grids(c[m], i, h, w) for m in ("x", "y", "z", "nx", "ny", "nz", "u", "v")}; bad = G["x"] < 0; X = np.stack([G["z"], G["y"], G["x"]], -1); X[bad] = np.nan; N = np.stack([G["nz"], G["ny"], G["nx"]], -1); wh = np.array(c["flatten_size_px"][i].as_py(), "f4"); UV = np.stack([G["u"], G["v"]], -1) * wh; UV[bad] = np.nan
            yield dict(row=n0 - n + i, id=c["id"][i].as_py(), scroll=c["scroll"][i].as_py(), scan=c["scan"][i].as_py(), um=float(c["voxel_um"][i].as_py()), area=float(c["area_cm2"][i].as_py()), group=c["group_uuid"][i].as_py(), X=X, N=N, UV=UV, fib=[(q["score"] if s["score"] is None else s["score"], np.array(s["points"], "f4")[:, :2]) for q in c["fibers"][i].as_py() for s in q["spans"] if s["points"] and len(s["points"]) > 2])
def trace3(p, step=6.):
    k = np.isfinite(p["X"][..., 0]); uv, X = p["UV"][k], p["X"][k].astype("f8"); t = cKDTree(uv); o = []
    for sc, q in p["fib"]:
        d, i = t.query(q, k=6); g = d[:, 0] < 4; q, i = q[g], i[g]
        if len(q) < 3: continue
        A = np.concatenate([uv[i], np.ones((*i.shape, 1))], 2).astype("f8"); a = A - A.mean(1, keepdims=True); a[..., 2] = 0; M = np.einsum("nki,nkj->nij", a[..., :2], a[..., :2]) + 1e-3 * np.eye(2); B = np.linalg.solve(M, np.einsum("nki,nkj->nij", a[..., :2], X[i])); x = X[i].mean(1) + np.einsum("ni,nij->nj", q - uv[i].mean(1), B)   # (a plane through the six vertices round it)
        l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(x, axis=0), axis=1))]
        if l[-1] < step: continue
        s = np.arange(0, l[-1], step); o.append((sc, np.stack([np.interp(s, l, x[:, j]) for j in range(3)], 1)))
    return o
def near(p, mm=.5, score=.9):
    k = np.isfinite(p["X"][..., 0]); m = np.zeros(k.shape, bool); Q = [q for s, q in p["fib"] if s >= score]
    if Q: d = cKDTree(np.concatenate(Q)).query(np.where(k[..., None], p["UV"], 1e9), distance_upper_bound=mm * 1000 / p["um"])[0]; m = np.isfinite(d) & k
    return m
