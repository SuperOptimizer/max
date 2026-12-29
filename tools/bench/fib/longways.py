"""longways.py OUT.npz [scan SCAN UM COLS THIN GAPS WAYS.npz ..] ..: the ways over cut gaps that realgap.py wrote (again .. ways ..) as tools/wind/longway.py's judge: all scans in one file, the way outwards at every point (the laid strip's normal there, else straight away from the centre line), the gaps of a scan in random order.
SCAN as the store has it (PHerc0358/20261223203033-..zarr); THIN, GAPS, COLS: realgap.py's own inputs"""
import sys, json, numpy as np
import strip
a = sys.argv[2:]; at = [i for i, x in enumerate(a) if x == "scan"] + [len(a)]; O = {k: [] for k in ("P", "N", "R", "gap", "rgap", "place", "gap_mm", "row", "column", "grade", "lines", "sc")}; L = []; S = []; U = []; rng = np.random.default_rng(27); m = 0
for s, (i, j) in enumerate(zip(at, at[1:])):
    scan, um, cols, thin, gaps, *W = a[i + 1:j]; C = np.array(json.load(open(gaps))["centre_line_z_y_x"]); strip.load(thin, C, *map(int, cols.split(","))); S.append(scan); U.append(float(um)); G = []
    for w in W:
        z = np.load(w)
        for g in range(len(z["place"])): G.append((z, g))
    n0 = m; far = []
    for i in rng.permutation(len(G)):
        z, g = G[i]; f = np.flatnonzero(z["gap"] == g); r = np.flatnonzero(z["rgap"] == g)
        for k in f:
            p = z["P"][z["off"][k]:z["off"][k + 1]]; d, q = strip.tree.query(p, k=8, distance_upper_bound=40); q = np.where(q >= len(strip.X), 0, q); n = strip.NO[q]; out = p - np.stack([p[:, 0], np.interp(p[:, 0], C[:, 0], C[:, 1]), np.interp(p[:, 0], C[:, 0], C[:, 2])], 1); out /= np.linalg.norm(out, axis=1, keepdims=True); n = n * np.sign((n * out[:, None]).sum(2, keepdims=True)); n[~np.isfinite(d)] = np.nan
            with np.errstate(all="ignore"): v = np.nansum(n, 1)
            l = np.linalg.norm(v, axis=1); v = np.where((l > .5)[:, None], v / np.maximum(l, 1e-9)[:, None], out); far.append(l <= .5); O["P"].append(p); O["N"].append(v.astype("f4")); L.append(len(p)); O["gap"].append([m])
        O["R"].append(z["R"][r]); O["rgap"].append([m] * len(r)); O["sc"].append([s]); m += 1
        for k in ("place", "gap_mm", "row", "column", "grade", "lines"): O[k].append(z[k][g:g + 1])
    print(scan, m - n0, "gaps of", len({str(z["place"][g]) for z, g in G}), "places,", sum(len(z["gap"]) for z in {id(z): z for z, _ in G}.values()), "lines; outwards by the centre line alone at", round(float(np.concatenate(far).mean()), 3), "of the points")
np.savez_compressed(sys.argv[1], off=np.r_[0, np.cumsum(L)], scan=np.array(S), um=np.array(U), **{k: np.concatenate(v) for k, v in O.items()})
