"""probe.py PLACES NAME=feat.bin ...: a linear probe for ink on frozen features, the same points for every net (first24 score --feat: a row is crop, ink, z y x, grey, three bands, features).
Weights are learnt on the other scrolls (scroll-wise) and on other places of all scrolls (five parts); the figure is the order of ink over blank within a place, mean over places, error over places. 'matched': pairs of points alike in
their distance to the labelled slab's edge and to the nearest gap alone."""
import os, sys, numpy as np
INNER = '--inner' in sys.argv; sys.argv = [a for a in sys.argv if a != '--inner']   # --inner: only the points of the crop's middle .32 mm
from scipy.ndimage import distance_transform_edt as edt, gaussian_filter
W = [l.split("\t") for l in open(sys.argv[1] + "/places.tsv")]; sc = np.array([w[0] for w in W]); um = np.array([float(w[3]) for w in W]); S = np.array([int(w[4]) for w in W])
def auc(s, y):
    if not 0 < y.sum() < len(y): return np.nan, 0
    o = np.argsort(s, kind="stable"); r = np.empty(len(s)); r[o] = np.arange(len(s)); u, inv, c = np.unique(s, return_inverse=True, return_counts=True); m = np.bincount(inv, r) / c; n = y.sum(); return (m[inv][y > 0].sum() - n * (n - 1) / 2) / (n * (len(y) - n)), n * (len(y) - n)
def fit(X, y, lam=1e-3):   # logistic, ridge, Newton; X at deviation 1
    X = np.c_[X, np.ones(len(X))].astype(np.float64); w = np.zeros(X.shape[1]); I = np.eye(len(w)) * lam; I[-1, -1] = 0
    for _ in range(12): p = 1 / (1 + np.exp(-np.clip(X @ w, -30, 30))); H = (X * (p * (1 - p))[:, None]).T @ X / len(X) + I + 1e-9 * np.eye(len(w)); w += np.linalg.solve(H, X.T @ (y - p) / len(X) - I @ w)
    return w[:-1]
F = {}; ref = None
for a in sys.argv[2:]:
    n, f = a.split("=", 1)
    if f.endswith(".npy"): D, X = ref9, np.asarray(np.load(f, mmap_mode="r"), np.float32)   # (rows as the first feat.bin's)
    else: k = int(f.rsplit(":", 1)[1]) if f.count(":") > 1 else 57; D = np.fromfile(f.rsplit(":", 1)[0] if f.count(":") > 1 else f, np.float32).reshape(-1, k); D, X = D[:, :9], D[:, 9:]
    if ref is None: ref, ref9 = D[:, :5], D
    assert (D[:, :5] == ref).all(), n + ": other points"
    F[n] = X
    if "bands" not in F: F = {"grey": D[:, 5:6], "bands": D[:, 6:9], **F}
if INNER: mid = ((ref[:, 2:5] >= 16) & (ref[:, 2:5] < 48)).all(1); ref = ref[mid]; F = {n: X[mid] for n, X in F.items()}
c, y = ref[:, 0].astype(int), ref[:, 1]; ok = np.array([(y[c == i] == 1).sum() >= 50 and (y[c == i] == 0).sum() >= 50 for i in range(len(W))]); print(ok.sum(), "of", len(W), "places with 50 points of each kind;", {s: int(ok[sc == s].sum()) for s in np.unique(sc)}, len(y), "points")
CA = sys.argv[1] + f"/strata-{len(y)}.npy"; st = np.load(CA) if os.path.exists(CA) else np.zeros(len(y), int)   # the stratum a point lies in
for i in np.flatnonzero(ok) if not os.path.exists(CA) else []:
    s = S[i]; ct = np.fromfile(f"{sys.argv[1]}/{W[i][0]}-{sum(sc[:i] == sc[i]):03d}-ct.zarr/0.0.0", np.uint8).reshape(s, s, s); la = np.fromfile(f"{sys.argv[1]}/{W[i][0]}-{sum(sc[:i] == sc[i]):03d}-la.zarr/0.0.0", np.uint8); r = round((s ** 3 / len(la)) ** (1 / 3)); la = la.reshape(s // r, s // r, s // r)   # (r: 1667's labels lie on a grid 4 times coarser)
    q = c == i; n9 = 64; j = ref[q, 2:5]; b = (s - 64); p = np.clip(np.floor(32 + b / 2 + 2.4 / um[i] * (4 * j + 2 - 2 * n9) + .5).astype(int), 0, s - 1); pl = tuple((p // r).T); p = tuple(p.T)
    g = gaussian_filter(ct.astype(np.float32), 1); th = np.percentile(g[ct > 0], 20) if (ct > 0).any() else 0; air = edt(g > th)[p] * um[i] / 9.36; dep = edt(la > 0)[pl] * r * um[i] / 9.36
    st[q] = np.digitize(dep, [1.5, 2.5, 4]) * 5 + np.digitize(air, [1.5, 3, 5, 8])
np.save(CA, st)
def within(s, i, m):
    q = np.flatnonzero(c == i)
    if not m: return auc(s[q], y[q])[0]
    A = [auc(s[q][st[q] == k], y[q][st[q] == k]) for k in np.unique(st[q])]; n = sum(w for _, w in A); return sum(a * w for a, w in A if w) / n if n else np.nan
P = np.flatnonzero(ok); part = np.random.default_rng(0).permutation(len(W)) % 5; R = {}
for n, X in F.items():
    Z = np.zeros_like(X, np.float64)
    for i in P: q = c == i; Z[q] = (X[q] - X[q].mean(0)) / (X[q].std(0) + 1e-6)
    keep = ok[c]; out = []
    for grp in (sc, part):
        s = np.zeros(len(y))
        for g in np.unique(grp[P]): tr = keep & (grp[c] != g); te = grp[c] == g; s[te] = Z[te] @ fit(Z[tr], y[tr])
        out += [np.array([within(s, i, m) for i in P]) for m in (0, 1)]
    R[n] = out
E = lambda v: f"{np.nanmean(v):.3f} +- {np.nanstd(v) / np.isfinite(v).sum() ** .5:.3f}"
print("net | other scrolls | the same, matched | other places | the same, matched | other scrolls, by scroll")
for n, o in R.items(): print(f"{n:14s} |", " | ".join(E(v) for v in o), "|", ", ".join(f"{s} {np.nanmean(o[0][sc[P] == s]):.3f}" for s in np.unique(sc)))
b = [n for n in R if n.startswith("random")]
for n in R:
    for m in (["bands"] + b): 
        if n not in (m, "grey", "bands") : print(f"{n} less {m}: " + " | ".join(E(x - z) for x, z in zip(R[n], R[m])))
if len(b) > 1:   # the marks, docs/ink-train.md ("Does a self-taught start help ink?"), written before a self-taught net was read; both arms' own start is random7
    U = np.mean([R[m][0] for m in b], 0); ref = [(f"mean of {len(b)} untrained", U, .03)] + [("own start", R[m][0], .03) for m in b if m == "random7"] + [("bands", R["bands"][0], 0)]
    for n in R:
        if n in b or n in ("grey", "bands"): continue
        good, wide, wide4, txt = True, False, False, []
        for nm, z, mk in ref:
            d = R[n][0] - z; m, se = np.nanmean(d), np.nanstd(d) / np.isfinite(d).sum() ** .5; good &= bool(m >= mk and m >= 2 * se); txt.append(f"{nm} {m:+.3f} +- {se:.3f}")
            if mk and se > .015: wide = True; wide4 |= bool(m < 4 * se)
        old, new = ("NOT DECIDED" if w else "PASS" if good else "FAIL" for w in (wide, wide4))
        way = f"; {100 * np.nanmean(R[n][0] - U) / np.nanmean(R['today'][0] - U):.0f} % of the way from the untrained mean to today's ink net" if "today" in R and n != "today" else ""
        print(f"MARK {n}{'' if n in ('texture', 'hidden-grey') else ' (no candidate)'}: over " + ", ".join(txt) + f": {new} (without the four-error rule: {old}){way}")
