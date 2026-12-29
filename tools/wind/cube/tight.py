# tight.py J24 NAME=SAVE,SAVE,.. ..: where fine detail must matter. As m3.py (places wrong, the first group the control), over all pairs; those where the sheets lie under .1 mm apart (the turns v3 counts across the .154 mm about the first trace's sheet); and the quarter whose gap beside the sheet is least clear in the scan (seam, from the picture alone, no net)
import sys, numpy as np
from scipy.sparse.csgraph import connected_components
D = sys.argv[1]; G = [(a.split("=")[0], a.split("=")[1].split(",")) for a in sys.argv[2:]]; Z = np.load(D + "/ways24.npz"); N = ["v3"] + [n for _, l in G for n in l]; X = [np.load(f"{D}/{n}.npy") for n in N]
ok = np.isfinite(np.stack([x[:, 0] for x in X])).all(0); t = [np.median(abs(x[ok, 2])) for x in X]; A, B = (np.stack([x[:, i] * np.sign(x[:, 2]) / q for x, q in zip(X, t)], 1) * t[0] for i in (0, 1)); W = (abs(A) > .5) & (abs(B) > .5) & (A * B > 0)
P = Z["P"].astype(float); mm = np.linalg.norm(P[:, 4] - P[:, 5], axis=1) * Z["um"][Z["box"]] / 1000; gap = mm / np.maximum(abs(X[0][:, 2]), 1e-3); sm = Z["seam"]; q = np.quantile(sm[ok], .25)
print(f"sheets apart, mm, at a tenth, a quarter, half, three quarters of the pairs: {np.round(np.quantile(gap[ok], (.1, .25, .5, .75)), 3)}; seam's quarter {q:.3f}")
for nm, w in (("all", ok), ("under .1 mm apart", ok & (gap < .1)), (".1 mm and more", ok & (gap >= .1)), ("the least clear quarter of the gaps", ok & (sm <= q))):
    pl = np.full(len(ok), -1); k0 = 0
    for b in np.unique(Z["box"][w]): k = np.flatnonzero(w & (Z["box"] == b)); m = P[k].mean(1) * Z["um"][b] / 1000; n, l = connected_components(((m[:, None] - m[None]) ** 2).sum(-1) < .4 ** 2); pl[k] = l + k0; k0 += n
    U = np.arange(k0); F = np.array([W[pl == u].mean(0) for u in U]); bx = np.array([Z["box"][pl == u][0] for u in U]); sc = np.array([str(Z["name"][b]).split("_")[0] for b in bx]); r = np.random.default_rng(1)
    E = [np.concatenate([np.flatnonzero(bx == q) for s in np.unique(sc) for K in [np.unique(bx[sc == s])] for q in r.choice(K, len(K))]) for _ in range(1000)]; say = lambda f: f"{100 * f.mean():5.1f} +- {100 * np.std([f[e].mean() for e in E]):.1f}"; first = None
    print(f"== {nm}: {w.sum()} pairs, {k0} places, {len(np.unique(bx))} boxes; v3 {say(F[:, 0])}")
    for g, l in G: f = F[:, [N.index(n) for n in l]].mean(1); one = "" if first is None else f"   less {G[0][0]} {say(f - first)}"; first = f if first is None else first; print(f"  {g:10s} {say(f)}{one}")
