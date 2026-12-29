"""placesjudge.py NET .. (in the folder that holds J/, the stored answers of judge.py on ways-vct.npz: J/v3-vct.npy, J/NET-512-vct.npy): the judge's pairs by place: pairs whose middles lie within .4 mm (chained) in a box are one place; how many places does a net have wrong (over half of its pairs), which ones, and what the other nets say there"""
import os, sys, numpy as np
from scipy.sparse.csgraph import connected_components
Z = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "ways-vct.npz")); nm = np.array([str(n) for n in Z["name"]]); s = np.array([n.split("_")[0] for n in nm])[Z["box"]]; v3 = np.load("J/v3-vct.npy"); X = [v3] + [np.load(f"J/{n}-512-vct.npy") for n in sys.argv[1:]]; N = ["v3"] + sys.argv[1:]
ok = np.isfinite(np.stack([x[:, 0] for x in X])).all(0); ok &= ~np.isin(s, ("PHerc0358", "PHerc0800", "PHerc0211", "PHerc0191", "PHerc1218")); t = [np.median(abs(x[ok, 2])) for x in X]; A, B = (np.stack([x[:, i] * np.sign(x[:, 2]) / q for x, q in zip(X, t)], 1) * t[0] for i in (0, 1)); W = (abs(A) > .5) & (abs(B) > .5) & (A * B > 0)
pl = np.full(len(ok), -1); k0 = 0
for b in np.unique(Z["box"][ok]):
    k = np.flatnonzero(ok & (Z["box"] == b)); m = Z["P"][k].astype(float).mean(1) * Z["um"][b] / 1000; n, l = connected_components(((m[:, None] - m[None]) ** 2).sum(-1) < .4 ** 2); pl[k] = l + k0; k0 += n
U = np.unique(pl[ok]); F = np.array([[W[pl == u, i].mean() for i in range(len(X))] for u in U]); c = np.array([(pl == u).sum() for u in U]); print(ok.sum(), "pairs in", len(U), "places;", "of them wrong (over half their pairs):", {n: int((F[:, i] > .5).sum()) for i, n in enumerate(N)}, "| by places, %:", {n: f"{100 * F[:, i].mean():.1f}" for i, n in enumerate(N)})
r = np.random.default_rng(1); sc = np.array([s[pl == u][0] for u in U]); T = np.unique(sc)
for i in range(1, len(N)):
    e = [np.concatenate([np.flatnonzero(sc == q) for q in r.choice(T, len(T))]) for _ in range(2000)]; print(f"  {N[i]}: by places {100 * F[:, i].mean():.1f} +- {100 * np.std([F[j, i].mean() for j in e]):.1f}" + (f"; less {N[1]} {100 * (F[:, i] - F[:, 1]).mean():+.1f} +- {100 * np.std([(F[j, i] - F[j, 1]).mean() for j in e]):.1f}" if i > 1 else ""))
j = np.flatnonzero(F[:, -1] > .3); j = j[np.argsort(-c[j])]
for q in j[:25]: k = np.flatnonzero(pl == U[q]); m = Z["P"][k].astype(float).mean((0, 1)); print(f"  {nm[Z['box'][k[0]]]:34s} {c[q]:3d} pairs at {np.round(m).astype(int).tolist()}: wrong %", " ".join(f"{n} {100 * F[q, i]:.0f}" for i, n in enumerate(N)), "| part, seam", np.round(np.median(Z["part"][k]), 2), np.round(np.median(Z["seam"][k]), 2))
print("by scroll (places; wrong %):")
for q in T: j = sc == q; print(f"  {q:12s} {j.sum():3d}", " ".join(f"{n} {100 * F[j, i].mean():5.1f}" for i, n in enumerate(N)))
