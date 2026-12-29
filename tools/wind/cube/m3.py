# m3.py D G=SAVE,SAVE,.. ..: J24, share of places wrong as the mean of a group's saves; the first group is the control. Errors by boxes drawn again
import sys, numpy as np
from scipy.sparse.csgraph import connected_components
D = sys.argv[1]; G = [(a.split("=")[0], a.split("=")[1].split(",")) for a in sys.argv[2:]]; Z = np.load(D + "/ways24.npz"); N = ["v3"] + [n for _, l in G for n in l]; X = [np.load(f"{D}/{n}.npy") for n in N]
ok = np.isfinite(np.stack([x[:, 0] for x in X])).all(0); t = [np.median(abs(x[ok, 2])) for x in X]; A, B = (np.stack([x[:, i] * np.sign(x[:, 2]) / q for x, q in zip(X, t)], 1) * t[0] for i in (0, 1)); W = (abs(A) > .5) & (abs(B) > .5) & (A * B > 0); pl = np.full(len(ok), -1); k0 = 0
for b in np.unique(Z["box"][ok]): k = np.flatnonzero(ok & (Z["box"] == b)); m = Z["P"][k].astype(float).mean(1) * Z["um"][b] / 1000; n, l = connected_components(((m[:, None] - m[None]) ** 2).sum(-1) < .4 ** 2); pl[k] = l + k0; k0 += n
U = np.unique(pl[ok]); F = np.array([W[pl == u].mean(0) for u in U]); bx = np.array([Z["box"][pl == u][0] for u in U]); sc = np.array([str(Z["name"][b]).split("_")[0] for b in bx]); r = np.random.default_rng(1)
E = [np.concatenate([np.flatnonzero(bx == q) for s in np.unique(sc) for K in [np.unique(bx[sc == s])] for q in r.choice(K, len(K))]) for _ in range(2000)]; say = lambda f: f"{100 * f.mean():5.1f} +- {100 * np.std([f[e].mean() for e in E]):.1f}"; first = None
for g, l in G:
    f = F[:, [N.index(n) for n in l]].mean(1); one = "" if first is None else " less " + G[0][0] + " " + say(f - first); first = f if first is None else first; print(f"{g:8s} {say(f)}{one}   ({len(l)} saves; {', '.join(f'{100 * F[:, N.index(n)].mean():.1f}' for n in l)})")
