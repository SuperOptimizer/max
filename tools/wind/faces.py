"""faces.py SOURCE:Q .. (Q: voxels of its surfaces in one of the ~9.4 um level): for a source's surfaces: does the strip leap from sheet to sheet at the faces of cubes? Neighbouring points of a surface, both known (the source keeps trusted ground alone), along rows and along columns; share of pairs whose distance is over 1.6 times the usual, by where the pair lies (each axis, modulo 512 voxels of the ~9.4 um level, 64 bins)"""
import sys, json, numpy as np
D = __import__("os").environ.get("D", "/data/wind")
for name, q in [a.split(":") for a in sys.argv[1:]]:
    q = float(q); M = json.load(open(f"{D}/{name}/meta.json")); B = 64; J = np.zeros((2, 3, B)); N = np.zeros((2, 3, B)); Zj = {}; Zn = {}; tot = [0, 0]
    for u in M["surfaces"]:
        P = np.load(f"{D}/{name}/p{u['n']}.npy", mmap_mode="r"); G = np.load(f"{D}/{name}/g{u['n']}.npy", mmap_mode="r")
        for c in range(0, P.shape[1] if P.ndim == 3 else 0, 4096 * (3 if name == "p3" else 1)):
            p = np.asarray(P[:, c:c + 4097], "f4") / q; g = np.asarray(G[:, c:c + 4097]); ok = np.isfinite(p).all(-1) & np.isfinite(g)
            for d in (0, 1):
                a, b = (p[:-1], p[1:]) if d == 0 else (p[:, :-1], p[:, 1:]); k = (ok[:-1] & ok[1:]) if d == 0 else (ok[:, :-1] & ok[:, 1:]); a, b = a[k], b[k]
                if len(a) < 100: continue
                l = np.linalg.norm(b - a, axis=1); m = np.median(l); j = l > 1.6 * m; tot[0] += j.sum(); tot[1] += len(j); mid = (a + b) / 2
                for x in range(3): h = (mid[:, x] % 512 / 8).astype(int); N[d, x] += np.bincount(h, minlength=B)[:B]; J[d, x] += np.bincount(h, j, minlength=B)[:B]
                if d == 0:
                    f = np.rint(mid[:, 0] / 512).astype(int); near = np.abs(mid[:, 0] - f * 512) < 8
                    for v in np.unique(f[near]): e = near & (f == v); Zj[v] = Zj.get(v, 0) + j[e].sum(); Zn[v] = Zn.get(v, 0) + e.sum()
    print(name, "grid", P.shape, "leaps", round(tot[0] / max(tot[1], 1), 4), "of", tot[1], "pairs")
    for d in (0, 1):
        for x in range(3): r = J[d, x] / np.maximum(N[d, x], 1); r[N[d, x] < 200] = np.nan; i = np.argsort(-np.nan_to_num(r))[:3]; print(f"   along {'rows' if d == 0 else 'columns'}, by {'zyx'[x]}: middle bin {np.nanmedian(r):.4f}, highest", *(f"{r[k]:.4f} at {k * 8}" for k in i))
    print("   z faces (multiples of 512), leaps from row to row:", *(f"{v * 512}:{Zj[v] / max(Zn[v], 1):.3f}({int(Zn[v])})" for v in sorted(Zj) if Zn[v] > 300))
