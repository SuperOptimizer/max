"""cleanground.py weigh J FAULTS.npz OUT K0 K1 Q0 [ROLL] | read J TIES LINKS.npz K0 K1 HALF DIR ..: walls kept out of ground where the vote agrees with itself (docs/wsm.md, "Walls belong where the faults are")
weigh: OUT/K.g = J/K.g with every link's weight times 1 / (1 + q / Q0); q: fault loops (faults.py, FAULTS.npz) a solid link, in the 1.8 mm about it. ROLL cells: the same map of factors laid down that far off in y and x (the control: as uneven, in the wrong places)
read: for each DIR/K.n against J/K.n: the turns off along published sheets of half HALF (tiesolve.py's TIES/K.ties.npz) and, over links whose true step is known (linktruth.py), the share of the right ones it breaks and of the false ones it keeps"""
import sys, os, numpy as np
AV = sys.argv; sys.argv = ["joinslabs.py", ""]; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import joinslabs as J
from scipy.ndimage import uniform_filter
if AV[1] == "weigh":
    JD, FZ, OUT, K0, K1, Q0 = AV[2], AV[3], AV[4], int(AV[5]), int(AV[6]), float(AV[7]); RO = int(AV[8]) if len(AV) > 8 else 0; z = np.load(FZ); L, at = z["loops"], z["at"]; sl = z["slabs"].tolist(); BX = 32; C = np.full((at[-1], 3), np.nan, "f4"); os.makedirs(OUT, exist_ok=True)
    for i, k in enumerate(sl): c = np.load(f"{JD}/{k}.geo.npz")["c"]; C[at[i]:at[i] + len(c)] = c
    C[~(C > 1).any(1)] = np.nan; ok = np.isfinite(C).all(1); lo, hi = C[ok].min(0), C[ok].max(0); sh = tuple(((hi - lo) / BX).astype(int) + 1); f = np.full(len(C), -1, "i8"); f[ok] = np.ravel_multi_index(np.floor((C[ok] - lo) / BX).astype(int).T, sh); cnt = lambda x: np.bincount(x[x >= 0], minlength=int(np.prod(sh))).reshape(sh).astype("f8"); nl = np.zeros(sh)
    for i, k in enumerate(sl): E = J.graph(JD, k)[2]; g = E["w"] >= np.where(E["k"] == 0, 10, 3); nl += cnt(f[E["a"][g] + at[i]])
    q = uniform_filter(cnt(f[L[:, 0]]), 3) / np.maximum(uniform_filter(nl, 3), .2); w = 1 / (1 + q / Q0); r = RO // BX; w = np.roll(w, (r, r), (1, 2)).ravel()
    for i, k in enumerate(sl):
        if k < K0 or k > K1: continue
        n, c0, E, _ = J.graph(JD, k); E = E.copy(); x = f[E["a"] + at[i]]; y = f[E["b"] + at[i]]; h = np.minimum(np.where(x >= 0, w[x], 1), np.where(y >= 0, w[y], 1)); s = E["w"].sum(dtype="f8"); E["w"] *= h.astype("f4"); print(f"slab {k}: weight {s:.0f} -> {E['w'].sum(dtype='f8'):.0f}; factor at 10, 50, 90 of 100 links {np.quantile(h, [.1, .5, .9]).round(3)}", flush=True)
        with open(f"{OUT}/{k}.g", "wb") as o: o.write(b"uwv1 %d %d\n" % (n, len(E))); c0.tofile(o); E.tofile(o)
else:
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    JD, TI, LK, K0, K1, HF = AV[2], AV[3], AV[4], int(AV[5]), int(AV[6]), int(AV[7]); DS = [JD] + AV[8:]; R = np.load(LK)["R"]; rows = []; W = np.zeros((len(DS), 2, 2, 2))
    for k in range(K0, K1 + 1):
        z = np.load(f"{TI}/{k}.ties.npz"); T, i, sh = z["pairs"], z["i"], z["sheet"]; m = len(z["half"]); key = i.astype("i8") * m + sh; o = np.argsort(key); at_ = lambda p, s: o[np.searchsorted(key[o], p.astype("i8") * m + s)]; _, cc = connected_components(coo_matrix((np.ones(len(T), "i1"), (at_(T[:, 0], T[:, 2]), at_(T[:, 1], T[:, 2]))), (len(i), len(i))), False); w = np.load(f"{JD}/{k}.geo.npz")["faces"][i].astype("f8"); pc = np.zeros(cc.max() + 1, int); pc[cc] = sh; off = []; r = R[(R[:, 0] == k) & (R[:, 5] == HF)]; E = J.graph(JD, k)[2][r[:, 1].astype(int)]
        for d, D in enumerate(DS):
            c = np.fromfile(f"{D}/{k}.n", "i4"); u, x = np.unique(cc.astype("i8") * 200000 + c[i] + 100000, return_inverse=True); s = np.bincount(x, w); b = np.zeros(cc.max() + 1); np.maximum.at(b, u // 200000, s); off.append(np.bincount(sh, w, m) - np.bincount(pc, b, m)); br = c[E["b"]] - c[E["a"]] - E["k"] != 0
            for s in (0, 1):
                for t in (0, 1): g = (r[:, 2] == s) & ((r[:, 3] != r[:, 2]) == t); W[d, s, t] += r[g, 4].sum(), r[g & br, 4].sum()
        off = np.array(off); t = np.bincount(sh, w, m); rows += [(str(z["names"][j]), t[j], *off[:, j]) for j in np.nonzero(z["half"] == HF)[0]]
    nm = np.unique([q[0] for q in rows]); ix = {q: j for j, q in enumerate(nm)}; A = np.zeros((len(nm), 1 + len(DS))); [A.__setitem__(ix[q[0]], A[ix[q[0]]] + np.array(q[1:])) for q in rows]; rng = np.random.default_rng(0); b = rng.integers(0, len(A), (4000, len(A))); print(f"half {'AB'[HF]}: {len(A)} sheets, {A[:, 0].sum() * 3.506e-6:.0f} cm2, slabs {K0} to {K1} each alone")
    for d, D in enumerate(DS): e = lambda j: (A[b, 1 + d].sum(1) / A[b, 0].sum(1) - (A[b, 1 + j].sum(1) / A[b, 0].sum(1) if j is not None else 0)); s = lambda a, t: W[d, a, t, 1] / max(W[d, a, t, 0], 1); print(f"  {D}: off {A[:, 1 + d].sum() / A[:, 0].sum():.4f} +- {e(None).std():.4f}" + (f", against {DS[0]} {(A[:, 1 + d] - A[:, 1]).sum() / A[:, 0].sum():+.4f} +- {e(0).std():.4f}" if d else "") + (f", against the one before {(A[:, 1 + d] - A[:, d]).sum() / A[:, 0].sum():+.4f} +- {e(d - 1).std():.4f}" if d > 1 else "") + f"; right links broken, along {s(0, 0):.4f}, across {s(1, 0):.4f}; false ones kept, along {1 - s(0, 1):.3f}, across {1 - s(1, 1):.3f}")
