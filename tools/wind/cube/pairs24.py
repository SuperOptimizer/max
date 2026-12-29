"""pairs24.py OUT.npz PLACES.json .. (on the machine that traced): the judge's pairs of two traces side by side in one sheet, as in tools/wind/ways-vct.npz (docs/unroll.md), from new traces: each 120 voxels long, the second 6 to 32 voxels beside the first in its layer at both ends.
P: first trace's start and end, second's start and end, 8 voxels to either side of the sheet at the first one's middle; seam: how clear the gap beside it is. No net has read anything here"""
import json, os, sys, numpy as np
from concurrent.futures import ProcessPoolExecutor
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.spatial import cKDTree
class Dirs:
    def __init__(s, v):
        w = gaussian_filter(v, 1.2); G = np.gradient(w); s.J = {}; d = lambda x: x.reshape(x.shape[0] // 2, 2, x.shape[1] // 2, 2, -1, 2).mean((1, 3, 5))
        for i in range(3):
            for j in range(i, 3): s.J[i, j] = gaussian_filter(d(G[i] * G[j]), 1.25)
        s.h = np.array(s.J[0, 0].shape)
    def __call__(s, p):
        q = np.clip(np.rint((p - .5) / 2).astype(int), 0, s.h - 1); M = np.zeros((len(p), 3, 3), np.float32)
        for (i, j), x in s.J.items(): M[:, i, j] = M[:, j, i] = x[tuple(q.T)]
        return np.linalg.eigh(M)[1][:, :, 2]
def dedupe(P, O):
    n = len(O) - 1; fid = np.repeat(np.arange(n), np.diff(O)); pr = cKDTree(P).query_pairs(1., output_type="ndarray"); a, b = fid[pr[:, 0]], fid[pr[:, 1]]; k = a != b; a, b = np.minimum(a, b)[k], np.maximum(a, b)[k]; key, c = np.unique(a * n + b, return_counts=True); keep = np.ones(n, bool)
    for q, m in zip(key, c):
        i, j = divmod(q, n)
        if keep[i] and keep[j] and m > .1 * min(O[i + 1] - O[i], O[j + 1] - O[j]): keep[j if O[j + 1] - O[j] <= O[i + 1] - O[i] else i] = False
    return keep, fid
def pairs(ct, P, fid, fam, sp=16.):   # one cube of 192, as synth's judge cut them (at most 500 first traces)
    rng = np.random.default_rng(1); j = np.flatnonzero(((P >= 8) & (P < 184)).all(1))
    if len(j) < 200: return []
    k = np.searchsorted(j, j + 20); a = np.flatnonzero(k < len(j)); a = a[j[k[a]] == j[a] + 20]; a = a[fid[j[a]] == fid[j[k[a]]]]
    if len(a) < 20: return []
    a = j[rng.permutation(a)[:500]]; f = P[a[:, None] + np.arange(21)]; g = ct.astype("f4"); D = Dirs(g); s = g[::2, ::2, ::2]; lo, hi = np.percentile(s[s > 0], (3, 90)); T = np.zeros((len(a) * 21, 3, 3), "f4"); e = np.sqrt(100 - 2.5 ** 2) / 2
    for (x, y), v in D.J.items(): T[:, x, y] = T[:, y, x] = map_coordinates(gaussian_filter(v, e), (f.reshape(-1, 3) / 2 - .25).T, order=1, mode="nearest")
    N = np.linalg.eigh(T)[1][:, :, 2].reshape(f.shape)
    for i in range(1, 21): N[:, i] *= np.sign((N[:, i] * N[:, i - 1]).sum(1, keepdims=True) + 1e-9)
    lead = ((f[:, 1:] - f[:, :-1]) * (N[:, 1:] + N[:, :-1]) / 2).sum((1, 2)) / sp; nf = D(f.reshape(-1, 3)).reshape(f.shape); off = np.arange(-1.1, 1.11, .1) * sp
    w = (map_coordinates(g, np.clip(f[:, :, None] + off[None, None, :, None] * nf[:, :, None], 0, 191).reshape(-1, 3).T, order=1).reshape(len(a), 21, -1) - lo) / (hi - lo); side = np.stack([w[:, :, off < -.3 * sp].min(2), w[:, :, off > .3 * sp].min(2)], 2).mean(1).max(1); K = cKDTree(P[j]); out = []; nn, q_ = N[:, 10], f[:, 10]
    for i in range(len(a)):
        t0 = f[i, 2] - f[i, 0]; t0 /= np.linalg.norm(t0); t1 = f[i, 20] - f[i, 18]; t1 /= np.linalg.norm(t1); best = None; c1 = np.array(K.query_ball_point(f[i, 20], 46))
        for p in j[K.query_ball_point(f[i, 0], 33)]:
            if fid[p] == fid[a[i]] or fam[p] != fam[a[i]]: continue
            r = P[p] - f[i, 0]; r -= (r @ t0) * t0; n0 = N[i, 0] - (N[i, 0] @ t0) * t0; n0 /= np.linalg.norm(n0) + 1e-9; z0 = r @ n0; l0 = np.sqrt(max(r @ r - z0 * z0, 0))
            if abs(z0) > 4 or not 6 <= l0 <= 32 or abs((P[p] - f[i, 0]) @ t0) > 4: continue
            e = j[c1]; e = e[(fid[e] == fid[p]) & (abs(e - p) >= 16) & (abs(e - p) <= 25)]
            if not len(e): continue
            u = P[e] - f[i, 20]; al = u @ t1; e, u, al = e[abs(al) < 4], u[abs(al) < 4], al[abs(al) < 4]
            if not len(e): continue
            m = abs(al).argmin(); u = u[m] - al[m] * t1; n1 = N[i, 20] - (N[i, 20] @ t1) * t1; n1 /= np.linalg.norm(n1) + 1e-9; z1 = u @ n1; l1 = np.sqrt(max(u @ u - z1 * z1, 0))
            if l1 > 42: continue
            if best is None or l0 + l1 < best[0]: best = (l0 + l1, (z1 - z0) / sp, p, e[m])
        if best: out.append((side[i], lead[i], best[1], np.stack([f[i, 0], f[i, 20], P[best[2]], P[best[3]], q_[i] - 8 * nn[i], q_[i] + 8 * nn[i]])))
    return out
def one(a):
    b, J = a; f = f"/root/out/{J['name']}.npz"
    if not os.path.exists(f): return b, None, 0, 0
    F = np.load(f); o, n = np.array(J["origin"]), J["size"][0]; P = F["pts"].astype(float) - o; kp, fid = dedupe(P, F["off"]); P = np.where(kp[fid][:, None], P, -999.); fam = F["fam"][fid]; R = []; mm3 = (n * J["um"] / 1000) ** 3
    ct = np.fromfile(f"/root/ct/{J['name']}.u8", "u1").reshape(n, n, n)
    for c in np.ndindex(2, 2, 2): q = np.array(c) * 192; R += [(*r[:3], r[3] + q) for r in pairs(ct[tuple(slice(x, x + 192) for x in q)], P - q, fid, fam)]
    return b, R, float(6 * (P[:, 0] > -900).sum() * J["um"] / 1000 / mm3), float((ct > 0).mean())
if __name__ == "__main__":
    L = [p for f in sys.argv[2:] for p in json.load(open(f))]; X = {k: [] for k in ("box", "P", "seam", "lead", "part")}
    with ProcessPoolExecutor(6) as e:
        for b, R, d, m in e.map(one, enumerate(L)):
            print(L[b]["name"], "no traces" if R is None else f"{len(R)} pairs, {d:.1f} mm of traces a mm3, papyrus {m:.2f}", flush=True)
            for s, l, p, q in R or []: X["box"].append(b); X["P"].append(q); X["seam"].append(s); X["lead"].append(l); X["part"].append(p)
    n = len(X["box"]); np.savez(sys.argv[1], **{k: np.array(v, "f4" if k == "P" else None) for k, v in X.items()}, A=np.full((n, 1), np.nan), B=np.full((n, 1), np.nan), R=np.full((n, 1), np.nan), nets=np.array(["v3"]), name=np.array([p["name"] for p in L]), scan=np.array([p["vct"] for p in L]), at=np.array([p["origin"] for p in L]), um=np.array([p["um"] for p in L])); print(n, "pairs on", len(set(X["box"])), "places")
