"""rollpieces.py block UW J HOME K LO HI | join J HOME OUT K K ...: joinslabs.py's pieces for a scroll of many slabs, without one long solve (docs/wsm.md, "Blocks of three").
block: slab K solved with its two neighbours (inside LO .. HI); J/K.mid.npz: slab K as judged there: number, mark (missed links near), for each link of slab K, and each to K + 1, whether it runs along one sheet and is met; the same for the links to K + 1 as judged for that side. J/K.num.npz: the numbers of all three.
join: pieces over all slabs K ..: trusted patches (mark 0, not in grit: gritwatch.py) joined by such links; from slab to slab both blocks must say so. One count inside each piece, carried along its own links: what does not close is printed. OUT-pieces.npz as joinslabs.py's"""
import sys, os, subprocess, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); AV, sys.argv = sys.argv, sys.argv[:1]
import joinslabs as J
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, breadth_first_order
net = J.net
def block(UW, D, H, k, lo, hi):
    ks = list(range(max(k - 1, lo), min(k + 1, hi) + 1)); o = f"{D}/r{k}"; os.path.exists(o + ".n") or subprocess.run([sys.executable, J.__file__, "solve", UW, D, o] + list(map(str, ks)), check=True); E, S, at, ne = J.joined(D, ks); n = at[-1]; c = np.fromfile(o + ".n", "i4"); a, b = E["a"], E["b"]; w = E["w"].astype("f8"); met = c[b] - c[a] == E["k"]; ms = np.where(met, 0, w)
    M, W = (np.bincount(a, q, n) + np.bincount(b, q, n) for q in (ms, w)); q = np.unique(np.minimum(a, b).astype("i8") * n + np.maximum(a, b)); u, v = q // n, q % n; del q; M, W = (x + np.bincount(u, x[v], n) + np.bincount(v, x[u], n) for x in (M, W)); mk = np.where(W > 0, M / np.maximum(W, 1e-9), 9.); ok = met & (net(E, S) == 0) & (E["w"] >= 4); i = ks.index(k); s = slice(at[i], at[i + 1]); inn = np.arange(len(E)) < ne; r = {}
    e = E[inn & (a >= at[i]) & (a < at[i + 1]) & ok]; r["ab"] = np.stack([e["a"] - at[i], e["b"] - at[i]]).astype("i4"); r["kk"] = e["k"].astype("i1")
    for nm, j in (("up", i), ("dn", i - 1)):   # links to the next slab: "up" from this one, "dn" those that come to it from the one before
        if 0 <= j < len(ks) - 1: g = ~inn & (a >= at[j]) & (a < at[j + 1]); r[nm] = np.packbits(ok[g])
    np.savez(f"{D}/tmpm{k}.npz", num=c[s], mark=mk[s].astype("f4"), **r); os.replace(f"{D}/tmpm{k}.npz", f"{D}/{k}.mid.npz"); np.savez_compressed(f"{D}/tmpn{k}.npz", num=c.astype("i4"), at=np.array(at), slabs=np.array(ks)); os.replace(f"{D}/tmpn{k}.npz", f"{D}/{k}.num.npz"); os.remove(o + ".n"); A = np.load(f"{D}/{k}.npz")["area"].sum(0); J.say(f"slab {k} in {ks}: links missed {ms[inn].sum() / w[inn].sum():.4f}, trusted {A[mk[s] <= 1e-9].sum() / A.sum():.3f} of {A.sum():.0f} cm2")
def grit(H, D, k, last):   # each patch: share of voxels over 170 in its block, x 255
    z = np.load(f"{D}/{k}.npz"); g = np.load(f"{H}/{k}.grit.npy").copy(); T = J.T
    if g[22:].min() == 255:
        if k == last: g[22:] = g[21]
        else: q = np.load(f"{H}/{k + 1}.grit.npy"); iy, ix = (np.clip((np.arange(m) * 32 + 16 + T[k][o] - T[k + 1][o]) // 32, 0, s - 1) for m, o, s in ((g.shape[1], 1, q.shape[1]), (g.shape[2], 3, q.shape[2]))); g[22:24] = q[2:4][:, iy][:, :, ix]
    assert g.shape[1:] == tuple(z["dims"]), (g.shape, z["dims"]); return g.ravel()[z["block"]]
def join(D, H, O, ks):
    Z = [np.load(f"{D}/{k}.npz") for k in ks]; Q = [np.load(f"{D}/{k}.mid.npz") for k in ks]; at = np.r_[0, np.cumsum([len(q["mark"]) for q in Q])]; n = at[-1]; top = len(ks) - 1; ar = np.concatenate([sum(z["area"][h] for h in range(3) if (h != 0 or i == 0) and (h != 2 or i == top)) for i, z in enumerate(Z)]).astype("f8"); mk = np.concatenate([q["mark"] for q in Q]); gr = np.concatenate([grit(H, D, k, ks[-1]) for k in ks]) > 38; a, b, s = [], [], []
    for i, k in enumerate(ks):
        q = Q[i]["ab"]; a.append(q[0] + at[i]); b.append(q[1] + at[i]); s.append(Q[i]["kk"])
        if i < top: z = Z[i]; g = z["oc"] >= 8; m = len(z["oa"][g]); y = (np.unpackbits(Q[i]["up"], count=m) & np.unpackbits(Q[i + 1]["dn"], count=m)) > 0; a.append(z["oa"][g][y] + at[i]); b.append(z["ob"][g][y] + at[i + 1]); s.append(z["ok"][g][y].astype("i1"))
    a, b, s = map(np.concatenate, (a, b, s)); J.say(f"slabs {ks[0]} .. {ks[-1]}: {n} patches, {ar.sum():.0f} cm2 on papyrus; in grit {ar[gr].sum():.0f} cm2, of it trusted by the mark {ar[gr & (mk <= 1e-9)].sum():.0f}")
    for nm, t in (("trusted", (mk <= 1e-9) & ~gr), ("by met links alone", ~gr)):
        i = np.nonzero(t[a] & t[b])[0]; G = csr_matrix((np.ones(len(i), "i1"), (a[i], b[i])), (n, n)); nc, l = connected_components(G, False); s0 = np.bincount(l[t], ar[t], nc); r = np.sort(s0)[::-1]; tot = r.sum(); big = r[r >= 1]; J.say(f"  {nm}: {tot:.0f} cm2 ({tot / ar.sum():.3f}); half of it in pieces of {r[np.searchsorted(np.cumsum(r), tot / 2)]:.2f} cm2 and over; of 1 cm2 and over {len(big)}, holding {big.sum() / tot:.3f}; of 5 and over {(r >= 5).sum()}, holding {r[r >= 5].sum() / tot:.3f}; largest {np.round(r[:5], 1)}")
        if nm != "trusted": continue
        # one count in each piece: over the roots, breadth first, each patch from the one it was reached from
        root = np.full(nc, -1, "i8"); root[l[::-1]] = np.arange(n)[::-1]; ro = np.nonzero(np.bincount(l, minlength=nc) > 1)[0]; F = csr_matrix((np.ones(len(i) + len(ro), "i1"), (np.r_[a[i], np.full(len(ro), n)], np.r_[b[i], root[ro]])), (n + 1, n + 1)); od, pr = breadth_first_order(F, n, directed=False); key = np.r_[a[i].astype("i8") * n + b[i], b[i].astype("i8") * n + a[i]]; ks_ = np.r_[s[i], -s[i]]; u = np.argsort(key, kind="stable"); key, ks_ = key[u], ks_[u]; num = np.zeros(n + 1, "i4"); od = od[1:]; p = pr[od].astype("i8"); st = np.where(p == n, 0, ks_[np.minimum(np.searchsorted(key, p * n + od), len(key) - 1)]); pos = np.empty(n + 1, "i8"); pos[od] = np.arange(len(od)); first = p == n
        # levels: in breadth-first order a level's parents all lie in the level before
        e = int(first.sum()); lv = [(0, e)]; pp = np.where(first, -1, pos[np.minimum(p, n)])
        while e < len(od): f = int(np.searchsorted(pp, e)); lv.append((e, f)); e = f
        for x, y in lv: num[od[x:y]] = num[p[x:y]] + st[x:y]
        bad = num[b[i]] - num[a[i]] != s[i]; J.say(f"  counts inside the pieces do not close on {bad.mean():.5f} of their links, in {len(np.unique(l[a[i][bad]]))} pieces, which hold {s0[np.unique(l[a[i][bad]])].sum() / tot:.3f} of the area"); np.savez(O + "-pieces.npz", piece=np.where(t, l, -1).astype("i4"), area=s0.astype("f4"), num=num[:n], mark=mk, at=at, slabs=np.array(ks))
if __name__ == "__main__":
    if AV[1] == "block": block(AV[2], AV[3], AV[4], *map(int, AV[5:8]))
    else: join(AV[2], AV[3], AV[4], sorted(map(int, AV[5:])))
