"""sectors.py J OUT NUM.n K .. [--alt FILE.npz ..]: which whole sectors of the sheet could be a turn off (docs/wsm.md, "Joins, worst first"). Where another solve (a slab alone J/K.n, a block J/K.num.npz, heldout.py's OUT-heldout.npz) differs from the final numbers by whole turns, a region of one difference is a candidate. Its large pieces must move, the large pieces of the rest of those slabs must stay, all else in all slabs is free, and what two slabs share moves as one: the least cut gives what that turn would cost, and the wall it would run through.
OUT-sectors.txt, the least sure first: cost, by the wall's whole weight; how many solves say so; cm2; where the wall lies (middle, extent; cells). OUT-sectors.npz: for each the nodes that would move and the wall's bonds; the patches' nodes"""
import sys, os, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); AV = sys.argv; sys.argv = sys.argv[:1]
import joinslabs as J, joinlist as L
from scipy.sparse import csr_matrix, coo_matrix
from scipy.sparse.csgraph import connected_components, maximum_flow, breadth_first_order
say = J.say
def cut(N, a, b, r, w, go, stay, d):
    ca, cb = abs(r - d) - abs(r), abs(r + d) - abs(r); un = np.bincount(a, w * ca, N) - np.bincount(b, w * ca, N); pr = w * (ca + cb); p = pr > 0; un[go] = 0; un[stay] = 0; neg, pos = np.nonzero(un < 0)[0], np.nonzero(un > 0)[0]; g, s0 = np.nonzero(go)[0], np.nonzero(stay)[0]; big = 2. ** 30; sc = min(1., big / 8 / max(np.abs(un).max(), pr.max())); s, t = N, N + 1
    v = np.r_[-un[neg], un[pos], pr[p], np.full(len(g) + len(s0), big / sc)]; G = coo_matrix((np.minimum(np.rint(v * sc), big).astype("i4"), (np.r_[np.full(len(neg), s), pos, b[p], np.full(len(g), s), s0], np.r_[neg, np.full(len(pos), t), a[p], g, np.full(len(s0), t)])), (N + 2, N + 2)).tocsr(); G.sum_duplicates(); f = maximum_flow(G, s, t); R = G - f.flow; R.data = np.maximum(R.data, 0); R.eliminate_zeros(); od = breadth_first_order(R, s, directed=True, return_predecessors=False); x = np.zeros(N + 2, bool); x[od] = True; x = x[:N]; z = d * x.astype(int); return x, float((w * (abs(r + z[b] - z[a]) - abs(r))).sum())
def each(f, L, np_):   # f of each of L, in np_ processes that share what is loaded
    if np_ < 2: return [f(q) for q in L]
    import multiprocessing as mp; global F_; F_ = f
    with mp.get_context("fork").Pool(np_, maxtasksperchild=1) as p: return p.map(_f, L, 1)
def _f(q): return F_(q)
if __name__ == "__main__":
    D, O, f = AV[1:4]; k = AV.index("--alt") if "--alt" in AV else len(AV); alt = AV[k + 1:]; ks = sorted(map(int, AV[4:k])); N, P, A, cen, a, b, r, w, node, x, at = L.load(D, f, ks, glue=True); c = np.fromfile(f, "i4"); n = at[-1]; ar = np.concatenate([(lambda q: np.r_[np.linalg.norm(q, axis=1), np.zeros(at[i + 1] - at[i] - len(q))])(np.load(f"{D}/{q}.geo.npz")["v"]) for i, q in enumerate(ks)]) * J.C ** 2 * 5 / 6; cand = []
    def look(nm, i0, i1, num):   # i0:i1 patches, num: that solve's
        d = num - c[i0:i1]; nd = node[i0:i1]; g = nd < P; q = ar[i0:i1]
        if not g.any(): return
        v, j = np.unique(d[g], return_inverse=True); s = np.bincount(j, q[g]); d = d - v[s.argmax()]; m0 = np.bincount(nd[g], q[g] * d[g], P) / np.maximum(np.bincount(nd[g], q[g], P), 1e-12); got = np.bincount(nd[g], q[g], P); hit = got > .15; dm = np.rint(m0).astype(int); firm = hit & (abs(m0 - dm) < .1); al = (r == 0) & (a < P) & (b < P); say(f"{nm}: the same numbers up to a constant on {s.max() / s.sum():.3f} of its trusted ground"); B = {}
        for t in np.unique(dm[firm & (dm != 0)]):   # pieces of one difference, hung together through any ground close by
            e = np.nonzero(firm & (dm == t))[0]; from_ = cen[e]; from scipy.spatial import cKDTree; pr_ = cKDTree(from_).query_pairs(400, output_type="ndarray"); _, l = connected_components(csr_matrix((np.ones(len(pr_)), (pr_[:, 0], pr_[:, 1])), (len(e), len(e))), False)
            for u in range(l.max() + 1):
                q_ = e[l == u]
                if got[q_].sum() > 5: cand.append((nm, int(np.sign(t)), q_, np.nonzero(firm & (dm == 0))[0], got[q_].sum(), int(t)))
    for i, q in enumerate(ks):
        if os.path.exists(f"{D}/{q}.n"): look(f"slab {q} alone", at[i], at[i + 1], np.fromfile(f"{D}/{q}.n", "i4"))
        if os.path.exists(f"{D}/{q}.num.npz"):
            Z = np.load(f"{D}/{q}.num.npz"); sl = Z["slabs"].tolist()
            if sl != ks and all(v in ks for v in sl): j = ks.index(sl[0]); look(f"block {sl}", at[j], at[j + len(sl)], Z["num"])
    for v in alt: look(os.path.basename(v), 0, n, np.load(v)["num"])
    cand.sort(key=lambda q: -q[4]); say(f"{len(cand)} candidates of 5 cm2 and over"); out = []; t0 = time.time()
    def one(q):
        nm, d, go, st, s, t = q; g, h = np.zeros(N, bool), np.zeros(N, bool); g[go] = True; h[st] = True; y, cost = cut(N, a, b, r, w, g, h, d); wall = y[a] != y[b]; W = w[wall].sum(); e = np.nonzero(y[:P])[0]; say(f"  {nm} {t:+d}, {s:.0f} cm2: a turn costs {cost:.0f} of the wall's {W:.0f}: {cost / max(W, 1):.3f}; {A[e].sum():.0f} cm2 of pieces move ({time.time() - t0:.0f} s)"); return dict(nm=nm, d=d, t=t, cm=s, cost=cost, W=W, move=y, area=A[e].sum(), wall=np.nonzero(wall)[0])
    out = each(one, cand[:int(os.environ.get("MOST", 40))], int(os.environ.get("NPS", 1)))
    out.sort(key=lambda q: q["cost"] / max(q["W"], 1)); kept = []   # the same wall found again: once, with a count
    for q in out:
        for v in kept:
            i = len(np.intersect1d(q["wall"], v["wall"])); 
            if i > .5 * min(len(q["wall"]), len(v["wall"])): v["by"].append(q["nm"]); break
        else: q["by"] = [q["nm"]]; kept.append(q)
    nx = np.zeros((N, 3)); ct = np.bincount(node, minlength=N); 
    for j in range(3): nx[:, j] = np.bincount(node, x[:, j], N) / np.maximum(ct, 1)
    with open(O + "-sectors.txt", "w") as h:
        print("rank | cost of a turn, by the wall's weight | sure | solves that slip there | cm2 of pieces that would move | wall: middle z y x, half its extent (cells of 18.7 um)", file=h)
        for i, q in enumerate(kept): e = q["wall"]; m = (nx[a[e]] + nx[b[e]]) / 2; ww = w[e]; md = (m * ww[:, None]).sum(0) / ww.sum(); sd = np.sqrt(((m - md) ** 2 * ww[:, None]).sum(0) / ww.sum()); print(f"{i} | {q['cost']:.0f} of {q['W']:.0f} | {q['cost'] / max(q['W'], 1):.3f} | {len(q['by'])}: {', '.join(q['by'])} | {q['area']:.0f} | {md[0]:.0f} {md[1]:.0f} {md[2]:.0f}, {sd[0]:.0f} {sd[1]:.0f} {sd[2]:.0f}", file=h)
    np.savez_compressed(O + "-sectors.npz", node=node.astype("i4"), a=a.astype("i4"), b=b.astype("i4"), w=w.astype("f4"), move=np.packbits(np.stack([q["move"] for q in kept]), 1) if kept else np.zeros((0, 0), "u1"), dir=np.array([q["d"] for q in kept]), sure=np.array([q["cost"] / max(q["W"], 1) for q in kept]), **{f"wall{i}": q["wall"].astype("i4") for i, q in enumerate(kept)}); print(open(O + "-sectors.txt").read())
