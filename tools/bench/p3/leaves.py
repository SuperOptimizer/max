"""leaves.py LAY.npz MARKDIR OUT.npz [NEAR FAR]: one sheet for each place of the plane (docs/wsm.md, "Two sheets with one number"). Two patches of a laid sheet (laysheet.py) contend if they lie within NEAR (8) cells in the plane and over FAR (12) apart in the scroll. FAR under 0: by the sheets' own distance: contend if one lies further off the other's plane than -FAR of the distance to the next sheet there (MARKDIR/K.spc.npy) and no link of one sheet joins them; 12 cells are more than a turn where the sheets lie close (7 cells on PHerc0358), so neighbours under one number were not told apart. The main sheet: all that contend with none; from there along met links, trusted ground first, then the heaviest border, each patch that contends with none taken before. What is left: spare leaves, whole, kept beside it. OUT.npz = LAY.npz and leaf (0 main, else the leaf's number); OUT.txt: the leaves, largest first: cm2, share trusted, cm from the outer end, height, z y x, cells off the main sheet.
leaves.py second SL.npz MARKDIR OUT.npz [MIN .1]: the spare leaves of MIN cm2 and more as a strip of their own at the same places of the plane (the sheets that lie behind the main one under its number): the same choice once more among them; for surfmap.py map"""
import sys, os, heapq, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); AV, sys.argv = sys.argv, sys.argv[:1]
import joinslabs as J
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
def contend(U, x, r, far, cut=2000.):   # strip by strip
    o = np.argsort(U[:, 0]); us = U[o, 0]; out = []
    for lo in np.arange(us[0], us[-1] + 1, cut):
        i = o[np.searchsorted(us, lo):np.searchsorted(us, lo + cut + r)]
        if len(i) < 2: continue
        q = cKDTree(U[i]).query_pairs(r, output_type="ndarray"); p, q = i[q[:, 0]], i[q[:, 1]]; g = np.linalg.norm(x[p] - x[q], axis=1) > far; out.append(np.stack([p[g], q[g]], 1))
    e = np.concatenate(out); e.sort(1); return np.unique(e, axis=0)
def close(Z, sp, r, f, sub=slice(None), look=False, cut=2000.):   # as contend, by the depth over the sheets' distance; look: the histogram of that figure instead
    U, x, E, nr = (Z[k][sub] for k in ("U", "x", "E", "n")); U = U.astype("f8"); nr = nr / np.maximum(np.linalg.norm(nr, axis=1, keepdims=True), 1e-6); s = sp[sub]; o = np.argsort(U[:, 0]); us = U[o, 0]; out = []; H = np.zeros(60)
    for lo in np.arange(us[0], us[-1] + 1, cut):
        i = o[np.searchsorted(us, lo):np.searchsorted(us, lo + cut + r)]
        if len(i) < 2: continue
        q = cKDTree(U[i]).query_pairs(r, output_type="ndarray"); p, q = i[q[:, 0]], i[q[:, 1]]; g = np.minimum(U[p, 0], U[q, 0]) < lo + cut; p, q = p[g], q[g]; d = (U[q] - U[p])[..., None].astype("f4"); v = x[q] - x[p]; a = abs(((v - E[p, 0] * d[:, 0] - E[p, 1] * d[:, 1]) * nr[p]).sum(1)); b = abs(((v - E[q, 0] * d[:, 0] - E[q, 1] * d[:, 1]) * nr[q]).sum(1)); e = np.minimum(a, b) / np.minimum(s[p], s[q])
        if look: H += np.histogram(np.minimum(e, 2.99), 60, (0, 3))[0]
        else: g = e > f; out.append(np.stack([p[g], q[g]], 1))
    if look: return H
    e = np.concatenate(out); e.sort(1); return np.unique(e, axis=0)
def spaces(Z, M): at = Z["at"]; s = np.concatenate([(lambda q: np.concatenate([q, np.zeros(int(at[i + 1] - at[i]) - len(q), q.dtype)]))(np.load(f"{M}/{k}.spc.npy")) for i, k in enumerate(Z["slabs"])])[Z["node"]] / 8.; return np.where(s > 0, np.clip(s, 3.5, 16), np.median(s[s > 0])).astype("f4")
def unlinked(c, a, b, n):   # pairs that no link of one sheet joins
    k = lambda p, q: np.minimum(p, q).astype("i8") * n + np.maximum(p, q); return c[~np.isin(k(c[:, 0], c[:, 1]), k(a, b))]
def csr(n, a, b, w=None): o = np.argsort(np.r_[a, b], kind="stable"); s = np.r_[a, b][o]; return np.searchsorted(s, np.arange(n + 1)), np.r_[b, a][o], None if w is None else np.r_[w, w][o]
def main(L, M, O, r=8., far=12.):
    Z = dict(np.load(L)); x, U, node = Z["x"], Z["U"].astype("f8"), Z["node"]; n = len(x); mk = np.concatenate([np.load(f"{M}/{k}.mid.npz")["mark"] for k in Z["slabs"]])[node] <= 1e-9; sp_ = spaces(Z, M) if far < 0 else None; c = contend(U, x, r, far) if far >= 0 else unlinked(close(Z, sp_, r, -far), Z["a"], Z["b"], n); inc = np.zeros(n, bool); inc[c.ravel()] = True; J.say(f"{len(c)} pairs contend, {inc.sum()} of {n} patches ({inc.mean():.4f}); trusted {mk[inc].mean():.3f} of them, {mk[~inc].mean():.3f} of the rest")
    a, b, w = Z["a"], Z["b"], Z["w"]; g = inc[a] | inc[b]; a, b, w = a[g], b[g], w[g]; ids = np.nonzero(inc | (np.bincount(np.r_[a, b], minlength=n) > 0))[0]; rk = np.full(n, -1, "i8"); rk[ids] = np.arange(len(ids)); m = len(ids); ls, lb, lw = csr(m, rk[a], rk[b], w); cs, cb, _ = csr(m, rk[c[:, 0]], rk[c[:, 1]]); st = np.where(inc[ids], 0, 1).astype("i1").tolist(); tr = mk[ids]; ls, lb, lw, cs, cb = (v.tolist() for v in (ls, lb, lw, cs, cb)); h = []; trl = tr.tolist()
    def spread(p):
        for e in range(ls[p], ls[p + 1]):
            q = lb[e]
            if st[q] == 0: heapq.heappush(h, (not (trl[p] and trl[q]), -lw[e], q))
    [spread(p) for p in range(m) if st[p] == 1]
    def flood():
        while h:
            q = heapq.heappop(h)[2]
            if st[q]: continue
            if any(st[v] == 1 for v in cb[cs[q]:cs[q + 1]]): st[q] = 2
            else: st[q] = 1; spread(q)
    flood(); left = np.nonzero(np.array(st) == 0)[0]
    if len(left):   # islands of nothing but contenders: the largest first
        s = np.array(st) == 0; aa, bb = rk[a], rk[b]; g = s[aa] & s[bb]; _, l = connected_components(csr_matrix((np.ones(g.sum(), "i1"), (aa[g], bb[g])), (m, m)), False); sz = np.bincount(l[left], minlength=l.max() + 1)
        for q in left[np.lexsort((~tr[left], -sz[l[left]]))]:
            if st[q] == 0: heapq.heappush(h, (0, 0, int(q))); flood()
    sp = np.zeros(n, bool); sp[ids] = np.array(st) == 2; a, b = Z["a"], Z["b"]; g = sp[a] & sp[b]; _, l = connected_components(csr_matrix((np.ones(g.sum(), "i1"), (a[g], b[g])), (n, n)), False); u, i, k = np.unique(l[sp], return_inverse=True, return_counts=True); A = 5.5e-4 * 5 / 6; o = np.argsort(-k); num = np.empty(len(u), "i4"); num[o] = np.arange(1, len(u) + 1); leaf = np.zeros(n, "i4"); leaf[sp] = num[i]; Z["leaf"] = leaf; np.savez(O, **Z); left = contend(U[~sp], x[~sp], r, far) if far >= 0 else c[~sp[c[:, 0]] & ~sp[c[:, 1]]]; J.say(f"main sheet {(~sp).sum()} patches, contenders left in it {len(left)}; spare {sp.sum()} ({sp.mean():.4f}) in {len(u)} leaves, {np.sum(k * A > .05)} over .05 cm2 hold {k[k * A > .05].sum() / max(sp.sum(), 1):.3f}, largest cm2 {np.round(np.sort(k)[::-1][:8] * A, 2)}; trusted among the spare {mk[sp].mean():.3f}")
    end = U[:, 0].max(); of = np.argsort(leaf[sp], kind="stable"); idx = np.nonzero(sp)[0][of]; cut = np.searchsorted(leaf[idx], np.arange(1, min(len(u), 400) + 2)); mt = cKDTree(U[~sp][::1]); mx = x[~sp]
    with open(O[:-4] + ".txt", "w") as f:
        print("leaf cm2 trusted cm_from_outer_end height_cm z y x cells_off_main", file=f)
        for q in range(len(cut) - 1):
            i = idx[cut[q]:cut[q + 1]]; c0 = i[np.argmin(((U[i] - np.median(U[i], 0)) ** 2).sum(1))]; j = mt.query(U[i[::max(1, len(i) // 50)]])[1]; off = np.median(np.linalg.norm(mx[j] - x[i[::max(1, len(i) // 50)]], axis=1)); print(q + 1, f"{len(i) * A:.3f} {mk[i].mean():.2f} {(end - U[c0, 0]) * J.C:.1f} {U[c0, 1] * J.C:.2f}", *np.round(x[c0]).astype(int), f"{off:.0f}", file=f)
def second(S, M, O, least=.1):
    Z = dict(np.load(S)); n = len(Z["U"]); A = 5.5e-4 * 5 / 6; g = Z["leaf"] > 0; g[g] = np.bincount(Z["leaf"])[Z["leaf"][g]] * A >= least; new = np.cumsum(g) - 1; e = g[Z["a"]] & g[Z["b"]]
    for k in ("a", "b"): Z[k] = new[Z[k][e]].astype("i4")
    Z["w"] = Z["w"][e]; Z.update({k: v[g] for k, v in Z.items() if k not in ("a", "b", "w", "at", "slabs") and len(v) == n}); J.say(f"{g.sum()} patches of {n}, {g.sum() * A:.0f} cm2 by their number"); t = O[:-4] + "-in.npz"; np.savez(t, **Z); main(t, M, O, 8., -.5); os.remove(t)
if __name__ == "__main__" and AV[1:2] == ["second"]: second(*AV[2:5], *map(float, AV[5:6]))
elif __name__ == "__main__": main(*AV[1:4], *map(float, AV[4:6]))
