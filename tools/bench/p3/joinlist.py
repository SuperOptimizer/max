"""joinlist.py J OUT NUM.n K ..: how sure is the place of each piece of the whole sheet (docs/wsm.md, "Joins, worst first")? Pieces: trusted patches (J/K.mid.npz) hung together by met links along the sheet, LEAST (.3) cm2 and over. The doubtful ground between them is gathered into lots (met links inside a cube of 64 cells).
One by one: the least extra weight of links missed if a piece moves one turn up or down against all other pieces, the ground between free to go with either (least cut).
In groups: pieces hung together by their strongest bonds; at each bond of that tree the lighter side as a whole moved by a turn, all ground hung on the tree going with its piece.
OUT-joins.txt: worst first: extra cost, by the group's or the piece's border weight; OUT-joins.npz"""
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); AV, sys.argv = sys.argv, sys.argv[:1]
import joinslabs as J
from scipy.sparse import csr_matrix, coo_matrix
from scipy.sparse.csgraph import connected_components, maximum_flow, breadth_first_order, minimum_spanning_tree
say = J.say
def load(D, f, ks, least=.3, glue=False):   # glue: what two slabs share is one: no wall may run there
    E, S, at, ne = J.joined(D, ks); n = at[-1]; c = np.fromfile(f, "i4"); assert len(c) == n; mk = np.concatenate([np.load(f"{D}/{k}.mid.npz")["mark"] for k in ks]) <= 1e-9; x = np.concatenate([(lambda q: np.concatenate([q, np.zeros((at[i + 1] - at[i] - len(q), 3), "f4")]))(np.load(f"{D}/{k}.geo.npz")["c"]) for i, k in enumerate(ks)]); ar = np.concatenate([(lambda q: np.r_[np.linalg.norm(q, axis=1), np.zeros(at[i + 1] - at[i] - len(q))])(np.load(f"{D}/{k}.geo.npz")["v"]) for i, k in enumerate(ks)]) * J.C ** 2 * 5 / 6
    rep = np.arange(n)
    if glue:   # each patch of a slab becomes one with that of the slab before which it shares most with
        e = E[ne:]; e = e[(c[e["b"]] - c[e["a"]] == e["k"]) & (e["w"] >= 32)]; o = np.argsort(e["w"], kind="stable"); rep[e["b"][o]] = e["a"][o]   # all else that two slabs share still asks, as in units.py: left out, a turn could seem to gain
    a, b = E["a"], E["b"]; r = c[b] - c[a] - E["k"]; net = J.net(E, S); g = (r == 0) & (net == 0) & mk[a] & mk[b] & (E["w"] >= 4)
    if glue: a, b = rep[a], rep[b]; t = a != b; a, b, r, g, E = a[t], b[t], r[t], g[t], E[t]   # only now: what a link asks is counted from its own two patches, not from those they are one with
    _, l = connected_components(csr_matrix((np.ones(g.sum(), "i1"), (a[g], b[g])), (n, n)), False); A = np.bincount(l[rep], ar * mk); big = A >= least; pc = mk & big[l]; q = np.floor(x / 64).astype("i8"); m = q.max(0) + 1; key = (q[:, 0] * m[1] + q[:, 1]) * m[2] + q[:, 2]; g = (r == 0) & ~pc[a] & ~pc[b] & (key[a] == key[b]); _, l2 = connected_components(csr_matrix((np.ones(g.sum(), "i1"), (a[g], b[g])), (n, n)), False)
    ids = np.unique(l[pc]); P = len(ids); node = np.where(pc, np.searchsorted(ids, np.where(pc, l, ids[0] if P else 0)), 0); u, i = np.unique(l2[~pc], return_inverse=True); node[~pc] = P + i; node = node[rep]; N = P + len(u)
    a, b = node[a], node[b]; g = a != b; a, b, r, w = a[g], b[g], r[g], E["w"][g].astype("f8"); f = a > b; a, b, r = np.where(f, b, a), np.where(f, a, b), np.where(f, -r, r); o = np.lexsort((r, b, a)); a, b, r, w = a[o], b[o], r[o], w[o]; k = np.nonzero(np.r_[True, (a[1:] != a[:-1]) | (b[1:] != b[:-1]) | (r[1:] != r[:-1])])[0]; w = np.add.reduceat(w, k); a, b, r = a[k], b[k], r[k]
    cen = np.stack([np.bincount(node, x[:, j] * ar, N) / np.maximum(np.bincount(node, ar, N), 1e-12) for j in range(3)], 1); say(f"{n} patches: {P} pieces of {least} cm2 and over hold {A[ids].sum():.0f} of {ar.sum():.0f} cm2 (trusted in all {ar[mk].sum():.0f}); {N - P} lots between them, {len(a)} bonds"); return N, P, A[ids], cen, a, b, r, w, node, x, at
def alone(N, P, a, b, r, w, reach=3):   # each piece against all others: least cut in the ground within REACH lots of it
    ea, eb = np.r_[a, b], np.r_[b, a]; er, ew = np.r_[r, -r], np.r_[w, w]; o = np.argsort(ea, kind="stable"); ea, eb, er, ew = ea[o], eb[o], er[o], ew[o]; st = np.searchsorted(ea, np.arange(N + 1)); out = np.zeros((P, 3)); near = np.full(P, -1); loc = np.full(N, -1, "i8")
    def rows(v): c = st[v + 1] - st[v]; return np.repeat(st[v] - np.r_[0, np.cumsum(c)[:-1]], c) + np.arange(c.sum())
    for p in range(P):
        v = np.array([p]); seen = [v]; loc[p] = 0; cnt = 1
        for _ in range(reach):
            q = np.unique(eb[rows(v)]); q = q[(q >= P) & (loc[q] < 0)]
            if not len(q): break
            loc[q] = cnt + np.arange(len(q)); cnt += len(q); seen.append(q); v = q
        v = np.concatenate(seen); e = rows(v); A, B, R, W = loc[ea[e]], loc[eb[e]], er[e], ew[e]; inn = B >= 0; best = (np.inf, 0)
        for d in (1, -1):   # x = 1: moves by d. All outside stands
            ca, cb = abs(R - d) - abs(R), abs(R + d) - abs(R); un = np.bincount(A[~inn], (W * ca)[~inn], cnt); g = inn & (A < B); un += np.bincount(A[g], (W * ca)[g], cnt) - np.bincount(B[g], (W * ca)[g], cnt); pr = (W * (ca + cb))[g]; s, t = cnt, cnt + 1; un[0] = 0; neg, pos = np.nonzero(un < 0)[0], np.nonzero(un > 0)[0]; base = un[neg].sum() + (np.bincount(A[~inn], (W * ca)[~inn], cnt)[0]); big = 2. ** 30; sc = min(1., big / 4 / max(1., np.abs(un).max(), pr.max() if len(pr) else 0)); G = coo_matrix((np.minimum(np.rint(np.r_[-un[neg], un[pos], pr, big / sc] * sc), big).astype("i4"), (np.r_[np.full(len(neg), s), pos, B[g], s], np.r_[neg, np.full(len(pos), t), A[g], 0])), (cnt + 2, cnt + 2)).tocsr(); G.sum_duplicates(); f = maximum_flow(G, s, t); res = G - f.flow; res.data = np.maximum(res.data, 0); res.eliminate_zeros(); od = breadth_first_order(res, s, directed=True, return_predecessors=False); y = np.zeros(cnt + 2, bool); y[od] = True; y = y[:cnt]; z = d * y; R2 = R + np.where(inn, z[np.where(inn, B, 0)], 0) - z[A]; dc = W * (abs(R2) - abs(R)); c = dc[~inn].sum() + dc[inn].sum() / 2
            if c < best[0]: best = (c, d)
        x = B < 0; ow = ew[e][x]; far = eb[e][x]; k = far < P; tw = ew[st[p]:st[p + 1]].sum(); out[p] = best[0], best[1], tw
        if k.any(): u, i = np.unique(far[k], return_inverse=True); near[p] = u[np.bincount(i, ow[k]).argmax()]
        loc[v] = -1
    return out, near
def groups(N, P, a, b, r, w):   # the tree of the strongest bonds; each of its bonds cut
    s = np.where(r == 0, w, -w); k = np.r_[True, (a[1:] != a[:-1]) | (b[1:] != b[:-1])]; i = np.nonzero(k)[0]; g = np.add.reduceat(s, i); A, B = a[i], b[i]; m = g > 0; T = minimum_spanning_tree(csr_matrix((1. / g[m], (A[m], B[m])), (N, N))).tocoo(); nc, l = connected_components(T, False); roots = np.unique(l, return_index=True)[1]; F = csr_matrix((np.ones(len(T.row) + nc, "f4"), (np.r_[T.row, np.full(nc, N)], np.r_[T.col, roots])), (N + 1, N + 1)); od, pr = breadth_first_order(F, N, directed=False); par = pr.astype("i8"); par[N] = N; sub = np.zeros(N + 1); up1 = np.zeros(N + 1); up2 = np.zeros(N + 1); return od, par, l
if __name__ == "__main__":
    D, O, f = AV[1:4]; ks = sorted(map(int, AV[4:])); N, P, A, cen, a, b, r, w, node, x, at = load(D, f, ks); M, near = alone(N, P, a, b, r, w); rel = M[:, 0] / np.maximum(M[:, 2], 1); o = np.argsort(M[:, 0]); sayq = lambda v: np.round(np.quantile(v, [.01, .05, .25, .5]), 3); say(f"one by one: extra cost over a piece's own border weight, 1/5/25/50 %: {sayq(rel)}; pieces that would gain or lose nothing by a turn: {(M[:, 0] <= 0).sum()}, with {A[M[:, 0] <= 0].sum():.1f} cm2; under .1 of the border: {(rel < .1).sum()}, {A[rel < .1].sum():.1f} cm2; under 200 in all (six patches' borders): {(M[:, 0] < 200).sum()}, {A[M[:, 0] < 200].sum():.1f} cm2")
    np.savez(O + "-joins.npz", cost=M[:, 0], move=M[:, 1], border=M[:, 2], area=A, near=near, centre=cen[:P], node=np.where(node < P, node, -1).astype("i4"))
    with open(O + "-joins.txt", "w") as h:
        print("piece cm2 | extra cost of a turn, up or down, share of its border | z y x (cells of 18.7 um) | nearest piece", file=h)
        for p in o: print(f"{p} {A[p]:.2f} | {M[p, 0]:.0f} {M[p, 1]:+.0f} {rel[p]:.3f} | {cen[p, 0]:.0f} {cen[p, 1]:.0f} {cen[p, 2]:.0f} | {near[p]}", file=h)
    print(open(O + "-joins.txt").read()[:1500])
