"""heldout.py cut J JH K .. | read J JH NUM.n K ..: does the joint solve know borders it has not seen (docs/unroll.md)?
cut: a copy JH of the digested slabs without whole walls of links (JH/held.npz says which); the start is a tree over the links left, no number solved earlier goes in. Solve JH as J is solved (joinslabs.run on each slab alone, units.py, polish.py).
read: the cut links' own counts against those the numbers NUM.n give. NUM.txt.
A patch lies where its block lies (16 cells): walls run between blocks, squares of 2, 8, 32 and 64 blocks a side, upright, across y or x, SHARE (.025) of all links' weight in them, a quarter for each size"""
import sys, os, shutil, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); AV, sys.argv = sys.argv, sys.argv[:1]
import joinslabs as J
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, minimum_spanning_tree, breadth_first_order
WID = (2, 8, 32, 64); SHARE = float(os.environ.get("SHARE", .025))
def tree(n, a, b, k, w):   # numbers along the heaviest tree
    A, B = np.minimum(a, b).astype("i8"), np.maximum(a, b).astype("i8"); m = np.where(a < b, k, -k).astype("i8"); o = np.lexsort((-w, B, A)); A, B, m, w = A[o], B[o], m[o], w[o]; f = np.r_[True, (A[1:] != A[:-1]) | (B[1:] != B[:-1])]; A, B, m, w = A[f], B[f], m[f], w[f]; T = minimum_spanning_tree(csr_matrix((1. / w, (A, B)), (n, n))).tocoo(); nc, l = connected_components(T, False); roots = np.unique(l, return_index=True)[1]; F = csr_matrix((np.ones(len(T.row) + nc, "f4"), (np.r_[T.row, np.full(nc, n)], np.r_[T.col, roots])), (n + 1, n + 1)); od, pr = breadth_first_order(F, n, directed=False); od = od[1:]; p = pr[od].astype("i8"); g = p < n; key = A * n + B; st = np.zeros(len(od), "i8"); q = od[g].astype("i8"); st[g] = m[np.searchsorted(key, np.minimum(p[g], q) * n + np.maximum(p[g], q))] * np.where(p[g] < q, 1, -1); up = np.zeros(n + 1, "i8"); up[od] = st; an = np.full(n + 1, n, "i8"); an[od] = p
    for _ in range(40):   # numbers by doubling the step to the root
        if (an[:n] == n).all(): break
        up[:n] += up[an[:n]]; an[:n] = an[an[:n]]
    return up[:n]
def places(D, k):   # the middle of each patch's block, cells of the scroll
    z = np.load(f"{D}/{k}.npz"); by, bx = z["dims"]; b = z["block"].astype("i8"); z0, y0, _, x0, _ = J.T[k]; return np.stack([b // (by * bx) * 16 + 8 + z0 // 2, b // bx % by * 16 + 8 + y0 // 2, b % bx * 16 + 8 + x0 // 2], 1).astype("f4")
if __name__ == "__main__":
    D, H = AV[2:4]
    if AV[1] == "cut":
        ks = sorted(map(int, AV[4:])); E, S, at, ne = J.joined(D, ks); n = at[-1]; x = np.concatenate([places(D, k) for k in ks]); a, b, w = E["a"], E["b"], E["w"].astype("f8"); inn = np.arange(len(E)) < ne; say = J.say; say("links inside slabs, ends apart by blocks at most:", (abs(x[a[inn]] - x[b[inn]]).max(0) / 16).tolist()); rng = np.random.default_rng(1226); held = np.zeros(len(E), "i1"); dist = np.full(len(E), -1., "f4"); wall = np.full(len(E), -1, "i4"); drop = np.zeros(len(E), bool); tot = w[inn].sum(); lo, hi = (np.quantile(x, q, axis=0) for q in (.02, .98)); near = {}; nw = 0
        for ax in (1, 2): near[ax] = np.argsort(np.minimum(x[a, ax], x[b, ax]), kind="stable"); near[ax, "v"] = np.minimum(x[a, ax], x[b, ax])[near[ax]]
        for q, L in enumerate(WID):
            got = 0.; walls = 0
            while got < SHARE / 4 * tot:
                ax = int(rng.integers(1, 3)); ot = 3 - ax; X = rng.uniform(lo[ax], hi[ax]); Y = rng.uniform(lo[ot], hi[ot]) - L * 8; V = rng.uniform(lo[0], hi[0]) - L * 8; i = near[ax][np.searchsorted(near[ax, "v"], X - 45):np.searchsorted(near[ax, "v"], X + 13)]; A, B = x[a[i]], x[b[i]]; m = (A[:, ot] + B[:, ot]) / 2; mz = (A[:, 0] + B[:, 0]) / 2; ins = lambda e: (m > Y - e) & (m < Y + 16 * L + e) & (mz > V - e) & (mz < V + 16 * L + e); cr = ((A[:, ax] < X) != (B[:, ax] < X)) & ins(0); j = i[cr & inn[i]]; new = held[j] == 0; got += w[j[new]].sum(); q_ = cr & inn[i]; d = np.minimum(np.minimum(m[q_] - Y, Y + 16 * L - m[q_]), np.minimum(np.where(V < lo[0], 1e9, mz[q_] - V), np.where(V + 16 * L > hi[0], 1e9, V + 16 * L - mz[q_]))); held[j] = q + 1; wall[j] = nw; dist[j] = np.maximum(dist[j], d); drop[i[cr]] = True; s = i[~inn[i] & (abs(A[:, ax] - X) < 17) & ins(16)]; drop[s] = True; walls += 1; nw += 1
            say(f"{walls} walls {L * 16 * J.C * 10:.1f} mm wide")
        drop |= held > 0; say(f"taken out: {drop[inn].mean():.4f} of the links inside slabs ({w[inn & drop].sum() / tot:.4f} by weight), {drop[~inn].mean():.4f} of the shared patches"); os.makedirs(H, exist_ok=True); e0 = 0; s0 = ne
        for i, k in enumerate(ks):
            nk, c, e, s = J.graph(D, k); g = ~drop[e0:e0 + len(e)]; e0 += len(e); e = e[g]; t = tree(nk, e["a"], e["b"], e["k"], e["w"].astype("f8"))
            with open(f"{H}/{k}.g", "wb") as f: f.write(b"uwv1 %d %d\n" % (nk, len(e))); f.write(t.astype("i4").tobytes()); f.write(e.tobytes())
            shutil.copyfile(f"{D}/{k}.s", f"{H}/{k}.s"); shutil.copyfile(f"{D}/{k}.geo.npz", f"{H}/{k}.geo.npz"); z = dict(np.load(f"{D}/{k}.npz"))
            if i + 1 < len(ks): g = np.nonzero(z["oc"] >= 8)[0]; z["oc"] = z["oc"].copy(); z["oc"][g[drop[s0:s0 + len(g)]]] = 0; s0 += len(g)
            np.savez(f"{H}/{k}.npz", **z)
        np.savez_compressed(f"{H}/held.npz", held=held, dist=dist, wall=wall, drop=np.packbits(drop)); say("cut")
    else:
        f = AV[4]; ks = sorted(map(int, AV[5:])); E, S, at, ne = J.joined(D, ks); a, b, w = E["a"], E["b"], E["w"].astype("f8"); inn = np.arange(len(E)) < ne; Z = np.load(f"{H}/held.npz"); held, dist, wall = Z["held"], Z["dist"], Z["wall"]; drop = np.unpackbits(Z["drop"], count=len(E)) > 0; c = np.fromfile(f, "i4"); e = c[b] - c[a] - E["k"]; r = e == 0; p = inn & ~drop; q = lambda g: f"{(w[g] * r[g]).sum() / max(w[g].sum(), 1):.3f}"; out = [f"kept links right {q(p)}"]; _, l = connected_components(csr_matrix((np.ones(p.sum() + (~inn & ~drop).sum(), "i1"), (np.r_[a[p], a[~inn & ~drop]], np.r_[b[p], b[~inn & ~drop]])), (at[-1], at[-1])), False); big = np.bincount(l).argmax(); one = (l[a] == big) & (l[b] == big)
        for i, L in enumerate(WID):
            g = held == i + 1; o = g & one; ws, j = np.unique(wall[o], return_inverse=True); sh = np.bincount(j, (w * r)[o]) / np.bincount(j, w[o]); out.append(f"walls {L * 16 * J.C * 10:.1f} mm ({len(ws)}): both ends still hang on the rest {(w[o].sum() / w[g].sum()):.3f}; right {q(o)}, along the sheet {q(o & (E['k'] == 0))}, across {q(o & (E['k'] != 0))}; off by one {(w[o] * (abs(e[o]) == 1)).sum() / w[o].sum():.3f}; by wall: median {np.median(sh):.3f}, 10 % {np.quantile(sh, .1):.3f}; by distance from its end, mm: " + ", ".join(f"{u * J.C * 10:.1f}-{v * J.C * 10:.1f} {q(o & (dist >= u) & (dist < v))}" for u, v in ((0, 16), (16, 32), (32, 64), (64, 128), (128, 256), (256, 512)) if (o & (dist >= u) & (dist < v)).any()))
        open(f + "-held.txt", "w").write("\n".join(out) + "\n"); print("\n".join(out), flush=True)
