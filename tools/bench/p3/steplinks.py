"""steplinks.py J OWN.n SHEETS-wallsheet.npz MAP WALLS.npz PUBDIR OUT K0 K1 [KEY.json ANSWERS.tsv]: where our strip steps off a published sheet, did the net lose the sheet itself, or does the solve go against the net? (docs/wsm.md, "Whose step is it?")
Within 1.2 mm of each step (wallsheet.py's t = +-1; as control as many places where the strip stays): the links of the vote that go along a sheet (k = 0), between patches by where they lie from the published sheet S. RIGHT: both on S (under 2 cells). FALSE: one on S, the other a sheet off (4.5 to 9.5 cells). A step breaks right links and keeps false ones. The net's own: kept false weight over broken right weight; the solve's: the other way round. The ball's middle is the step itself: along the strip's way over the wall the first place that is over 3.3 cells off S (up to 3 mm from the wall place). Then the numbers: S's patches within 1.8 mm on the side where the strip lies on S, and beyond the step. One number on both sides: the solve has S right and the laying went over to another sheet of the same turn (two sheets laid at one turn). Two numbers: the solve steps.
OUT-steplinks.npz: rows of WALLS, right kept, right broken, false kept, false broken"""
import sys, os, json, numpy as np
from multiprocessing import Pool
from scipy.spatial import cKDTree
AV = sys.argv; JD, OWN, SH, MP, WL, PUB, OUT = AV[1:8]; K0, K1 = int(AV[8]), int(AV[9]); KEY, ANS = AV[10:12] if len(AV) > 11 else (None, None); sys.argv = ["joinslabs.py", ""]; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import joinslabs as J; import eye as Y
R = np.load(WL)["R"]; z = np.load(SH); t, S, N = z["t"], z["S"], z["names"]; X = Y.strip(MP); own = np.fromfile(OWN, "i4"); RAD = 64
g137 = np.array([str(q).endswith("g137-s137") for q in N])[np.maximum(S, 0)]; st = np.nonzero((abs(t) == 1) & ~g137)[0]; sy = np.nonzero((t == 0) & ~g137)[0]; sy = np.random.default_rng(1226).permutation(sy)[:len(st)]; ix = np.r_[st, sy]; P = np.array([X[int(R[i, 18]), int(R[i, 17])] for i in ix], "f8"); DR = np.zeros((len(ix), 3)); MV = np.zeros(len(ix)); ms = {}
for j, i in enumerate(ix):   # to the step itself
    q = str(N[S[i]]); u, v, e = int(R[i, 17]), int(R[i, 18]), np.arange(-40, 41); y, x = (np.full(81, v), np.clip(u + e, 0, X.shape[1] - 1)) if R[i, 4] == 0 else (np.clip(v + e, 0, X.shape[0] - 1), np.full(81, u)); w = np.asarray(X[y, x], "f8")
    if q not in ms: a = Y.mesh(PUB, q); ms[q] = (cKDTree(a[0]), a[1])
    d = Y.off(*ms[q], w)[0]; near0 = abs(z["dl"][i]) <= abs(z["dr"][i]); d, w = (d, w) if near0 else (d[::-1], w[::-1]); g = np.isfinite(d); c = 40
    if j < len(st) and g.sum() > 20: d = np.interp(np.arange(81), np.nonzero(g)[0], d[g]); far = np.nonzero(abs(d) > 3.3)[0]; far = far[far > 5]; c = int(far[0]) if len(far) else 40
    P[j] = w[c]; a, b = w[max(c - 12, 0)], w[min(c + 12, 80)]; DR[j] = (b - a) / max(np.linalg.norm(b - a), 1e-9); MV[j] = abs(c - 40) * .0749
P[~np.isfinite(P)] = 0; DR[~np.isfinite(DR)] = 0; mid = np.array([5972 + 308 * k + 186 for k in range(K0, K1 + 1)]); kk = abs(P[:, :1] - mid[None]).argmin(1) + K0
def slab(k):
    n = {q: os.path.getsize(f"{JD}/{q}.n") // 4 for q in range(K0, K1 + 1)}; at = sum(n[q] for q in range(K0, k)); m, _, E, _ = J.graph(JD, k); assert m == n[k]; o = own[at:at + m]; g = np.load(f"{JD}/{k}.geo.npz"); c, v = g["c"].astype("f8"), g["v"].astype("f8"); v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9); me = np.nonzero(kk == k)[0]; out = []
    if not len(me): return out
    ok = np.isfinite(c).all(1) & (g["faces"] > 0); at_ = np.nonzero(ok)[0]; T = cKDTree(c[at_]); B = [at_[b] for b in T.query_ball_point(P[me], 96)]; use = np.zeros(m, bool); [use.__setitem__(b, True) for b in B]; E = E[(E["k"] == 0)]; E = E[use[E["a"]] & use[E["b"]]]; od = np.argsort(E["a"], kind="stable"); E = E[od]; ea = E["a"]; ms = {}
    for i, b in zip(me, B):
        q = str(N[S[ix[i]]])
        if q not in ms: ms[q] = Y.mesh(PUB, q)
        p, nn = ms[q]; h = (abs(p - P[i]) < 116).all(1); p, nn = p[h], nn[h]; w = np.zeros(8); w[4:] = np.nan
        if len(p) > 50 and len(b):
            s, nj = Y.off(cKDTree(p), nn, c[b]); up = abs((nj * v[b]).sum(1)) > .7; s = np.where(up, s, np.nan); lo = np.searchsorted(ea, b); hi = np.searchsorted(ea, b, side="right"); j = np.concatenate([np.arange(x, y) for x, y in zip(lo, hi)]) if len(b) else np.zeros(0, int); pos = dict(zip(b.tolist(), s.tolist())); e = E[j]; sa = np.array([pos.get(x, np.nan) for x in e["a"].tolist()]); sb = np.array([pos.get(x, np.nan) for x in e["b"].tolist()]); W = e["w"].astype("f8"); kp = o[e["a"]] == o[e["b"]]; r = (abs(sa) < 2) & (abs(sb) < 2); f = ((abs(sa) < 2) & (abs(sb) >= 4.5) & (abs(sb) <= 9.5)) | ((abs(sb) < 2) & (abs(sa) >= 4.5) & (abs(sa) <= 9.5)); cl = (np.linalg.norm(c[e["a"]] - P[i], axis=1) < RAD) & (np.linalg.norm(c[e["b"]] - P[i], axis=1) < RAD); r &= cl; f &= cl; w[:4] = [W[r & kp].sum(), W[r & ~kp].sum(), W[f & kp].sum(), W[f & ~kp].sum()]; sd = (c[b] - P[i]) @ DR[i]; on = abs(s) < 2; nxt = (abs(s) >= 4.5) & (abs(s) <= 9.5) & (np.sign(s) == (t[ix[i]] if abs(t[ix[i]]) == 1 else 1)); mo = lambda h: (lambda u: (u[0][u[1].argmax()], u[1].max() / u[1].sum()))(np.unique(o[b[h]], return_counts=True)) if h.sum() >= 5 else (np.nan, 0); n0, n1, n2 = mo(on & (sd < -10)), mo(on & (sd > 10)), mo(nxt & (sd > 10)); w[4:] = [n1[0] - n0[0], n2[0] - n0[0], n0[1], n1[1]]
        out.append((i, w))
    return out
if __name__ == "__main__":
    W = np.zeros((len(ix), 8)); print(f"steps lie {np.median(MV[:len(st)]):.1f} mm from the wall place (nine tenths within {np.quantile(MV[:len(st)], .9):.1f})")
    with Pool(3) as p:
        for q in p.imap_unordered(slab, range(K0, K1 + 1)):
            for i, w in q: W[i] = w
    np.savez_compressed(OUT + "-steplinks.npz", rows=ix, W=W); s = np.arange(len(ix)) < len(st); rng = np.random.default_rng(0)
    def say(nm, m):
        w = W[m]; a, b = w[:, 2], w[:, 1]; k = a + b > 0; print(f"{nm}: {m.sum()} places; right links kept {np.median(w[:, 0]):.0f}, broken {np.median(b):.0f}; false kept {np.median(a):.0f}, broken {np.median(w[:, 3]):.0f} (weights, medians); no such link {np.mean(~k):.2f}; the net's own {np.sum(a > b)}, the solve's {np.sum(b > a)}; share of the net's {np.mean(a[k] > b[k]) if k.any() else np.nan:.2f}; all weights together: right broken {b.sum():.0f}, false kept {a.sum():.0f}"); n = np.isfinite(w[:, 4]) & np.isfinite(w[:, 5]); q = w[n]; print(f"   numbers known {n.sum()}: S has one number on both sides {np.mean(q[:, 4] == 0):.2f}; beyond the step the sheet our strip went to has S's old number {np.mean(q[:, 5] == 0):.2f}; both (two sheets at one turn) {np.mean((q[:, 4] == 0) & (q[:, 5] == 0)):.2f}; S steps and the other takes its place {np.mean((q[:, 4] != 0) & (q[:, 5] == 0)):.2f}")
    say("steps off a sheet", s); say("stays on it", ~s); lo = R[ix, 2]; pc = {}
    if KEY:
        K = json.load(open(KEY)); A = {l.split("\t")[0]: l.split("\t")[1:] for l in open(ANS).read().split("\n") if l}; row = {(int(R[i, 17]), int(R[i, 18])): n for n, i in enumerate(ix) if n < len(st)}; cl = {}
        for q, a in A.items():
            j = row.get((K[q]["u"], K[q]["v"]))
            if j is not None and a[0] in "AB" and a[0] != K[q]["ours"]: cl.setdefault(a[1], []).append((q, j))
        for w, l in cl.items(): m = np.zeros(len(ix), bool); m[[j for _, j in l]] = True; say(f"by eye ours, '{w}'", m); print("   " + "; ".join(f"{q} {W[j, 1]:.0f}/{W[j, 2]:.0f} {W[j, 4]:+.0f} {W[j, 5]:+.0f}" for q, j in l) + "  (right broken / false kept, S's number beyond the step less before it, the other sheet's less S's before it)")
