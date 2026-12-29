"""faults.py J OWN.n OUT K0 K1 [NP]: the faults of the vote (closed ways over three or four patches whose steps do not add up) and the walls the solve lays between them (docs/wsm.md, "Where is the turn lost?")
OUT-faults.npz: loops (fault loops: nodes l, their sum s, kind), broken links (a, b, k, w, r, wall, along, end: 4 states up, down, in, out: 0 no loop, 1 goes on, 2 only faults), along: the walls of links along a sheet alone"""
import sys, os, time, numpy as np
from multiprocessing import Pool
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
AV = sys.argv; JD, OWN, OUT, K0, K1 = AV[1], AV[2], AV[3], int(AV[4]), int(AV[5]); NP = int(AV[6]) if len(AV) > 6 else 16; sys.argv = ["joinslabs.py", ""]; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import joinslabs as J; say = J.say
WA, WX, WS = float(os.environ.get("WA", 10)), float(os.environ.get("WX", 3)), float(os.environ.get("WS", 8))
def load():
    A = []; at = [0]; X = []; V = []
    for k in range(K0, K1 + 1):
        n, _, e, _ = J.graph(JD, k); a, b, s, w = e["a"], e["b"], e["k"], e["w"]; g = (a != b) & (w >= np.where(s == 0, WA, WX)); f = a > b; A.append((np.where(f, b, a)[g].astype("i8") + at[-1], np.where(f, a, b)[g].astype("i8") + at[-1], np.where(f, -s, s)[g].astype("i1"), w[g])); z = np.load(f"{JD}/{k}.geo.npz"); c = np.full((n, 3), np.nan, "f4"); v = np.zeros((n, 3), "f4"); m = min(n, len(z["c"])); c[:m] = z["c"][:m]; v[:m] = z["v"][:m]; X.append(c); V.append(v); at.append(at[-1] + n)
    for i, k in enumerate(range(K0, K1)): z = np.load(f"{JD}/{k}.npz"); g = z["oc"] >= WS; A.append((z["oa"][g].astype("i8") + at[i], z["ob"][g].astype("i8") + at[i + 1], z["ok"][g].astype("i1"), z["oc"][g].astype("f4")))
    a, b, s, w = (np.concatenate(q) for q in zip(*A)); n = at[-1]; o = np.lexsort((-w, a * n + b)); a, b, s, w = a[o], b[o], s[o], w[o]; g = np.r_[True, (a[1:] != a[:-1]) | (b[1:] != b[:-1])]; return n, np.array(at), a[g], b[g], s[g], w[g], np.concatenate(X), np.concatenate(V)
def step(x, y):   # the step from x to y over a solid link, 99: none
    q = x * n + y; i = np.minimum(np.searchsorted(KEY, q), len(KEY) - 1); return np.where(KEY[i] == q, ST[i], 99).astype("i4"), i
def near(x, own):   # all neighbours of x[i]: index i and the place in KEY
    d = PT[x + 1] - PT[x]; i = np.repeat(np.arange(len(x)), d); j = np.arange(d.sum()) - np.repeat(np.cumsum(d) - d, d) + PT[x][i]; return i, j
def side(e, p, q, B):   # is the rest of the loop (p, q) above 0, below 1, inward 2, outward 3 of link e, or beside it 4
    a, b = B[0][e], B[1][e]; m = (XC[a] + XC[b]) / 2; r = np.where(np.isfinite(XC[q]).all(1)[:, None], (XC[p] + XC[q]) / 2, XC[p]) - m; v = VC[a] + VC[b]; v = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-6); h = (r * v).sum(1); z = r[:, 0] - h * v[:, 0]; o = np.where(abs(z) > abs(h), np.where(z > 0, 0, 1), np.where(h < 0, 2, 3)); return np.where(np.maximum(abs(z), abs(h)) < 2, 4, o)
def work(c, B=None):
    B = globals()["B"] if B is None else B; e = np.arange(c, min(c + 20000, len(B[0]))); a, b, k = B[0][e], B[1][e], B[2][e].astype("i4"); L, P = [], []; E = np.zeros((len(e), 5, 2), bool)
    def put(i, x, y, s, t):   # loops b -> x -> y -> a (triangle: x = y)
        ok = s != 0; q = side(e[i], x, y, B); np.logical_or.at(E, (i, q, ok.astype(int)), True); L.append(np.c_[a[i], b[i], x, np.where(x == y, -1, y), s, t][ok])
    i, j = near(b, None); x = NB[j]; g = x != a[i]; i, j, x = i[g], j[g], x[g]; s, h = step(x, a[i]); g = s < 99; put(i[g], x[g], x[g], k[i[g]] + ST[j[g]] + s[g], (ST[j[g]] == 0).astype(int) + (s[g] == 0) + (k[i[g]] == 0)); P.append((np.minimum(e[i[g]], 1 << 40), j[g], h[g]))
    u, jj = near(x, None); y = NB[jj]; g = (y != b[i[u]]) & (y != a[i[u]]); u, jj, y = u[g], jj[g], y[g]; s, h = step(y, a[i[u]]); g = s < 99; u, jj, y, s, h = u[g], jj[g], y[g], s[g], h[g]; put(i[u], x[u], y, k[i[u]] + ST[j[u]] + ST[jj] + s, 10 + (ST[j[u]] == 0).astype(int) + (ST[jj] == 0) + (s == 0) + (k[i[u]] == 0)); P.append((e[i[u]], j[u], h)); P.append((e[i[u]], jj, h))
    pr = [np.c_[np.r_[p[0], p[0]], np.r_[BI[p[1]], BI[p[2]]]] for p in P]; pr = np.concatenate(pr); pr = pr[(pr[:, 1] >= 0) & (pr[:, 0] != pr[:, 1])]; return e, E, np.concatenate(L) if L else np.zeros((0, 6), int), np.unique(pr, axis=0)
if __name__ == "__main__":
    n, at, a, b, s, w, XC, VC = load(); o = np.fromfile(OWN, "i4").astype("i8"); assert len(o) == n; r = o[b] - o[a] - s; br = r != 0; al = s == 0; say(f"{n} patches, {len(a)} solid links of weight {w.sum():.0f}; broken: along {br[al].sum()} of {al.sum()} ({w[al & br].sum() / w[al].sum():.4f} of the weight), across {br[~al].sum()} of {(~al).sum()} ({w[~al & br].sum() / w[~al].sum():.4f}); steps of more than one turn {np.mean(abs(r[br]) > 1):.3f}")
    F, G = np.r_[a, b], np.r_[b, a]; S = np.r_[s, -s]; I = np.r_[np.arange(len(a)), np.arange(len(a))]; q = np.argsort(F * n + G); KEY = (F * n + G)[q]; ST = S[q].astype("i4"); NB = G[q]; PT = np.r_[0, np.cumsum(np.bincount(F, minlength=n))]; id_ = np.full(len(a), -1, "i8"); id_[br] = np.arange(br.sum()); BI = id_[I[q]]; B = (a[br], b[br], s[br], w[br], r[br]); del F, G, S, I, q
    with Pool(NP) as p: R = p.map(work, range(0, len(B[0]), 20000), 1)
    E = np.concatenate([x[1] for x in R]); L = np.concatenate([x[2] for x in R]); P = np.concatenate([x[3] for x in R]); N = len(B[0]); nw, wl = connected_components(coo_matrix((np.ones(len(P), "i1"), (P[:, 0], P[:, 1])), (N, N)), False); al = B[2] == 0; g = al[P[:, 0]] & al[P[:, 1]]; _, w2 = connected_components(coo_matrix((np.ones(g.sum(), "i1"), (P[g, 0], P[g, 1])), (N, N)), False); w2[~al] = -1; say(f"{N} broken links in {nw} walls; those along a sheet alone, joined where two lie on one loop: {len(np.unique(w2[al]))}")
    v = np.nonzero((s == 0) & ~br)[0]; v = v[np.random.default_rng(0).permutation(len(v))[:20000]]; c = work(0, (a[v], b[v], s[v], w[v], r[v]))[1]; say(f"control, 20,000 sound links along a sheet: no loop above {1 - c[:, 0].any(1).mean():.3f}, below {1 - c[:, 1].any(1).mean():.3f}, inward {1 - c[:, 2].any(1).mean():.3f}, outward {1 - c[:, 3].any(1).mean():.3f}; only faults {np.round((~c[:, :4, 0] & c[:, :4, 1]).mean(0), 4)}")
    end = np.where(E[:, :4, 0], 1, np.where(E[:, :4, 1], 2, 0)).astype("i1"); m = np.sort(np.where(L[:, :4] < 0, 1 << 40, L[:, :4]), axis=1); _, u = np.unique(m, axis=0, return_index=True); L = L[u]; kind = np.where(L[:, 5] == 2, 1, np.where((L[:, 5] == 13), 2, 3))
    np.savez_compressed(OUT + "-faults.npz", loops=L[:, :4], s=L[:, 4], kind=kind, a=B[0], b=B[1], k=B[2], w=B[3], r=B[4], wall=wl, along=w2, end=end, at=at, slabs=np.arange(K0, K1 + 1)); say(f"{len(L)} fault loops; by links along the sheet in triangles 0-2 {np.bincount(L[L[:, 5] < 10, 5], minlength=4).tolist()}, in squares {np.bincount(L[L[:, 5] >= 10, 5] - 10, minlength=5).tolist()}; sums {dict(zip(*[x.tolist() for x in np.unique(L[:, 4], return_counts=True)]))}"); say("done")
