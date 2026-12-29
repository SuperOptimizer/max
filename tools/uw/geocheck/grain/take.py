# (needs SCANLIB=scan.so, and samp.so beside it: cc -O3 -shared -fPIC samp.c -o samp.so; JDIR: a kept solve's packs, SCANDIR: a folder with the strip's strip.json)
# take.py JDIR SCANDIR OUT.npz sound M [SEED] | lines M REG..     profiles of the grain's direction across laid turns; surfaces from the solve's own patches, 2.8 x 2.8 mm a place
import sys, os, json, ctypes, numpy as np, warnings; warnings.simplefilter("ignore"); HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE)); import slips as Q, geocheck as gc
from concurrent.futures import ThreadPoolExecutor; from scipy.spatial import cKDTree; from scipy import ndimage as nd; from scipy.sparse import csr_matrix; from scipy.sparse.csgraph import connected_components, minimum_spanning_tree, breadth_first_order
J, SD, OUT, mode = sys.argv[1:5]; L = ctypes.CDLL(HERE + "/samp.so"); SC = gc.Scan(json.load(open(SD + "/strip.json"))["scan"], gc.lib()); HW = 150; GR = np.arange(-HW + 2, HW, 8.) ; NT = int(os.environ.get("NT", 6)); KM = 3
def load(s, S={}):
    [S.pop(k) for k in list(S) if k < s]; get = lambda k: S.setdefault(k, Q.slab(J, k)); A, B = get(s), get(s + 1); n = A["n"]; cat = lambda x, y: np.concatenate([x, y]); e, f = A["e"], B["e"]; a, b, k, w = cat(e["a"], f["a"] + n), cat(e["b"], f["b"] + n), cat(e["k"], f["k"]), cat(e["w"], f["w"])
    if A["sh"] is not None: oa, ob, ok, oc = A["sh"]; g = (oc >= 8) & A["ok"][np.minimum(oa, n - 1)] & B["ok"][np.minimum(ob, B["n"] - 1)]; a, b, k, w = cat(a, oa[g]), cat(b, ob[g] + n), cat(k, ok[g]), cat(w, oc[g])
    N1 = cat(A["num"][s], A["num"][s + 1]); N2 = cat(B["num"][s], B["num"][s + 1]); c, ar, ok = cat(A["c"], B["c"]) * 2. + .5, cat(A["area"], B["area"]).astype("f8"), cat(A["ok"], B["ok"]); d = N2 - N1; v, i = np.unique(d[ok], return_inverse=True); m = v[np.bincount(i, ar[ok]).argmax()]; return dict(n=n, a=a, b=b, k=k, w=w, N1=N1, N2=N2 - m, c=c, ar=ar, ok=ok, d=d - m)
def regions(D):
    a, b, k, w, d, ok, ar = (D[x] for x in ("a", "b", "k", "w", "d", "ok", "ar")); M = len(d); same = d[a] == d[b]; nr, R = connected_components(csr_matrix((np.ones(same.sum(), "u1"), (a[same], b[same])), (M, M)), False); area = np.bincount(R, ar * ok, nr); dr = np.zeros(nr, "i8"); dr[R] = d; x = ~same; p, q = R[a[x]], R[b[x]]; lo, hi = np.minimum(p, q), np.maximum(p, q); u, i = np.unique(lo.astype("i8") * nr + hi, return_inverse=True); W = np.bincount(i, w[x].astype("f8")); root = int(np.where(dr == 0, area, 0).argmax()); tr = minimum_spanning_tree(csr_matrix((1 / (W + 1e-9), ((u // nr).astype(int), (u % nr).astype(int))), (nr, nr))); return R, area, dr, breadth_first_order(tr + tr.T, root, False)[1]
def surface(uv, h):   # moving straight-line fits of the patches' middles on the grid; nan where fewer than 4 lie within 34 voxels
    gu, gv = np.meshgrid(GR, GR); d2 = (gu.ravel()[:, None] - uv[:, 0]) ** 2 + (gv.ravel()[:, None] - uv[:, 1]) ** 2; w = np.exp(-d2 / (2 * 14. ** 2)) * (d2 < 42 ** 2); A = np.stack([np.ones(len(uv)), uv[:, 0], uv[:, 1]], 1); X = np.stack([np.ones(gu.size), gu.ravel(), gv.ravel()], 1); M = np.einsum("nk,ki,kj->nij", w, A, A) + np.eye(3) * 1e-3 * np.array([1e-3, 30, 30]); r = np.linalg.solve(M, np.einsum("nk,ki,k->ni", w, A, h)[..., None])[..., 0]; o = (r * X).sum(1); o[(d2 < 34 ** 2).sum(1) < 4] = np.nan; return o.reshape(gu.shape)
def shape(P):   # frame, heights of the turns over it
    ce = P["at"]; s = [c[np.linalg.norm(c - ce, axis=1) < 240] for c in P["cells"]]
    if len(s[0]) < 25: return None
    near = s[0][np.linalg.norm(s[0] - ce, axis=1) < 150]
    if len(near) < 15: return None
    o = near.mean(0); n = np.linalg.svd(near - o, full_matrices=False)[2][2]; n = n if len(s) < 2 or not len(s[1]) or ((s[1] - o) @ n).mean() > 0 else -n; v = np.array([1., 0, 0]) - n * n[0]
    if np.linalg.norm(v) < .5: return None
    v /= np.linalg.norm(v); u = np.cross(n, v); H = [surface(np.stack([(c - ce) @ u, (c - ce) @ v], 1), (c - ce) @ n) if len(c) >= 12 else np.full((len(GR),) * 2, np.nan) for c in s]; P.update(u=u, v=v, n=n, H=H); return P
PX = (np.arange(-HW, HW) + .5); PU, PV = np.meshgrid(PX, PX); GI = [(PV.ravel() - GR[0]) / 8, (PU.ravel() - GR[0]) / 8]
def fine(h): b = np.isnan(h); q = nd.map_coordinates(np.where(b, 0, h), GI, order=1, mode="nearest"); return q, nd.map_coordinates(b.astype(float), GI, order=1, mode="nearest") < 1e-6
def profile(P, C):
    h0, m0 = fine(P["H"][0]); out = {}; p0 = P["at"] + PU.ravel()[:, None] * P["u"] + PV.ravel()[:, None] * P["v"]
    for k in range(1, len(P["H"])):
        h, m = fine(P["H"][k]); g = h - h0; m = m & m0
        if m.sum() < .3 * m.size: continue
        D = float(np.median(g[m])); m &= (g > .5 * D) & (g < 1.7 * D)
        if D < 3 or D > 90 or m.sum() < .3 * m.size: continue
        xs = np.arange(-8, round(D) + 9, dtype=float); f = xs / D; ends = np.stack([p0[m] + P["n"] * (h0 + e * g)[m][:, None] for e in (f[0], f[-1])]); lo = np.floor(ends.min((0, 1))).astype(int) - 1; hi = np.ceil(ends.max((0, 1))).astype(int) + 2; B = np.zeros(hi - lo, "u1")
        for c in np.ndindex(*((hi - 1) // 128 - lo // 128 + 1)):
            c = np.array(c) + lo // 128; q = C.get(tuple(int(i) for i in c))
            if q is not None: a, e = np.maximum(c * 128, lo), np.minimum(c * 128 + 128, hi); B[tuple(slice(*i) for i in zip(a - lo, e - lo))] = q[tuple(slice(*i) for i in zip(a - c * 128, e - c * 128))]
        A = np.zeros((len(xs), m.size), "f4"); v = ctypes.c_void_p; ptr = lambda z: z.ctypes.data_as(v); sh = np.array(B.shape, "i8"); lo_ = lo.astype(float); mm = m.astype("u1"); hh, gg, nn = h0.astype(float), g.astype(float), P["n"].astype(float); p_ = np.ascontiguousarray(p0, float); L.samp(ptr(B), ptr(sh), ptr(lo_), ptr(p_), ptr(nn), ptr(hh), ptr(gg), ptr(mm), ctypes.c_int64(m.size), ptr(f), ctypes.c_int64(len(f)), ptr(A)); A = A.reshape(-1, 2 * HW, 2 * HW); mf = m.reshape(2 * HW, 2 * HW).astype("f4"); w8 = np.maximum(nd.gaussian_filter(mf, 8), .05); ok = nd.binary_erosion(mf > 0, iterations=3); n_ = ok.reshape(5, 60, 5, 60).sum((1, 3)); E = np.zeros((len(xs), 3, 5, 5), "f4")
        for i, a in enumerate(A): z = nd.gaussian_filter((a - nd.gaussian_filter(a, 8) / w8) * mf, .7); ev = np.zeros_like(z); eu = np.zeros_like(z); ev[:-1] = np.diff(z, axis=0) ** 2; eu[:, :-1] = np.diff(z, axis=1) ** 2; E[i] = [(y * ok).reshape(5, 60, 5, 60).sum((1, 3)) for y in (ev, eu, a)]
        out[k] = dict(D=D, E=E, n=n_, spread=np.quantile(g[m] / D, (.1, .9)))
    return out
def chunks(P):   # which chunks of the scan a place wants
    h = np.concatenate([x[~np.isnan(x)] for x in P["H"]]); r = [P["at"] + u * P["u"] + v * P["v"] + n * P["n"] for u in np.arange(-150, 151, 50) for v in np.arange(-150, 151, 50) for n in np.arange(h.min() - 14, h.max() + 15, 25)]; return {tuple(int(i) for i in c) for c in np.unique(np.floor(np.array(r)).astype(int) // 128, axis=0)}
todo = []
if mode == "sound":
    M = int(sys.argv[5]); rng = np.random.default_rng(int((sys.argv[6:] + [1])[0])); ks = sorted(int(f.split(".")[0]) for f in os.listdir(J) if f.endswith(".tar.zst")); per = -(-M // (len(ks) - 1))
    for s in ks[:-1]:
        D = load(s); bad = D["ok"] & (D["d"] != 0); tb = cKDTree(D["c"][bad]) if bad.any() else None; good = np.flatnonzero(D["ok"] & (D["d"] == 0) & (D["ar"] > 0)); pk = rng.choice(good, min(40 * per, len(good)), False, D["ar"][good] / D["ar"][good].sum())
        br = np.flatnonzero(D["N1"][D["b"]] - D["N1"][D["a"]] != D["k"]); tk = cKDTree(D["c"][D["a"][br]]) if len(br) else None; pk = pk[(tb.query(D["c"][pk])[0] > 210) if tb is not None else slice(None)]; n = 0; tr = cKDTree(D["c"][D["ok"]]); io = np.flatnonzero(D["ok"])
        for j in pk:
            if n >= per: break
            i = io[tr.query_ball_point(D["c"][j], 250)]; N = D["N1"][i]; cl = [D["c"][i[N == D["N1"][j] + k]] for k in range(KM + 1)]; far = len(tk.query_ball_point(D["c"][j], 150)) if tk is not None else 0; P = shape(dict(at=D["c"][j], cells=cl, meta=(s, -1, 9, 0, 0, D["N1"][j], far)))
            if P is not None and np.isfinite(P["H"][1]).mean() > .4: P.pop("cells"); todo.append(P); n += 1
        print("slabs", s, n, "sound places", flush=True)
else:
    M = int(sys.argv[5]); rng = np.random.default_rng(11); want = {}; [want.setdefault(int(r.split(":")[0]), []).append(int(r.split(":")[1])) for r in sys.argv[6:]]
    for s in sorted(want):
        D = load(s); R, area, dr, par = regions(D); a, b, k = D["a"], D["b"], D["k"]; x = np.flatnonzero((D["d"][a] != D["d"][b]) & (abs(k) == 1)); p, q = R[a[x]], R[b[x]]; tr = cKDTree(D["c"][D["ok"]]); io = np.flatnonzero(D["ok"])
        for r in want[s]:
            g = x[(np.minimum(p, q) == min(r, par[r])) & (np.maximum(p, q) == max(r, par[r]))]; s1, s2 = D["N1"][b[g]] - D["N1"][a[g]], D["N2"][b[g]] - D["N2"][a[g]]
            for wh, (own, oth) in enumerate(((s1, s2), (s2, s1))):   # broken by own, kept by oth
                h = np.flatnonzero((own != k[g]) & (oth == k[g])); _, i = np.unique(np.floor(D["c"][a[g[h]]] / 200).astype(int), axis=0, return_index=True); h = rng.permutation(h)[:0] if not len(h) else h[rng.permutation(np.arange(len(h)))]; _, i = np.unique(np.floor(D["c"][a[g[h]]] / 200).astype(int), axis=0, return_index=True); h = h[rng.permutation(i)]; n = 0; N_ = D["N2"] if wh == 0 else D["N1"]
                for y in h:
                    if n >= M: break
                    e = g[y]; j, l = (a[e], b[e]) if k[e] > 0 else (b[e], a[e]); i = io[tr.query_ball_point(D["c"][j], 250)]; N = N_[i]; cl = [D["c"][i[N == N_[j] + z]] for z in (0, 1)]; P = shape(dict(at=(D["c"][j] + D["c"][l]) / 2, cells=cl, meta=(s, r, wh, int(own[y] * k[e]), int(R[j] == r), N_[j], 0)))
                    if P is not None and np.isfinite(P["H"][1]).mean() > .3: P.pop("cells"); todo.append(P); n += 1
                print("slabs", s, "region", r, "line broken by", "ab"[wh], len(h), "squares,", n, "places", flush=True)
todo.sort(key=lambda P: P["at"][0]); res = [None] * len(todo); print(len(todo), "places", flush=True)
with ThreadPoolExecutor(8) as ex, ThreadPoolExecutor(NT) as work:
    for t in range(0, len(todo), 24):
        T = todo[t:t + 24]; W = [chunks(P) for P in T]; need = {}; [need.setdefault(c[0], set()).add(c[1:]) for w in W for c in w if min(c) >= 0]; C = {}
        for z, yx in need.items(): C.update({tuple(int(i) for i in k): v.reshape(128, 128, 128) for k, v in SC.layer(z, yx, ex).items()})
        for i, o in enumerate(work.map(lambda P: profile(P, C), T)): res[t + i] = o
        print(f"{t + len(T)} {SC.got / 1e9:.2f} GB", flush=True) if t % 120 == 0 else 0
rows = [(i, k, o) for i, r in enumerate(res) for k, o in (r or {}).items()]; nx = max(len(o["E"]) for _, _, o in rows); E = np.full((len(rows), nx, 3, 5, 5), np.nan, "f4"); [E.__setitem__((r, slice(0, len(o["E"]))), o["E"]) for r, (_, _, o) in enumerate(rows)]
np.savez(OUT, E=E, n=np.array([o["n"] for *_, o in rows]), D=np.array([o["D"] for *_, o in rows]), spread=np.array([o["spread"] for *_, o in rows]), place=np.array([i for i, *_ in rows]), k=np.array([k for _, k, _ in rows]), meta=np.array([P["meta"] for P in todo], "f8"), at=np.array([P["at"] for P in todo]), up=np.array([P["n"] for P in todo])); print("TAKEN", len(rows), "profiles of", len(todo), f"places, {SC.got / 1e9:.2f} GB", flush=True)
