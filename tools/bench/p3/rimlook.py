"""rimlook.py draw J FAULTS.npz OUT | show OUT RAWDIR [NAME..] | open OUT ANSWERS.tsv: what the CT shows where walls end and in their middle, without knowing which is which (docs/wsm.md, "Where is the turn lost?")
draw: 30 walls by lot, no two places within 5 mm; of each one place at its rim (a fault loop at its end) and one in its middle (1 mm and more from any such end); 6 of the 60 once more, turned round; OUT/key.json (closed until the answers are written), OUT/order.txt
show: two cuts through a place, 4 mm x 1.5 mm at 5 um, across the sheets: along the sheet lying, and upright; the place is where the ticks meet
open: the answers beside the key"""
import sys, os, json, numpy as np
AV = sys.argv; SEED = 1228
def draw(JD, F, OUT):
    from scipy.spatial import cKDTree
    z = np.load(F); at, ks = z["at"], z["slabs"]; n = at[-1]; X = np.full((n, 3), np.nan, "f4"); V = np.zeros((n, 3), "f4"); PP = np.zeros(n)
    for i, k in enumerate(ks): g = np.load(f"{JD}/{k}.geo.npz"); X[at[i]:at[i] + len(g["c"])] = g["c"]; V[at[i]:at[i] + len(g["c"])] = g["v"]; PP[at[i]:at[i] + len(g["c"])] = g["pap"] / np.maximum(g["faces"], 1)
    al = z["k"] == 0; a, b, w, W, en = (z[q][al] for q in ("a", "b", "w", "along", "end")); _, W = np.unique(W, return_inverse=True); S = np.bincount(W, w); m = (X[a] + X[b]) / 2; ok = np.isfinite(m).all(1) & (w >= 30) & (PP[a] > .5) & (PP[b] > .5); rim = ok & (en == 2).any(1); mid = ok & ~(en == 2).any(1) & ((en == 1).sum(1) >= 3); T = cKDTree(m[np.isfinite(m).all(1) & (en == 2).any(1)]); L = z["loops"]; P = np.where(L < 0, L[:, :1], L); C = X[P].mean(1); g = np.isfinite(C).all(1) & (PP[P] > .5).all(1); C = C[g]; TL = cKDTree(C); rng = np.random.default_rng(SEED); got = []; lo, hi = (np.nanmin(X[:, 0]) + 110, np.nanmax(X[:, 0]) - 110)
    for lim, n_ in (((10000, 1e18), 15), ((1000, 10000), 30)):
        for q in rng.permutation(np.nonzero((S >= lim[0]) & (S < lim[1]))[0]):
            if len(got) >= 2 * n_: break
            i = np.nonzero(W == q)[0]; far = lambda p: all(np.linalg.norm(np.array(r["p"]) - p) > 267 for r in got if r["wall"] != q) and lo < p[0] < hi; r = [j for j in rng.permutation(i[rim[i]])[:50] if far(m[j])]; c = i[mid[i]]; c = c[T.query(m[c])[0] > 53] if len(c) else c; c = [j for j in rng.permutation(c)[:50] if far(m[j])]
            if not r or not c: continue
            for kind, j in (("rim", r[0]), ("middle", c[0])): v = V[a[j]] / np.linalg.norm(V[a[j]]) + V[b[j]] / np.linalg.norm(V[b[j]]); d, f = TL.query(m[j]); p = C[f] if kind == "rim" and d < 20 else m[j]; got.append(dict(kind=kind, wall=int(q), weight=float(S[q]), p=np.asarray(p, float).tolist(), v=v.astype(float).tolist(), end=en[j].tolist(), flip=0))
    o = rng.permutation(len(got)); K = {}; l = [dict(got[j], flip=int(rng.integers(2)), id=int(j)) for j in o]
    for j in rng.choice(len(l), 6, replace=False): l.append(dict(l[j], flip=1 - l[j]["flip"], again=1))
    K = {f"r{i:02d}": q for i, q in enumerate(l)}; os.makedirs(OUT, exist_ok=True); json.dump(K, open(OUT + "/key.json", "w"), indent=0); open(OUT + "/order.txt", "w").write("\n".join(K) + "\n"); print(len(got) // 2, "walls,", len(K), "pictures")
def show(OUT, RAW, *names):
    from PIL import Image, ImageDraw; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from eye import ct
    K = json.load(open(OUT + "/key.json"))
    for nm in names or list(K):
        q = K[nm]; p, v = np.array(q["p"]), np.array(q["v"]); u = np.array([1., 0, 0]); h = v - v[0] * u; h /= np.linalg.norm(h); t = np.cross(u, h) * (-1 if q["flip"] else 1); A = np.arange(-107, 107.1, .27); D = np.arange(-40, 40.1, .27)[::-1]; O = []
        up = u - (u @ (v / np.linalg.norm(v))) * v / np.linalg.norm(v); up /= np.linalg.norm(up); nv = v / np.linalg.norm(v)
        for s, n, o in ((t, h, u), (up * (-1 if q["flip"] else 1), nv, t)): I = ct(p + A[None, :, None, None] * s + D[:, None, None, None] * n + np.arange(-6, 6.1, 3)[None, None, :, None] * o, RAW).mean(2); lo, hi = np.percentile(I, [1, 99.5]); J = np.repeat(np.clip((I - lo) / (hi - lo) * 255, 0, 255).astype("u1")[..., None], 3, 2); H, W = J.shape[:2]; J[H // 2, :12] = J[H // 2, -12:] = J[:12, W // 2] = J[-12:, W // 2] = (255, 220, 0); O += [J, np.full((8, W, 3), 90, "u1")]
        f = Image.fromarray(np.concatenate(O[:-1])); f = f.resize((f.width * 3 // 2, f.height * 3 // 2), Image.LANCZOS); d = ImageDraw.Draw(f); d.text((6, 4), nm + " lying", fill=(255, 255, 255)); d.text((6, f.height // 2 + 10), "upright", fill=(255, 255, 255)); f.save(f"{OUT}/{nm}.png"); print(nm, f.size, flush=True)
def open_(OUT, ANS):
    K = json.load(open(OUT + "/key.json")); A = {f[0]: f[1] for f in (l.split("\t") for l in open(ANS).read().split("\n")) if len(f) > 1}; C = {}; prs = {}
    for n, q in K.items():
        if q.get("again"): o = [m for m, r in K.items() if r["id"] == q["id"] and not r.get("again")][0]; print("again:", n, A[n], "|", o, A[o]); continue
        C.setdefault(q["kind"], []).append(A[n]); prs.setdefault(q["wall"], {})[q["kind"]] = A[n]; print(n, q["kind"], A[n], round(q["weight"]), np.round(np.array(q["p"]) * .018724, 1), q["end"], sep="\t")
    for k, v in C.items(): print(k, len(v), {c: v.count(c) for c in sorted(set(v))})
    from math import comb; y = lambda c: c in ("pressed", "split"); a, b = (sum(map(y, C[k])) for k in ("rim", "middle")); n = len(C["rim"]); pv = sum(comb(n, i) * comb(n, a + b - i) for i in range(a, min(n, a + b) + 1) if a + b - i <= n) / comb(2 * n, a + b); print(f"pressed or split: rim {a} of {n}, middle {b} of {n}; by chance this much or more {pv:.4f}; walls where only the rim has it {sum(y(p['rim']) and not y(p['middle']) for p in prs.values())}, only the middle {sum(y(p['middle']) and not y(p['rim']) for p in prs.values())}")
if __name__ == "__main__": {"draw": draw, "show": show, "open": open_}[AV[1]](*AV[2:])
