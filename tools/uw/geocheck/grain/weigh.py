# weigh.py test SOUND.npz | read SOUND.npz LINES.npz OUT.tsv : 0, 1, 2 (3) sheets between two laid turns: the mean course of the grain's direction and of the grey between them, learnt on sound ground from pairs 0 (the two halves of one sheet), 1, 2, 3 turns apart, one spread for all; places are summed
import sys, numpy as np
U = np.arange(0, 1.001, .1)
def curve(E, n, D, x0=0., x1=None):   # demeaned course of (direction, grey / 40) at 11 points between x0 and x1
    o = n > 700; e = E[:int(round(D)) + 17]; a, b = e[:, 0][:, o].sum(1), e[:, 1][:, o].sum(1); s = (a - b) / np.maximum(a + b, 1e-9); g = e[:, 2][:, o].sum(1) / n[o].sum() / 40; x = np.arange(len(s)) - 8.; q = x0 + U * ((D if x1 is None else x1) - x0); s, g = np.interp(q, x, s), np.interp(q, x, g); return np.r_[s - s.mean(), g - g.mean()], float(s.mean())
def fold(Z): z = Z["at"][:, 0]; return np.searchsorted(np.quantile(z, (.2, .4, .6, .8)), z)
def sound(Z):   # vectors, sheets between, way, fifth of the height, half
    if "sound" in Z: return Z["sound"].astype("f8"), Z["sheets"], Z["way"], Z["fifth"], Z["half"]   # curves0125.npz: the same, kept small
    V, C, W, F, H = [], [], [], [], []; fo = fold(Z)
    for i in range(len(Z["D"])):
        n, D, k = Z["n"][i], float(Z["D"][i]), int(Z["k"][i])
        if (n > 700).sum() < 8: continue
        V.append(curve(Z["E"][i], n, D)[0]); C.append(k); W.append(D); F.append(fo[Z["place"][i]]); H.append(0)
        if k == 1 and D >= 9:
            for h, (a, b) in enumerate(((0, D / 2), (D / 2, D))): V.append(curve(Z["E"][i], n, D, a, b)[0]); C.append(0); W.append(D / 2); F.append(F[-1]); H.append(h + 1)
    return tuple(map(np.array, (V, C, W, F, H)))
def slabs(Z): P = [i for i in range(len(Z["D"])) if (Z["n"][i] > 700).sum() >= 8]; s = Z["meta"][Z["place"][P], 0]; return np.concatenate([[s[j]] * (3 if Z["k"][i] == 1 and Z["D"][i] >= 9 else 1) for j, i in enumerate(P)])
def lines(Y): ok = [i for i in range(len(Y["D"])) if (Y["n"][i] > 700).sum() >= 8]; return np.array([curve(Y["E"][i], Y["n"][i], float(Y["D"][i]))[0] for i in ok]), Y["meta"][Y["place"][ok]], Y["D"][ok]
def model(V, C, H, use):
    V = V[:, use]; mu = {}; R = []
    for c, h in ((0, 1), (0, 2), (1, 0), (2, 0), (3, 0)):
        q = V[(C == c) & (H == h)]
        if len(q) < 10: continue
        mu[c, h] = q.mean(0); R.append((q - q.mean(0)) if c == 1 else (q - q.mean(0)))
    S = np.cov(R[2].T); S = S + np.eye(len(S)) * np.trace(S) / len(S) * .2; return mu, np.linalg.inv(S), use
def score(M, V):   # log likelihood a place of 0 (none of a wave: the better known halves mixed), 1, 2, 3
    mu, P, use = M; d = lambda m: -.5 * np.einsum("ni,ij,nj->n", V[:, use] - m, P, V[:, use] - m); z = np.zeros(len(use)); return np.stack([np.logaddexp(d(mu[0, 1]), d(mu[0, 2])) - np.log(2), d(mu[1, 0]), d(mu[2, 0]), d(mu[3, 0]) if (3, 0) in mu else np.full(len(V), -np.inf), d(z)], 1)
USE = dict(direction=np.arange(11), grey=np.arange(11, 22), both=np.arange(22))
def crossed(V, C, F, H, use): L = np.zeros((len(V), 5)); [L.__setitem__(F == f, score(model(V[F != f], C[F != f], H[F != f], use), V[F == f])) for f in range(5)]; return L
MS = (1, 4, 8, 12, 16, 20, 30, 40, 60, 80)
def boot(L, t, cand, F=None, n=4000, rng=np.random.default_rng(1)):
    o = {}
    for m in MS:
        if F is None: i = rng.integers(0, len(L), (n, m))
        else: fs = rng.integers(0, 5, n); idx = [np.flatnonzero(F == f) for f in range(5)]; ok = [f for f in range(5) if len(idx[f]) > 4]; i = np.stack([rng.choice(idx[ok[f % len(ok)]], m) for f in fs])
        o[m] = round(float((np.argmax(L[i].sum(1)[:, cand], 1) == cand.index(t)).mean()), 3)
    return o
if __name__ == "__main__" and sys.argv[1] == "test":
    Z = dict(np.load(sys.argv[2])); V, C, W, F, H = sound(Z); print("places by class", np.bincount(C))
    for nm, use in USE.items():
        L = crossed(V, C, F, H, use); print("==", nm)
        for t in range(4):
            for lab, q in (("", C == t), (" pressed (under 11 a sheet)", (C == t) & (W / np.maximum(t, .5) < 11)), (" free (over 15)", (C == t) & (W / np.maximum(t, .5) > 15))):
                if q.sum() > 12: c = [0, 1, 2] if t < 3 else [0, 1, 2, 3]; print(f"  true {t}{lab}: {q.sum()} places; right among {c} with m places from anywhere {boot(L[q], t, c)}" + (f"; from one fifth of the height {boot(L[q], t, c, F[q])}" if not lab else ""))
def table(L, F, C, own, n=4000, rng=np.random.default_rng(5)):   # Lambda by lot for a line with these steps: links right, solve right
    m0, m2 = int((own == 0).sum()), int((own == 2).sum()); out = []
    for truth in ("links", "solve"):
        z = np.zeros(n)
        for own_, m in ((0, m0), (2, m2)):
            if not m: continue
            c = 1 if truth == "links" else own_; f = rng.integers(0, 5, n) if own_ == 0 or not m0 else f
            for g in range(5): i = np.flatnonzero((C == c) & (F == g)); h = np.flatnonzero(f == g); v = L[i, 1] - L[i, own_]; z[h] += v[rng.integers(0, len(i), (len(h), m))].sum(1)
        out.append(z)
    return out
def verdict(Lp, own, L, F, C):
    m = len(own); Lam = float((Lp[:, 1] - Lp[np.arange(m), own]).sum()); li, so = table(L, F, C, own); none, right, wrong = Lp[:, 4].sum(), Lp[:, 1].sum(), Lp[np.arange(m), own].sum(); v = "open, few places" if m < 20 else "open, no wave" if none > max(right, wrong) else "links right" if Lam > np.quantile(so, .99) and Lam > np.quantile(li, .01) else "solve right" if Lam < np.quantile(li, .01) and Lam < np.quantile(so, .99) else "open"
    return v, Lam, np.quantile(li, (.01, .5)).round(0), np.quantile(so, (.5, .99)).round(0), right - none, wrong - none
def show(r): return f"{r[0]:18s} Lambda {r[1]:7.1f}  (links right: 1 % {r[2][0]:.0f}, middle {r[2][1]:.0f}; solve right: middle {r[3][0]:.0f}, 99 % {r[3][1]:.0f})  over no wave: links {r[4]:.1f}, solve {r[5]:.1f}"
if __name__ == "__main__" and sys.argv[1] in ("mock", "read"):
    Z = dict(np.load(sys.argv[2])); V, C, W, F, H = sound(Z); use = USE["both"]; L = crossed(V, C, F, H, use); rng = np.random.default_rng(9)
    if sys.argv[1] == "mock":
        S = Z["slab"] if "slab" in Z else slabs(Z); res = {}
        for c in (0, 1, 2):
            for a in np.unique(S):
                q = np.flatnonzero((C == c) & (S >= a) & (S < a + (2 if c else 1)))
                if len(q) < 20: continue
                q = rng.choice(q, 27, len(q) < 27); own = rng.choice([0, 2], 27, p=[.7, .3]) if c == 1 else np.full(27, c); r = verdict(L[q], own, L, F, C); res.setdefault(("links right" if c == 1 else "solve right", c), []).append(r[0])
        for k, v in res.items(): print("true:", k, {x: v.count(x) for x in sorted(set(v))})
    else:
        Y = dict(np.load(sys.argv[3])); M = model(V, C, H, use); vec, me, D = (Y["lines"].astype("f8"), Y["lines_meta"], Y["lines_way"]) if "lines" in Y else lines(Y); Ls = score(M, vec); f = open(sys.argv[4], "w"); print("sound ground, way between neighbours .1 .5 .9:", np.quantile(W[C == 1], (.1, .5, .9)).round(1))
        for s, r in dict.fromkeys(map(tuple, me[:, :2])):
            v = []
            for w in (0, 1):
                q = np.flatnonzero((me[:, 0] == s) & (me[:, 1] == r) & (me[:, 2] == w)); own = me[q, 3].astype(int); g = np.isin(own, (0, 2)); q, own = q[g], own[g]; x = verdict(Ls[q], own, L, F, C) if len(q) else ("open, few places",); v.append(x[0]); print(f"blocks {int(s)} region {int(r)} line broken by {'ab'[w]}: {len(q)} places, solve says 0 at {int((own == 0).sum())}, 2 at {int((own == 2).sum())}; way {np.median(D[q]):.1f}; {show(x) if len(x) > 1 else x[0]}")
            a, b = v; R = {("links right", "solve right"): "COUNT b", ("solve right", "links right"): "COUNT a", ("links right", "links right"): "the slip lies elsewhere, open", ("solve right", "solve right"): "contradiction, open"}.get((a, b)) or ("b by one line" if a == "links right" or b == "solve right" else "a by one line" if a == "solve right" or b == "links right" else "open"); print("   ==>", R); f.write(f"{int(s)}\t{int(r)}\t{a}\t{b}\t{R}\n")
