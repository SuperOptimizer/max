"""blend.py OUT ARMS.. [--fit F.json --drop A,B]      ways to put several nets' maps into one, judged on the drawn ink of the slab bench (tools/flat/bench.py; OUT its slabs). ARMS: v3, v4, st or TITLE=FOLDER of `flat2d read`; the last ones are extra nets.
Everything that is fitted leaves a scroll out: fitted on the other units, scored on the one left out (0846A and 0846B, perhaps one roll, are left out together). Only the units no small net has seen are used. CPU, numpy.
--fit F.json --drop A,B: only fitted, once, on all units but those (no tiny net), for tools/flat/gain.py."""
import json, os, sys
import numpy as np
from scipy.ndimage import gaussian_filter
B = os.environ.get("FLATBENCH", ""); SEEN = ("0139", "0814", "1447"); APART = ("0306b", "0343", "1451"); SIG = (0, 5, 14); CUT = 53   # (blurs reach half a millimetre: the tiny blend sees a disc of 1 mm)
lo = lambda m: (lambda p: np.log(p / (1 - p)))(np.clip((m.astype("f4") - 1) / 254, .004, .996))
def feats(X):
    """X [nets][..][H][W] logits: each blurred three ways, and how far the nets lie apart"""
    F = [x if not s else gaussian_filter(x, (0,) * (x.ndim - 2) + (s, s), truncate=CUT / s) for x in X for s in SIG]; return np.stack(F + [np.std(X, 0)], -1).astype("f4")
def logit_fit(F, y, w, l2=1e-3, it=30):
    F = np.c_[F, np.ones(len(F))]; b = np.zeros(F.shape[1])
    for _ in range(it): p = 1 / (1 + np.exp(-F @ b)); g = F.T @ (w * (p - y)) + l2 * b; h = (F * (w * p * (1 - p))[:, None]).T @ F + l2 * np.eye(len(b)); b -= np.linalg.solve(h, g)
    return b
class Tiny:
    """two hidden layers of 32: about 1,500 numbers"""
    def __init__(s, F, y, w, seed=1, H=32, steps=3000, B=4096, lr=3e-3):
        g = np.random.default_rng(seed); s.m, s.s = F.mean(0), F.std(0) + 1e-3; n = F.shape[1]; s.W = [g.normal(size=(a, b)).astype("f4") * (2 / a) ** .5 for a, b in ((n, H), (H, H), (H, 1))] + [np.zeros(k, "f4") for k in (H, H, 1)]; m = [np.zeros_like(v) for v in s.W]; v = [np.zeros_like(x) for x in s.W]; pr = w / w.sum(); I = g.choice(len(F), (steps, B), p=pr)
        for t in range(steps):
            x = (F[I[t]] - s.m) / s.s; W1, W2, W3, a1, a2, a3 = s.W; h1 = np.maximum(x @ W1 + a1, 0); h2 = np.maximum(h1 @ W2 + a2, 0); o = (h2 @ W3 + a3)[:, 0]; d = (1 / (1 + np.exp(-o)) - y[I[t]])[:, None] / B; e2 = d @ W3.T * (h2 > 0); e1 = e2 @ W2.T * (h1 > 0); G = [x.T @ e1, h1.T @ e2, h2.T @ d, e1.sum(0), e2.sum(0), d.sum(0)]; r = lr * .5 * (1 + np.cos(np.pi * t / steps))
            for i, q in enumerate(G): m[i] += .1 * (q - m[i]); v[i] += .001 * (q * q - v[i]); s.W[i] = (s.W[i] * (1 - r * 1e-3 if i < 3 else 1) - r * m[i] / (1 - .9 ** (t + 1)) / (np.sqrt(v[i] / (1 - .999 ** (t + 1))) + 1e-8)).astype("f4")
    def __call__(s, F): x = (F - s.m) / s.s; W1, W2, W3, a1, a2, a3 = s.W; return (np.maximum(np.maximum(x @ W1 + a1, 0) @ W2 + a2, 0) @ W3 + a3)[..., 0]
def auc(v, l):
    o = np.argsort(v, kind="stable"); r = np.empty(len(v)); r[o] = np.arange(1, len(v) + 1); n = l.sum(); a = (r[l].sum() - n * (n + 1) / 2) / max(n * (~l).sum(), 1); q = np.sort(v[l])[::-1][n // 2]; return float(a), float((v[~l] >= q).mean())
def ways(X, n3, fit, F=None):
    """the blends of logits X [nets][..]; n3: how many of the first are the old readers"""
    P = 1 / (1 + np.exp(-X)); b1, bw, bw3, k, tiny = fit; Z = np.stack([x * q[0] + q[1] for x, q in zip(X, b1)]); o = {"mean of p, three (today)": P[:n3].mean(0), "mean of logits, three": X[:n3].mean(0), "one scale, three": Z[:n3].mean(0), "weights, three": np.tensordot(bw3[:-1], X[:n3], 1), "mean less k spread, three": Z[:n3].mean(0) - k * Z[:n3].std(0)}
    if len(X) > n3: o |= {"mean of p, all": P.mean(0), "mean of logits, all": X.mean(0), "one scale, all": Z.mean(0), "weights, all": np.tensordot(bw[:-1], X, 1)}
    if F is not None: o |= {"tiny net": np.mean([t(F) for t in tiny], 0)}
    return o
def fitting(D, N, n3, tiny=2, per=20000):
    g = np.random.default_rng(5); Xs, Fs, ys, ws = [], [], [], []
    for n in N:
        X, F, l = D[n]; i, j = np.nonzero(l)[0], np.nonzero(~l)[0]; i, j = g.choice(i, per // 2), g.choice(j, per // 2); q = np.r_[i, j]; Xs.append(X[:, q]); Fs.append(F[q]); ys.append(l[q]); ws.append(np.ones(len(q)) / per)
    X, F, y, w = np.concatenate(Xs, 1), np.concatenate(Fs), np.concatenate(ys).astype("f8"), np.concatenate(ws); b1 = [logit_fit(x[:, None], y, w) for x in X]; bw = logit_fit(X.T, y, w); bw3 = logit_fit(X[:n3].T, y, w); Z = [np.stack([x * q[0] + q[1] for x, q in zip(D[n][0][:n3], b1)]) for n in N]
    k = max((0., .25, .5, 1., 1.5), key=lambda k: np.mean([auc((z.mean(0) - k * z.std(0))[::7], D[n][2][::7])[0] for z, n in zip(Z, N)])); return b1, bw, bw3, k, [Tiny(F, y, w, s + 1) for s in range(tiny)]
def main():
    a = sys.argv[1:]; opt = lambda k: a[a.index(k) + 1] if k in a else None; e = min([a.index(k) for k in ("--fit", "--drop") if k in a] or [len(a)]); out, arms = a[0], a[1:e]; U = [n for n in json.load(open(B + "/units.json")) if os.path.exists(f"{out}/{n}.lab") and n not in SEEN]; D = {}; n3 = sum("=" not in x for x in arms); q = np.s_[:, 64:192, 64:192]
    for n in U:
        L = np.fromfile(f"{out}/{n}.lab", "u1").reshape(-1, 256, 256); M = np.stack([np.fromfile(f"{out}/{n}.{x}.map" if "=" not in x else f"{x.split('=')[1]}/{n}.map", "u1").reshape(L.shape) for x in arms]); X = lo(M); F = feats(X); ok = ((M > 0).all(0) & (L > 0))[q]; D[n] = X[(np.s_[:], *q)][:, ok], F[q][ok], L[q][ok] == 2
    fold = [n for n in U if n not in APART]; R = {}
    for n in U if not opt("--fit") else []:
        no = {n} | ({"0846a", "0846b"} if n in ("0846a", "0846b") else set()); fit = fitting(D, [m for m in fold if m not in no], n3); X, F, l = D[n]; o = {**{t.split("=")[0] + " alone": x for t, x in zip(arms, X)}, **ways(X, n3, fit, F)}
        for k, v in o.items(): R[k, n] = auc(v, l)
        print(n, "k", fit[3], "weights", np.round(fit[1], 2).tolist(), flush=True)
    if opt("--fit"):
        drop = (opt("--drop") or "").split(","); N = [n for n in fold if n not in drop]; f = fitting(D, N, n3, 0); json.dump(dict(arms=arms, n3=n3, units=N, b1=[b.tolist() for b in f[0]], bw=f[1].tolist(), bw3=f[2].tolist(), k=f[3], tiny=[]), open(opt("--fit"), "w")); print("fitted on", N, "weights of three", np.round(f[2], 3).tolist(), "of all", np.round(f[1], 3).tolist()); return
    K = list(dict.fromkeys(k for k, _ in R)); d = lambda k, z, j: (lambda v: f"{np.mean(v):+.4f} +- {np.std(v, ddof=1) / len(v) ** .5:.4f}, {sum(x > 0 for x in v)} of {len(v)}")([R[k, n][j] - R[z, n][j] for n in fold])
    print("\nAUC, and the blank marked where half of the ink is found, %; the mean over the", len(fold), "scrolls no small net has seen; then 0306B, 0343 (hand labels) and 1451 (a net's strokes)\n" + "way".ljust(28) + "  AUC    blank | less Studio alone           | less the mean of p, three     | " + " ".join(n.rjust(6) for n in U))
    for k in K: print(k.ljust(28) + f" {np.mean([R[k, n][0] for n in fold]):.4f} {100 * np.mean([R[k, n][1] for n in fold]):5.1f} | {d(k, 'st alone', 0)} | {d(k, 'mean of p, three (today)', 0)} | " + " ".join(f"{R[k, n][0]:6.3f}" for n in U))
    print("\nblank marked, less Studio's | less the mean's"); [print(k.ljust(28) + f" {d(k, 'st alone', 1)} | {d(k, 'mean of p, three (today)', 1)}") for k in K]
def load(f):
    j = json.load(open(f)); T = []
    for t in j["tiny"]: x = Tiny.__new__(Tiny); x.m, x.s, x.W = np.array(t["m"], "f4"), np.array(t["s"], "f4"), [np.array(w, "f4") for w in t["W"]]; T.append(x)
    return [np.array(b) for b in j["b1"]], np.array(j["bw"]), np.array(j["bw3"]), j["k"], T
if __name__ == "__main__": main()
