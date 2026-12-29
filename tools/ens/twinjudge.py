"""twinjudge.py kinds DUMP LIST KINDS.npz        once: the kind of every labelled cell of turn24's windows (0 blank, 1 stroke along the turn, 2 along the scroll's axis, 3 slanting, 4 none of them), by dir3d.py's rule
twinjudge.py read DUMP LIST KINDS.npz OUT.npz    a net's answers there (turn24 with ONE=1 DUMP=): per window and kind a histogram of 512 bins
twinjudge.py pass KINDS.npz A,A2 B,B2 ..         the first arm against each other one, arms as their seeds' files. Figure: the area under the curve of ink against blank cells, a scroll at a time over all its windows, and the mean of the two scrolls. Errors: groups of windows (4 chunks a side, some 4.4 mm) drawn afresh, 2,000 times, the same draw for both arms
The rule (written before any figure): an arm passes if the mean lies above the first one's by more than 2 errors with the seeds' differences averaged, is above it with each seed, and neither scroll falls by more than 1 error of its own. Shares found by the stroke's direction at 5 % of blank stand beside it, outside the rule"""
import sys, os, json, numpy as np
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")]
NB = 512; KN = ("blank", "turn", "axis", "slant", "none")
def windows(dump, lst):
    D = open(dump, "rb")
    for l in open(lst):
        h = np.frombuffer(D.read(48), "<f8")
        if len(h) < 6: raise SystemExit("the dump ends early")
        K = int(h[4]) - 2 * int(h[5]); yield l.split(), h, K, np.frombuffer(D.read(4 * K ** 3), "<f4").reshape(K, K, K), np.frombuffer(D.read(K ** 3), "u1").reshape(K, K, K), D.read(K ** 3)
    if D.read(1): raise SystemExit("the dump is longer than the list")
def kinds(dump, lst, out):
    from zr import read; from scipy import ndimage as nd; from scipy.spatial import cKDTree
    rg = np.random.default_rng(0); Q, V, N, G = [], [], [], []
    for l, h, K, _, k9, _ in windows(dump, lst):
        R0 = int(h[5]); P = 4 * int(h[4]); M = np.array(l[8:20], float).reshape(3, 4); e = h[3]; pt = lambda c: (h[:3] + e * (4 * (np.asarray(c, float) + R0) + 1.5 - .5 * (P - 1))) @ M[:, :3].T + M[:, 3]
        b = np.flatnonzero(k9 == 1); q = np.argwhere(k9 > 127); kind = np.full(len(q), 4)
        if len(q):
            m = 65; c0 = pt([-m] * 3); c1 = pt([K + m] * 3); f = os.path.join(l[7], "zarr.json"); sh = np.array(json.load(open(f))["shape"] if os.path.exists(f) else json.load(open(l[7] + "/.zarray"))["shape"]); lo = np.maximum(np.floor(np.minimum(c0, c1)), 0).astype(int); hi = np.minimum(np.ceil(np.maximum(c0, c1)), sh).astype(int); T = np.asarray(read(l[7], *map(int, lo), *map(int, hi - lo))) > 127; lab, n = nd.label(T, np.ones((3, 3, 3))); box = nd.find_objects(lab)
            p = (np.rint(pt(q)).astype(int) - lo).clip(0, np.array(T.shape) - 1); g = lab[tuple(p.T)]; um = 2.4 / (e * abs(np.linalg.det(M[:, :3])) ** (1 / 3))
            for i in np.unique(g[g > 0]):
                w = np.nonzero(g == i)[0]; s = box[i - 1]; C = np.argwhere(lab[s] == i) + [x.start for x in s]; C = C[rg.permutation(len(C))[:max(3000, len(C) // 12)]]; t = cKDTree(C); u = w[rg.permutation(len(w))[:400]]; kk = np.full(len(u), 4)
                for j, nb in enumerate(t.query_ball_point(p[u], 600 / um)):
                    if len(nb) < 30: continue
                    x = C[nb] - C[nb].mean(0); a, E = np.linalg.eigh(x.T @ x / len(nb)); a = np.sqrt(np.maximum(a, 0)) * um; d = np.degrees(np.arcsin(min(1, abs(E[0, 2])))); kk[j] = 4 if a[2] < 1.5 * a[1] or a[0] > 75 else 1 if d <= 30 else 2 if d >= 60 else 3
                kind[w] = kk[cKDTree(p[u]).query(p[w])[1]]
        Q += [np.concatenate([b, np.ravel_multi_index(tuple(q.T), (K,) * 3)])]; V += [np.concatenate([np.zeros(len(b), int), kind])]; N.append(len(Q[-1])); s = "0306b" in l[7]; G.append((0 if s else 1, *(int(v) // 512 for v in l[:3])))
        print(len(N), len(b), np.bincount(kind, minlength=5)[1:], flush=True)
    np.savez_compressed(out, q=np.concatenate(Q).astype("i4"), v=np.concatenate(V).astype("u1"), n=np.array(N), g=np.array(G))
def hist(dump, lst, kin, out):
    Z = np.load(kin); at = np.r_[0, np.cumsum(Z["n"])]; H = np.zeros((len(Z["n"]), 5, NB), "u4")
    for i, (l, h, K, A, k9, _) in enumerate(windows(dump, lst)):
        q, v = Z["q"][at[i]:at[i + 1]], Z["v"][at[i]:at[i + 1]].astype(int); b = (np.log(A.ravel()[q] / 1e-4 + 1) / np.log(1e4 + 1) * NB).clip(0, NB - 1).astype(int); H[i] = np.bincount(v * NB + b, minlength=5 * NB).reshape(5, NB)
    np.savez_compressed(out, h=H)
def table(kin, arms):
    Z = np.load(kin); g = Z["g"]; rg = np.random.default_rng(0); W = []
    for s in (0, 1):
        i = np.flatnonzero(g[:, 0] == s); u, c = np.unique(g[i], axis=0, return_inverse=True); c = c.ravel(); n = len(u); d = np.concatenate([np.array([np.bincount(rg.integers(0, n, n), minlength=n) for _ in range(2000)]), np.ones((1, n), int)]); W.append((i, d[:, c].astype(float), n)); print(f"{('PHerc0306B', 'PHerc0343')[s]}: {len(i)} windows in {n} groups")
    def score(f):
        H = np.load(f)["h"].astype(float); r = []; F = []
        for i, w, n in W:
            X = np.einsum("wi,ikb->wkb", w, H[i]); b = X[:, 0]; k = X[:, 1:].sum(1); cb = np.cumsum(b, 1); r.append((k * (cb - b / 2)).sum(1) / np.maximum(k.sum(1) * cb[:, -1], 1)); th = (cb[-1] / cb[-1, -1] > .95).argmax(); F.append(X[-1, :, th:].sum(1) / np.maximum(X[-1].sum(1), 1))
        return np.array(r + [(r[0] + r[1]) / 2]), F
    S = [[score(f) for f in a.split(",")] for a in arms]; NM = ("0306B", "0343", "mean")
    for a, s in zip(arms, S):
        print(a); [print(f"   seed {j + 1}: " + ", ".join(f"{NM[k]} {r[k, -1]:.4f} +- {r[k, :-1].std():.4f}" for k in range(3)) + "; found at 5 % of blank: " + "; ".join(f"{NM[k]} " + " ".join(f"{KN[q]} {F[k][q]:.2f}" for q in range(1, 5)) for k in (0, 1))) for j, (r, F) in enumerate(s)]
    for a, s in zip(arms[1:], S[1:]):
        d = [x[0] - y[0] for x, y in zip(s, S[0])]; m = sum(d) / len(d); e = m[:, :-1].std(1); m = m[:, -1]; ok = m[2] > 2 * e[2] and all(x[2, -1] > 0 for x in d) and m[0] > -e[0] and m[1] > -e[1]
        print(f"{a} less {arms[0]}: " + ", ".join(f"{NM[k]} {m[k]:+.4f} +- {e[k]:.4f}" for k in range(3)) + "; mean by seed " + " ".join(f"{x[2, -1]:+.4f}" for x in d) + f": {'PASSES' if ok else 'does not pass'}")
if __name__ == "__main__": dict(kinds=lambda: kinds(*sys.argv[2:5]), read=lambda: hist(*sys.argv[2:6]), **{"pass": lambda: table(sys.argv[2], sys.argv[3:])})[sys.argv[1]]()
