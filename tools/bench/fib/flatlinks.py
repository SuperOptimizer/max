"""flatlinks.py DIR LINES.npz F3.npz PUB UMB MAP.json C0: fibres as links between two places of a scroll, M mm apart along the fibre (docs/fibre.md, 13, links): the 3D net's alone, those our strip lays the same way, those a flat line joins as well, and the flat lines alone. Wrong: the published windings give the two ends two numbers. Told a cm2 of strip and by length"""
import sys; from flatjudge import *
def firm(q, id):   # the published number at a point: the middle one of the +-.45 mm round it on the line, if three quarters of seven and more say it
    o = np.full(len(q), np.nan)
    for a in range(0, len(q), 200000):
        i = np.arange(a, min(a + 200000, len(q))); w = np.clip(i[:, None] + np.arange(-6, 7), 0, len(q) - 1); v = np.where(id[w] == id[i][:, None], np.rint(q[w]), np.nan); n = np.isfinite(v).sum(1); v[n == 0] = 0; m = np.nanmedian(v, 1); o[i] = np.where((n >= 7) & ((v == m[:, None]).sum(1) >= .75 * n), m, np.nan)
    return o
if __name__ == "__main__":
    D, F2, F3, PUB, UMB, MP, c0 = sys.argv[1:8]; c0 = int(c0); G = Ground(D, UMB); M = json.load(open(MP)); M = np.array(M["PHerc0139"]["20250728140407"]["20261223220525"]); P = Pub(PUB, G, M); C1 = G.w; area = (C1 - c0) * G.h * (8 * MM / 10) ** 2
    z = np.load(F3); X = []; zP, zo = z["P"], z["off"]
    for a, b in zip(zo, zo[1:]):
        p = zP[a:b].astype("f8"); l = arc(p)
        if l[-1] >= 3.6: X.append(even((l, p), .075))
    f3 = Lines(G, X); r, c, n = G.lay(f3.X); n0 = float(np.median(n[abs(n) < 6])); on = (abs(n - n0) < 4.5) & (c >= c0); T3 = P.say(f3.X, G, -1); q3 = firm(T3 - f3.a, f3.id)
    L2 = {}
    for name, jo in (("flat line in one piece", False), ("flat line joined over breaks", True)):
        rc, no, Z = flat(G, F2, c0, jo); f = Lines(G, [G.lift(q[:, 0], q[:, 1]) for q in rc], np.concatenate(rc)); R = np.full((G.h, G.w), -1); i, j = np.rint(f.rc[:, 0]).astype(int), f.rc[:, 1].astype(int); [R.__setitem__((np.clip(i + s, 0, G.h - 1), j), np.arange(len(i))) for s in (-1, 1, 0)]; L2[name] = (f, R, firm(P.say(f.X, G, -1) - f.a, f.id))
    bk = lambda X: np.floor(X[:, 0] / 1068) * 1000 + np.floor(np.linalg.norm(X[:, 1:] - np.nanmean(G.X[..., 1:], (0, 1)), axis=1) / 107)
    def tell(t, bad, B): k = np.isfinite(bad); b = bad[k]; print(f"   {t}: {len(bad) / area:.1f} a cm2, judged {k.sum()}, wrong {b.mean() if k.any() else np.nan:.4f} +- {boot(lambda q: b[q].mean(), B[k]) if k.sum() > 20 else np.nan:.4f}"); return b.mean() if k.any() else np.nan
    for mm in (3.6, 10.8, 21.6):
        st = int(round(mm / .075)); K = np.arange(0, len(f3.X) - st, 24); K = K[(f3.id[K] == f3.id[K + st]) & on[K]]; E = K + st; e = np.abs(q3[E] - q3[K]); bad = np.where(np.isfinite(e), e > .5, np.nan); B = bk(f3.X[K]); turn = f3.a[E] - f3.a[K]; print(f"{mm} mm, links that begin on the strip (every 1.8 mm along the lines):"); tell("3D net alone", bad, B)
        way = -np.sign(turn) * st; near = lambda a, b: abs(a - b) < .1 * st + 6; same = on[E] & near(c[E] - c[K], way) ; tell("and our strip lays both ends so", bad[same], B[same]); tell("and our strip does not", bad[~same], B[~same])
        for name, (f, R, q2) in L2.items():
            me = R[r[K], c[K]]; col = c[K] + (way * np.clip(abs(c[E] - c[K]) / st, .8, 1.2)).astype(int); at = me + (col - c[K]); ok = (me >= 0) & (col >= c0) & (col < C1); at = np.clip(at, 0, len(f.id) - 1); ok &= f.id[at] == f.id[me]; there = ok & on[E] & near(c[E] - c[K], way) & (abs(r[E] - f.rc[at, 0]) < 4); tell(f"3D and {name}", bad[there], B[there]); tell(f"{name} goes on, the 3D line ends elsewhere", bad[ok & ~there], B[ok & ~there])
            k = np.arange(0, len(f.id) - st, 24); k = k[f.id[k] == f.id[k + st]]; e = abs(q2[k + st] - q2[k]); tell(f"{name} alone", np.where(np.isfinite(e), e > .5, np.nan), bk(f.X[k]))
