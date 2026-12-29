# hopshare.py SOUND.npz READ.npz: shares of hops by RULE-HOP.txt
import sys, numpy as np; from hopmod import feats, Mod
def em(E, it=300):
    P = np.exp(E - E.max(1, keepdims=True)); h = np.array([.05, .9, .05])
    for _ in range(it): r = P * h; r /= r.sum(1, keepdims=True); h = r.mean(0)
    return h
def share(E, g, rng, n=500):   # g: the place of each crossing
    h = em(E); u, i = np.unique(g, return_inverse=True); at = [np.flatnonzero(i == k) for k in range(len(u))]; B = np.array([em(E[np.concatenate([at[k] for k in rng.integers(0, len(u), len(u))])], 60) for _ in range(n)]); return h, B.std(0), (1 - B[:, 1]).std()
if __name__ == "__main__":
    rng = np.random.default_rng(7); Z = np.load(sys.argv[1]); F, ok, _ = feats(Z); f, o = np.concatenate([F[:, 0], F[:, 1]]), np.concatenate([ok[:, 0], ok[:, 1]]); pl = np.tile(np.arange(len(F)), 2); fo = pl % 5; E = np.zeros_like(f)
    for q in range(5): E[fo == q] = Mod(f[fo != q], o[fo != q])(f[fo == q])
    e, g = E[o], pl[o]; h, s, t = share(e, g, rng); print("sound ground: goes on %.3f, down %.3f, up %.3f; hops %.3f +- %.3f" % (h[1], h[0], h[2], 1 - h[1], t))
    for p in (.05, .1, .3):
        r = []
        for _ in range(200): x = e[rng.integers(0, len(e), len(e))].copy(); k = rng.random(len(x)) < p; x[k] = np.where((rng.random(k.sum()) < .5)[:, None], x[k][:, [1, 0, 2]], x[k][:, [0, 2, 1]]); r.append(1 - em(x, 80)[1])
        print("planted %.2f: read %.3f +- %.3f" % (p, np.mean(r), np.std(r)))
    if len(sys.argv) > 2:
        mod = Mod(f, o); Y = np.load(sys.argv[2]); G, oy, _ = feats(Y); me = Y["meta"]; E = mod(G); pid = np.arange(len(me))
        def tell(nm, q, ways=(0, 1)):
            x = np.concatenate([E[q & oy[:, a], a] for a in ways]); p = np.concatenate([pid[q & oy[:, a]] for a in ways])
            if len(x) < 12: print(nm, "few", len(x)); return
            h, s, t = share(x, p, rng); print(f"{nm}: {len(x)} crossings, hops {1 - h[1]:.2f} +- {t:.2f} (up {h[2]:.2f}, down {h[0]:.2f})")
        for g_, gn in ((1, "inside"), (0, "beside")):
            for a, an in ((0, "across the height"), (1, "along the winding")): tell(f"all ten, {gn}, {an}", me[:, 4] == g_, (a,))
            for c, cn in ((me[:, 3] == 0, "no broken link near"), (me[:, 3] > 0, "broken links near")): tell(f"all ten, {gn}, {cn}", (me[:, 4] == g_) & c)
        for r in dict.fromkeys(map(tuple, me[:, :2])): m = (me[:, 0] == r[0]) & (me[:, 1] == r[1]); tell(f"{int(r[0])}:{int(r[1])} inside", m & (me[:, 4] == 1)); tell("      beside", m & (me[:, 4] == 0))
