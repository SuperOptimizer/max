# hopmod.py SOUND.npz [READ.npz]: log likelihoods of "goes on", "one turn up", "one turn down" from the fit of the two cuts, learnt on sound ground; places summed; and on other ground the mean curve and the share of hops
import sys, numpy as np
def feats(Z, b=0):   # per place and way of crossing: the best fit near each whole move, in units of the fits at half moves
    like, n, s = Z["like"][:, :, b], Z["n"][:, :, b], Z["s"]; M = like.max(3); at = lambda c, w=.17: M[:, :, abs(s - c) <= w].max(2); half = [M[:, :, abs(s - c) <= .17] for c in (-1.5, -.5, .5, 1.5)]; h = np.concatenate(half, 2); m, d = np.median(h, 2), np.median(abs(h - np.median(h, 2)[..., None]), 2) * 1.48 + .004; ok = (n[:, :, 24] > 3000) & (n[:, :, 12] > 1500) & (n[:, :, 36] > 1500); return np.stack([(at(c) - m) / d for c in (-1, 0, 1)], 2), ok, M
class Mod:   # log ratio, never falling with the fit: a fit at the right move against one at a wrong move, by pooled steps
    def __init__(S, F, ok):
        r, w = F[ok][:, 1], F[ok][:, [0, 2]].ravel(); x = np.r_[r, w]; t = np.r_[np.ones(len(r)), np.zeros(len(w))]; i = np.argsort(x); x, t = x[i], t[i]; B = []
        for k in np.array_split(np.arange(len(x)), max(len(x) // 12, 2)):
            B.append([t[k].sum(), len(k), x[k].mean()])
            while len(B) > 1 and B[-2][0] / B[-2][1] >= B[-1][0] / B[-1][1]: q = B.pop(); u = B[-1]; B[-1] = [u[0] + q[0], u[1] + q[1], (u[2] * u[1] + q[2] * q[1]) / (u[1] + q[1])]
        B = np.array(B); S.g = B[:, 2]; S.y = np.log((B[:, 0] + .33) / len(r)) - np.log((B[:, 1] - B[:, 0] + .67) / len(w))
    def __call__(S, F): return np.interp(F, S.g, S.y)   # [.., 3]: evidence for a move of -1, 0, 1 turns
if __name__ == "__main__":
    Z = np.load(sys.argv[1]); F, ok, M = feats(Z); rng = np.random.default_rng(3)
    for a, nm in ((0, "across the height"), (1, "along the winding"), (2, "both")):
        f = np.concatenate([F[:, 0], F[:, 1]]) if a == 2 else F[:, a]; o = np.concatenate([ok[:, 0], ok[:, 1]]) if a == 2 else ok[:, a]; E = np.zeros_like(f); fo = np.arange(len(f)) % 5
        for q in range(5): E[fo == q] = Mod(f[fo != q], o[fo != q])(f[fo == q])
        e = E[o]; d = e[:, 1:2] - e[:, [0, 2]]; out = {}
        for m in (1, 2, 3, 4, 6, 8, 12, 16): i = rng.integers(0, len(e), (6000, m)); out[m] = round(float((e[i].sum(1).argmax(1) == 1).mean()), 3)
        print(nm, o.sum(), "places; right with m places:", out, "| evidence of one place for the right against a wrong one: median %.1f, .1 and .9: %.1f %.1f" % (np.median(d), *np.quantile(d, (.1, .9))))
    if len(sys.argv) > 2:
        Y = np.load(sys.argv[2]); G, oy, My = feats(Y); me = Y["meta"]; s = Y["s"]; mod = Mod(np.concatenate([F[:, 0], F[:, 1]]), np.concatenate([ok[:, 0], ok[:, 1]])); E = mod(G)
        cur = lambda M, q: " ".join("%.3f" % x for x in M[q].mean(0)[::6])
        for a, nm in ((0, "across the height"), (1, "along the winding")):
            print(nm, "| sound", cur(M[:, a], ok[:, a]))
            for g, gn in ((1, "inside"), (0, "beside")):
                for c, cn in ((me[:, 3] == 0, "no broken link near"), (me[:, 3] > 0, "broken links near")): q = oy[:, a] & (me[:, 4] == g) & c; print("  ", gn, cn, q.sum(), "|", cur(My[:, a], q) if q.any() else "", "| best of three: goes on %.2f, up %.2f, down %.2f" % tuple((E[q, a].argmax(1) == k).mean() for k in (1, 2, 0)) if q.any() else "")
        print("sound: best of three by both ways", *("%.2f" % (mod(F[:, a][ok[:, a]]).argmax(1) == 1).mean() for a in (0, 1)))
        for r in dict.fromkeys(map(tuple, me[:, :2])):
            t = []
            for g in (1, 0): q = (me[:, 0] == r[0]) & (me[:, 1] == r[1]) & (me[:, 4] == g); e = np.concatenate([E[q][oy[q][:, a], a] for a in (0, 1)]); k = e.argmax(1); st = [(k == j).mean() for j in (1, 2, 0)]; sure = [((e[:, j] - np.delete(e, j, 1).max(1)) > 2).sum() for j in (1, 2, 0)]; t.append(f"{len(e)} crossings: goes on {st[0]:.2f} up {st[1]:.2f} down {st[2]:.2f}; surely {sure}")
            print(f"region {int(r[0])}:{int(r[1])} inside", t[0], "| beside", t[1])
