"""hops.py OUT LAY.npz OWN.n K0 K1 J: from known ground to known ground across the real gaps (docs/wsm.md, "Fibres across a gap"): is the count the same on both sides? OUT: with fibpat.py's patterns.
A hop: a bundle's track (5 mm across) on known ground, then 1.5 - 14 mm bridged or empty, then known ground again. Read across it: the sheet as laid and the ones a turn out and in. Beside it, to see whether fibres can be read there at all: the last bundle before the gap against the one 2.4 mm further from it, on either side. Prints the share of hops at which the sheet as laid is the best of the three, by width of the gap: all, and those with both sides readable (as laid best there); holes in known ground of the same width say what is to be expected"""
import sys, os, numpy as np
AV = list(sys.argv); O = AV[1]; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fibvotes as V
from multiprocessing import Pool
from scipy.ndimage import uniform_filter1d
F = V.F; NP = int(os.environ.get("NP", 24))
def one(q): return [r[0, [1, 2, 3, 9, 10, 11]] if len(r) else np.full(6, np.nan) for j in q for r in [V.job([j])]]
if __name__ == "__main__":
    V.ready(); G = np.array(F.G); H = []; C = F.CS / 2
    for ax in (0, 1):
        M = G if ax == 0 else G.T; k = uniform_filter1d((M >= 2).astype("f4"), 67, axis=0)[::20]
        for i, r in enumerate(k):
            e = np.r_[False, r >= .9, False].astype(int); d = np.diff(e); on, off = np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]; L = off - on; ok = (L[:-1] >= 7.5 * C + 8) & (L[1:] >= 7.5 * C + 8)
            for a, b in zip(off[:-1][ok], on[1:][ok]):
                if 20 <= b - a <= 187 and (r[a:b] < .5).mean() > .6: kl, kr = int((a - C / 2) // C) - 1, int((b + C / 2) // C) + 1; m = 2 * (20 * i); H.append(((ax, kl, m, 1, kr - kl), (ax, kl - V.GG - 2, m, 1, V.GG), (ax, kr + V.GG + 2, m, -1, V.GG), (b - a) * 2 * F.FP))
    print(len(H), "hops", flush=True)
    with Pool(NP) as p: R = np.array(p.map(one, [h[:3] for h in H], 32))   # hop, (across, left, right), T u v s0 s1 s2
    W = np.array([h[3] for h in H]); ax = np.array([h[0][0] for h in H]); s = R[..., 3:]; both = np.isfinite(s).all(2); best = np.where(both, np.nan_to_num(s, nan=-9).argmax(2), -1); np.savez(O + "-hops.npz", R=R, W=W, ax=ax)
    for a in (0, 1):
        for lo, hi in ((1.4, 3.5), (3.5, 7), (7, 14.1)):
            k = (ax == a) & (W >= lo) & (W < hi); q = k & both[:, 0]; g = q & (best[:, 1] == 0) & (best[:, 2] == 0); n = [(best[k & both[:, j], j] == 0).mean() for j in (1, 2)]; T = R[:, 0, 0]
            print(f"{'along' if a == 0 else 'up'}, {lo}-{hi} mm: {k.sum()} hops, {q.sum()} read; as laid is the best of three at {np.mean(best[q, 0] == 0):.3f} (out {np.mean(best[q, 0] == 1):.3f}, in {np.mean(best[q, 0] == 2):.3f}); beside the gap, left and right {n[0]:.3f} {n[1]:.3f}; both sides readable {g.sum()}: {np.mean(best[g, 0] == 0):.3f} (out {np.mean(best[g, 0] == 1):.3f}, in {np.mean(best[g, 0] == 2):.3f})")
    gz = np.load(os.environ.get("GAPS", O + "-gap.npz"))["R"]; v = gz[:, 6:].reshape(len(gz), 5, -1)[:, :3, V.PC]; f = np.isfinite(v).all(1); [print(f"holes in known ground, {'along' if a == 0 else 'up'}, {D} mm: {np.mean(v[k].argmax(1) == 0):.3f}") for a in (0, 1) for i, D in enumerate(F.DS) for k in [f & (gz[:, 0] == a) & (gz[:, 1] == i)]]
