"""tie.py OUT LAY.npz OWN.n K0 K1 J [set]: can the fibres tie bridged ground to a count? (docs/wsm.md, "The fibres judge the count"). OUT: with fibpat.py's patterns, OUT.kind.u8 (gapkind.py); GAPS: gap.npz of known ground (gapfib.py holes); NP.
Rule, written before the first reading. A gap: one connected piece of bridged ground of kinds 2 - 4, .5 mm2 and over. Bundles: from known ground (nine tenths of it) into the gap (half of the far bundle bridged), from every side, each .75 mm. For the sheet as laid, a turn out and a turn in: the log odds (gapfib.py's holes) summed over the gap's bundles, through the spread of lots of 3.5 mm. The gap goes to the best of the three if it is C over the next.
C is set on gaps cut into known ground, the same shapes moved along the strip to where all is known, turns with an even number: the least C at which at most .02 of those that get an answer get a wrong one. Read on odd turns. There the sheet as laid counts as right.
Prints: C, on held-out turns the share answered and the wrong ones; the real gaps by kind: cm2 with an answer and which; OUT-tie.tsv"""
import sys, os, numpy as np
AV = list(sys.argv); O = AV[1]; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fibvotes as V
from multiprocessing import Pool
from scipy.ndimage import label, uniform_filter, find_objects
F = V.F; NP = int(os.environ.get("NP", 24)); STEP = 10; WORST = .02
def around(lab, kn, tag):   # bundles from known ground into labelled ground -> jobs, label of each
    J, I = [], []; b = lab > 0
    for ax in (0, 1):
        sz = (67, 30) if ax == 0 else (30, 67); k = uniform_filter(kn.astype("f4"), sz); f = uniform_filter(b.astype("f4"), sz); y, x = np.nonzero(f[::STEP, ::STEP] >= .5); y, x = y * STEP, x * STEP
        for s in (1, -1):   # far bundle's middle lies D pixels on from the near one's
            D = int(round((V.GG + 2) * F.CS / 2)); yn, xn = (y, x - s * D) if ax == 0 else (y - s * D, x); ok = (yn >= 0) & (xn >= 0) & (yn < F.h) & (xn < F.w); ok[ok] = k[yn[ok], xn[ok]] >= .9; y_, x_ = y[ok], x[ok]; l = np.zeros(len(y_), "i4")
            for dy in range(-24, 25, 6):   # the gap most of the far bundle lies in: the first met from its middle out
                for dx in range(-24, 25, 6): q = lab[np.clip(y_ + dy, 0, F.h - 1), np.clip(x_ + dx, 0, F.w - 1)]; l = np.where((l == 0) | ((abs(dy) + abs(dx) < 7) & (q > 0)), q, l)
            g = l > 0; al = (xn if ax == 0 else yn)[ok][g]; ac = (yn if ax == 0 else xn)[ok][g]; kk = ((2 * al + s * F.CS) // F.CS).astype(int); J += [(ax, int(a), int(2 * c), s) for a, c in zip(kk, ac)]; I += l[g].tolist()
    return J, np.array(I), tag
def one(j): r = V.job([j]); return r[0] if len(r) else None
def read(J, I):
    with Pool(NP) as p: R = p.map(one, J, 64)
    k = np.array([r is not None for r in R], bool); return np.array([r for r in R if r is not None]).reshape(-1, 12), I[k]
def sums(R, I, LR):   # label -> summed log odds for 0, out, in; bundles
    s = np.nan_to_num(R[:, 9:], nan=np.nan); ax = R[:, 0]; lr = lambda z: np.where(np.isnan(z), 0, np.where(ax == 0, np.interp(np.nan_to_num(z), V.BI, LR[0]), np.interp(np.nan_to_num(z), V.BI, LR[1]))); d1, d2, d3 = lr(s[:, 0] - s[:, 1]), lr(s[:, 0] - s[:, 2]), lr(s[:, 1] - s[:, 2]); E = np.stack([(d1 + d2) / 3, (d3 - d1) / 3, (-d2 - d3) / 3], 1) * 1.5; out = {}
    lot = np.unique(np.stack([I, R[:, 2] // 47, R[:, 3] // 47], 1), axis=0, return_inverse=True)[1].ravel()
    for i in np.unique(I):
        k = I == i; e = E[k]; c = e - e.mean(0); n = np.unique(lot[k], return_inverse=True)[1]; b = np.stack([np.bincount(n, c[:, y]) for y in range(3)], 1); inf = max((b ** 2).sum() / max((c ** 2).sum(), 1e-9), 1) if k.sum() > 3 else k.sum(); out[i] = (e.sum(0) / inf, int(k.sum()), float(np.median(R[k, 1])))
    return out
if __name__ == "__main__":
    V.ready(); LR = V.odds(os.environ.get("GAPS", O + "-gap.npz")); G = np.array(F.G); K = np.fromfile(O + ".kind.u8", "u1").reshape(F.h, F.w); kn = G >= 2; lab, n = label((G == 1) & (K >= 2)); sz = np.bincount(lab.ravel()); big = sz >= 90; big[0] = False; lab = np.where(big[lab], lab, 0)
    # the same shapes moved to known ground
    rng = np.random.default_rng(5); fake = np.zeros_like(lab); full = uniform_filter(kn.astype("f4"), (161, 121)) > .97;
    ob = find_objects(lab); placed = 0
    for i in rng.permutation(np.nonzero(big)[0]):
        q = ob[i - 1]; m = lab[q] == i; H, W = m.shape
        if H > 400 or W > 400: continue
        for t in range(12):
            y = min(max(q[0].start + int(rng.integers(-60, 61)), 0), F.h - H); x = int(rng.integers(100, F.w - W - 100))
            if full[y + H // 2, x + W // 2] and kn[y:y + H, x:x + W].mean() > .97 and not fake[max(y - 60, 0):y + H + 60, max(x - 60, 0):x + W + 60].any(): fake[y:y + H, x:x + W][m] = i; placed += 1; break
    print(f"{big.sum()} gaps, {sz[big].sum() * 5.61e-5:.0f} cm2 of {(G == 1).sum() * 5.61e-5:.0f} bridged; {placed} shapes laid on known ground", flush=True)
    J, I, _ = around(fake, kn, 0); R, I = read(J, I); S = sums(R, I, LR); v = np.array([np.r_[s, n_, T, i] for i, (s, n_, T) in S.items()]); o = np.sort(v[:, :3], 1)[:, ::-1]; lead = o[:, 0] - o[:, 1]; right = v[:, :3].argmax(1) == 0; even = np.floor(v[:, 4]).astype(int) % 2 == 0; C = np.inf
    for c in np.arange(0, 15, .1):
        k = even & (lead >= c)
        if k.sum() < 30: break
        if np.mean(~right[k]) <= WORST: C = c; break
    k = ~even & (lead >= C); print(f"C = {C:.1f}, set on {even.sum()} shapes of even turns; read on {(~even).sum()} of odd turns: {k.sum()} answered ({k.sum() / max((~even).sum(), 1):.3f}, by area {sz[v[k, 5].astype(int)].sum() / max(sz[v[~even, 5].astype(int)].sum(), 1):.3f}), wrong {np.mean(~right[k]) if k.any() else np.nan:.3f}; without a rule wrong {np.mean(~right[~even]):.3f}")
    for lo, hi in ((1, 5), (5, 20), (20, 80), (80, 1e9)): q = (v[:, 3] >= lo) & (v[:, 3] < hi); q.any() and print(f"  {lo}-{hi:.0f} bundles: {q.sum()} shapes, best is right {np.mean(right[q]):.3f}, answered {np.mean(lead[q] >= C):.3f}")
    nb = lambda v: np.abs(v[:, 1] - v[:, 2]) >= C; print(f"  the control for answers on a neighbour's sheet: the two neighbours, both wrong here, lie C apart at {np.mean(nb(v)):.3f} of the shapes; a neighbour is C over the other neighbour and over the sheet as laid at {np.mean(~right & (lead >= C)):.3f}"); v0 = v
    J, I, _ = around(lab, kn, 1); R, I = read(J, I); S = sums(R, I, LR); v = np.array([np.r_[s, n_, T, i] for i, (s, n_, T) in S.items()]); o = np.sort(v[:, :3], 1)[:, ::-1]; lead = o[:, 0] - o[:, 1]; b = v[:, :3].argmax(1); a = sz[v[:, 5].astype(int)] * 5.61e-5; kd = np.array([np.bincount(K[ob[int(i) - 1]][lab[ob[int(i) - 1]] == i], minlength=5).argmax() for i in v[:, 5]]); ans = lead >= C
    for q, nm in ((2, "beside known ground"), (3, "another turn's patch there"), (4, "nothing near")): k = kd == q; tot = sum(sz[i] for i in np.nonzero(big)[0] if np.bincount(K[ob[i - 1]][lab[ob[i - 1]] == i], minlength=5).argmax() == q) * 5.61e-5; print(f"{nm}: {tot:.0f} cm2 in gaps, {a[k].sum():.0f} with readable bundles ({k.sum()} gaps); answered {a[k & ans].sum():.1f} cm2 ({(k & ans).sum()}): as laid {a[k & ans & (b == 0)].sum():.1f} ({(k & ans & (b == 0)).sum()}), a turn out {a[k & ans & (b == 1)].sum():.1f} ({(k & ans & (b == 1)).sum()}), in {a[k & ans & (b == 2)].sum():.1f} ({(k & ans & (b == 2)).sum()}); best without a rule: {np.bincount(b[k], minlength=3) / max(k.sum(), 1)}")
    for lo, hi in ((5, 20), (20, 80), (80, 1e9)): q, q0 = [(z[:, 3] >= lo) & (z[:, 3] < hi) for z in (v, v0)]; print(f"  {lo}-{hi:.0f} bundles: the neighbours lie C apart at {np.mean(nb(v[q])):.3f} of the gaps, {np.mean(nb(v0[q0])):.3f} of the shapes on known ground; the best neighbour is C over the sheet as laid at {np.mean(v[q, 1:3].max(1) - v[q, 0] >= C):.3f} and {np.mean(v0[q0, 1:3].max(1) - v0[q0, 0] >= C):.3f}")
    with open(O + "-tie.tsv", "w") as f: f.write("gap\tkind\tcm2\tv\tu\tturn\tbundles\tas laid\tout\tin\tanswer\n"); [f.write(f"{int(r[5])}\t{kd[y]}\t{a[y]:.3f}\t{ob[int(r[5]) - 1][0].start}\t{ob[int(r[5]) - 1][1].start}\t{r[4]:.2f}\t{int(r[3])}\t{r[0]:.2f}\t{r[1]:.2f}\t{r[2]:.2f}\t{['as laid', 'out', 'in'][b[y]] if ans[y] else '-'}\n") for y, r in enumerate(v)]
