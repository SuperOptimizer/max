"""folds.py UMB RMAX OUTDIR SEED NCUT NORMS.uwn...: how much papyrus lies past the vertical, by the CT's own directions (files of `uw norms`; each file, or files that follow each other joined with +, one stretch of z). docs/wsm.md, "Do we lose turns where the sheets lean?", 3.
NCUT cuts through the axis a stretch, 400 points each, even over the papyrus (weight: radius); from each the sheet's line in the cut (z, r) is followed 250 voxels both ways. A point counts as folded when its own line comes back to its height, over 6 voxels away, two times or more (an S: the horizontal ray meets the sheet three times; once is mostly a line that runs round a sheet's end). A line stops in air: strength under a quarter of the papyrus's median. lines.npz: for foldpic"""
import sys, os, numpy as np
TAU = 2 * np.pi; umb, rmax, out, seed, nc = sys.argv[1], float(sys.argv[2]), sys.argv[3], int(sys.argv[4]), int(sys.argv[5]); U = np.loadtxt(umb); rng = np.random.default_rng(seed); os.makedirs(out, exist_ok=True); keep = []; tot = []; LEN, D = 250, 2.
def load(ps):
    M = []
    for p in ps.split("+"): f = open(p, "rb"); h = list(map(int, f.readline().split()[1:])); M.append((h, np.memmap(p, np.uint8, "r", f.tell(), (h[1], 4, h[3], h[4]))))
    return M
for ps in sys.argv[6:]:
    M = load(ps); za = M[0][0][0]; nn = sum(h[1] for h, _ in M); ys = M[0][0][5]; ny, nx = M[0][0][3:5]; q3 = np.array(M[0][1][M[0][0][1] // 2]); STR = np.exp2(np.median(q3[3][(q3[2] > 127) & (q3[3] > 32)]) / 16.) - 1; NR = int(rmax / ys); r = ys * np.arange(NR); st = []
    for cut in range(nc):
        a = rng.uniform(0, TAU); T = np.zeros((3, nn, NR), "f4"); C = np.zeros((nn, NR), "f4"); F = np.zeros((nn, NR), "f4"); i = 0; z0 = za + 4 * nn; cy, cx = (np.interp(z0, U[:, 0], U[:, k]) for k in (1, 2))   # one straight cut
        y, x = np.rint((cy + r * np.sin(a)) / ys).astype(int), np.rint((cx + r * np.cos(a)) / ys).astype(int); ok = (y >= 0) & (x >= 0) & (y < ny) & (x < nx); y, x = y.clip(0, ny - 1), x.clip(0, nx - 1)
        for h, m in M:
            for q in range(h[1]):
                p = m[q]; u, v = ((p[c][y, x].astype("f4") - 1) / 127 - 1 for c in (0, 1)); b, c = (u + v) / 2, (u - v) / 2; nz = 1 - abs(b) - abs(c); l = np.sqrt(nz * nz + b * b + c * c) + 1e-9; nz, nr = nz / l, (b * np.sin(a) + c * np.cos(a)) / l; g = np.exp2(p[3][y, x] / 16.) - 1; w = np.where(ok & (g > STR / 4), p[2][y, x] / 255., 0); T[:, i] = w * nz * nz, w * nz * nr, w * nr * nr; C[i] = w; i += 1
        z, k = np.nonzero(C > .5); g = rng.choice(len(z), 400, p=k / k.sum()); s0 = np.stack([z[g].astype(float), k[g].astype(float)])   # nodes: 8 voxels in z, ys in r
        def field(s):
            j, i = np.floor(s[0]).astype(int), np.floor(s[1]).astype(int); ins = (j >= 0) & (i >= 0) & (j + 1 < nn) & (i + 1 < NR); j, i = j.clip(0, nn - 2), i.clip(0, NR - 2); f, e = s[0] - j, s[1] - i; bl = lambda A: A[..., j, i] * (1 - f) * (1 - e) + A[..., j + 1, i] * f * (1 - e) + A[..., j, i + 1] * (1 - f) * e + A[..., j + 1, i + 1] * f * e
            zz, zr, rr = bl(T); w = bl(C); th = .5 * np.arctan2(2 * zr, zz - rr); return np.stack([-np.sin(th), np.cos(th)]), ins & (w > .3) & (zz + rr > .1 * w), ins   # normal (cos, sin) in (z, r); the line runs across it
        P = [s0]; end = np.zeros((2, 400), int); d0, _, _ = field(s0)
        for side in (0, 1):
            s = s0.copy(); d = d0 * (1 - 2 * side); live = np.ones(400, bool); L = []; why = np.zeros(400, int)
            for _ in range(int(LEN / D)):
                e, good, ins = field(s); e = e * np.where((e * d).sum(0) < 0, -1, 1); m = s + e * np.array([[D / 16], [D / 2 / ys]]); e2, g2, i2 = field(m); e2 = e2 * np.where((e2 * e).sum(0) < 0, -1, 1); turn = (e2 * d).sum(0) > .7
                why = np.where(live & ~(ins & i2), 1, np.where(live & ~(good & g2 & turn), 2, why)); live = live & good & g2 & turn & ins & i2; s = np.where(live, s + e2 * np.array([[D / 8], [D / ys]]), s); d = np.where(live, e2, d); L.append(np.where(live, s, np.nan))
            P.append(np.array(L)); end[side] = why
        W = np.concatenate([P[1][::-1], s0[None], P[2]]) * np.array([[8.], [float(ys)]]); c = len(P[1]); dz = W[:, 0] - W[c, 0]; far = np.abs(W[:, 1] - W[c, 1]) > 6; f = np.zeros(400, bool); one = np.zeros(400, bool)
        for t in range(400):
            nb = 0
            for w, fr in ((dz[c:, t], far[c:, t]), (dz[c::-1, t], far[c::-1, t])):
                q = np.isfinite(w); w, fr = w[q], fr[q]; x = np.nonzero(np.sign(w[1:-1]) * np.sign(w[2:]) <= 0)[0] + 1 if len(w) > 3 else []
                nb += sum(bool(fr[i]) for i in x)
            f[t], one[t] = nb >= 2, nb == 1
        Tn = np.array([field(s0)[0]])[0]; lean = np.degrees(np.arctan2(np.abs(Tn[1]) , np.abs(Tn[0]))); n = np.isfinite(W[:, 0]).sum(0) * D; st.append([f.mean(), (lean > 45).mean(), (lean > 75).mean(), np.median(n), (end == 2).mean(), (end == 1).mean(), one.mean()]); keep.append((za, a, cy, cx, W.astype("f4"), f))
    st = np.array(st); tot.append(st.mean(0)); print(f"z {za} .. {za + 8 * nn}: folded {st[:, 0].mean():.3f} +- {st[:, 0].std() / nc ** .5:.3f} (cuts {st[:, 0].min():.2f} - {st[:, 0].max():.2f}); back once only {st[:, 6].mean():.3f}; in the cut, line over 45 degrees {st[:, 1].mean():.3f}, over 75 {st[:, 2].mean():.3f}; median length followed {st[:, 3].mean():.0f}, ends for want of a direction {st[:, 4].mean():.2f}, at the rim {st[:, 5].mean():.2f}", flush=True)
np.savez_compressed(out + "/lines.npz", za=[k[0] for k in keep], a=[k[1] for k in keep], c=[k[2:4] for k in keep], W=np.array([k[4] for k in keep]), f=np.array([k[5] for k in keep])); t = np.array(tot); print(f"all: folded {t[:, 0].mean():.3f} +- {t[:, 0].std() / len(t) ** .5:.3f}")
