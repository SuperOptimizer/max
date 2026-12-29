"""upright.py MAP.npz UM [WIN 40]: do the columns of writing stand upright over the height of a strip? MAP: S summed ink, C how often a pixel was read (rows, columns; a pixel every 16 voxels of UM, column 0 at the core). The writing alone (ink up and down within some 5 mm, alike along 5 mm) as a profile along the strip, for bands of .8 cm of the height; band against band in windows of WIN cm: upright, with the best straight lean, and band by band (up to 1 cm a round). Chance: the bands moved by lot, 200 times, the best lean of each. A window speaks where its own best stands over the best of chance by a tenth; use only those well over it (1.3 times), the others find the edges of holes or nothing"""
import sys, numpy as np; from scipy import ndimage as ndi
UM = float(sys.argv[2]); WIN = float(sys.argv[3]) if len(sys.argv) > 3 else 40
S = sys.argv[1]; z = np.load(S); C_ = z["C"]; q4 = lambda a: a[:, :a.shape[1] // 4 * 4].reshape(a.shape[0], -1, 4).mean(2, dtype="f4"); K0 = C_ > C_.max() * .1; P = q4(np.where(K0, z["S"] / np.maximum(C_, 1), 0).astype("f4")); K = q4(K0.astype("f4")); P = P / np.maximum(K, .01) * (K > .4); K = K > .4; py = 2 * 8 * UM * 1e-4; px = 4 * py; pm = px * 10
f = lambda a, s: ndi.gaussian_filter(a, s); sm = lambda sy, sx: f(P * K, (sy / py / 10, sx / pm)) / np.maximum(f(K.astype("f4"), (sy / py / 10, sx / pm)), .05)
L = sm(.7, 2.5) - sm(2.2, 2.5); E = ndi.uniform_filter(K.astype("f4"), (15, 1)) > .9; Q = np.minimum(L ** 2, np.percentile(L[E][::50] ** 2, 99)); H, WW = L.shape; bh = int(.8 / py); nb = H // bh; M = int(4 / px); W = int(WIN / px); rg = np.random.default_rng(1); RR = []; ycm = (np.arange(nb) + .5) * bh * py
g = lambda p, m, s: ndi.gaussian_filter1d(p, s) / np.maximum(ndi.gaussian_filter1d(m.astype("f4"), s), .05)
for x0 in range(0, WW - W, W // 2):
    pr = np.zeros((nb, W), "f4"); ok = np.zeros(nb, bool)
    for b in range(nb):
        r = slice(b * bh, b * bh + bh); k = E[r, x0:x0 + W]; n = k.sum(0); m = n >= .35 * bh; p = np.where(m, np.sqrt((Q[r, x0:x0 + W] * k).sum(0) / np.maximum(n, 1)), 0); q = np.where(m, g(p, m, .15 / px) - g(p, m, 4 / px), 0); pr[b] = q / max(np.sqrt((q ** 2).mean()), 1e-9); ok[b] = m.mean() > .4
    B = np.where(ok)[0]
    if len(B) < 5: continue
    F = np.fft.rfft(pr, 2 * W, axis=1); PA = [(a, b) for a in B for b in B if a < b]; V = np.array([np.roll(np.fft.irfft(np.conj(F[a]) * F[b], 2 * W) / W, 2 * M + W // 4) for a, b in PA]); o = 2 * M + W // 4
    ia = np.array(PA); D = ycm[ia[:, 1]] - ycm[ia[:, 0]]; T = np.arange(-.4, .401, .01)   # cm along the strip for one cm of height
    idx = np.round(T[:, None] * D[None] / px).astype(int); lin = V[np.arange(len(PA))[None], idx + o].mean(1); up = V[:, o].mean(); t = T[lin.argmax()]
    ch = []
    for _ in range(200):
        s = rg.integers(-W // 8, W // 8, nb); ch.append(V[np.arange(len(PA))[None], np.clip(idx + (s[ia[:, 1]] - s[ia[:, 0]])[None] + o, 0, 2 * W - 1)].mean(1).max())
    s = t * (ycm - ycm[B].mean()) / px; lag = np.arange(-int(1 / px), int(1 / px) + 1)
    for it in range(6):
        for b in B:
            u = np.zeros(len(lag))
            for n, (a, c) in enumerate(PA):
                if c == b: u += V[n, np.clip(np.round(lag + s[b] - s[a]).astype(int) + o, 0, 2 * W - 1)]
                elif a == b: u += V[n, np.clip(np.round(s[c] - s[b] - lag).astype(int) + o, 0, 2 * W - 1)]
            s[b] += lag[u.argmax()]
        s[B] -= s[B].mean()
    s0 = s[B] * px; RR.append(dict(cm=x0 * px + WIN / 2, up=up, line=lin.max(), lean=t, chance=max(ch), s=s0, B=B)); r = RR[-1]; print("%5.0f cm: upright %.3f, best straight lean %.3f at %+.2f cm a cm of height (%.1f cm over the height), chance's best %.3f %s| band by band, cm: %s" % (r["cm"], up, r["line"], t, t * (ycm[B[-1]] - ycm[B[0]]), r["chance"], "SPEAKS " if r["line"] > r["chance"] * 1.1 else "", " ".join("%.1f" % v for v in s0)))
G = [r for r in RR if r["line"] > r["chance"] * 1.1]; print(S, len(RR), "windows,", len(G), "speak:", " ".join("%.0f" % r["cm"] for r in G))
if G: a = np.concatenate([abs(r["s"] - np.median(r["s"])) for r in G]); d = np.concatenate([abs(np.diff(r["s"])) for r in G]); e = [np.percentile(r["s"], 90) - np.percentile(r["s"], 10) for r in G]; print("%s: off the median of its window by %.2f cm in the middle, 90 %% %.2f; neighbouring bands %.2f, 90 %% %.2f; spread (10 to 90 %%) over the height %.2f, most %.2f; lean over the height %.1f in the middle, most %.1f" % (S, np.median(a), np.percentile(a, 90), np.median(d), np.percentile(d, 90), np.median(e), max(e), np.median([r["lean"] for r in G]) * H * py, max((abs(r["lean"]) for r in G)) * H * py))
