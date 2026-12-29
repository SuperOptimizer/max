"""fibreslant.py OUT [NP]: how far the fibres of the flat picture (surfmap.py: OUT.ct.u8, OUT.g.u8) lie off the strip's own two directions (docs/wsm.md, "Fibres along the strip"). Papyrus has one family along the strip and one across: a cross. Tiles of 4.8 mm, a step of half a tile, nine tenths known ground: the scan less its mean and over its spread within .9 mm, its spectrum in rings of equal say (wavelengths .2 - 1.5 mm), summed by direction (4 degrees wide); the cross turned by s in -45 .. 45 degrees with the most in it is the slant (positive: the fibres along the strip run towards larger v), its height over the middle of all turns, in their own spread, the sureness.
fibreslant.py OUT NP NEW.npz OLD.npz OLDOUT: beside that, the ground held out of the pull (laysheet.py, HOLD) apart.
OUT-slant.npz: v0 u0 (pixel of the tile's corner), slant, sure, grade (share trusted), cross (each arm's height). Prints middle and 90 % of |slant| by sureness; checks: tiles beside each other, the same tile turned by 12 degrees, noise with the tile's own spectrum by ring"""
import sys, os, numpy as np
from multiprocessing import Pool
from scipy.ndimage import uniform_filter, rotate
OUT = sys.argv[1]; NP = int(sys.argv[2]) if len(sys.argv) > 2 else 16; B = 64; t = open(OUT + ".txt").read().split(); h, w, Q = int(t[0]), int(t[1]), float(t[4]); px = Q * 2 * 9.362e-3
f = np.fft.fftfreq(B, px); fy, fx = np.meshgrid(f, np.fft.rfftfreq(B, px), indexing="ij"); fr = np.hypot(fy, fx); RING = np.where((fr > 1 / 1.5) & (fr < 1 / .2), (np.log(np.maximum(fr, 1e-9) * 1.5) / np.log(7.5) * 5).astype(int), -1)
an = np.degrees(np.arctan2(fy, fx)); TH = np.arange(180.); d = (an[None] - TH[:, None, None] + 90) % 180 - 90; K = np.exp(-(d / 4) ** 2 / 2) * (RING >= 0); K /= K.sum((1, 2), keepdims=True); K = K.reshape(180, -1); ww = np.hanning(B + 2)[1:-1]; WIN = ww[:, None] * ww[None]; mult = np.where((fx > 0) & (fx < fx.max()), 2., 1.)
def norm(I, g): m = np.maximum(uniform_filter(g.astype("f4"), 13), .05); a = uniform_filter(I * g, 13) / m; s = np.sqrt(np.maximum(uniform_filter((I - a) ** 2 * g, 13) / m, 16)); return np.clip((I - a) / s, -2.5, 2.5) * g
def slant(T):   # T: tiles n B B, normalised
    P = abs(np.fft.rfft2((T - T.mean((1, 2), keepdims=True)) * WIN)) ** 2 * mult
    for r in range(5): g = RING == r; P[:, g] /= np.maximum(P[:, g].sum(1, keepdims=True) / mult[g].sum(), 1e-9)
    A = P.reshape(len(P), -1) @ K.T; S = A[:, :90] + A[:, 90:]   # a wave's direction k along x: fibres across; the cross is the same
    i = S.argmax(1); med = np.median(S, 1); mad = np.median(abs(S - med[:, None]), 1) * 1.48; n = np.arange(len(S)); l, c, r = S[n, i - 1], S[n, i], S[n, (i + 1) % 90]; sub = .5 * (l - r) / np.minimum(l - 2 * c + r, -1e-9); s = (i + sub + 45) % 90 - 45; return s, (c - med) / np.maximum(mad, 1e-6), np.stack([A[n, i], A[n, i + 90]], 1)
def strip(c):
    I = np.memmap(OUT + ".ct.u8", "u1", "r", shape=(h, w)); G = np.memmap(OUT + ".g.u8", "u1", "r", shape=(h, w)); a, b = max(c - 64, 0), min(c + 2048 + 128, w); i, g3 = np.array(I[:, a:b], "f4"), np.array(G[:, a:b]); g = (i > 0) & (g3 >= 2); N = norm(i, g); o = []; rng = np.random.default_rng(c)
    for v in range(0, h - B + 1, B // 2):
        for u in range(c, min(c + 2048, w - B), B // 2):
            q = (slice(v, v + B), slice(u - a, u - a + B))
            if g[q].mean() >= .9: o.append((v, u, (g3[q] == 3).mean()))
    if not o: return None
    P = np.array([(v, u) for v, u, _ in o]); T = np.stack([N[v:v + B, u - a:u - a + B] for v, u in P]); s, k, x = slant(T); j = rng.permutation(len(P))[:40]; R = []; Z = []
    for e in j:
        v, u = P[e]; m = 16; y0, x0 = v - m, u - a - m
        if y0 < 0 or x0 < 0 or v + B + m > h or u - a + B + m > N.shape[1]: continue
        R.append(rotate(N[y0:y0 + B + 2 * m, x0:x0 + B + 2 * m], 12, reshape=False, order=1)[m:-m, m:-m]); Z.append((s[e], k[e]))
    F = np.fft.rfft2(T[j]); am = np.sqrt(np.stack([np.where(RING == r, (abs(F) ** 2)[:, RING == r].mean(1)[:, None, None], 0) for r in range(5)]).sum(0)); no = np.fft.irfft2(am * np.fft.rfft2(rng.normal(size=T[j].shape)), s=(B, B)); nk = slant(no)[1]; rr = slant(np.stack(R)) if R else None
    return P, s, k, np.array([q for *_, q in o]), x, (np.array([(z[0], z[1], a_, b_) for z, a_, b_ in zip(Z, rr[0], rr[1])]) if R else np.zeros((0, 4))), nk
if __name__ == "__main__":
    with Pool(NP) as p: r = [v for v in p.imap(strip, range(0, w, 2048)) if v]
    P, s, k, tr, x, R, nk = (np.concatenate([v[i] for v in r]) for i in range(7)); np.savez(OUT + "-slant.npz", at=P, slant=s.astype("f4"), sure=k.astype("f4"), trusted=tr.astype("f4"), cross=x.astype("f4"), B=B, h=h, w=w); lim = np.quantile(nk, .99); print(f"{len(P)} tiles; sureness: tiles 10 50 90 % {np.percentile(k, [10, 50, 90]).round(1)}, noise 50 99 % {np.percentile(nk, [50, 99]).round(1)}")
    wr = lambda a: abs((a + 45) % 90 - 45); g = (R[:, 1] > lim) & (R[:, 3] > lim); e = (R[:, 2] - R[:, 0] + 45) % 90 - 45; print(f"turned by 12 degrees ({g.sum()} sure tiles): read {np.median(e[g]):.1f}, off by over 3 degrees {np.mean(np.minimum(wr(e[g] - 12), wr(e[g] + 12)) > 3):.3f}")
    ix = {(a, b): i for i, (a, b) in enumerate(P.tolist())}; pr = np.array([(i, ix[a, b + B]) for (a, b), i in ix.items() if (a, b + B) in ix])
    for lo, hi in ((0, lim), (lim, 6), (6, 10), (10, 20), (20, 1e9)):
        if hi <= lo: continue
        g = (k >= lo) & (k < hi); q = pr[(k[pr] >= lo).all(1) & (k[pr] < hi).all(1)]; print(f"  sureness {lo:.1f} - {hi:.0f}: {g.mean():.3f} of the tiles; |slant| 50 % {np.median(abs(s[g])):.1f}, 90 % {np.quantile(abs(s[g]), .9):.1f}; beside each other apart 50 % {np.median(wr(s[q[:, 0]] - s[q[:, 1]])) if len(q) else -1:.1f}, 90 % {np.quantile(wr(s[q[:, 0]] - s[q[:, 1]]), .9) if len(q) else -1:.1f}")
    for n, g in (("trusted", tr > .8), ("likely", tr < .2)): g = g & (k > lim); g.any() and print(f"{n}: {g.sum()} sure tiles, |slant| 50 % {np.median(abs(s[g])):.1f}, 90 % {np.quantile(abs(s[g]), .9):.1f}, over 10 degrees {np.mean(abs(s[g]) > 10):.3f}, mean {np.mean(s[g]):.1f}")
    if len(sys.argv) > 5:   # NEW.npz OLD.npz OLDOUT: this picture's layout and the one whose fibres pulled it with HOLD: tiles in the stretches that gave nothing apart from the others
        from scipy.spatial import cKDTree
        N, O = np.load(sys.argv[3]), np.load(sys.argv[4]); q = N["leaf"] == 0 if "leaf" in N else np.ones(len(N["U"]), bool); U, nd = N["U"][q], N["node"][q]; o0, oq = (lambda t: (float(t[2]), float(t[4])))(open(sys.argv[5] + ".txt").read().split()); c = (P[:, ::-1] + B / 2) * Q + [float(t[2]), float(t[3])]; d, i = cKDTree(U).query(c, workers=NP); on = O["node"]; m = np.full(max(on.max(), nd.max()) + 1, np.nan, "f4"); m[on] = O["U"][:, 0]; u = m[nd[i]]; ok = np.isfinite(u) & (d < 60); z = (u - o0) * 2 * 9.362e-3 // 20 % 4 == 3
        for n, g in (("gave nothing", z), ("the others", ~z)):
            for m_, e in (("trusted", tr > .8), ("likely", tr < .2)): g2 = g & e & ok & (k > lim); print(f"stretches that {n}, {m_}: {g2.sum()} sure tiles, |slant| 50 % {np.median(abs(s[g2])):.1f}, 90 % {np.quantile(abs(s[g2]), .9):.1f}, over 10 degrees {np.mean(abs(s[g2]) > 10):.3f}, mean {np.mean(s[g2]):.1f}")
