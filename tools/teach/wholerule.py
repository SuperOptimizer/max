"""wholerule.py MAPS [--cut MM] [--angle A] [--nets v3,v4,st] [--sub CM2,..] [--side rev|fwd] [--jobs N (6)] [--only SHEET,..]: does a scroll read by the teachers (fragrun.py's maps) show writing, judged as a whole? For surfaces that come in strips too low for lines.py, pitch.py and sidetest.py, which ask for 12 to 24 mm of height.
The published windings of the eligible scrolls are fit windows of 800 voxels, 7.5 mm tall and 2 to 13 cm long. The unit is the strip: one winding of one window. Everything is measured on nm(Studio) + nm(V3 + V4), each less its 1.2 mm blur and over its spread, at 56 um a pixel, per layer order.
A strip is cut into blocks of 3 mm along the rows; two blocks 6 to 24 mm apart have the products of their row means summed by the shift between them, along a line tilted by -12 to 12 degrees. Ground does not agree over 6 mm along a line, rows of writing do. Summed over all strips: a curve over the shift, and in it the best cosine of 3.5 to 7 mm: "own", for the best side, tilt and spacing.
The rule, all five:
 1 own over the largest of 1,000 draws in which every block is rolled by its own chance shift, each searched over side, tilt and spacing in the same way;
 2 own less the other side's best at the same tilt: over 0 in 99% of draws of the strips with replacement;
 3 more ink on that side: share of papyrus with mean p over .4, log2 of own over other, over 0 in 99% of the same draws;
 4 one spacing: within .6 mm of its value in 80% of those draws;
 5 that side is --side, where it is known from the geometry (the writing faces the middle of the roll: rev where d_row x d_col points outwards).
Under 100 cm2 nothing is judged. --cut MM: cut the maps into strips of that height and of 26 to 106 mm by chance, for calibration; --sub: and 20 chance picks of these areas each. --angle: turn the maps first."""
import glob, os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy import ndimage as ndi
a = sys.argv[1:]; opt = lambda k, d: a[a.index(k) + 1] if k in a else d
K = 6; PX = 9.362e-3 * K; BW = 54; D = (2, 3, 4, 5, 6, 7, 8); TL = np.arange(-12, 13, 3); M = 100; ND = 100; PE = np.arange(3.5, 7.01, .1); BASE = np.stack([np.cos(2 * np.pi * np.arange(M + 1) * PX / p) for p in PE]); LEN = (26, 48, 69, 90, 106)
NN = opt("--nets", "v3,v4,st").split(","); CUT = float(opt("--cut", "0")); AN = float(opt("--angle", "0"))
def dn(q): h, w = (n // K * K for n in q.shape); return q[:h, :w].reshape(h // K, K, w // K, K).mean((1, 3))
def nm(m, ok): w = ndi.gaussian_filter(ok.astype(np.float32), 21); u = np.where(ok, m - ndi.gaussian_filter(np.where(ok, m, 0), 21) / np.maximum(w, 1e-3), 0); return u / max(u[ok].std(), 1e-6)
def strip(q, ok, rng):
    """q {net: map at 56 um}; ok: papyrus -> products by tilt and shift [side][tilt][lag], their pairs, by chance, shares of ink, cm2"""
    ok = ndi.binary_erosion(ok, np.ones((3, 3)), iterations=6, border_value=0); H, W = ok.shape; n = W // BW
    if n < 3 or ok.sum() < .3 * H * W: return None
    F = 2 * max(H, M + 1) + 200; k = ok[:, :n * BW].reshape(H, n, BW).sum(2).T.astype(np.float32); g = k > .5 * BW; lag = np.arange(-M, M + 1); fold = lambda G: (G[..., M:] + G[..., :M + 1][..., ::-1]) / 2
    if g.sum() < H: return None
    X = [[(d, (lag + int(round(np.tan(np.radians(T)) * d * BW))) % F) for d in D if d < n] for T in TL]
    def corr(r):                                               # [..., block, H] -> [..., tilt, lag]
        f = np.fft.rfft(r, F); c = {d: np.fft.irfft((np.conj(f[..., :-d, :]) * f[..., d:, :]).sum(-2), F) for d in D if d < n}; return fold(np.stack([sum(c[d][..., i] for d, i in x) for x in X], -2)).astype(np.float32)
    N = corr(g.astype(np.float32)); sh = rng.integers(0, H, (ND, n)); ix = (np.arange(H)[None, None] - sh[..., None]) % H; A, C, amt = [], [], []
    for s in ("", "r"):
        e = nm(sum(q[t + s] for t in NN if t != "st"), ok); e = (e + nm(q["st" + s], ok)) / 2 if "st" in NN else e
        r = np.where(g, np.where(ok, e, 0)[:, :n * BW].reshape(H, n, BW).sum(2).T / np.maximum(k, 1), 0); v = (r * r).sum() / g.sum(); A.append(corr(r) / v); C.append(corr(np.take_along_axis(np.broadcast_to(r, (ND, n, H)), ix, 2)) / v); amt.append((np.mean([q[t + s] for t in NN], 0)[ok] > 102).mean())
    return np.stack(A), N, np.stack(C), np.array(amt), ok.sum() * (PX / 10) ** 2
def sheet(t):
    f, seed = t; z = np.load(f); rng = np.random.default_rng(seed); ok = dn((z[NN[0]] > 0).astype(np.float32)) > .9; q = {n: np.where(ok, dn(z[n].astype(np.float32)), 0) for t in NN for n in (t, t + "r")}; k = os.path.basename(f)[:-4]; o = []
    if AN: w = ndi.rotate(ok.astype(np.float32), AN, order=1); q = {n: ndi.rotate(v, AN, order=1) for n, v in q.items()}; ok = w > .9
    H, W = ok.shape; h = int(round(CUT / PX)) if CUT else H
    for y in range((H % h) // 2, H - h + 1, h):
        x = 0
        while x < W - int(20 / PX):
            w = min(int(rng.choice(LEN) / PX), W - x) if CUT else W; s = np.s_[y:y + h, x:x + w]; x += w
            if ok[s].mean() > (.4 if CUT else .1):
                r = strip({n: v[s] for n, v in q.items()}, ok[s], rng)
                if r: o.append((f"{k}:{y}:{x - w}", *r))
    return o
def wave(G, N):
    """G [..., tilt, lag], N pairs [tilt, lag] -> height of the best cosine [..., tilt, spacing], weighted by the pairs"""
    w = N / np.maximum(N.max(1, keepdims=True), 1); W = np.maximum(w.sum(1), 1e-6); b = BASE[None] - (BASE[None] * w[:, None]).sum(2, keepdims=True) / W[:, None, None]; e = (b * b * w[:, None]).sum(2); g = G - (G * w).sum(-1, keepdims=True) / W[:, None]
    return np.einsum("...tl,tpl,tl->...tp", g, b, w, optimize=True) / np.sqrt(np.maximum(e * W[:, None], 1e-9))
def judge(P, sel, rng, nd=1000, nb=400, side=None):
    A, N, C, S, w = (p[sel] for p in P); n = N.sum(0); r = wave(A.sum(0) / np.maximum(n, 1), n); s, t, p = np.unravel_index(r.argmax(), r.shape); own = r[s, t, p]; Q = np.empty(nd); i0 = np.arange(len(w)); f = lambda x, u: np.log2((np.average(x[:, s], weights=u) + .002) / (np.average(x[:, 1 - s], weights=u) + .002)); B = np.empty((nb, 3))
    for i in range(nd): Q[i] = wave(C[i0, :, rng.integers(0, ND, len(w))].sum(0) / np.maximum(n, 1), n).max()
    for i in range(nb): j = rng.integers(0, len(w), len(w)); m = N[j].sum(0); q = wave(A[j].sum(0) / np.maximum(m, 1), m); B[i] = q[s, t].max() - q[1 - s, t].max(), f(S[j], w[j]), abs(PE[q[s, t].argmax()] - PE[p]) <= .6
    d = dict(strips=len(w), cm2=w.sum(), side=("fwd", "rev")[s], tilt=int(TL[t]), mm=PE[p], own=own, other=r[1 - s].max(), chance=Q.max(), lead=np.percentile(B[:, 0], 1), ink=f(S, w), ink_low=np.percentile(B[:, 1], 1), one=B[:, 2].mean())
    c = [own > d["chance"], d["lead"] > 0, d["ink_low"] > 0, d["one"] >= .8] + ([d["side"] == side] if side else []); d["parts"] = "".join("-+"[int(v)] for v in c); d["verdict"] = "cannot be judged" if d["cm2"] < 100 and "--sub" not in a else "WRITING" if all(c) else "no"; return d
show = lambda d: " ".join(f"{k} {v:.3f}" if isinstance(v, (float, np.floating)) else f"{k} {v}" for k, v in d.items())
def load(d, jobs):
    F = sorted(f for f in glob.glob(glob.escape(d) + "/*.npz") if ".tmp" not in f); O = opt("--only", ""); F = [f for f in F if not O or os.path.basename(f)[:-4] in O.split(",")]
    with ProcessPoolExecutor(jobs) as e: L = [r for o in e.map(sheet, [(f, i) for i, f in enumerate(F)]) for r in o]
    return L
def main():
    L = load(a[0], int(opt("--jobs", "6"))); P = [np.stack([l[i] for l in L]) for i in range(1, 6)]; SD = opt("--side", None); print(a[0], show(judge(P, np.arange(len(L)), np.random.default_rng(0), side=SD)), flush=True)
    for c in [float(v) for v in opt("--sub", "").split(",") if v]:
        rng = np.random.default_rng(int(c)); R = []
        for _ in range(20):
            j = rng.permutation(len(L)); k = np.searchsorted(np.cumsum(P[4][j]), c) + 1
            if k > .7 * len(L): break
            R.append(judge(P, j[:k], rng, 300, 200, SD))
        if R: print("   %d cm2 by chance: passes %d of %d; parts" % (c, sum(d["verdict"] == "WRITING" for d in R), len(R)), *(sum(d["parts"][i] == "+" for d in R) for i in range(len(R[0]["parts"]))), "; own %.3f, other %.3f, chance %.3f, ink %.2f" % tuple(np.median([d[q] for d in R]) for q in ("own", "other", "chance", "ink")), flush=True)
if __name__ == "__main__": main()
